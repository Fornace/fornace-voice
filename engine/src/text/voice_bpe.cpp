#include "voice_bpe.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "common/json.h"
#include "text/unicode.h"

namespace fornace_voice {
namespace {

// GPT-2 byte-level map: every byte -> visible unicode codepoint.
std::array<int, 256> byte_encoder() {
  std::array<int, 256> be{};
  int n = 0;
  for (int b = 0; b < 256; ++b) {
    bool keep = (b >= '!' && b <= '~') || (b >= 0xA1 && b != 0xAD);
    be[b] = keep ? b : 256 + n++;
  }
  return be;
}

// Pre-tokenizer: exact semantics of the tokenizer.json Split regex, over NFC UTF-32.
void pretokenize(const std::u32string& s, std::vector<std::pair<size_t, size_t>>& out) {
  size_t i = 0, n = s.size();
  auto is_nl = [](uint32_t c) { return c == '\r' || c == '\n'; };
  auto lower = [](uint32_t c) { return c >= 'A' && c <= 'Z' ? c + 32 : c; };
  while (i < n) {
    uint32_t c0 = s[i];
    // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (c0 == '\'' && i + 1 < n) {
      uint32_t c1 = lower(s[i + 1]);
      size_t len = 0;
      if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
        len = 2;
      } else if (i + 2 < n && ((c1 == 'r' && lower(s[i + 2]) == 'e') ||
                               (c1 == 'v' && lower(s[i + 2]) == 'e') ||
                               (c1 == 'l' && lower(s[i + 2]) == 'l'))) {
        len = 3;
      }
      if (len) {
        out.push_back({i, i + len});
        i += len;
        continue;
      }
    }
    // 2. [^\r\n\p{L}\p{N}]?\p{L}+
    {
      size_t j = i;
      if (j < n && !is_nl(s[j]) && !unicode::is_L(s[j]) && !unicode::is_N(s[j])) ++j;
      size_t le = j;
      while (le < n && unicode::is_L(s[le])) ++le;
      if (le > j) {
        out.push_back({i, le});
        i = le;
        continue;
      }
    }
    // 3. \p{N}
    if (unicode::is_N(c0)) {
      out.push_back({i, i + 1});
      ++i;
      continue;
    }
    // 4. " ?[^\s\p{L}\p{N}]+[\r\n]*"
    {
      size_t j = i;
      if (j < n && s[j] == ' ') ++j;
      size_t se = j;
      while (se < n && !unicode::is_ws(s[se]) && !unicode::is_L(s[se]) && !unicode::is_N(s[se])) ++se;
      if (se > j) {
        while (se < n && is_nl(s[se])) ++se;
        out.push_back({i, se});
        i = se;
        continue;
      }
    }
    // 5. "\s*[\r\n]+", 6. "\s+(?!\S)", 7. "\s+"
    if (unicode::is_ws(c0)) {
      size_t we = i;
      while (we < n && unicode::is_ws(s[we])) ++we;
      size_t last_nl = i;
      for (size_t k = i; k < we; ++k)
        if (is_nl(s[k])) last_nl = k + 1;
      if (last_nl > i) {
        out.push_back({i, last_nl});
        i = last_nl;
        continue;
      }
      if (we == n) {
        out.push_back({i, we});
        i = we;
        continue;
      }
      if (we - i >= 2) {
        out.push_back({i, we - 1});
        i = we - 1;
        continue;
      }
      out.push_back({i, i + 1});
      ++i;
      continue;
    }
    std::string utf8;
    unicode::u32_to_utf8(std::u32string(1, c0), utf8);
    throw std::runtime_error("pretokenizer: no alternative matched for U+" +
                             std::to_string(c0));
  }
}

inline uint64_t pair_key(int32_t l, int32_t r) {
  return (static_cast<uint64_t>(static_cast<uint32_t>(l)) << 32) |
         static_cast<uint32_t>(r);
}

// Fixed 64-bit mix used by the merge table. Both the on-disk table and the
// in-memory lookups use it, so a cache written by one build reads back in another.
inline uint64_t merge_hash(uint64_t x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}

uint32_t next_capacity(size_t entries) {
  size_t want = entries + entries / 2 + 16;  // ~58% load at the 151k merges of this vocabulary
  uint32_t cap = 16;
  while (cap < want) cap <<= 1;
  return cap;
}

// Word-wise mix over the payload: any truncation or stale write is caught, at
// 8 bytes per iteration so a 4 MB table costs well under a millisecond.
uint64_t payload_checksum(const char* p, size_t n) {
  uint64_t h = 0x9e3779b97f4a7c15ULL;
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    uint64_t w;
    std::memcpy(&w, p + i, 8);
    h = merge_hash(h ^ w) + 0x9e3779b97f4a7c15ULL;
  }
  for (; i < n; ++i) {
    h = merge_hash(h ^ static_cast<unsigned char>(p[i]));
  }
  return h;
}

// Read-only mapping, released at scope end. Used for tokenizer.json and for the
// binary cache so that neither is copied through a stream: the checksum of the
// 10.9 MB JSON is taken straight from the mapping, and a cache read is one
// memcpy out of it. The descriptor is closed as soon as the mapping exists.
class MappedFile {
 public:
  MappedFile() = default;
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  ~MappedFile() { release(); }

  bool open_file(const std::string& path) {
    release();
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
      ::close(fd);
      return false;
    }
    void* p = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) return false;
    addr_ = p;
    size_ = static_cast<size_t>(st.st_size);
    return true;
  }

  const char* data() const { return static_cast<const char*>(addr_); }
  size_t size() const { return size_; }

 private:
  void release() {
    if (addr_ != nullptr) {
      ::munmap(addr_, size_);
      addr_ = nullptr;
      size_ = 0;
    }
  }
  void* addr_ = nullptr;
  size_t size_ = 0;
};

// Lower-case hex of a 64-bit digest, for cache file names.
std::string hex64(uint64_t v) {
  static const char* kHex = "0123456789abcdef";
  std::string out(16, '0');
  for (int i = 15; i >= 0; --i) {
    out[static_cast<size_t>(i)] = kHex[v & 0xf];
    v >>= 4;
  }
  return out;
}

void put(std::string& out, const void* p, size_t n) {
  out.append(static_cast<const char*>(p), n);
}
template <typename T>
void put_pod(std::string& out, T v) {
  put(out, &v, sizeof(T));
}

struct Reader {
  const char* p;
  size_t n;
  size_t at = 0;
  void need(size_t k) const {
    if (at + k > n) throw std::runtime_error("short");
  }
  template <typename T>
  T pod() {
    need(sizeof(T));
    T v;
    std::memcpy(&v, p + at, sizeof(T));
    at += sizeof(T);
    return v;
  }
  const char* bytes(size_t k) {
    need(k);
    const char* r = p + at;
    at += k;
    return r;
  }
};

}  // namespace

void BpeTokenizer::MergeTable::build(const std::vector<uint64_t>& in_keys,
                                     const std::vector<uint64_t>& in_vals) {
  const uint32_t cap = next_capacity(in_keys.size());
  keys.assign(cap, 0);
  vals.assign(cap, 0);
  const uint32_t mask = cap - 1;
  for (size_t i = 0; i < in_keys.size(); ++i) {
    uint32_t slot = static_cast<uint32_t>(merge_hash(in_keys[i])) & mask;
    while (vals[slot] != 0 && keys[slot] != in_keys[i]) slot = (slot + 1) & mask;
    keys[slot] = in_keys[i];
    vals[slot] = in_vals[i];  // a duplicate pair keeps the last rank, as the map did
  }
}

bool BpeTokenizer::MergeTable::usable_capacity(uint32_t capacity) {
  // 4 Mi slots is 64 MB of tables: far above this vocabulary's 262,144 and low
  // enough that a corrupt header cannot ask for an absurd allocation.
  return capacity >= 16 && capacity <= (1u << 22) && (capacity & (capacity - 1)) == 0;
}

uint64_t BpeTokenizer::MergeTable::find(uint64_t key) const {
  if (keys.empty()) return 0;
  const uint32_t mask = static_cast<uint32_t>(keys.size()) - 1;
  uint32_t slot = static_cast<uint32_t>(merge_hash(key)) & mask;
  // Bounded probe: a table without a free slot would otherwise spin forever.
  for (size_t probe = 0; probe < keys.size(); ++probe) {
    const uint64_t v = vals[slot];
    if (v == 0) return 0;
    if (keys[slot] == key) return v;
    slot = (slot + 1) & mask;
  }
  return 0;
}

bool BpeTokenizer::load_json(const std::string& json_text, std::string& err) {
  std::string jerr;
  auto jp = Json::parse(json_text, jerr);
  if (!jp) {
    err = "tokenizer.json parse: " + jerr;
    return false;
  }
  const Json& j = *jp;
  const auto& model = j["model"];
  if (!model.get("type") || model["type"].str != "BPE") {
    err = "tokenizer.json is not a BPE model";
    return false;
  }

  std::unordered_map<std::string, int32_t> id_of;
  std::unordered_map<int32_t, std::string> str_of;
  id_of.reserve(model["vocab"].obj.size() * 2);
  for (const auto& kv : model["vocab"].obj) {
    int32_t token_id = static_cast<int32_t>(kv.second->int_value());
    id_of.emplace(kv.first, token_id);
    str_of.emplace(token_id, kv.first);
  }

  static const std::array<int, 256> kByteEncoder = byte_encoder();
  byte_ids_.fill(-1);
  for (int b = 0; b < 256; ++b) {
    std::string tok;
    unicode::u32_to_utf8(std::u32string(1, static_cast<uint32_t>(kByteEncoder[b])), tok);
    auto it = id_of.find(tok);
    if (it != id_of.end()) byte_ids_[static_cast<size_t>(b)] = it->second;
  }

  std::vector<uint64_t> mkeys, mvals;
  mkeys.reserve(model["merges"].arr.size());
  mvals.reserve(model["merges"].arr.size());
  int32_t rank = 0;
  for (const auto& m : model["merges"].arr) {
    std::string l, r;
    if (m->is_arr()) {
      l = m->arr[0]->str;
      r = m->arr[1]->str;
    } else {
      const std::string& s = m->str;
      auto sp = s.find(' ');
      if (sp == std::string::npos) {
        err = "malformed merge: " + s;
        return false;
      }
      l = s.substr(0, sp);
      r = s.substr(sp + 1);
    }
    auto li = id_of.find(l);
    auto ri = id_of.find(r);
    if (li == id_of.end() || ri == id_of.end()) {
      err = "merge references a token missing from vocab: " + l + " " + r;
      return false;
    }
    auto vit = id_of.find(l + r);
    if (vit == id_of.end()) {
      err = "merge produced unknown token: " + l + " " + r;
      return false;
    }
    mkeys.push_back(pair_key(li->second, ri->second));
    mvals.push_back(static_cast<uint64_t>(static_cast<uint32_t>(rank) + 1) |
                    (static_cast<uint64_t>(static_cast<uint32_t>(vit->second)) << 32));
    ++rank;
  }
  merge_.build(mkeys, mvals);

  added_.clear();
  added_first_.fill(0);
  for (const auto& a : j["added_tokens"].arr) {
    if (!a->get("content") || !a->get("id")) continue;
    const std::string& content = (*a)["content"].str;
    if (content.empty()) continue;
    added_[content] = static_cast<int32_t>((*a)["id"].int_value());
    const auto c = static_cast<unsigned char>(content[0]);
    added_first_[c >> 6] |= 1ULL << (c & 63);
  }

  return true;
}

bool BpeTokenizer::write_cache(const std::string& path) const {
  std::string out;
  out.reserve(2048 + merge_.keys.size() * 16 + added_.size() * 40);
  put(out, kCacheMagic, sizeof(kCacheMagic));
  put_pod<uint64_t>(out, source_bytes_);
  put_pod<uint64_t>(out, source_digest_);
  put_pod<uint32_t>(out, static_cast<uint32_t>(merge_.keys.size()));
  put_pod<uint32_t>(out, static_cast<uint32_t>(added_.size()));
  put(out, byte_ids_.data(), sizeof(byte_ids_));
  for (const auto& kv : added_) {
    put_pod<uint32_t>(out, static_cast<uint32_t>(kv.first.size()));
    put(out, kv.first.data(), kv.first.size());
    put_pod<int32_t>(out, kv.second);
  }
  while (out.size() % 8 != 0) out.push_back('\0');
  put(out, merge_.keys.data(), merge_.keys.size() * sizeof(uint64_t));
  put(out, merge_.vals.data(), merge_.vals.size() * sizeof(uint64_t));
  put_pod<uint64_t>(out, payload_checksum(out.data(), out.size()));

  // Written beside the target and renamed over it, so a reader never sees a
  // half-written cache.
  const std::string tmp = path + ".tmp." + std::to_string(static_cast<long>(getpid()));
  const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) return false;
  size_t done = 0;
  while (done < out.size()) {
    const ssize_t n = ::write(fd, out.data() + done, out.size() - done);
    if (n <= 0) {
      ::close(fd);
      ::unlink(tmp.c_str());
      return false;
    }
    done += static_cast<size_t>(n);
  }
  ::close(fd);
  if (::rename(tmp.c_str(), path.c_str()) != 0) {
    ::unlink(tmp.c_str());
    return false;
  }
  return true;
}

bool BpeTokenizer::load_cache(const std::string& path, bool require_source) {
  MappedFile f;
  if (!f.open_file(path)) return false;
  const char* buf = f.data();
  const size_t size = f.size();
  if (size < sizeof(kCacheMagic) + 64) return false;
  if (std::memcmp(buf, kCacheMagic, sizeof(kCacheMagic)) != 0) return false;
  try {
    Reader r{buf, size};
    r.at = sizeof(kCacheMagic);
    const uint64_t bytes = r.pod<uint64_t>();
    const uint64_t digest = r.pod<uint64_t>();
    if (require_source && (bytes != source_bytes_ || digest != source_digest_)) return false;
    const uint32_t cap = r.pod<uint32_t>();
    const uint32_t n_added = r.pod<uint32_t>();
    std::array<int32_t, 256> byte_ids;
    std::memcpy(byte_ids.data(), r.bytes(sizeof(byte_ids)), sizeof(byte_ids));
    std::unordered_map<std::string, int32_t> added;
    std::array<uint64_t, 4> first{};
    added.reserve(n_added * 2);
    for (uint32_t i = 0; i < n_added; ++i) {
      const uint32_t len = r.pod<uint32_t>();
      if (len == 0 || len > 4096) return false;
      const std::string content(r.bytes(len), len);
      const int32_t id = r.pod<int32_t>();
      added.emplace(content, id);
      const auto c = static_cast<unsigned char>(content[0]);
      first[c >> 6] |= 1ULL << (c & 63);
    }
    while (r.at % 8 != 0) {
      if (r.pod<char>() != '\0') return false;
    }
    if (!MergeTable::usable_capacity(cap)) return false;
    const char* keys = r.bytes(static_cast<size_t>(cap) * 8);
    const char* vals = r.bytes(static_cast<size_t>(cap) * 8);
    const uint64_t want = r.pod<uint64_t>();
    if (r.at != size) return false;
    if (payload_checksum(buf, size - 8) != want) return false;
    byte_ids_ = byte_ids;
    added_ = std::move(added);
    added_first_ = first;
    merge_.keys.resize(cap);
    merge_.vals.resize(cap);
    std::memcpy(merge_.keys.data(), keys, static_cast<size_t>(cap) * 8);
    std::memcpy(merge_.vals.data(), vals, static_cast<size_t>(cap) * 8);
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

void BpeTokenizer::load(const std::string& tokenizer_json_path) {
  std::string dir = ".";
  const auto slash = tokenizer_json_path.rfind('/');
  if (slash != std::string::npos) dir = tokenizer_json_path.substr(0, slash);

  const std::string baked = dir + "/" + kBakedName;
  const char* tmpdir = std::getenv("TMPDIR");
  const std::string cache_dir = (tmpdir != nullptr && *tmpdir != '\0') ? tmpdir : "/tmp";
  const char* bake_env = std::getenv(kBakeEnv);
  const std::string bake_to = (bake_env != nullptr && *bake_env != '\0') ? bake_env : "";
  // A bake target that does not exist yet has to be produced, which costs the
  // JSON parse; anything else first looks for a cache.
  const bool bake_missing = !bake_to.empty() && access(bake_to.c_str(), R_OK) != 0;

  // The identity of the source: its byte count and a checksum of its payload.
  // Never its mtime - the release download rewrites that on every machine.
  MappedFile json;
  if (json.open_file(tokenizer_json_path)) {
    has_source_ = true;
    source_bytes_ = json.size();
    source_digest_ = payload_checksum(json.data(), json.size());
  }

  // Without the source only the pre-baked cache can stand on its own.
  if (!has_source_) {
    if (load_cache(baked, /*require_source=*/false)) return;
    throw std::runtime_error("tokenizer: cannot read " + tokenizer_json_path + " and no usable " +
                             baked);
  }

  const std::string keyed = cache_dir + "/fornace-voice-bpe-" + std::to_string(source_bytes_) +
                            "-" + hex64(source_digest_) + ".bin";
  if (!bake_missing) {
    if (load_cache(baked, /*require_source=*/true)) return;
    if (load_cache(keyed, /*require_source=*/true)) return;
  }

  const std::string text(json.data(), json.size());
  std::string err;
  if (!load_json(text, err)) throw std::runtime_error(err);

  if (bake_missing) write_cache(bake_to);
  if (bake_to != keyed) write_cache(keyed);
}

std::vector<int32_t> BpeTokenizer::encode(std::string_view text) const {
  if (text.empty()) return {};
  std::vector<int32_t> ids;

  // Split on added tokens first: longest match at each position.
  struct Seg {
    size_t a, b;
    bool added;
    int32_t id;
  };
  std::vector<Seg> segs;
  const bool has_added = !added_.empty();
  size_t i = 0;
  while (i < text.size()) {
    size_t best = 0;
    int32_t best_id = -1;
    if (has_added) {
      const auto c = static_cast<unsigned char>(text[i]);
      if (added_first_[c >> 6] & (1ULL << (c & 63))) {
        for (const auto& kv : added_) {
          if (kv.first.size() > best && text.compare(i, kv.first.size(), kv.first) == 0) {
            best = kv.first.size();
            best_id = kv.second;
          }
        }
      }
    }
    if (best) {
      segs.push_back({i, i + best, true, best_id});
      i += best;
      continue;
    }
    size_t j = i;
    while (j < text.size()) {
      bool hit = false;
      if (has_added) {
        const auto c = static_cast<unsigned char>(text[j]);
        if (added_first_[c >> 6] & (1ULL << (c & 63))) {
          for (const auto& kv : added_) {
            if (text.compare(j, kv.first.size(), kv.first) == 0) {
              hit = true;
              break;
            }
          }
        }
      }
      if (hit) break;
      ++j;
    }
    segs.push_back({i, j, false, -1});
    i = j;
  }

  for (const auto& seg : segs) {
    if (seg.added) {
      ids.push_back(seg.id);
      continue;
    }
    std::u32string u32;
    unicode::utf8_to_u32(std::string(text.substr(seg.a, seg.b - seg.a)), u32);
    std::u32string normalized = unicode::nfc(u32);
    std::vector<std::pair<size_t, size_t>> pieces;
    pretokenize(normalized, pieces);
    for (const auto& piece : pieces) {
      std::string utf8;
      unicode::u32_to_utf8(normalized.substr(piece.first, piece.second - piece.first), utf8);
      std::vector<int32_t> seq;
      seq.reserve(utf8.size());
      for (unsigned char c : utf8) {
        const int32_t id = byte_ids_[static_cast<size_t>(c)];
        if (id < 0) {
          throw std::runtime_error("byte-level token missing from vocab for byte " +
                                   std::to_string(static_cast<int>(c)));
        }
        seq.push_back(id);
      }
      while (seq.size() > 1) {
        uint64_t best = 0;  // (rank + 1) | (merged << 32); the lowest rank wins
        size_t best_i = SIZE_MAX;
        for (size_t k = 0; k + 1 < seq.size(); ++k) {
          const uint64_t hit = merge_.find(pair_key(seq[k], seq[k + 1]));
          if (hit == 0) continue;
          const uint32_t rank = static_cast<uint32_t>(hit) - 1;
          if (best == 0 || rank < static_cast<uint32_t>(best) - 1) {
            best = hit;
            best_i = k;
          }
        }
        if (best_i == SIZE_MAX) break;
        seq[best_i] = static_cast<int32_t>(best >> 32);
        seq.erase(seq.begin() + static_cast<long>(best_i) + 1);
      }
      ids.insert(ids.end(), seq.begin(), seq.end());
    }
  }
  return ids;
}

}  // namespace fornace_voice
