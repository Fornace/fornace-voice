// Lm byte-level BPE tokenizer (tokenizer.json contract) of Fornace Voice 0.5B.
//
// NFC normalize -> split on added tokens -> GPT-2-style regex pre-tokenization ->
// byte-level BPE with the pinned merge ranks. add_special_tokens=False semantics:
// no template tokens are added, and special tokens written into the text map to
// their own ids.
//
// The pre-tokenizer reproduces the tokenizer.json Split regex
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|
//    ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// leftmost-alternative with the regex's own backtracking, on NFC-normalized text.
//
// Parsing the 10.9 MB tokenizer.json (151k vocab entries, 151k merges through a
// std::map<string, Json>) costs ~100 ms, which dominated the CLI's cold start.
// load() therefore keeps a compact binary form of exactly the three tables
// encode() needs - the 256 byte-level ids, the merge table and the added tokens -
// and matches it against the identity of tokenizer.json: its byte count and a
// checksum of its payload, never its mtime, because downloading the release from
// R2 rewrites the mtime on every machine while the bytes stay the same.
//
// Both files are read through mmap, so neither is copied through a stream and the
// fast path never allocates the 10.9 MB JSON.
//
// <model_dir>/tokenizer.bpe is the pre-baked cache that ships with a release.
// Nothing is ever written into the model directory: a cache that has to be built
// at run time goes to $TMPDIR/fornace-voice-bpe-<bytes>-<digest>.bin, and
// FORNACE_VOICE_BAKE_BPE=<path> writes the pre-baked form during release staging.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace fornace_voice {

class BpeTokenizer {
 public:
  // Maps tokenizer.json (or its validated binary cache beside it) and adopts the
  // tables. Never writes into the model directory.
  void load(const std::string& tokenizer_json_path);

  // Encodes text, recognizing added special tokens. Safe to call concurrently.
  std::vector<int32_t> encode(std::string_view text) const;

  // Binary-cache format (also the pre-baked form). Bumping either constant
  // invalidates every cache on disk.
  static constexpr char kCacheMagic[8] = {'F', 'B', 'P', 'E', 0, 0, 0, 2};
  // <model_dir>/tokenizer.bpe: read-only, shipped with a release.
  static constexpr const char* kBakedName = "tokenizer.bpe";
  // Environment variable naming a path to write the pre-baked cache to.
  static constexpr const char* kBakeEnv = "FORNACE_VOICE_BAKE_BPE";

 private:
  // Open-addressing merge table: pair key -> (rank + 1) | (merged id << 32).
  // A zero value marks an empty slot, so rank 0 stores 1. The arrays are stored
  // verbatim in the binary cache, so loading is one read and no rehashing.
  struct MergeTable {
    std::vector<uint64_t> keys;
    std::vector<uint64_t> vals;

    bool empty() const { return keys.empty(); }
    void clear() {
      keys.clear();
      vals.clear();
    }
    void build(const std::vector<uint64_t>& in_keys, const std::vector<uint64_t>& in_vals);
    // A cache is only adopted when its capacity is a power of two in [16, 1<<22].
    static bool usable_capacity(uint32_t capacity);
    // (rank + 1) | (merged id << 32), or 0 when the pair does not merge.
    uint64_t find(uint64_t key) const;
  };

  // Fills the tables from the text of tokenizer.json. Returns false and sets
  // `err` when the document cannot be used.
  bool load_json(const std::string& json_text, std::string& err);
  // Validates and adopts a binary cache. `require_source` demands that the cache
  // names this tokenizer.json; otherwise its own checksum is the only check.
  bool load_cache(const std::string& path, bool require_source);
  // Writes the binary cache; returns false when the path is not writable.
  bool write_cache(const std::string& path) const;

  std::array<int32_t, 256> byte_ids_{};                // GPT-2 byte -> token id (-1 = absent)
  std::array<uint64_t, 4> added_first_{};              // first-byte bitmap of added tokens
  std::unordered_map<std::string, int32_t> added_;
  MergeTable merge_;
  // Identity of the source tokenizer.json this tokenizer was built from.
  bool has_source_ = false;
  uint64_t source_bytes_ = 0;
  uint64_t source_digest_ = 0;
};

}  // namespace fornace_voice
