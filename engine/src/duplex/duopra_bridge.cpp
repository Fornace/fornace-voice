#include "duplex/duopra_bridge.h"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "common/json.h"
#include "common/util.h"
#include "text/unicode.h"

namespace fornace_voice {
namespace {

constexpr const char* kOpenTag = "<think>";
constexpr const char* kCloseTag = "</think>";

void enable_nosigpipe(int fd) {
#ifdef SO_NOSIGPIPE
  int one = 1;
  (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#else
  (void)fd;
#endif
}

std::string trim_whitespace(const std::string& s) {
  size_t a = 0;
  size_t b = s.size();
  while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  return s.substr(a, b - a);
}

// Clean markdown links [label](url) -> label, drop fenced code blocks, and strip
// markdown formatting (*, `, #, _) while preserving all UTF-8 Latin/CJK/Hangul.
std::string strip_markdown_inline(const std::string& s) {
  std::string no_links;
  no_links.reserve(s.size());
  for (size_t i = 0; i < s.size();) {
    if (i + 2 < s.size() && s[i] == '`' && s[i + 1] == '`' && s[i + 2] == '`') {
      const size_t end = s.find("```", i + 3);
      i = (end == std::string::npos) ? s.size() : (end + 3);
      continue;
    }
    if (s[i] == '[') {
      const size_t close_br = s.find(']', i + 1);
      if (close_br != std::string::npos && close_br + 1 < s.size() && s[close_br + 1] == '(') {
        const size_t close_par = s.find(')', close_br + 2);
        if (close_par != std::string::npos) {
          no_links.append(s, i + 1, close_br - (i + 1));
          i = close_par + 1;
          continue;
        }
      }
    }
    no_links.push_back(s[i++]);
  }

  std::string out;
  out.reserve(no_links.size());
  bool prev_space = false;
  for (size_t i = 0; i < no_links.size(); ++i) {
    const unsigned char uc = static_cast<unsigned char>(no_links[i]);
    if (uc == '*' || uc == '`' || uc == '#') continue;
    if (uc == '_' &&
        (i == 0 || std::isspace(static_cast<unsigned char>(no_links[i - 1])) ||
         i + 1 == no_links.size() || std::isspace(static_cast<unsigned char>(no_links[i + 1])))) {
      continue;
    }
    if (uc == '\r' || uc == '\n' || uc == '\t' || uc == ' ') {
      if (!prev_space && !out.empty()) {
        out.push_back(' ');
        prev_space = true;
      }
      continue;
    }
    out.push_back(static_cast<char>(uc));
    prev_space = false;
  }
  return trim_whitespace(out);
}

bool is_cjk_cp(char32_t c) {
  return (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3041 && c <= 0x309F) ||
         (c >= 0x30A1 && c <= 0x30FF) || (c >= 0xAC00 && c <= 0xD7A3);
}

bool is_sentence_end_cp(char32_t c) {
  return c == U'.' || c == U'!' || c == U'?' || c == U';' || c == U':' ||
         c == U'\u3002' || c == U'\uFF01' || c == U'\uFF1F' ||  // 。！？
         c == U'\uFF1B' || c == U'\uFF1A' || c == U'\u2026';    // ；：…
}

bool is_clause_comma_cp(char32_t c) {
  return c == U',' || c == U'\u3001' || c == U'\uFF0C';  // , 、 ，
}

bool is_closer_cp(char32_t c) {
  return c == U'"' || c == U'\'' || c == U')' || c == U']' ||
         c == U'\u00BB' || c == U'\u201D' || c == U'\u2019' ||  // » ” ’
         c == U'\u300D' || c == U'\u300F' || c == U'\uFF09';    // 」 』 ）
}

// Spoken-length units matching text/segment.cpp: 1 CJK char = 1 unit, 1 word = 2 units.
int spoken_units(const std::u32string& u, size_t n) {
  int units = 0;
  bool in_word = false;
  for (size_t i = 0; i < n; ++i) {
    const char32_t c = u[i];
    if (is_cjk_cp(c)) {
      in_word = false;
      units += 1;
    } else if (unicode::is_L(c) || unicode::is_N(c)) {
      if (!in_word) {
        in_word = true;
        units += 2;
      }
    } else if (c != U'\'' && c != U'\u2019') {
      in_word = false;
    }
  }
  return units;
}

std::string load_token_file(const std::string& raw_path) {
  if (raw_path.empty()) return "";
  std::string path = raw_path;
  if (!path.empty() && path[0] == '~') {
    const char* home = std::getenv("HOME");
    if (home) path = std::string(home) + path.substr(1);
  }
  std::ifstream f(path);
  if (!f) {
    throw std::runtime_error("DuopraBridge: cannot open bearer token file: " + path);
  }
  std::string tok;
  std::getline(f, tok);
  return trim_whitespace(tok);
}

bool send_all_timeout(int fd, const char* data, size_t len, int timeout_ms) {
  size_t off = 0;
  while (off < len) {
    pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLOUT;
    const int rc = ::poll(&pfd, 1, timeout_ms);
    if (rc < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (rc == 0) return false;
    const ssize_t n = ::send(fd, data + off, len - off, 0);
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (n == 0) return false;
    off += static_cast<size_t>(n);
  }
  return true;
}

ssize_t recv_some_timeout(int fd, char* buf, size_t cap, int timeout_ms) {
  while (true) {
    pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN;
    const int rc = ::poll(&pfd, 1, timeout_ms);
    if (rc < 0) {
      if (errno == EINTR) continue;
      return -1;
    }
    if (rc == 0) return -2;  // timeout
    const ssize_t n = ::recv(fd, buf, cap, 0);
    if (n < 0 && errno == EINTR) continue;
    return n;
  }
}

std::string lower_ascii(const std::string& s) {
  std::string out = s;
  for (char& c : out) {
    if (static_cast<unsigned char>(c) < 128) {
      c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
  }
  return out;
}

}  // namespace

// ---------------------------------------------------------------------------
// StreamingThinkFilter
// ---------------------------------------------------------------------------

void StreamingThinkFilter::reset() {
  in_think_ = false;
  pending_.clear();
}

std::string StreamingThinkFilter::push(const std::string& delta) {
  pending_ += delta;
  std::string out;

  while (!pending_.empty()) {
    if (!in_think_) {
      const size_t pos = pending_.find(kOpenTag);
      if (pos != std::string::npos) {
        out.append(pending_, 0, pos);
        pending_.erase(0, pos + std::strlen(kOpenTag));
        in_think_ = true;
        continue;
      }
      // Keep any trailing suffix that could be a prefix of "<think>".
      size_t keep = 0;
      const size_t tag_len = std::strlen(kOpenTag);
      const size_t max_check = std::min(pending_.size(), tag_len - 1);
      for (size_t k = max_check; k > 0; --k) {
        if (pending_.compare(pending_.size() - k, k, kOpenTag, k) == 0) {
          keep = k;
          break;
        }
      }
      out.append(pending_, 0, pending_.size() - keep);
      pending_.erase(0, pending_.size() - keep);
      break;
    } else {
      const size_t pos = pending_.find(kCloseTag);
      if (pos != std::string::npos) {
        pending_.erase(0, pos + std::strlen(kCloseTag));
        in_think_ = false;
        continue;
      }
      // Discard everything inside <think> except a possible prefix of "</think>".
      size_t keep = 0;
      const size_t tag_len = std::strlen(kCloseTag);
      const size_t max_check = std::min(pending_.size(), tag_len - 1);
      for (size_t k = max_check; k > 0; --k) {
        if (pending_.compare(pending_.size() - k, k, kCloseTag, k) == 0) {
          keep = k;
          break;
        }
      }
      pending_.erase(0, pending_.size() - keep);
      break;
    }
  }
  return out;
}

std::string StreamingThinkFilter::flush() {
  std::string out;
  if (!in_think_) out = pending_;
  pending_.clear();
  in_think_ = false;
  return out;
}

// ---------------------------------------------------------------------------
// SpokenClauseAccumulator
// ---------------------------------------------------------------------------

void SpokenClauseAccumulator::reset() { buf_.clear(); }

// Returns the length of the longest complete UTF-8 prefix of s so multi-byte
// characters split across SSE token chunks (e.g. byte-level BPE for CJK/umlauts)
// are carried intact into the next chunk instead of becoming U+FFFD mojibake.
size_t complete_utf8_prefix_len(const std::string& s) {
  const size_t n = s.size();
  if (n == 0) return 0;
  // Walk back at most 3 continuation bytes (10xxxxxx) to locate the last lead byte.
  size_t i = n;
  size_t back = 0;
  while (i > 0 && back < 4 && (static_cast<unsigned char>(s[i - 1]) & 0xC0u) == 0x80u) {
    --i;
    ++back;
  }
  if (i == 0) return n;  // lone continuation bytes: let decoder handle
  const unsigned char lead = static_cast<unsigned char>(s[i - 1]);
  size_t expected = 1;
  if (lead < 0x80u) expected = 1;
  else if ((lead & 0xE0u) == 0xC0u) expected = 2;
  else if ((lead & 0xF0u) == 0xE0u) expected = 3;
  else if ((lead & 0xF8u) == 0xF0u) expected = 4;
  else return n;
  const size_t have = n - (i - 1);
  return (have < expected) ? (i - 1) : n;
}

void SpokenClauseAccumulator::push(const std::string& text, std::vector<std::string>& out_clauses) {
  if (text.empty()) return;
  buf_ += text;

  const size_t valid_len = complete_utf8_prefix_len(buf_);
  if (valid_len == 0) return;
  const std::string tail_incomplete = buf_.substr(valid_len);

  std::u32string u;
  unicode::utf8_to_u32(buf_.substr(0, valid_len), u);

  while (!u.empty()) {
    size_t cut = std::u32string::npos;
    bool in_fence = false;
    bool in_link_url = false;
    for (size_t i = 0; i < u.size(); ++i) {
      const char32_t c = u[i];
      if (i + 2 < u.size() && c == U'`' && u[i + 1] == U'`' && u[i + 2] == U'`') {
        in_fence = !in_fence;
        i += 2;
        continue;
      }
      if (in_fence) continue;
      if (c == U']' && i + 1 < u.size() && u[i + 1] == U'(') {
        in_link_url = true;
        ++i;
        continue;
      }
      if (in_link_url) {
        if (c == U')') in_link_url = false;
        continue;
      }
      if (is_sentence_end_cp(c)) {
        if (c == U'.' && i > 0 && u[i - 1] >= U'0' && u[i - 1] <= U'9') {
          if (i + 1 >= u.size()) break;
          if (u[i + 1] >= U'0' && u[i + 1] <= U'9') continue;
        }
        size_t end = i + 1;
        while (end < u.size() && is_closer_cp(u[end])) ++end;
        // Wait if a closing quote/bracket may arrive in the next delta right after ASCII punct?
        // Only hold if the buffer ended with whitespace-less opener; otherwise emit immediately.
        cut = end;
        break;
      }
      if (is_clause_comma_cp(c)) {
        if (c == U',' && i > 0 && i + 1 < u.size() &&
            u[i - 1] >= U'0' && u[i - 1] <= U'9' && u[i + 1] >= U'0' && u[i + 1] <= U'9') {
          continue;  // European decimal like 3,14
        }
        if (spoken_units(u, i + 1) >= 14) {
          cut = i + 1;
          break;
        }
      }
    }
    if (cut == std::u32string::npos) break;
    std::string raw_piece;
    unicode::u32_to_utf8(std::u32string(u.begin(), u.begin() + static_cast<long>(cut)), raw_piece);
    u.erase(u.begin(), u.begin() + static_cast<long>(cut));
    std::string piece = strip_markdown_inline(raw_piece);
    if (!piece.empty()) out_clauses.push_back(std::move(piece));
  }
  std::string rem_utf8;
  unicode::u32_to_utf8(u, rem_utf8);
  buf_ = rem_utf8 + tail_incomplete;
}

void SpokenClauseAccumulator::flush(std::vector<std::string>& out_clauses) {
  std::string piece = strip_markdown_inline(buf_);
  buf_.clear();
  if (!piece.empty()) out_clauses.push_back(std::move(piece));
}

// ---------------------------------------------------------------------------
// DuopraBridge
// ---------------------------------------------------------------------------

bool DuopraBridge::is_loopback_host(const std::string& host) {
  return host == "127.0.0.1" || host == "localhost" || host == "::1";
}

DuopraBridge::~DuopraBridge() { stop(); }

void DuopraBridge::start(const DuopraConfig& cfg) {
  stop();
  if (!is_loopback_host(cfg.host)) {
    throw std::invalid_argument("DuopraBridge: backend host must be loopback (got '" + cfg.host + "')");
  }
  if (cfg.enable_jev_router && !is_loopback_host(cfg.jev_host)) {
    throw std::invalid_argument("DuopraBridge: jev_host must be loopback");
  }
  if (cfg.port <= 0 || cfg.port > 65535) {
    throw std::invalid_argument("DuopraBridge: invalid backend port");
  }
  cfg_ = cfg;
  bearer_token_ = load_token_file(cfg_.bearer_token_file);
  running_.store(true, std::memory_order_release);
  worker_ = std::thread(&DuopraBridge::worker_loop, this);
}

void DuopraBridge::stop() {
  if (!running_.exchange(false, std::memory_order_acq_rel)) return;
  turn_epoch_.fetch_add(1, std::memory_order_acq_rel);
  shutdown_active_fd();
  {
    std::lock_guard<std::mutex> lk(req_mu_);
    req_queue_.clear();
  }
  req_cv_.notify_all();
  if (worker_.joinable()) worker_.join();
  {
    std::lock_guard<std::mutex> lk(out_mu_);
    out_queue_.clear();
  }
}

uint64_t DuopraBridge::submit_turn(const std::string& user_text) {
  const uint64_t epoch = turn_epoch_.fetch_add(1, std::memory_order_acq_rel) + 1;
  shutdown_active_fd();
  {
    std::lock_guard<std::mutex> lk(out_mu_);
    out_queue_.clear();
  }
  {
    std::lock_guard<std::mutex> lk(req_mu_);
    req_queue_.clear();  // Always supersede stale queued turns
    req_queue_.push_back(PendingTurn{epoch, user_text});
  }
  req_cv_.notify_one();
  return epoch;
}

uint64_t DuopraBridge::on_barge_in() {
  const uint64_t epoch = turn_epoch_.fetch_add(1, std::memory_order_acq_rel) + 1;
  shutdown_active_fd();
  {
    std::lock_guard<std::mutex> lk(req_mu_);
    req_queue_.clear();
  }
  {
    std::lock_guard<std::mutex> lk(out_mu_);
    out_queue_.clear();
  }
  return epoch;
}

bool DuopraBridge::poll_injection(DuopraInjection& out) {
  const uint64_t cur = turn_epoch_.load(std::memory_order_acquire);
  std::lock_guard<std::mutex> lk(out_mu_);
  while (!out_queue_.empty()) {
    DuopraInjection front = std::move(out_queue_.front());
    out_queue_.pop_front();
    if (front.turn_epoch != cur) continue;  // discard stale turn
    out = std::move(front);
    return true;
  }
  return false;
}

void DuopraBridge::push_injection(DuopraInjection inj) {
  if (inj.turn_epoch != turn_epoch_.load(std::memory_order_acquire)) return;
  std::lock_guard<std::mutex> lk(out_mu_);
  out_queue_.push_back(std::move(inj));
}

void DuopraBridge::set_active_fd(int fd) {
  std::lock_guard<std::mutex> lk(fd_mu_);
  active_fd_ = fd;
}

void DuopraBridge::shutdown_active_fd() {
  std::lock_guard<std::mutex> lk(fd_mu_);
  if (active_fd_ >= 0) {
    ::shutdown(active_fd_, SHUT_RDWR);
  }
}

void DuopraBridge::release_active_fd() {
  int fd = -1;
  {
    std::lock_guard<std::mutex> lk(fd_mu_);
    fd = active_fd_;
    active_fd_ = -1;
  }
  if (fd >= 0) {
    ::close(fd);
  }
}

int DuopraBridge::connect_loopback(const std::string& host, int port, int timeout_ms,
                                   std::string& err) {
  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  addrinfo* res = nullptr;
  const std::string port_str = std::to_string(port);
  const int gai = ::getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res);
  if (gai != 0 || !res) {
    err = std::string("getaddrinfo failed: ") + ::gai_strerror(gai);
    return -1;
  }

  int fd = -1;
  for (addrinfo* p = res; p != nullptr; p = p->ai_next) {
    fd = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
    if (fd < 0) continue;
    enable_nosigpipe(fd);

    const int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags >= 0) ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
    const int rc = ::connect(fd, p->ai_addr, p->ai_addrlen);
    if (rc == 0) {
      if (flags >= 0) ::fcntl(fd, F_SETFL, flags);
      break;
    }
    if (errno == EINPROGRESS) {
      pollfd pfd{};
      pfd.fd = fd;
      pfd.events = POLLOUT;
      const int prc = ::poll(&pfd, 1, timeout_ms);
      int so_err = 0;
      socklen_t slen = sizeof(so_err);
      if (prc > 0 && ::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &slen) == 0 && so_err == 0) {
        if (flags >= 0) ::fcntl(fd, F_SETFL, flags);
        break;
      }
    }
    ::close(fd);
    fd = -1;
  }
  ::freeaddrinfo(res);
  if (fd < 0) {
    err = "connect(" + host + ":" + port_str + ") failed";
  }
  return fd;
}

bool DuopraBridge::jev_needs_backend(const std::string& user_text, uint64_t epoch) {
  if (!cfg_.enable_jev_router) return true;
  if (epoch != turn_epoch_.load(std::memory_order_acquire)) return false;

  std::string err;
  int fd = connect_loopback(cfg_.jev_host, cfg_.jev_port, cfg_.jev_timeout_ms, err);
  if (fd < 0) {
    // If sc11_jev isn't running, fail open to the grounded backend rather than dropping the query.
    return true;
  }
  set_active_fd(fd);

  std::ostringstream body;
  body << "{\"prompt\":\"" << json_escape(user_text)
       << "\",\"candidates\":[\"chitchat_backchannel\",\"grounded_answer_or_tool\"]}";
  const std::string payload = body.str();

  std::ostringstream req;
  req << "POST /v1/systemone HTTP/1.1\r\n"
      << "Host: " << cfg_.jev_host << ":" << cfg_.jev_port << "\r\n"
      << "Content-Type: application/json\r\n"
      << "Content-Length: " << payload.size() << "\r\n"
      << "Connection: close\r\n\r\n"
      << payload;
  const std::string req_str = req.str();

  bool need_backend = true;
  if (send_all_timeout(fd, req_str.data(), req_str.size(), cfg_.jev_timeout_ms)) {
    std::string resp;
    char buf[2048];
    while (epoch == turn_epoch_.load(std::memory_order_acquire)) {
      const ssize_t n = recv_some_timeout(fd, buf, sizeof(buf), cfg_.jev_timeout_ms);
      if (n <= 0) break;
      resp.append(buf, static_cast<size_t>(n));
      if (resp.size() > 65536) break;
    }
    const size_t sep = resp.find("\r\n\r\n");
    if (sep != std::string::npos) {
      std::string jerr;
      auto j = Json::parse(resp.substr(sep + 4), jerr);
      if (j && j->is_obj()) {
        if ((*j)["selected"].is_str()) {
          need_backend = ((*j)["selected"].str != "chitchat_backchannel");
        } else if ((*j)["best_index"].is_num()) {
          need_backend = ((*j)["best_index"].int_value() != 0);
        }
      }
    }
  }
  release_active_fd();
  return need_backend;
}

void DuopraBridge::run_chat_completion(const PendingTurn& turn) {
  const double t0 = now_ms();
  if (turn.epoch != turn_epoch_.load(std::memory_order_acquire)) return;
  if (!jev_needs_backend(turn.user_text, turn.epoch)) {
    DuopraInjection done;
    done.turn_epoch = turn.epoch;
    done.is_final = true;
    done.latency_ms = now_ms() - t0;
    push_injection(std::move(done));
    return;
  }

  std::string err;
  const int fd = connect_loopback(cfg_.host, cfg_.port, cfg_.connect_timeout_ms, err);
  if (fd < 0) {
    DuopraInjection fail;
    fail.turn_epoch = turn.epoch;
    fail.is_final = true;
    fail.is_error = true;
    fail.error_msg = err;
    fail.latency_ms = now_ms() - t0;
    push_injection(std::move(fail));
    return;
  }
  set_active_fd(fd);

  // Build OpenAI-compatible POST /v1/chat/completions payload (works identically
  // on both sc11_serve and Eugeny native server).
  std::ostringstream body;
  body << "{\"model\":\"" << json_escape(cfg_.model) << "\","
       << "\"stream\":true,"
       << "\"max_tokens\":" << cfg_.max_tokens << ","
       << "\"temperature\":" << cfg_.temperature << ","
       << "\"messages\":[";
  body << "{\"role\":\"system\",\"content\":\"" << json_escape(cfg_.system_prompt) << "\"}";
  for (const auto& h : history_) {
    body << ",{\"role\":\"" << json_escape(h.role) << "\",\"content\":\""
         << json_escape(h.content) << "\"}";
  }
  body << ",{\"role\":\"user\",\"content\":\"" << json_escape(turn.user_text) << "\"}]}";
  const std::string payload = body.str();

  std::ostringstream req;
  req << "POST /v1/chat/completions HTTP/1.1\r\n"
      << "Host: " << cfg_.host << ":" << cfg_.port << "\r\n"
      << "Content-Type: application/json\r\n"
      << "Accept: text/event-stream\r\n";
  if (!bearer_token_.empty()) {
    req << "Authorization: Bearer " << bearer_token_ << "\r\n";
  }
  req << "Content-Length: " << payload.size() << "\r\n"
      << "Connection: close\r\n\r\n"
      << payload;
  const std::string req_str = req.str();

  if (!send_all_timeout(fd, req_str.data(), req_str.size(), cfg_.connect_timeout_ms)) {
    release_active_fd();
    if (turn.epoch == turn_epoch_.load(std::memory_order_acquire)) {
      DuopraInjection fail;
      fail.turn_epoch = turn.epoch;
      fail.is_final = true;
      fail.is_error = true;
      fail.error_msg = "DuopraBridge: HTTP request write failed";
      fail.latency_ms = now_ms() - t0;
      push_injection(std::move(fail));
    }
    return;
  }

  StreamingThinkFilter think_filter;
  SpokenClauseAccumulator clause_acc;
  std::string full_assistant;
  std::string raw_buf;
  bool headers_parsed = false;
  bool is_sse = false;
  bool is_chunked = false;
  int http_status = 0;
  std::string body_accum;
  std::string sse_line_buf;
  // Incremental HTTP/1.1 chunked-transfer decoder state so chunked SSE streams
  // emit clauses immediately on arrival rather than waiting for EOF.
  std::string chunk_wire_buf;
  size_t chunk_rem = 0;
  bool chunk_expect_crlf = false;
  bool chunk_eof = false;

  auto emit_clauses = [&](const std::vector<std::string>& clauses) {
    for (const auto& c : clauses) {
      if (turn.epoch != turn_epoch_.load(std::memory_order_acquire)) return;
      if (!full_assistant.empty()) full_assistant += " ";
      full_assistant += c;
      DuopraInjection inj;
      inj.turn_epoch = turn.epoch;
      inj.text = c;
      inj.is_final = false;
      inj.latency_ms = now_ms() - t0;
      push_injection(std::move(inj));
    }
  };

  auto handle_sse_line = [&](const std::string& line) -> bool {
    std::string trimmed = trim_whitespace(line);
    if (trimmed.empty() || trimmed[0] == ':') return false;
    if (trimmed.compare(0, 5, "data:") != 0) return false;
    std::string data = trim_whitespace(trimmed.substr(5));
    if (data == "[DONE]") return true;
    std::string jerr;
    auto j = Json::parse(data, jerr);
    if (!j || !j->is_obj() || !(*j)["choices"].is_arr()) return false;
    const auto& choices = (*j)["choices"];
    if (choices.arr.empty()) return false;
    const auto& c0 = choices[0];
    if (c0.is_obj() && c0["delta"].is_obj()) {
      const auto& delta = c0["delta"];
      if (delta["content"].is_str()) {
        std::string clean = think_filter.push(delta["content"].str);
        std::vector<std::string> clauses;
        clause_acc.push(clean, clauses);
        emit_clauses(clauses);
      }
    }
    return false;
  };

  auto feed_decoded_body = [&](const std::string& bytes, bool& done_sse_out) {
    if (is_sse) {
      sse_line_buf += bytes;
      size_t nl = 0;
      while ((nl = sse_line_buf.find('\n')) != std::string::npos) {
        std::string line = sse_line_buf.substr(0, nl);
        sse_line_buf.erase(0, nl + 1);
        if (handle_sse_line(line)) {
          done_sse_out = true;
          break;
        }
      }
    } else {
      body_accum += bytes;
    }
  };

  auto decode_chunks_incremental = [&](const std::string& incoming, bool& done_sse_out) {
    chunk_wire_buf += incoming;
    while (!chunk_eof && !done_sse_out) {
      if (chunk_expect_crlf) {
        if (chunk_wire_buf.size() < 2) break;
        chunk_wire_buf.erase(0, 2);
        chunk_expect_crlf = false;
      }
      if (chunk_rem == 0) {
        const size_t crlf = chunk_wire_buf.find("\r\n");
        if (crlf == std::string::npos) break;
        const std::string hex_sz = trim_whitespace(chunk_wire_buf.substr(0, crlf));
        chunk_wire_buf.erase(0, crlf + 2);
        chunk_rem = std::strtoull(hex_sz.c_str(), nullptr, 16);
        if (chunk_rem == 0) {
          chunk_eof = true;
          break;
        }
      }
      if (chunk_wire_buf.empty()) break;
      const size_t take = std::min(chunk_rem, chunk_wire_buf.size());
      std::string slice = chunk_wire_buf.substr(0, take);
      chunk_wire_buf.erase(0, take);
      chunk_rem -= take;
      if (chunk_rem == 0) chunk_expect_crlf = true;
      feed_decoded_body(slice, done_sse_out);
    }
  };

  char buf[4096];
  bool done_sse = false;
  bool transport_err = false;
  std::string transport_err_msg;

  while (running_.load(std::memory_order_acquire) &&
         turn.epoch == turn_epoch_.load(std::memory_order_acquire) && !done_sse && !chunk_eof) {
    const ssize_t n = recv_some_timeout(fd, buf, sizeof(buf), cfg_.read_timeout_ms);
    if (n == -2) {
      transport_err = true;
      transport_err_msg = "DuopraBridge: backend read timeout";
      break;
    }
    if (n < 0) {
      if (turn.epoch == turn_epoch_.load(std::memory_order_acquire)) {
        transport_err = true;
        transport_err_msg = std::string("DuopraBridge: recv failed: ") + std::strerror(errno);
      }
      break;
    }
    if (n == 0) break;  // clean EOF
    raw_buf.append(buf, static_cast<size_t>(n));

    if (!headers_parsed) {
      const size_t sep = raw_buf.find("\r\n\r\n");
      if (sep == std::string::npos) continue;
      const std::string hdrs = raw_buf.substr(0, sep);
      raw_buf.erase(0, sep + 4);
      headers_parsed = true;

      // Parse status code from first line: "HTTP/1.1 200 OK"
      const size_t sp1 = hdrs.find(' ');
      if (sp1 != std::string::npos) {
        http_status = std::atoi(hdrs.c_str() + sp1 + 1);
      }
      const std::string low_hdrs = lower_ascii(hdrs);
      is_sse = (low_hdrs.find("text/event-stream") != std::string::npos);
      is_chunked = (low_hdrs.find("transfer-encoding: chunked") != std::string::npos);
    }

    if (http_status != 200) {
      body_accum += raw_buf;
      raw_buf.clear();
      continue;
    }

    if (!raw_buf.empty()) {
      std::string slice;
      slice.swap(raw_buf);
      if (is_chunked) {
        decode_chunks_incremental(slice, done_sse);
      } else {
        feed_decoded_body(slice, done_sse);
      }
    }
  }
  release_active_fd();

  if (turn.epoch != turn_epoch_.load(std::memory_order_acquire)) {
    return;  // Barge-in invalidated this turn: discard everything cleanly.
  }

  if (transport_err || !headers_parsed || http_status != 200) {
    DuopraInjection fail;
    fail.turn_epoch = turn.epoch;
    fail.is_final = true;
    fail.is_error = true;
    fail.error_msg = transport_err
                         ? transport_err_msg
                         : ("DuopraBridge: HTTP status " + std::to_string(http_status));
    fail.latency_ms = now_ms() - t0;
    push_injection(std::move(fail));
    return;
  }

  if (is_sse && !sse_line_buf.empty() && !done_sse) {
    handle_sse_line(sse_line_buf);
  } else if (!is_sse && !body_accum.empty()) {
    std::string jerr;
    auto j = Json::parse(body_accum, jerr);
    if (j && j->is_obj() && (*j)["choices"].is_arr()) {
      const auto& choices = (*j)["choices"];
      if (!choices.arr.empty()) {
        const auto& c0 = choices[0];
        if (c0.is_obj() && c0["message"].is_obj() && c0["message"]["content"].is_str()) {
          std::string clean = think_filter.push(c0["message"]["content"].str);
          std::vector<std::string> clauses;
          clause_acc.push(clean, clauses);
          emit_clauses(clauses);
        }
      }
    }
  }

  // Flush trailing clean text and emit final clause marker.
  {
    std::vector<std::string> tail;
    clause_acc.push(think_filter.flush(), tail);
    clause_acc.flush(tail);
    emit_clauses(tail);
  }

  if (turn.epoch == turn_epoch_.load(std::memory_order_acquire)) {
    if (!full_assistant.empty()) {
      history_.push_back({"user", turn.user_text});
      history_.push_back({"assistant", full_assistant});
      while (history_.size() > cfg_.max_history_turns * 2) {
        history_.erase(history_.begin(), history_.begin() + 2);
      }
    }
    DuopraInjection done;
    done.turn_epoch = turn.epoch;
    done.is_final = true;
    done.latency_ms = now_ms() - t0;
    push_injection(std::move(done));
  }
}

void DuopraBridge::worker_loop() {
  while (running_.load(std::memory_order_acquire)) {
    PendingTurn next;
    {
      std::unique_lock<std::mutex> lk(req_mu_);
      req_cv_.wait(lk, [&] {
        return !running_.load(std::memory_order_acquire) || !req_queue_.empty();
      });
      if (!running_.load(std::memory_order_acquire)) break;
      next = std::move(req_queue_.front());
      req_queue_.pop_front();
    }
    if (next.epoch != turn_epoch_.load(std::memory_order_acquire)) continue;
    run_chat_completion(next);
  }
}

}  // namespace fornace_voice

// ---------------------------------------------------------------------------
// C99 ABI wrapper (fv_duopra_*)
// ---------------------------------------------------------------------------

struct fv_duopra_bridge {
  fornace_voice::DuopraBridge impl;
  fornace_voice::DuopraInjection last;
};

extern "C" fv_duopra_config_t fv_duopra_config_default(fv_duopra_backend_t backend) {
  fv_duopra_config_t c{};
  c.backend = backend;
  c.host = "127.0.0.1";
  c.port = (backend == FV_DUOPRA_BACKEND_EUGENY) ? 8000 : 8089;
  c.model = (backend == FV_DUOPRA_BACKEND_EUGENY) ? "eugeny" : "scintilla-direct";
  c.system_prompt = nullptr;
  c.bearer_token_file = (backend == FV_DUOPRA_BACKEND_EUGENY)
                            ? "~/.config/eugeny/serve.token"
                            : nullptr;
  c.enable_jev_router = 0;
  c.jev_host = "127.0.0.1";
  c.jev_port = 8129;
  c.max_tokens = 256;
  c.temperature = 0.2f;
  c.connect_timeout_ms = 500;
  c.read_timeout_ms = 8000;
  return c;
}

extern "C" fv_duopra_bridge_t* fv_duopra_create(const fv_duopra_config_t* cfg,
                                                  char* err_buf, size_t err_cap) {
  const fv_duopra_config_t c =
      cfg ? *cfg : fv_duopra_config_default(FV_DUOPRA_BACKEND_SCINTILLA);
  auto* br = new fv_duopra_bridge();
  try {
    fornace_voice::DuopraConfig d;
    d.backend = (c.backend == FV_DUOPRA_BACKEND_EUGENY) ? fornace_voice::DuopraBackendKind::kEugeny
                                                         : fornace_voice::DuopraBackendKind::kScintilla;
    d.host = (c.host && c.host[0]) ? c.host : "127.0.0.1";
    d.port = (c.port > 0) ? c.port : ((c.backend == FV_DUOPRA_BACKEND_EUGENY) ? 8000 : 8089);
    if (c.model && c.model[0]) {
      d.model = c.model;
    } else {
      d.model = (c.backend == FV_DUOPRA_BACKEND_EUGENY) ? "eugeny" : "scintilla-direct";
    }
    if (c.system_prompt && c.system_prompt[0]) d.system_prompt = c.system_prompt;
    if (c.bearer_token_file && c.bearer_token_file[0]) d.bearer_token_file = c.bearer_token_file;
    d.enable_jev_router = c.enable_jev_router != 0;
    if (c.jev_host && c.jev_host[0]) d.jev_host = c.jev_host;
    if (c.jev_port > 0) d.jev_port = c.jev_port;
    if (c.max_tokens > 0) d.max_tokens = c.max_tokens;
    if (c.temperature >= 0.0f) d.temperature = c.temperature;
    if (c.connect_timeout_ms > 0) d.connect_timeout_ms = c.connect_timeout_ms;
    if (c.read_timeout_ms > 0) d.read_timeout_ms = c.read_timeout_ms;
    br->impl.start(d);
    return br;
  } catch (const std::exception& e) {
    fornace_voice::set_err(err_buf, err_cap, e.what());
    delete br;
    return nullptr;
  }
}

extern "C" void fv_duopra_destroy(fv_duopra_bridge_t* br) { delete br; }

extern "C" uint64_t fv_duopra_submit_turn(fv_duopra_bridge_t* br, const char* user_utf8) {
  if (!br || !user_utf8) return 0;
  return br->impl.submit_turn(user_utf8);
}

extern "C" uint64_t fv_duopra_on_barge_in(fv_duopra_bridge_t* br) {
  if (!br) return 0;
  return br->impl.on_barge_in();
}

extern "C" int fv_duopra_poll_injection(fv_duopra_bridge_t* br, fv_duopra_injection_t* out) {
  if (!br || !out) return 0;
  if (!br->impl.poll_injection(br->last)) return 0;
  out->turn_epoch = br->last.turn_epoch;
  out->text = br->last.text.c_str();
  out->is_final = br->last.is_final ? 1 : 0;
  out->is_error = br->last.is_error ? 1 : 0;
  out->error_msg = br->last.error_msg.c_str();
  out->latency_ms = br->last.latency_ms;
  return 1;
}
