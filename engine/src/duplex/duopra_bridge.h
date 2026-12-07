// Duopra (arXiv:2611.25773) async frontend-backend dispatcher for Eugeny and
// Scintilla (sc11_serve + sc11_jev).
//
// Keeps the real-time duplex audio loop non-blocking: the frontend submits user
// text turns and receives short spoken clauses back, while a dedicated worker
// thread talks over loopback HTTP/1.1 + SSE to sc11_jev (fast intent router)
// and sc11_serve / Eugeny (grounded reasoning & tool execution). Barge-in
// bumps a monotonic turn epoch and shuts down any in-flight socket immediately
// so stale answers can never bleed into a new conversational turn.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "fornace_voice_bridge.h"

namespace fornace_voice {

enum class DuopraBackendKind : int {
  kScintilla = 0,  // 127.0.0.1:8089 (/v1/chat/completions) + optional sc11_jev :8129
  kEugeny = 1,     // 127.0.0.1:8000 (/v1/chat/completions, token ~/.config/eugeny/serve.token)
};

struct DuopraConfig {
  DuopraBackendKind backend = DuopraBackendKind::kScintilla;
  std::string host = "127.0.0.1";
  int port = 8089;                  // 8089 for sc11_serve, 8000 for Eugeny
  std::string model = "scintilla-direct";
  std::string system_prompt =
      "You are the grounded reasoning backend of a live multilingual full-duplex "
      "voice assistant. Reply concisely in the user's language using short natural "
      "spoken sentences with no markdown or URLs.";
  std::string bearer_token_file;    // e.g. ~/.config/eugeny/serve.token (never logged)

  // Optional fast sc11_jev router (< 15 ms) before calling the full LLM backend.
  bool enable_jev_router = false;
  std::string jev_host = "127.0.0.1";
  int jev_port = 8129;
  int jev_timeout_ms = 250;

  int connect_timeout_ms = 500;
  int read_timeout_ms = 8000;
  int max_tokens = 256;
  float temperature = 0.2f;
  size_t max_history_turns = 8;
};

struct DuopraInjection {
  uint64_t turn_epoch = 0;
  std::string text;       // Clean spoken clause (no <think>, no markdown)
  bool is_final = false;  // True on the last clause of the turn
  bool is_error = false;
  std::string error_msg;
  double latency_ms = 0.0;
};

// Streaming <think>...</think> stripper and markdown cleaner safe across
// arbitrary UTF-8 / SSE chunk boundaries.
class StreamingThinkFilter {
 public:
  void reset();
  // Feeds a raw text delta and returns newly safe speakable text.
  std::string push(const std::string& delta);
  // Flushes buffered partial tag text at end-of-stream.
  std::string flush();

 private:
  bool in_think_ = false;
  std::string pending_;
};

// Splits streaming clean text into short natural spoken clauses for immediate
// injection into Haru-4B or fornace-voice.
class SpokenClauseAccumulator {
 public:
  void reset();
  void push(const std::string& text, std::vector<std::string>& out_clauses);
  void flush(std::vector<std::string>& out_clauses);

 private:
  std::string buf_;
};

class DuopraBridge {
 public:
  DuopraBridge() = default;
  ~DuopraBridge();

  DuopraBridge(const DuopraBridge&) = delete;
  DuopraBridge& operator=(const DuopraBridge&) = delete;

  void start(const DuopraConfig& cfg);
  void stop();

  // Enqueue a user utterance for async grounded backend resolution. Returns the
  // assigned monotonic turn epoch. Never blocks on network I/O.
  uint64_t submit_turn(const std::string& user_text);

  // Immediately cancel any in-flight backend request and flush stale queued
  // clauses when the user barges in. Returns the new turn epoch.
  uint64_t on_barge_in();

  // Non-blocking pop of the next ready spoken clause for the current epoch.
  bool poll_injection(DuopraInjection& out);

  // Utility: check if host is a loopback address.
  static bool is_loopback_host(const std::string& host);

  uint64_t current_epoch() const { return turn_epoch_.load(std::memory_order_acquire); }
  bool running() const { return running_.load(std::memory_order_acquire); }

 private:
  struct PendingTurn {
    uint64_t epoch = 0;
    std::string user_text;
  };

  struct HistoryEntry {
    std::string role;
    std::string content;
  };

  void worker_loop();
  bool jev_needs_backend(const std::string& user_text, uint64_t epoch);
  void run_chat_completion(const PendingTurn& turn);
  int connect_loopback(const std::string& host, int port, int timeout_ms, std::string& err);
  void set_active_fd(int fd);
  void shutdown_active_fd();
  void release_active_fd();
  void push_injection(DuopraInjection inj);

  DuopraConfig cfg_;
  std::string bearer_token_;

  std::atomic<bool> running_{false};
  std::atomic<uint64_t> turn_epoch_{0};
  std::mutex fd_mu_;
  int active_fd_ = -1;

  std::mutex req_mu_;
  std::condition_variable req_cv_;
  std::deque<PendingTurn> req_queue_;

  std::mutex out_mu_;
  std::deque<DuopraInjection> out_queue_;

  std::vector<HistoryEntry> history_;
  std::thread worker_;
};

}  // namespace fornace_voice
