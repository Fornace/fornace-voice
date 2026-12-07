// Pure-CPU adversarial verification of the Haru-4B / Duopra / MeanFlow /
// H3 V3-CLEAN upgrades, C99 ABI safety, and all 8 fornace-voice languages
// (en, it, es, fr, de, ja, ko, zh).
//
// Runs strictly on CPU (mx::set_default_device(mx::Device::cpu)) so it never
// touches /tmp/fornace-gpu.lock.

#include <arpa/inet.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <mlx/device.h>
#include <mlx/mlx.h>

#include "check.h"
#include "common/dims.h"
#include "duplex/duopra_bridge.h"
#include "duplex/h3_lockstep.h"
#include "duplex/haru_bridge.h"
#include "model/aggregator.h"
#include "model/flow_dit.h"
#include "fornace_voice_bridge.h"
#include "fornace_voice_duplex.h"
#include "text/segment.h"

namespace {

using test::check;
constexpr double kPi = 3.14159265358979323846;

// Lock C99 ABI layout consumed via raw byte offsets from Swift (MacTalkDuplexAEC.swift).
static_assert(sizeof(fv_haru_config_t) == 44, "fv_haru_config_t size mismatch");
static_assert(offsetof(fv_haru_config_t, sample_rate) == 0);
static_assert(offsetof(fv_haru_config_t, output_sample_rate) == 4);
static_assert(offsetof(fv_haru_config_t, aec_block) == 8);
static_assert(offsetof(fv_haru_config_t, aec_partitions) == 12);
static_assert(offsetof(fv_haru_config_t, far_delay_samples) == 16);
static_assert(offsetof(fv_haru_config_t, auto_delay_estimate) == 20);
static_assert(offsetof(fv_haru_config_t, enable_residual_nlp) == 24);
static_assert(offsetof(fv_haru_config_t, residual_nlp_floor_db) == 28);
static_assert(offsetof(fv_haru_config_t, barge_in_confirm_grains) == 32);
static_assert(offsetof(fv_haru_config_t, backchannel_min_grains) == 36);
static_assert(offsetof(fv_haru_config_t, wire_big_endian) == 40);

static_assert(sizeof(fv_haru_stats_t) == 56, "fv_haru_stats_t size mismatch");
static_assert(offsetof(fv_haru_stats_t, aec_erle_db) == 0);
static_assert(offsetof(fv_haru_stats_t, block_erle_db) == 8);
static_assert(offsetof(fv_haru_stats_t, residual_rms_dbfs) == 12);
static_assert(offsetof(fv_haru_stats_t, far_rms_dbfs) == 16);
static_assert(offsetof(fv_haru_stats_t, double_talk) == 20);
static_assert(offsetof(fv_haru_stats_t, barge_in_triggered) == 24);
static_assert(offsetof(fv_haru_stats_t, estimated_delay_samples) == 28);
static_assert(offsetof(fv_haru_stats_t, state) == 32);

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed ? seed : 1) {}
  uint32_t next() {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<uint32_t>(s >> 33);
  }
  float uniform() { return (next() >> 8) * (1.0f / 16777216.0f) * 2.0f - 1.0f; }
};

std::vector<float> speech_like(int n, int sr, Rng& rng, double f0_hz = 170.0) {
  std::vector<float> out(static_cast<size_t>(n), 0.0f);
  double p1 = 0, p2 = 0, p3 = 0, p4 = 0, ph = 0;
  for (int i = 0; i < n; ++i) {
    const double t = static_cast<double>(i) / sr;
    const double voiced = 0.55 + 0.45 * std::sin(2.0 * kPi * 1.4 * t);
    const double syl = std::max(0.0, std::sin(2.0 * kPi * 3.0 * t));
    const double src = 0.7 * rng.uniform() + 0.3 * std::sin(ph);
    ph += 2.0 * kPi * f0_hz / sr;
    auto reson = [&](double& z1, double& z2, double r, double f) {
      const double w = 2.0 * kPi * f / sr;
      const double y = src + 2.0 * r * std::cos(w) * z1 - r * r * z2;
      z2 = z1;
      z1 = y;
      return y;
    };
    out[static_cast<size_t>(i)] =
        static_cast<float>((0.6 * reson(p1, p2, 0.96, 650.0) +
                            0.4 * reson(p3, p4, 0.93, 1200.0)) *
                           (0.4 + 0.6 * voiced) * (0.3 + 0.7 * syl));
  }
  float pk = 1e-9f;
  for (float v : out) pk = std::max(pk, std::fabs(v));
  for (float& v : out) v *= (0.45f / pk);
  return out;
}

std::vector<float> delayed_room_echo(const std::vector<float>& far, int bulk_delay, Rng& rng) {
  const int rir_len = 1600;
  std::vector<float> h(static_cast<size_t>(rir_len), 0.0f);
  const double decay = 6.9078 / (0.18 * 48000.0);
  double energy = 0.0;
  h[0] = 0.85f;
  energy += 0.85 * 0.85;
  for (int i = 1; i < rir_len; ++i) {
    const float v = static_cast<float>(0.25 * rng.uniform() * std::exp(-decay * i));
    h[static_cast<size_t>(i)] = v;
    energy += static_cast<double>(v) * v;
  }
  const double norm = 0.7 / std::sqrt(energy);
  for (float& v : h) v = static_cast<float>(v * norm);

  std::vector<float> out(far.size(), 0.0f);
  for (size_t n = 0; n < far.size(); ++n) {
    if (static_cast<int>(n) < bulk_delay) continue;
    const size_t base = n - static_cast<size_t>(bulk_delay);
    const size_t k = std::min(h.size(), base + 1);
    double acc = 0.0;
    for (size_t j = 0; j < k; ++j) acc += static_cast<double>(h[j]) * far[base - j];
    out[n] = static_cast<float>(acc);
  }
  return out;
}

// ---------------------------------------------------------------------------
// 0. C99 ABI & Swift-Interop Structural Guarantees
// ---------------------------------------------------------------------------

void test_abi_contracts() {
  std::printf("\n[0] C99 ABI & Swift-interop structural contracts\n");
  std::printf("  sizeof(fv_h3_chunk_t)=%zu bytes, offsetof(slot_mode)=%zu > offsetof(seed)=%zu\n",
              sizeof(fv_h3_chunk_t), offsetof(fvd_config_t, slot_mode),
              offsetof(fvd_config_t, seed));
  check(sizeof(fv_h3_chunk_t) < 1024,
        "fv_h3_chunk_t < 1 KB (zero stack bloat, safe for Swift value bridging)");
  check(sizeof(fv_h3_wire_header_t) == 64 && sizeof(fv_h3_wire_ack_t) == 24,
        "H3DP wire structs match fornace-engine h3_duplex_wire.h (64 B header, 24 B ack)");
  check(offsetof(fvd_config_t, slot_mode) > offsetof(fvd_config_t, seed),
        "fvd_config_t::slot_mode is strictly append-only after seed (zero ABI shift)");
}

// ---------------------------------------------------------------------------
// 1. 48 kHz AEC -> Haru-4B INT8 Bridge (Delay, ERLE, Irregular Blocks, Barge-In, Wire)
// ---------------------------------------------------------------------------

void test_haru_bridge() {
  std::printf("\n[1] 48 kHz AEC -> Haru-4B bridge (delay, ERLE, irregular blocks, barge-in, wire)\n");
  constexpr int sr = 48000;
  constexpr int bulk_delay = 1200;
  const int total_samples = 5 * sr;

  Rng far_rng(101), ir_rng(202), near_rng(303);
  std::vector<float> far = speech_like(total_samples, sr, far_rng, 180.0);
  std::vector<float> echo = delayed_room_echo(far, bulk_delay, ir_rng);
  std::vector<float> near = speech_like(total_samples, sr, near_rng, 130.0);

  const int est_lag = fornace_voice::HaruAecBridge::estimate_bulk_delay(
      far.data(), echo.data(), static_cast<size_t>(sr / 2), 4800);
  std::printf("  GCC-PHAT bulk-delay: true=%d, estimated=%d\n", bulk_delay, est_lag);
  check(std::abs(est_lag - bulk_delay) <= 8,
        "GCC-PHAT bulk-delay estimator locates speaker->mic lag within 8 samples");

  // Exercise irregular CoreAudio 480-sample (10 ms) blocks via pure C99 ABI!
  {
    char err[256] = {0};
    fv_haru_config_t ccfg = fv_haru_config_default();
    ccfg.auto_delay_estimate = 1;
    fv_haru_bridge_t* cbr = fv_haru_create(&ccfg, err, sizeof(err));
    check(cbr != nullptr, "C99 fv_haru_create succeeded");
    std::vector<float> out_buf(2048);
    size_t total_out = 0;
    fv_haru_stats_t st{};
    bool all_ok = true;
    for (int i = 0; i + 480 <= 3 * sr; i += 480) {
      size_t got = 0;
      if (fv_haru_process_mic(cbr, echo.data() + i, far.data() + i, 480,
                               out_buf.data(), out_buf.size(), &got, &st, err, sizeof(err)) != 1) {
        all_ok = false;
      }
      total_out += got;
    }
    check(all_ok, "C99 fv_haru_process_mic handled 300 consecutive 480-sample CoreAudio blocks");
    std::printf("  480-sample irregular CoreAudio stream: out=%zu, erle=%.2f dB, delay=%d\n",
                total_out, st.aec_erle_db, st.estimated_delay_samples);
    check(total_out >= static_cast<size_t>(3 * sr - 512), "irregular 480-sample FIFO drops 0 grains");
    fv_haru_destroy(cbr);
  }

  // Unix socketpair + 24 kHz output + multilingual laugh markers + barge-in test.
  int sv[2] = {-1, -1};
  check(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair(AF_UNIX) created");

  fornace_voice::HaruBridgeConfig cfg;
  cfg.sample_rate = sr;
  cfg.output_sample_rate = 24000;
  cfg.aec_block = 512;
  cfg.aec_partitions = 16;
  cfg.auto_delay_estimate = true;
  cfg.enable_residual_nlp = true;
  cfg.barge_in_confirm_grains = 6;
  cfg.backchannel_min_grains = 2;

  fornace_voice::HaruAecBridge br;
  br.init(cfg);
  br.attach_fd(sv[0]);

  std::atomic<uint64_t> peer_audio_frames{0};
  std::atomic<uint64_t> peer_audio_samples{0};
  std::atomic<bool> peer_got_inject{false};
  std::thread peer([&]() {
    auto read_exact = [](int fd, uint8_t* dst, size_t n) {
      size_t off = 0;
      while (off < n) {
        ssize_t r = ::read(fd, dst + off, n - off);
        if (r <= 0) return false;
        off += static_cast<size_t>(r);
      }
      return true;
    };
    auto write_all = [](int fd, const uint8_t* src, size_t n) {
      size_t off = 0;
      while (off < n) {
        ssize_t w = ::write(fd, src + off, n - off);
        if (w <= 0) return false;
        off += static_cast<size_t>(w);
      }
      return true;
    };

    std::vector<float> dummy_frame(6400, 0.05f);
    uint8_t hdr[5];
    fornace_voice::encode_haru_frame_header(FV_HARU_MSG_FRAME,
                                   static_cast<uint32_t>(dummy_frame.size() * sizeof(float)),
                                   false, hdr);
    write_all(sv[1], hdr, 5);
    write_all(sv[1], reinterpret_cast<const uint8_t*>(dummy_frame.data()),
              dummy_frame.size() * sizeof(float));

    const std::string laugh_txt = "[Laughter] Certo, eccomi!";
    fornace_voice::encode_haru_frame_header(FV_HARU_MSG_TEXT,
                                   static_cast<uint32_t>(laugh_txt.size()), false, hdr);
    write_all(sv[1], hdr, 5);
    write_all(sv[1], reinterpret_cast<const uint8_t*>(laugh_txt.data()), laugh_txt.size());

    while (true) {
      uint8_t rh[5];
      if (!read_exact(sv[1], rh, 5)) break;
      uint8_t mt = 0;
      uint32_t len = 0;
      fornace_voice::decode_haru_frame_header(rh, false, mt, len);
      std::vector<uint8_t> pl(len);
      if (len > 0 && !read_exact(sv[1], pl.data(), len)) break;
      if (mt == FV_HARU_MSG_AUDIO) {
        ++peer_audio_frames;
        peer_audio_samples += len / sizeof(float);
      } else if (mt == FV_HARU_MSG_INJECT_TEXT) {
        std::string s(reinterpret_cast<const char*>(pl.data()), pl.size());
        if (s.find("Milano") != std::string::npos) peer_got_inject.store(true);
      }
    }
    ::close(sv[1]);
  });

  uint8_t rx_type = 0;
  std::vector<uint8_t> rx_payload;
  check(br.poll_incoming(1000, rx_type, rx_payload) && rx_type == FV_HARU_MSG_FRAME,
        "received 0x11 FRAME from Haru socket");
  check(br.far_reference_available() == 6400,
        "0x11 FRAME auto-queued 6400 samples into far-end playback reference ring");
  check(br.poll_incoming(1000, rx_type, rx_payload) && rx_type == FV_HARU_MSG_TEXT,
        "received 0x12 TEXT from Haru socket");
  check(br.stats().state == FV_DUPLEX_STATE_LAUGH,
        "0x12 TEXT [Laughter] sets FV_DUPLEX_STATE_LAUGH");

  // Verify multilingual laugh markers across es, ja, ko, zh.
  for (const char* marker : {"jajaja qué bueno", "本当だ笑", "너무 웃겨 ㅋㅋ", "太好笑了哈哈"}) {
    br.reset();
    br.observe_haru_text(marker);
    check(br.stats().state == FV_DUPLEX_STATE_LAUGH, "multilingual laugh marker sets LAUGH");
  }

  br.reset();
  std::vector<float> clean;
  bool saw_backchannel = false;
  bool saw_barge_in = false;
  bool stats_reset = false;
  bool recorded_erle = false;
  double post_converge_erle = 0.0;

  const int barge_from = static_cast<int>(3.5 * sr);
  const int barge_to = static_cast<int>(4.2 * sr);
  {
    double echo_e = 0.0, near_e = 0.0;
    for (int i = barge_from; i < barge_to; ++i) {
      echo_e += static_cast<double>(echo[static_cast<size_t>(i)]) * echo[static_cast<size_t>(i)];
      near_e += static_cast<double>(near[static_cast<size_t>(i)]) * near[static_cast<size_t>(i)];
    }
    const double g = 2.0 * std::sqrt(echo_e / std::max(near_e, 1e-30));
    for (float& v : near) v = static_cast<float>(v * g);
  }

  for (int i = 0; i + 512 <= total_samples; i += 512) {
    if (!stats_reset && i >= static_cast<int>(1.8 * sr)) {
      br.reset_aec_stats();
      stats_reset = true;
    }
    std::vector<float> mic_blk(512);
    const bool in_barge = (i >= barge_from && i < barge_to);
    for (int k = 0; k < 512; ++k) {
      mic_blk[static_cast<size_t>(k)] =
          echo[static_cast<size_t>(i + k)] + (in_barge ? near[static_cast<size_t>(i + k)] : 0.0f);
    }
    br.process_mic(mic_blk.data(), far.data() + i, 512, clean);
    if (!recorded_erle && i >= static_cast<int>(3.4 * sr)) {
      post_converge_erle = br.stats().aec_erle_db;
      recorded_erle = true;
    }
    if (in_barge) {
      if (br.stats().state == FV_DUPLEX_STATE_BACKCHANNEL) saw_backchannel = true;
      if (br.stats().barge_in_triggered && br.stats().state == FV_DUPLEX_STATE_BARGE_IN_YIELD) {
        saw_barge_in = true;
      }
    }
  }
  br.send_text_injection("A Milano ci sono 18 gradi.");
  br.disconnect();
  peer.join();

  std::printf("  converged ERLE=%.2f dB, auto_delay=%d, backchannel=%d, barge_in=%d\n",
              post_converge_erle, br.stats().estimated_delay_samples,
              saw_backchannel ? 1 : 0, saw_barge_in ? 1 : 0);

  check(post_converge_erle > 20.0, "Haru AEC achieves > 20 dB ERLE with 25 ms bulk delay");
  check(saw_backchannel, "early double-talk passes through BACKCHANNEL");
  check(saw_barge_in, "sustained double-talk triggers BARGE_IN_YIELD");
  check(peer_audio_frames.load() > 400 && peer_audio_samples.load() > 100000,
        "0x01 AUDIO frames streamed cleanly over AF_UNIX at 24 kHz");
  check(peer_got_inject.load(), "0x02 INJECT_TEXT delivered cleanly to Haru peer");
}

// ---------------------------------------------------------------------------
// 2. Duopra Async Loopback Bridge (C99 ABI + Chunked SSE + 8 Languages + Barge-In)
// ---------------------------------------------------------------------------

void test_duopra_and_all_8_languages() {
  std::printf("\n[2] Duopra C99 ABI + multilingual clause streaming & segmenter (all 8 languages)\n");

  check(!fornace_voice::DuopraBridge::is_loopback_host("example.com"), "non-loopback host rejected");
  check(fornace_voice::DuopraBridge::is_loopback_host("127.0.0.1"), "127.0.0.1 accepted");

  // 2a. Verify SpokenClauseAccumulator + text/segment.cpp across all 8 languages!
  struct LangCase {
    const char* code;
    const char* sample;
    size_t expected_clauses;
    const char* expected_first;
  };
  const LangCase cases[8] = {
      {"en", "Everything is ready at 18.5 degrees! Check [docs](https://example.com) now.", 2,
       "Everything is ready at 18.5 degrees!"},
      {"it", "La temperatura a Milano è 18,5 gradi. [Laughter] Tutto pronto per partire!", 2,
       "La temperatura a Milano è 18,5 gradi."},
      {"es", "¡Qué bien! ¿Llegamos a tiempo al puerto o esperamos un poco más?", 2,
       "¡Qué bien!"},
      {"fr", "« Tout est prêt pour aujourd'hui ! » On commence quand tu veux.", 2,
       "« Tout est prêt pour aujourd'hui !"},
      {"de", "Die Brücke über den Fluss ist fertig. Können wir sofort losgehen?", 2,
       "Die Brücke über den Fluss ist fertig."},
      {"ja", "今日は東京の天気がとても良いですね。午後から会議を始めましょう！", 2,
       "今日は東京の天気がとても良いですね。"},
      {"ko", "오늘 서울 날씨가 정말 맑고 좋아요. 회의는 두 시에 시작할까요?", 2,
       "오늘 서울 날씨가 정말 맑고 좋아요."},
      {"zh", "今天的会议材料已经全部准备好了。我们现在就开始吧！", 2,
       "今天的会议材料已经全部准备好了。"},
  };
  for (const auto& lc : cases) {
    fornace_voice::SpokenClauseAccumulator acc;
    std::vector<std::string> clauses;
    // Feed 1 BYTE AT A TIME (worst-case byte-level BPE UTF-8 split across SSE deltas!).
    const std::string s(lc.sample);
    for (size_t off = 0; off < s.size(); ++off) {
      acc.push(s.substr(off, 1), clauses);
    }
    acc.flush(clauses);
    bool clean_utf8 = true;
    for (const auto& c : clauses) {
      if (c.find("\xEF\xBF\xBD") != std::string::npos || c.find("https://") != std::string::npos) {
        clean_utf8 = false;
      }
    }
    const auto frags = fornace_voice::split_text(s, 20);
    std::printf("  [%s] clauses=%zu  tts_frags=%zu  c0=\"%s\"\n",
                lc.code, clauses.size(), frags.size(),
                clauses.empty() ? "" : clauses[0].c_str());
    check(clauses.size() == lc.expected_clauses && clean_utf8 &&
              !clauses.empty() && clauses[0] == lc.expected_first && !frags.empty(),
          "8-language byte-by-byte UTF-8 clause accuracy + URL strip + TTS segmentation");
  }

  // 2b. Live ephemeral loopback HTTP/1.1 chunked SSE server tested through C99 fv_duopra_* ABI!
  int srv = ::socket(AF_INET, SOCK_STREAM, 0);
  check(srv >= 0, "loopback test socket created");
  int one = 1;
  ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  check(::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0, "bound loopback port");
  socklen_t alen = sizeof(addr);
  check(::getsockname(srv, reinterpret_cast<sockaddr*>(&addr), &alen) == 0, "resolved port");
  const int port = static_cast<int>(ntohs(addr.sin_port));
  check(::listen(srv, 4) == 0, "listening on loopback");

  std::atomic<int> req_count{0};
  std::thread server([&]() {
    auto send_chunk = [](int fd, const std::string& data) {
      char hdr[32];
      int n = std::snprintf(hdr, sizeof(hdr), "%zx\r\n", data.size());
      ::send(fd, hdr, static_cast<size_t>(n), 0);
      ::send(fd, data.data(), data.size(), 0);
      ::send(fd, "\r\n", 2, 0);
    };
    for (int r = 0; r < 3; ++r) {
      int cfd = ::accept(srv, nullptr, nullptr);
      if (cfd < 0) break;
#ifdef SO_NOSIGPIPE
      int nosig = 1;
      (void)::setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
#endif
      int idx = req_count.fetch_add(1);
      char req_buf[4096];
      (void)::recv(cfd, req_buf, sizeof(req_buf), 0);

      const std::string hdrs =
          "HTTP/1.1 200 OK\r\n"
          "Content-Type: text/event-stream\r\n"
          "Transfer-Encoding: chunked\r\n"
          "Connection: close\r\n\r\n";
      ::send(cfd, hdrs.data(), hdrs.size(), 0);

      if (idx == 0) {
        const char* deltas[] = {
            "data: {\"choices\":[{\"delta\":{\"content\":\"<thi\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"nk>hidden internal thought</thi\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"nk>**La temperatura** a Milano è 18.5 gradi. \"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"今日の東京も晴れです！\"}}]}\n\n",
            "data: [DONE]\n\n",
        };
        for (const char* d : deltas) send_chunk(cfd, d);
        ::send(cfd, "0\r\n\r\n", 5, 0);
      } else if (idx == 1) {
        send_chunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"Risposta lenta\"}}]}\n\n");
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        send_chunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\" che non deve mai arrivare.\"}}]}\n\n");
        ::send(cfd, "0\r\n\r\n", 5, 0);
      } else {
        send_chunk(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"Perfetto, procedo subito!\"}}]}\n\n");
        send_chunk(cfd, "data: [DONE]\n\n");
        ::send(cfd, "0\r\n\r\n", 5, 0);
      }
      ::close(cfd);
    }
    ::close(srv);
  });

  char err[256] = {0};
  fv_duopra_config_t dcfg = fv_duopra_config_default(FV_DUOPRA_BACKEND_SCINTILLA);
  dcfg.port = port;
  fv_duopra_bridge_t* duopra = fv_duopra_create(&dcfg, err, sizeof(err));
  check(duopra != nullptr, "C99 fv_duopra_create succeeded");

  const uint64_t ep1 = fv_duopra_submit_turn(duopra, "Che tempo fa?");
  std::vector<std::string> clauses1;
  bool got_final1 = false;
  auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (!got_final1 && std::chrono::steady_clock::now() < deadline) {
    fv_duopra_injection_t inj{};
    if (fv_duopra_poll_injection(duopra, &inj)) {
      check(inj.turn_epoch == ep1 && !inj.is_error, "C99 Turn 1 epoch match & no error");
      if (inj.text && inj.text[0]) clauses1.emplace_back(inj.text);
      if (inj.is_final) got_final1 = true;
    } else {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
  }
  check(got_final1 && clauses1.size() == 2, "C99 Turn 1 emitted Italian + Japanese clauses + final");
  if (clauses1.size() == 2) {
    check(clauses1[0] == "La temperatura a Milano è 18.5 gradi.", "Italian clause + decimal intact");
    check(clauses1[1] == "今日の東京も晴れです！", "Japanese full-width clause intact");
  }

  (void)fv_duopra_submit_turn(duopra, "Dimmi una cosa lunga.");
  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  const uint64_t barge_ep = fv_duopra_on_barge_in(duopra);
  const uint64_t ep3 = fv_duopra_submit_turn(duopra, "Anzi no, procedi subito!");
  check(ep3 > barge_ep, "C99 turn epoch strictly monotonic across barge-in");

  std::vector<std::string> clauses3;
  bool got_final3 = false;
  deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (!got_final3 && std::chrono::steady_clock::now() < deadline) {
    fv_duopra_injection_t inj{};
    if (fv_duopra_poll_injection(duopra, &inj)) {
      check(inj.turn_epoch == ep3 && !inj.is_error, "no stale Turn 2 clause leaked after barge-in");
      if (inj.text && inj.text[0]) clauses3.emplace_back(inj.text);
      if (inj.is_final) got_final3 = true;
    } else {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
  }
  check(got_final3 && clauses3.size() == 1 && clauses3[0] == "Perfetto, procedo subito!",
        "C99 Turn 3 delivered cleanly after barge-in cancellation");

  fv_duopra_destroy(duopra);
  server.join();
}

// ---------------------------------------------------------------------------
// 3. 1-Step & 2-Step MeanFlow FlowDiT (FP32 + BF16 + Batched B=4 on CPU MLX)
// ---------------------------------------------------------------------------

fornace_voice::WeightMap make_synthetic_flow_weights(bool include_meanflow, bool nonzero_mf,
                                            bool include_aggregator = false) {
  fornace_voice::WeightMap w;
  auto add = [&](const std::string& k, const mx::Shape& sh, float scale) {
    mx::random::seed(static_cast<uint64_t>(std::hash<std::string>{}(k)));
    w.emplace(k, scale == 0.0f ? mx::zeros(sh, mx::float32)
                               : mx::random::normal(sh, mx::float32) * scale);
  };
  auto add_ones = [&](const std::string& k, const mx::Shape& sh) {
    w.emplace(k, mx::ones(sh, mx::float32));
  };
  auto add_blocks = [&](const std::string& p) {
    for (int i = 0; i < fornace_voice::kDitDepth; ++i) {
      const std::string bp = p + "blocks." + std::to_string(i) + ".";
      add_ones(bp + "norm1.weight", {fornace_voice::kDitHidden});
      add(bp + "attn.to_q.weight", {fornace_voice::kDitHidden, fornace_voice::kDitHidden}, 0.01f);
      add(bp + "attn.to_q.bias", {fornace_voice::kDitHidden}, 0.0f);
      add(bp + "attn.to_k.weight", {fornace_voice::kDitHidden, fornace_voice::kDitHidden}, 0.01f);
      add(bp + "attn.to_k.bias", {fornace_voice::kDitHidden}, 0.0f);
      add(bp + "attn.to_v.weight", {fornace_voice::kDitHidden, fornace_voice::kDitHidden}, 0.01f);
      add(bp + "attn.to_v.bias", {fornace_voice::kDitHidden}, 0.0f);
      add(bp + "attn.to_out.0.weight", {fornace_voice::kDitHidden, fornace_voice::kDitHidden}, 0.01f);
      add(bp + "attn.to_out.0.bias", {fornace_voice::kDitHidden}, 0.0f);
      add_ones(bp + "norm2.weight", {fornace_voice::kDitHidden});
      add(bp + "mlp.ff.0.0.weight", {fornace_voice::kDitHidden * 4, fornace_voice::kDitHidden}, 0.01f);
      add(bp + "mlp.ff.0.0.bias", {fornace_voice::kDitHidden * 4}, 0.0f);
      add(bp + "mlp.ff.2.weight", {fornace_voice::kDitHidden, fornace_voice::kDitHidden * 4}, 0.01f);
      add(bp + "mlp.ff.2.bias", {fornace_voice::kDitHidden}, 0.0f);
    }
  };

  const std::string dp = "flowloss.cfm.model.";
  add(dp + "t_embedder.time_mlp.0.weight", {fornace_voice::kDitHidden, 256}, 0.02f);
  add(dp + "t_embedder.time_mlp.0.bias", {fornace_voice::kDitHidden}, 0.0f);
  add(dp + "t_embedder.time_mlp.2.weight", {fornace_voice::kDitHidden, fornace_voice::kDitHidden}, 0.02f);
  add(dp + "t_embedder.time_mlp.2.bias", {fornace_voice::kDitHidden}, 0.0f);
  add(dp + "x_embedder.weight", {fornace_voice::kDitHidden, fornace_voice::kLatentDim}, 0.02f);
  add(dp + "x_embedder.bias", {fornace_voice::kDitHidden}, 0.0f);
  add(dp + "c_embedder.cond_embedder.weight", {fornace_voice::kDitHidden, fornace_voice::kLmHidden}, 0.02f);
  add(dp + "c_embedder.cond_embedder.bias", {fornace_voice::kDitHidden}, 0.0f);
  add_blocks(dp);
  add_ones(dp + "final_layer.norm_final.weight", {fornace_voice::kDitHidden});
  add(dp + "final_layer.linear.weight", {fornace_voice::kLatentDim, fornace_voice::kDitHidden}, 0.02f);
  add(dp + "final_layer.linear.bias", {fornace_voice::kLatentDim}, 0.0f);

  if (include_meanflow) {
    const float sc = nonzero_mf ? 0.02f : 0.0f;
    add(dp + "h_embedder.time_mlp.0.weight", {fornace_voice::kDitHidden, 256}, 0.02f);
    add(dp + "h_embedder.time_mlp.0.bias", {fornace_voice::kDitHidden}, 0.0f);
    add(dp + "h_embedder.time_mlp.2.weight", {fornace_voice::kDitHidden, fornace_voice::kDitHidden}, sc);
    add(dp + "h_embedder.time_mlp.2.bias", {fornace_voice::kDitHidden}, 0.0f);
    add(dp + "omega_embedder.time_mlp.0.weight", {fornace_voice::kDitHidden, 256}, 0.02f);
    add(dp + "omega_embedder.time_mlp.0.bias", {fornace_voice::kDitHidden}, 0.0f);
    add(dp + "omega_embedder.time_mlp.2.weight", {fornace_voice::kDitHidden, fornace_voice::kDitHidden}, sc);
    add(dp + "omega_embedder.time_mlp.2.bias", {fornace_voice::kDitHidden}, 0.0f);
  }
  if (include_aggregator) {
    const std::string ap = "linear_proj_audio.";
    add(ap + "word_embedder.weight", {1, fornace_voice::kDitHidden}, 0.02f);
    add(ap + "x_embedder.weight", {fornace_voice::kDitHidden, fornace_voice::kLatentDim}, 0.02f);
    add(ap + "x_embedder.bias", {fornace_voice::kDitHidden}, 0.0f);
    add_blocks(ap);
    add_ones(ap + "final_layer.norm_final.weight", {fornace_voice::kDitHidden});
    add(ap + "final_layer.linear.weight", {fornace_voice::kLmHidden, fornace_voice::kDitHidden}, 0.02f);
    add(ap + "final_layer.linear.bias", {fornace_voice::kLmHidden}, 0.0f);
  }
  return w;
}

void test_meanflow_dit_cpu() {
  std::printf("\n[3] 1-step & 2-step MeanFlow FlowDiT (FP32 + BF16 + Batched B=4 on CPU MLX)\n");
  mx::set_default_device(mx::Device::cpu);

  check(std::fabs(fornace_voice::FlowDiT::cfg_to_meanflow_omega(2.0f) - (2.0f / 3.0f)) < 1e-6f,
        "cfg_to_meanflow_omega(2.0) == 2/3");

  {
    auto w = make_synthetic_flow_weights(false, false);
    fornace_voice::FlowDiT flow;
    flow.load(w, mx::float32);
    check(!flow.has_meanflow() && !flow.supports_compiled_graph(1) && flow.supports_compiled_graph(10),
          "base checkpoint keeps 5/10-step compiled, rejects 1-step compiled");
  }

  {
    auto w = make_synthetic_flow_weights(true, true);
    w.erase("flowloss.cfm.model.omega_embedder.time_mlp.2.weight");
    bool threw = false;
    try {
      fornace_voice::FlowDiT flow;
      flow.load(w, mx::float32);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    check(threw, "partial MeanFlow checkpoint throws strictly on load");
  }

  // Test FP32 AND BF16, B=1 AND batched B=4 fused sample_and_aggregate_compiled!
  for (mx::Dtype dt : {mx::float32, mx::bfloat16}) {
    auto w = make_synthetic_flow_weights(true, true, /*include_aggregator=*/true);
    fornace_voice::LatentAggregator agg;
    agg.load(w, dt);
    fornace_voice::FlowDiT flow;
    flow.load(w, dt, &agg);
    check(flow.has_meanflow() && flow.supports_compiled_graph(1) && flow.supports_compiled_graph(2),
          "MeanFlow checkpoint enables 1-step and 2-step compiled graphs");

    mx::random::seed(77);
    mx::array z = mx::astype(mx::random::normal({1, 1, fornace_voice::kLmHidden}, mx::float32), dt);
    mx::array hist = mx::astype(mx::random::normal({1, 1, fornace_voice::kLatentDim}, mx::float32), dt);
    mx::array noise = mx::astype(mx::random::normal({1, 1, fornace_voice::kLatentDim}, mx::float32), dt);

    mx::array ref1 = flow.sample_latent(z, hist, noise, 1, 2.0f);
    auto cmp1 = flow.sample_and_aggregate_compiled(z, hist, noise, 1, 2.0f);
    mx::array ref2 = flow.sample_latent(z, hist, noise, 2, 2.0f);
    auto cmp2 = flow.sample_and_aggregate_compiled(z, hist, noise, 2, 2.0f);

    // Batched B=4 fragment path (the real multi-fragment synthesis path!).
    mx::array z4 = mx::broadcast_to(z, {4, 1, fornace_voice::kLmHidden});
    mx::array h4 = mx::broadcast_to(hist, {4, 1, fornace_voice::kLatentDim});
    mx::array n4 = mx::broadcast_to(noise, {4, 1, fornace_voice::kLatentDim});
    auto bat1 = flow.sample_and_aggregate_compiled(z4, h4, n4, 1, 2.0f);
    mx::eval({ref1, cmp1.first, cmp1.second, ref2, cmp2.first, bat1.first, bat1.second});

    const float tol = (dt == mx::float32) ? 1e-4f : 5e-2f;
    const float d1 = mx::max(mx::abs(mx::astype(ref1 - cmp1.first, mx::float32))).item<float>();
    const float d2 = mx::max(mx::abs(mx::astype(ref2 - cmp2.first, mx::float32))).item<float>();
    const float db = mx::max(mx::abs(mx::astype(
        mx::slice(bat1.first, {0, 0, 0}, {1, 1, fornace_voice::kLatentDim}) - cmp1.first,
        mx::float32))).item<float>();
    std::printf("  [%s] 1-step diff=%.3e  2-step diff=%.3e  batch4-vs-b1=%.3e\n",
                dt == mx::float32 ? "fp32" : "bf16", d1, d2, db);
    check(d1 < tol && d2 < tol && db < tol && bat1.second.shape(0) == 4,
          "MeanFlow compiled 1-step, 2-step, and batched B=4 match reference");
  }
}

// ---------------------------------------------------------------------------
// 4. Imagineer H3 V3-CLEAN Lock-Step Bridge (C99 ABI, 64 s Zero-Drift, Barge-In)
// ---------------------------------------------------------------------------

void test_h3_lockstep() {
  std::printf("\n[4] Imagineer H3 V3-CLEAN lock-step C99 ABI (64 s zero-drift, seam, barge-in)\n");

  const int expected_interactive[6] = {15, 13, 15, 14, 15, 13};
  char err[256] = {0};
  fv_h3_config_t cfg = fv_h3_config_default();
  cfg.input_sample_rate = 48000;
  cfg.cadence = FV_H3_CADENCE_INTERACTIVE_3_2;
  cfg.barge_in_fade_ms = 10;
  fv_h3_bridge_t* h3 = fv_h3_create(&cfg, err, sizeof(err));
  check(h3 != nullptr, "C99 fv_h3_create succeeded");

  const size_t total_in = 64u * 48000u;
  double ph = 0.0;
  const double dph = 2.0 * kPi * 220.0 / 48000.0;
  std::vector<float> haru_frame(6400);

  uint64_t chunks = 0;
  float worst_seam = 0.0f;
  double max_cycle_drift_ms = 0.0;
  bool pattern_ok = true;
  bool ptr_valid = true;

  bool push_ok = true;
  for (size_t off = 0; off + 6400 <= total_in; off += 6400) {
    for (size_t k = 0; k < 6400; ++k) {
      haru_frame[k] = static_cast<float>(0.35 * std::sin(ph));
      ph += dph;
    }
    if (fv_h3_push_audio(h3, haru_frame.data(), haru_frame.size(),
                          FV_DUPLEX_STATE_SPEAKING, err, sizeof(err)) != 1) {
      push_ok = false;
    }
    fv_h3_chunk_t c{};
    while (fv_h3_pop_chunk(h3, &c, err, sizeof(err)) == 1) {
      if (c.pcm32_stereo == nullptr) ptr_valid = false;
      if (c.audio_latent_count != expected_interactive[chunks % 6]) pattern_ok = false;
      if (chunks > 0) worst_seam = std::max(worst_seam, c.boundary_max_step);
      if ((chunks + 1) % 6 == 0) {
        max_cycle_drift_ms =
            std::max(max_cycle_drift_ms, std::fabs(c.video_end_sec - c.audio_end_sec) * 1000.0);
      }
      ++chunks;
    }
  }
  std::printf("  64 s soak: chunks=%llu 51f_cycle_drift=%.6f ms worst_seam=%.5f\n",
              static_cast<unsigned long long>(chunks), max_cycle_drift_ms, worst_seam);
  check(push_ok && chunks >= 170 && ptr_valid, "emitted >= 170 zero-copy stereo chunks over 64 s");
  check(pattern_ok, "exact [15, 13, 15, 14, 15, 13] 40 Hz audio-latent cadence");
  check(max_cycle_drift_ms < 1e-9, "zero A/V drift (0.000 ms) at every 51-frame cycle over 64 s");
  check(worst_seam <= 0.03f, "inter-chunk audio seam step <= 0.03");

  // Barge-in preemption & raised-cosine fade-out check via C99 ABI.
  fv_h3_reset(h3);
  std::vector<float> loud_speech(24000, 0.5f);
  fv_h3_push_audio(h3, loud_speech.data(), loud_speech.size(),
                    FV_DUPLEX_STATE_SPEAKING, err, sizeof(err));
  fv_h3_on_barge_in(h3);
  fv_h3_chunk_t bc{};
  check(fv_h3_pop_chunk(h3, &bc, err, sizeof(err)) == 1, "barge-in chunk popped immediately");
  check(bc.duplex_state == FV_DUPLEX_STATE_BARGE_IN_YIELD && bc.barge_in_flushed == 1,
        "barge-in forces BARGE_IN_YIELD and barge_in_flushed=1");
  float tail_abs = 0.0f;
  for (size_t i = 480; i < bc.stereo_frames; ++i) {
    tail_abs = std::max(tail_abs, std::fabs(bc.pcm32_stereo[2 * i]));
  }
  check(bc.output_sample_rate == 48000 && tail_abs == 0.0f,
        "barge-in fades out and silences queued model speech tail at default 48 kHz");
  fv_h3_destroy(h3);

  // H3DP 0x21 / 0x22 AF_UNIX wire round-trip check matching fornace-engine h3_duplex_wire.h (default 48 kHz).
  {
    int sv[2] = {-1, -1};
    check(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "H3DP socketpair created");
    fornace_voice::H3LockstepBridge h3w;
    h3w.init(fornace_voice::H3LockstepConfig{48000, FV_H3_CADENCE_INTERACTIVE_3_2, 10});
    h3w.attach_fd(sv[0]);

    std::atomic<bool> wire_ok{false};
    std::thread h3_peer([&]() {
      auto read_n = [](int fd, uint8_t* dst, size_t n) {
        size_t off = 0;
        while (off < n) {
          ssize_t r = ::read(fd, dst + off, n - off);
          if (r <= 0) return false;
          off += static_cast<size_t>(r);
        }
        return true;
      };
      uint8_t fh[5];
      if (!read_n(sv[1], fh, 5)) { ::close(sv[1]); return; }
      uint8_t mt = 0;
      uint32_t plen = 0;
      fornace_voice::decode_haru_frame_header(fh, false, mt, plen);
      fv_h3_wire_header_t wh{};
      if (mt == FV_H3_MSG_AUDIO_CHUNK && plen >= sizeof(wh) &&
          read_n(sv[1], reinterpret_cast<uint8_t*>(&wh), sizeof(wh))) {
        std::vector<uint8_t> pcm(plen - sizeof(wh));
        if (read_n(sv[1], pcm.data(), pcm.size())) {
          const bool ok = (wh.magic == FV_H3_WIRE_MAGIC) &&
                          (wh.version == FV_H3_WIRE_VERSION) &&
                          (wh.duplex_state == FV_DUPLEX_STATE_BARGE_IN_YIELD) &&
                          ((wh.flags & FV_H3_FLAG_CLAMP_SA_ZERO_PINNED) != 0) &&
                          ((wh.flags & FV_H3_FLAG_BARGE_IN_FLUSHED) != 0) &&
                          ((wh.flags & FV_H3_FLAG_PCM_48KHZ) != 0) &&
                          (wh.audio_ctx_sigma == 0.0f) &&
                          (wh.video_latents == 3) && (wh.video_frames == 9) &&
                          (wh.audio_latent_count == 15) &&
                          (wh.payload_float_count == 15u * 1200u * 2u);
          wire_ok.store(ok);
          fv_h3_wire_ack_t ack{};
          ack.chunk_index = wh.chunk_index;
          ack.video_frames_rendered = wh.video_frames;
          ack.render_wall_ms = 285.0f;
          ack.duplex_state_applied = wh.duplex_state;
          uint8_t ah[5];
          fornace_voice::encode_haru_frame_header(FV_H3_MSG_CHUNK_ACK, sizeof(ack), false, ah);
          (void)::write(sv[1], ah, sizeof(ah));
          (void)::write(sv[1], &ack, sizeof(ack));
        }
      }
      ::close(sv[1]);
    });

    std::vector<float> sp(24000, 0.25f);
    h3w.push_audio(sp.data(), sp.size(), FV_DUPLEX_STATE_SPEAKING);
    h3w.on_barge_in();
    fv_h3_chunk_t wc{};
    check(h3w.pop_chunk(wc), "H3DP wire chunk popped");
    fv_h3_wire_ack_t ack{};
    h3w.send_chunk_wire(wc, 2000, &ack);
    h3w.disconnect();
    h3_peer.join();
    check(wire_ok.load() && ack.chunk_index == 0 && ack.video_frames_rendered == 9 &&
              ack.duplex_state_applied == FV_DUPLEX_STATE_BARGE_IN_YIELD,
          "H3DP 0x21 chunk + 0x22 ack matches fornace-engine h3_duplex_wire.h byte-for-byte");
  }

  // Negative control: mid-frame truncated/trickled 0x22 ack must fail on monotonic deadline.
  {
    int sv[2] = {-1, -1};
    check(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "truncated-ack socketpair created");
    fornace_voice::H3LockstepBridge h3t;
    h3t.init(fornace_voice::H3LockstepConfig{48000, FV_H3_CADENCE_INTERACTIVE_3_2, 10});
    h3t.attach_fd(sv[0]);
    std::atomic<bool> stop_trickle{false};
    std::thread slow_peer([&]() {
      uint8_t ah[5];
      fornace_voice::encode_haru_frame_header(FV_H3_MSG_CHUNK_ACK, sizeof(fv_h3_wire_ack_t), false, ah);
      (void)::write(sv[1], ah, sizeof(ah));
      uint8_t b = 0;
      for (int i = 0; i < 10 && !stop_trickle.load(); ++i) {
        (void)::write(sv[1], &b, 1);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }
      ::close(sv[1]);
    });
    const auto t0 = std::chrono::steady_clock::now();
    bool threw = false;
    fv_h3_wire_ack_t bad_ack{};
    try {
      (void)h3t.poll_ack_wire(150, bad_ack);
    } catch (const std::exception&) {
      threw = true;
    }
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0)
            .count();
    stop_trickle.store(true);
    h3t.disconnect();
    slow_peer.join();
    check(threw && elapsed_ms >= 130 && elapsed_ms < 450,
          "mid-frame trickled/truncated 0x22 ack fails by monotonic deadline without deadlock");
  }

  // Default 48 kHz H3DP zero-downsampling passthrough + explicit legacy 32 kHz compatibility.
  {
    fornace_voice::H3LockstepBridge h48;
    h48.init();  // default config must be 48 kHz -> 48 kHz zero-downsampling
    std::vector<float> ramp(20000);
    for (size_t i = 0; i < ramp.size(); ++i) ramp[i] = static_cast<float>(i % 1000) * 1e-4f;
    h48.push_audio(ramp.data(), ramp.size(), FV_DUPLEX_STATE_SPEAKING);
    fv_h3_chunk_t ch{};
    check(h48.pop_chunk(ch), "default 48 kHz H3 chunk popped");
    const fv_h3_wire_header_t wh = h48.make_wire_header(ch);
    check(ch.output_sample_rate == 48000 && ch.audio_latent_count == 15 &&
              ch.stereo_frames == 15u * 1200u &&
              (wh.flags & FV_H3_FLAG_PCM_48KHZ) != 0 &&
              wh.payload_float_count == 15u * 1200u * 2u &&
              std::fabs(ch.pcm32_stereo[0] - ramp[0]) == 0.0f &&
              std::fabs(ch.pcm32_stereo[2 * 1234] - ramp[1234]) == 0.0f,
          "default 48 kHz H3DP zero-downsampling passthrough matches FV_H3_FLAG_PCM_48KHZ (1200 frames/lat)");

    fornace_voice::H3LockstepBridge h32;
    fornace_voice::H3LockstepConfig c32;
    c32.output_sample_rate = FV_H3_AUDIO_SAMPLE_RATE;
    h32.init(c32);
    h32.push_audio(ramp.data(), ramp.size(), FV_DUPLEX_STATE_SPEAKING);
    fv_h3_chunk_t ch32{};
    check(h32.pop_chunk(ch32), "legacy 32 kHz H3 chunk popped");
    const fv_h3_wire_header_t wh32 = h32.make_wire_header(ch32);
    check(ch32.output_sample_rate == 32000 && ch32.stereo_frames == 15u * 800u &&
              (wh32.flags & FV_H3_FLAG_PCM_48KHZ) == 0 &&
              wh32.payload_float_count == 15u * 800u * 2u,
          "explicit legacy 32 kHz compatibility clears FV_H3_FLAG_PCM_48KHZ (800 frames/lat)");
  }

  // Uniform 5-lat (17f) cinema cadence from 44.1 kHz fornace-voice audio (default 48 kHz output).
  fv_h3_config_t cfg5 = fv_h3_config_default();
  cfg5.input_sample_rate = 44100;
  cfg5.cadence = FV_H3_CADENCE_UNIFORM_5;
  fv_h3_bridge_t* h3_5 = fv_h3_create(&cfg5, err, sizeof(err));
  std::vector<float> fv_pcm(44100 * 3, 0.1f);
  fv_h3_push_audio(h3_5, fv_pcm.data(), fv_pcm.size(), FV_DUPLEX_STATE_SPEAKING, err, sizeof(err));
  const int exp5[3] = {28, 29, 28};
  for (int i = 0; i < 3; ++i) {
    fv_h3_chunk_t c5{};
    check(fv_h3_pop_chunk(h3_5, &c5, err, sizeof(err)) == 1 && c5.video_latents == 5 &&
              c5.video_frames == 17 && c5.audio_latent_count == exp5[i] &&
              c5.output_sample_rate == 48000,
          "5-lat uniform 44.1->48kHz cadence matches [28, 29, 28]");
  }
  fv_h3_destroy(h3_5);
}

}  // namespace

int main() {
  ::signal(SIGPIPE, SIG_IGN);
  try {
    test_abi_contracts();
    test_haru_bridge();
    test_duopra_and_all_8_languages();
    test_meanflow_dit_cpu();
    test_h3_lockstep();
    return test::summary();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "test_frontier_bridges: %s\n", e.what());
    return 2;
  }
}
