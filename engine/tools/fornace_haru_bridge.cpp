// fornace_haru_bridge: speaker-safe 48 kHz AEC -> Haru-4B INT8 Unix socket bridge
// with optional async Duopra (Eugeny / Scintilla) backend dispatch and Imagineer
// H3 V3-CLEAN lock-step chunk output.
//
// Modes:
//   1. Live Haru Unix socket proxy (optional raw 48 kHz f32le mic/speaker pipes):
//        fornace_haru_bridge --haru-sock /tmp/haru.sock [--mic-stdin] [--speaker-stdout] \
//            [--backend scintilla|eugeny|none] [--backend-port PORT] [--jev-port PORT]
//   2. Offline 48 kHz WAV AEC + barge-in + H3 lock-step check (pure CPU):
//        fornace_haru_bridge --mic-wav mic48k.wav --far-wav far48k.wav --out-wav clean.wav

#include <poll.h>
#include <signal.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "common/wav.h"
#include "duplex/duopra_bridge.h"
#include "duplex/h3_lockstep.h"
#include "duplex/haru_bridge.h"

namespace {

std::atomic<bool> g_stop{false};

void on_signal(int) { g_stop.store(true, std::memory_order_release); }

bool read_wav_f32_mono(const std::string& path, std::vector<float>& pcm, int& sr) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  char riff[12];
  f.read(riff, 12);
  if (f.gcount() != 12 || std::memcmp(riff, "RIFF", 4) != 0 ||
      std::memcmp(riff + 8, "WAVE", 4) != 0) {
    return false;
  }
  uint16_t audio_fmt = 0, channels = 0, bits = 0;
  uint32_t sample_rate = 0;
  bool got_fmt = false;
  while (f) {
    char id[4];
    uint32_t sz = 0;
    f.read(id, 4);
    f.read(reinterpret_cast<char*>(&sz), 4);
    if (!f) break;
    if (std::memcmp(id, "fmt ", 4) == 0 && sz >= 16) {
      f.read(reinterpret_cast<char*>(&audio_fmt), 2);
      f.read(reinterpret_cast<char*>(&channels), 2);
      f.read(reinterpret_cast<char*>(&sample_rate), 4);
      f.seekg(6, std::ios::cur);
      f.read(reinterpret_cast<char*>(&bits), 2);
      if (sz > 16) f.seekg(sz - 16, std::ios::cur);
      got_fmt = true;
    } else if (std::memcmp(id, "data", 4) == 0 && got_fmt) {
      sr = static_cast<int>(sample_rate);
      if (channels == 0) return false;
      if (audio_fmt == 1 && bits == 16) {
        const size_t n_frames = sz / (2u * channels);
        std::vector<int16_t> raw(n_frames * channels);
        f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size() * 2));
        pcm.resize(n_frames);
        for (size_t i = 0; i < n_frames; ++i) {
          float acc = 0.0f;
          for (uint16_t c = 0; c < channels; ++c) acc += raw[i * channels + c] / 32768.0f;
          pcm[i] = acc / static_cast<float>(channels);
        }
        return true;
      } else if (audio_fmt == 3 && bits == 32) {
        const size_t n_frames = sz / (4u * channels);
        std::vector<float> raw(n_frames * channels);
        f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size() * 4));
        pcm.resize(n_frames);
        for (size_t i = 0; i < n_frames; ++i) {
          float acc = 0.0f;
          for (uint16_t c = 0; c < channels; ++c) acc += raw[i * channels + c];
          pcm[i] = acc / static_cast<float>(channels);
        }
        return true;
      }
      return false;
    } else {
      f.seekg(sz + (sz & 1u), std::ios::cur);
    }
  }
  return false;
}

bool write_fd_all(int fd, const void* buf, size_t bytes) {
  const auto* p = static_cast<const uint8_t*>(buf);
  size_t off = 0;
  while (off < bytes && !g_stop.load(std::memory_order_acquire)) {
    pollfd pfd{fd, POLLOUT, 0};
    const int prc = ::poll(&pfd, 1, 500);
    if (prc <= 0) return false;  // timeout or signal: never hang forever on a full pipe
    const ssize_t n = ::write(fd, p + off, bytes - off);
    if (n <= 0) return false;
    off += static_cast<size_t>(n);
  }
  return off == bytes;
}

void print_usage() {
  std::fprintf(stderr,
               "Usage:\n"
               "  fornace_haru_bridge --mic-wav IN.wav --far-wav FAR.wav --out-wav OUT.wav "
               "[--out-rate 48000|24000] [--delay SAMPLES] [--auto-delay] [--no-nlp]\n"
               "  fornace_haru_bridge --haru-sock /path/to/haru.sock [--h3-sock /path/to/h3.sock] [--h3-wait-ack] "
               "[--mic-stdin] [--speaker-stdout] [--auto-delay] [--out-rate 48000|24000] "
               "[--backend scintilla|eugeny|none] [--backend-port PORT] [--model NAME] "
               "[--token-file PATH] [--jev-port PORT]\n");
}

}  // namespace

int main(int argc, char** argv) {
  // Use sigaction without SA_RESTART so SIGINT/SIGTERM immediately interrupt
  // blocking read/write/poll calls for clean graceful shutdown.
  struct sigaction sa{};
  sa.sa_handler = on_signal;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0;
  ::sigaction(SIGINT, &sa, nullptr);
  ::sigaction(SIGTERM, &sa, nullptr);
  ::signal(SIGPIPE, SIG_IGN);

  std::string mic_wav, far_wav, out_wav, haru_sock, h3_sock;
  std::string backend_name = "scintilla";
  std::string model_name;
  std::string token_file;
  int backend_port = 0;
  int jev_port = 0;
  bool mic_stdin = false;
  bool speaker_stdout = false;
  bool h3_wait_ack = false;

  fornace_voice::HaruBridgeConfig hcfg;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto need = [&](const char* flag) -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "fornace_haru_bridge: %s requires a value\n", flag);
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--mic-wav") mic_wav = need("--mic-wav");
    else if (a == "--far-wav") far_wav = need("--far-wav");
    else if (a == "--out-wav") out_wav = need("--out-wav");
    else if (a == "--haru-sock") haru_sock = need("--haru-sock");
    else if (a == "--h3-sock") h3_sock = need("--h3-sock");
    else if (a == "--h3-wait-ack") h3_wait_ack = true;
    else if (a == "--mic-stdin") mic_stdin = true;
    else if (a == "--speaker-stdout") speaker_stdout = true;
    else if (a == "--out-rate") hcfg.output_sample_rate = std::atoi(need("--out-rate").c_str());
    else if (a == "--delay") hcfg.far_delay_samples = std::atoi(need("--delay").c_str());
    else if (a == "--auto-delay") hcfg.auto_delay_estimate = true;
    else if (a == "--no-nlp") hcfg.enable_residual_nlp = false;
    else if (a == "--partitions") hcfg.aec_partitions = std::atoi(need("--partitions").c_str());
    else if (a == "--backend") backend_name = need("--backend");
    else if (a == "--backend-port") backend_port = std::atoi(need("--backend-port").c_str());
    else if (a == "--model") model_name = need("--model");
    else if (a == "--token-file") token_file = need("--token-file");
    else if (a == "--jev-port") jev_port = std::atoi(need("--jev-port").c_str());
    else if (a == "-h" || a == "--help") {
      print_usage();
      return 0;
    } else {
      std::fprintf(stderr, "fornace_haru_bridge: unknown option '%s'\n", a.c_str());
      print_usage();
      return 2;
    }
  }

  try {
    if (!mic_wav.empty()) {
      std::vector<float> mic, far;
      int mic_sr = 0, far_sr = 0;
      if (!read_wav_f32_mono(mic_wav, mic, mic_sr)) {
        std::fprintf(stderr, "fornace_haru_bridge: failed to read %s\n", mic_wav.c_str());
        return 1;
      }
      if (!far_wav.empty()) {
        if (!read_wav_f32_mono(far_wav, far, far_sr)) {
          std::fprintf(stderr, "fornace_haru_bridge: failed to read %s\n", far_wav.c_str());
          return 1;
        }
        if (far_sr != mic_sr) {
          std::fprintf(stderr, "fornace_haru_bridge: sample rate mismatch (%d vs %d)\n",
                       mic_sr, far_sr);
          return 1;
        }
      } else {
        far.assign(mic.size(), 0.0f);
      }
      hcfg.sample_rate = mic_sr;
      fornace_voice::HaruAecBridge bridge;
      bridge.init(hcfg);

      fornace_voice::H3LockstepBridge h3;
      fornace_voice::H3LockstepConfig h3cfg;
      h3cfg.input_sample_rate = mic_sr;
      h3.init(h3cfg);

      const size_t n = std::min(mic.size(), far.size());
      std::vector<float> clean_all;
      clean_all.reserve(n);
      std::vector<float> chunk_clean;
      uint64_t h3_chunks = 0;
      int barge_ins = 0;

      const size_t step = 512;
      for (size_t i = 0; i + step <= n; i += step) {
        bridge.process_mic(mic.data() + i, far.data() + i, step, chunk_clean);
        clean_all.insert(clean_all.end(), chunk_clean.begin(), chunk_clean.end());
        if (bridge.stats().barge_in_triggered) {
          ++barge_ins;
          h3.on_barge_in();
        }
        h3.push_audio(far.data() + i, step, bridge.stats().state);
        fv_h3_chunk_t c{};
        while (h3.pop_chunk(c)) ++h3_chunks;
      }

      if (!out_wav.empty()) {
        if (!fornace_voice::save_wav(out_wav, clean_all.data(), clean_all.size(),
                            hcfg.output_sample_rate)) {
          std::fprintf(stderr, "fornace_haru_bridge: failed to write %s\n", out_wav.c_str());
          return 1;
        }
      }
      std::printf(
          "fornace_haru_bridge offline ok: in=%zu @%dHz out=%zu @%dHz "
          "erle=%.2fdB delay=%d barge_ins=%d h3_chunks=%llu\n",
          n, mic_sr, clean_all.size(), hcfg.output_sample_rate,
          bridge.stats().aec_erle_db, bridge.stats().estimated_delay_samples,
          barge_ins, static_cast<unsigned long long>(h3_chunks));
      return 0;
    }

    if (haru_sock.empty()) {
      print_usage();
      return 2;
    }

    fornace_voice::HaruAecBridge bridge;
    bridge.init(hcfg);
    bridge.connect_unix(haru_sock);

    fornace_voice::DuopraBridge duopra;
    const bool use_duopra = (backend_name != "none");
    if (use_duopra) {
      fornace_voice::DuopraConfig dcfg;
      if (backend_name == "eugeny") {
        dcfg.backend = fornace_voice::DuopraBackendKind::kEugeny;
        dcfg.port = backend_port > 0 ? backend_port : 8000;
        dcfg.model = model_name.empty() ? "eugeny" : model_name;
        dcfg.bearer_token_file = token_file.empty() ? "~/.config/eugeny/serve.token" : token_file;
      } else {
        dcfg.backend = fornace_voice::DuopraBackendKind::kScintilla;
        dcfg.port = backend_port > 0 ? backend_port : 8089;
        dcfg.model = model_name.empty() ? "scintilla-direct" : model_name;
        dcfg.bearer_token_file = token_file;
      }
      if (jev_port > 0) {
        dcfg.enable_jev_router = true;
        dcfg.jev_port = jev_port;
      }
      duopra.start(dcfg);
      std::fprintf(stderr, "fornace_haru_bridge connected: sock=%s backend=%s:%d model=%s\n",
                   haru_sock.c_str(), dcfg.host.c_str(), dcfg.port, dcfg.model.c_str());
    } else {
      std::fprintf(stderr, "fornace_haru_bridge connected: sock=%s backend=none\n",
                   haru_sock.c_str());
    }

    fornace_voice::H3LockstepBridge h3;
    fornace_voice::H3LockstepConfig h3cfg;
    h3cfg.input_sample_rate = hcfg.sample_rate;
    h3cfg.output_sample_rate = FV_H3_AUDIO_SAMPLE_RATE_48K;
    h3.init(h3cfg);
    if (!h3_sock.empty()) {
      h3.connect_unix(h3_sock);
      std::fprintf(stderr, "fornace_haru_bridge H3DP connected: sock=%s rate=%dHz\n",
                   h3_sock.c_str(), h3cfg.output_sample_rate);
    }

    uint8_t msg_type = 0;
    std::vector<uint8_t> payload;
    std::vector<float> mic_buf(static_cast<size_t>(hcfg.aec_block));
    std::vector<float> clean_buf;
    std::vector<uint8_t> stdin_rem;
    const size_t grain_bytes = mic_buf.size() * sizeof(float);
    bool stdin_eof = !mic_stdin;

    while (!g_stop.load(std::memory_order_acquire)) {
      // 1. Optional raw 48 kHz float32 mono mic stream on stdin: process at most
      //    one grain per iteration so incoming Haru/H3 traffic always drains cleanly.
      if (!stdin_eof && stdin_rem.size() < grain_bytes) {
        pollfd ipfd{STDIN_FILENO, POLLIN, 0};
        if (::poll(&ipfd, 1, 0) > 0 && (ipfd.revents & (POLLIN | POLLHUP))) {
          uint8_t tmp[4096];
          const ssize_t r = ::read(STDIN_FILENO, tmp, sizeof(tmp));
          if (r <= 0) {
            stdin_eof = true;
          } else {
            stdin_rem.insert(stdin_rem.end(), tmp, tmp + r);
          }
        }
      }
      if (stdin_rem.size() >= grain_bytes) {
        std::memcpy(mic_buf.data(), stdin_rem.data(), grain_bytes);
        stdin_rem.erase(stdin_rem.begin(),
                        stdin_rem.begin() + static_cast<long>(grain_bytes));
        bridge.process_mic(mic_buf.data(), nullptr, mic_buf.size(), clean_buf);
        if (bridge.stats().barge_in_triggered) {
          if (use_duopra) duopra.on_barge_in();
          h3.on_barge_in();
          bridge.send_control("{\"event\":\"barge_in_yield\"}");
        }
      }

      // 2. Poll Haru incoming frames (0x11 FRAME -> far ref + H3 ring + optional stdout,
      //    0x12 TEXT -> Duopra dispatch).
      try {
        if (bridge.poll_incoming(10, msg_type, payload)) {
          if (msg_type == static_cast<uint8_t>(FV_HARU_MSG_FRAME)) {
            const float* pcm = reinterpret_cast<const float*>(payload.data());
            const size_t n = payload.size() / sizeof(float);
            if (speaker_stdout && !payload.empty()) {
              write_fd_all(STDOUT_FILENO, payload.data(), payload.size());
            }
            h3.push_audio(pcm, n, bridge.stats().state);
            fv_h3_chunk_t c{};
            while (h3.pop_chunk(c)) {
              if (h3.connected()) {
                if (h3_wait_ack) {
                  fv_h3_wire_ack_t ack{};
                  h3.send_chunk_wire(c, 2000, &ack);
                } else {
                  h3.send_chunk_wire(c);
                  fv_h3_wire_ack_t ack{};
                  while (h3.poll_ack_wire(0, ack)) {}  // drain pending 0x22 acks non-blockingly
                }
              }
              std::fprintf(stderr,
                           "[H3 chunk %llu] v=%dlat(%df) a=%dlat t=[%.3f..%.3f] state=%s\n",
                           static_cast<unsigned long long>(c.chunk_index),
                           c.video_latents, c.video_frames, c.audio_latent_count,
                           c.video_start_sec, c.video_end_sec,
                           fv_duplex_state_name(c.duplex_state));
            }
          } else if (msg_type == static_cast<uint8_t>(FV_HARU_MSG_TEXT) && use_duopra) {
            std::string chunk(reinterpret_cast<const char*>(payload.data()), payload.size());
            if (!chunk.empty()) duopra.submit_turn(chunk);
          }
        }
      } catch (const std::runtime_error& e) {
        if (stdin_eof || g_stop.load(std::memory_order_acquire)) break;
        throw;
      }

      // 3. Inject verified Duopra spoken clauses back over 0x02 INJECT_TEXT.
      if (use_duopra) {
        fornace_voice::DuopraInjection inj;
        while (duopra.poll_injection(inj)) {
          if (inj.is_error) {
            std::fprintf(stderr, "[Duopra error] %s\n", inj.error_msg.c_str());
          } else if (!inj.text.empty()) {
            bridge.send_text_injection(inj.text);
          }
        }
      }
    }

    if (use_duopra) duopra.stop();
    h3.disconnect();
    bridge.disconnect();
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "fornace_haru_bridge: %s\n", e.what());
    return 1;
  }
}
