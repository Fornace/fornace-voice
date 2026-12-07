// fornace_voice_encode: native AudioVAE feature producer for the corpus and the voice cache.
//
//   fornace_voice_encode --plan PLAN.json --out OUT.safetensors [--model-dir DIR]
//               [--dtype fp32|bf16] [--posterior mean|sample] [--seed N]
//               [--campplus FILE] [--ort-lib FILE]
//
//   PLAN.json: {"align_samples": 3528, "posterior": "mean", "dtype": "fp32",
//               "items": [{"id": "clip.target", "wav": "clip.wav", "format": "wav",
//                          "start": 0, "end": -1, "pad": "tail", "hidden": false,
//                          "speaker": true}]}
//
// Plan keys override the same flags. Item keys: id, wav, format ("wav"), start
// and end (44100 Hz sample indices, end exclusive, -1 = end of file), pad
// (front|prompt, tail|target, none), hidden (default: true for front-padded
// items) and speaker (default true). Keep a plan grouped by source: one source
// decode stays resident at a time.
//
// Per item it writes:
//   <id>.latent         [T, 64]      frozen AudioVAE prompt/target latent
//   <id>.prompt_hidden  [1, T, 896]  linear_proj_audio rows (hidden items)
//   <id>.spk_emb        [1, 192]     raw CAMPPlus speaker embedding (no L2 norm)
//   <id>.spk_proj       [1, 896]     spk_head(spk_emb)
//
// Alignment: an item is zero padded to a multiple of the 80 ms grid
// (882 * 4 = 3528 samples: encoder hop x AudioVAE patch x DiT patch), so the
// latent row count is exactly encoded_samples / 3528. Prompt items pad at the
// front (keeping the end of the prompt, which seeds the AR history), target
// items pad at the tail (keeping the acoustic onset).
//
// Speaker: the official campplus.onnx graph through the installed ONNX Runtime
// on CPU (1.28 or later, found as spk_campplus.h describes, or --ort-lib), on a
// 16 kHz resample of the same span (kaldi fbank 80 mel, per-utterance mean
// removal). spk_head consumes the raw, un-normalised vector.
//
// Posterior: "mean" (default) is the deterministic posterior mean, the contract
// of the voice cache. "sample" draws eps ~ N(0, 1) in the reference [1, 64, T]
// layout with seed + item index; the native RNG is not bit-equal to the MLX
// Python RNG, so sampling mode is never claimed equivalent.

#include <CommonCrypto/CommonDigest.h>
#include <mlx/memory.h>
#include <mlx/mlx.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/dims.h"
#include "common/json.h"
#include "common/util.h"
#include "kaldi_fbank.h"
#include "model/aggregator.h"
#include "model/lm_trunk.h"
#include "model/vae_encoder.h"
#include "model/weights.h"
#include "spk_campplus.h"

namespace mx = mlx::core;
using fornace_voice::Json;

namespace {

// MLX buffer-cache bound: one item's intermediates repeat their shapes layer
// after layer, the next item's shapes differ, so only intra-item reuse pays.
constexpr size_t kCacheLimitBytes = size_t{256} << 20;

[[noreturn]] void die(const std::string& msg) { throw std::runtime_error(msg); }

uint64_t file_size(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f.good()) die("cannot open " + path);
  return static_cast<uint64_t>(f.tellg());
}

std::string sha256_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f.good()) die("cannot open " + path);
  CC_SHA256_CTX ctx;
  CC_SHA256_Init(&ctx);
  std::vector<char> buf(1 << 20);
  while (f.good()) {
    f.read(buf.data(), static_cast<std::streamsize>(buf.size()));
    const std::streamsize n = f.gcount();
    if (n > 0) CC_SHA256_Update(&ctx, buf.data(), static_cast<CC_LONG>(n));
  }
  unsigned char digest[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256_Final(digest, &ctx);
  static const char* hex = "0123456789abcdef";
  std::string out;
  out.reserve(2 * CC_SHA256_DIGEST_LENGTH);
  for (unsigned char c : digest) {
    out.push_back(hex[c >> 4]);
    out.push_back(hex[c & 0x0f]);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Waveform input: 44100 Hz mono. The container format is validated, never
// guessed, and multichannel input is rejected rather than downmixed.
// ---------------------------------------------------------------------------

uint32_t rd_u32(const unsigned char* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

uint16_t rd_u16(const unsigned char* p) {
  return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}

std::vector<float> read_wav(const std::string& path, int expect_rate) {
  const uint64_t size = file_size(path);
  if (size < 44) die("WAV too short: " + path);
  std::ifstream f(path, std::ios::binary);
  std::vector<unsigned char> bytes(static_cast<size_t>(size));
  f.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size));
  if (!f.good() && !f.eof()) die("read error: " + path);
  if (std::memcmp(bytes.data(), "RIFF", 4) != 0 || std::memcmp(bytes.data() + 8, "WAVE", 4) != 0) {
    die("not a RIFF/WAVE file: " + path);
  }

  uint16_t format = 0, channels = 0, bits = 0, block_align = 0;
  uint32_t rate = 0;
  const unsigned char* data_ptr = nullptr;
  size_t data_len = 0;

  size_t pos = 12;
  while (pos + 8 <= bytes.size()) {
    const unsigned char* hdr = bytes.data() + pos;
    char id[5] = {0};
    std::memcpy(id, hdr, 4);
    const uint32_t chunk = rd_u32(hdr + 4);
    const size_t body = pos + 8;
    if (body + chunk > bytes.size()) {
      if (std::string(id) == "data") {
        // Truncated final chunk: use what exists rather than reading past the file.
        data_ptr = bytes.data() + body;
        data_len = bytes.size() - body;
      }
      break;
    }
    if (std::string(id) == "fmt ") {
      if (chunk < 16) die("short fmt chunk: " + path);
      format = rd_u16(hdr + 8);
      channels = rd_u16(hdr + 10);
      rate = rd_u32(hdr + 12);
      block_align = rd_u16(hdr + 20);
      bits = rd_u16(hdr + 22);
      if (format == 0xfffe) {
        if (chunk < 40) die("short WAVE_FORMAT_EXTENSIBLE fmt chunk: " + path);
        // SubFormat GUID: first two bytes carry the effective format tag.
        format = rd_u16(hdr + 8 + 24);
      }
    } else if (std::string(id) == "data") {
      data_ptr = bytes.data() + body;
      data_len = chunk;
    }
    pos = body + chunk + (chunk & 1);
  }
  if (data_ptr == nullptr) die("no data chunk: " + path);
  if (channels != 1) {
    die("WAV must be mono, got " + std::to_string(channels) + " channels: " + path);
  }
  if (expect_rate > 0 && static_cast<int>(rate) != expect_rate) {
    die("WAV must be " + std::to_string(expect_rate) + " Hz, got " + std::to_string(rate) +
        " Hz: " + path);
  }

  const size_t width = bits / 8;
  if (width == 0) die("invalid sample width in " + path);
  const size_t avail = data_len / width;
  std::vector<float> out(avail);
  if (format == 1) {  // integer PCM
    if (block_align != width) die("unexpected block align in " + path);
    if (width == 2) {
      const int16_t* s = reinterpret_cast<const int16_t*>(data_ptr);
      for (size_t i = 0; i < avail; ++i) out[i] = static_cast<float>(s[i]) / 32768.0f;
    } else if (width == 3) {
      for (size_t i = 0; i < avail; ++i) {
        const unsigned char* b = data_ptr + 3 * i;
        int32_t v = static_cast<int32_t>(b[0]) | (static_cast<int32_t>(b[1]) << 8) |
                    (static_cast<int32_t>(b[2]) << 16);
        if (v >= (1 << 23)) v -= (1 << 24);
        out[i] = static_cast<float>(v) / static_cast<float>(1 << 23);
      }
    } else if (width == 4) {
      const int32_t* s = reinterpret_cast<const int32_t*>(data_ptr);
      for (size_t i = 0; i < avail; ++i) out[i] = static_cast<float>(s[i]) / 2147483648.0f;
    } else {
      die("unsupported PCM width " + std::to_string(bits) + " in " + path);
    }
  } else if (format == 3) {  // IEEE float
    if (width != 4) die("unsupported float width " + std::to_string(bits) + " in " + path);
    const float* s = reinterpret_cast<const float*>(data_ptr);
    std::memcpy(out.data(), s, avail * sizeof(float));
  } else {
    die("unsupported WAV format tag " + std::to_string(format) + " in " + path);
  }
  for (size_t i = 0; i < out.size(); ++i) {
    if (!std::isfinite(out[i])) die("non-finite sample in " + path);
  }
  return out;
}

// ---------------------------------------------------------------------------
// 44100 Hz -> 16000 Hz for the CAMPPlus front end: rational 160/441 polyphase
// Kaiser-windowed sinc, designed and normalised once per phase.
// ---------------------------------------------------------------------------

double bessel_i0(double x) {
  double sum = 1.0, term = 1.0;
  for (int k = 1; k < 64; ++k) {
    term *= (x / (2.0 * k)) * (x / (2.0 * k));
    sum += term;
    if (term < 1e-18 * sum) break;
  }
  return sum;
}

struct Polyphase16k {
  static constexpr int kL = 160;   // 16000 = 44100 * 160 / 441
  static constexpr int kM = 441;
  static constexpr int kTaps = 384;  // taps per phase, input-sample units

  std::vector<float> coef;  // [kL][kTaps]

  Polyphase16k() {
    coef.assign(static_cast<size_t>(kL) * kTaps, 0.0f);
    const double fc_hz = 7900.0;            // passband edge, just under 8 kHz
    const double fc_n = fc_hz / 44100.0;    // cycles per input sample
    const double beta = 8.0;
    const double i0_beta = bessel_i0(beta);
    const int half = kTaps / 2;
    for (int p = 0; p < kL; ++p) {
      double sum = 0.0;
      for (int k = 0; k < kTaps; ++k) {
        // tap k weighs input c - half + 1 + k for an output at c + p/kL: its distance from the output instant
        const double j = static_cast<double>(-half + 1 + k) - static_cast<double>(p) / kL;
        const double x = j / half;
        const double w = std::fabs(x) >= 1.0
                             ? 0.0
                             : bessel_i0(beta * std::sqrt(std::max(0.0, 1.0 - x * x))) / i0_beta;
        const double s = 2.0 * fc_n *
                         (std::fabs(j) < 1e-12 ? 1.0 : std::sin(2.0 * M_PI * fc_n * j) /
                                                         (2.0 * M_PI * j));
        coef[static_cast<size_t>(p) * kTaps + k] = static_cast<float>(s * w);
        sum += s * w;
      }
      for (int k = 0; k < kTaps; ++k) coef[static_cast<size_t>(p) * kTaps + k] /= static_cast<float>(sum);
    }
  }
};

std::vector<float> resample_16k(const std::vector<float>& in) {
  static const Polyphase16k filter;
  const int64_t n_in = static_cast<int64_t>(in.size());
  const int64_t n_out = static_cast<int64_t>(std::llround(
      static_cast<double>(n_in) * 16000.0 / 44100.0));
  std::vector<float> out(static_cast<size_t>(n_out), 0.0f);
  const int half = Polyphase16k::kTaps / 2;
  for (int64_t m = 0; m < n_out; ++m) {
    const int64_t t = m * Polyphase16k::kM;
    const int64_t c = t / Polyphase16k::kL;
    const int phase = static_cast<int>(t - c * Polyphase16k::kL);
    const float* h = filter.coef.data() + static_cast<size_t>(phase) * Polyphase16k::kTaps;
    double acc = 0.0;
    for (int k = 0; k < Polyphase16k::kTaps; ++k) {
      const int64_t idx = c - half + 1 + k;
      if (idx < 0 || idx >= n_in) continue;
      acc += static_cast<double>(h[k]) * in[static_cast<size_t>(idx)];
    }
    out[static_cast<size_t>(m)] = static_cast<float>(acc);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Plan
// ---------------------------------------------------------------------------

enum class Pad { kFront, kTail, kNone };

struct Item {
  std::string id;
  std::string wav;
  int64_t start = 0;
  int64_t end = -1;
  Pad pad = Pad::kFront;
  bool hidden = false;
  bool hidden_set = false;
  bool speaker = true;
};

Pad parse_pad(const std::string& s) {
  if (s == "front" || s == "prompt") return Pad::kFront;
  if (s == "tail" || s == "target") return Pad::kTail;
  if (s == "none") return Pad::kNone;
  die("pad must be one of front|tail|none, got '" + s + "'");
}

// Deterministic zero padding to the alignment grid on the side the role needs.
std::vector<float> pad_to_align(const std::vector<float>& pcm, int align, Pad side) {
  const int64_t n = static_cast<int64_t>(pcm.size());
  const int64_t rem = n % align;
  if (side == Pad::kNone) {
    if (rem != 0) {
      die("pad=none requires a span whose sample count is a multiple of " + std::to_string(align) +
          ", got " + std::to_string(n));
    }
    return pcm;
  }
  const int64_t pad = rem == 0 ? 0 : align - rem;
  std::vector<float> out(static_cast<size_t>(n + pad), 0.0f);
  if (side == Pad::kFront) {
    std::memcpy(out.data() + pad, pcm.data(), sizeof(float) * static_cast<size_t>(n));
  } else {
    std::memcpy(out.data(), pcm.data(), sizeof(float) * static_cast<size_t>(n));
  }
  return out;
}

struct Options {
  std::string model_dir = fornace_voice::default_model_dir();
  std::string dtype = "fp32";
  std::string campplus;  // default <model_dir>/campplus.onnx
  std::string ort_lib;   // default: the installed runtime (spk_campplus.h)
  std::string plan;
  std::string out;
  std::string posterior = "mean";
  unsigned seed = 20261027u;
  int align = fornace_voice::kTickSamples;
};

void usage() {
  std::printf(
      "fornace_voice_encode --plan PLAN.json --out OUT.safetensors [--model-dir DIR]\n"
      "            [--dtype fp32|bf16] [--posterior mean|sample] [--seed N]\n"
      "            [--campplus FILE] [--ort-lib FILE]\n"
      "Plan format and outputs: see the header of engine/tools/encode/fornace_voice_encode.cpp.\n");
}

Options parse_args(int argc, char** argv) {
  Options o;
  auto need = [&](int i) -> std::string {
    if (i + 1 >= argc) die(std::string("missing value for ") + argv[i]);
    return argv[i + 1];
  };
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--model-dir") o.model_dir = need(i++);
    else if (a == "--plan") o.plan = need(i++);
    else if (a == "--out") o.out = need(i++);
    else if (a == "--dtype") o.dtype = need(i++);
    else if (a == "--posterior") o.posterior = need(i++);
    else if (a == "--seed") o.seed = static_cast<unsigned>(std::stoul(need(i++)));
    else if (a == "--campplus") o.campplus = need(i++);
    else if (a == "--ort-lib") o.ort_lib = need(i++);
    else if (a == "-h" || a == "--help") {
      usage();
      std::exit(0);
    } else {
      die("unknown argument '" + a + "' (try --help)");
    }
  }
  if (o.plan.empty()) die("--plan is required");
  if (o.out.empty()) die("--out is required");
  return o;
}

std::vector<Item> load_plan(const std::string& path, Options& o) {
  std::string err;
  Json::Ptr root = Json::parse(fornace_voice::read_text_file(path), err);
  if (!root) die("failed to parse " + path + ": " + err);
  if (!root->is_obj()) die(path + ": plan must be a JSON object");
  for (const auto& kv : root->obj) {
    if (kv.first == "align_samples") o.align = static_cast<int>(kv.second->int_value());
    else if (kv.first == "posterior") o.posterior = kv.second->str;
    else if (kv.first == "dtype") o.dtype = kv.second->str;
    else if (kv.first == "model_dir") o.model_dir = kv.second->str;
    else if (kv.first != "items") die(path + ": unsupported plan key '" + kv.first + "'");
  }
  const Json& items = (*root)["items"];
  if (!items.is_arr() || items.arr.empty()) die(path + ": 'items' must be a non-empty array");

  std::vector<Item> out;
  out.reserve(items.arr.size());
  for (const auto& p : items.arr) {
    if (!p->is_obj()) die(path + ": each item must be an object");
    Item it;
    for (const auto& kv : p->obj) {
      if (kv.first == "id") it.id = kv.second->str;
      else if (kv.first == "wav") it.wav = kv.second->str;
      else if (kv.first == "start") it.start = kv.second->int_value();
      else if (kv.first == "end") it.end = kv.second->int_value();
      else if (kv.first == "pad") it.pad = parse_pad(kv.second->str);
      else if (kv.first == "hidden") {
        it.hidden = kv.second->b;
        it.hidden_set = true;
      } else if (kv.first == "speaker") it.speaker = kv.second->b;
      else if (kv.first == "format") {
        if (kv.second->str != "wav") die(path + ": format must be wav, got '" + kv.second->str + "'");
      } else die(path + ": unsupported item key '" + kv.first + "'");
    }
    if (it.id.empty()) die(path + ": item without id");
    if (it.wav.empty()) die(path + ": item '" + it.id + "' has no wav");
    // A front-padded item is a prompt: its hidden rows are the voice-cache contract.
    if (!it.hidden_set) it.hidden = (it.pad == Pad::kFront);
    out.push_back(std::move(it));
  }
  return out;
}

// Frozen AudioVAE encoder, latent aggregator rows, spk_head and CAMPPlus.
struct Encoder {
  std::string model_sha256;
  fornace_voice::VaeEncoder vae;
  fornace_voice::LatentAggregator aggregator;
  fornace_voice::SpeakerHead spk_head;  // float32
  fornace_voice::CampplusSpeaker campplus;

  void load(const Options& o) {
    const mx::Dtype dtype = fornace_voice::parse_dtype(o.dtype);
    if (dtype == mx::float16) die("--dtype must be fp32 or bf16");
    model_sha256 = sha256_file(o.model_dir + "/model.safetensors");
    const fornace_voice::WeightMap weights = fornace_voice::load_model_weights(o.model_dir);
    vae.load(weights, dtype);
    aggregator.load(weights, dtype);
    spk_head.load(weights, mx::float32);
    campplus.load(o.campplus, o.ort_lib);
    std::printf("[encode] onnxruntime %s\n", fornace_voice::CampplusSpeaker::runtime().c_str());
  }
};

}  // namespace

int main(int argc, char** argv) {
  try {
    Options o = parse_args(argc, argv);
    std::vector<Item> items = load_plan(o.plan, o);
    if (o.posterior != "mean" && o.posterior != "sample") {
      die("posterior must be mean or sample, got '" + o.posterior + "'");
    }
    if (o.align <= 0 || o.align % fornace_voice::kTickSamples != 0) {
      die("align_samples must be a positive multiple of 3528, got " + std::to_string(o.align));
    }
    if (o.campplus.empty()) o.campplus = o.model_dir + "/campplus.onnx";

    Encoder enc;
    enc.load(o);
    mx::set_cache_limit(kCacheLimitBytes);

    std::string source_path;      // one decoded source stays resident at a time
    std::vector<float> source;
    std::unordered_map<std::string, mx::array> tensors;
    for (size_t idx = 0; idx < items.size(); ++idx) {
      const Item& it = items[idx];
      if (it.wav != source_path) {
        source = read_wav(it.wav, fornace_voice::kSampleRate);
        source_path = it.wav;
      }
      const int64_t n = static_cast<int64_t>(source.size());
      const int64_t start = it.start;
      const int64_t end = it.end < 0 ? n : it.end;
      if (start < 0 || end > n || start >= end) {
        die("invalid span [" + std::to_string(start) + ", " + std::to_string(end) + ") for " +
            it.wav + " with " + std::to_string(n) + " samples");
      }
      const std::vector<float> span(source.begin() + start, source.begin() + end);
      const std::vector<float> padded = pad_to_align(span, o.align, it.pad);

      // Every latent row covers exactly one 80 ms tick (3528 samples).
      const int rows = static_cast<int>(padded.size() / fornace_voice::kTickSamples);
      mx::array wf(padded.data(), mx::Shape{1, static_cast<int>(padded.size())}, mx::float32);
      mx::array latent = mx::array(0.0f);
      if (o.posterior == "sample") {
        mx::random::seed(o.seed + idx);
        mx::array noise = mx::random::normal({1, fornace_voice::kLatentDim, rows}, mx::float32);
        mx::eval(noise);
        latent = enc.vae.encode_full(wf, &noise);
      } else {
        latent = enc.vae.encode_full(wf);
      }
      mx::eval(latent);
      if (latent.shape() != mx::Shape{1, rows, fornace_voice::kLatentDim}) {
        die("encoder returned shape mismatch for " + it.id);
      }
      mx::array latent_2d = mx::reshape(latent, {rows, fornace_voice::kLatentDim});
      tensors.insert_or_assign(it.id + ".latent", latent_2d);

      if (it.hidden) {
        // linear_proj_audio per latent row: T independent length-1 sequences,
        // which is what the reference Aggregator computes for x.reshape(-1, 1, DIM).
        mx::array rows_in = mx::reshape(latent_2d, {rows, 1, fornace_voice::kLatentDim});
        mx::array hidden =
            mx::reshape(enc.aggregator.aggregate(rows_in), {1, rows, fornace_voice::kLmHidden});
        mx::eval(hidden);
        tensors.insert_or_assign(it.id + ".prompt_hidden", hidden);
      }

      if (it.speaker) {
        // Speaker features come from the unpadded span, resampled to 16 kHz.
        const std::vector<float> pcm16 = resample_16k(span);
        if (pcm16.size() < 400) die("span too short for the 16 kHz fbank front end: " + it.id);
        const int64_t frames = fornace_voice::kaldi_fbank_frames(static_cast<int64_t>(pcm16.size()));
        std::vector<float> feat = fornace_voice::kaldi_fbank80(pcm16.data(), static_cast<int64_t>(pcm16.size()));
        if (feat.empty()) die("fbank produced no frames for " + it.id);
        const std::vector<float> speaker = enc.campplus.embed(feat, static_cast<int>(frames));
        mx::array emb(speaker.data(), mx::Shape{1, fornace_voice::kSpeakerDim}, mx::float32);
        mx::eval(emb);
        mx::array proj = enc.spk_head.project(emb);
        mx::eval(proj);
        tensors.insert_or_assign(it.id + ".spk_emb", emb);
        tensors.insert_or_assign(it.id + ".spk_proj", proj);
      }

      std::printf("[encode] %-24s [%lld,%lld) valid=%lld encoded=%zu rows=%d\n", it.id.c_str(),
                  static_cast<long long>(start), static_cast<long long>(end),
                  static_cast<long long>(end - start), padded.size(), rows);
      std::fflush(stdout);
      mx::clear_cache();  // return this item's free buffers before the next item's shapes
    }

    mx::save_safetensors(o.out, tensors,
                         {{"producer", "fornace-voice/fornace_voice_encode"},
                          {"model_sha256", enc.model_sha256},
                          {"posterior", o.posterior},
                          {"alignment_samples", std::to_string(o.align)}});
    std::printf("[done] %zu item(s) -> %s\n", items.size(), o.out.c_str());
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "fornace_voice_encode: %s\n", e.what());
    return 1;
  }
}
