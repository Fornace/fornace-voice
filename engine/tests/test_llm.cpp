// Oracle parity test for the native Lm.5-0.5B backbone + prompt builder.
//
// Compares, against the MLX reference probes ($FORNACE_VOICE_ORACLE):
//   input_ids (exact), inputs_embeds, z_diff0/1 and stop_logits0/1 (<= 1e-4).
// The oracle's second decode step consumes the oracle's own aggregator output.
// Prompt-builder paths the oracle does not cover (speaker injection, voice-clone
// audio patches, BGM suppression) and KV cache growth are checked structurally.
// The mmap weight store is compared bit-for-bit against mx::load_safetensors, and
// fv_synthesize is run once over a two-fragment text so the batched fragment
// path is exercised end to end.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

#include <cstring>

#include "check.h"
#include "common/dims.h"
#include "model/lm_trunk.h"
#include "model/weights.h"
#include "fornace_voice.h"
#include "text/segment.h"

namespace {

constexpr int kHidden = fornace_voice::kLmHidden;

void check_tensor(const char* name, const mx::array& got, const mx::array& want, float tol) {
  mx::array a = mx::astype(mx::reshape(got, want.shape()), mx::float32);
  mx::array b = mx::astype(want, mx::float32);
  float maxd = mx::max(mx::abs(mx::subtract(a, b))).item<float>();
  float scale = mx::max(mx::abs(b)).item<float>();
  const bool ok = std::isfinite(maxd) && maxd <= tol;
  std::printf("%-22s max|diff| %.3e  tol %.0e  |ref|max %.3f  %s\n", name, maxd, tol, scale,
              ok ? "ok" : "FAIL");
  test::check(ok, name);
}

const mx::array& need(const std::unordered_map<std::string, mx::array>& w, const char* key) {
  auto it = w.find(key);
  if (it == w.end()) {
    std::printf("  FAIL oracle tensor '%s' missing\n", key);
    std::exit(2);
  }
  return it->second;
}

std::vector<int32_t> as_ids(const mx::array& a) {
  mx::array v = mx::astype(mx::reshape(a, {static_cast<int>(a.size())}), mx::int32);
  v.eval();
  const int32_t* p = v.data<int32_t>();
  return std::vector<int32_t>(p, p + v.size());
}

std::vector<int32_t> encode_of(const fornace_voice::BpeTokenizer& tok, const std::string& s) {
  return tok.encode(s);
}

int find_token(const std::vector<int32_t>& ids, int32_t token) {
  for (size_t i = 0; i < ids.size(); ++i) {
    if (ids[i] == token) return static_cast<int>(i);
  }
  return -1;
}

// True when `pat` appears as a contiguous run inside `ids`.
bool contains_run(const std::vector<int32_t>& ids, const std::vector<int32_t>& pat) {
  if (pat.empty() || ids.size() < pat.size()) return false;
  for (size_t i = 0; i + pat.size() <= ids.size(); ++i) {
    if (std::equal(pat.begin(), pat.end(), ids.begin() + i)) return true;
  }
  return false;
}

// The oracle prompt: description + zero-speaker placeholder + US_Emma voice design.
const char* kPrompt = "Please generate speech based on the following description.\n";
const char* kText = "I told it to laugh in the middle of a sentence [Laughter] and it actually did.";
const char* kInstruction =
    "{\"audio_sequence\": [{\"\u5e8f\u53f7\": 1, \"\u8bf4\u8bdd\u4eba\": \"speaker_1\", \"\u65b9\u8a00"
    "\": null, \"\u98ce\u683c\": null, \"\u8bed\u901f\": null, \"\u57fa\u9891\": null, \"\u97f3\u91cf"
    "\": null, \"\u60c5\u611f\": null, \"BGM\": {\"Genre\": null, \"Mood\": null, \"Instrument\":"
    " null, \"Theme\": null, \"ENV\": null, \"SNR\": null}, \"IP\": \"US_Emma\"}]}";
// MLX release that produced the oracle probes.
constexpr const char* kOracleMlxVersion = "0.32.2";

}  // namespace

float stop_probability(const fornace_voice::LmBackbone& model, const mx::array& z) {
  mx::array p = mx::astype(mx::softmax(model.stop_logits(z), std::vector<int>{0}), mx::float32);
  p.eval();
  return p.data<float>()[1];
}

int main() {
  const std::string model_dir = test::model_dir();
  const std::string oracle_path = test::oracle();
  constexpr float kTol = 1e-4f;

  std::printf("mlx (linked)           %s\n", mx::version());
  std::printf("model                  %s\n", model_dir.c_str());
  std::printf("oracle                 %s\n", oracle_path.c_str());

  auto oracle_load = mx::load_safetensors(oracle_path);
  const auto& o = oracle_load.first;

  fornace_voice::LmBackbone model;
  model.load(model_dir, mx::float32);

  // --- the mmap weight store against the copying loader --------------------
  // Same bytes, so the same tensors: eight spread over the file, compared by
  // memcmp on the host so a single differing bit would be caught.
  {
    const std::string ckpt = model_dir + "/model.safetensors";
    fornace_voice::WeightStore mapped = fornace_voice::map_safetensors(ckpt);
    auto copied = mx::load_safetensors(ckpt).first;
    const size_t step = std::max<size_t>(1, mapped.tensors.size() / 8);
    size_t seen = 0, compared = 0, differing = 0;
    for (const auto& kv : mapped.tensors) {
      if (seen++ % step != 0) continue;
      auto other = copied.find(kv.first);
      if (other == copied.end()) {
        std::printf("  FAIL '%s' is missing from mx::load_safetensors\n", kv.first.c_str());
        ++differing;
        continue;
      }
      mx::eval(kv.second);
      mx::eval(other->second);
      const bool same_shape = kv.second.shape() == other->second.shape();
      const bool same_dtype = kv.second.dtype() == other->second.dtype();
      const bool same_bytes =
          same_shape && same_dtype &&
          std::memcmp(kv.second.data<void>(), other->second.data<void>(),
                      kv.second.size() * kv.second.itemsize()) == 0;
      if (!same_bytes) {
        std::printf("  FAIL '%s' differs from mx::load_safetensors\n", kv.first.c_str());
        ++differing;
      }
      ++compared;
    }
    std::printf("%-22s %zu/%zu tensors, %zu differing\n", "map_safetensors", compared,
                mapped.tensors.size(), differing);
    test::check(differing == 0 && compared >= 8, "map_safetensors");
  }

  fornace_voice::PromptInput prompt =
      model.prepare_input_embed(kPrompt, kText, kInstruction, nullptr, true, nullptr, nullptr, "");

  const std::vector<int32_t> want_ids = as_ids(need(o, "input_ids"));
  const bool ids_ok = prompt.input_ids == want_ids;
  std::printf("%-22s %zu tokens, %s\n", "input_ids", prompt.input_ids.size(),
              ids_ok ? "exact" : "MISMATCH");
  if (!ids_ok) {
    for (size_t i = 0; i < std::min(prompt.input_ids.size(), want_ids.size()); ++i) {
      if (prompt.input_ids[i] != want_ids[i]) {
        std::printf("  first diff at %zu: got %d want %d\n", i, prompt.input_ids[i], want_ids[i]);
        break;
      }
    }
  }
  test::check(ids_ok, "input_ids");
  if (prompt.inputs_embeds.shape() != mx::Shape{1, static_cast<int>(want_ids.size()), kHidden}) {
    std::printf("  FAIL inputs_embeds shape [%d, %d, %d]\n", prompt.inputs_embeds.shape()[0],
                prompt.inputs_embeds.shape()[1], prompt.inputs_embeds.shape()[2]);
    return 2;
  }

  check_tensor("inputs_embeds", prompt.inputs_embeds, need(o, "inputs_embeds"), kTol);
  check_tensor("initial_history", prompt.initial_history, need(o, "hist0"), kTol);

  // --- two-step decode against the oracle -----------------------------------
  fornace_voice::KVCache cache;
  mx::array z0 = model.forward_step(prompt.inputs_embeds, cache);
  check_tensor("z_diff0", z0, need(o, "z_diff0"), kTol);
  check_tensor("stop_logits0", model.stop_logits(z0), need(o, "stop_logits0"), kTol);
  std::printf("%-22s stop_prob %.6f\n", "step0", stop_probability(model, z0));
  test::check(cache.offset == static_cast<int>(want_ids.size()), "cache offset after prefill");

  mx::array z1 = model.forward_step(need(o, "agg0"), cache);
  check_tensor("z_diff1", z1, need(o, "z_diff1"), kTol);
  check_tensor("stop_logits1", model.stop_logits(z1), need(o, "stop_logits1"), kTol);
  std::printf("%-22s stop_prob %.6f\n", "step1", stop_probability(model, z1));
  test::check(cache.offset == static_cast<int>(want_ids.size()) + 1, "cache offset after decode");

  // A reset cache replays the prefill identically.
  cache.reset();
  mx::array replay = model.forward_step(prompt.inputs_embeds, cache);
  check_tensor("z_diff0 (reset)", replay, need(o, "z_diff0"), kTol);

  // A cache smaller than the prefill must grow and still produce the same logits.
  fornace_voice::KVCache small;
  small.alloc_step = 32;
  mx::array z0_small = model.forward_step(prompt.inputs_embeds, small);
  mx::array z1_small = model.forward_step(need(o, "agg0"), small);
  check_tensor("z_diff0 (grow)", z0_small, need(o, "z_diff0"), kTol);
  check_tensor("z_diff1 (grow)", z1_small, need(o, "z_diff1"), kTol);

  // --- prompt-builder paths the oracle does not cover -----------------------
  const int32_t patch_id = encode_of(model.tokenizer(), "<audioPatch>")[0];

  // Speaker projection: row after <|vision_start|> must equal spk_head(spk).
  std::vector<float> spk_host(192);
  for (int i = 0; i < 192; ++i) spk_host[i] = 0.02f * std::sin(static_cast<float>(i) * 0.37f);
  mx::array spk(spk_host.begin(), mx::Shape{1, 192}, mx::float32);
  mx::array spk_row = model.speaker_head().project(spk);  // [1, 896]
  fornace_voice::PromptInput with_spk = model.prepare_input_embed(kPrompt, kText, "", &spk_row, false,
                                                         nullptr, nullptr, "");
  const int vision_start = encode_of(model.tokenizer(), "<|vision_start|>")[0];
  const int vision_pos = find_token(with_spk.input_ids, vision_start);
  test::check(vision_pos >= 0 && vision_pos + 1 < static_cast<int>(with_spk.input_ids.size()),
         "speaker anchor in prompt");
  if (vision_pos >= 0) {
    mx::array got = mx::reshape(mx::slice(with_spk.inputs_embeds, {0, vision_pos + 1, 0},
                                          {1, vision_pos + 2, kHidden}),
                                {1, kHidden});
    check_tensor("spk row", got, spk_row, 1e-6f);
  }

  // Voice cloning: prompt_hidden rows land on the <audioPatch> run after <audio>,
  // and the latent history keeps the last prompt patch.
  std::vector<float> hid_host(3 * kHidden);
  for (int i = 0; i < 3 * kHidden; ++i) hid_host[i] = 0.01f * std::cos(static_cast<float>(i) * 0.11f);
  std::vector<float> lat_host(3 * 64);
  for (int i = 0; i < 3 * 64; ++i) lat_host[i] = 0.05f * std::sin(static_cast<float>(i) * 0.23f);
  mx::array hid(hid_host.begin(), mx::Shape{1, 3, kHidden}, mx::float32);
  mx::array lat(lat_host.begin(), mx::Shape{1, 3, 64}, mx::float32);
  fornace_voice::PromptInput cloned = model.prepare_input_embed(kPrompt, kText, "", nullptr, true, &lat, &hid,
                                                       "a warm calm voice");
  const int audio_pos = find_token(cloned.input_ids, encode_of(model.tokenizer(), "<audio>")[0]);
  test::check(audio_pos >= 0, "<audio> anchor in prompt");
  const bool patch_run = audio_pos >= 3 &&
                         cloned.input_ids[audio_pos + 1] == patch_id &&
                         cloned.input_ids[audio_pos + 2] == patch_id &&
                         cloned.input_ids[audio_pos + 3] == patch_id;
  test::check(patch_run, "audioPatch run after <audio>");
  if (patch_run) {
    mx::array got = mx::slice(cloned.inputs_embeds, {0, audio_pos + 1, 0},
                              {1, audio_pos + 4, kHidden});
    check_tensor("audioPatch rows", got, hid, 1e-6f);
  }
  mx::array want_hist = mx::slice(lat, {0, 2, 0}, {1, 3, 64});
  check_tensor("latent history", cloned.initial_history, want_hist, 1e-6f);

  // BGM text already carries the structured fields, so the block is omitted.
  const std::string bgm =
      "Genre: ambient, Mood: calm, Instrument: piano, Theme: night, Duration: 8s";
  fornace_voice::PromptInput with_block = model.prepare_input_embed(kPrompt, "hello there", "", nullptr, false);
  fornace_voice::PromptInput no_block = model.prepare_input_embed(kPrompt, bgm, "", nullptr, false);
  const std::vector<int32_t> block_ids = encode_of(model.tokenizer(), " Text input:\n");
  test::check(contains_run(with_block.input_ids, block_ids), "text block present");
  test::check(!contains_run(no_block.input_ids, block_ids), "text block suppressed for BGM");

  // --- safe <= 3.5 s text splitter (ellipses, inline tags, run-ons) --------
  {
    const auto ell = fornace_voice::split_text("Pensavo ci volessero minuti... e invece!", 20);
    test::check(ell.size() == 1 && ell[0] == "Pensavo ci volessero minuti, e invece!",
                "split_text strips mid-sentence ellipsis");

    const auto tagged = fornace_voice::split_text(
        "[Surprise-oh] Pensavo ci volessero almeno dieci minuti, invece ha già finito tutto quanto, [Laughter] ed è davvero incredibile!",
        20);
    test::check(tagged.size() == 3, "split_text weights [Tag] as 8 units into 3 <=3.5s fragments");

    const auto runon = fornace_voice::split_text(
        "Quando siamo arrivati al porto la nave era già partita e nessuno di noi aveva voglia di parlare.",
        20);
    test::check(runon.size() == 2 && runon[1].rfind("e ", 0) == 0,
                "split_text splits run-on clause at conjunction");
  }

  // --- the batched fragment path end to end --------------------------------
  // Two fragments and a cached voice, which is the only configuration that runs
  // fragments as rows of one batch: a whole fv_synthesize through
  // <model_dir>/voices plus every audio sample checked for a finite value.
  {
    char err[512] = {0};
    fv_config_t cfg = fv_config_default();
    cfg.model_dir = model_dir.c_str();
    cfg.dtype = "bf16";
    fv_engine_t* eng = fv_engine_create(&cfg, err, sizeof(err));
    test::check(eng != nullptr, "fv_engine_create (batched)");
    if (eng != nullptr) {
      fv_request_t req = fv_request_default();
      req.text = "\u4eca\u5929\u5929\u6c14\u5f88\u597d\uff0c\u6211\u4eec\u4e00\u8d77\u53bb"
                 "\u516c\u56ed\u6563\u6b65\u5427\u3002\u665a\u98ce\u5f88\u8212\u670d\uff0c"
                 "\u5927\u5bb6\u90fd\u5f88\u5f00\u5fc3\u3002";
      req.language_id = "zh";
      req.voice_ref = "lingguang";
      req.seed = 7;
      fv_result_t res{};
      const int ok = fv_synthesize(eng, &req, &res, err, sizeof(err));
      if (!ok) std::printf("  fv_synthesize: %s\n", err);
      test::check(ok == 1, "fv_synthesize (batched)");
      if (ok == 1) {
        size_t nonfinite = 0;
        for (size_t i = 0; i < res.num_samples; ++i) {
          if (!std::isfinite(res.pcm[i])) ++nonfinite;
        }
        std::printf("%-22s %d fragments, %d latents, %.2f s audio, %zu non-finite samples\n",
                    "batched synthesis", res.text_fragments, res.latent_steps, res.duration_s,
                    nonfinite);
        test::check(res.text_fragments >= 2, "batched: two or more fragments");
        test::check(res.num_samples > 0 && nonfinite == 0, "batched: finite audio");
        fv_free_pcm(res.pcm);
      }

      // Directed synthesis with a cached voice: English emotion + speed normalize to the
      // trained Mandarin tokens and auto-disable prompt_latent so direction steers cadence.
      fv_request_t dreq = fv_request_default();
      dreq.task = "emotion";
      dreq.text = "今天天气很好。";
      dreq.language_id = "zh";
      dreq.voice_ref = "lingguang";
      dreq.emotion = "happy";
      dreq.speed = "slow";
      dreq.max_decode_steps = 24;
      dreq.seed = 7;
      fv_result_t dres{};
      const int dok = fv_synthesize(eng, &dreq, &dres, err, sizeof(err));
      if (!dok) std::printf("  fv_synthesize (directed): %s\n", err);
      test::check(dok == 1 && dres.num_samples > 0, "fv_synthesize (directed emotion+speed)");
      if (dok == 1) fv_free_pcm(dres.pcm);

      // Invalid emotion is rejected explicitly rather than silently passed into JSON.
      fv_request_t breq = dreq;
      breq.emotion = "not_an_emotion";
      fv_result_t bres{};
      const int bok = fv_synthesize(eng, &breq, &bres, err, sizeof(err));
      test::check(bok == 0, "fv_synthesize rejects unknown emotion");

      fv_engine_destroy(eng);
    }
  }

  if (test::g_failures > 0 && std::string(mx::version()) != kOracleMlxVersion) {
    std::printf(
        "\nnote: the oracle was produced with mlx %s and this binary links mlx %s. A\n"
        "      different fused nn.silu kernel moves the trunk by 1 ulp per layer, which\n"
        "      24 layers amplify to ~1e-2 at z_diff; rebuild against mlx %s to compare.\n",
        kOracleMlxVersion, mx::version(), kOracleMlxVersion);
  }
  return test::summary();
}
