// fornace_voice_cli: one synthesis through the fv_* C ABI, written as a WAV.

#include "fornace_voice.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

namespace {

void usage() {
  std::printf(
      "fornace_voice_cli — native Fornace Voice synthesis\n"
      "\n"
      "  --model-dir|--model DIR   checkpoint directory (default $HOME/Models/fornace-voice-current)\n"
      "  --dtype fp32|bf16|fp16    compute dtype (default bf16)\n"
      "  --text STR --lang XX      text and target language (long text is synthesized in\n"
      "                            fragments cut at its punctuation, then joined)\n"
      "  --voice-ref NAME          cached voice from <model>/voices\n"
      "  --no-prompt-latent        condition on the voice's speaker embedding only\n"
      "  --keep-prompt-latent      keep reference acoustic latents even when directed\n"
      "  --zero-spk                speaker block with a zeroed slot\n"
      "  --no-spk-block            no speaker block at all (the released SFT\n"
      "                            FREEFORM/VOICE_DESIGN prefix)\n"
      "  --task NAME               tts|multilingual|freeform|voice_design|ip|emotion|basic|dialect\n"
      "  --instruction/--style/--emotion/--speed/--pitch/--volume/--dialect/--ip STR\n"
      "  --cfg F --steps N --sigma F --temp F --max-steps N --seed N\n"
      "  --no-trim                 keep the untrimmed waveform\n"
      "  --raw-f32 FILE            write the returned float PCM (unquantized, but\n"
      "                            after the trailing-silence trim unless --no-trim)\n"
      "  --out|-o FILE             WAV path (default output.wav)\n"
      "  --no-warmup               skip the warmup synthesis\n");
}

}  // namespace

int main(int argc, char** argv) {
  fv_config_t cfg = fv_config_default();
  fv_request_t req = fv_request_default();
  const char* out_path = "output.wav";
  const char* raw_f32_path = nullptr;
  int warmup = 1;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> const char* {
      if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(1); }
      return argv[++i];
    };
    if (a == "--model-dir" || a == "--model") cfg.model_dir = next();
    else if (a == "--dtype") cfg.dtype = next();
    else if (a == "--task") req.task = next();
    else if (a == "--text") req.text = next();
    else if (a == "--lang") req.language_id = next();
    else if (a == "--voice-ref") req.voice_ref = next();
    else if (a == "--no-prompt-latent") req.use_prompt_latent = 0;
    else if (a == "--keep-prompt-latent") req.use_prompt_latent = 1;
    else if (a == "--zero-spk") req.speaker_slot = FV_SPEAKER_ZERO;
    else if (a == "--no-spk-block") req.speaker_slot = FV_SPEAKER_NONE;
    else if (a == "--ip") req.ip_voice = next();
    else if (a == "--instruction") req.instruction = next();
    else if (a == "--style") req.style = next();
    else if (a == "--emotion") req.emotion = next();
    else if (a == "--speed") req.speed = next();
    else if (a == "--pitch") req.pitch = next();
    else if (a == "--volume") req.volume = next();
    else if (a == "--dialect") req.dialect = next();
    else if (a == "--cfg") req.cfg_scale = std::strtof(next(), nullptr);
    else if (a == "--steps") req.flow_steps = std::atoi(next());
    else if (a == "--sigma") req.sigma = std::strtof(next(), nullptr);
    else if (a == "--temp") req.temperature = std::strtof(next(), nullptr);
    else if (a == "--max-steps") req.max_decode_steps = std::atoi(next());
    else if (a == "--seed") req.seed = std::strtoull(next(), nullptr, 10);
    else if (a == "--no-trim") req.trim_silence = 0;
    else if (a == "--no-warmup") warmup = 0;
    else if (a == "--raw-f32") raw_f32_path = next();
    else if (a == "--out" || a == "-o") out_path = next();
    else if (a == "-h" || a == "--help") { usage(); return 0; }
    else { std::fprintf(stderr, "Unknown option: %s\n", a.c_str()); return 1; }
  }

  char err[512] = {0};
  fv_engine_t* eng = fv_engine_create(&cfg, err, sizeof(err));
  if (!eng) {
    std::fprintf(stderr, "Failed to create engine: %s\n", err);
    return 1;
  }

  if (warmup) {
    fv_request_t wreq = req;
    wreq.max_decode_steps = 6;
    fv_result_t wres{};
    if (fv_synthesize(eng, &wreq, &wres, err, sizeof(err))) {
      fv_free_pcm(wres.pcm);
    }
  }

  fv_result_t res{};
  if (!fv_synthesize(eng, &req, &res, err, sizeof(err))) {
    std::fprintf(stderr, "Synthesis failed: %s\n", err);
    fv_engine_destroy(eng);
    return 1;
  }

  if (!fv_save_wav(out_path, res.pcm, res.num_samples, res.sample_rate)) {
    std::fprintf(stderr, "Failed to write WAV: %s\n", out_path);
    fv_free_pcm(res.pcm);
    fv_engine_destroy(eng);
    return 1;
  }

  if (raw_f32_path) {
    std::ofstream raw(raw_f32_path, std::ios::binary);
    raw.write(reinterpret_cast<const char*>(res.pcm),
              static_cast<std::streamsize>(res.num_samples * sizeof(float)));
    raw.close();
    if (!raw) {
      std::fprintf(stderr, "Failed to write raw float32: %s\n", raw_f32_path);
      fv_free_pcm(res.pcm);
      fv_engine_destroy(eng);
      return 1;
    }
  }

  std::printf("[fornace-voice] Saved %s | fragments=%d | steps=%d | audio=%.2fs (%zu samples @ %dHz) | prefill=%.1fms | ar+flow=%.1fms | vae=%.1fms | total=%.1fms | RTF=%.3f\n",
              out_path, res.text_fragments, res.latent_steps, res.duration_s, res.num_samples, res.sample_rate,
              res.prefill_ms, res.ar_flow_ms, res.vae_decode_ms, res.total_ms, res.rtf);
  const fv_generation_t& g = res.generation;
  std::printf("[fornace-voice] effective generation: sample_rate=%d cfg=%.3f flow_steps=%d sigma=%.3f temperature=%.3f sway=%.3f use_epss=%d declared_max_decode_steps=%d applied_decode_budget=%d max_cache_len=%d stop_threshold=%.3f min_decode_steps=%d silence=frame %.3fs threshold %.6f tail %.3fs\n",
              g.sample_rate, g.cfg_scale, g.flow_steps, g.sigma, g.temperature,
              g.sway_sampling_coef, g.use_epss, g.max_decode_steps, g.applied_decode_steps,
              g.max_cache_len, g.stop_threshold, g.min_decode_steps, g.silence_frame_seconds,
              g.silence_threshold, g.silence_tail_seconds);
  std::printf("[fornace-voice] raw float PCM: %s\n",
              raw_f32_path ? (req.trim_silence ? "written after trailing-silence trim"
                                               : "written untrimmed (--no-trim)")
                           : "not requested");

  fv_free_pcm(res.pcm);
  fv_engine_destroy(eng);
  return 0;
}
