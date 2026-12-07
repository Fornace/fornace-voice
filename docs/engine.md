# Engine

C++20 speech synthesis engine for Fornace Voice 0.5B on Apple Silicon (M1 through M5): 44.1 kHz audio from 12.5 Hz continuous latents, clean per-slice AudioVAE decode with 5 ms crossfade joins, sub-clause 80/160 ms streaming, inline vocalization and rhythm tags, freeform acting direction, voice design, emotion and attribute control, zero-shot voice cloning, and full-duplex audio with echo cancellation. Sources live in `engine/`; `Makefile` and `build/` stay at the repo root.

## Layout

| Path | What |
|---|---|
| `engine/include/` | Public C99 ABI: `fornace_voice.h` (`fv_*` synthesis), `fornace_voice_duplex.h` (`fvd_*` duplex tick and speaker render), `fornace_voice_bridge.h` (`fv_haru_*` 48 kHz AEC -> Haru-4B socket, `fv_duopra_*` async Eugeny/Scintilla dispatcher, `fv_h3_*` Imagineer H3 V3-CLEAN lock-step ring) |
| `engine/src/engine.cpp` | The `fv_*` synthesis engine (rolling-tail continuation, continuous 65-key AudioVAE, streaming and non-streaming parity) |
| `engine/src/expressive_rhythm.cpp` | Always-on 4-axis variable-rhythm & emotion-coherent prosody scheduler (`<f>`, `<s>`, `<p>`, conversational pacing) |
| `engine/src/model/` | LM trunk; AudioVAE encoder and decoder on one shared trunk (`vae_trunk`), full-sequence and streaming; latent aggregator and flow DiT (10/5-step Euler plus 1/2-step MeanFlow when `h_embedder`/`omega_embedder` are present); `cpu_caps.h` runtime ISA detection; isolated `bf16_neon_kernels.cpp` (`+bf16`) and `sme_dispatch_kernels.cpp` / `vae_native_step.cpp` / `vae_ffn_cpu.cpp` (`+bf16+sme+sme2`); `weights.cpp` maps `.safetensors` checkpoints without copying |
| `engine/src/text/` | Byte-level BPE tokenizer (`voice_bpe`); long-text splitter (`segment`) |
| `engine/src/duplex/` | Duplex engine (mic PCM to speaker PCM: AEC, kappa_t, encoder, heads, DiT, decoder; 4-slot or 1-slot additive), plus Haru-4B, Duopra, and H3 V3-CLEAN bridges |
| `engine/src/common/` | Shared helpers, WAV I/O, and model dimensions |
| `engine/tools/` | `fornace_voice` (`say`, `voices`, `doctor`, `serve`), `fornace_voice_cli`, `fornace_voice_showcase`, `fornace_voice_reproject`, `fornace_haru_bridge`, `encode/` (`fornace_voice_encode`) |
| `engine/tests/` | Parity and self tests |
| `engine/third_party/onnxruntime/` | ONNX Runtime 1.28 C API headers (loaded dynamically by `fornace_voice_encode`) |

## Long Text and Per-Slice Synthesis

`fv_synthesize` and `fv_synthesize_expressive` (both streaming and non-streaming) bound each slice to 20 units (`kMaxTextUnits = 20`: 10 plain words or 20 CJK characters) and join them cleanly. `text/segment` normalizes ellipses (`...` and `…`) into clean clause breaks so raw dots never cause pause buzz, weights inline vocalization tags (`[Surprise-oh]`, `[Surprise-ah]`, `[Laughter]`, `[Sigh]`, `[Breathing]`) as 8 units (~4 words / ~1.1 s), and cuts after sentence ends, then clause punctuation, then conjunctions or balanced word boundaries inside run-on clauses.

Across slices in both `fv_synthesize` and `fv_synthesize_stream`:
- **Clean speaker & reference anchoring**: plain undirected TTS keeps the studio reference clip (`prompt_latent`) across every slice; directed, emotion, and whisper requests with a `voice_ref` use clean speaker-only conditioning (`spk_proj`) on every slice without injecting out-of-distribution `<audioPatch>` latents; voice-design (`-v none`, no speaker embedding) carries slice 0's voiced latents into subsequent slices to hold the synthesized speaker consistent.
- **Clean per-slice AudioVAE decode**: each independent autoregressive slice decodes with its own fresh AudioVAE pass (full-context `decode_full` in non-streaming, fresh flushed `DecoderStreamState` per slice in streaming), trims trailing silence cleanly, and joins adjacent slices with a 5 ms raised-cosine crossfade.
- **Always-on expressive prosody & strict 2-step MeanFlow**: `fv_synthesize_expressive` and `fornace-voice say` / `serve` always run the unified emotion-coherent 4-axis clause scheduler with strict 2-step MeanFlow (no bypass modes or `--rhythm` switches).

### The 3-Second Piece Check

Audio quality holds up to about 3.0 s per piece and degrades past 3.0 s. `fv_last_piece_seconds(eng, out, cap)` returns the duration in seconds of every synthesized piece. `fornace-voice say` prints `longest N s` and warns on stderr past 3.0 s, and `serve` returns `longest_piece_s`. Write lines with sentences of about 8 words, at most one vocal tag per sentence, and full stops instead of long comma-chained clauses.

## Apple Silicon M1 through M5 Runtime Dispatch

Baseline translation units compile with `-march=armv8.5-a` (M1+ safe: NEON, DotProd, FP16). Higher-ISA kernels are compiled only into dedicated translation units and invoked strictly behind cached `sysctlbyname` runtime probes (`engine/src/model/cpu_caps.h`):

| TU | Compiler Flag | Runtime Gate | Fallback |
|---|---|---|---|
| All baseline TUs | `-march=armv8.5-a` | Always safe (M1+) | Native NEON / DotProd / Accelerate |
| `bf16_neon_kernels.cpp` | `-march=armv8.6-a+bf16` | `cpu_caps::has_bf16()` | Pure FP32 NEON (`dot16_tile_f32_fallback`, `dot32_tile_f32_fallback`, `boundary_m1_row4_f32_fallback`) |
| `sme_dispatch_kernels.cpp` | `-march=armv8.6-a+bf16+sme+sme2` | `cpu_caps::has_sme()` / `has_sme2()` | Accelerate / NEON Q8 & FP32 paths |
| `vae_native_step.cpp`, `vae_ffn_cpu.cpp` | `-march=armv8.6-a+bf16+sme+sme2` | `cpu_caps::has_sme()` / `has_sme2()` | Continuous MLX CPU `vae_trunk_step_chunks` + Accelerate |

## Cold Start

`fv_engine_create` parses the checkpoint once, `mmap`s `model.safetensors` without copying, and materializes every component with a single `mx::eval`. `<model_dir>/tokenizer.bpe` ships a pre-baked binary BPE cache keyed on the byte size and digest of `tokenizer.json`; set `FORNACE_VOICE_BAKE_BPE=<path>` during release staging to bake it.

## Full-Duplex and Live-Video Bridges (`fornace_voice_bridge.h`)

All three CPU-only bridges ship inside `libfornace_voice.dylib` behind `engine/include/fornace_voice_bridge.h`:

- **Haru-4B 48 kHz AEC bridge (`fv_haru_*`, CLI `build/fornace_haru_bridge`)**: PBFDAF linear echo cancellation (16 partitions = 170.7 ms @ 48 kHz) + GCC-PHAT bulk-delay estimator + smooth residual echo suppression + asymmetric backchannel/barge-in detector + optional 48 -> 24 kHz resampling over Haru's binary Unix socket.
- **Duopra async dispatcher (`fv_duopra_*`)**: Loopback-only HTTP/1.1 + incremental chunked SSE worker targeting Scintilla or Eugeny, stripping `<think>...</think>`, cleaning markdown/URLs, splitting clauses across all 8 languages, and cancelling in-flight sockets immediately on `fv_duopra_on_barge_in()`.
- **Imagineer H3 V3-CLEAN lock-step ring (`fv_h3_*`)**: Allocation-free power-of-two ring streaming native 48 kHz interleaved stereo PCM (`1200` frames per `40 Hz` latent, `FV_H3_FLAG_PCM_48KHZ`) on the exact clock `A(F) = floor((5*F + 1) / 3)` with Continuous-Second Timestamp RoPE arrays, priority-resolved 1-token duplex state, 10 ms raised-cosine barge-in fade-out, and byte-exact `0x21`/`0x22` H3DP AF_UNIX framing.
- **1-step / 2-step MeanFlow and 1-slot duplex**: Checkpoints carrying `flowloss.cfm.model.{h_embedder,omega_embedder}` automatically unlock single-branch compiled 1-step and 2-step solves with `omega = cfg / (1 + cfg)`. `fvd_config_t::slot_mode = 1` enables 1-slot 3-stream additive fusion.

## Build

```sh
make        # build/libfornace_voice.dylib, fornace_voice, fornace_voice_cli, fornace_voice_showcase, fornace_voice_encode, fornace_voice_reproject, fornace_haru_bridge
make test   # parity and self tests; inputs from FORNACE_VOICE_MODEL_DIR, FORNACE_VOICE_DUPLEX_DIR, FORNACE_VOICE_ORACLE, FORNACE_VOICE_ENCODER_ORACLE
```

Object files go to `build/obj/`, mirroring `engine/`. Needs MLX (`/opt/homebrew`), Metal, and Accelerate. `fornace_voice_encode` dynamically loads ONNX Runtime 1.28+ (`--ort-lib` overrides). The default model directory is `$HOME/Models/fornace-voice-current`.
