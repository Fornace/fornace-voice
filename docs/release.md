# Release

A release is a store directory, `~/Models/fornace-voice-<date>/`, published to Cloudflare R2 and installed by the model registry `~/works/repos/fornace-models` (`github.com/Fornace/fornace-models`).

| Step | Command (in `fornace-models`) | Does |
|---|---|---|
| Cut | `tools/cut_voice.sh [CHECKOUT] [WEIGHTS_EXPORT] [VOICES_DIR] [STORE_NAME]` | Builds the engine from the checkout's `HEAD` with `-march=armv8.5-a` baseline + isolated BF16/SME2 TUs, relocates it, stages MeanFlow weights, voices, `bin/fornace-voice`, `LICENSE`, the card, and `MANIFEST.json`, bakes `tokenizer.bpe`, hashes every file with BLAKE3 once, and writes `release.json` and `models/fornace-voice/sources.json` |
| Publish | `tools/publish.sh ~/Models/fornace-voice-<date>` | Uploads listed files not already at their size to `fornace-models/fornace-voice-<date>/` and checks every public URL's size |
| Promote | `fornace-models promote fornace-voice ... --sync-consumers --push` | Syncs `sources.json` and `generation.json` into consumers and pushes the registry |
| Install | `./install.sh fornace-voice` | Downloads with resume, verifies BLAKE3, and links `~/Models/fornace-voice-current` and `~/.local/bin/fornace-voice` |

## Contents of a Store

| Path | What |
|---|---|
| `bin/fornace-voice` | Main CLI (`say`, `voices`, `doctor`, `serve`) |
| `bin/fornace_voice_cli`, `bin/fornace_voice_encode`, `bin/fornace_voice_reproject`, `bin/fornace_haru_bridge` | Engine CLI, voice encoder, cache re-projector, and Haru AEC bridge |
| `lib/libfornace_voice.dylib`, `lib/libmlx.dylib`, `lib/libjaccl.dylib`, `lib/mlx.metallib` | Self-contained engine library and MLX runtime (nothing links outside macOS) |
| `include/fornace_voice.h`, `include/fornace_voice_duplex.h`, `include/fornace_voice_bridge.h` | Public C99 ABI headers |
| `model.safetensors`, `config.json`, `meanflow_provenance.json`, tokenizer files, `campplus.onnx` | MeanFlow 2-step fine-tune weights (bf16) and speaker encoder |
| `tokenizer.bpe` | Pre-baked binary tokenizer cache |
| `voices/` | Cached studio voices (`voices_cache.safetensors`, `voices_manifest.json`) |
| `fornace-voice.json` | Release card: default voice and language, seed, voices, and descriptions |
| `generation.json` | Engine decoding settings (`release/generation.json`) |
| `MANIFEST.json`, `release.json`, `README.md`, `LICENSE` | Release metadata, BLAKE3 file index, release readme, and license |

## Pre-baking the Tokenizer Cache

`tokenizer.bpe` is the binary tokenizer cache (`docs/engine.md`). `cut_voice.sh` bakes it during staging:

```sh
FORNACE_VOICE_DIR=$ST FORNACE_VOICE_BAKE_BPE=$ST/tokenizer.bpe $ST/bin/fornace-voice doctor
```

It is keyed on the byte count and checksum of `tokenizer.json`, so a stale file is never accepted for a different vocabulary.

## Cutting a New Release

Update the store name in `tools/cut_voice.sh` and `release/fornace-voice.json`, commit and push `fornace-voice` `main` first (the cut records `HEAD` in `MANIFEST.json`), then run `cut_voice.sh`, `publish.sh`, and `./install.sh fornace-voice`.
