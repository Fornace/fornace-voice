# Voices

The voices of a release are listed once in `release/fornace-voice.json`: `id`, `name`, `language`, `gender`, `description`, and `source`, plus `default_voice`, `default_language`, and per-language `default_voices`. `fornace-voice voices` prints them from the installed release, and Favilla and Imagineer read `fornace-voice.json` directly.

## What a Cached Voice Is

`voices/voices_cache.safetensors` holds four tensors per voice and `voices/voices_manifest.json` holds the reference transcript and its length in latent steps (80 ms each):

| Tensor | Made from | Depends on the weights |
|---|---|---|
| `spk_emb` `[1,192]` | CAMPPlus speaker embedding of the recording | no |
| `prompt_latent` `[1,T,64]` | AudioVAE encoder latents of the recording | no |
| `spk_proj` `[1,896]` | `spk_head(spk_emb)` | yes |
| `prompt_hidden` `[1,T,896]` | `linear_proj_audio(prompt_latent)` | yes |

Fine-tuning trains `spk_head` and `linear_proj_audio`, so a base model's cache does not fit a fine-tune. The cache of a fine-tune is its base's cache passed through `fornace_voice_reproject`, which keeps the first two tensors byte-identical and recomputes the last two with the fine-tune's own heads.

## Studio Voices

The current promoted release ships **16 real-human studio voices** across 4 promoted languages (`en`, `it`, `ja`, `zh` — 2 feminine and 2 masculine per language), each encoded from 44.1 kHz mono studio speech references (zero synthetic seeds) and re-projected onto the MeanFlow release weights.

| Directory | What |
|---|---|
| `voice-sources/` | Reference WAVs (44.1 kHz mono PCM16, -23.5 dB RMS) and verbatim transcripts |
| `base-voices/` | Voices encoded with the base model (`fornace_voice_encode`) |
| `voices/` | Voices re-projected through the release heads (`fornace_voice_reproject`), with `reproject.json` |

## Rebuilding the Voice Cache

1. Encode recordings via `build/fornace_voice_encode` (`align_samples: 3528`, `posterior: mean`, `dtype: fp32`, `pad: front`, `speaker: true`) and assemble `base-voices/voices_cache.safetensors` + `voices_manifest.json`.
2. Re-project through the release weights:
   `build/fornace_voice_reproject --base-voices base-voices --model-dir export-meanflow-step_00002400 --out voices`
   (the output directory must not exist).
3. Cut the release (`docs/release.md`).
