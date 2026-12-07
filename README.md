# fornace-voice

Multilingual speech for Apple Silicon (M1 through M5): Fornace Voice 0.5B shipped with 32 studio voices across 8 languages (`en`, `it`, `es`, `fr`, `de`, `ja`, `ko`, `zh`), 44.1 kHz audio, clean multi-slice synthesis, and a native C++20 engine with Metal 4.1 and runtime-dispatched Apple Silicon CPU execution. No Python, no network, no API key.

```sh
gh repo clone Fornace/fornace-models ~/works/repos/fornace-models   # once
cd ~/works/repos/fornace-models && ./install.sh fornace-voice

fornace-voice say "Everything is ready for today's review. All systems are running smoothly." --play
```

The install downloads about 3.2 GB from Cloudflare R2, verifies every file's BLAKE3 digest, and links `~/Models/fornace-voice-current` and `~/.local/bin/fornace-voice`. Needs macOS on Apple Silicon (M1 through M5), `b3sum`, `curl`, and `python3`.

## Quick Use

```sh
fornace-voice say "Welcome to Favilla. Pick a project folder or start asking questions." -o welcome.wav
fornace-voice say "Quando siamo arrivati al porto, la nave era già partita." -o porto.wav
fornace-voice say "[Laughter] Tout est prêt pour aujourd'hui." -v fr-chloe -e happy -o line.wav
fornace-voice say "Basta rimandare questo problema. Apriamo subito il codice." -v it-lorenzo -e angry --speed fast -o angry.wav
fornace-voice say -f script.txt -o narration.wav     # a file, or standard input
fornace-voice voices                                 # id, language, gender, name, description
fornace-voice doctor                                 # loads the model, speaks one line, prints ok
fornace-voice serve                                  # warm JSON-lines daemon on stdin/stdout
```

When `--lang` and `--voice` are omitted, `fornace-voice` detects the input language automatically (`en`, `it`, `es`, `fr`, `de`, `ja`, `ko`, `zh`) and selects its default voice. When a specific voice speaks a different target language, the CLI switches to speaker-only conditioning automatically so reference phonetics never bleed across languages.

## Expressive Controls: Vocal Tags, Rhythm Tags, Emotions, and Direction

Fornace Voice supports inline non-verbal utterances, inline rhythm tags, structured emotions, prosody controls, freeform acting direction, and zero-preset voice design. All expressive controls work identically in both streaming and non-streaming synthesis.

### Inline Vocalization Tags (Utterances)

Place these exact bracketed tags directly inside the text to trigger natural non-verbal vocalizations:

| Tag | Effect | Example |
|---|---|---|
| `[Laughter]` | Natural laugh or chuckle | `"[Laughter] Ma dai, davvero hai finito tutto oggi?"` |
| `[Sigh]` | Audible exhale or sigh | `"[Sigh] Mi dispiace per stasera. Speravo di vederti."` |
| `[Breathing]` | Soft audible breath intake | `"[Breathing] Vieni vicino a me un solo attimo."` |
| `[Surprise-oh]` | Surprised "oh" exclamation | `"[Surprise-oh] Wait a second. Did it run that fast?"` |
| `[Surprise-ah]` | Surprised "ah" exclamation | `"[Surprise-ah] Eccoti finalmente, non ti avevo visto."` |

Guidelines for vocalization tags:
- Keep at most **one vocal tag per sentence**.
- Each vocal tag counts toward the piece length budget (~1.1 s of spoken duration), so keep the accompanying sentence short (about 6 to 8 words).
- Place tags at the start of a sentence or clause for the cleanest prosodic transition.

### Inline Rhythm Tags and Cadence Modes

Use inline XML-style rhythm tags to steer pacing inside a line (4-axis expressive prosody and emotion-coherent cadence are always active by design):

| Tag | Effect | Example |
|---|---|---|
| `<f>...</f>` | Faster, urgent delivery for the enclosed clause | `"<f>Attenzione, stiamo per partire!</f>"` |
| `<s>...</s>` | Slower, weighted emphasis for the enclosed clause | `"<s>Respira a fondo e guarda il cielo.</s>"` |
| `<p>` | Clean 280 ms beat pause between clauses | `"Aspetta un attimo. <p> Adesso guarda qui."` |

### Emotions (`-e` / `--emotion`)

| Emotion | Character | Example |
|---|---|---|
| `happy` | Bright, upbeat, smiling energy | `-e happy` |
| `sad` | Soft, downcast, subdued | `-e sad` |
| `angry` | Intense, sharp, forceful | `-e angry` |
| `fearful` | Tense, anxious, unsteady | `-e fearful` |
| `disgusted` | Recoiling, sharp distaste | `-e disgusted` |
| `surprised` | Lifted pitch, sudden astonishment | `-e surprised` |
| `neutral` | Balanced, natural baseline | `-e neutral` |

### Prosody Attributes (`--speed`, `--pitch`, `--volume`)

| Flag | Supported Values | Default |
|---|---|---|
| `--speed` | `slow`, `medium`, `fast` | natural voice pace |
| `--pitch` | `low`, `medium`, `high` | natural voice register |
| `--volume` | `low`, `medium`, `high` | natural speaking level |

### Freeform Direction, Voice Design, and Conditioning Flags

| Flag | What it does | Example |
|---|---|---|
| `-d, --direction TEXT` | Freeform acting and prosody direction in English (aliases: `--instruct`, `--instruction`) | `-d "Intimate whisper, close to the microphone, slow and gentle."` |
| `--style TEXT` | Voice design: synthesizes a brand-new voice from a text description when paired with `-v none` | `-v none --style "Warm, low-pitched Italian documentary narrator."` |
| `--seed N` | Deterministic sampling seed (default comes from `generation.json`) | `--seed 42` |

Combining controls:

```sh
# Emotion + vocal tag + prosody
fornace-voice say "[Laughter] Ma dai, davvero hai finito tutto oggi? È la notizia migliore della settimana." \
  -v it-elena -e happy --speed fast -o happy.wav

# Freeform acting direction + emotion
fornace-voice say "Basta rimandare questo problema. Apriamo subito il codice." \
  -v it-lorenzo -e angry -d "Sharp, urgent tone, speaking firmly and directly." -o urgent.wav

# Whispered intimate delivery with breath tag
fornace-voice say "[Breathing] Vieni vicino a me un solo attimo. Ti svelo un piccolo segreto." \
  -v it-chiara -d "Soft, intimate whisper, very gentle and close." --volume low --speed slow -o whisper.wav

# Inline rhythm gears
fornace-voice say "<f>Attenzione, stiamo per partire!</f> <p> <s>Respira a fondo e guarda il cielo.</s>" \
  -v it-matteo -o rhythm.wav

# Voice design (no preset)
fornace-voice say "Good evening. Welcome to the studio broadcast." \
  -v none --style "Deep, calm British radio host, warm baritone." -o custom.wav
```

### Long Text and the 3-Second Piece Rule

Every multi-sentence line is automatically split into short pieces (max 20 units: ~10 plain words or 20 CJK characters) at punctuation or conjunctions, decoded cleanly per piece with independent AudioVAE passes, and joined with 5 ms raised-cosine crossfades so timbre and cadence stay crisp with zero boundary smear. Ellipses (`...` / `…`) are normalized into clean clause breaks.

Quality stays crisp up to about **3.0 s per piece** and degrades past 3 s. `fornace-voice say` prints `longest N s` for every render and warns on stderr if any piece exceeds 3.0 s (`serve` returns `longest_piece_s`, and the C API exposes `fv_last_piece_seconds`). Write lines for clean pacing:
- Sentences of about **8 words**.
- At most **one vocal tag** per sentence.
- Full stops instead of long comma-chained clauses.

## Voices (4 per Language, 32 Total)

| Language | Default | Feminine | Masculine |
|---|---|---|---|
| `en` (English) | `en-claire` | `en-claire` (Claire), `en-hannah` (Hannah) | `en-arthur` (Arthur), `en-daniel` (Daniel) |
| `it` (Italian) | `it-chiara` | `it-chiara` (Chiara), `it-elena` (Elena) | `it-lorenzo` (Lorenzo), `it-matteo` (Matteo) |
| `es` (Spanish) | `es-lucia` | `es-lucia` (Lucía), `es-valeria` (Valeria) | `es-javier` (Javier), `es-mateo` (Mateo) |
| `fr` (French) | `fr-camille` | `fr-camille` (Camille), `fr-chloe` (Chloé) | `fr-julien` (Julien), `fr-thomas` (Thomas) |
| `de` (German) | `de-lena` | `de-klara` (Klara), `de-lena` (Lena) | `de-jonas` (Jonas), `de-lukas` (Lukas) |
| `ja` (Japanese) | `ja-haruka` | `ja-aoi` (Aoi), `ja-haruka` (Haruka) | `ja-daiki` (Daiki), `ja-kenji` (Kenji) |
| `ko` (Korean) | `ko-jiyeon` | `ko-jiyeon` (Jiyeon), `ko-soojin` (Soojin) | `ko-hyunwoo` (Hyunwoo), `ko-minho` (Minho) |
| `zh` (Chinese) | `zh-lin` | `zh-lin` (Lin), `zh-mei` (Mei) | `zh-hao` (Hao), `zh-wei` (Wei) |

A voice is one studio reference clip of 4 to 9 s and its transcript, encoded via `fornace_voice_encode` and re-projected via `fornace_voice_reproject`: `docs/voices.md`.

## Apple Silicon Compatibility (M1 through M5)

Both the Metal and CPU-only builds compile all baseline translation units for `-march=armv8.5-a` (Apple M1+ safe: NEON, DotProd, FP16). Hardware-specific kernels live in isolated translation units guarded at runtime via `sysctlbyname`:

- **M1**: NEON + DotProd + Accelerate AMX fallback (zero BF16 or SME instructions executed).
- **M2 / M3**: Runtime dispatch enables `FEAT_BF16` (`bfdot`) kernels; SME/SME2 disabled.
- **M4 / M5**: Runtime dispatch enables `FEAT_SME` / `FEAT_SME2` (`smopa` / `fmopa` / `bfmopa`) 64-byte SVL kernels.

Override env vars for testing fallbacks: `FORNACE_VOICE_DISABLE_SME=1`, `FORNACE_VOICE_DISABLE_SME2=1`, `FORNACE_VOICE_DISABLE_BF16=1`, `FORNACE_VOICE_DISABLE_DOTPROD=1`.

## Measured

M5 Max, 48 GB, MeanFlow weights (`fornace-voice-20261207`), clean per-slice synthesis:

| Path | Line | Audio | TTFA (first chunk) | Throughput |
|---|---|---|---|---|
| CPU-only stream (M5, SME2 + BF16) | 5 words, 1 slice | 2.66 s | 33–39 ms | 12–16x RT |
| CPU-only stream (M5, SME2 + BF16) | 22 words, 4 slices | 8.16 s | 82–94 ms | 21–23x RT |
| CPU-only stream (M1 fallback, no SME/BF16) | 5 words, 1 slice | 2.66 s | 74–113 ms | 4.6–7.0x RT |
| Metal GPU (`fornace-voice say`) | 22 words, 4 slices | 7.80 s | — | 6.5x RT (RTF 0.15) |

## Parts

| Directory | What | Doc |
|---|---|---|
| `engine/` | C++20 engine: public C99 ABI (`fornace_voice.h`, `fornace_voice_duplex.h`, `fornace_voice_bridge.h`), LM/FlowDiT/AudioVAE with 1/2-step MeanFlow, runtime M1-M5 dispatch, full-duplex + Haru/Duopra/48 kHz H3DP bridges, CLI tools, parity tests | `docs/engine.md` |
| `release/` | Release card (`fornace-voice.json`), release readme, and decoding settings | `docs/release.md` |
| `skills/fornace-voice/` | Agent skill definition | |
| `corpus/` | Training manifest builders (`manifest_tap.py`, Italian duplex builder with strict no-EMOVO guard) | `docs/corpus.md`, `docs/corpus-v4.md` |
| `train/` | Full SFT trainer, Full-DiT MeanFlow distiller (`meanflow_distill.py`), run configs, probe items, staging and listening scripts | `docs/training.md` |
| `factory/` | Download and audio extraction service | `docs/factory.md` |

## Build

```sh
make        # build/libfornace_voice.dylib, fornace_voice, fornace_voice_cli, fornace_voice_showcase, fornace_voice_encode, fornace_voice_reproject, fornace_haru_bridge
make test   # parity and self tests; loads the model on the GPU
```

### Native CPU library (`build/cpu/libfornace_voice.dylib`)

The CPU build exports the identical `fv_*` C99 ABI (`fv_synthesize`, `fv_synthesize_stream`, `fv_synthesize_expressive`, `fv_synthesize_expressive_stream`, `fv_haru_*`, `fv_duopra_*`, `fv_h3_*`) against a CPU-only Accelerate build of MLX v0.32.4:

```sh
patch -d "$MLX_SRC" -p1 < engine/cpu/mlx-0.32.4-external.patch
nice -n 15 cmake -S "$MLX_SRC" -B "$CPU_PREFIX/build" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$CPU_PREFIX" -DBUILD_SHARED_LIBS=ON -DMLX_BUILD_CPU=ON \
  -DMLX_BUILD_METAL=OFF -DMLX_BUILD_CUDA=OFF -DMLX_BUILD_GGUF=OFF \
  -DMLX_BUILD_TESTS=OFF -DMLX_BUILD_EXAMPLES=OFF
nice -n 15 cmake --build "$CPU_PREFIX/build" -j2 && cmake --install "$CPU_PREFIX/build"
nice -n 15 cmake -S engine/cpu -B build/cpu -DCMAKE_BUILD_TYPE=Release -DMLX_CPU_PREFIX="$CPU_PREFIX"
nice -n 15 cmake --build build/cpu -j4
```

## License

Copyright (c) 2026 Fornace. See `LICENSE` for third-party attribution.
