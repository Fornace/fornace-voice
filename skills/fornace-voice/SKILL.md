---
name: fornace-voice
description: "Speak text locally on Apple Silicon with Fornace Voice (32 studio voices across 8 languages: en, it, es, fr, de, ja, ko, zh; 44.1 kHz WAV, native Metal, automatic language and voice selection, no Python and no API key). Use for speech, voiceover, narration, and app speech instead of hosted TTS."
universal: true
runtimes: [claude-code, opencode, pi.dev, cursor, manual]
metadata:
  tags: [fornace-voice, tts, text-to-speech, multilingual-tts, speech-synthesis, voiceover, narration, voice-cloning, apple-silicon, metal]
---

# fornace-voice

The Fornace multilingual voice model (0.5B) shipped with 32 studio voices (4 per language across `en`, `it`, `es`, `fr`, `de`, `ja`, `ko`, `zh`) and a native C++20 engine with runtime-dispatched Apple Silicon support (M1 through M5). Runs locally with zero network calls or API keys.

## Install

```sh
cd ~/works/repos/fornace-models && ./install.sh fornace-voice
```

Downloads about 3.2 GB from Cloudflare R2, checks every file's BLAKE3, and links `~/Models/fornace-voice-current` and `~/.local/bin/fornace-voice`. Needs macOS 27 on Apple Silicon, `b3sum`, `curl`, and `python3`.

## Speak

```sh
fornace-voice say "Everything is ready for today's review, and all systems are running smoothly." --play
fornace-voice say "Quando siamo arrivati al porto, la nave era già partita." -o porto.wav
fornace-voice say "[Laughter] Tout est prêt pour aujourd'hui." -v fr-chloe -d "Playful, warm conversational delivery." -o line.wav
fornace-voice say "No nos queda otra opción." -v es-javier -e angry --speed slow -o angry.wav
fornace-voice say -f script.txt -o narration.wav     # or: cat script.txt | fornace-voice say
fornace-voice voices                                 # id, language, gender, name, description
fornace-voice doctor                                 # loads the model, speaks one line, prints ok
```

- **Automatic language and voice:** When `--lang` and `--voice` are omitted, `fornace-voice` detects the input language automatically (`en`, `it`, `es`, `fr`, `de`, `ja`, `ko`, `zh`) and selects that language's default voice (`en-claire`, `it-chiara`, `es-lucia`, `fr-camille`, `de-lena`, `ja-haruka`, `ko-jiyeon`, `zh-lin`). Override explicitly with `-l CODE` or `-v ID`.
- Output is 44.1 kHz mono WAV. Text over 10 words (<= 3.5 s per fragment) is automatically split at punctuation or conjunctions, synthesized in one parallel batch, and joined; ellipses (`...` / `…`) are normalized into clean clause breaks.
- Inline vocalization tags work directly inside spoken text: `[Surprise-oh]`, `[Surprise-ah]`, `[Laughter]`, `[Sigh]`, `[Breathing]`.
- Direction options steer acting and prosody while keeping the chosen voice's timbre:
  - `-d, --direction TEXT`: English acting direction (pace, register, energy, mood, emphasis); pass `-v none` for pure freeform without a preset voice.
  - `-e, --emotion NAME`: `happy`, `sad`, `angry`, `fearful`, `disgusted`, `surprised`, `neutral`.
  - `--speed slow|medium|fast`, `--pitch low|medium|high`, `--volume low|medium|high`.
  - `--style TEXT`: voice-design description (draws a synthetic voice without `-v`).
  - `--speaker-only`: unlock reference cadence without adding an instruction (enabled automatically when a voice speaks a language different from its reference language).
- Punctuation shapes intonation: final `!` raises the last word, while `.` lets the final word fall naturally.
- Run under `~/.local/bin/fornace-gpu-lock run -- ` when another GPU job may be running on the Mac.

## Check the result

Read the `longest` value on the line `say` prints: the take is spliced from pieces and that is the longest one. It must stay under 3 s. Past 3 s in one piece the voice degrades, `say` warns on stderr, and the take is not delivered: rewrite and render again.

- Write for the splice: sentences of about 8 words, at most one vocal tag per sentence, a full stop where a comma would chain another clause. `[Sigh] I checked the logs twice. The whole fix was one line. [Laughter] Now it flies on this Mac!` renders in three pieces of 1.5 to 2.5 s; the same words as one sentence of comma clauses with `this morning` added put a piece past 3 s.
- Render a sample for the place it goes. Never copy an earlier render onto a site or into a demo without running this check on it.
- Listening decides when a person can listen. Orukeet reports word recovery on European languages and nothing about piece length: `~/Models/orukeet-current/bin/orukeet transcribe line.wav -f json`.

## Voices

32 studio voices (2 feminine and 2 masculine per language across `en`, `it`, `es`, `fr`, `de`, `ja`, `ko`, `zh`), listed in `fornace-voice.json` with `id`, `name`, `language`, `gender`, and `description`. Run `fornace-voice voices` (or `--json`) to inspect the installed catalog. Adding a custom voice from a 3 to 9 s recording uses `bin/fornace_voice_encode` and `bin/fornace_voice_reproject` (`docs/voices.md`).

## From code

Link `lib/libfornace_voice.dylib` and include `include/fornace_voice.h`: `fv_engine_create`, `fv_synthesize` with `task = "tts"`, `voice_ref`, `language_id`, and `text`; `fv_save_wav` writes the result.

## Source

Repository: github.com/Fornace/fornace-voice (clone `~/works/repos/fornace-voice`).
