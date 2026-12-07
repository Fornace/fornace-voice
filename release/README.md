# fornace-voice

Multilingual speech for Apple Silicon (M1 through M5): Fornace Voice 0.5B with 16 real-human studio voices across 4 promoted languages (English, Italian, Japanese, Chinese), 44.1 kHz audio, always-on expressive prosody, and a native C++20 / Metal 4.1 + Apple Silicon CPU engine. No Python, no network, no API key.

```sh
fornace-voice say "Everything is ready for today's review, and all systems are running smoothly." --play
fornace-voice say "Quando siamo arrivati al porto, la nave era già partita." -o porto.wav
fornace-voice say "[Laughter] Not a single byte left the room!" -v en-claire -d "Playful, warm conversational delivery." -o line.wav
fornace-voice say "こんにちは、アオイです。この声はMacで動きます。" -v ja-aoi -o ja.wav
fornace-voice say -f script.txt -o narration.wav
fornace-voice voices
fornace-voice doctor
```

When `--lang` and `--voice` are omitted, `fornace-voice` detects the language of the input text automatically (`en`, `it`, `ja`, `zh`, falling back to your system locale on single-word inputs) and selects that language's default voice. Text over 10 words (<= 3.5 s per fragment, weighting inline tags by spoken duration) is automatically split at punctuation or conjunctions, synthesized in parallel, and joined; ellipses (`...` / `…`) become clean clause breaks.

Inline vocalization tags work directly in text: `[Surprise-oh]`, `[Surprise-ah]`, `[Laughter]`, `[Sigh]`, `[Breathing]`. Direction options steer delivery on the voice's speaker embedding without copying reference cadence: `-d / --direction` (English acting direction, or `-v none` for pure freeform), `-e / --emotion` (`happy`, `sad`, `angry`, `fearful`, `disgusted`, `surprised`, `neutral`), `--speed` (`slow`, `medium`, `fast`), `--pitch` and `--volume` (`low`, `medium`, `high`), `--style` (voice design), and `--speaker-only`. End declarative clauses with `.` rather than `!` when the final word should drop in pitch. `--seed N` draws another delivery of the same line.

## Voices (16 Real-Human Studio Voices, 4 per Promoted Language)

`fornace-voice voices` lists every voice with its language, gender, name, and vocal description. All 16 voices are encoded from real human studio recordings (zero synthetic seeds).

| Language | Feminine | Masculine |
|---|---|---|
| English (`en`) | `en-claire` (Claire: warm, conversational, clear), `en-hannah` (Hannah: bright, upbeat, articulate) | `en-arthur` (Arthur: calm, resonant, measured), `en-daniel` (Daniel: crisp, natural, direct) |
| Italian (`it`) | `it-chiara` (Chiara: warm, expressive, natural), `it-elena` (Elena: calm, poised, reflective) | `it-lorenzo` (Lorenzo: deep, steady, assured), `it-matteo` (Matteo: clear, conversational, direct) |
| Japanese (`ja`) | `ja-aoi` (Aoi: bright, expressive, crisp), `ja-haruka` (Haruka: gentle, clear, natural) | `ja-daiki` (Daiki: warm, conversational, direct), `ja-kenji` (Kenji: calm, grounded, steady) |
| Chinese (`zh`) | `zh-lin` (Lin: warm, smooth, conversational), `zh-mei` (Mei: bright, clear, lively) | `zh-hao` (Hao: deep, resonant, assured), `zh-wei` (Wei: calm, steady, articulate) |

## Measured

M5 Max, 48 GB, bf16, one process per line with the model loaded from disk each time. `Wall` is the whole command:

| Line | Audio | Synthesis | Real-time factor | Wall |
|---|---|---|---|---|
| 8 words, 1 fragment | 2.8 s | 0.83 s | 0.30 | 0.96 s |
| 18 words, 2 fragments | 5.5 s | 0.95 s | 0.17 | 1.08 s |
| 54 words, 5 fragments | 17.8 s | 1.90 s | 0.11 | 2.04 s |

Fragments of a cached-voice line are synthesized together (up to 16), so the real-time factor falls as the text grows; a 216-word text (20 fragments, 71 s of audio) runs at 0.062. The 54-word paragraph peaks at 3.9 GB and `fv_engine_create` takes 55 ms.

## Layout

`bin/fornace-voice` is the command; `bin/fornace_voice_cli`, `bin/fornace_voice_encode` and `bin/fornace_voice_reproject` are the engine CLI, the voice encoder, and the voice re-projection. `lib/` and `include/` hold the engine library, its C header, MLX, and its Metal library; nothing links outside macOS. `model.safetensors`, `config.json`, and the tokenizer files are the fine-tune (bf16). `voices/` holds the cached voices, `fornace-voice.json` the card, `MANIFEST.json` the release identity, and `release.json` every file with its BLAKE3.

Source, training, and release process: github.com/Fornace/fornace-voice. See LICENSE for third-party attribution.
