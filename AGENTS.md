# fornace-voice

Fornace's multilingual speech model for Apple Silicon (M1 through M5): Fornace Voice 0.5B with MeanFlow 2-step
inference, its native C++20 / Metal 4.1 + runtime-dispatched CPU engine (`libfornace_voice.dylib`, public C99 ABI
`fornace_voice.h` / `fv_*`, `fornace_voice_duplex.h` / `fvd_*`, `fornace_voice_bridge.h`), the `fornace-voice` CLI,
and the fine-tuning + MeanFlow distillation trainer.

Read `README.md` first for install, quick usage, expressive vocalization/rhythm/emotion/direction controls, and docs:
`docs/engine.md`, `docs/voices.md`, `docs/release.md`, `docs/training.md`.

## Homes

| What | Where |
|---|---|
| Public repo (`engine/`, `release/`, `train/`, `corpus/`, `skills/`, `docs/`) | `~/works/repos/fornace-voice` (`github.com/Fornace/fornace-voice`) |
| Release registry, cut and publish tools | `~/works/repos/fornace-models` (`models/fornace-voice/sources.json`, `tools/cut_voice.sh`, `tools/publish.sh`) |
| Installed release | `~/Models/fornace-voice-current` -> `~/Models/fornace-voice-20261207b` (16 real-human studio voices: `en`, `it`, `ja`, `zh`) |
| Training & voice artifacts | `~/works/artifacts/fornace-voice` |

## Rules

- Never use EMOVO, Emozionalmente, Nexdata or synthetic VoiceDesign takes for selection, training, evaluation or quality references.
- Training starts from the untouched pretrained checkpoint, full model (`mode: full`), never an adapter.
- Listening decides between checkpoints; ASR reports word recovery only.
- Every take is spliced, and no piece runs past 3 s. `fornace-voice say` prints `longest N s` and warns on stderr past 3 s; a take that warned is not delivered.
