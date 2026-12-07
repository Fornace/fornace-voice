# Training

Full-model fine-tuning of fornace-voice-0.5b on the Italian anime manifest (`corpus/manifest_tap.py`,
`docs/corpus.md`), from the untouched pretrained checkpoint, on one H100.

## Trainer

`train/official-sft/` holds the complete trainer and its runtime dependencies, derived from
upstream trainer (see LICENSE) at `a39b80660bdc5a4394d5e1d41af6dbfd9c443a54`. Its `LICENSE` retains the upstream
notice. `train/stage.sh` copies these sources into the run bundle and parses every manifest row with the
trainer's own row contract. The trainer adds to upstream:

- **Prompt contract**: stop label on the last audio step (as the inference loop reads it), speaker layouts
  `reference`, `target`, `zero` and `none` per row, voice design with the zero slot, the reference prompt
  front-padded to the latent grid as inference does (CAMPPlus hears it raw). A row can name a stored CAMPPlus
  embedding (`speaker_embedding`): BASIC and EMOTION rows carry their reference clip's voice, not the target's.
- **AudioVAE window**: each trunk attends the current key and the 64 before it, as the released FlashAttention path
  and the native engine do. The trainer refuses to start when a trunk is off that contract and prints the three
  trunks (`vae`) with `max_sequence_length` at startup.
- **Speed**: each clip's VAE posterior (mean, std) is computed once per role and cached on the GPU; every use
  draws fresh noise, the same distribution the per-row encoder sampled. The latent aggregator runs once per step
  over all rows. Batches are length-grouped (low padding) and shuffled per epoch, so tasks stay mixed.
- **Checkpoints**: a 1.4 GB bf16 weights-only snapshot every `save_every_steps` (for listening; `sft.export` reads
  it), a resumable 8.4 GB checkpoint every `checkpoint_every_steps` and at the end, newest `keep_last_checkpoints`
  kept.
- **Guards**: the base must match its `MANIFEST.json`; rows must match `mix.json` (sha256 of train and eval, per-row
  split, asset sha256 and source family, no family in both splits).
- **Held-out loss**: at step 0 on the untouched base and every `eval_every_steps`, teacher-forced over `eval.jsonl`
  (one row per held-out clip, drawn from the rows that clip would train with), with a mean per task and speaker
  layout (`groups`). It is a divergence alarm against the step-0 line. It never chooses a checkpoint.
- **Probe**: at step 0 and every `probe_every_steps`, free-running generation of the items in `probe_data` (below).
- Held-out loss and probe run in eval mode with the training RNG put back afterwards, so a run with them draws the
  same batches and noise as a run without.
- **Export**: bf16 weights with the rotary `inv_freq` buffers kept fp32, as in the base checkpoint. An export's
  `config.json` says `sliding_window: 65` with `sdpa`: the same 65 keys, not a change to undo.

## Recipe

`train/anime_full.yaml` (full-model SFT) and `train/meanflow_fornace.yaml` (2-step MeanFlow distillation).

| Setting | Value | Why |
|---|---|---|
| Start, mode | untouched base, `mode: full` | project rule; a LoRA never trains the unconditional branch (Pause buzz) |
| Learning rate | 1e-5, cosine to 1e-6, 100 warmup steps, one group | the rate of the v3 full run; the stop head re-fits to this stop label in the first 25 steps (stop loss 2.78 to 0.24), and the warmup keeps the LLM at a low rate meanwhile |
| Weight decay, clip | 0.01, 1.0 | both nearly inert at this rate and length |
| Batch | 16,384 tokens (about 80 rows) | without gradient checkpointing an 80 GB card holds about 20,000 |
| Precision | fp32 weights, bf16 autocast | stored in bf16, a 1e-5 step rounds to nothing for 89.6% of the trainable elements |
| Epochs | 2 (2,980 steps) as a ceiling | v3's held-out loss flattened as its rate reached 1e-6, which says nothing for or against 2; the 200-step snapshots are the protection |
| `max_sequence_length` | 512 | the model's cache length; 1024 resolved to 512 |
| Snapshots / held-out / probe / checkpoint | 200 / 400 / 400 / 1000 steps | a snapshot costs 1.4 GB and no time; held-out loss and probe pause training |
| EMA, replay rows | none | upstream Fornace Voice SFT has no EMA; the manifest holds only this corpus (owner, 2026-11-05) |

## Run

1. Build a manifest with `corpus/manifest_tap.py` (`train.jsonl`, `eval.jsonl`, `probe.jsonl`) and place the untouched base checkpoint at `/data/models/fornace-voice-base`.
2. Train full-model SFT on a single 80 GB GPU (`pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime`):
   `python3 -m sft.train --config train/anime_full.yaml`
3. Export the chosen snapshot into release layout:
   `python3 -m sft.export --checkpoint step_XXXXXXXX.pt --output EXPORT --model_path /data/models/fornace-voice-base`
4. Distill 2-step MeanFlow on top of the exported SFT checkpoint:
   `python3 train/meanflow_distill.py --config train/meanflow_fornace.yaml`

## Probe

Teacher-forced loss cannot see a model that says one word and goes silent, never stops, or buzzes in its pauses.
The probe (`sft/probe.py`) renders `train/probe.jsonl` through the model's own sampling loop with the card decoding
(`generation.json`: temperature 0, cfg 2), on fixed seeds, untrimmed, to `probe/step_NNNNNNNN/<item>.flac` with one
line per render in `items.jsonl` and one summary line in `probe.jsonl`.

- Items: voice cloning from held-out references (short, medium, long, tags, ellipses, a 40-word line), speaker
  embedding only, FREEFORM with no speaker block and with the zero slot, voice design, EMOTION, BASIC, two English
  lines. Every clip an item names is a held-out clip; `corpus/manifest_tap.py` refuses the build otherwise.
- Measured per render (`sft/meter.py`), relative to the render's own speech level: silence before, after and inside
  the speech, voiced seconds per word, speech level. A render fails on: decode budget exhausted, more than 1.0 s of
  trailing silence, a quiet run over 2.0 s inside, voiced time per word outside 0.20-0.60 s. `gating: false` items
  are measured and left out of the counts: the BASIC speed pair, the 40-word line, and the English lines (the
  base speaks them at 0.18-0.19 s per word).
- `stress` items (FREEFORM, ellipses) are rendered again at temperature 1, where a pause buzz shows first. Read
  buzz as a count over those renders: one seed can miss what another shows.
- The step-0 probe is the base on the same items and seeds: a later count means something only against it.
- The probe renders every item in one piece. The native engine splits long text (`docs/engine.md`, Long text), so a
  line over 12 words sounds cleaner in `train/samples.sh` than in the probe audio of the same step.
- The probe reports. It never stops the run (an error in it is logged as the probe's record) and never chooses a
  checkpoint.

## Choosing a checkpoint

Listening decides; ASR reports word recovery only.

1. From the probes, shortlist at most 3 snapshots: no new failures against step 0, no buzz, then by ear on the
   probe audio.
2. `train/samples.sh` on each: fp32 and bf16 (the shipped path), two seeds, the same requests as the probe.
3. Blind A/B against the base, 10 pairs per candidate. Promote only a candidate the owner prefers.

Step 2,400 of full-model SFT followed by 2,400 steps of MeanFlow trajectory distillation produces the shipped 2-step weights (`docs/release.md`).

A mid-run snapshot was taken at a high learning rate. Re-running with `max_steps` set to that step compresses the
cosine and applies 60-68% of the update the snapshot had; to anneal to the same summed learning rate use:

| Liked snapshot of the 2,980-step run | `max_steps` for the rerun |
|---|---|
| 600 (rate 9.4e-6) | 989 |
| 1000 (8.0e-6) | 1624 |
| 1600 (5.2e-6) | 2349 |

The rerun is a new candidate with its own probe and listening; the liked snapshot stays in the shortlist beside it.

Held-out episodes cover 8 of the 12 dramatic productions (by hash of the episode id); the remaining 4 productions have no held-out clip, so neither the held-out loss nor the probe hears them.

## Pause buzz

Fine-tuned checkpoints can decode pauses with a buzz on a 50 Hz grid (one decoder hop of 882 samples; strongest
lines near 7950 and 8250 Hz). CFG causes it: the sampler takes `pred + cfg * (pred - null)` (card cfg 2.0), and in
pauses the fine-tune pulls the conditional prediction away from the unconditional one, so the pause latents land off
the data distribution and the decoder renders them as the buzz. In 38 random training clips and their VAE round trip
the meter finds none (periodicity at most 0.02 and 0.23).

Measured on the earlier v3 exports (plain TTS and FREEFORM, two seeds, temperature 1; buzz = hop periodicity >= 0.6
with a line >= 20 dB, `pause_meter` in `sft/meter.py`):

| Model | Buzz at cfg 0-1 | Buzz at cfg 2-3 | Highest periodicity / line at cfg 2-3 |
|---|---|---|---|
| base | 0 of 2 | 0 of 6 | 0.61 / 8.5 dB |
| full, step 180 | 0 of 4 | 0 of 7 | 0.24 / 22.0 dB |
| LoRA, step 5000 | 0 of 4 | 3 of 5 | 0.88 / 32.1 dB |

Every buzz on record was at temperature 1. Full mode trains the unconditional branch: the DiT drops the condition
on 10% of rows (`cfg_dropout_prob`). A LoRA run never trains it. The probe and `train/samples.sh` report the pause
level, hop periodicity and line for every render, and `CFG=1 train/samples.sh ...` renders the same set at cfg 1.
Put the cfg chosen by listening into the export's `generation.json`.
