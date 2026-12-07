# Fine-tuning fornace-voice-0.5b

This is the Fornace Voice SFT trainer, derived from fornace-voice at commit
`a39b80660bdc5a4394d5e1d41af6dbfd9c443a54`. The adjacent runtime sources and
`LICENSE` are from the same upstream revision. The project trains the full model
from its untouched pretrained checkpoint. Run commands from `train/official-sft/`
or from a staged `official-sft/` directory:

```bash
pip install -r requirements-sft.txt
```

## Data and controls

For example, one emotion-training sample in a UTF-8 JSONL file:

```json
{"audio":"wavs/001.wav","text":"终于见到你了！","language":"Chinese","task":"emotion","controls":{"emotion":"高兴"}}
```

`audio` is the target recording, relative to the JSONL file; `text` is its exact
transcript. Put `controls` alongside `task` and `text`. The script serializes
`controls` into the assistant-side instruction, before the audio tokens:

```text
<|im_start|>user
... Text input:
终于见到你了！<|im_end|>
<|im_start|>assistant
{"audio_sequence": [{"序号": 1, "说话人": "speaker_1", "方言": null, "风格": null, "语速": null, "基频": null, "音量": null, "情感": "高兴", "BGM": {"Genre": null, "Mood": null, "Instrument": null, "Theme": null, "ENV": null, "SNR": null}, "IP": null}]}<|im_end|><audio><audioPatch>...
```

The user-side prefix is abbreviated above. Do not put the control JSON into
`text` or assemble special tokens yourself. Control names follow the
[upstream 0.5B inference API](https://github.com/fornace-voice/tree/a39b80660bdc5a4394d5e1d41af6dbfd9c443a54#cookbook).

A WAV prompt is front-padded to one latent row grid before the VAE encode, as
inference does, so the prompt tail still seeds the first decode step; CAMPPlus
hears the raw prompt. Voice Design rows may use the zero speaker slot
(`speaker_condition: zero`), as inference does.

Training needs `mix.json` beside `train.jsonl` and `eval.jsonl`: their sha256,
and per row its split, asset sha256 and source family. Rows are checked against
it, and train and eval must not share a family. The base model directory must
hold a `MANIFEST.json` with status `promoted` whose digests match its files.

## Prepare and train

```bash
python -m sft.prepare \
  --model_path ~/Models/fornace-voice-current \
  --data /path/to/train.jsonl \
  --output output/sft/train.jsonl --cache_speakers
```

Set `model_path`, `train_data` and `output_dir` in the project's
`train/anime_full.yaml`, then run the staged configuration:

```bash
python -m sft.train --config /data/config.yaml
```

For multiple GPUs, launch the same training module with `torchrun`.
Add `--resume latest` to resume with the same config, data and GPU count.

Every `save_every_steps` a weights-only bf16 snapshot goes to `snapshots/`
(`sft.export` reads it); every `checkpoint_every_steps` and at the end a
resumable checkpoint goes to `checkpoints/`, newest `keep_last_checkpoints`
kept. With `eval_every_steps`, the untouched base and then every scheduled step
are evaluated on every `eval.jsonl` row with fixed per-row seeds; mean flow,
stop and combined losses go to `heldout.jsonl`. Log records carry an attempt ID.

## Export

```bash
python -m sft.export \
  --checkpoint output/sft/full/checkpoints/step_00000100.pt \
  --output output/sft/model
```

Replace the checkpoint path with one saved by your run. The exported directory
is a Fornace Voice checkpoint that can be loaded by the inference engine.
