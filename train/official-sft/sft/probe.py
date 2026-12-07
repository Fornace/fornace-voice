"""Free-running generation on the live weights during training.

Teacher-forced held-out loss cannot see a model that speaks one word and then stays silent, never stops, or buzzes
in its pauses: those only show when the model runs on its own output. Every `probe_every_steps` the trainer renders
the items of `probe_data` through the model's own inference loop (`sample`, card decoding from generation.json), in
eval mode and on fixed seeds, and writes the untrimmed audio and its measurements. The probe reports; it never stops
the run and never chooses a checkpoint (docs/training.md, Probe).

Each line of `probe_data` is a request in the trainer's row fields (task, text, language, instruction, controls) plus:
  pid                 name of the item, used for the audio file
  speaker_condition   reference  CAMPPlus and prompt latent of prompt_wav, with prompt_text (voice cloning)
                      embedding  CAMPPlus of prompt_wav only (BASIC, EMOTION, speaker-only TTS)
                      zero       the zero speaker slot (voice design, FREEFORM as upstream calls it)
                      none       no speaker block (FREEFORM as most rows train it)
  stress              true: render again at temperature 1, where a pause buzz shows first
  gating              false: measured and listed, left out of the counts
"""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import soundfile as sf
import torch

from sft import meter
from sft.data import load_audio, pad_prompt_front, request_for
from sft.model import eval_mode

CONDITIONS = {'reference', 'embedding', 'zero', 'none'}


def load_items(path):
    path = Path(path).resolve()
    items, seen = [], set()
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        try:
            if not all(isinstance(item[key], str) and item[key] for key in ('pid', 'task', 'text', 'language')):
                raise ValueError('pid, task, text and language must be text')
            if item['pid'] in seen:
                raise ValueError('repeated pid')
            seen.add(item['pid'])
            condition = item['speaker_condition']
            if condition not in CONDITIONS:
                raise ValueError(f'speaker_condition must be one of {sorted(CONDITIONS)}')
            if condition in ('reference', 'embedding'):
                item['prompt_wav'] = str((path.parent / item['prompt_wav']).resolve())
                if not Path(item['prompt_wav']).is_file():
                    raise FileNotFoundError(item['prompt_wav'])
            if condition == 'reference' and not item.get('prompt_text'):
                raise ValueError('reference needs prompt_text')
            request_for(item)
        except Exception as error:
            raise ValueError(f'{path}:{number}: {error}') from error
        items.append(item)
    if not items:
        raise ValueError(f'{path}: no probe items')
    return items


class Probe:
    def __init__(self, path, model, output):
        self.items = load_items(path)
        self.model = model
        self.output = Path(output)
        net = model.network
        self.generation = json.loads((Path(model.model_dir) / 'generation.json').read_text())
        audio = net.config.audio_tokenizer_config
        self.rate = audio.sample_rate
        self.align = audio.enc_kwargs['hop_size'] * max(1, audio.patch_size) * net.config.ditar_config['patch_size']

    def condition(self, item):
        """spk_emb, prompt_latent, prompt_text and use_zero_spk_emb for `sample`, as inference builds them."""
        net, kind = self.model.network, item['speaker_condition']
        if kind == 'none':
            return {}
        if kind == 'zero':
            return {'spk_emb': [torch.zeros(192)], 'use_zero_spk_emb': True}
        waveform = load_audio(item['prompt_wav'], self.rate)
        out = {'spk_emb': [self.model.campplus(waveform)]}
        if kind == 'reference':
            padded = pad_prompt_front(waveform, self.align)[None]
            dtype = next(net.audio.parameters()).dtype
            length = torch.tensor([padded.size(1)], dtype=torch.long, device=self.model.device)
            out['prompt_latent'] = net.audio.encode_latent(padded.to(self.model.device, dtype), length)[0]
            out['prompt_text'] = item['prompt_text']
        return out

    def render(self, item, temperature):
        """Samples of one free-running utterance, its decode steps and whether the model stopped by itself."""
        net, g = self.model.network, self.generation
        seed = int.from_bytes(hashlib.sha256(f'{item["pid"]}:{temperature}'.encode()).digest()[:4], 'big')
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
        request = request_for(item)
        latents, stopped = [], False
        with torch.autocast('cuda', dtype=torch.bfloat16):
            for latent, stopped in net.sample(
                    prompt=request['prompt'], text=request['text'], instruction=request['instruction'],
                    max_decode_steps=min(int(g['max_decode_steps']), 250), cfg=g['cfg_scale'], sigma=g['sigma'],
                    temperature=temperature, **self.condition(item)):
                latents.append(latent)
            speech = net.audio.decode(torch.cat(latents, dim=1), past_key_values=None, use_cache=False,
                                      last_chunk=True)[0]
        return speech.float().cpu().numpy().reshape(-1), len(latents), bool(stopped)

    def run(self, step):
        """Render every item, write probe/step_NNNNNNNN/{<pid>.flac, items.jsonl} and return the summary."""
        started = time.monotonic()
        directory = self.output / 'probe' / f'step_{step:08d}'
        directory.mkdir(parents=True, exist_ok=True)
        records = []
        with eval_mode(self.model), torch.no_grad():
            for item in self.items:
                card = self.generation['temperature']
                for temperature in [card] + ([1.0] if item.get('stress') and card != 1.0 else []):
                    name = item['pid'] + ('' if temperature == card else '-t1')
                    samples, steps, stopped = self.render(item, temperature)
                    sf.write(directory / f'{name}.flac', np.clip(samples, -1.0, 1.0), self.rate, subtype='PCM_24')
                    measured = meter.completion(samples, self.rate, meter.words(item['text']))
                    if not stopped:
                        measured['failures'].insert(0, 'budget exhausted')
                    records.append({'name': name, 'pid': item['pid'], 'task': item['task'],
                                    'speaker_condition': item['speaker_condition'], 'temperature': temperature,
                                    'gating': item.get('gating', True), 'steps': steps, 'stopped': stopped,
                                    **measured, 'pauses': meter.pause_meter(samples, self.rate)})
        with (directory / 'items.jsonl').open('w') as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
        return {'probe_step': step, 'seconds': round(time.monotonic() - started, 1), **summarize(records, self.items)}


def summarize(records, items):
    """Counts over the gating renders at card decoding; buzz over every render."""
    text = {item['pid']: item['text'] for item in items}
    card = [r for r in records if r['gating'] and not r['name'].endswith('-t1')]
    spoken = [r for r in card if 'speech_db' in r]
    # an utterance that opens with a tag ([Sigh], [Laughter]) starts late by design
    untagged = [r['leading_s'] for r in spoken if not text[r['pid']].lstrip().startswith('[')]
    median = lambda values: round(float(np.median(values)), 3) if values else None
    return {'renders': len(records), 'gating': len(card),
            'failed': {r['name']: r['failures'] for r in card if r['failures']},
            'buzz': [r['name'] for r in records if r['pauses'] and r['pauses']['buzz']],
            'median_speech_db': median([r['speech_db'] for r in spoken]),
            'median_leading_s': median(untagged)}
