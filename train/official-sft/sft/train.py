# Fornace Voice trainer (see LICENSE for third-party attribution).
"""Single-GPU or torchrun/DDP supervised fine-tuning of fornace-voice-0.5b."""
import argparse
from collections import Counter
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
import uuid

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
import yaml

from sft.checkpoint import (FORMAT_VERSION, prune_checkpoints, restore_parameters, restore_rng,
                            rng_state, save_checkpoint, save_snapshot)
from sft.data import TTSDataset, identity_collate
from sft.model import DenseSFT, configure_training, eval_mode, load_network
from sft.probe import Probe


def sha256_file(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def key_for(row):
    return f'{row.get("language") or "unconditioned"}|{row.get("task") or "tts"}'


def verify_accepted(rows, source_rows, asset_digests, split, expected_languages=None):
    languages = Counter()
    for row in rows:
        row_id = row['_id']
        source = source_rows[row_id]
        if source['split'] != split:
            raise ValueError(f'{row_id}: source split differs from {split}')
        expected = source.get('assets')
        keys = {key for key in ('audio', 'prompt_wav', 'speaker_embedding') if row.get(key)}
        if not isinstance(expected, dict) or set(expected) != keys:
            raise ValueError(f'{row_id}: missing or mismatched source asset digests')
        for key in keys:
            actual = asset_digests[row[key]]
            if actual != expected[key]:
                raise ValueError(f'{row_id}: {key} SHA256 mismatch: expected {expected[key]}, got {actual}')
        languages[row.get('language') or 'unconditioned'] += 1
    if expected_languages:
        missing = [lang for lang in expected_languages if not languages.get(lang)]
        if missing:
            raise ValueError(f'{split} filtering removed expected languages {missing}: {dict(languages)}')
    elif not languages:
        raise ValueError(f'{split} has zero accepted rows')
    return dict(languages)


def heldout_loss(model, evaluation, seed, rank, world):
    """Mean of per-row DenseSFT losses, with fixed per-row stochastic draws; also per task and speaker layout."""
    local, error = [], None
    try:
        with eval_mode(model), torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for index in range(rank, len(evaluation), world):
                row = evaluation.rows[index]
                row_seed = int.from_bytes(hashlib.sha256(f'{seed}:{row["_id"]}'.encode()).digest()[:8], 'big')
                random.seed(row_seed)
                np.random.seed(row_seed % (2 ** 32))
                torch.manual_seed(row_seed)
                torch.cuda.manual_seed(row_seed)
                losses = model([evaluation[index]])
                local.append({'index': index, 'id': row['_id'],
                              'language': row.get('language') or 'unconditioned',
                              'group': f'{str(row.get("task", "tts")).upper()}/{row["speaker_condition"]}',
                              **{key: float(losses[key]) for key in ('loss', 'flow_loss', 'stop_loss')}})
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    results = [None] * world
    if world > 1:
        dist.all_gather_object(results, (local, error))
    else:
        results[0] = (local, error)
    errors = [f'rank {i}: {item[1]}' for i, item in enumerate(results) if item[1] is not None]
    if errors:
        raise RuntimeError('Heldout evaluation failed: ' + '; '.join(errors))
    rows = sorted((row for result, _ in results for row in result), key=lambda row: row['index'])
    if [row['index'] for row in rows] != list(range(len(evaluation))):
        raise RuntimeError('Heldout evaluation did not cover each accepted row exactly once')
    if any(not math.isfinite(row[key]) for row in rows for key in ('loss', 'flow_loss', 'stop_loss')):
        raise RuntimeError('Nonfinite heldout loss')
    def means(rows):
        return {key: math.fsum(row[key] for row in rows) / len(rows) for key in ('loss', 'flow_loss', 'stop_loss')}
    groups = {group: {'rows': len(members), **means(members)} for group in sorted({row['group'] for row in rows})
              for members in [[row for row in rows if row['group'] == group]]}
    by_language = {lang: {'rows': len(members), **means(members)}
                   for lang in sorted({row['language'] for row in rows})
                   for members in [[row for row in rows if row['language'] == lang]]}
    return {**means(rows), 'groups': groups, 'languages': by_language, 'rows': rows, 'row_count': len(rows)}


DEFAULTS = dict(mode='full', seed=42, epochs=1, max_steps=None, learning_rate=1e-5,
                min_learning_rate=1e-6, warmup_steps=100, weight_decay=0.01,
                gradient_clip=1.0, max_tokens_per_batch=2048, sort_buffer=256,
                min_duration=1.0, max_duration=30.0, max_sequence_length=1024,
                speaker_dropout=0.1, gradient_checkpointing=True, prompt_schema='english_freeform',
                num_workers=0, save_every_steps=100, checkpoint_every_steps=100, keep_last_checkpoints=2,
                log_every_steps=10, eval_every_steps=None, probe_every_steps=None)
EXTRA_KEYS = {'model_path', 'train_data', 'output_dir', 'lora', 'train_heads', 'probe_data', 'expected_languages'}


def read_config(filename):
    config = yaml.safe_load(Path(filename).read_text())
    if not isinstance(config, dict):
        raise ValueError('Expected a YAML mapping')
    unknown = set(config) - set(DEFAULTS) - EXTRA_KEYS
    if unknown:
        raise ValueError(f'Unknown training options: {sorted(unknown)}')
    config = dict(DEFAULTS, **config)
    for key in ('eval_every_steps', 'probe_every_steps'):
        if config[key] is not None and (type(config[key]) is not int or config[key] < 1):
            raise ValueError(f'{key} must be a positive integer or null')
    if (config['probe_every_steps'] is None) != (not config.get('probe_data')):
        raise ValueError('probe_data and probe_every_steps go together')
    for key in ('model_path', 'train_data', 'output_dir'):
        if not config.get(key):
            raise ValueError(f'Missing {key}')
    if isinstance(config['train_data'], str):
        config['train_data'] = [config['train_data']]
    if not isinstance(config['train_data'], list) or not config['train_data'] or not all(
            isinstance(path, str) and path for path in config['train_data']):
        raise ValueError('train_data must be a JSONL path or a nonempty list of paths')
    for key in ('epochs', 'max_tokens_per_batch', 'sort_buffer', 'keep_last_checkpoints', 'log_every_steps'):
        if not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    if config['max_steps'] is not None and (not isinstance(config['max_steps'], int) or config['max_steps'] < 1):
        raise ValueError('max_steps must be null or a positive integer')
    if not 0 < config['min_learning_rate'] <= config['learning_rate'] or config['gradient_clip'] <= 0:
        raise ValueError('Invalid learning rate or gradient clip')
    if (config['num_workers'] < 0 or config['warmup_steps'] < 0 or config['save_every_steps'] < 0
            or type(config['checkpoint_every_steps']) is not int or config['checkpoint_every_steps'] < 0):
        raise ValueError('Worker, warmup and save intervals must be nonnegative')
    if not 0 <= config['min_duration'] <= config['max_duration']:
        raise ValueError('Invalid audio duration limits')
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--resume', help='training .pt checkpoint, or latest')
    args = parser.parse_args()
    config = read_config(args.config)
    if not torch.cuda.is_available():
        raise RuntimeError('Training requires a CUDA GPU')
    world = int(os.environ.get('WORLD_SIZE', 1))
    rank, local_rank = int(os.environ.get('RANK', 0)), int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local_rank)
    device = torch.device('cuda', local_rank)
    if world > 1:
        dist.init_process_group('nccl', timeout=datetime.timedelta(minutes=45))
    random.seed(config['seed'] + rank)
    np.random.seed(config['seed'] + rank)
    torch.manual_seed(config['seed'] + rank)
    output = Path(config['output_dir'])
    existing = [(output / 'resolved_config.json').exists() if rank == 0 else None]
    if world > 1:
        dist.broadcast_object_list(existing)
    if not args.resume and existing[0]:
        raise ValueError('Output directory already has a run; use --resume latest or a new output_dir')
    output.mkdir(parents=True, exist_ok=True)
    if len(config['train_data']) != 1:
        raise ValueError('Use the single source-bound mixed training manifest')
    path = Path(config['train_data'][0]).resolve()
    mix_bytes = (path.parent / 'mix.json').read_bytes()
    mix = json.loads(mix_bytes)
    if (mix['output_sha256']['train'] != sha256_file(path) or
            mix['output_sha256']['eval'] != sha256_file(path.parent / 'eval.jsonl')):
        raise ValueError(f'Train/eval mix differs from source-bound manifests: {path}')
    model_dir = Path(config['model_path']).expanduser().resolve(strict=True)
    manifest = json.loads((model_dir / 'MANIFEST.json').read_text())
    if manifest.get('status') != 'promoted':
        raise ValueError('Training requires the untouched promoted base')
    expected = manifest['digests']
    if not {'model.safetensors', 'campplus.onnx', 'tokenizer.json', 'config.json'} <= set(expected):
        raise ValueError('MANIFEST.json lacks required base file digests')
    base_digests = {name: sha256_file(model_dir / name) for name in expected}
    if base_digests != expected:
        raise ValueError('Staged base model does not match MANIFEST.json')
    for name in ('configuration.json', 'tokenizer_config.json', 'special_tokens_map.json', 'added_tokens.json',
                 'vocab.json', 'merges.txt', 'generation.json',
                 'voices/voices_manifest.json', 'voices/voices_cache.safetensors'):
        base_digests[name] = sha256_file(model_dir / name)
    resume_binding = output / 'base_binding.json'
    mix_binding = output / 'mix_binding.sha256'
    if args.resume and mix_binding.read_text().strip() != hashlib.sha256(mix_bytes).hexdigest():
        raise ValueError('Resume mix lineage changed')
    if args.resume and json.loads(resume_binding.read_text()) != base_digests:
        raise ValueError('Resume base model or generation settings changed')
    network, model_dir = load_network(str(model_dir), device)
    config['model_path'] = model_dir
    generation = json.loads((Path(model_dir) / 'generation.json').read_text())
    config['max_sequence_length'] = min(config['max_sequence_length'], generation['max_cache_len'])
    configure_training(network, config)
    model = DenseSFT(network, model_dir, speaker_dropout=config['speaker_dropout']).train()
    dataset = TTSDataset(config['train_data'], network.tokenizer, network.config,
                         **{k: config[k] for k in ('min_duration', 'max_duration', 'max_sequence_length')})
    source_rows = mix['row_sources']
    plan_args = dict(seed=config['seed'], token_budget=config['max_tokens_per_batch'],
                     rank=rank, world_size=world, sort_buffer=config['sort_buffer'])
    target_steps = config['max_steps'] or sum(
        len(dataset.batch_plan(epoch=e, **plan_args)) for e in range(config['epochs']))
    if rank == 0:
        print(json.dumps({'trainable_parameters': sum(p.numel() for p in network.parameters() if p.requires_grad),
                          'samples': len(dataset), 'steps': target_steps, 'world_size': world,
                          'max_sequence_length': config['max_sequence_length'], 'vae': network.vae_trunks}), flush=True)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                 lr=config['learning_rate'], weight_decay=config['weight_decay'],
                                 fused=torch.cuda.is_available())
    def lr_factor(step):
        warmup = config['warmup_steps']
        if step < warmup:
            return (step + 1) / max(warmup, 1)
        ratio = config['min_learning_rate'] / config['learning_rate']
        progress = min(1.0, (step - warmup) / max(1, target_steps - warmup))
        return ratio + (1 - ratio) * (1 + math.cos(math.pi * progress)) / 2
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    step, epoch, next_batch = 0, 0, 0
    progress, resume_checkpoint, parent_attempt_id = {}, None, None
    if args.resume:
        path = Path(args.resume)
        if args.resume == 'latest':
            directory = output / 'checkpoints'
            path = directory / (directory / 'latest.txt').read_text().strip()
        saved = torch.load(path, map_location='cpu', weights_only=False)
        if saved.get('format_version') != FORMAT_VERSION:
            raise ValueError('Unsupported SFT checkpoint format')
        if 'base_digests' not in saved or 'mix_sha256' not in saved:
            raise ValueError('Checkpoint lacks base and mix bindings; refusing legacy checkpoint')
        if saved['base_digests'] != base_digests:
            raise ValueError('Checkpoint base model or generation settings changed')
        if saved['mix_sha256'] != hashlib.sha256(mix_bytes).hexdigest():
            raise ValueError('Checkpoint mix lineage changed')
        if (saved['config'] != config or saved['dataset_fingerprint'] != dataset.fingerprint
                or saved['progress']['world_size'] != world or saved['progress']['target_steps'] != target_steps):
            raise ValueError('Resume requires the same config, data, world size and training length')
        restore_parameters(network, saved['trainable'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        progress = saved['progress']
        resume_checkpoint = str(path.resolve())
        parent_attempt_id = progress.get('attempt_id')
        step, epoch, next_batch = progress['step'], progress['epoch'], progress['next_batch']
        restore_rng(saved['rng_states'][rank])
        del saved
    eval_path = Path(config['train_data'][0]).resolve().parent / 'eval.jsonl'
    evaluation = TTSDataset([str(eval_path)], network.tokenizer, network.config, asset_digests=dict(dataset.asset_digests),
                            **{k: config[k] for k in ('min_duration', 'max_duration', 'max_sequence_length')})
    expected_langs = config.get('expected_languages') or mix.get('languages')
    train_languages = verify_accepted(dataset.rows, source_rows, dataset.asset_digests, 'train', expected_langs)
    eval_languages = verify_accepted(evaluation.rows, source_rows, evaluation.asset_digests, 'eval', expected_langs)
    eval_summary = {'accepted': len(evaluation), 'filtered': evaluation.filtered,
                    'language_rows': eval_languages,
                    'language_task_rows': dict(Counter(key_for(row) for row in evaluation.rows)),
                    'input_sha256': evaluation.input_digests, 'asset_sha256': evaluation.asset_digests}
    if len({row['_id'] for row in dataset.rows + evaluation.rows}) != len(dataset) + len(evaluation):
        raise ValueError('Train/eval accepted IDs overlap or repeat')
    train_families = {source_rows[row['_id']]['family'] for row in dataset.rows}
    eval_families = {source_rows[row['_id']]['family'] for row in evaluation.rows}
    if train_families & eval_families:
        raise ValueError('Train/eval source families overlap')
    if args.resume and progress.get('heldout_fingerprint') != evaluation.fingerprint:
        raise ValueError('Heldout dataset changed since checkpoint')
    attempts = [dict(attempt_id=uuid.uuid4().hex, parent_attempt_id=parent_attempt_id,
                     resumed_from_checkpoint=resume_checkpoint,
                     resumed_from_step=step if args.resume else None) if rank == 0 else None]
    if world > 1:
        dist.broadcast_object_list(attempts)
    attempt = attempts[0]
    if rank == 0:
        marker = json.dumps(dict(event='attempt_start', **attempt), ensure_ascii=False) + '\n'
        for name in ('train.jsonl', 'heldout.jsonl'):
            with (output / name).open('a') as stream:
                stream.write(marker)
        print(marker, end='', flush=True)
        resume_binding.write_text(json.dumps(base_digests, indent=2))
        mix_binding.write_text(hashlib.sha256(mix_bytes).hexdigest() + '\n')
        (output / 'resolved_config.json').write_text(json.dumps(config, indent=2, ensure_ascii=False))
        (output / 'data_summary.json').write_text(json.dumps(
            {'accepted': len(dataset), 'filtered': dataset.filtered,
             'fingerprint': dataset.fingerprint, 'input_sha256': dataset.input_digests,
             'asset_sha256': dataset.asset_digests, 'heldout': eval_summary, 'language_rows': train_languages,
             'language_task_rows': dict(Counter(key_for(row) for row in dataset.rows))},
            indent=2, ensure_ascii=False))
    if os.environ.get('FORNACE_VOICE_COMPILE') == '1':
        # Compile FlowDiT in-place (preserves exact named_parameters() keys for snapshots/checkpoints/export).
        network.flowloss.cfm.model.compile(dynamic=True)
    wrapped = DistributedDataParallel(model, device_ids=[local_rank], find_unused_parameters=False) if world > 1 else model
    probe = Probe(config['probe_data'], model, output) if rank == 0 and config.get('probe_data') else None
    started = time.monotonic()

    def measure(step, final=False):
        """Held-out loss and the free-running probe when `step` is due; step 0 is the untouched base on the same
        rows, items and seeds."""
        for interval, run in ((config['eval_every_steps'], evaluate), (config['probe_every_steps'], listen)):
            if interval is not None and (step % interval == 0 or final):
                run(step)

    def evaluate(step):
        began = time.monotonic()
        metrics = heldout_loss(model, evaluation, config['seed'], rank, world)
        if rank == 0:
            record = dict(**attempt, step=step, epoch=epoch, baseline=step == 0,
                          dataset_fingerprint=evaluation.fingerprint, **metrics)
            with (output / 'heldout.jsonl').open('a') as stream:
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
            print(json.dumps({'heldout_step': step, 'seconds': round(time.monotonic() - began, 1),
                              **{key: record[key] for key in ('loss', 'flow_loss', 'stop_loss', 'groups', 'languages')}}), flush=True)

    def listen(step):
        if probe is not None:
            try:   # the probe reports; a render it cannot make or measure must not end the run
                summary = probe.run(step)
            except Exception as error:
                summary = {'probe_step': step, 'error': f'{type(error).__name__}: {error}'}
            record = dict(**attempt, **summary)
            with (output / 'probe.jsonl').open('a') as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
            print(json.dumps(record, ensure_ascii=False), flush=True)
        if world > 1:
            dist.barrier()

    if step == 0:
        measure(0)
    while step < target_steps:
        plan = dataset.batch_plan(epoch=epoch, **plan_args)
        # A dedicated DataLoader generator leaves the model RNG unchanged on resume.
        generator = torch.Generator().manual_seed(config['seed'] + epoch + rank)
        loader = DataLoader(dataset, batch_sampler=plan[next_batch:], collate_fn=identity_collate,
                            num_workers=config['num_workers'], generator=generator)
        for batch_index, rows in enumerate(loader, start=next_batch):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                losses = wrapped(rows)
            if not torch.isfinite(losses['loss']):
                raise RuntimeError('Nonfinite training loss')
            losses['loss'].backward()
            gradient = torch.nn.utils.clip_grad_norm_(
                (p for p in model.parameters() if p.requires_grad), config['gradient_clip'], error_if_nonfinite=True)
            measured_gradient = None
            if rank == 0 and ((step + 1) % config['log_every_steps'] == 0 or step == 0):
                measured_gradient = torch.linalg.vector_norm(torch.stack([
                    torch.linalg.vector_norm(p.grad.detach().float())
                    for p in model.parameters() if p.requires_grad and p.grad is not None]))
            learning_rate = optimizer.param_groups[0]['lr']
            optimizer.step()
            if not torch.stack([torch.isfinite(p).all() for p in model.parameters()
                                if p.requires_grad]).all():
                raise RuntimeError('Nonfinite trainable parameter after optimizer step')
            scheduler.step()
            step += 1
            if rank == 0 and (step % config['log_every_steps'] == 0 or step == 1):
                record = dict(**attempt, step=step, epoch=epoch, loss=float(losses['loss'].detach()),
                              flow_loss=float(losses['flow_loss']), stop_loss=float(losses['stop_loss']),
                              gradient_norm=float(gradient),
                              clipped_gradient_norm=float(measured_gradient),
                              gradient_clipped=bool(gradient > config['gradient_clip']),
                              learning_rate=learning_rate, seconds=round(time.monotonic() - started, 1),
                              gpu_peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
                print(json.dumps(record), flush=True)
                with (output / 'train.jsonl').open('a') as stream:
                    stream.write(json.dumps(record) + '\n')
            next_batch = batch_index + 1
            measure(step, final=step == target_steps)
            snapshot_due = bool(config['save_every_steps']) and step % config['save_every_steps'] == 0
            full_due = step == target_steps or (bool(config['checkpoint_every_steps']) and
                                                step % config['checkpoint_every_steps'] == 0)
            if snapshot_due or full_due:
                states = [None] * world
                if world > 1:
                    dist.all_gather_object(states, rng_state())
                else:
                    states[0] = rng_state()
                if rank == 0 and full_due:
                    path = save_checkpoint(output / 'checkpoints', network, optimizer, scheduler,
                        config, dict(step=step, epoch=epoch, next_batch=next_batch,
                                     world_size=world, target_steps=target_steps,
                                     heldout_fingerprint=evaluation.fingerprint,
                                     attempt_id=attempt['attempt_id']), states, dataset.fingerprint,
                        base_digests=base_digests, mix_sha256=hashlib.sha256(mix_bytes).hexdigest())
                    prune_checkpoints(output / 'checkpoints', config['keep_last_checkpoints'])
                    print(f'Saved {path}', flush=True)
                if rank == 0:
                    snapshot = save_snapshot(output / 'snapshots', network, config, dict(step=step, epoch=epoch))
                    print(f'Saved {snapshot}', flush=True)
                if world > 1:
                    dist.barrier()
            if step >= target_steps:
                break
        epoch += 1
        next_batch = 0
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
