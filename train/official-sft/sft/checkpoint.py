# Fornace Voice trainer (see LICENSE for third-party attribution).
"""Atomic resumable training state, separate from inference exports."""
import random
from pathlib import Path

import numpy as np
import torch


FORMAT_VERSION = 1


def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state()}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state(state['cuda'])


def trainable_state(network):
    return {name: p.detach().cpu() for name, p in network.named_parameters() if p.requires_grad}


def restore_parameters(network, state):
    parameters = {name: p for name, p in network.named_parameters() if p.requires_grad}
    if set(parameters) != set(state):
        raise ValueError('Checkpoint trainable parameters do not match the training configuration')
    with torch.no_grad():
        for name, tensor in state.items():
            parameters[name].copy_(tensor)


def save_snapshot(directory, network, config, progress):
    """Weights-only bf16 snapshot for listening; sft.export reads it like a full checkpoint (about 1.4 GB)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'step_{progress["step"]:08d}.pt'
    temporary = path.with_suffix('.pt.tmp')
    trainable = {name: p.detach().to('cpu', torch.bfloat16) for name, p in network.named_parameters() if p.requires_grad}
    with temporary.open('wb') as stream:
        torch.save({'format_version': FORMAT_VERSION, 'trainable': trainable, 'config': config,
                    'progress': {'step': progress['step'], 'epoch': progress['epoch']}}, stream)
    temporary.replace(path)
    return path


def prune_checkpoints(directory, keep):
    """Keep the newest `keep` resumable checkpoints (8.4 GB each with the AdamW state)."""
    saved = sorted(Path(directory).glob('step_*_attempt_*.pt'))
    for path in saved[:-keep] if keep > 0 else []:
        path.unlink()


def save_checkpoint(directory, network, optimizer, scheduler, config, progress, states, fingerprint,
                    *, base_digests, mix_sha256):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    attempt_id = progress['attempt_id']
    path = directory / f'step_{progress["step"]:08d}_attempt_{attempt_id}.pt'
    temporary = path.with_suffix('.pt.tmp')
    with temporary.open('xb') as stream:
        torch.save({'format_version': FORMAT_VERSION, 'trainable': trainable_state(network),
                    'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                    'config': config, 'progress': progress, 'rng_states': states,
                    'dataset_fingerprint': fingerprint, 'base_digests': base_digests,
                    'mix_sha256': mix_sha256}, stream)
    path.hardlink_to(temporary)
    try:
        temporary.unlink()
        pointer = directory / f'latest_{attempt_id}.txt.tmp'
        with pointer.open('x') as stream:
            stream.write(path.name + '\n')
        pointer.replace(directory / 'latest.txt')
    except OSError as error:
        raise RuntimeError(f'Checkpoint saved at {path}; latest pointer update failed') from error
    return path
