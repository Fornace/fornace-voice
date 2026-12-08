# Fornace Voice trainer (see LICENSE for third-party attribution).
"""Teacher-forced training against the released 0.5B prompt/weight layout."""
import contextlib
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoTokenizer

from configuration_fornace_voice import FornaceVoiceConfig
from modeling_fornace_voice import FornaceVoiceForConditionalGeneration
import prompt_contract
from sft.checkpoint import restore_rng, rng_state
from sft.data import prefix_for, resolve_model
from sft.losses import global_means, stop_statistics


HEADS = ('linear_proj_audio', 'flowloss', 'stop_head', 'spk_head')
# Keys each AudioVAE trunk attends: the current one and the 64 before it (the released FlashAttention window and the
# native engine). Without the window the latents are wrong by half their size.
VAE_ATTENTION_KEYS = 65


def vae_trunks(network):
    """Layers run, attention backend and keys attended for the three AudioVAE trunks; raises when one is off contract."""
    audio = network.audio
    report = {}
    for name, trunk in (('encoder', audio.encoder.encoder), ('aggregator', audio.encoder.aggregator),
                        ('decoder', audio.decoder.decoder)):
        config = trunk.config
        backend = config._attn_implementation
        window = config.sliding_window if config.use_sliding_window else None
        keys = None if window is None else window + (backend == 'flash_attention_2')
        report[name] = {'layers': len(trunk.layers), 'attention': backend, 'keys': keys}
        if config.num_hidden_layers != len(trunk.layers) or keys != VAE_ATTENTION_KEYS:
            raise ValueError(f'AudioVAE {name} is off contract: {report[name]}, '
                             f'config.num_hidden_layers={config.num_hidden_layers}')
    return report


@contextlib.contextmanager
def eval_mode(model):
    """Eval mode with the training RNG streams put back afterwards: what runs inside (held-out loss, the
    free-running probe) must not change what training draws next, and the DiT must not drop its condition."""
    state = rng_state()
    flags = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        yield
    finally:
        for module, training in flags:
            module.training = training
        restore_rng(state)


def load_network(model_path, device):
    directory = resolve_model(model_path)
    config = FornaceVoiceConfig.from_pretrained(directory)
    if config.model_type != 'dense':
        raise ValueError('SFT currently supports fornace-voice-0.5b only')
    network, loading = FornaceVoiceForConditionalGeneration.from_pretrained(
        directory, config=config, torch_dtype=torch.float32, low_cpu_mem_usage=True,
        output_loading_info=True, local_files_only=True)
    tied = network.get_input_embeddings().weight is network.get_output_embeddings().weight
    missing = [key for key in loading['missing_keys']
               if not (key == 'model.lm_head.weight' and tied)]
    problems = {key: value for key, value in loading.items()
                if key != 'missing_keys' and value}
    if missing or problems:
        raise ValueError(f'Base checkpoint load mismatch: missing={missing}; other={problems}')
    network.tokenizer = AutoTokenizer.from_pretrained(directory, trust_remote_code=True, local_files_only=True)
    network.audio.requires_grad_(False)
    network.to(device)
    if torch.device(device).type == 'cuda':
        network.audio.to(torch.bfloat16)
    network.audio.eval()
    network.model.config.use_cache = False
    network.vae_trunks = vae_trunks(network)
    return network, directory


def configure_training(network, config):
    mode = config.get('mode', 'full')
    if mode == 'lora':
        from peft import LoraConfig, get_peft_model
        network.model = get_peft_model(network.model, LoraConfig(
            task_type='CAUSAL_LM', bias='none',
            **config.get('lora', {'r': 8, 'lora_alpha': 16, 'lora_dropout': 0.05,
                                'target_modules': ['q_proj', 'k_proj', 'v_proj', 'o_proj']})))
    elif mode != 'full':
        raise ValueError('mode must be full or lora')
    heads = config.get('train_heads', list(HEADS))
    unknown = set(heads) - set(HEADS)
    if unknown:
        raise ValueError(f'Unknown train_heads: {sorted(unknown)}')
    for name in HEADS:
        getattr(network, name).requires_grad_(name in heads)
    if config.get('gradient_checkpointing', True):
        network.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={'use_reentrant': False})
    return mode


class DenseSFT(nn.Module):
    def __init__(self, network, model_dir, *, speaker_dropout=0.5):
        super().__init__()
        self.network = network
        self.model_dir = model_dir
        self.speaker_dropout = float(speaker_dropout)
        if not 0 <= self.speaker_dropout <= 1:
            raise ValueError('speaker_dropout must be in [0, 1]')
        self.extractor = None
        self.speaker_cache = {}
        # VAE posterior (mean, std) per clip and role, computed once; each use draws fresh noise, which is what
        # OobleckDiagonalGaussianDistribution.sample does, so training sees the same distribution of latents
        # without re-running the frozen encoder for every row.
        self.posterior_cache = {}
        precache_dir = os.environ.get('FORNACE_VOICE_PRECACHE_DIR')
        if precache_dir:
            self.load_precache(precache_dir)

    def load_precache(self, directory):
        """Load precomputed CAMPPlus embeddings and AudioVAE posteriors from disk (zero forward-pass stalls)."""
        root = Path(directory)
        campplus_file = root / 'campplus.pt'
        if campplus_file.is_file():
            loaded_spk = torch.load(campplus_file, map_location='cpu', weights_only=False)
            self.speaker_cache.update(loaded_spk)
        for shard in sorted(root.glob('posteriors_rank*.pt')):
            loaded_post = torch.load(shard, map_location='cpu', weights_only=False)
            self.posterior_cache.update(loaded_post)
        single = root / 'posteriors.pt'
        if single.is_file():
            self.posterior_cache.update(torch.load(single, map_location='cpu', weights_only=False))
        if int(os.environ.get('RANK', 0)) == 0:
            print(f'[PRECACHE] Loaded {len(self.posterior_cache)} AudioVAE posteriors and '
                  f'{len(self.speaker_cache)} CAMPPlus embeddings from {root}', flush=True)

    def train(self, mode=True):
        super().train(mode)
        self.network.audio.eval()
        return self

    @property
    def device(self):
        return next(self.network.parameters()).device

    def encode(self, key, waveform):
        """A posterior sample of the clip's latent [T, D]; the posterior is cached under key."""
        if key not in self.posterior_cache:
            if waveform is None:
                raise KeyError(f'Pre-cached AudioVAE posterior missing for {key}')
            audio = self.network.audio
            with torch.no_grad():
                frames = math.ceil(waveform.numel() / audio.config.enc_kwargs['input_dim'])
                if audio.config.patch_size != -1:
                    frames = math.ceil(frames / audio.config.patch_size)
                hidden, _ = audio.encoder(waveform.to(self.device)[None])
                mean, scale = hidden.transpose(1, 2).chunk(2, dim=1)
                std = F.softplus(scale) + 1e-4
            self.posterior_cache[key] = (
                mean[0].transpose(0, 1)[:frames].to(device='cpu', dtype=torch.bfloat16).contiguous(),
                std[0].transpose(0, 1)[:frames].to(device='cpu', dtype=torch.bfloat16).contiguous(),
            )
        mean_cpu, std_cpu = self.posterior_cache[key]
        mean = mean_cpu.to(self.device, non_blocking=True)
        std = std_cpu.to(self.device, non_blocking=True)
        return mean + std * torch.randn_like(mean)

    def campplus(self, waveform):
        """The 192-dimensional CAMPPlus embedding of a waveform at the model's sample rate."""
        if self.extractor is None:
            from spkemb_extractor import SpkembExtractor
            campplus = Path(self.model_dir) / 'campplus.onnx'
            if not campplus.is_file():
                raise FileNotFoundError(f'Speaker conditioning needs {campplus}')
            self.extractor = SpkembExtractor(str(campplus))
        import torchaudio
        speech = torchaudio.functional.resample(waveform, self.network.audio.config.sample_rate, 16000)
        return self.extractor(speech[None]).reshape(192).float()

    def speaker(self, row):
        condition = row['speaker_condition']
        if condition == 'none':
            return None
        if condition == 'zero':
            return torch.zeros(192, device=self.device)
        if condition == 'embedding':
            path = row.get('speaker_embedding')
            if not path:
                raise ValueError(f'{row.get("_id")}: speaker_condition=embedding requires speaker_embedding')
        else:
            path = row.get('speaker_embedding') or (
                row['prompt_wav'] if condition == 'reference' else row['audio'])
        if path not in self.speaker_cache:
            if row.get('speaker_embedding'):
                embedding = torch.from_numpy(np.load(path, allow_pickle=False).reshape(192).copy()).float()
            else:
                wav_key = '_reference_raw' if condition == 'reference' else '_waveform'
                if wav_key not in row:
                    raise KeyError(f'Pre-cached CAMPPlus embedding missing for {path}')
                # CAMPPlus sees the raw prompt, as fornace_voice_encode and the inference
                # prompt loader do; only the VAE encode takes the padded waveform.
                embedding = self.campplus(row[wav_key])
            self.speaker_cache[path] = embedding
        embedding = self.speaker_cache[path].to(self.device)
        if self.training and torch.rand(()) < self.speaker_dropout:
            embedding = torch.zeros_like(embedding)
        return embedding

    def forward(self, rows):
        net = self.network
        patch, history_size = net.patch_size, net.history_patch_size
        if history_size < patch or history_size % patch:
            raise ValueError('history_patch_size must be a positive multiple of patch_size')
        sequences, targets, histories, starts, counts, valid_masks, fills = [], [], [], [], [], [], []
        used_spk_head = False
        for row in rows:
            target = self.encode(('target', row['audio']), row.get('_waveform'))
            valid_length = target.size(0)
            target = F.pad(target, (0, 0, 0, (-valid_length) % patch))
            n = target.size(0) // patch
            if n < 5:
                raise ValueError(f'{row["_id"]}: too few audio steps for stop supervision')
            reference = self.encode(('prompt', row['prompt_wav']), row.get('_reference')) if row.get('prompt_wav') else None
            if reference is not None:
                reference = F.pad(reference, (0, 0, 0, (-reference.size(0)) % patch))
                if reference.size(0) // patch != row['_reference_steps']:
                    raise ValueError(f'{row["_id"]}: reference length differs from the indexed length')
            ref_steps = 0 if reference is None else reference.size(0) // patch
            if '_prefix_ids' in row and row.get('_reference_steps') == ref_steps:
                ids = list(row['_prefix_ids'])
                speaker_slots = row['_speaker_slots']
                reference_start = row['_reference_start']
            else:
                ids, speaker_slots, reference_start = prefix_for(row, net.tokenizer, ref_steps)
            start = len(ids)
            ids += [net.tokenizer.convert_tokens_to_ids(prompt_contract.AUDIO_PATCH)] * n
            if len(ids) != start + row['_steps']:
                raise ValueError(f'{row["_id"]}: actual audio length differs from the indexed length')
            embedding = net.get_input_embeddings()(torch.tensor(ids, device=self.device))
            speaker = self.speaker(row)
            if speaker is not None:
                used_spk_head = True
                value = net.spk_head(speaker)
                # Match native condition dropout, including the projection bias.
                value = value.masked_fill(speaker.abs().lt(1e-9).all(), 0)
                embedding = embedding.clone()
                embedding[speaker_slots[0]] = value.to(embedding.dtype)
            # The aggregator treats each patch on its own, so all rows go through it once, after the loop.
            if reference is not None:
                fills.append((len(sequences), reference_start, start, reference.reshape(-1, patch, net.latent_dim)))
            fills.append((len(sequences), start, len(ids), target.reshape(-1, patch, net.latent_dim)))
            sequences.append(embedding)
            targets.append(target.reshape(n, patch, net.latent_dim))
            history = target.new_zeros(history_size, net.latent_dim)
            if reference is not None:
                copied = min(history_size, reference.size(0))
                history[-copied:] = reference[-copied:]
            history = torch.cat([history, target[:-patch]], dim=0)
            histories.append(history.unfold(0, history_size, patch).permute(0, 2, 1))
            valid_masks.append(torch.arange(target.size(0), device=self.device).lt(valid_length).reshape(n, patch))
            starts.append(start)
            counts.append(n)
        projected = net.linear_proj_audio(torch.cat([f[3] for f in fills]))[:, 0]
        offset = 0
        for index, begin, end, patches in fills:
            sequences[index] = sequences[index].clone()
            sequences[index][begin:end] = projected[offset:offset + patches.size(0)].to(sequences[index].dtype)
            offset += patches.size(0)
        lengths = torch.tensor([len(s) for s in sequences], device=self.device)
        inputs = pad_sequence(sequences, batch_first=True)
        mask = torch.arange(inputs.size(1), device=self.device)[None] < lengths[:, None]
        position_ids = mask.long().cumsum(-1).sub(1).masked_fill(~mask, 0)
        llm = net.model.get_base_model() if hasattr(net.model, 'get_base_model') else net.model
        # TTS has no supervised text tokens; avoid the large vocabulary logits.
        output = llm.model(inputs_embeds=inputs, attention_mask=mask,
                           position_ids=position_ids, use_cache=False, return_dict=True)
        hidden = output.last_hidden_state
        conditions = torch.cat([hidden[i, start-1:start-1+n]
                                for i, (start, n) in enumerate(zip(starts, counts))])[:, None]
        flow_sum, flow_count = net.flowloss.cfm(
            cond=conditions, target=torch.cat(targets), latent_history=torch.cat(histories),
            mask=torch.cat(valid_masks), patch_size=patch, reduction='sum_and_count')
        # Native stop targets: the hidden that predicts frame j also decides the
        # stop, so the positive sits on the final frame's own hidden (step n-1),
        # not on the hidden that follows the last <audio> token. The three
        # pre-terminal positions stay ignored, and the native guard forbids a
        # stop before step 4, which is why a sample needs at least five frames.
        stop_hidden = pad_sequence([hidden[i, start-1:start-1+n]
                                    for i, (start, n) in enumerate(zip(starts, counts))], batch_first=True)
        labels = torch.full(stop_hidden.shape[:2], -100, device=self.device, dtype=torch.long)
        for i, n in enumerate(counts):
            labels[i, :n] = 0
            labels[i, n-4:n-1] = -100
            labels[i, n-1] = 1
        pos_sum, pos_count, neg_sum, neg_count = stop_statistics(net.stop_head(stop_hidden), labels)
        flow_loss, positive, negative = global_means(
            [flow_sum, pos_sum, neg_sum], [flow_count, pos_count, neg_count])
        stop_loss = (positive + negative) / 2
        total_loss = flow_loss + 0.01 * stop_loss
        if not used_spk_head and net.spk_head.weight.requires_grad:
            total_loss = total_loss + 0.0 * (net.spk_head.weight.sum() + net.spk_head.bias.sum())
        return {'loss': total_loss,
                'flow_loss': flow_loss.detach(), 'stop_loss': stop_loss.detach(),
                'audio_steps': sum(counts), 'text_tokens': int(lengths.sum()) - sum(counts)}
