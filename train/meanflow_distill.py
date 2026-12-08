#!/usr/bin/env python3
"""Distill fornace-voice's 10-step FlowDiT into a 1-step CFG-distilled MeanFlow DiT.

Starts strictly from the real pretrained fornace-voice weights (never random init),
freezes the LM trunk, AudioVAE, and teacher FlowDiT, and trains only the student
MeanFlowDiT (with zero-init h_embedder + omega_embedder) over the disjoint train
manifest while tracking held-out 1-step vs 10-step teacher latent parity on eval.jsonl.

Designed for H100 on Vast; includes --self-test-cpu to verify the exact MeanFlow
JVP identity and real DiT forward/backward math on CPU without touching GPU lock.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

HERE = Path(__file__).resolve().parent
for _cand in (HERE / "official-sft", HERE.parent / "train" / "official-sft", Path.cwd()):
    if (_cand / "fm").is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
        break

from fm.dit import DiT
from fm.meanflow import MeanFlowDiT, MeanFlowDistiller, MeanFlowTrajectoryDistiller, cfg_to_meanflow_omega


def run_cpu_self_test() -> None:
    """Verify exact Fornace-Voice-convention MeanFlow JVP math + real DiT zero-init & grad flow on CPU."""
    torch.manual_seed(42)

    # 1. Exact analytical check on a quadratic flow z(t) = z0 + a*t + 0.5*b*t^2:
    #    v(z, t) = a + b*t  =>  u_exact(z, t, h) = (1/h) int_t^{t+h} (a + b*tau) dtau = a + b*t + 0.5*b*h.
    #    Check our MeanFlow RHS: v(t) + h * (du/dz * v + du/dt - du/dh) == u_exact identically.
    B, D = 8, 64
    a = torch.randn(B, 1, D)
    b = torch.randn(B, 1, D)
    z = torch.randn(B, 1, D)
    t = torch.rand(B) * 0.5
    h = torch.rand(B) * 0.5
    v = a + b * t.view(B, 1, 1)

    def u_exact(z_in, t_in, h_in):
        return a + b * t_in.view(B, 1, 1) + 0.5 * b * h_in.view(B, 1, 1)

    u_val, dudt = torch.func.jvp(u_exact, (z, t, h), (v, torch.ones_like(t), -torch.ones_like(h)))
    rhs = v + h.view(B, 1, 1) * dudt
    max_err = (u_val - rhs).abs().max().item()
    assert max_err < 1e-6, f"Analytical MeanFlow identity failed: max_err={max_err}"

    # 2. Real fm.dit.DiT (small depth=2 for instant CPU check, real latent=64, cond=896)
    #    Freeze teacher_dit FIRST (matching real training) and verify student unfreezes ALL params,
    #    zero-init h_embedder / omega_embedder gives bit-exact parity at h=0, cfg=0,
    #    AND torch.func.jvp with math_sdpa_context computes finite gradients through ALL params.
    dit = DiT(in_channels=64, hidden_size=256, depth=2, num_heads=4, mlp_ratio=2.0, llm_cond_dim=896)
    dit.eval()
    dit.requires_grad_(False)
    student = MeanFlowDiT.from_pretrained_dit(dit)
    assert all(p.requires_grad for p in student.parameters()), "student inherited frozen teacher params!"
    student.eval()

    x = torch.randn(2, 1, 64)
    c = torch.randn(2, 1, 896)
    hist = torch.randn(2, 1, 64)
    t0 = torch.tensor([0.25, 0.75])
    h0 = torch.zeros(2)
    w0 = torch.zeros(2)

    with torch.no_grad():
        base_out = dit(x, t0, c, hist)[:, -1:, :]
        mf_out = student(x, t0, h0, w0, c, hist)
    zero_init_diff = (base_out - mf_out).abs().max().item()
    assert zero_init_diff == 0.0, f"Zero-init MeanFlow diverged from base DiT: {zero_init_diff}"

    # 3. Full MeanFlowDistiller JVP forward + backward step on CPU.
    student.train()
    distiller = MeanFlowDistiller(dit, student)
    loss, metrics = distiller(cond=c, target=x, latent_history=hist)
    loss.backward()

    h_grad_norm = student.h_embedder.time_mlp[2].weight.grad.norm().item()
    w_grad_norm = student.omega_embedder.time_mlp[2].weight.grad.norm().item()
    blk_grad_norm = student.final_layer.linear.weight.grad.norm().item()
    assert math.isfinite(metrics["loss"]) and metrics["loss"] > 0.0
    assert h_grad_norm > 0.0 and w_grad_norm > 0.0 and blk_grad_norm > 0.0, (
        "Zero gradient into MeanFlow embedders or DiT backbone"
    )

    # 4. Verify BF16 autocast with FP32 weights (exact Vast H100 training path) + pure BF16 JVP.
    student.zero_grad(set_to_none=True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        loss_ac, m_ac = distiller(cond=c, target=x, latent_history=hist)
    loss_ac.backward()
    assert math.isfinite(m_ac["loss"]) and student.h_embedder.time_mlp[2].weight.grad.norm().item() > 0.0

    dit_bf16 = copy.deepcopy(dit).to(torch.bfloat16).eval()
    student_bf16 = MeanFlowDiT.from_pretrained_dit(dit_bf16).to(torch.bfloat16).train()
    dist_bf16 = MeanFlowDistiller(dit_bf16, student_bf16)
    loss_bf16, m_bf16 = dist_bf16(
        cond=c.to(torch.bfloat16), target=x.to(torch.bfloat16), latent_history=hist.to(torch.bfloat16)
    )
    loss_bf16.backward()
    assert math.isfinite(m_bf16["loss"]) and student_bf16.h_embedder.time_mlp[2].weight.grad.float().norm().item() > 0.0

    # 5. Verify MeanFlowTrajectoryDistiller (production teacher-ODE integral path) + 1/2-step parity.
    from fm.CFM import CFM
    student.train()
    student.zero_grad(set_to_none=True)
    traj_distiller = MeanFlowTrajectoryDistiller(dit, student, teacher_steps=5)
    t_loss, t_metrics = traj_distiller(cond=c, target=x, latent_history=hist)
    t_loss.backward()
    assert math.isfinite(t_metrics["loss"]) and student.h_embedder.time_mlp[2].weight.grad.norm().item() > 0.0

    student.eval()
    s1 = student.sample(torch.randn(2, 1, 64), c, hist, steps=1, cfg_scale=2.0)
    s2 = student.sample(torch.randn(2, 1, 64), c, hist, steps=2, cfg_scale=2.0)
    assert s1.shape == (2, 1, 64) and torch.isfinite(s1).all()
    assert s2.shape == (2, 1, 64) and torch.isfinite(s2).all()
    assert abs(cfg_to_meanflow_omega(2.0) - (2.0 / 3.0)) < 1e-7
    ev = evaluate_parity(CFM(dit), student, [(c, hist)], cfg_scale=2.0, device=torch.device("cpu"))
    assert ev["eval_batches"] == 1 and math.isfinite(ev["step1_vs_step10_mse"])

    print(
        f"meanflow_distill CPU self-test PASS: "
        f"analytical_err={max_err:.2e} zero_init_diff={zero_init_diff:.1e} "
        f"jvp_loss={metrics['loss']:.4f} traj_loss={t_metrics['loss']:.4f} "
        f"h_grad={h_grad_norm:.3e} w_grad={w_grad_norm:.3e}"
    )


@torch.no_grad()
def evaluate_parity(teacher_cfm, student_mf: MeanFlowDiT, eval_batches, cfg_scale: float, device):
    """Measure held-out 1-step and 2-step MeanFlow latent parity against 10-step teacher ODE."""
    cos_1, mse_1, cos_2, mse_2, n = 0.0, 0.0, 0.0, 0.0, 0
    gen = torch.Generator(device=device)
    gen.manual_seed(1234)
    use_amp = device.type == "cuda"
    for cond, hist in eval_batches:
        cond = cond.to(device)
        hist = hist.to(device)
        noise = torch.randn((cond.shape[0], 1, 64), generator=gen, device=device, dtype=torch.float32)
        sde_zeros = torch.zeros((10, *noise.shape), device=device, dtype=torch.float32)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ref = teacher_cfm.sample(
                    noise=noise, c=cond, latent_history=hist, sde_noise=sde_zeros,
                    cfg_scale=cfg_scale, temperature=0.0, use_epss=True, sway_sampling_coef=-1.0,
                )
                p1 = student_mf.sample(noise, cond, hist, steps=1, cfg_scale=cfg_scale)
                p2 = student_mf.sample(noise, cond, hist, steps=2, cfg_scale=cfg_scale)
        else:
            ref = teacher_cfm.sample(
                noise=noise, c=cond, latent_history=hist, sde_noise=sde_zeros,
                cfg_scale=cfg_scale, temperature=0.0, use_epss=True, sway_sampling_coef=-1.0,
            )
            p1 = student_mf.sample(noise, cond, hist, steps=1, cfg_scale=cfg_scale)
            p2 = student_mf.sample(noise, cond, hist, steps=2, cfg_scale=cfg_scale)
        cos_1 += F.cosine_similarity(p1.float(), ref.float(), dim=-1).mean().item()
        mse_1 += F.mse_loss(p1.float(), ref.float()).item()
        cos_2 += F.cosine_similarity(p2.float(), ref.float(), dim=-1).mean().item()
        mse_2 += F.mse_loss(p2.float(), ref.float()).item()
        n += 1
    if n == 0:
        return {}
    return {
        "eval_batches": n,
        "step1_vs_step10_cos": cos_1 / n,
        "step1_vs_step10_mse": mse_1 / n,
        "step2_vs_step10_cos": cos_2 / n,
        "step2_vs_step10_mse": mse_2 / n,
    }


class _MeanFlowCFMAdapter(torch.nn.Module):
    """Adapts MeanFlowDiT.sample to FlowLoss.cfm.sample so sft.probe renders 1/2-step audio."""

    def __init__(self, student_mf: MeanFlowDiT, steps: int):
        super().__init__()
        self.model = student_mf
        self.steps = int(steps)

    def sample(self, noise, c, latent_history, sde_noise=None, cfg_scale=2.0,
               patch_size=1, sigma=0.25, temperature=0.0, **_kwargs):
        return self.model.sample(
            noise=noise, c=c, latent_history=latent_history,
            steps=self.steps, cfg_scale=float(cfg_scale), patch_size=patch_size,
        )


def export_meanflow_checkpoint(
    network,
    student_mf: MeanFlowDiT,
    model_dir: str,
    out_dir: Path,
    meta: dict,
    *,
    target_steps: int = 2,
    export_cfg_scale: float = 1.65,
):
    """Export full fornace-voice model with MeanFlow student FlowDiT weights (ready for C++ engine).

    Note: export_network converts network to bf16 and sets use_cache=True, so call only at
    the end of training (use save_meanflow_snapshot during training).
    """
    from sft.export import export_network

    orig_model = network.flowloss.cfm.model
    try:
        network.flowloss.cfm.model = student_mf
        export_network(network, model_dir, out_dir, dtype=torch.bfloat16)
    finally:
        network.flowloss.cfm.model = orig_model
    gen_path = out_dir / "generation.json"
    if (Path(model_dir) / "generation.json").is_file():
        gen = json.loads((Path(model_dir) / "generation.json").read_text())
    else:
        gen = {}
    gen["flow_steps"] = int(target_steps)
    gen["cfg_scale"] = float(export_cfg_scale)
    gen["meanflow"] = {
        "steps": int(target_steps),
        "fallback_steps": 2,
        "omega_convention": "cfg/(1+cfg)",
    }
    gen_path.write_text(json.dumps(gen, indent=2) + "\n")
    sft_prov = Path(model_dir) / "sft_provenance.json"
    if sft_prov.is_file():
        (out_dir / "sft_provenance.json").write_text(sft_prov.read_text())
    (out_dir / "meanflow_provenance.json").write_text(json.dumps(meta, indent=2) + "\n")


def build_balanced_batches(dataset, *, batch_size: int, max_frames: int, seed: int, stratify_by_task: bool = False):
    """Build language-balanced, frame-capped index batches (no OOM on long clips, no single-language skew)."""
    import random

    rng = random.Random(seed)
    buckets: dict[tuple, list[int]] = {}
    for idx, row in enumerate(dataset.rows):
        lang = row.get("language") or "unconditioned"
        key = (lang, str(row.get("task", "tts")).upper(), row.get("speaker_condition", "")) if stratify_by_task else (lang,)
        buckets.setdefault(key, []).append(idx)
    keys = sorted(buckets)
    for k in keys:
        rng.shuffle(buckets[k])

    # Round-robin interleave across buckets so every slice covers all languages/layouts evenly.
    ordered: list[int] = []
    pos = {k: 0 for k in keys}
    while True:
        progressed = False
        for k in keys:
            p = pos[k]
            if p < len(buckets[k]):
                ordered.append(buckets[k][p])
                pos[k] = p + 1
                progressed = True
        if not progressed:
            break

    batches: list[list[int]] = []
    cur: list[int] = []
    cur_frames = 0
    for idx in ordered:
        frames = int(dataset.rows[idx].get("_steps", 1))
        if cur and (len(cur) >= batch_size or cur_frames + frames > max_frames):
            batches.append(cur)
            cur = []
            cur_frames = 0
        cur.append(idx)
        cur_frames += frames
    if cur:
        batches.append(cur)
    return batches


def save_meanflow_snapshot(student_mf: MeanFlowDiT, out_path: Path, meta: dict):
    """Save compact (~180 MB) bf16 MeanFlowDiT snapshot without mutating the live network."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".pt.tmp")
    state = {k: v.detach().to(dtype=torch.bfloat16, device="cpu") for k, v in student_mf.state_dict().items()}
    torch.save({"format": "fornace_meanflow_v1", "meta": meta, "state_dict": state}, tmp)
    tmp.replace(out_path)


def extract_flow_conditioning(sft_helper, rows):
    """Run the frozen trunk + AudioVAE + aggregator to obtain exact teacher-forced
    (cond, target, history, valid_mask) tuples matching sft/model.py:DenseSFT.forward."""
    import prompt_contract
    from sft.data import prefix_for
    from torch.nn.utils.rnn import pad_sequence

    net = sft_helper.network
    device = sft_helper.device
    patch, history_size = net.patch_size, net.history_patch_size
    sequences, targets, histories, starts, counts, valid_masks, fills = [], [], [], [], [], [], []
    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else torch.no_grad()
    )
    with torch.no_grad(), amp_ctx:
        for row in rows:
            target = sft_helper.encode(("target", row["audio"]), row.get("_waveform"))
            valid_length = target.size(0)
            target = F.pad(target, (0, 0, 0, (-valid_length) % patch))
            n = target.size(0) // patch
            reference = (
                sft_helper.encode(("prompt", row["prompt_wav"]), row.get("_reference"))
                if row.get("prompt_wav")
                else None
            )
            if reference is not None:
                reference = F.pad(reference, (0, 0, 0, (-reference.size(0)) % patch))
            ref_steps = 0 if reference is None else reference.size(0) // patch
            if "_prefix_ids" in row and row.get("_reference_steps") == ref_steps:
                ids = list(row["_prefix_ids"])
                speaker_slots = row["_speaker_slots"]
                reference_start = row["_reference_start"]
            else:
                ids, speaker_slots, reference_start = prefix_for(row, net.tokenizer, ref_steps)
            start = len(ids)
            ids += [net.tokenizer.convert_tokens_to_ids(prompt_contract.AUDIO_PATCH)] * n
            embedding = net.get_input_embeddings()(torch.tensor(ids, device=device))
            speaker = sft_helper.speaker(row)
            if speaker is not None:
                value = net.spk_head(speaker)
                value = value.masked_fill(speaker.abs().lt(1e-9).all(), 0)
                embedding = embedding.clone()
                embedding[speaker_slots[0]] = value.to(embedding.dtype)
            if reference is not None:
                fills.append(
                    (len(sequences), reference_start, start, reference.reshape(-1, patch, net.latent_dim))
                )
            fills.append((len(sequences), start, len(ids), target.reshape(-1, patch, net.latent_dim)))
            sequences.append(embedding)
            targets.append(target.reshape(n, patch, net.latent_dim))
            history = target.new_zeros(history_size, net.latent_dim)
            if reference is not None:
                copied = min(history_size, reference.size(0))
                history[-copied:] = reference[-copied:]
            history = torch.cat([history, target[:-patch]], dim=0)
            histories.append(history.unfold(0, history_size, patch).permute(0, 2, 1))
            valid_masks.append(
                torch.arange(target.size(0), device=device).lt(valid_length).reshape(n, patch)
            )
            starts.append(start)
            counts.append(n)

        projected = net.linear_proj_audio(torch.cat([f[3] for f in fills]))[:, 0]
        offset = 0
        for index, begin, end, patches in fills:
            sequences[index] = sequences[index].clone()
            sequences[index][begin:end] = projected[offset : offset + patches.size(0)].to(
                sequences[index].dtype
            )
            offset += patches.size(0)
        lengths = torch.tensor([len(s) for s in sequences], device=device)
        inputs = pad_sequence(sequences, batch_first=True)
        mask = torch.arange(inputs.size(1), device=device)[None] < lengths[:, None]
        position_ids = mask.long().cumsum(-1).sub(1).masked_fill(~mask, 0)
        llm = net.model.get_base_model() if hasattr(net.model, "get_base_model") else net.model
        hidden = llm.model(
            inputs_embeds=inputs,
            attention_mask=mask,
            position_ids=position_ids,
            use_cache=False,
            return_dict=True,
        ).last_hidden_state
        conditions = torch.cat(
            [hidden[i, start - 1 : start - 1 + n] for i, (start, n) in enumerate(zip(starts, counts))]
        )[:, None]
        return (
            conditions.float(),
            torch.cat(targets).float(),
            torch.cat(histories).float(),
            torch.cat(valid_masks),
        )


def train(config_path: Path) -> None:
    cfg = yaml.safe_load(config_path.read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Full MeanFlow distillation requires CUDA (Vast H100); use --self-test-cpu on CPU")

    from fm.CFM import CFM
    from sft.data import TTSDataset, identity_collate
    from sft.model import DenseSFT, load_network
    from torch.utils.data import DataLoader

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(int(cfg.get("seed", 42)))
    torch.cuda.manual_seed_all(int(cfg.get("seed", 42)))
    network, model_dir = load_network(cfg["model_path"], device)
    # Freeze trunk, AudioVAE, aggregator, stop_head, spk_head, and teacher DiT.
    network.requires_grad_(False)
    network.eval()

    teacher_dit = copy.deepcopy(network.flowloss.cfm.model).to(device).eval()
    teacher_dit.requires_grad_(False)
    teacher_cfm = CFM(teacher_dit)
    student_mf = MeanFlowDiT.from_pretrained_dit(teacher_dit).to(device).train()
    student_mf.requires_grad_(True)
    trainable_tensors = sum(1 for p in student_mf.parameters() if p.requires_grad)
    trainable_params = sum(p.numel() for p in student_mf.parameters() if p.requires_grad)
    total_tensors = sum(1 for _ in student_mf.parameters())
    if trainable_tensors != total_tensors:
        raise RuntimeError(
            f"MeanFlowDiT must have all {total_tensors} tensors trainable, got {trainable_tensors}"
        )
    print(f"[meanflow] student trainable: {trainable_tensors} tensors ({trainable_params:,} params)", flush=True)
    ema_mf = copy.deepcopy(student_mf).eval()
    ema_mf.requires_grad_(False)
    if cfg.get("compile", True) and device.type == "cuda" and shutil.which("g++"):
        # In-place compile after deepcopy preserves clean ema_mf & exact state_dict() keys for snapshots/export.
        teacher_dit.compile(dynamic=True)
        student_mf.compile(dynamic=True)
        print("[meanflow] Enabled torch.compile(dynamic=True) on teacher_dit and student_mf", flush=True)

    distill_mode = str(cfg.get("distill_mode", "trajectory"))
    if distill_mode == "jvp":
        distiller = MeanFlowDistiller(
            teacher_dit,
            student_mf,
            cfg_min=cfg.get("cfg_min", 0.0),
            cfg_max=cfg.get("cfg_max", 3.0),
            boundary_prob=cfg.get("boundary_prob", 0.25),
            endpoint_prob=cfg.get("endpoint_prob", 0.15),
        ).to(device)
    elif distill_mode == "trajectory":
        distiller = MeanFlowTrajectoryDistiller(
            teacher_dit,
            student_mf,
            teacher_steps=int(cfg.get("teacher_steps", 10)),
            cfg_min=cfg.get("cfg_min", 0.0),
            cfg_max=cfg.get("cfg_max", 3.0),
            default_cfg_prob=float(cfg.get("default_cfg_prob", 0.5)),
        ).to(device)
    else:
        raise ValueError(f"Unknown distill_mode: {distill_mode}")

    sft_helper = DenseSFT(network, model_dir, speaker_dropout=0.0)
    sft_helper.eval()
    train_manifests = cfg["train_data"] if isinstance(cfg["train_data"], list) else [cfg["train_data"]]
    eval_manifests = cfg["eval_data"] if isinstance(cfg["eval_data"], list) else [cfg["eval_data"]]
    max_seq = int(cfg.get("max_sequence_length", 512))
    train_ds = TTSDataset(
        train_manifests, network.tokenizer, network.config,
        min_duration=cfg.get("min_duration", 1.0), max_duration=cfg.get("max_duration", 30.0),
        max_sequence_length=max_seq,
    )
    eval_ds = TTSDataset(
        eval_manifests, network.tokenizer, network.config,
        min_duration=cfg.get("min_duration", 1.0), max_duration=cfg.get("max_duration", 30.0),
        max_sequence_length=max_seq,
    )
    batch_size = int(cfg.get("batch_size", 8))
    max_frames = int(cfg.get("max_frames_per_batch", 2048))
    seed = int(cfg.get("seed", 42))
    target_steps = int(cfg.get("target_steps", 2))
    export_cfg_scale = float(cfg.get("export_cfg_scale", 1.65))
    select_metric = f"step{target_steps}_vs_step10_mse"

    lr = float(cfg.get("learning_rate", 1e-4))
    min_lr = float(cfg.get("min_learning_rate", 1e-5))
    max_steps = int(cfg.get("max_steps", 4000))
    warmup_steps = int(cfg.get("warmup_steps", 200))
    ema_decay = float(cfg.get("ema_decay", 0.999))
    grad_clip = float(cfg.get("gradient_clip", 1.0))
    eval_every = int(cfg.get("eval_every_steps", 400))
    out_root = Path(cfg["output_dir"])
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "resolved_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (out_root / "data_summary.json").write_text(json.dumps({
        "train_rows": len(train_ds),
        "eval_rows": len(eval_ds),
        "target_steps": target_steps,
        "select_metric": select_metric,
        "model_dir": model_dir,
        "vae_trunks": getattr(network, "vae_trunks", {}),
    }, indent=2) + "\n")

    opt = torch.optim.AdamW(student_mf.parameters(), lr=lr,
                            weight_decay=float(cfg.get("weight_decay", 0.01)),
                            betas=(0.9, 0.95), fused=torch.cuda.is_available())

    # Cache stratified held-out conditioning batches covering all languages and conditioning layouts.
    eval_batches = build_balanced_batches(
        eval_ds, batch_size=batch_size, max_frames=max_frames, seed=seed, stratify_by_task=True
    )[: int(cfg.get("eval_max_batches", 16))]
    eval_loader = DataLoader(eval_ds, batch_sampler=eval_batches, num_workers=2, collate_fn=identity_collate)
    eval_pairs = []
    for batch in eval_loader:
        c_e, _, h_e, _ = extract_flow_conditioning(sft_helper, batch)
        eval_pairs.append((c_e.cpu(), h_e.cpu()))

    train_log = (out_root / "train.jsonl").open("a")
    heldout_log = (out_root / "heldout.jsonl").open("a")

    # Step 0 baseline parity before any MeanFlow updates.
    ev0 = evaluate_parity(teacher_cfm, ema_mf, eval_pairs,
                          cfg_scale=float(cfg.get("eval_cfg_scale", 2.0)), device=device)
    print(f"[eval step=0] {json.dumps(ev0)}", flush=True)
    heldout_log.write(json.dumps({"step": 0, **ev0}) + "\n")
    heldout_log.flush()

    best_mse = float("inf")
    best_step = 0
    best_eval = ev0
    best_ema_state = None

    num_workers = int(cfg.get("num_workers", 4))
    loader_kw = dict(
        num_workers=num_workers,
        collate_fn=identity_collate,
        pin_memory=(device.type == "cuda"),
    )
    if num_workers > 0:
        loader_kw["persistent_workers"] = True
        loader_kw["prefetch_factor"] = 4

    step = 0
    epoch = 0
    t_start = time.time()
    while step < max_steps:
        train_batches = build_balanced_batches(
            train_ds, batch_size=batch_size, max_frames=max_frames, seed=seed + epoch, stratify_by_task=False
        )
        train_loader = DataLoader(
            train_ds,
            batch_sampler=train_batches,
            **loader_kw,
        )
        epoch += 1
        for batch in train_loader:
            if step >= max_steps:
                break
            cond, target, history, valid_mask = extract_flow_conditioning(sft_helper, batch)

            # Cosine schedule with linear warmup.
            if step < warmup_steps:
                cur_lr = lr * float(step + 1) / float(max(1, warmup_steps))
            else:
                prog = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
                cur_lr = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            opt.zero_grad(set_to_none=True)
            # Frozen LM+AudioVAE conditioning & teacher rollout run in bf16 autocast;
            # student forward/backward runs in fp32 (TF32 TensorCores on A100/H100) so
            # RMSNorm weights & gradients stay exact fp32 with zero dtype mismatch.
            loss, metrics = distiller(
                cond=cond, target=target, latent_history=history, mask=valid_mask,
                patch_size=network.patch_size,
            )
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(student_mf.parameters(), grad_clip).item()
            if not math.isfinite(grad_norm):
                raise FloatingPointError(f"Non-finite grad_norm={grad_norm} at step {step}")
            opt.step()

            # Ramp EMA decay gently over early steps so step 400 EMA reflects trained student.
            eff_decay = min(ema_decay, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for p_ema, p in zip(ema_mf.parameters(), student_mf.parameters()):
                    p_ema.mul_(eff_decay).add_(p, alpha=1.0 - eff_decay)

            step += 1
            if step % int(cfg.get("log_every_steps", 20)) == 0 or step == 1:
                wall = time.time() - t_start
                rec = {
                    "step": step,
                    "lr": cur_lr,
                    "loss": metrics["loss"],
                    "raw_mse": metrics["raw_mse"],
                    "dudt_rms": metrics["dudt_rms"],
                    "grad_norm": grad_norm,
                    "frames": int(cond.shape[0]),
                    "wall_s": round(wall, 1),
                }
                train_log.write(json.dumps(rec) + "\n")
                train_log.flush()
                print(
                    f"step={step}/{max_steps} lr={cur_lr:.2e} loss={metrics['loss']:.4f} "
                    f"mse={metrics['raw_mse']:.4f} grad={grad_norm:.3f} frames={cond.shape[0]} wall={wall:.1f}s",
                    flush=True,
                )

            if step % eval_every == 0 or step == max_steps:
                ev = evaluate_parity(teacher_cfm, ema_mf, eval_pairs,
                                     cfg_scale=float(cfg.get("eval_cfg_scale", 2.0)), device=device)
                print(f"[eval step={step}] {json.dumps(ev)}", flush=True)
                heldout_log.write(json.dumps({"step": step, **ev}) + "\n")
                heldout_log.flush()
                snap_path = out_root / "snapshots" / f"meanflow_step_{step:08d}.pt"
                save_meanflow_snapshot(
                    ema_mf, snap_path,
                    {"base_model": cfg["model_path"], "step": step, "eval": ev},
                )
                if ev.get(select_metric, float("inf")) < best_mse:
                    best_mse = ev[select_metric]
                    best_step = step
                    best_eval = ev
                    best_ema_state = {k: v.detach().cpu().clone() for k, v in ema_mf.state_dict().items()}

    train_log.close()
    heldout_log.close()

    # Load best EMA weights for final free-running audio probe and full safetensors export.
    if best_ema_state is not None:
        ema_mf.load_state_dict(best_ema_state)
    ema_mf.eval()

    # Free-running audio probe comparing 10-step teacher vs 1-step & 2-step MeanFlow on held-out clips.
    probe_data = cfg.get("probe_data")
    probe_summary = {}
    if probe_data and Path(probe_data).is_file():
        from sft.probe import Probe

        # Bound probe to first 12 items (covering voice cloning, freeform, emotion, basic, English, stress)
        # so end-of-run audio verification completes in ~2 minutes total across all 3 modes.
        probe_obj = Probe(probe_data, sft_helper, out_root)
        max_probe = int(cfg.get("probe_max_items", 12))
        if len(probe_obj.items) > max_probe:
            probe_obj.items = probe_obj.items[:max_probe]

        orig_cfm = network.flowloss.cfm
        try:
            for tag, adapter, step_id in [
                ("teacher_10step", teacher_cfm, 0),
                ("meanflow_1step", _MeanFlowCFMAdapter(ema_mf, steps=1), best_step),
                ("meanflow_2step", _MeanFlowCFMAdapter(ema_mf, steps=2), best_step + 1),
            ]:
                network.flowloss.cfm = adapter
                probe_summary[tag] = probe_obj.run(step_id)
                print(f"[probe {tag}] {json.dumps(probe_summary[tag])}", flush=True)
        finally:
            network.flowloss.cfm = orig_cfm
        (out_root / "probe.jsonl").write_text(json.dumps(probe_summary, indent=2) + "\n")

    # Export full C++20/MLX-ready model directory at the very end (safe to convert network -> bf16 now).
    export_dir = out_root / f"export-meanflow-step_{best_step:08d}"
    export_meanflow_checkpoint(
        network, copy.deepcopy(ema_mf), model_dir, export_dir,
        {
            "base_model": cfg["model_path"],
            "best_step": best_step,
            "final_step": step,
            "target_steps": target_steps,
            "select_metric": select_metric,
            "eval": best_eval,
            "probe": probe_summary,
        },
        target_steps=target_steps,
        export_cfg_scale=export_cfg_scale,
    )
    print(f"[export] wrote C++20/MLX MeanFlow release weights to {export_dir}", flush=True)


def finalize_snapshot(config_path: Path, snapshot_path: Path) -> None:
    """Run 1-step & 2-step audio probes and full C++20/MLX export from a saved MeanFlow snapshot."""
    cfg = yaml.safe_load(config_path.read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from fm.CFM import CFM
    from sft.model import DenseSFT, load_network
    from sft.probe import Probe

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    saved = torch.load(snapshot_path, map_location="cpu", weights_only=False)
    meta = saved["meta"]
    best_step = int(meta["step"])
    network, model_dir = load_network(cfg["model_path"], device)
    network.requires_grad_(False)
    network.eval()

    teacher_dit = copy.deepcopy(network.flowloss.cfm.model).to(device).eval()
    teacher_cfm = CFM(teacher_dit)
    ema_mf = MeanFlowDiT.from_pretrained_dit(teacher_dit).to(device)
    ema_mf.load_state_dict({k: v.to(device=device, dtype=torch.float32) for k, v in saved["state_dict"].items()}, strict=True)
    ema_mf.eval()

    sft_helper = DenseSFT(network, model_dir, speaker_dropout=0.0)
    sft_helper.eval()
    out_root = Path(cfg["output_dir"])
    out_root.mkdir(parents=True, exist_ok=True)

    probe_summary = {}
    probe_data = cfg.get("probe_data")
    if probe_data and Path(probe_data).is_file():
        probe_obj = Probe(probe_data, sft_helper, out_root)
        max_probe = int(cfg.get("probe_max_items", 12))
        if len(probe_obj.items) > max_probe:
            probe_obj.items = probe_obj.items[:max_probe]
        orig_cfm = network.flowloss.cfm
        try:
            for tag, adapter, step_id in [
                ("teacher_10step", teacher_cfm, 0),
                ("meanflow_1step", _MeanFlowCFMAdapter(ema_mf, steps=1), best_step),
                ("meanflow_2step", _MeanFlowCFMAdapter(ema_mf, steps=2), best_step + 1),
            ]:
                network.flowloss.cfm = adapter
                probe_summary[tag] = probe_obj.run(step_id)
                print(f"[probe {tag}] {json.dumps(probe_summary[tag])}", flush=True)
        finally:
            network.flowloss.cfm = orig_cfm
        (out_root / "probe.jsonl").write_text(json.dumps(probe_summary, indent=2) + "\n")

    target_steps = int(cfg.get("target_steps", 2))
    export_cfg_scale = float(cfg.get("export_cfg_scale", 1.65))
    export_dir = out_root / f"export-meanflow-step_{best_step:08d}"
    export_meanflow_checkpoint(
        network, copy.deepcopy(ema_mf), model_dir, export_dir,
        {
            "base_model": cfg["model_path"],
            "best_step": best_step,
            "target_steps": target_steps,
            "snapshot": str(snapshot_path),
            "eval": meta.get("eval", {}),
            "probe": probe_summary,
        },
        target_steps=target_steps,
        export_cfg_scale=export_cfg_scale,
    )
    print(f"[export] wrote C++20/MLX MeanFlow release weights to {export_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="YAML config for Vast H100 MeanFlow distillation")
    parser.add_argument("--finalize-snapshot", type=Path,
                        help="Run 1/2-step audio probes and full safetensors export from a saved snapshot")
    parser.add_argument("--self-test-cpu", action="store_true",
                        help="Run exact analytical + real DiT JVP math test on CPU (zero GPU lock)")
    args = parser.parse_args()
    if args.self_test_cpu:
        run_cpu_self_test()
        return
    if not args.config:
        parser.error("--config is required unless --self-test-cpu is set")
    if args.finalize_snapshot:
        finalize_snapshot(args.config, args.finalize_snapshot)
        return
    train(args.config)


if __name__ == "__main__":
    main()
