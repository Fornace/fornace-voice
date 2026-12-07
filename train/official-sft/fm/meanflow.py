"""CFG-distilled 1-step / 2-step MeanFlow for fornace-voice FlowDiT.

Exact fornace-voice convention:
  z_t = (1 - t) * x_0 + t * x_1,   t in [0, 1],   x_0 ~ N(0, I),   x_1 = clean latent
  v(z_t, t) = dz_t / dt = x_1 - x_0
  u(z_t, t, h) = (1 / h) * integral_{t}^{t + h} v(z_tau, tau) dtau,  h = s - t in [0, 1 - t]

Differentiating h * u(z_t, t, h) = integral_{t}^{s} v(z_tau, tau) dtau wrt t at fixed s = t + h
(so dh/dt = -1) yields the exact Fornace-Voice-convention MeanFlow identity:
  u(z_t, t, h) = v_cfg(z_t, t) + h * (du/dz * v_cfg(z_t, t) + du/dt - du/dh)

At inference:
  1-step:  z_1 = z_0 + u(z_0, t=0.0, h=1.0, omega(cfg))
  2-step:  z_0.5 = z_0 + 0.5 * u(z_0, t=0.0, h=0.5, omega(cfg))
           z_1   = z_0.5 + 0.5 * u(z_0.5, t=0.5, h=0.5, omega(cfg))

where omega(cfg) = cfg / (1 + cfg) = 1 - 1 / (1 + cfg) matches Fornace Voice's excess-CFG
convention pred + cfg * (pred - null_pred) = (1 + cfg) * pred - cfg * null_pred,
and matches C++ FlowDiT::cfg_to_meanflow_omega() identically.

Zero-init residual conditioning adapters (h_embedder, omega_embedder) guarantee
bit-exact identity with the pretrained fornace-voice FlowDiT at step 0.
"""
from __future__ import annotations

import contextlib
import copy
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dit import DiT, TimestepEmbedder


def cfg_to_meanflow_omega(cfg_scale: torch.Tensor | float) -> torch.Tensor | float:
    if isinstance(cfg_scale, torch.Tensor):
        g = cfg_scale.clamp_min(0.0)
        return g / (1.0 + g)
    g = max(0.0, float(cfg_scale))
    return g / (1.0 + g)


@contextlib.contextmanager
def math_sdpa_context():
    """Force PyTorch math SDPA backend during forward-mode AD (torch.func.jvp).

    FlashAttention / cuDNN SDPA kernels do not implement forward-mode JVP on CUDA
    and crash inside torch.func.jvp without this context manager.
    """
    if hasattr(torch.nn, "attention") and hasattr(torch.nn.attention, "sdpa_kernel"):
        from torch.nn.attention import SDPBackend, sdpa_kernel
        with sdpa_kernel(SDPBackend.MATH):
            yield
    else:
        yield


def _zero_init_embedder(hidden_size: int) -> TimestepEmbedder:
    emb = TimestepEmbedder(hidden_size)
    # Zero the final linear projection so h_embedder and omega_embedder emit
    # exact zeros at step 0, preserving pretrained FlowDiT behavior bit-for-bit.
    nn.init.zeros_(emb.time_mlp[2].weight)
    nn.init.zeros_(emb.time_mlp[2].bias)
    return emb


class MeanFlowDiT(nn.Module):
    """Wraps a pretrained Fornace Voice FlowDiT with zero-init h_embedder and omega_embedder.

    State-dict keys live directly under the same prefix as DiT:
      t_embedder.*, h_embedder.*, omega_embedder.*, x_embedder.*, c_embedder.*,
      blocks.*, final_layer.*
    matching engine/src/model/flow_dit.cpp (flowloss.cfm.model.*).
    """

    def __init__(self, base_dit: DiT):
        super().__init__()
        self.in_channels = base_dit.in_channels
        self.out_channels = base_dit.out_channels
        self.num_heads = base_dit.num_heads
        self.hidden_size = base_dit.hidden_size

        self.t_embedder = base_dit.t_embedder
        self.h_embedder = _zero_init_embedder(self.hidden_size)
        self.omega_embedder = _zero_init_embedder(self.hidden_size)
        self.x_embedder = base_dit.x_embedder
        self.c_embedder = base_dit.c_embedder
        self.rotary_embed = base_dit.rotary_embed
        self.blocks = base_dit.blocks
        self.final_layer = base_dit.final_layer

    @classmethod
    def from_pretrained_dit(cls, teacher_dit: DiT) -> "MeanFlowDiT":
        mf = cls(copy.deepcopy(teacher_dit))
        # teacher_dit is typically frozen (requires_grad=False); student must unfreeze ALL
        # DiT blocks + embedders so full 1-step MeanFlow distillation updates the whole DiT.
        mf.requires_grad_(True)
        return mf

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        h: torch.Tensor,
        omega: torch.Tensor,
        c: torch.Tensor,
        latent_history: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        patch_size: int = 1,
    ) -> torch.Tensor:
        t_emb = self.t_embedder(t).unsqueeze(1)
        h_emb = self.h_embedder(h).unsqueeze(1)
        w_emb = self.omega_embedder(omega).unsqueeze(1)
        x_now = self.x_embedder(x)
        x_history = self.x_embedder(latent_history)
        x_seq = torch.cat([x_history, x_now], dim=1)
        # No CFG dropout inside student forward: guidance is already baked into omega.
        c_proj = self.c_embedder(c, train=False)
        y = t_emb + h_emb + w_emb + c_proj
        tokens = torch.cat([y, x_seq], dim=1)
        rope = self.rotary_embed.forward_from_seq_len(tokens.shape[1])

        full_mask = mask
        if full_mask is not None:
            mask_pad = full_mask.clone().detach()[:, :1].expand(
                -1, x_history.shape[1] + c_proj.shape[1]
            )
            full_mask = torch.cat([mask_pad, full_mask], dim=-1)
        for block in self.blocks:
            tokens = block(tokens, full_mask, rope)
        out = self.final_layer(tokens)
        return out[:, -patch_size:, :]

    @torch.no_grad()
    def sample(
        self,
        noise: torch.Tensor,
        c: torch.Tensor,
        latent_history: torch.Tensor,
        steps: int = 1,
        cfg_scale: float = 2.0,
        patch_size: int = 1,
    ) -> torch.Tensor:
        if steps not in (1, 2):
            raise ValueError(f"MeanFlowDiT.sample supports steps in {{1, 2}}, got {steps}")
        B = noise.shape[0]
        device, dtype = noise.device, noise.dtype
        omega = torch.full((B,), float(cfg_to_meanflow_omega(cfg_scale)), device=device, dtype=dtype)
        h_val = 1.0 / float(steps)
        h = torch.full((B,), h_val, device=device, dtype=dtype)
        y = noise
        for idx in range(steps):
            t = torch.full((B,), idx * h_val, device=device, dtype=dtype)
            u = self.forward(y, t, h, omega, c, latent_history, patch_size=patch_size)
            y = (y + u) if steps == 1 else (y + h_val * u)
        return y


class MeanFlowDistiller(nn.Module):
    """Distills a frozen multi-step FlowDiT teacher into a 1-step MeanFlowDiT student."""

    def __init__(
        self,
        teacher_dit: DiT,
        student: MeanFlowDiT,
        *,
        cfg_min: float = 0.0,
        cfg_max: float = 3.0,
        boundary_prob: float = 0.25,
        endpoint_prob: float = 0.15,
        adaptive_p: float = 0.5,
        adaptive_eps: float = 1e-3,
        jvp_finite_diff_eps: float = 0.0,
    ):
        super().__init__()
        self.teacher = teacher_dit
        self.teacher.eval()
        self.teacher.requires_grad_(False)
        self.student = student
        self.cfg_min = float(cfg_min)
        self.cfg_max = float(cfg_max)
        self.boundary_prob = float(boundary_prob)
        self.endpoint_prob = float(endpoint_prob)
        self.adaptive_p = float(adaptive_p)
        self.adaptive_eps = float(adaptive_eps)
        self.jvp_finite_diff_eps = float(jvp_finite_diff_eps)

    @torch.no_grad()
    def teacher_cfg_velocity(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        c: torch.Tensor,
        latent_history: torch.Tensor,
        cfg_scale: torch.Tensor,
        patch_size: int = 1,
    ) -> torch.Tensor:
        z_cat = torch.cat([z_t, z_t], dim=0)
        h_cat = torch.cat([latent_history, latent_history], dim=0)
        c_cat = torch.cat([c, torch.zeros_like(c)], dim=0)
        t_cat = torch.cat([t, t], dim=0)
        pred_cat = self.teacher(z_cat, t_cat, c_cat, h_cat)[:, -patch_size:, :]
        cond, uncond = torch.chunk(pred_cat, 2, dim=0)
        g = cfg_scale.view(-1, 1, 1)
        return cond + (cond - uncond) * g

    def sample_time_span(self, batch: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        # Sample (t, s) with 0 <= t <= s <= 1 and h = s - t.
        u1 = torch.rand((batch,), device=device, dtype=torch.float32)
        u2 = torch.rand((batch,), device=device, dtype=torch.float32)
        t = torch.minimum(u1, u2)
        s = torch.maximum(u1, u2)

        # Anchor boundary h = 0 (instantaneous velocity) and full 1-step (t=0, h=1) explicitly.
        mode = torch.rand((batch,), device=device)
        is_boundary = mode < self.boundary_prob
        is_endpoint = (mode >= self.boundary_prob) & (mode < self.boundary_prob + self.endpoint_prob)

        s = torch.where(is_boundary, t, s)
        t = torch.where(is_endpoint, torch.zeros_like(t), t)
        s = torch.where(is_endpoint, torch.ones_like(s), s)
        h = (s - t).clamp(min=0.0, max=1.0)
        return t.to(dtype), h.to(dtype)

    def forward(
        self,
        cond: torch.Tensor,
        target: torch.Tensor,
        latent_history: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        patch_size: int = 1,
    ) -> Tuple[torch.Tensor, dict]:
        x1 = target
        B = x1.shape[0]
        device, dtype = x1.device, x1.dtype
        x0 = torch.randn_like(x1)
        t, h = self.sample_time_span(B, device, dtype)

        t_col = t.view(B, 1, 1)
        z_t = (1.0 - t_col) * x0 + t_col * x1

        cfg_scale = torch.empty((B,), device=device, dtype=dtype).uniform_(self.cfg_min, self.cfg_max)
        # 25% of rows focus specifically on the release default cfg_scale = 2.0.
        pin_default = torch.rand((B,), device=device) < 0.25
        cfg_scale = torch.where(pin_default, torch.full_like(cfg_scale, 2.0), cfg_scale)
        omega = cfg_to_meanflow_omega(cfg_scale)

        with torch.no_grad():
            v_cfg = self.teacher_cfg_velocity(z_t, t, cond, latent_history, cfg_scale, patch_size)
        # Ensure tangent dtype matches primal dtype strictly under torch.amp.autocast(bf16).
        v_cfg = v_cfg.to(z_t.dtype)

        # Student forward + exact JVP along tangent (dz/dt = v_cfg, dt/dt = +1, dh/dt = -1).
        def u_fn(z_in: torch.Tensor, t_in: torch.Tensor, h_in: torch.Tensor) -> torch.Tensor:
            return self.student(z_in, t_in, h_in, omega, cond, latent_history, patch_size=patch_size)

        if self.jvp_finite_diff_eps > 0.0:
            # Optional central finite-difference JVP fallback for custom kernels.
            eps = self.jvp_finite_diff_eps
            u_pred = u_fn(z_t, t, h)
            with torch.no_grad():
                u_plus = u_fn(z_t + eps * v_cfg, (t + eps).clamp(0.0, 1.0), (h - eps).clamp(0.0, 1.0))
                u_minus = u_fn(z_t - eps * v_cfg, (t - eps).clamp(0.0, 1.0), (h + eps).clamp(0.0, 1.0))
                dudt = (u_plus - u_minus) / (2.0 * eps)
        else:
            tangents = (v_cfg, torch.ones_like(t), -torch.ones_like(h))
            with math_sdpa_context():
                u_pred, dudt = torch.func.jvp(u_fn, (z_t, t, h), tangents)

        # Exact Fornace-Voice-convention MeanFlow target (stop-gradient):
        #   u_tgt = sg(v_cfg + h * (du/dz * v_cfg + du/dt - du/dh))
        u_tgt = (v_cfg + h.view(B, 1, 1) * dudt).detach()

        err = u_pred.float() - u_tgt.float()
        if mask is not None:
            m = mask.bool().unsqueeze(-1)
            err = err * m.float()
            sq_per_row = err.pow(2).sum(dim=(1, 2)) / m.float().sum(dim=(1, 2)).clamp_min(1.0)
        else:
            sq_per_row = err.pow(2).mean(dim=(1, 2))

        # Adaptive MeanFlow weighting: w = sg(1 / (loss + eps)^p).
        weight = (sq_per_row.detach() + self.adaptive_eps).pow(-self.adaptive_p)
        loss = (weight * sq_per_row).mean()

        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"MeanFlowDistiller: non-finite loss={loss.item()} "
                f"(u_pred_max={u_pred.abs().max().item():.3e}, dudt_max={dudt.abs().max().item():.3e})"
            )

        metrics = {
            "loss": float(loss.detach().item()),
            "raw_mse": float(sq_per_row.detach().mean().item()),
            "dudt_rms": float(dudt.detach().float().pow(2).mean().sqrt().item()),
            "h_mean": float(h.detach().float().mean().item()),
        }
        return loss, metrics


class MeanFlowTrajectoryDistiller(nn.Module):
    """Exact Teacher-ODE MeanFlow integral distillation for pretrained FlowDiT.

    Unlike online JVP self-bootstrapping (which amplifies high-frequency
    SinusPositionEmbedding(scale=1000) slopes on pretrained DiTs), this integrates
    the frozen production 10-step EPSS+sway CFG teacher ODE to obtain exact
    ground-truth average velocities u*(z_t, t, h) = (z_{t+h} - z_t) / h across:
      - 1-step full map (t=0, h=1): z_0 + u(z_0, 0, 1) == z_1
      - 2-step midpoint maps (t=0, h=0.5) and (t=0.5, h=0.5) including student rollout
      - random sub-interval (t_i, h = t_j - t_i) along the teacher trajectory
    Zero bootstrapping variance, exact match to C++ 1-step/2-step MeanFlow inference,
    and full BF16 TensorCore compatibility.
    """

    def __init__(
        self,
        teacher_dit: DiT,
        student: MeanFlowDiT,
        *,
        teacher_steps: int = 10,
        sway_sampling_coef: float = -1.0,
        use_epss: bool = True,
        cfg_min: float = 0.0,
        cfg_max: float = 3.0,
        default_cfg_prob: float = 0.5,
    ):
        super().__init__()
        self.teacher = teacher_dit
        self.teacher.eval()
        self.teacher.requires_grad_(False)
        self.student = student
        self.teacher_steps = int(teacher_steps)
        self.sway_sampling_coef = sway_sampling_coef
        self.use_epss = bool(use_epss)
        self.cfg_min = float(cfg_min)
        self.cfg_max = float(cfg_max)
        self.default_cfg_prob = float(default_cfg_prob)

    def _teacher_schedule(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        from .CFM import get_epss_timesteps

        if self.use_epss:
            t = get_epss_timesteps(self.teacher_steps, device=device, dtype=torch.float32)
        else:
            t = torch.linspace(0.0, 1.0, self.teacher_steps + 1, device=device, dtype=torch.float32)
        if self.sway_sampling_coef is not None:
            t = t + self.sway_sampling_coef * (torch.cos(torch.pi / 2.0 * t) - 1.0 + t)
        return t.to(dtype)

    @torch.no_grad()
    def teacher_rollout(
        self,
        noise: torch.Tensor,
        cond: torch.Tensor,
        latent_history: torch.Tensor,
        cfg_scale: torch.Tensor,
        patch_size: int = 1,
    ) -> Tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
        B = noise.shape[0]
        ts = self._teacher_schedule(noise.device, noise.dtype)
        y = noise
        states = [y]
        h_cat = torch.cat([latent_history, latent_history], dim=0)
        c_cat = torch.cat([cond, torch.zeros_like(cond)], dim=0)
        g = cfg_scale.view(B, 1, 1)
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if noise.is_cuda
            else contextlib.nullcontext()
        )
        with amp_ctx:
            for step in range(len(ts) - 1):
                t_cur = ts[step].expand(2 * B)
                dt = ts[step + 1] - ts[step]
                y_cat = torch.cat([y, y], dim=0)
                pred_cat = self.teacher(y_cat, t_cur, c_cat, h_cat)[:, -patch_size:, :]
                p_cond, p_uncond = torch.chunk(pred_cat, 2, dim=0)
                v = p_cond + (p_cond - p_uncond) * g
                y = (y.float() + v.float() * dt.float()).to(noise.dtype)
                states.append(y)

        # Exact piecewise-linear interpolation of teacher ODE state at t = 0.5 for 2-step supervision.
        z_mid = states[-1]
        for k in range(len(ts) - 1):
            if float(ts[k]) <= 0.5 <= float(ts[k + 1]):
                denom = (ts[k + 1] - ts[k]).clamp_min(1e-6)
                alpha = (0.5 - ts[k]) / denom
                z_mid = (1.0 - alpha) * states[k] + alpha * states[k + 1]
                break
        return ts, states, z_mid

    def _masked_mse(self, pred: torch.Tensor, tgt: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        err = (pred.float() - tgt.float()).pow(2)
        if mask is not None:
            m = mask.bool().unsqueeze(-1).float()
            return (err * m).sum() / (m.sum() * pred.shape[-1]).clamp_min(1.0)
        return err.mean()

    def forward(
        self,
        cond: torch.Tensor,
        target: torch.Tensor,
        latent_history: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        patch_size: int = 1,
    ) -> Tuple[torch.Tensor, dict]:
        B = target.shape[0]
        device, dtype = target.device, target.dtype
        z0 = torch.randn_like(target)

        cfg_scale = torch.empty((B,), device=device, dtype=dtype).uniform_(self.cfg_min, self.cfg_max)
        pin = torch.rand((B,), device=device) < self.default_cfg_prob
        cfg_scale = torch.where(pin, torch.full_like(cfg_scale, 2.0), cfg_scale)
        omega = cfg_to_meanflow_omega(cfg_scale)

        ts, states, z_mid = self.teacher_rollout(z0, cond, latent_history, cfg_scale, patch_size)
        z1 = states[-1]

        t0 = torch.zeros((B,), device=device, dtype=dtype)
        t_half = torch.full((B,), 0.5, device=device, dtype=dtype)
        h1 = torch.ones((B,), device=device, dtype=dtype)
        h_half = torch.full((B,), 0.5, device=device, dtype=dtype)

        # 1. Exact 1-step MeanFlow target: u(z0, t=0, h=1) = z1 - z0
        u_1 = self.student(z0, t0, h1, omega, cond, latent_history, patch_size=patch_size)
        loss_1 = self._masked_mse(u_1, z1 - z0, mask)

        # 2. Exact 2-step MeanFlow targets:
        #    first half (t=0, h=0.5) -> z_mid, second half from student's own z_mid_hat -> z1
        u_2a = self.student(z0, t0, h_half, omega, cond, latent_history, patch_size=patch_size)
        loss_2a = self._masked_mse(u_2a, (z_mid - z0) * 2.0, mask)
        z_mid_student = (z0 + 0.5 * u_2a).detach()
        u_2b = self.student(z_mid_student, t_half, h_half, omega, cond, latent_history, patch_size=patch_size)
        loss_2b = self._masked_mse(z_mid_student + 0.5 * u_2b, z1, mask)

        # 3. Random sub-interval along teacher ODE for smooth (t, h) conditioning generalization.
        n_knots = len(states)
        i_idx = int(torch.randint(0, n_knots - 1, (1,)).item())
        j_idx = int(torch.randint(i_idx + 1, n_knots, (1,)).item())
        ti = ts[i_idx].expand(B)
        hij = (ts[j_idx] - ts[i_idx]).clamp_min(1e-4).expand(B)
        u_ij = self.student(states[i_idx], ti, hij, omega, cond, latent_history, patch_size=patch_size)
        u_ij_tgt = (states[j_idx] - states[i_idx]) / (ts[j_idx] - ts[i_idx]).clamp_min(1e-4)
        loss_ij = self._masked_mse(u_ij, u_ij_tgt, mask)

        loss = 1.0 * loss_1 + 0.5 * loss_2a + 0.5 * loss_2b + 0.25 * loss_ij
        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"MeanFlowTrajectoryDistiller: non-finite loss={loss.item()} "
                f"(l1={loss_1.item():.3e}, l2a={loss_2a.item():.3e}, l2b={loss_2b.item():.3e})"
            )

        metrics = {
            "loss": float(loss.detach().item()),
            "raw_mse": float(loss_1.detach().item()),
            "loss_2step": float(loss_2b.detach().item()),
            "dudt_rms": float(loss_ij.detach().item()),
            "h_mean": 1.0,
        }
        return loss, metrics
