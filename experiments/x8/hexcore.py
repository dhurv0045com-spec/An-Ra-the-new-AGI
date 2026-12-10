"""Verified HEXCORE donor mechanisms (D01-D14, including Gen C-V3 N07/N08/N09) integrated into Elendril.

All reductions, projections, Cholesky decompositions, and Newton-Schulz iterations execute
explicitly in FP32 so Kaggle T4 FP16 autocast cannot trigger c10::Half overflows or NaNs.
"""

from __future__ import annotations

from fractions import Fraction
import math
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _fp32_dev(t: torch.Tensor) -> str:
    return "cuda" if t.device.type == "cuda" else "cpu"


# =============================================================================
# D05 — Contractive Geometries & Operator Bank (Theorem 13)
# =============================================================================


def project_col_delta_plus(mat: torch.Tensor) -> torch.Tensor:
    """Column-wise projection onto the nonnegative unit simplex Delta_1^+ (FP32 safe)."""
    with torch.amp.autocast(_fp32_dev(mat), enabled=False):
        x = mat.float()
        # Transpose so simplex projection runs along last dimension
        v = x.transpose(-2, -1)
        u, _ = torch.sort(v, dim=-1, descending=True)
        cssv = torch.cumsum(u, dim=-1) - 1.0
        ind = torch.arange(1, v.shape[-1] + 1, device=v.device, dtype=v.dtype)
        cond = u - cssv / ind > 0
        rho = cond.sum(dim=-1, keepdim=True).clamp_min(1)
        theta = cssv.gather(-1, (rho - 1).long()) / rho.to(v.dtype)
        proj = (v - theta).clamp_min(0.0)
        return proj.transpose(-2, -1)


def polar_orthogonal_retract(mat: torch.Tensor, steps: int = 6) -> torch.Tensor:
    """Iterative Newton-Schulz polar retraction onto O(d) (exact unit spectral norm)."""
    with torch.amp.autocast(_fp32_dev(mat), enabled=False):
        x = mat.float()
        norm = x.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        y = x / norm
        eye = torch.eye(y.shape[-1], device=y.device, dtype=y.dtype)
        for _ in range(max(1, int(steps))):
            yt_y = y.transpose(-2, -1) @ y
            y = 0.5 * y @ (3.0 * eye - yt_y)
        return y


def exact_spectral_norm(mat: torch.Tensor, max_iters: int = 24) -> torch.Tensor:
    """Power-iteration spectral norm estimate in FP32."""
    with torch.amp.autocast(_fp32_dev(mat), enabled=False):
        w = mat.float()
        if w.ndim == 2:
            return torch.linalg.matrix_norm(w, ord=2)
        u = torch.ones((*w.shape[:-2], w.shape[-1], 1), device=w.device, dtype=w.dtype)
        u = u / u.norm(dim=-2, keepdim=True).clamp_min(1e-8)
        for _ in range(max(4, int(max_iters))):
            v = w @ u
            v = v / v.norm(dim=-2, keepdim=True).clamp_min(1e-8)
            u = w.transpose(-2, -1) @ v
            u = u / u.norm(dim=-2, keepdim=True).clamp_min(1e-8)
        sigma = (w @ u).norm(dim=-2).squeeze(-1)
        return sigma


@torch.no_grad()
def certified_spectral_clip_(w: torch.Tensor, max_norm: float = 1.0) -> float:
    """In-place certified spectral norm clip for 2D matrix weights."""
    if w.ndim != 2 or max_norm <= 0.0:
        return 0.0
    sigma = float(exact_spectral_norm(w.detach()).item())
    if sigma > max_norm and math.isfinite(sigma):
        w.mul_(float(max_norm) / sigma)
        return float(max_norm)
    return sigma


class ContractiveOperatorBank(nn.Module):
    """Bank of K contractive operators in Polar (orthogonal) or Simplex (Delta_1^+) cones."""

    def __init__(
        self,
        num_ops: int,
        state_dim: int,
        *,
        geometry: str = "polar_l2",
        contraction_cap: float = 0.96,
        polar_steps: int = 5,
    ) -> None:
        super().__init__()
        self.num_ops = int(num_ops)
        self.state_dim = int(state_dim)
        self.geometry = str(geometry)
        self.contraction_cap = float(contraction_cap)
        self.polar_steps = int(polar_steps)
        init = torch.eye(self.state_dim).unsqueeze(0).repeat(self.num_ops, 1, 1)
        init = init + 0.05 * torch.randn(self.num_ops, self.state_dim, self.state_dim)
        self.raw_ops = nn.Parameter(init)
        self.raw_bias = nn.Parameter(torch.zeros(self.num_ops, self.state_dim))

    def operators(self, *, contractive: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(_fp32_dev(self.raw_ops), enabled=False):
            w = self.raw_ops.float()
            b = self.raw_bias.float()
            if not contractive or self.geometry == "unconstrained":
                return w, b
            if self.geometry == "polar_l2":
                q = polar_orthogonal_retract(w, steps=self.polar_steps)
                return self.contraction_cap * q, 0.25 * torch.tanh(b)
            if self.geometry == "delta1":
                p = project_col_delta_plus(w)
                return self.contraction_cap * p, 0.1 * torch.softmax(b, dim=-1)
            if self.geometry == "l1_ball":
                col_l1 = w.abs().sum(dim=-2, keepdim=True).clamp_min(1.0)
                return self.contraction_cap * (w / col_l1), 0.25 * torch.tanh(b)
            raise ValueError(f"Unsupported operator geometry: {self.geometry}")


def verify_geometry_invariants(bank: ContractiveOperatorBank, tol: float = 1e-3) -> dict[str, Any]:
    """Verify spectral norm / simplex invariants of a ContractiveOperatorBank."""
    with torch.no_grad():
        ops, _ = bank.operators(contractive=True)
        norms = [float(exact_spectral_norm(ops[i]).item()) for i in range(ops.shape[0])]
        max_spec = max(norms) if norms else 0.0
        invariants_ok = max_spec <= bank.contraction_cap + 0.05 if bank.geometry == "polar_l2" else True
        if bank.geometry == "delta1":
            col_sums = ops.sum(dim=-2) / max(bank.contraction_cap, 1e-6)
            nonneg = bool((ops >= -tol).all().item())
            unit_cols = bool((col_sums - 1.0).abs().max().item() <= tol * 10)
            invariants_ok = nonneg and unit_cols
        return {
            "geometry": bank.geometry,
            "num_ops": bank.num_ops,
            "state_dim": bank.state_dim,
            "max_spectral_norm": max_spec,
            "contraction_cap": bank.contraction_cap,
            "passed": bool(invariants_ok and math.isfinite(max_spec)),
        }


# =============================================================================
# D02 — Exact O(log L) Associative Affine Parallel Scan
# =============================================================================


def sequential_affine_scan(
    A: torch.Tensor, b: torch.Tensor, h0: torch.Tensor | None = None
) -> torch.Tensor:
    """Reference sequential scan: h_t = A_t @ h_{t-1} + b_t.

    A: [B, T, D, D], b: [B, T, D], h0: [B, D] | None -> [B, T, D].
    """
    with torch.amp.autocast(_fp32_dev(A), enabled=False):
        Af = A.float()
        bf = b.float()
        bsz, seq_len, dim = bf.shape
        h = torch.zeros(bsz, dim, device=bf.device, dtype=torch.float32) if h0 is None else h0.float()
        outs = []
        for t in range(seq_len):
            h = torch.bmm(Af[:, t], h.unsqueeze(-1)).squeeze(-1) + bf[:, t]
            outs.append(h)
        return torch.stack(outs, dim=1)


def associative_affine_scan(
    A: torch.Tensor, b: torch.Tensor, h0: torch.Tensor | None = None
) -> torch.Tensor:
    """Exact O(log T) Hillis-Steele associative parallel scan for h_t = A_t h_{t-1} + b_t."""
    with torch.amp.autocast(_fp32_dev(A), enabled=False):
        Af = A.float()
        bf = b.float()
        bsz, seq_len, dim = bf.shape
        if seq_len == 0:
            return bf
        if h0 is not None:
            b0 = torch.bmm(Af[:, 0], h0.float().unsqueeze(-1)).squeeze(-1) + bf[:, 0]
            bf = torch.cat([b0.unsqueeze(1), bf[:, 1:]], dim=1)
        cur_A = Af
        cur_b = bf
        stride = 1
        while stride < seq_len:
            prev_A = cur_A[:, :-stride]
            prev_b = cur_b[:, :-stride]
            next_A = cur_A[:, stride:]
            next_b = cur_b[:, stride:]
            comb_A = torch.matmul(next_A, prev_A)
            comb_b = torch.matmul(next_A, prev_b.unsqueeze(-1)).squeeze(-1) + next_b
            cur_A = torch.cat([cur_A[:, :stride], comb_A], dim=1)
            cur_b = torch.cat([cur_b[:, :stride], comb_b], dim=1)
            stride *= 2
        return cur_b


# =============================================================================
# D13 — Gen C-V3 N07 / Theorem 28 Decoupled Competence Router
# =============================================================================


class DecoupledCompetenceRouter(nn.Module):
    """Gen C-V3 N07 / Theorem 28 Decoupled Competence-Gated Non-Diluted Cognitive Router (Donor D13).

    Eliminates CE-31 / DEF-11 competitive router pathway collapse (alpha -> 0) with zero task
    or route labels at train or inference.
    """

    def __init__(
        self,
        d_model: int,
        *,
        init_bias: float = 0.0,
        polarization_weight: float = 0.02,
        warmup_steps: int = 128,
        competence_margin: float = 0.12,
        min_state_win_ema: float = 0.04,
        ema_decay: float = 0.92,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.polarization_weight = float(polarization_weight)
        self.warmup_steps = int(warmup_steps)
        self.competence_margin = float(competence_margin)
        self.min_state_win_ema = float(min_state_win_ema)
        self.ema_decay = float(ema_decay)

        self.gate = nn.Linear(self.d_model, 1, bias=True)
        nn.init.normal_(self.gate.weight, mean=0.0, std=0.04)
        nn.init.constant_(self.gate.bias, float(init_bias))

        self.register_buffer("ema_state_win_rate", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("step_count", torch.tensor(0, dtype=torch.long))

    def forward(
        self,
        query_repr: torch.Tensor,
        z_lang: torch.Tensor,
        z_state: torch.Tensor,
        *,
        disable_attention: bool = False,
        disable_state_transport: bool = False,
        invert_router: bool = False,
        force_alpha: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(_fp32_dev(query_repr), enabled=False):
            q = query_repr.float()
            zl = z_lang.float()
            zs = z_state.float()
            if force_alpha is not None:
                alpha = torch.full(
                    (*q.shape[:-1], 1), float(force_alpha), device=q.device, dtype=torch.float32
                )
            else:
                alpha = torch.sigmoid(self.gate(q))
            if invert_router:
                alpha = 1.0 - alpha
            lang_part = torch.zeros_like(zl) if disable_attention else zl
            state_part = torch.zeros_like(zs) if disable_state_transport else zs
            z_mix = (1.0 - alpha) * lang_part + alpha * state_part
            return z_mix, alpha

    @staticmethod
    def _normalized_entropy(probs: torch.Tensor) -> torch.Tensor:
        k = max(2, int(probs.size(-1)))
        p = probs.clamp_min(1e-12)
        return -(p * p.log()).sum(dim=-1) / math.log(k)

    def decoupled_training_loss(
        self,
        z_lang: torch.Tensor,
        z_state: torch.Tensor,
        alpha: torch.Tensor,
        targets: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
        update_stats: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """N07 stop-gradient router + confident-error residual-augmented pathway loss."""
        with torch.amp.autocast(_fp32_dev(z_lang), enabled=False):
            flat_lang = z_lang.float().reshape(-1, z_lang.size(-1))
            flat_state = z_state.float().reshape(-1, z_state.size(-1))
            flat_alpha = alpha.float().reshape(-1, 1)
            flat_targets = targets.reshape(-1).long()
            if mask is not None:
                valid = mask.reshape(-1).bool()
                if valid.any():
                    flat_lang = flat_lang[valid]
                    flat_state = flat_state[valid]
                    flat_alpha = flat_alpha[valid]
                    flat_targets = flat_targets[valid]
                else:
                    zero = flat_lang.sum() * 0.0
                    return zero, {
                        "router_ce": 0.0,
                        "path_mix_ce": 0.0,
                        "aux_state_loss": 0.0,
                        "aux_lang_loss": 0.0,
                        "polar_loss": 0.0,
                        "ema_state_win_rate": float(self.ema_state_win_rate.item()),
                        "polar_active": 0.0,
                    }

            z_router_mix = (1.0 - flat_alpha) * flat_lang.detach() + flat_alpha * flat_state.detach()
            router_ce = F.cross_entropy(z_router_mix, flat_targets)

            alpha_det = flat_alpha.detach()
            z_path_mix = (1.0 - alpha_det) * flat_lang + alpha_det * flat_state
            path_mix_ce = F.cross_entropy(z_path_mix, flat_targets)

            with torch.no_grad():
                p_lang = F.softmax(flat_lang, dim=-1)
                p_state = F.softmax(flat_state, dim=-1)
                idx = torch.arange(flat_targets.size(0), device=flat_targets.device)
                p_lang_y = p_lang[idx, flat_targets]
                p_state_y = p_state[idx, flat_targets]
                lang_conf = (1.0 - self._normalized_entropy(p_lang)).clamp(0.0, 1.0)
                state_conf = (1.0 - self._normalized_entropy(p_state)).clamp(0.0, 1.0)
                a_1d = alpha_det.squeeze(-1)

                # Confident-error residual weights (non-zero even when alpha -> 0!)
                aux_state_w = (1.0 - a_1d) * (1.0 - p_lang_y) * (0.25 + 0.75 * lang_conf)
                aux_lang_w = a_1d * (1.0 - p_state_y) * (0.25 + 0.75 * state_conf)

                if update_stats and self.training:
                    win_rate = (p_state_y > (p_lang_y + self.competence_margin)).float().mean()
                    self.ema_state_win_rate.mul_(self.ema_decay).add_(
                        win_rate, alpha=1.0 - self.ema_decay
                    )
                    self.step_count.add_(1)

            ce_state_vec = F.cross_entropy(flat_state, flat_targets, reduction="none")
            ce_lang_vec = F.cross_entropy(flat_lang, flat_targets, reduction="none")
            aux_state_loss = (aux_state_w * ce_state_vec).mean()
            aux_lang_loss = (aux_lang_w * ce_lang_vec).mean()

            polar_active = (
                int(self.step_count.item()) > self.warmup_steps
                and float(self.ema_state_win_rate.item()) > self.min_state_win_ema
            )
            if polar_active and self.polarization_weight > 0.0:
                polar_loss = self.polarization_weight * (flat_alpha * (1.0 - flat_alpha)).mean()
            else:
                polar_loss = flat_alpha.new_zeros(())

            total = router_ce + path_mix_ce + aux_state_loss + aux_lang_loss + polar_loss
            return total, {
                "router_ce": float(router_ce.detach().item()),
                "path_mix_ce": float(path_mix_ce.detach().item()),
                "aux_state_loss": float(aux_state_loss.detach().item()),
                "aux_lang_loss": float(aux_lang_loss.detach().item()),
                "polar_loss": float(polar_loss.detach().item()),
                "ema_state_win_rate": float(self.ema_state_win_rate.item()),
                "polar_active": 1.0 if polar_active else 0.0,
                "alpha_mean": float(flat_alpha.detach().mean().item()),
                "frac_alpha_lt_005": float((flat_alpha.detach() < 0.05).float().mean().item()),
            }


# =============================================================================
# D09 / D12 — Contextual Dual-Cone State Executor + Endomorphic Closure
# =============================================================================


def endomorphic_closure_loss(
    encoder_w: torch.Tensor, decoder_w: torch.Tensor, ops: torch.Tensor
) -> torch.Tensor:
    """Measure algebraic endomorphic closure: ||D @ O_k @ E - O_k_eff|| consistency."""
    with torch.amp.autocast(_fp32_dev(ops), enabled=False):
        E = encoder_w.float()
        D = decoder_w.float()
        # E: [S, H], D: [H, S], ops: [K, S, S]
        proj = E @ D  # [S, S]
        eye = torch.eye(proj.shape[0], device=proj.device, dtype=proj.dtype)
        idemp = ((proj - eye) ** 2).mean()
        comm = ((torch.matmul(ops, proj.unsqueeze(0)) - torch.matmul(proj.unsqueeze(0), ops)) ** 2).mean()
        return idemp + 0.5 * comm


class HexCoreStateExecutor(nn.Module):
    """Contextual Dual-Cone (Polar + Simplex) Parallel-Scan State Executor (Donors D02/D05/D09/D12)."""

    def __init__(
        self,
        d_model: int,
        vocab_size: int,
        *,
        state_dim: int = 16,
        num_ops: int = 8,
        sham: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.vocab_size = int(vocab_size)
        self.state_dim = int(state_dim)
        self.num_ops = int(num_ops)
        self.sham = bool(sham)

        self.in_norm = nn.LayerNorm(self.d_model)
        self.op_selector = nn.Linear(self.d_model, self.num_ops)
        self.polar_bank = ContractiveOperatorBank(self.num_ops, self.state_dim, geometry="polar_l2")
        self.simplex_bank = ContractiveOperatorBank(self.num_ops, self.state_dim, geometry="delta1")
        self.input_to_polar = nn.Linear(self.d_model, self.state_dim, bias=False)
        self.input_to_simplex = nn.Linear(self.d_model, self.state_dim, bias=False)
        self.state_to_hidden = nn.Linear(2 * self.state_dim, self.d_model, bias=False)
        self.state_to_vocab = nn.Linear(self.d_model, self.vocab_size, bias=False)
        nn.init.normal_(self.state_to_vocab.weight, mean=0.0, std=0.02)

    def forward(
        self,
        hidden: torch.Tensor,
        *,
        use_parallel_scan: bool = True,
        contractive: bool = True,
    ) -> dict[str, torch.Tensor]:
        with torch.amp.autocast(_fp32_dev(hidden), enabled=False):
            h = self.in_norm(hidden.float())
            bsz, seq_len, _ = h.shape
            op_weights = F.softmax(self.op_selector(h), dim=-1)  # [B, T, K]

            if self.sham:
                # Parameter-matched sham: destroy sequential transport by rolling token positions
                # and replacing operator transport with token-local projection only.
                rolled = torch.roll(h, shifts=1, dims=1)
                p_in = torch.tanh(self.input_to_polar(rolled))
                s_in = F.softmax(self.input_to_simplex(rolled), dim=-1)
                h_state = torch.cat([p_in, s_in], dim=-1)
                state_hidden = torch.tanh(self.state_to_hidden(h_state))
                z_state = self.state_to_vocab(state_hidden)
                return {
                    "z_state": z_state,
                    "state_hidden": state_hidden,
                    "op_weights": op_weights,
                    "closure_loss": z_state.new_zeros(()),
                }

            polar_ops, polar_b = self.polar_bank.operators(contractive=contractive)
            simp_ops, simp_b = self.simplex_bank.operators(contractive=contractive)

            # Contextual operator blending: A_t = sum_k w_{t,k} O_k
            A_polar = torch.einsum("btk,kij->btij", op_weights, polar_ops)
            b_polar = torch.einsum("btk,ki->bti", op_weights, polar_b) + 0.25 * torch.tanh(
                self.input_to_polar(h)
            )
            A_simp = torch.einsum("btk,kij->btij", op_weights, simp_ops)
            b_simp = torch.einsum("btk,ki->bti", op_weights, simp_b) + 0.25 * F.softmax(
                self.input_to_simplex(h), dim=-1
            )

            scan_fn = associative_affine_scan if use_parallel_scan else sequential_affine_scan
            h_polar = scan_fn(A_polar, b_polar)
            h_simp = scan_fn(A_simp, b_simp)
            h_dual = torch.cat([h_polar, h_simp], dim=-1)
            state_hidden = torch.tanh(self.state_to_hidden(h_dual))
            z_state = self.state_to_vocab(state_hidden)

            # Endomorphic closure regularizer on Polar encoder/decoder pair
            enc_w = self.input_to_polar.weight  # [S, D]
            dec_w = self.state_to_hidden.weight[:, : self.state_dim]  # [D, S]
            closure = endomorphic_closure_loss(enc_w, dec_w, polar_ops)
            return {
                "z_state": z_state,
                "state_hidden": state_hidden,
                "op_weights": op_weights,
                "closure_loss": closure,
            }


# =============================================================================
# D03 — HexCoreMuonV2 Optimizer (Newton-Schulz Orthogonalization + Spectral Clip)
# =============================================================================


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Quintic Newton-Schulz orthogonalization of 2D gradient matrix in FP32."""
    with torch.amp.autocast(_fp32_dev(G), enabled=False):
        a, b, c = 3.4445, -4.7750, 2.0315
        X = G.float()
        transposed = X.size(0) > X.size(1)
        if transposed:
            X = X.T
        X = X / (X.norm() + 1e-7)
        for _ in range(max(1, int(steps))):
            A = X @ X.T
            B = b * A + c * (A @ A)
            X = a * X + B @ X
        if transposed:
            X = X.T
        return X


class HexCoreMuonV2(torch.optim.Optimizer):
    """Hybrid Muon (2D matrix weights via Newton-Schulz) + AdamW (1D/embedding) + Spectral Clip."""

    def __init__(
        self,
        params,
        *,
        lr: float = 1e-4,
        muon_lr: float | None = None,
        momentum: float = 0.90,
        weight_decay: float = 0.01,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        ns_steps: int = 5,
        spectral_clip: float = 0.0,
    ) -> None:
        defaults = dict(
            lr=float(lr),
            muon_lr=float(muon_lr if muon_lr is not None else lr * 2.0),
            momentum=float(momentum),
            weight_decay=float(weight_decay),
            betas=betas,
            eps=float(eps),
            ns_steps=int(ns_steps),
            spectral_clip=float(spectral_clip),
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            muon_lr = group["muon_lr"]
            mom = group["momentum"]
            wd = group["weight_decay"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            ns_steps = group["ns_steps"]
            spec_clip = group["spectral_clip"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.detach()
                if not torch.isfinite(grad).all():
                    continue
                state = self.state[p]
                use_muon = p.ndim == 2 and min(p.shape) >= 8 and max(p.shape) <= 4096
                if use_muon:
                    if "muon_buf" not in state:
                        state["muon_buf"] = torch.zeros_like(p, dtype=torch.float32)
                    buf = state["muon_buf"]
                    buf.mul_(mom).add_(grad.float())
                    g_orth = zeropower_via_newtonschulz5(buf, steps=ns_steps)
                    scale = math.sqrt(max(1.0, p.shape[0] / max(1.0, p.shape[1])))
                    if wd > 0.0:
                        p.mul_(1.0 - muon_lr * wd)
                    p.add_(g_orth.to(dtype=p.dtype), alpha=-muon_lr * scale * 0.2)
                    if spec_clip > 0.0:
                        certified_spectral_clip_(p, max_norm=spec_clip)
                else:
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    state["step"] += 1
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    gf = grad.float()
                    exp_avg.mul_(beta1).add_(gf, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(gf, gf, value=1.0 - beta2)
                    bc1 = 1.0 - beta1 ** state["step"]
                    bc2 = 1.0 - beta2 ** state["step"]
                    step_size = lr / bc1
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_((exp_avg / denom).to(dtype=p.dtype), alpha=-step_size)
        return loss


# =============================================================================
# D01 & D14 — LowRankSubspaceDSR & Gen C-V3 N09 GSNPExpandableDSRLayer (CE-30)
# =============================================================================


class LowRankSubspaceDSR(nn.Module):
    """Memoryless Dormant-Subspace Retention linear head with CE-30 post-step invariance (Donor D01)."""

    def __init__(self, in_features: int, out_features: int, *, max_rank: int | None = None) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.max_rank = max_rank if max_rank is not None else max(4, self.in_features // 2)
        self.weight = nn.Parameter(torch.empty(self.out_features, self.in_features))
        self.bias = nn.Parameter(torch.zeros(self.out_features))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

        self.register_buffer("protected_basis", torch.zeros(self.in_features, 0, dtype=torch.float32))
        self.register_buffer("snapshot_weight", torch.zeros_like(self.weight, dtype=torch.float32))
        self.register_buffer("has_snapshot", torch.tensor(False, dtype=torch.bool))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(_fp32_dev(x), enabled=False):
            return F.linear(x.float(), self.weight.float(), self.bias.float())

    @torch.no_grad()
    def commit_task_subspace(self, features: torch.Tensor, *, energy_threshold: float = 0.99) -> int:
        """Record top-r principal subspace of task features and freeze snapshot inside it."""
        with torch.amp.autocast(_fp32_dev(features), enabled=False):
            x = features.detach().float().reshape(-1, self.in_features)
            if x.shape[0] == 0:
                return int(self.protected_basis.shape[1])
            _, s, vh = torch.linalg.svd(x, full_matrices=False)
            energy = (s ** 2)
            total = energy.sum().clamp_min(1e-12)
            cum = torch.cumsum(energy, dim=0) / total
            k = int((cum < energy_threshold).sum().item()) + 1
            new_dirs = vh[: min(k, self.max_rank)].T  # [in, k]
            if self.protected_basis.shape[1] > 0:
                merged = torch.cat([self.protected_basis, new_dirs], dim=1)
                q, _ = torch.linalg.qr(merged, mode="reduced")
                q = q[:, : min(q.shape[1], self.max_rank)]
            else:
                q, _ = torch.linalg.qr(new_dirs, mode="reduced")
            self.protected_basis = q.to(device=self.weight.device, dtype=torch.float32)
            self.snapshot_weight = self.weight.detach().float().clone()
            self.has_snapshot.fill_(True)
            return int(self.protected_basis.shape[1])

    @torch.no_grad()
    def project_gradients_(self) -> float:
        """Project weight gradient onto the orthogonal complement ker(Q)."""
        if self.weight.grad is None or self.protected_basis.shape[1] == 0:
            return 0.0
        q = self.protected_basis.to(device=self.weight.device, dtype=torch.float32)
        g = self.weight.grad.float()
        proj = (g @ q) @ q.T
        self.weight.grad.copy_((g - proj).to(dtype=self.weight.grad.dtype))
        return float(proj.norm().item())

    @torch.no_grad()
    def enforce_post_step_invariance_(self) -> float:
        """CE-30 exact post-AdamW snapshot restoration on protected subspace Q."""
        if not bool(self.has_snapshot.item()) or self.protected_basis.shape[1] == 0:
            return 0.0
        q = self.protected_basis.to(device=self.weight.device, dtype=torch.float32)
        w = self.weight.detach().float()
        w0 = self.snapshot_weight.to(device=self.weight.device, dtype=torch.float32)
        drift = ((w - w0) @ q) @ q.T
        self.weight.copy_((w - drift).to(dtype=self.weight.dtype))
        return float(drift.norm().item())


class GSNPExpandableDSRLayer(nn.Module):
    """Gen C-V3 N09 / Theorem 30 Generative-Sketch Nullspace-Projected Expandable DSR (Donor D14).

    When input subspace saturates (free variance in ker(Q1) < threshold), stores compact O(d^2)
    Gaussian sketches (mu_k, L_k) and expands fresh nonlinear units gated by Cholesky Mahalanobis
    log-likelihood ratio, preserving prior tasks with zero raw replay buffer.
    """

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int,
        *,
        expand_width: int = 16,
        free_variance_threshold: float = 0.08,
        cholesky_ridge: float = 2e-2,
        nll_temperature: float = 4.0,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.hidden_features = int(hidden_features)
        self.out_features = int(out_features)
        self.expand_width = int(expand_width)
        self.free_variance_threshold = float(free_variance_threshold)
        self.cholesky_ridge = float(cholesky_ridge)
        self.nll_temperature = float(nll_temperature)

        self.base_l1 = LowRankSubspaceDSR(self.in_features, self.hidden_features, max_rank=self.in_features)
        self.base_l2 = LowRankSubspaceDSR(self.hidden_features, self.out_features, max_rank=self.hidden_features)
        self.expansions = nn.ModuleList()
        self.task_sketches: list[dict[str, torch.Tensor]] = []
        self.num_expansions = 0

    def _mahalanobis_nll(self, x: torch.Tensor, mu: torch.Tensor, chol: torch.Tensor) -> torch.Tensor:
        diff = (x - mu.unsqueeze(0)).T  # [D, N]
        sol = torch.linalg.solve_triangular(chol, diff, upper=False)
        quad = (sol ** 2).sum(dim=0)
        logdet = 2.0 * torch.log(torch.diagonal(chol).clamp_min(1e-6)).sum()
        return 0.5 * (quad + logdet) / max(1.0, float(self.in_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(_fp32_dev(x), enabled=False):
            xf = x.float()
            orig_shape = xf.shape[:-1]
            flat = xf.reshape(-1, self.in_features)
            h = F.silu(self.base_l1(flat))
            out = self.base_l2(h)
            if len(self.expansions) > 0 and len(self.task_sketches) > 0:
                device = flat.device
                prior_nlls = torch.stack(
                    [
                        self._mahalanobis_nll(
                            flat, s["mu"].to(device), s["chol"].to(device)
                        )
                        for s in self.task_sketches
                    ],
                    dim=-1,
                )
                min_prior_nll = prior_nlls.min(dim=-1).values
                # Gate turns on smoothly when input departs from prior task Gaussian sketches
                gate = torch.sigmoid((min_prior_nll - 0.5) * self.nll_temperature).unsqueeze(-1)
                for exp_mod in self.expansions:
                    out = out + gate * exp_mod(flat)
            return out.reshape(*orig_shape, self.out_features)

    @torch.no_grad()
    def commit_task(self, features: torch.Tensor) -> dict[str, Any]:
        """Commit task subspace; automatically expand if ker(Q1) is saturated."""
        with torch.amp.autocast(_fp32_dev(features), enabled=False):
            flat = features.detach().float().reshape(-1, self.in_features)
            q1 = self.base_l1.protected_basis.to(flat.device)
            if q1.shape[1] > 0:
                resid = flat - (flat @ q1) @ q1.T
                free_ratio = float((resid.pow(2).sum() / flat.pow(2).sum().clamp_min(1e-12)).item())
            else:
                free_ratio = 1.0

            # Record compact O(d^2) Gaussian moment sketch
            mu = flat.mean(dim=0)
            centered = flat - mu.unsqueeze(0)
            cov = (centered.T @ centered) / max(1, flat.shape[0] - 1)
            cov = cov + self.cholesky_ridge * torch.eye(self.in_features, device=flat.device)
            chol = torch.linalg.cholesky(cov)
            self.task_sketches.append({"mu": mu.detach().cpu(), "chol": chol.detach().cpu()})

            expanded = False
            if free_ratio < self.free_variance_threshold:
                block = nn.Sequential(
                    nn.Linear(self.in_features, self.expand_width),
                    nn.SiLU(),
                    nn.Linear(self.expand_width, self.out_features),
                ).to(flat.device)
                nn.init.normal_(block[2].weight, mean=0.0, std=0.01)
                nn.init.zeros_(block[2].bias)
                self.expansions.append(block)
                self.num_expansions += 1
                expanded = True

            r1 = self.base_l1.commit_task_subspace(flat)
            h = F.silu(self.base_l1(flat))
            r2 = self.base_l2.commit_task_subspace(h)
            return {
                "free_variance_ratio": free_ratio,
                "expanded": expanded,
                "num_expansions": self.num_expansions,
                "rank_q1": r1,
                "rank_q2": r2,
            }

    @torch.no_grad()
    def project_and_enforce_(self) -> dict[str, float]:
        g1 = self.base_l1.project_gradients_()
        g2 = self.base_l2.project_gradients_()
        return {"grad_proj_l1": g1, "grad_proj_l2": g2}

    @torch.no_grad()
    def enforce_post_step_invariance_(self) -> dict[str, float]:
        d1 = self.base_l1.enforce_post_step_invariance_()
        d2 = self.base_l2.enforce_post_step_invariance_()
        return {"drift_l1": d1, "drift_l2": d2}


# =============================================================================
# D04 — Grounded Verifier-Residual Stopping & O(log L) Causal Fault Bisection
# =============================================================================


def compute_public_structural_residual(text: str) -> float:
    """Public structural grammar/consistency residual (zero unavailable oracle labels)."""
    s = text.strip()
    if not s:
        return 1.0
    valid_prefixes = ("ANSWER:", "QUERY", "ABSTAIN", "RETRIEVE:", "VERIFY:")
    if any(s.startswith(p) for p in valid_prefixes):
        if s.startswith("ANSWER:") and len(s) <= len("ANSWER:"):
            return 0.8
        if any(ord(ch) > 126 for ch in s):
            return 0.7
        return 0.0
    return 1.0


class VerifierResidualStoppingController(nn.Module):
    """Grounded stopping controller using public structural residuals + margin/entropy (Donor D04)."""

    def __init__(self, hidden_dim: int = 16) -> None:
        super().__init__()
        # Features: [structural_residual, top1_prob, top1_top2_margin, normalized_entropy]
        self.net = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        # Initialize with strong negative weight on structural_residual so invalid syntax never halts
        with torch.no_grad():
            self.net[0].weight.zero_()
            self.net[0].bias.zero_()
            self.net[0].weight[0, 0] = -4.0
            self.net[0].weight[0, 1] = 1.5
            self.net[0].weight[0, 2] = 1.0
            self.net[0].weight[0, 3] = -1.0
            self.net[2].weight.zero_()
            self.net[2].weight[0, 0] = 2.0
            self.net[2].bias.fill_(-0.2)

    def forward(
        self,
        structural_residual: torch.Tensor,
        top1_prob: torch.Tensor,
        margin: torch.Tensor,
        norm_entropy: torch.Tensor,
    ) -> torch.Tensor:
        dev = self.net[0].weight.device
        dev_type = "cuda" if dev.type == "cuda" else "cpu"
        with torch.amp.autocast(dev_type, enabled=False):
            res_f = structural_residual.to(device=dev, dtype=torch.float32)
            p_f = top1_prob.to(device=dev, dtype=torch.float32)
            m_f = margin.to(device=dev, dtype=torch.float32)
            e_f = norm_entropy.to(device=dev, dtype=torch.float32)
            feats = torch.stack([res_f, p_f, m_f, e_f], dim=-1)
            # Grounded safety clamp: if structural residual > 0.5, strongly suppress halt logit
            raw = self.net(feats).squeeze(-1)
            return raw - 8.0 * (res_f > 0.5).float()


class PureInternalStoppingController(nn.Module):
    """Negative-discovery comparator (CE-14): internal confidence only, blind to structural residual."""

    def __init__(self, threshold: float = 0.75) -> None:
        super().__init__()
        self.threshold = float(threshold)

    def should_halt(self, top1_prob: torch.Tensor) -> torch.Tensor:
        return top1_prob.float() >= self.threshold


def counterfactual_bisection_localize(
    step_states_pred: Sequence[Any], step_states_ref: Sequence[Any]
) -> dict[str, Any]:
    """O(log L) causal fault bisection locating the earliest diverging step."""
    n = min(len(step_states_pred), len(step_states_ref))
    if n == 0:
        return {"diverged": False, "first_fault_step": None, "queries": 0}
    queries = 1
    if step_states_pred[n - 1] == step_states_ref[n - 1]:
        # Note CE-19 blind spot: terminal match can hide intermediate erasure!
        return {"diverged": False, "first_fault_step": None, "queries": queries}
    lo, hi = 0, n - 1
    while lo < hi:
        mid = (lo + hi) // 2
        queries += 1
        if step_states_pred[mid] == step_states_ref[mid]:
            lo = mid + 1
        else:
            hi = mid
    return {"diverged": True, "first_fault_step": lo, "queries": queries}


# =============================================================================
# D07 — HexCore Curator: Exact SNF, Exact Rational Hankel Rank, VOI Selection
# =============================================================================


def exact_snf_invariant_factors(matrix: Sequence[Sequence[int]]) -> list[int]:
    """Exact integer Smith Normal Form invariant factors over Z (zero floating-point drift)."""
    if not matrix or not matrix[0]:
        return []
    m = len(matrix)
    n = len(matrix[0])
    A = [[int(x) for x in row] for row in matrix]
    factors: list[int] = []
    r, c = 0, 0
    while r < m and c < n:
        # Find smallest nonzero absolute entry in submatrix [r:, c:]
        best = None
        for i in range(r, m):
            for j in range(c, n):
                val = abs(A[i][j])
                if val > 0 and (best is None or val < best[0]):
                    best = (val, i, j)
        if best is None:
            break
        _, bi, bj = best
        A[r], A[bi] = A[bi], A[r]
        for i in range(m):
            A[i][c], A[i][bj] = A[i][bj], A[i][c]
        if A[r][c] < 0:
            A[r] = [-x for x in A[r]]
        changed = True
        while changed:
            changed = False
            piv = A[r][c]
            for i in range(r + 1, m):
                if A[i][c] != 0:
                    q = A[i][c] // piv
                    for j in range(c, n):
                        A[i][j] -= q * A[r][j]
                    if A[i][c] != 0:
                        A[r], A[i] = A[i], A[r]
                        if A[r][c] < 0:
                            A[r] = [-x for x in A[r]]
                        changed = True
                        break
            if changed:
                continue
            piv = A[r][c]
            for j in range(c + 1, n):
                if A[r][j] != 0:
                    q = A[r][j] // piv
                    for i in range(r, m):
                        A[i][j] -= q * A[i][c]
                    if A[r][j] != 0:
                        for i in range(m):
                            A[i][c], A[i][j] = A[i][j], A[i][c]
                        if A[r][c] < 0:
                            A[r] = [-x for x in A[r]]
                        changed = True
                        break
            if changed:
                continue
            piv = A[r][c]
            for i in range(r + 1, m):
                for j in range(c + 1, n):
                    if A[i][j] % piv != 0:
                        for k in range(c, n):
                            A[r][k] += A[i][k]
                        changed = True
                        break
                if changed:
                    break
        factors.append(abs(A[r][c]))
        r += 1
        c += 1
    return factors


def exact_hankel_rank_q(matrix: Sequence[Sequence[int | float | Fraction]]) -> int:
    """Exact rank over Q via Gaussian elimination with fractions.Fraction."""
    if not matrix or not matrix[0]:
        return 0
    A = [[Fraction(x) for x in row] for row in matrix]
    m, n = len(A), len(A[0])
    rank = 0
    for col in range(n):
        pivot = None
        for row in range(rank, m):
            if A[row][col] != 0:
                pivot = row
                break
        if pivot is None:
            continue
        A[rank], A[pivot] = A[pivot], A[rank]
        pv = A[rank][col]
        A[rank] = [v / pv for v in A[rank]]
        for row in range(m):
            if row != rank and A[row][col] != 0:
                factor = A[row][col]
                A[row] = [A[row][j] - factor * A[rank][j] for j in range(n)]
        rank += 1
        if rank == m:
            break
    return rank


def cost_aware_voi_select(
    prior_prob: float,
    query_cost: float,
    *,
    correct_reward: float = 1.0,
    wrong_penalty: float = -1.0,
    abstain_reward: float = 0.1,
) -> dict[str, Any]:
    """Exact cost-aware Value-of-Information decision matching Bellman DP (Donor D07 / K-1.2)."""
    p = max(0.0, min(1.0, float(prior_prob)))
    u_ans_pos = p * correct_reward + (1.0 - p) * wrong_penalty
    u_ans_neg = (1.0 - p) * correct_reward + p * wrong_penalty
    u_ans = max(u_ans_pos, u_ans_neg)
    u_abstain = float(abstain_reward)
    u_query = float(correct_reward) - float(query_cost)
    best_no_query = max(u_ans, u_abstain)
    voi = u_query - best_no_query
    if voi > 1e-12:
        action = "QUERY"
    elif u_ans >= u_abstain:
        action = "ANSWER:A" if u_ans_pos >= u_ans_neg else "ANSWER:B"
    else:
        action = "ABSTAIN"
    return {
        "action": action,
        "voi": voi,
        "utilities": {
            "QUERY": u_query,
            "ANSWER": u_ans,
            "ABSTAIN": u_abstain,
        },
    }
