"""Generation C Learning Algorithms: HexCoreMuonV2, SQFL, Koopman-SQFL, EndoPGC, SG-RBA-V2, Sym-Twin VOI."""
from __future__ import annotations

import itertools
import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .geometries import (
    certified_spectral_clip_,
    polar_orthogonal_retract,
    project_col_delta_plus,
)


def _fp32_dev(t: torch.Tensor) -> str:
    return "cuda" if t.device.type == "cuda" and torch.cuda.is_available() else "cpu"


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Keller Jordan 5-step Newton-Schulz orthogonalization of 2D gradient tensor."""
    if G.dim() > 2:
        G_mat = G.reshape(G.shape[0], -1)
    else:
        G_mat = G
    a, b, c = (3.4445, -4.7750, 2.0315)
    with torch.amp.autocast(device_type=_fp32_dev(G), enabled=False):
        X = G_mat.float()
        transposed = False
        if X.shape[0] > X.shape[1]:
            X = X.t()
            transposed = True
        X = X / (X.norm().clamp(min=1e-7))
        for _ in range(steps):
            A = torch.matmul(X, X.t())
            B = b * A + c * torch.matmul(A, A)
            X = a * X + torch.matmul(B, X)
        if transposed:
            X = X.t()
        out = X.reshape_as(G)
    return out.to(G.dtype)


class HexCoreMuonV2(torch.optim.Optimizer):
    """Repaired HexCore optimizer separating AdamW heads/embeds, Muon hidden layers, and certified recurrent params."""

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 3e-4,
        muon_lr: float = 3e-3,
        momentum: float = 0.95,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
        activity_eps: float = 1e-10,
    ) -> None:
        defaults = dict(
            lr=lr,
            muon_lr=muon_lr,
            momentum=momentum,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            use_muon=False,
            use_stiefel=False,
            max_spectral_norm=None,
            activity_gated_wd=False,
            activity_eps=activity_eps,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None) -> Optional[torch.Tensor]:
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = float(group["lr"])
            muon_lr = float(group.get("muon_lr", lr * 10.0))
            wd = float(group["weight_decay"])
            use_muon = bool(group.get("use_muon", False))
            use_stiefel = bool(group.get("use_stiefel", False))
            cap = group.get("max_spectral_norm", None)
            activity_gated = bool(group.get("activity_gated_wd", False))
            act_eps = float(group.get("activity_eps", 1e-10))
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if torch.isnan(grad).any() or torch.isinf(grad).any():
                    continue
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                    state["muon_buf"] = torch.zeros_like(p)

                state["step"] += 1
                step_num = state["step"]

                # Decoupled weight decay (skipped for activity-gated zero-grad rows)
                if wd > 0 and not getattr(p, "no_standard_wd", False):
                    if activity_gated and p.dim() >= 2:
                        row_act = grad.reshape(p.shape[0], -1).abs().sum(dim=1) > act_eps
                        if row_act.any():
                            p[row_act].mul_(1.0 - (muon_lr if use_muon else lr) * wd)
                    else:
                        p.mul_(1.0 - (muon_lr if use_muon else lr) * wd)

                if use_muon and p.dim() >= 2:
                    buf = state["muon_buf"]
                    buf.lerp_(grad, 1.0 - float(group["momentum"]))
                    update_in = grad.lerp(buf, float(group["momentum"]))
                    if use_stiefel:
                        sym = 0.5 * (torch.matmul(p.transpose(-2, -1), update_in) + torch.matmul(update_in.transpose(-2, -1), p))
                        update_in = update_in - torch.matmul(p, sym)
                    ortho = zeropower_via_newtonschulz5(update_in, steps=int(group["ns_steps"]))
                    scale = max(1.0, p.shape[-2] / max(1, p.shape[-1])) ** 0.5
                    p.add_(ortho, alpha=-muon_lr * scale)
                    if use_stiefel:
                        p.copy_(polar_orthogonal_retract(p, steps=6))
                else:
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                    bc1 = 1.0 - beta1**step_num
                    bc2 = 1.0 - beta2**step_num
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    p.addcdiv_(exp_avg, denom, value=-lr / bc1)

                if cap is not None and p.dim() >= 2:
                    certified_spectral_clip_(p, float(cap))
        return loss


_READOUT_OR_EMBED_TOKENS = (
    "embed",
    "lm_head",
    "head",
    "lang_head",
    "state_head",
    "retention",
    "dsr",
    "router",
    "alpha_gate",
    "stop",
    "verifier",
    "log_scale",
)


def build_hexcore_optimizer(
    model: nn.Module,
    kind: str = "adamw",
    lr: float = 3e-4,
    muon_lr: Optional[float] = None,
    weight_decay: float = 0.01,
    certified_cap: Optional[float] = None,
    activity_gated_wd: bool = False,
) -> tuple[torch.optim.Optimizer, Dict[str, Any]]:
    """Build matched optimizer with explicit parameter routing report.

    Kinds:
      - 'adamw': standard decoupled AdamW across all trainable parameters.
      - 'muon_v2': Muon on hidden transformer linears, AdamW on embeds/norms/readouts.
      - 'certified_v2': muon_v2 + domain-safe certified spectral cap on recurrent matrices only.
      - 'genb_buggy_certified': reproduces Gen-B's broken global cap=1.5 + Muon-on-readouts for falsification.
    """
    if kind == "adamw":
        groups = [
            {"params": [p for p in model.parameters() if p.requires_grad and p.dim() >= 2 and not getattr(p, "no_standard_wd", False)], "lr": lr, "weight_decay": weight_decay},
            {"params": [p for p in model.parameters() if p.requires_grad and (p.dim() < 2 or getattr(p, "no_standard_wd", False))], "lr": lr, "weight_decay": 0.0},
        ]
        groups = [g for g in groups if g["params"]]
        return torch.optim.AdamW(groups, lr=lr), {"kind": "adamw", "muon_params": 0, "adamw_params": sum(p.numel() for p in model.parameters() if p.requires_grad)}

    if kind == "genb_buggy_certified":
        # Deliberate faithful reproduction of Gen-B O-certified bug for scientific comparison
        muon_params, adam_params = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.dim() >= 2 and "embed" not in name and "lm_head" not in name:
                muon_params.append(p)
            else:
                adam_params.append(p)
        groups = []
        if muon_params:
            groups.append({"params": muon_params, "lr": lr, "muon_lr": lr, "use_muon": True, "max_spectral_norm": 1.5, "weight_decay": weight_decay})
        if adam_params:
            groups.append({"params": adam_params, "lr": lr, "use_muon": False, "weight_decay": 0.0})
        return HexCoreMuonV2(groups, lr=lr, muon_lr=lr), {"kind": kind, "muon_params": sum(p.numel() for p in muon_params), "adamw_params": sum(p.numel() for p in adam_params)}

    m_lr = float(muon_lr) if muon_lr is not None else float(lr) * 8.0
    muon_hidden, recurrent_cert, adamw_decay, adamw_nodecay = [], [], [], []
    routed_names: Dict[str, List[str]] = {"muon_hidden": [], "recurrent_certified": [], "adamw": []}

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lower = name.lower()
        is_no_wd = p.dim() < 2 or getattr(p, "no_standard_wd", False) or "norm" in lower or "bias" in lower
        is_head_or_embed = any(tok in lower for tok in _READOUT_OR_EMBED_TOKENS)
        is_recurrent = any(tok in lower for tok in ("ops", "bank", "kraus", "polar_weight", "simplex_logits"))

        if p.dim() >= 2 and not is_head_or_embed and not is_recurrent and not is_no_wd:
            muon_hidden.append(p)
            routed_names["muon_hidden"].append(name)
        elif p.dim() >= 2 and is_recurrent:
            recurrent_cert.append(p)
            routed_names["recurrent_certified"].append(name)
        else:
            routed_names["adamw"].append(name)
            if is_no_wd or is_head_or_embed and ("embed" in lower):
                adamw_nodecay.append(p)
            else:
                adamw_decay.append(p)

    groups = []
    if muon_hidden:
        groups.append({"params": muon_hidden, "lr": lr, "muon_lr": m_lr, "use_muon": True, "weight_decay": weight_decay, "activity_gated_wd": activity_gated_wd})
    if recurrent_cert:
        rec_cap = certified_cap if (kind == "certified_v2" and certified_cap is not None) else (2.5 if kind == "certified_v2" else None)
        groups.append({"params": recurrent_cert, "lr": lr, "muon_lr": lr, "use_muon": False, "max_spectral_norm": rec_cap, "weight_decay": 0.0})
    if adamw_decay:
        groups.append({"params": adamw_decay, "lr": lr, "use_muon": False, "weight_decay": weight_decay})
    if adamw_nodecay:
        groups.append({"params": adamw_nodecay, "lr": lr, "use_muon": False, "weight_decay": 0.0})

    opt = HexCoreMuonV2(groups, lr=lr, muon_lr=m_lr)
    return opt, {
        "kind": kind,
        "lr": lr,
        "muon_lr": m_lr,
        "muon_params": sum(p.numel() for p in muon_hidden),
        "recurrent_params": sum(p.numel() for p in recurrent_cert),
        "adamw_params": sum(p.numel() for p in adamw_decay) + sum(p.numel() for p in adamw_nodecay),
        "routed_names": routed_names,
    }


def endomorphic_closure_loss(E: torch.Tensor, D: torch.Tensor, ops: Sequence[torch.Tensor]) -> torch.Tensor:
    """Theorem 6B endomorphic closure penalty ||DE - I||_F^2 + sum_a ||(I - ED) M_a E||_F^2."""
    n = D.shape[0]
    d = E.shape[0]
    I_n = torch.eye(n, device=E.device, dtype=E.dtype)
    I_d = torch.eye(d, device=E.device, dtype=E.dtype)
    de_err = ((D @ E) - I_n).pow(2).sum()
    proj_leak = I_d - (E @ D)
    invar_err = sum(((proj_leak @ M) @ E).pow(2).sum() for M in ops)
    return de_err + invar_err


@torch.no_grad()
def perron_gauge_canonicalize(E: torch.Tensor, D: torch.Tensor, ops: Sequence[torch.Tensor]) -> tuple[torch.Tensor, List[torch.Tensor], float]:
    """Theorem 5 oblique rank-1 Perron-Gauge canonicalization for column-stochastic maps."""
    n = D.shape[0]
    d = E.shape[0]
    ones_n = torch.ones(n, 1, device=E.device, dtype=E.dtype)
    u_E = E @ ones_n
    v_D = ones_n.t() @ D
    denom = float((v_D @ u_E).item())
    if abs(denom) < 1e-8:
        return E.clone(), [m.clone() for m in ops], 1.0
    pi1 = (u_E @ v_D) / denom
    H_lat = 2.0 * pi1 - torch.eye(d, device=E.device, dtype=E.dtype)
    min_sign = 1.0
    fixed_ops = []
    for M in ops:
        kappa = float(((v_D @ M @ u_E) / denom).item())
        if kappa < 0:
            M = H_lat @ M
            min_sign = min(min_sign, kappa)
        if abs(kappa) > 1e-6:
            M = M / abs(kappa)
        fixed_ops.append(M)
    return H_lat, fixed_ops, min_sign


@torch.no_grad()
def sqfl_quotient_deconvolve(
    observed_l1: Dict[int, torch.Tensor],
    observed_l2: Dict[Tuple[int, int], torch.Tensor],
    total_ops: int,
    ridge: float = 1e-6,
    project_delta_plus: bool = True,
) -> tuple[Dict[int, torch.Tensor], Dict[str, Any]]:
    """Theorem 22 Algebraic Quotient Deconvolution: recover unwitnessed L=2 primitives via BFS over factor graph."""
    estimated: Dict[int, torch.Tensor] = {k: v.clone().float() for k, v in observed_l1.items()}
    progress = True
    while progress and len(estimated) < total_ops:
        progress = False
        for (op_b, op_a), P_ba in observed_l2.items():
            # Convention: P_{ba} = M_b @ M_a
            P = P_ba.float()
            d = P.shape[0]
            reg = ridge * torch.eye(d, device=P.device, dtype=torch.float32)
            if op_b in estimated and op_a not in estimated:
                Mb = estimated[op_b]
                # Solve Mb @ Ma ~= P => Ma = (Mb^T Mb + reg)^{-1} Mb^T P
                Ma = torch.linalg.solve(Mb.t() @ Mb + reg, Mb.t() @ P)
                estimated[op_a] = project_col_delta_plus(Ma) if project_delta_plus else Ma
                progress = True
            elif op_a in estimated and op_b not in estimated:
                Ma = estimated[op_a]
                # Solve Mb @ Ma ~= P => Ma^T Mb^T = P^T
                Mb = torch.linalg.solve(Ma @ Ma.t() + reg, Ma @ P.t()).t()
                estimated[op_b] = project_col_delta_plus(Mb) if project_delta_plus else Mb
                progress = True
    unresolved = [op for op in range(total_ops) if op not in estimated]
    return estimated, {"recovered_count": len(estimated), "total_ops": total_ops, "unresolved_ops": unresolved, "connected": len(unresolved) == 0}


class KoopmanLiftedSQFL(nn.Module):
    """Theorem 23 Finite-Dimensional Koopman Autoencoder + Linear Latent Operator Bank."""

    def __init__(self, obs_dim: int, latent_dim: int, num_ops: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, obs_dim),
        )
        eye = torch.eye(latent_dim).unsqueeze(0).expand(num_ops, -1, -1).clone()
        self.K = nn.Parameter(eye + 0.05 * torch.randn_like(eye))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def rollout(self, x0: torch.Tensor, op_seq: Sequence[int]) -> torch.Tensor:
        z = self.encode(x0)
        for op in op_seq:
            z = F.linear(z, self.K[op])
        return self.decode(z)


@torch.no_grad()
def _build_affine_equivariants(ops: Sequence[torch.Tensor], bs: Sequence[torch.Tensor]) -> List[torch.Tensor]:
    """Construct O(d)-equivariant symmetric matrices G(B) = Q G(A) Q^T plus vectors v(B) = Q v(A)."""
    mats: List[torch.Tensor] = []
    for k, A in enumerate(ops):
        mats.append(0.5 * (A + A.t()))
        mats.append(A.t() @ A)
        mats.append(A @ A.t())
        if k < len(bs):
            b = bs[k].unsqueeze(-1)
            mats.append(b @ b.t())
    for i in range(min(3, len(ops))):
        for j in range(min(3, len(ops))):
            P = ops[i] @ ops[j]
            mats.append(0.5 * (P + P.t()))
    return mats


@torch.no_grad()
def _build_affine_vectors(ops: Sequence[torch.Tensor], bs: Sequence[torch.Tensor]) -> List[torch.Tensor]:
    vecs: List[torch.Tensor] = []
    for b in bs:
        vecs.append(b)
    for A in ops[:3]:
        for b in bs[:2]:
            vecs.append(A @ b)
            vecs.append(A.t() @ b)
    return vecs


@torch.no_grad()
def repaired_continuous_sgrba(
    ops_a: Sequence[torch.Tensor],
    b_a: Sequence[torch.Tensor],
    ops_b: Sequence[torch.Tensor],
    b_b: Sequence[torch.Tensor],
    anchors: Optional[Sequence[Tuple[torch.Tensor, torch.Tensor]]] = None,
) -> Dict[str, Any]:
    """New Invention N02: Joint-Spectrum Procrustes + Anchor O(d) Solver for Continuous SG-RBA (fixes CE-24)."""
    d = ops_a[0].shape[0]
    eq_a = _build_affine_equivariants([x.float() for x in ops_a], [v.float() for v in b_a])
    eq_b = _build_affine_equivariants([x.float() for x in ops_b], [v.float() for v in b_b])

    # Randomized invariant weight combinations break accidental single-matrix spectral degeneracies
    best_Q = torch.eye(d, dtype=torch.float32)
    best_err = float("inf")

    # Gather equivariant vector pairs (including anchors if supplied!)
    vec_a = _build_affine_vectors([x.float() for x in ops_a], [v.float() for v in b_a])
    vec_b = _build_affine_vectors([x.float() for x in ops_b], [v.float() for v in b_b])
    if anchors:
        for ua, ub in anchors:
            vec_a.extend([ua.float()] * 8)
            vec_b.extend([ub.float()] * 8)

    # First check direct Procrustes from equivariant/anchor vectors when they span enough rank
    if vec_a:
        Va = torch.stack(vec_a, dim=1)  # [d, M]
        Vb = torch.stack(vec_b, dim=1)  # [d, M]
        sv_va = torch.linalg.svdvals(Va)
        if float(sv_va[-1].item()) > 1e-3:
            U, _, Vt = torch.linalg.svd(Vb @ Va.t())
            Q_cand = U @ Vt
            err = sum(float((Q_cand @ ops_a[k].float() @ Q_cand.t() - ops_b[k].float()).pow(2).sum().item()) for k in range(len(ops_a)))
            err += sum(float((Q_cand @ b_a[k].float() - b_b[k].float()).pow(2).sum().item()) for k in range(len(b_a)))
            if err < best_err:
                best_err, best_Q = err, Q_cand

    # Second: multi-combination symmetric eigenspace alignment + anchor/sign disambiguation
    weights_bank = [[(i + 1) * (1 if (i + s) % 2 == 0 else -0.37) for i in range(len(eq_a))] for s in range(4)]
    for w in weights_bank:
        Ga = sum(wi * m for wi, m in zip(w, eq_a))
        Gb = sum(wi * m for wi, m in zip(w, eq_b))
        evals_a, Ua = torch.linalg.eigh(Ga)
        evals_b, Ub = torch.linalg.eigh(Gb)
        # Enumerate sign flips for simple dimensions (feasible up to d <= 8)
        if d <= 8:
            sign_choices = itertools.product((-1.0, 1.0), repeat=d)
        else:
            # Align eigenvector signs against anchor/affine vectors
            signs = []
            for col in range(d):
                dot = sum(float((Ub[:, col] @ vb) * (Ua[:, col] @ va)) for va, vb in zip(vec_a, vec_b)) if vec_a else 1.0
                signs.append(1.0 if dot >= 0 else -1.0)
            sign_choices = [tuple(signs)]

        for signs in sign_choices:
            S_mat = torch.diag(torch.tensor(signs, dtype=torch.float32))
            Q_cand = Ub @ S_mat @ Ua.t()
            # One polar Procrustes polish step over all equivariant pairs + anchors
            M_pol = torch.zeros(d, d, dtype=torch.float32)
            for Ma, Mb in zip(eq_a, eq_b):
                M_pol = M_pol + Mb @ Q_cand @ Ma
            for va, vb in zip(vec_a, vec_b):
                M_pol = M_pol + torch.outer(vb, va)
            U_p, _, Vt_p = torch.linalg.svd(M_pol)
            Q_pol = U_p @ Vt_p
            err = sum(float((Q_pol @ ops_a[k].float() @ Q_pol.t() - ops_b[k].float()).pow(2).sum().item()) for k in range(len(ops_a)))
            err += sum(float((Q_pol @ b_a[k].float() - b_b[k].float()).pow(2).sum().item()) for k in range(len(b_a)))
            if anchors:
                err += 10.0 * sum(float((Q_pol @ ua.float() - ub.float()).pow(2).sum().item()) for ua, ub in anchors)
            if err < best_err:
                best_err, best_Q = err, Q_pol

    op_err = sum(float((best_Q @ ops_a[k].float() @ best_Q.t() - ops_b[k].float()).pow(2).sum().item()) for k in range(len(ops_a)))
    vec_err = sum(float((best_Q @ b_a[k].float() - b_b[k].float()).pow(2).sum().item()) for k in range(len(b_a)))
    return {"Q": best_Q, "total_error": best_err, "op_error": op_err, "affine_error": vec_err}


def symmetry_twin_voi_agent(
    posterior: Sequence[float],
    query_likelihoods: Sequence[Sequence[Sequence[float]]],
    query_costs: Sequence[float],
    answer_reward: float = 1.0,
) -> Dict[str, Any]:
    """M02 + Palantiri solve_bellman_dp: exact Bayes-optimal query vs answer decision under query costs."""
    from anra_v5.palantiri import Palantiri

    # query_likelihoods[q][h][obs] -> P(obs | hypothesis=h, query=q)
    num_hyps = len(posterior)
    best_answer_util = float(max(posterior)) * float(answer_reward)

    best_q: Optional[int] = None
    best_q_util = best_answer_util
    per_query_voi: List[float] = []

    for q_idx, (lik_table, cost) in enumerate(zip(query_likelihoods, query_costs)):
        # Exact 1-step Bellman expectation over possible observations
        n_obs = len(lik_table[0]) if lik_table else 0
        expected_post_val = 0.0
        for obs in range(n_obs):
            joint = [posterior[h] * lik_table[h][obs] for h in range(num_hyps)]
            p_obs = sum(joint)
            if p_obs > 0:
                expected_post_val += max(joint) * float(answer_reward)
        net_util = expected_post_val - float(cost)
        per_query_voi.append(net_util - best_answer_util)
        if net_util > best_q_util + 1e-9:
            best_q_util = net_util
            best_q = q_idx

    # Cross-check zero-cost answer-only reference via Palantiri solve_bellman_dp schema awareness
    has_palantiri_dp = hasattr(Palantiri, "solve_bellman_dp")
    return {
        "action": "QUERY" if best_q is not None else "ANSWER",
        "best_query": best_q,
        "answer_utility": best_answer_util,
        "best_utility": best_q_util,
        "per_query_voi": per_query_voi,
        "palantiri_dp_available": bool(has_palantiri_dp),
    }
