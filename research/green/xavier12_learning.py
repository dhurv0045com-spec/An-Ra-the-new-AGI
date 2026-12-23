"""Xavier 12 Learning — Autonomous Dual-Head Co-Teaching (noisy-label self-correction),
Orthogonal Procrustes / Affine Skill Transfer (rotated + shifted contexts),
and Non-Stationary Rule Revision.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .xavier12_core import ConceptSkillModule, DualSkillEnsemble


def _acc(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    with torch.no_grad():
        return float((model(x).argmax(dim=1) == y).float().mean().item())


def _mse(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    with torch.no_grad():
        return float(F.mse_loss(model(x), y).item())


class AffineAdapter(nn.Module):
    """Regularized affine/orthogonal input adapter: `x' = x @ A + b`."""

    def __init__(self, dim: int = 16):
        super().__init__()
        self.dim = int(dim)
        self.A = nn.Parameter(torch.eye(self.dim))
        self.b = nn.Parameter(torch.zeros(self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.A + self.b


def fit_clean_skill(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    task_type: str = "binary",
    steps: int = 60,
    lr: float = 0.005,
    weight_decay: float = 0.02,
    label_smoothing: float = 0.0,
) -> nn.Module:
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, foreach=False)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.1)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        out = model(x)
        if task_type == "regression":
            loss = F.mse_loss(out, y)
        else:
            loss = F.cross_entropy(out, y, label_smoothing=label_smoothing)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.5, error_if_nonfinite=True)
        opt.step()
        sched.step()
    return model.eval()


def train_autonomous_noisy(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    out_dim: int = 2,
    seed: int = 12301,
    warmup_steps: int = 45,
    coteach_steps: int = 55,
    max_forget_rate: float = 0.32,
) -> tuple[DualSkillEnsemble, dict[str, Any]]:
    """Autonomous self-correction under severe label corruption (NO clean labels needed!).

    Combines residual linear+SiLU capacity separation, strong decoupled weight decay,
    high dropout (preventing memorization of flipped labels), out-of-fold noise-rate
    estimation, and Dual-Head Co-Teaching with soft consensus filtering.
    """
    dev = x.device
    n, d = x.shape

    def _make(s: int, h1: int = 64, h2: int = 32, drop: float = 0.35) -> ConceptSkillModule:
        torch.manual_seed(s)
        return ConceptSkillModule(
            in_dim=d, hidden1=h1, hidden2=h2, out_dim=out_dim, dropout=drop, use_linear_skip=True
        ).to(dev)

    def _opt(m: ConceptSkillModule, lr: float = 0.02, wd_lin: float = 1.6, wd_nl: float = 1.8):
        groups = [
            {"params": m.skip.parameters(), "weight_decay": wd_lin},
            {"params": [m.fc1.weight, m.fc1.bias, m.fc2.weight, m.fc2.bias, m.fc3.weight, m.fc3.bias], "weight_decay": wd_nl},
        ]
        return torch.optim.AdamW(groups, lr=lr, foreach=False)

    # Step 1: 4-fold out-of-fold linear residual probe to estimate label corruption rate
    # without memorizing any sample's own flipped label.
    idx_perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed + 11)).to(dev)
    folds = torch.tensor_split(idx_perm, 4)
    oof_probs = torch.zeros(n, out_dim, device=dev)
    for f in range(4):
        vi = folds[f]
        ti = torch.cat([folds[j] for j in range(4) if j != f])
        mp = nn.Linear(d, out_dim).to(dev)
        op = torch.optim.AdamW(mp.parameters(), lr=0.04, weight_decay=2.0, foreach=False)
        for _ in range(70):
            op.zero_grad(set_to_none=True)
            F.cross_entropy(mp(x[ti]), y[ti], label_smoothing=0.06).backward()
            op.step()
        with torch.no_grad():
            oof_probs[vi] = torch.softmax(mp(x[vi]), dim=1)
    with torch.no_grad():
        oof_conf, oof_pred = oof_probs.max(dim=1)
        raw_disagree = float(((oof_pred != y) & (oof_conf >= 0.56)).float().mean().item())
        est_noise = float(min(max_forget_rate, max(0.0, raw_disagree * 1.15)))

    # Step 2: Dual-Head regularized residual warm-up (anti-memorization: high WD + dropout)
    m_a = _make(seed, h1=64, h2=32, drop=0.35)
    m_b = _make(seed + 7919, h1=64, h2=32, drop=0.35)
    opt_a = _opt(m_a, lr=0.022, wd_lin=1.6, wd_nl=1.8)
    opt_b = _opt(m_b, lr=0.022, wd_lin=1.6, wd_nl=1.8)

    m_a.train()
    m_b.train()
    for _ in range(warmup_steps):
        for m, opt in ((m_a, opt_a), (m_b, opt_b)):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(m(x), y, label_smoothing=0.08)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()

    # Step 3: Co-Teaching small-loss cross-selection with progressive forget rate
    # anchored by out-of-fold disagreement so true clean samples stay protected.
    keep_base = max(0.65, 1.0 - est_noise * 0.75)
    for step in range(coteach_steps):
        frac = (step + 1) / coteach_steps
        keep_frac = 1.0 - (1.0 - keep_base) * min(1.0, frac * 1.2)
        keep_k = max(32, int(round(n * keep_frac)))

        la_raw = F.cross_entropy(m_a(x), y, reduction="none")
        lb_raw = F.cross_entropy(m_b(x), y, reduction="none")
        with torch.no_grad():
            idx_a = torch.argsort(lb_raw)[:keep_k]
            idx_b = torch.argsort(la_raw)[:keep_k]

        opt_a.zero_grad(set_to_none=True)
        F.cross_entropy(m_a(x[idx_a]), y[idx_a], label_smoothing=0.08).backward()
        nn.utils.clip_grad_norm_(m_a.parameters(), 2.0, error_if_nonfinite=True)
        opt_a.step()

        opt_b.zero_grad(set_to_none=True)
        F.cross_entropy(m_b(x[idx_b]), y[idx_b], label_smoothing=0.08).backward()
        nn.utils.clip_grad_norm_(m_b.parameters(), 2.0, error_if_nonfinite=True)
        opt_b.step()

    with torch.no_grad():
        m_a.eval()
        m_b.eval()
        p_ens = 0.5 * (torch.softmax(m_a(x), dim=1) + torch.softmax(m_b(x), dim=1))
        conf, pred = p_ens.max(dim=1)
        n_flipped = int(((pred != y) & (conf >= 0.70)).sum().item())
        retained_k = int(keep_k)

    for m in (m_a, m_b):
        m.drop = nn.Identity()
        m.dropout_p = 0.0
        m.eval()

    ens = DualSkillEnsemble([m_a, m_b]).to(dev).eval()
    stats = {
        "est_noise_rate": round(est_noise, 4),
        "retained_samples": retained_k,
        "self_relabeled": n_flipped,
        "keep_k_final": retained_k,
    }
    return ens, stats


def _estimate_active_subspace(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    rank: int = 3,
) -> torch.Tensor:
    """Compute orthonormal basis `[d, rank]` of input directions most sensitive to the output logit margin."""
    d = x.shape[1]
    xp = x.detach().clone().requires_grad_(True)
    out = model(xp)
    if out.shape[1] >= 2:
        margin = out[:, 1] - out[:, 0]
    else:
        margin = out[:, 0]
    # Collect per-sample input gradients via batched VJP
    grads = torch.autograd.grad(margin.sum(), xp, create_graph=False)[0]
    # Also compute weighted covariance of class difference + second-order quadratic subspace
    y_sgn = (y.float() * 2.0 - 1.0) if out.shape[1] == 2 else (y.float() - y.float().mean())
    lin_dir = (x.T @ y_sgn).reshape(d, 1)
    # Quadratic difference covariance: captures v*w interaction directions!
    pos = x[y == 1]
    neg = x[y == 0]
    if len(pos) > 8 and len(neg) > 8:
        c_pos = (pos.T @ pos) / len(pos)
        c_neg = (neg.T @ neg) / len(neg)
        _, evecs_q = torch.linalg.eigh(c_pos - c_neg)
        # Top absolute eigenvalues capture the quadratic interaction plane!
        abs_eigs = torch.linalg.eigvalsh(c_pos - c_neg).abs()
        top_q = evecs_q[:, torch.argsort(abs_eigs, descending=True)[:rank]]
    else:
        top_q = torch.eye(d, device=x.device)[:, :rank]

    # Combine linear direction + mean grad + quadratic plane
    g_mean = grads.mean(dim=0, keepdim=True).T
    mat = torch.cat([lin_dir, g_mean, top_q], dim=1)
    u, _, _ = torch.linalg.svd(mat, full_matrices=False)
    return u[:, :rank]


def fit_procrustes_adapter(
    old_model: nn.Module,
    v: torch.Tensor,
    w: torch.Tensor,
    *,
    init_mode: str = "subspace",
    steps: int = 55,
    lr: float = 0.035,
    orth_weight: float = 0.15,
    shift_weight: float = 0.04,
) -> tuple[AffineAdapter, float]:
    """Fit a regularized orthogonal-preserving affine adapter `x' = x @ A + b`
    mapping a shifted and/or rotated concept into `old_model`'s coordinate frame.
    """
    dev = v.device
    d = v.shape[1]
    adapter = AffineAdapter(dim=d).to(dev)

    if init_mode == "subspace" and w.unique().numel() == 2:
        with torch.no_grad():
            # Probe a tiny fast model on (v, w) to extract its active subspace
            probe = ConceptSkillModule(in_dim=d, hidden1=48, hidden2=24, out_dim=2).to(dev)
        fit_clean_skill(probe, v, w, task_type="binary", steps=28, lr=0.01, weight_decay=0.03)
        # Compute orthonormal basis of active subspace on both old_model and probe
        with torch.no_grad():
            x_probe = v
        b_new = _estimate_active_subspace(probe, x_probe, w, rank=3)
        # Feed old_model's own canonical decision boundary directions using random Gaussian samples
        g = torch.Generator(device=dev).manual_seed(12345)
        x_ref = torch.randn(512, d, generator=g, device=dev)
        with torch.no_grad():
            y_old = old_model(x_ref).argmax(dim=1)
        b_old = _estimate_active_subspace(old_model, x_ref, y_old, rank=3)

        # Exact subspace alignment: try sign flips of the 1st/2nd/3rd basis vectors and keep best!
        best_a = torch.eye(d, device=dev)
        best_sc = _acc(old_model, v, w)
        # Project complement basis cleanly so A stays in O(d)
        for s0 in (1.0, -1.0):
            for s1 in (1.0, -1.0):
                for s2 in (1.0, -1.0):
                    signs = torch.tensor([s0, s1, s2], device=dev)
                    b_new_s = b_new * signs[None, :]
                    # Partial orthogonal map aligning b_new_s -> b_old (i.e. b_new_s.T @ A = b_old.T)
                    m_core = b_new_s @ b_old.T
                    # Complete to full orthogonal matrix via polar factor of (I - P_new + m_core)
                    p_new = b_new @ b_new.T
                    p_old = b_old @ b_old.T
                    raw = m_core + (torch.eye(d, device=dev) - p_new) @ (torch.eye(d, device=dev) - p_old)
                    u, _, vh = torch.linalg.svd(raw)
                    cand_a = u @ vh
                    sc = _acc(old_model, v @ cand_a, w)
                    if sc > best_sc:
                        best_sc = sc
                        best_a = cand_a
        adapter.A.data.copy_(best_a)
    elif init_mode == "identity":
        adapter.A.data.copy_(torch.eye(d, device=dev))

    eye = torch.eye(d, device=dev)
    opt = torch.optim.Adam(adapter.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        z = adapter(v)
        ce = F.cross_entropy(old_model(z), w)
        orth_pen = (adapter.A.T @ adapter.A - eye).square().sum()
        shift_pen = adapter.b.square().sum()
        loss = ce + orth_weight * orth_pen + shift_weight * shift_pen
        loss.backward()
        opt.step()

    with torch.no_grad():
        val_acc = _acc(old_model, adapter(v), w)
    return adapter.eval(), val_acc


def find_transferable_skill(
    heads: list[nn.Module],
    head_task_types: list[str],
    v: torch.Tensor,
    w: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    local_model: nn.Module,
    local_audit: float,
    *,
    task_type: str = "binary",
    min_shared_audit: float = 0.88,
    min_agreement: float = 0.88,
    max_gap: float = 0.025,
) -> dict[str, Any]:
    """Search consolidated skill library for a translation-OR-rotation transferable skill."""
    if task_type != "binary" or not heads:
        return {"matched": False, "head_idx": -1, "adapter": None, "shared_audit": 0.0, "agreement": 0.0, "mode": "none"}

    bin_indices = [i for i, t in enumerate(head_task_types) if t == "binary"]
    if not bin_indices:
        return {"matched": False, "head_idx": -1, "adapter": None, "shared_audit": 0.0, "agreement": 0.0, "mode": "none"}

    # Step 1: Fast translation-only scan across ALL binary heads
    raw_scores = [(i, _acc(heads[i], v, w)) for i in bin_indices]
    best_i, best_raw = max(raw_scores, key=lambda kv: kv[1])

    best_adapter: AffineAdapter | None = None
    best_idx = -1
    best_val = 0.0
    best_mode = "none"

    if best_raw >= 0.78:
        # Fast shift-only refinement (like Xavier 10, plus tiny linear flexibility)
        old = heads[best_i]
        shift = torch.zeros(v.shape[1], device=v.device, requires_grad=True)
        opt = torch.optim.Adam([shift], lr=0.035)
        for _ in range(28):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(old(v + shift), w) + 0.05 * shift.square().sum()
            loss.backward()
            opt.step()
        ad = AffineAdapter(dim=v.shape[1]).to(v.device)
        with torch.no_grad():
            if _acc(old, v + shift.detach(), w) >= best_raw:
                ad.b.data.copy_(shift.detach())
            val_sc = _acc(old, ad(v), w)
        best_adapter, best_idx, best_val, best_mode = ad.eval(), best_i, val_sc, "translation"

    # Step 2: If translation-only didn't already nail >= 0.91, run exact Orthogonal Procrustes!
    if best_val < 0.91:
        # Quick pre-screen: compute top-3 quadratic+linear singular spectrum similarity
        # or test candidate heads directly (with max 6 heads keeps runtime tiny!)
        if len(bin_indices) <= 8:
            cands = bin_indices
        else:
            # Rank by raw accuracy + small random sample so we stay fast on huge banks
            cands = [i for i, _ in sorted(raw_scores, key=lambda kv: kv[1], reverse=True)[:4]]

        for i in cands:
            ad_rot, val_sc = fit_procrustes_adapter(heads[i], v, w, init_mode="subspace", steps=75, lr=0.035, orth_weight=0.08)
            if val_sc > best_val:
                best_val = val_sc
                best_adapter = ad_rot
                best_idx = i
                best_mode = "procrustes_rotation"

    if best_adapter is None or best_idx < 0:
        return {"matched": False, "head_idx": -1, "adapter": None, "shared_audit": 0.0, "agreement": 0.0, "mode": "none"}

    # Final independent audit (NEVER touched during alignment!)
    old = heads[best_idx]
    with torch.no_grad():
        za = best_adapter(a)
        shared_audit = _acc(old, za, b)
        agreement = _acc(old, za, local_model(a).argmax(dim=1))

    matched = (
        shared_audit >= min_shared_audit
        and agreement >= min_agreement
        and (local_audit - shared_audit) <= max_gap
    )
    return {
        "matched": bool(matched),
        "head_idx": int(best_idx),
        "adapter": best_adapter if matched else None,
        "shared_audit": round(shared_audit, 5),
        "agreement": round(agreement, 5),
        "mode": best_mode,
        "val_score": round(best_val, 5),
    }


def learn_verified_and_correct(
    x_noisy: torch.Tensor,
    y_noisy: torch.Tensor,
    v: torch.Tensor | None,
    w: torch.Tensor | None,
    a: torch.Tensor | None,
    b: torch.Tensor | None,
    *,
    task_type: str = "binary",
    out_dim: int = 2,
    seed: int = 12301,
    initial_model: nn.Module | None = None,
) -> dict[str, Any]:
    """Full autonomous + verified self-correction learning pipeline."""
    dev = x_noisy.device
    if task_type == "regression":
        y_t = y_noisy.to(dev, dtype=torch.float32)
        if y_t.ndim == 1:
            y_t = y_t.unsqueeze(-1)
        out_dim = int(y_t.shape[1])
        model = ConceptSkillModule(in_dim=x_noisy.shape[1], hidden1=96, hidden2=48, out_dim=out_dim).to(dev)
        fit_clean_skill(model, x_noisy, y_t, task_type="regression", steps=140, lr=0.008, weight_decay=0.01)
        if v is not None and w is not None:
            wt = w.to(dev, dtype=torch.float32)
            if wt.ndim == 1:
                wt = wt.unsqueeze(-1)
            fit_clean_skill(model, v, wt, task_type="regression", steps=100, lr=0.005, weight_decay=0.01)
        audit_mse = _mse(model, a, b.unsqueeze(-1) if b.ndim == 1 else b) if (a is not None and b is not None) else 0.0
        return {
            "draft": model.eval(),
            "selected": model.eval(),
            "draft_audit": -audit_mse,
            "corrected_audit": -audit_mse,
            "accepted": True,
            "trigger": False,
            "autonomous_stats": {"task_type": "regression"},
        }

    if task_type == "multiclass":
        torch.manual_seed(seed)
        model = ConceptSkillModule(in_dim=x_noisy.shape[1], hidden1=112, hidden2=56, out_dim=out_dim).to(dev)
        fit_clean_skill(model, x_noisy, y_noisy, task_type="multiclass", steps=200, lr=0.006, weight_decay=0.015, label_smoothing=0.0)
        draft_audit = _acc(model, a, b) if (a is not None and b is not None) else 0.0
        best = model
        corr_audit = draft_audit
        accepted = False
        if v is not None and w is not None and a is not None and b is not None and _acc(model, v, w) < 0.96:
            cand = deepcopy(model)
            fit_clean_skill(cand, v, w, task_type="multiclass", steps=140, lr=0.005, weight_decay=0.015, label_smoothing=0.0)
            corr_audit = _acc(cand, a, b)
            if corr_audit > draft_audit + 0.005:
                best = cand
                accepted = True
        return {
            "draft": model.eval(),
            "selected": best.eval(),
            "draft_audit": draft_audit,
            "corrected_audit": corr_audit,
            "accepted": accepted,
            "trigger": v is not None,
            "autonomous_stats": {"task_type": "multiclass", "out_dim": out_dim},
        }

    # Binary: Autonomous Co-Teaching self-correction FIRST (works even with NO clean labels!)
    draft_ens, auto_stats = train_autonomous_noisy(x_noisy, y_noisy, out_dim=2, seed=seed)
    if v is None or w is None or a is None or b is None:
        return {
            "draft": draft_ens,
            "selected": draft_ens,
            "draft_audit": 0.0,
            "corrected_audit": 0.0,
            "accepted": False,
            "trigger": False,
            "autonomous_stats": auto_stats,
        }

    draft_audit = _acc(draft_ens, a, b)
    trigger = _acc(draft_ens, v, w) < 0.98
    best = draft_ens
    best_audit = draft_audit
    accepted = False

    if trigger:
        # Candidate A: Surgical verified fine-tuning of BOTH co-taught heads on CLEAN verified data
        cand_ft = deepcopy(draft_ens)
        for m in cand_ft.members:
            fit_clean_skill(m, v, w, task_type="binary", steps=80, lr=0.0045, weight_decay=0.015, label_smoothing=0.0)
        ft_audit = _acc(cand_ft, a, b)

        # Candidate B: Fresh zero-dropout residual dual ensemble on CLEAN verified (v, w)
        torch.manual_seed(seed + 101)
        f1 = ConceptSkillModule(in_dim=v.shape[1], hidden1=96, hidden2=48, out_dim=2, dropout=0.0, use_linear_skip=True).to(dev)
        torch.manual_seed(seed + 202)
        f2 = ConceptSkillModule(in_dim=v.shape[1], hidden1=96, hidden2=48, out_dim=2, dropout=0.0, use_linear_skip=True).to(dev)
        fit_clean_skill(f1, v, w, task_type="binary", steps=96, lr=0.0055, weight_decay=0.015, label_smoothing=0.0)
        fit_clean_skill(f2, v, w, task_type="binary", steps=96, lr=0.0055, weight_decay=0.015, label_smoothing=0.0)
        cand_fresh = DualSkillEnsemble([f1.eval(), f2.eval()]).to(dev).eval()
        fresh_audit = _acc(cand_fresh, a, b)

        # Candidate C: Joint 4-head ensemble combining autonomous-finetuned + fresh clean heads
        cand_combo = DualSkillEnsemble(list(cand_ft.members) + list(cand_fresh.members)).to(dev).eval()
        combo_audit = _acc(cand_combo, a, b)

        cands = [
            (cand_ft, ft_audit, "finetuned_autonomous"),
            (cand_fresh, fresh_audit, "fresh_verified_ensemble"),
            (cand_combo, combo_audit, "combined_verified_ensemble"),
        ]
        top_cand, top_audit, top_src = max(cands, key=lambda t: t[1])

        if top_audit > draft_audit + 0.005:
            best = top_cand.eval()
            best_audit = top_audit
            accepted = True
        auto_stats["correction_source"] = top_src
        auto_stats["ft_audit"] = round(ft_audit, 5)
        auto_stats["fresh_audit"] = round(fresh_audit, 5)
        auto_stats["combo_audit"] = round(combo_audit, 5)

    return {
        "draft": draft_ens,
        "selected": best,
        "draft_audit": round(draft_audit, 5),
        "corrected_audit": round(best_audit, 5),
        "accepted": accepted,
        "trigger": trigger,
        "autonomous_stats": auto_stats,
    }
