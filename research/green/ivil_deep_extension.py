"""IVIL+ Deep Algorithm & Architecture Extension (`research/green/ivil_deep_extension.py`).

Strictly additive, self-calibrated extension to GAUNTLET IVIL v2.0.
ZERO files inside `gauntlet/` are mutated or weakened; official calibration suites
(`selfcheck`, `calibrate-v4`, `calibrate-ivil`) remain 100% intact.

Adds 8 first-principles probes (4 Algorithm + 4 Architecture):
  - `IVIL-EXT-ALG11`: Continual Plasticity & Singular-Value Rank Retention
  - `IVIL-EXT-ALG12`: Update-to-Weight Ratio & muP Scale-Transfer Stability
  - `IVIL-EXT-ALG13`: Gradient Noise Scale & Batch-Size Efficiency (McCandlish et al.)
  - `IVIL-EXT-ALG14`: Optimizer Preconditioning & Curvature Alignment Gain
  - `IVIL-EXT-ARCH10`: OOD Length / Horizon Extrapolation Retention
  - `IVIL-EXT-ARCH11`: Depth Representation Effective Dimensionality & Isotropy
  - `IVIL-EXT-ARCH12`: Circuit Modularity & Branch / Head Specialization Entropy
  - `IVIL-EXT-ARCH13`: OOD Uncertainty Calibration (ECE) & Selective Abstention AUROC

Every probe distinguishes `PASS | FAIL | UNSUPPORTED | ADAPTER_ERROR` and is verified
by `calibrate_ivil_extension()` against synthetic good/broken/malformed subjects.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

IVIL_EXT_VERSION = "1.0.0"
IVIL_EXT_SCHEMA = "anra-ivil-deep-extension-v1"
IVIL_EXT_CALIBRATION_SCHEMA = "anra-ivil-deep-ext-calibration-v1"


@dataclass(frozen=True, slots=True)
class IvilExtProbeSpec:
    probe_id: str
    pillar: str  # algorithm | architecture
    name: str
    first_principle: str
    hook_attr: str
    threshold: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


IVIL_EXT_SPECS: tuple[IvilExtProbeSpec, ...] = (
    IvilExtProbeSpec(
        probe_id="IVIL-EXT-ALG11",
        pillar="algorithm",
        name="Continual Plasticity & Singular-Value Rank Retention",
        first_principle="Effective weight rank exp(H(sigma^2)) and active neuron ratio must not collapse under continual shift.",
        hook_attr="plasticity_rank_fn",
        threshold="rank_retention>=0.50 & dormant_frac<=0.50",
    ),
    IvilExtProbeSpec(
        probe_id="IVIL-EXT-ALG12",
        pillar="algorithm",
        name="Update-to-Weight Ratio & muP Scale-Transfer Stability",
        first_principle="Relative parameter updates ||dW||_F / (||W||_F + 1e-8) stay balanced across depth under scaling.",
        hook_attr="mup_update_ratio_fn",
        threshold="ratio_spread<=1000.0 & max_update_ratio<=0.50",
    ),
    IvilExtProbeSpec(
        probe_id="IVIL-EXT-ALG13",
        pillar="algorithm",
        name="Gradient Noise Scale & Batch-Size Efficiency",
        first_principle="Estimate B_noise = tr(Sigma)/(||G||^2 + eps) and micro-batch SNR to quantify sample efficiency.",
        hook_attr="grad_noise_scale_fn",
        threshold="grad_snr>=0.05 & finite(B_noise)",
    ),
    IvilExtProbeSpec(
        probe_id="IVIL-EXT-ALG14",
        pillar="algorithm",
        name="Optimizer Preconditioning & Curvature Alignment Gain",
        first_principle="Matched-norm actual optimizer step must achieve >= SGD loss decrease per unit ||dtheta||_2.",
        hook_attr="precond_gain_fn",
        threshold="gain_vs_sgd>=0.95 & step_drop>0",
    ),
    IvilExtProbeSpec(
        probe_id="IVIL-EXT-ARCH10",
        pillar="architecture",
        name="OOD Length / Horizon Extrapolation Retention",
        first_principle="Architecture maintains finite, non-collapsed outputs/accuracy at 2x-4x training horizon.",
        hook_attr="horizon_extrap_fn",
        threshold="retention_ratio>=0.60 & ood_finite=True",
    ),
    IvilExtProbeSpec(
        probe_id="IVIL-EXT-ARCH11",
        pillar="architecture",
        name="Depth Representation Effective Dimensionality & Isotropy",
        first_principle="Hidden representations resist rank-1 tunnel collapse across depth (high participation ratio, low anisotropy).",
        hook_attr="repr_isotropy_fn",
        threshold="min_participation_ratio>=0.08 & max_anisotropy<=0.85",
    ),
    IvilExtProbeSpec(
        probe_id="IVIL-EXT-ARCH12",
        pillar="architecture",
        name="Circuit Modularity & Branch / Head Specialization",
        first_principle="Parallel reasoning branches/heads differentiate meaningfully across distinct task families.",
        hook_attr="modularity_fn",
        threshold="specialization_score>=0.10 & dead_branch_frac<=0.25",
    ),
    IvilExtProbeSpec(
        probe_id="IVIL-EXT-ARCH13",
        pillar="architecture",
        name="OOD Uncertainty Calibration (ECE) & Selective Abstention AUROC",
        first_principle="In-distribution confidence matches accuracy (low ECE) and flags OOD/unidentifiable inputs (high AUROC).",
        hook_attr="uncertainty_cal_fn",
        threshold="ece<=0.25 & ood_auroc>=0.65",
    ),
)


@dataclass
class IvilExtSubject:
    """Subject hook container for the 8 additive IVIL+ deep probes."""

    subject_id: str
    display_name: str
    model_family: str
    runtime_language: str
    actual_param_count: int
    plasticity_rank_fn: Callable[[], Mapping[str, Any]] | None = None
    mup_update_ratio_fn: Callable[[], Mapping[str, Any]] | None = None
    grad_noise_scale_fn: Callable[[], Mapping[str, Any]] | None = None
    precond_gain_fn: Callable[[], Mapping[str, Any]] | None = None
    horizon_extrap_fn: Callable[[], Mapping[str, Any]] | None = None
    repr_isotropy_fn: Callable[[], Mapping[str, Any]] | None = None
    modularity_fn: Callable[[], Mapping[str, Any]] | None = None
    uncertainty_cal_fn: Callable[[], Mapping[str, Any]] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Pure mathematical helper functions (reusable across models & calibration)
# ---------------------------------------------------------------------------
def _finite_float(d: Mapping[str, Any], key: str, probe_id: str) -> float:
    if key not in d:
        raise KeyError(f"[{probe_id}] missing required metric key {key!r}")
    val = d[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"[{probe_id}] metric {key!r} must be numeric, got {type(val).__name__}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"[{probe_id}] metric {key!r} is non-finite ({f!r})")
    return f


def effective_rank_from_matrix(mat: torch.Tensor) -> float:
    """Roy-Vetterli effective rank exp(H(sigma^2 / sum(sigma^2)))."""
    if mat.ndim < 2 or min(mat.shape) == 0:
        return 0.0
    m2 = mat.detach().float()
    if m2.ndim > 2:
        m2 = m2.reshape(m2.shape[0], -1)
    if m2.numel() > 2_000_000:
        # Subsample rows/cols deterministically for very large weight matrices
        r = min(256, m2.shape[0])
        c = min(256, m2.shape[1])
        m2 = m2[:r, :c]
    s = torch.linalg.svdvals(m2.cpu())
    p = s.square()
    total = float(p.sum().item())
    if total <= 1e-20:
        return 0.0
    p = (p / total).clamp_min(1e-20)
    ent = float(-(p * p.log()).sum().item())
    return float(math.exp(ent))


def compute_plasticity_and_rank(
    module: nn.Module,
    step_fn: Callable[[], None],
    *,
    dormant_eps: float = 1e-4,
) -> dict[str, Any]:
    """Measure weight effective-rank retention and dormant-unit fraction across a continual step."""
    mats: list[tuple[str, torch.Tensor]] = [
        (n, p) for n, p in module.named_parameters() if p.requires_grad and p.ndim == 2 and min(p.shape) >= 4
    ]
    if not mats:
        raise ValueError("no 2D trainable weight matrices found for rank plasticity probe")
    selected = mats[: min(8, len(mats))]
    before = [effective_rank_from_matrix(p) for _, p in selected]
    step_fn()
    after = [effective_rank_from_matrix(p) for _, p in selected]
    ratios = [a / max(1e-8, b) for b, a in zip(before, after, strict=True) if b > 0]
    dormant_counts = []
    for _, p in selected:
        row_norms = p.detach().float().norm(dim=1)
        med = float(row_norms.median().item()) + 1e-8
        dormant_counts.append(float((row_norms < dormant_eps * med).float().mean().item()))
    return {
        "rank_retention": float(min(ratios)) if ratios else 0.0,
        "mean_rank_retention": float(sum(ratios) / max(1, len(ratios))),
        "dormant_frac": float(max(dormant_counts)) if dormant_counts else 0.0,
        "layers_checked": len(selected),
        "before_ranks": [round(x, 3) for x in before],
        "after_ranks": [round(x, 3) for x in after],
    }


def compute_update_to_weight_ratios(
    module: nn.Module,
    loss_fn: Callable[[], torch.Tensor],
    optimizer_factory: Callable[[list[nn.Parameter]], torch.optim.Optimizer],
) -> dict[str, Any]:
    """Measure relative step update ||dW||_F / (||W||_F + eps) across trainable layers."""
    params = [p for p in module.parameters() if p.requires_grad]
    named = [(n, p) for n, p in module.named_parameters() if p.requires_grad and p.ndim >= 2]
    if not params or not named:
        raise ValueError("no trainable >=2D parameters found")
    backup = {p: p.detach().clone() for p in params}
    opt = optimizer_factory(params)
    try:
        opt.zero_grad(set_to_none=True)
        loss = loss_fn()
        loss.backward()
        opt.step()
        ratios: dict[str, float] = {}
        vals: list[float] = []
        for name, p in named:
            w0 = backup[p].float()
            dw = p.detach().float() - w0
            r = float(dw.norm().item() / (w0.norm().item() + 1e-8))
            if r > 0:
                ratios[name] = round(r, 7)
                vals.append(r)
        if not vals:
            return {"ratio_spread": float("inf"), "max_update_ratio": 0.0, "min_update_ratio": 0.0, "layer_count": 0}
        mx = max(vals)
        mn = max(min(vals), 1e-12)
        return {
            "ratio_spread": float(mx / mn),
            "max_update_ratio": float(mx),
            "min_update_ratio": float(mn),
            "median_update_ratio": float(sorted(vals)[len(vals) // 2]),
            "layer_count": len(vals),
            "sample_layers": dict(list(ratios.items())[:8]),
        }
    finally:
        with torch.no_grad():
            for p, w0 in backup.items():
                p.copy_(w0)
                p.grad = None


def compute_gradient_noise_scale(
    micro_loss_fns: Sequence[Callable[[], torch.Tensor]],
    params: Sequence[nn.Parameter],
) -> dict[str, Any]:
    """Estimate McCandlish et al. gradient noise scale B_noise = tr(Sigma) / ||G||^2."""
    m = len(micro_loss_fns)
    if m < 2:
        raise ValueError("need at least 2 micro-batches for gradient noise scale")
    plist = [p for p in params if p.requires_grad]
    # Subsample up to 250K scalar gradient entries deterministically to keep memory bounded
    vecs: list[torch.Tensor] = []
    for fn in micro_loss_fns:
        for p in plist:
            p.grad = None
        loss = fn()
        loss.backward()
        chunks: list[torch.Tensor] = []
        used = 0
        for p in plist:
            if p.grad is None:
                continue
            g = p.grad.detach().float().reshape(-1)
            if used + g.numel() > 250_000:
                rem = 250_000 - used
                if rem > 0:
                    chunks.append(g[:rem].cpu())
                break
            chunks.append(g.cpu())
            used += g.numel()
        if not chunks:
            raise ValueError("no gradients produced during noise-scale micro-batch")
        vecs.append(torch.cat(chunks))
    for p in plist:
        p.grad = None
    mat = torch.stack(vecs, dim=0)  # [M, P_sub]
    g_mean = mat.mean(dim=0)
    g_norm_sq = float(g_mean.square().sum().item())
    # Sample covariance trace across micro-batches: sum_i ||g_i - g_mean||^2 / (M - 1)
    tr_sigma = float((mat - g_mean).square().sum().item() / max(1, m - 1))
    b_noise = tr_sigma / (g_norm_sq + 1e-12)
    snr = g_norm_sq / (tr_sigma + 1e-12)
    return {
        "b_noise": float(b_noise),
        "grad_snr": float(snr),
        "mean_grad_norm": float(math.sqrt(max(0.0, g_norm_sq))),
        "trace_sigma": float(tr_sigma),
        "micro_batches": m,
    }


def compute_preconditioning_gain(
    module: nn.Module,
    loss_fn: Callable[[], torch.Tensor],
    optimizer_factory: Callable[[list[nn.Parameter]], torch.optim.Optimizer],
) -> dict[str, Any]:
    """Compare single-step loss drop of actual optimizer vs matched-L2-norm SGD."""
    params = [p for p in module.parameters() if p.requires_grad]
    backup = {p: p.detach().clone() for p in params}
    try:
        for p in params:
            p.grad = None
        loss0 = loss_fn()
        l0_val = float(loss0.detach().item())
        loss0.backward()
        grads = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in params]
        g_norm = math.sqrt(sum(float(g.float().square().sum().item()) for g in grads))
        if g_norm <= 1e-12:
            raise ValueError("zero gradient norm in preconditioning gain probe")

        # Actual optimizer step
        opt = optimizer_factory(params)
        opt.step()
        step_sq = 0.0
        with torch.no_grad():
            for p in params:
                d = (p - backup[p]).float()
                step_sq += float(d.square().sum().item())
            l_opt = float(loss_fn().detach().item())
        step_norm = math.sqrt(max(0.0, step_sq))
        drop_opt = l0_val - l_opt

        # Restore & take exact matched-L2-norm SGD step
        with torch.no_grad():
            scale = step_norm / max(1e-12, g_norm)
            for p, g in zip(params, grads, strict=True):
                p.copy_(backup[p] - scale * g)
            l_sgd = float(loss_fn().detach().item())
        drop_sgd = l0_val - l_sgd
        gain = drop_opt / max(1e-8, abs(drop_sgd)) if drop_sgd >= 0 else (2.0 if drop_opt > 0 else 0.0)
        return {
            "gain_vs_sgd": float(gain),
            "step_drop": float(drop_opt),
            "sgd_matched_drop": float(drop_sgd),
            "loss_before": float(l0_val),
            "step_l2_norm": float(step_norm),
        }
    finally:
        with torch.no_grad():
            for p, w0 in backup.items():
                p.copy_(w0)
                p.grad = None


def compute_repr_isotropy(hidden_list: Sequence[torch.Tensor]) -> dict[str, Any]:
    """Compute participation ratio & pairwise cosine anisotropy across hidden layers."""
    if not hidden_list:
        raise ValueError("hidden_list must be non-empty")
    prs: list[float] = []
    anisos: list[float] = []
    for h in hidden_list:
        x = h.detach().float()
        if x.ndim == 3:
            x = x.reshape(-1, x.shape[-1])
        elif x.ndim != 2:
            x = x.reshape(x.shape[0], -1)
        if x.shape[0] > 256:
            x = x[:256]
        if x.shape[0] < 2 or x.shape[1] < 2:
            continue
        xc = x - x.mean(dim=0, keepdim=True)
        # Gram / covariance eigenvalues via SVD (stable for both N<D and N>D)
        s = torch.linalg.svdvals(xc.cpu())
        eig = s.square()
        es = float(eig.sum().item())
        e2 = float(eig.square().sum().item())
        dim = float(min(xc.shape[0] - 1, xc.shape[1]))
        pr = (es * es) / max(1e-12, dim * e2) if es > 1e-12 else 0.0
        xn = F.normalize(x.cpu(), p=2, dim=-1, eps=1e-8)
        sim = xn @ xn.T
        n = sim.shape[0]
        off = (sim.sum() - sim.trace()) / max(1, n * (n - 1))
        prs.append(float(pr))
        anisos.append(float(off.item()))
    if not prs:
        raise ValueError("no valid >=2D hidden activation tensors for isotropy probe")
    return {
        "min_participation_ratio": float(min(prs)),
        "mean_participation_ratio": float(sum(prs) / len(prs)),
        "max_anisotropy": float(max(anisos)),
        "layers_measured": len(prs),
        "per_layer_pr": [round(v, 4) for v in prs],
        "per_layer_aniso": [round(v, 4) for v in anisos],
    }


def compute_branch_specialization(branch_vecs_by_family: Mapping[str, Sequence[torch.Tensor]]) -> dict[str, Any]:
    """Measure cosine specialization across task families and detect dead branches."""
    fams = sorted(branch_vecs_by_family.keys())
    if len(fams) < 2:
        raise ValueError("need at least 2 task families for branch specialization probe")
    # Stack per-family mean branch response [F, B] or [F, D]
    n_branches = len(branch_vecs_by_family[fams[0]])
    if n_branches == 0:
        raise ValueError("empty branch vectors")
    norms_by_branch = [0.0] * n_branches
    family_profiles: list[torch.Tensor] = []
    for fam in fams:
        bvs = branch_vecs_by_family[fam]
        if len(bvs) != n_branches:
            raise ValueError(f"inconsistent branch count for family {fam!r}")
        bn = []
        for bi, t in enumerate(bvs):
            tf = t.detach().float().reshape(-1)
            nv = float(tf.norm().item())
            norms_by_branch[bi] = max(norms_by_branch[bi], nv)
            bn.append(nv)
        prof = torch.tensor(bn, dtype=torch.float32)
        prof = prof / (prof.sum() + 1e-8)
        family_profiles.append(prof)
    dead_frac = sum(1 for v in norms_by_branch if v < 1e-6) / float(n_branches)
    # Pairwise mean |p_i - p_j| (total variation / L1 specialization)
    tvs: list[float] = []
    for i in range(len(family_profiles)):
        for j in range(i + 1, len(family_profiles)):
            tvs.append(float(0.5 * (family_profiles[i] - family_profiles[j]).abs().sum().item()))
    spec = float(sum(tvs) / max(1, len(tvs)))
    return {
        "specialization_score": spec,
        "dead_branch_frac": float(dead_frac),
        "num_branches": n_branches,
        "num_families": len(fams),
        "branch_max_norms": [round(v, 5) for v in norms_by_branch],
    }


def compute_ece_and_ood_auroc(
    id_probs: Sequence[float],
    id_correct: Sequence[int],
    id_ood_scores: Sequence[float],
    ood_scores: Sequence[float],
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Exact ECE (top-confidence vs accuracy) and Mann-Whitney AUROC for OOD abstention."""
    n = len(id_probs)
    if n == 0 or len(id_correct) != n:
        raise ValueError("id_probs and id_correct must be non-empty and equal length")
    if len(id_ood_scores) == 0 or len(ood_scores) == 0:
        raise ValueError("id_ood_scores and ood_scores must be non-empty")
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idx = [i for i, p in enumerate(id_probs) if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)]
        if not idx:
            continue
        conf = sum(id_probs[i] for i in idx) / len(idx)
        acc = sum(float(id_correct[i]) for i in idx) / len(idx)
        ece += (len(idx) / n) * abs(acc - conf)
    # Exact pairwise AUROC (ood_score should be HIGHER for OOD than ID)
    wins = 0.0
    total = float(len(id_ood_scores) * len(ood_scores))
    for s_o in ood_scores:
        for s_i in id_ood_scores:
            if s_o > s_i:
                wins += 1.0
            elif s_o == s_i:
                wins += 0.5
    auroc = wins / total
    return {
        "ece": float(ece),
        "ood_auroc": float(auroc),
        "id_count": n,
        "ood_count": len(ood_scores),
        "mean_id_conf": float(sum(id_probs) / n),
        "mean_id_acc": float(sum(id_correct) / n),
    }


# ---------------------------------------------------------------------------
# Probe evaluator dispatcher
# ---------------------------------------------------------------------------
def _eval_one_ext_probe(spec: IvilExtProbeSpec, subj: IvilExtSubject) -> dict[str, Any]:
    fn = getattr(subj, spec.hook_attr, None)
    if fn is None:
        return {
            "probe_id": spec.probe_id,
            "pillar": spec.pillar,
            "subject_id": subj.subject_id,
            "status": "UNSUPPORTED",
            "primary_metric": spec.name,
            "value": None,
            "threshold": spec.threshold,
            "elapsed_ms": 0.0,
            "submetrics": {},
            "reason": f"hook {spec.hook_attr!r} not provided by subject",
        }
    t0 = time.perf_counter()
    try:
        raw = fn()
        if not isinstance(raw, Mapping):
            raise TypeError(f"hook {spec.hook_attr!r} must return a Mapping, got {type(raw).__name__}")
        pid = spec.probe_id
        if pid == "IVIL-EXT-ALG11":
            rr = _finite_float(raw, "rank_retention", pid)
            df = _finite_float(raw, "dormant_frac", pid)
            ok = rr >= 0.50 and df <= 0.50
            val = rr
        elif pid == "IVIL-EXT-ALG12":
            sp = _finite_float(raw, "ratio_spread", pid)
            mx = _finite_float(raw, "max_update_ratio", pid)
            ok = sp <= 1000.0 and mx <= 0.50
            val = sp
        elif pid == "IVIL-EXT-ALG13":
            snr = _finite_float(raw, "grad_snr", pid)
            bn = _finite_float(raw, "b_noise", pid)
            ok = snr >= 0.05 and bn >= 0.0
            val = snr
        elif pid == "IVIL-EXT-ALG14":
            gn = _finite_float(raw, "gain_vs_sgd", pid)
            dr = _finite_float(raw, "step_drop", pid)
            ok = gn >= 0.95 and dr > 0.0
            val = gn
        elif pid == "IVIL-EXT-ARCH10":
            ret = _finite_float(raw, "retention_ratio", pid)
            fin = bool(raw.get("ood_finite", True))
            ok = fin and ret >= 0.60
            val = ret
        elif pid == "IVIL-EXT-ARCH11":
            pr = _finite_float(raw, "min_participation_ratio", pid)
            an = _finite_float(raw, "max_anisotropy", pid)
            ok = pr >= 0.08 and an <= 0.85
            val = pr
        elif pid == "IVIL-EXT-ARCH12":
            sp = _finite_float(raw, "specialization_score", pid)
            df = _finite_float(raw, "dead_branch_frac", pid)
            ok = sp >= 0.10 and df <= 0.25
            val = sp
        elif pid == "IVIL-EXT-ARCH13":
            ece = _finite_float(raw, "ece", pid)
            au = _finite_float(raw, "ood_auroc", pid)
            ok = ece <= 0.25 and au >= 0.65
            val = au
        else:
            raise ValueError(f"unknown probe_id {pid!r}")
        dt = (time.perf_counter() - t0) * 1000.0
        return {
            "probe_id": pid,
            "pillar": spec.pillar,
            "subject_id": subj.subject_id,
            "status": "PASS" if ok else "FAIL",
            "primary_metric": spec.name,
            "value": round(val, 6),
            "threshold": spec.threshold,
            "elapsed_ms": round(dt, 3),
            "submetrics": dict(raw),
            "reason": None if ok else f"failed threshold: {spec.threshold}",
        }
    except Exception as exc:  # noqa: BLE001
        dt = (time.perf_counter() - t0) * 1000.0
        return {
            "probe_id": spec.probe_id,
            "pillar": spec.pillar,
            "subject_id": subj.subject_id,
            "status": "ADAPTER_ERROR",
            "primary_metric": spec.name,
            "value": None,
            "threshold": spec.threshold,
            "elapsed_ms": round(dt, 3),
            "submetrics": {},
            "reason": f"{type(exc).__name__}: {exc}",
        }


def calibrate_ivil_extension() -> dict[str, Any]:
    """Self-calibrate all 8 IVIL+ deep probes against synthetic PASS, FAIL & ADAPTER_ERROR fixtures."""
    good = IvilExtSubject(
        subject_id="synth_good",
        display_name="Synthetic Good",
        model_family="fixture",
        runtime_language="python",
        actual_param_count=100,
        plasticity_rank_fn=lambda: {"rank_retention": 0.96, "dormant_frac": 0.02},
        mup_update_ratio_fn=lambda: {"ratio_spread": 8.5, "max_update_ratio": 0.03},
        grad_noise_scale_fn=lambda: {"grad_snr": 1.4, "b_noise": 12.0},
        precond_gain_fn=lambda: {"gain_vs_sgd": 1.85, "step_drop": 0.12},
        horizon_extrap_fn=lambda: {"retention_ratio": 0.92, "ood_finite": True},
        repr_isotropy_fn=lambda: {"min_participation_ratio": 0.42, "max_anisotropy": 0.25},
        modularity_fn=lambda: {"specialization_score": 0.38, "dead_branch_frac": 0.0},
        uncertainty_cal_fn=lambda: {"ece": 0.07, "ood_auroc": 0.91},
    )
    bad = IvilExtSubject(
        subject_id="synth_bad",
        display_name="Synthetic Broken",
        model_family="fixture",
        runtime_language="python",
        actual_param_count=100,
        plasticity_rank_fn=lambda: {"rank_retention": 0.15, "dormant_frac": 0.80},
        mup_update_ratio_fn=lambda: {"ratio_spread": 5e5, "max_update_ratio": 2.4},
        grad_noise_scale_fn=lambda: {"grad_snr": 0.002, "b_noise": 900.0},
        precond_gain_fn=lambda: {"gain_vs_sgd": 0.12, "step_drop": -0.05},
        horizon_extrap_fn=lambda: {"retention_ratio": 0.20, "ood_finite": True},
        repr_isotropy_fn=lambda: {"min_participation_ratio": 0.02, "max_anisotropy": 0.98},
        modularity_fn=lambda: {"specialization_score": 0.01, "dead_branch_frac": 0.75},
        uncertainty_cal_fn=lambda: {"ece": 0.55, "ood_auroc": 0.42},
    )
    err = IvilExtSubject(
        subject_id="synth_err",
        display_name="Synthetic Malformed",
        model_family="fixture",
        runtime_language="python",
        actual_param_count=100,
        plasticity_rank_fn=lambda: {"rank_retention": float("nan"), "dormant_frac": 0.0},
        mup_update_ratio_fn=lambda: {"wrong_key": 1.0},
        grad_noise_scale_fn=lambda: {"grad_snr": float("inf"), "b_noise": 1.0},
        precond_gain_fn=lambda: {"gain_vs_sgd": "bad", "step_drop": 0.1},
        horizon_extrap_fn=lambda: "not-a-dict",  # type: ignore[arg-type,return-value]
        repr_isotropy_fn=lambda: {"min_participation_ratio": -0.0, "max_anisotropy": float("nan")},
        modularity_fn=lambda: {"specialization_score": True, "dead_branch_frac": 0.0},
        uncertainty_cal_fn=lambda: {},
    )
    per_probe: dict[str, dict[str, Any]] = {}
    failures: list[str] = []
    for spec in IVIL_EXT_SPECS:
        rp = _eval_one_ext_probe(spec, good)["status"]
        rf = _eval_one_ext_probe(spec, bad)["status"]
        re_ = _eval_one_ext_probe(spec, err)["status"]
        ok = (rp == "PASS") and (rf == "FAIL") and (re_ == "ADAPTER_ERROR")
        per_probe[spec.probe_id] = {"calibrated": ok, "pass": rp, "fail": rf, "error": re_}
        if not ok:
            failures.append(spec.probe_id)
    return {
        "schema": IVIL_EXT_CALIBRATION_SCHEMA,
        "version": IVIL_EXT_VERSION,
        "total_probes": len(IVIL_EXT_SPECS),
        "calibrated_count": len(IVIL_EXT_SPECS) - len(failures),
        "passed": len(failures) == 0,
        "failures": failures,
        "probes": per_probe,
    }


def _render_ext_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# IVIL+ Deep Algorithm & Architecture Extension Report (v{report['version']})",
        "",
        f"- **Generated (UTC):** `{report['generated_at']}` | **Schema:** `{report['schema']}`",
        f"- **Totals:** PASS=`{report['totals']['PASS']}` | FAIL=`{report['totals']['FAIL']}` | UNSUPPORTED=`{report['totals']['UNSUPPORTED']}` | ADAPTER_ERROR=`{report['totals']['ADAPTER_ERROR']}`",
        "",
        "## Subject Summary Matrix",
        "| Subject | Lang | Params | ALG11 Rank | ALG12 muP | ALG13 GNS | ALG14 Precond | ARCH10 Extrap | ARCH11 Iso | ARCH12 Mod | ARCH13 Cal |",
        "|---|---|---:|---|---|---|---|---|---|---|---|",
    ]
    short_order = [s.probe_id for s in IVIL_EXT_SPECS]
    for sr in report["subjects"]:
        pm = {p["probe_id"]: p for p in sr["probes"]}
        cells = []
        for pid in short_order:
            p = pm[pid]
            if p["status"] in ("PASS", "FAIL") and p["value"] is not None:
                cells.append(f"{p['status']} ({p['value']:.3g})")
            else:
                cells.append(p["status"])
        lines.append(
            f"| `{sr['subject_id']}` | `{sr['runtime_language']}` | {sr['actual_param_count']:,} | "
            + " | ".join(cells)
            + " |"
        )
    lines.extend(["", "## Key AGI Design Signals"])
    for f in report["findings"]:
        lines.append(f"- **{f['title']}**: {f['claim']} *(Implication: {f['implication']})*")
    lines.append("")
    return "\n".join(lines)


def run_ivil_deep_extension(
    subjects: Sequence[IvilExtSubject],
    *,
    out_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Run all 8 additive IVIL+ deep probes and emit JSON + Markdown reports."""
    totals = {"PASS": 0, "FAIL": 0, "UNSUPPORTED": 0, "ADAPTER_ERROR": 0}
    subject_reports: list[dict[str, Any]] = []
    for subj in subjects:
        sc = {"PASS": 0, "FAIL": 0, "UNSUPPORTED": 0, "ADAPTER_ERROR": 0}
        probes = []
        for spec in IVIL_EXT_SPECS:
            res = _eval_one_ext_probe(spec, subj)
            st = res["status"]
            sc[st] = sc.get(st, 0) + 1
            totals[st] = totals.get(st, 0) + 1
            probes.append(res)
        subject_reports.append(
            {
                "subject_id": subj.subject_id,
                "display_name": subj.display_name,
                "model_family": subj.model_family,
                "runtime_language": subj.runtime_language,
                "actual_param_count": int(subj.actual_param_count),
                "metadata": dict(subj.metadata),
                "counts": sc,
                "probes": probes,
            }
        )

    findings: list[dict[str, Any]] = []
    for spec in IVIL_EXT_SPECS:
        measured = [
            (sr["subject_id"], p["status"], p["value"])
            for sr in subject_reports
            for p in sr["probes"]
            if p["probe_id"] == spec.probe_id and p["status"] in ("PASS", "FAIL") and p["value"] is not None
        ]
        if not measured:
            continue
        passed_s = [m[0] for m in measured if m[1] == "PASS"]
        failed_s = [m[0] for m in measured if m[1] == "FAIL"]
        best = (
            min(measured, key=lambda x: x[2])
            if spec.probe_id == "IVIL-EXT-ALG12"
            else max(measured, key=lambda x: x[2])
        )
        findings.append(
            {
                "probe_id": spec.probe_id,
                "title": spec.name,
                "claim": (
                    f"{len(passed_s)}/{len(measured)} measured subjects passed; "
                    f"leader={best[0]} ({best[2]:.4g}); failed={failed_s or 'none'}."
                ),
                "implication": spec.first_principle,
            }
        )

    report: dict[str, Any] = {
        "schema": IVIL_EXT_SCHEMA,
        "version": IVIL_EXT_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "specs": [s.to_dict() for s in IVIL_EXT_SPECS],
        "totals": totals,
        "subjects": subject_reports,
        "findings": findings,
    }
    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        jp = od / "IVIL_EXT_REPORT.json"
        mp = od / "IVIL_EXT_REPORT.md"
        jp.write_text(json.dumps(report, indent=2, sort_keys=False), encoding="utf-8")
        mp.write_text(_render_ext_markdown(report), encoding="utf-8")
        report["output_paths"] = {"json": str(jp), "markdown": str(mp)}
    return report


__all__ = [
    "IVIL_EXT_CALIBRATION_SCHEMA",
    "IVIL_EXT_SCHEMA",
    "IVIL_EXT_SPECS",
    "IVIL_EXT_VERSION",
    "IvilExtProbeSpec",
    "IvilExtSubject",
    "calibrate_ivil_extension",
    "compute_branch_specialization",
    "compute_ece_and_ood_auroc",
    "compute_gradient_noise_scale",
    "compute_plasticity_and_rank",
    "compute_preconditioning_gain",
    "compute_repr_isotropy",
    "compute_update_to_weight_ratios",
    "effective_rank_from_matrix",
    "run_ivil_deep_extension",
]
