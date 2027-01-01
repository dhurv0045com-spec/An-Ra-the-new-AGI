"""Reusable, model-agnostic first-principles algorithm & architecture diagnostics for GAUNTLET IVIL."""

from __future__ import annotations

import contextlib
import math
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from gauntlet.ivil.contracts import IvilSubject


def _math_sdpa_context() -> contextlib.AbstractContextManager[Any]:
    """Force MATH SDPA backend so Hessian double-backward (`create_graph=True`) never crashes."""
    attn_mod = getattr(torch.nn, "attention", None)
    if attn_mod is not None and hasattr(attn_mod, "sdpa_kernel") and hasattr(attn_mod, "SDPBackend"):
        return attn_mod.sdpa_kernel(attn_mod.SDPBackend.MATH)
    if torch.cuda.is_available() and hasattr(torch.backends.cuda, "sdp_kernel"):
        return torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=False, enable_math=True)
    return contextlib.nullcontext()


def _flatten_grads(grads: Sequence[torch.Tensor | None], params: Sequence[torch.Tensor]) -> torch.Tensor:
    parts = [
        (g.reshape(-1) if g is not None else torch.zeros(p.numel(), device=p.device, dtype=p.dtype))
        for g, p in zip(grads, params, strict=True)
    ]
    return torch.cat(parts) if parts else torch.zeros(1)


def estimate_hessian_top_eigenvalue(
    loss_fn: Callable[[], torch.Tensor],
    params: Sequence[nn.Parameter],
    *,
    n_iters: int = 12,
    seed: int = 17,
    learning_rate: float = 1e-3,
    trace_samples: int = 4,
    backward_ctx: Callable[[], contextlib.AbstractContextManager[Any]] | None = None,
) -> dict[str, Any]:
    """Matrix-free Pearlmutter Hessian-vector product power iteration (`λ_max`) & Hutchinson trace.

    Computes the dominant curvature eigenvalue without materializing the Hessian matrix,
    reporting the Edge-of-Stability bound `eta * lambda_max < 2.0`. Optional `backward_ctx`
    (zero-arg context-manager factory) wraps both forward and double-backward so
    `grad_checkpointing=True` + `sdpa_kernel(MATH)` never hits CheckpointError.
    """
    plist = [p for p in params if p.requires_grad]
    if not plist:
        raise ValueError("estimate_hessian_top_eigenvalue requires at least one trainable parameter")
    dev = plist[0].device
    dtype = plist[0].dtype

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    v = [torch.randn(p.shape, generator=gen, dtype=dtype).to(dev) for p in plist]
    v_norm = math.sqrt(sum(float(t.double().pow(2).sum().item()) for t in v)) or 1.0
    v = [t / v_norm for t in v]

    def _hvp(vec: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        user_cm = backward_ctx() if callable(backward_ctx) else contextlib.nullcontext()
        with _math_sdpa_context(), user_cm:
            loss = loss_fn()
            grads = torch.autograd.grad(loss, plist, create_graph=True, allow_unused=True)
            dot = sum(
                (g * vi).sum()
                for g, vi in zip(grads, vec, strict=True)
                if g is not None
            )
            if not isinstance(dot, torch.Tensor):
                return [torch.zeros_like(p) for p in plist]
            hv = torch.autograd.grad(dot, plist, retain_graph=False, allow_unused=True)
        return [
            (h.detach() if h is not None else torch.zeros_like(p))
            for h, p in zip(hv, plist, strict=True)
        ]

    prev_eig = 0.0
    eig = 0.0
    converged = False
    for _ in range(max(2, int(n_iters))):
        hv = _hvp(v)
        eig = sum(float((vi.double() * hvi.double()).sum().item()) for vi, hvi in zip(v, hv, strict=True))
        hv_norm = math.sqrt(sum(float(hvi.double().pow(2).sum().item()) for hvi in hv))
        if not math.isfinite(eig) or not math.isfinite(hv_norm):
            raise FloatingPointError(f"Non-finite Hessian-vector product (eig={eig}, norm={hv_norm})")
        if hv_norm < 1e-12:
            eig = 0.0
            converged = True
            break
        v = [hvi / hv_norm for hvi in hv]
        if abs(eig - prev_eig) <= 1e-4 * max(1.0, abs(eig)):
            converged = True
            break
        prev_eig = eig

    # Hutchinson trace estimate using Rademacher probe vectors
    trace_vals: list[float] = []
    for s_idx in range(max(0, int(trace_samples))):
        rg = torch.Generator(device="cpu").manual_seed(int(seed) + 1009 + s_idx)
        r = [
            (torch.randint(0, 2, p.shape, generator=rg, dtype=torch.int8).to(dev, dtype=dtype) * 2.0 - 1.0)
            for p in plist
        ]
        hr = _hvp(r)
        tr = sum(float((ri.double() * hri.double()).sum().item()) for ri, hri in zip(r, hr, strict=True))
        if math.isfinite(tr):
            trace_vals.append(tr)
    trace_est = (sum(trace_vals) / len(trace_vals)) if trace_vals else 0.0

    abs_lam = max(0.0, eig)
    eos_bound = (2.0 / abs_lam) if abs_lam > 1e-12 else float("inf")
    lr_f = float(learning_rate)
    return {
        "lambda_max": float(eig),
        "learning_rate": lr_f,
        "eta_lambda_max": float(lr_f * abs_lam),
        "edge_of_stability_lr_bound": eos_bound if math.isfinite(eos_bound) else None,
        "converged": converged,
        "trace_est": float(trace_est),
    }


def compute_gradient_conflict_matrix(
    task_losses: Mapping[str, torch.Tensor] | Sequence[torch.Tensor],
    shared_params: Sequence[nn.Parameter],
) -> dict[str, Any]:
    """Compute exact pairwise task-gradient cosine matrix, conflict fraction, and norm skew."""
    plist = [p for p in shared_params if p.requires_grad]
    if not plist:
        raise ValueError("compute_gradient_conflict_matrix requires trainable shared_params")
    if isinstance(task_losses, Mapping):
        names = list(task_losses.keys())
        losses = list(task_losses.values())
    else:
        names = [f"task_{i}" for i in range(len(task_losses))]
        losses = list(task_losses)
    if len(losses) < 2:
        raise ValueError("compute_gradient_conflict_matrix requires at least 2 task losses")

    vecs: list[torch.Tensor] = []
    norms: dict[str, float] = {}
    for idx, (nm, loss) in enumerate(zip(names, losses, strict=True)):
        gs = torch.autograd.grad(
            loss, plist, retain_graph=(idx < len(losses) - 1), allow_unused=True
        )
        flat = _flatten_grads(gs, plist).double()
        if not bool(torch.isfinite(flat).all().item()):
            raise FloatingPointError(f"Non-finite gradient for task {nm!r}")
        vecs.append(flat)
        norms[str(nm)] = float(flat.norm().item())

    m = len(vecs)
    matrix: list[list[float]] = [[1.0] * m for _ in range(m)]
    pair_cos: list[float] = []
    conflicts = 0
    for i in range(m):
        for j in range(i + 1, m):
            ni, nj = vecs[i].norm(), vecs[j].norm()
            c = 0.0 if (ni < 1e-12 or nj < 1e-12) else float((torch.dot(vecs[i], vecs[j]) / (ni * nj)).clamp(-1.0, 1.0).item())
            matrix[i][j] = c
            matrix[j][i] = c
            pair_cos.append(c)
            if c < -0.1:
                conflicts += 1

    nz_norms = [v for v in norms.values() if v > 1e-12]
    mag_ratio = (max(nz_norms) / min(nz_norms)) if len(nz_norms) >= 2 else (float("inf") if (len(nz_norms) == 1 and len(norms) > 1) else 1.0)
    return {
        "task_names": [str(n) for n in names],
        "cosine_matrix": [[round(x, 6) for x in row] for row in matrix],
        "task_grad_norms": {k: round(v, 6) for k, v in norms.items()},
        "min_cosine": float(min(pair_cos)),
        "mean_cosine": float(sum(pair_cos) / len(pair_cos)),
        "conflict_fraction": float(conflicts / len(pair_cos)),
        "magnitude_ratio": float(mag_ratio),
    }


def audit_optimizer_invariants(
    make_model_and_loss: Callable[[], tuple[nn.Module, Callable[[int, int], torch.Tensor]]],
    make_optimizer: Callable[[Sequence[nn.Parameter]], torch.optim.Optimizer],
    *,
    grad_accum_steps: int = 4,
    loss_scale: float = 100.0,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Audit (1) grad-accum vs full-batch parity, (2) loss-scale invariance, (3) zero-grad WD leak."""
    if grad_accum_steps < 2:
        raise ValueError("grad_accum_steps must be >= 2")

    # 1. Full-batch gradient vs microbatch accumulated gradient
    m_full, lf_full = make_model_and_loss()
    p_full = [p for p in m_full.parameters() if p.requires_grad]
    loss_f = lf_full(0, grad_accum_steps * batch_size)
    loss_f.backward()
    g_full = _flatten_grads([p.grad for p in p_full], p_full).detach().double()

    m_acc, lf_acc = make_model_and_loss()
    p_acc = [p for p in m_acc.parameters() if p.requires_grad]
    for k in range(grad_accum_steps):
        lk = lf_acc(k * batch_size, (k + 1) * batch_size) / float(grad_accum_steps)
        lk.backward()
    g_acc = _flatten_grads([p.grad for p in p_acc], p_acc).detach().double()
    accum_max_diff = float((g_full - g_acc).abs().max().item())

    # 2. Adaptive optimizer loss-scale invariance (step direction under loss * scale)
    def _one_step_delta(scale: float) -> torch.Tensor:
        mm, lff = make_model_and_loss()
        pp = [p for p in mm.parameters() if p.requires_grad]
        before = torch.cat([p.detach().double().reshape(-1) for p in pp])
        opt = make_optimizer(pp)
        opt.zero_grad(set_to_none=True)
        (lff(0, batch_size) * scale).backward()
        opt.step()
        after = torch.cat([p.detach().double().reshape(-1) for p in pp])
        return after - before

    d1 = _one_step_delta(1.0)
    ds = _one_step_delta(float(loss_scale))
    n1, ns = d1.norm(), ds.norm()
    scale_step_cosine = 1.0 if (n1 < 1e-12 and ns < 1e-12) else (0.0 if (n1 < 1e-12 or ns < 1e-12) else float((torch.dot(d1, ds) / (n1 * ns)).clamp(-1.0, 1.0).item()))

    # 3. Zero-gradient weight-decay leakage check on idle/frozen parameters
    m_wd, _ = make_model_and_loss()
    p_wd = [p for p in m_wd.parameters() if p.requires_grad]
    before_wd = torch.cat([p.detach().double().reshape(-1) for p in p_wd])
    opt_wd = make_optimizer(p_wd)
    opt_wd.zero_grad(set_to_none=True)
    for p in p_wd:
        p.grad = torch.zeros_like(p)
    opt_wd.step()
    after_wd = torch.cat([p.detach().double().reshape(-1) for p in p_wd])
    zero_grad_wd_drift = float((after_wd - before_wd).abs().max().item())

    return {
        "accum_max_diff": accum_max_diff,
        "scale_step_cosine": scale_step_cosine,
        "zero_grad_wd_drift": zero_grad_wd_drift,
        "grad_accum_steps": int(grad_accum_steps),
        "loss_scale": float(loss_scale),
    }


def audit_objective_cancellation(
    weighted_loss_fn: Callable[[Sequence[float]], torch.Tensor],
    params: Sequence[nn.Parameter],
    *,
    targets: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Detect N08/DEF-24 algebraic weight cancellation and degenerate target entropy."""
    plist = [p for p in params if p.requires_grad]
    if not plist:
        raise ValueError("audit_objective_cancellation requires trainable params")

    def _grad_for(weights: Sequence[float]) -> torch.Tensor:
        loss = weighted_loss_fn(weights)
        if not isinstance(loss, torch.Tensor) or not bool(torch.isfinite(loss).all().item()):
            raise FloatingPointError("weighted_loss_fn returned non-finite loss")
        gs = torch.autograd.grad(loss, plist, retain_graph=False, allow_unused=True)
        return _flatten_grads(gs, plist).detach().double()

    g_unif = _grad_for([1.0, 1.0, 1.0, 1.0])
    g_skew = _grad_for([10.0, 0.1, 1.0, 0.1])
    nu, ns = g_unif.norm(), g_skew.norm()
    if nu < 1e-12 or ns < 1e-12:
        cos = 1.0
    else:
        cos = float((torch.dot(g_unif, g_skew) / (nu * ns)).clamp(-1.0, 1.0).item())
    grad_norm_ratio = float(ns / nu.clamp_min(1e-12))

    # Target entropy (normalized to [0, ln(K)])
    target_entropy = 1.0
    if targets is not None and len(targets) > 0:
        counts: dict[int, int] = {}
        for t in targets:
            counts[int(t)] = counts.get(int(t), 0) + 1
        tot = float(len(targets))
        target_entropy = -sum((c / tot) * math.log(max(1e-18, c / tot)) for c in counts.values())

    return {
        "weight_grad_cosine": cos,
        "weight_grad_norm_ratio": grad_norm_ratio,
        "target_entropy": float(target_entropy),
        "cancels_after_norm": cos >= 0.9999 and abs(grad_norm_ratio - 1.0) < 1e-4,
    }


def audit_causal_future_mask(
    model: nn.Module | Callable[[torch.Tensor], Any],
    *,
    seq_len: int = 16,
    vocab_size: int = 64,
    device: str | torch.device = "cpu",
    seed: int = 31,
) -> dict[str, Any]:
    """Perturb future tokens `t >= seq_len // 2` and verify zero leak into past logits.

    Accepts either an `nn.Module` or any callable (e.g., `lambda x: model.parser(x)`),
    and extracts logits from Mapping outputs (`"logits"` / `"final_logits"`).
    """
    dev = torch.device(device)
    is_module = isinstance(model, nn.Module)
    was_train = bool(model.training) if is_module else False
    if is_module:
        model.eval()
    cut = max(1, int(seq_len) // 2)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    x1 = torch.randint(0, int(vocab_size), (2, int(seq_len)), generator=gen, dtype=torch.long).to(dev)
    x2 = x1.clone()
    x2[:, cut:] = (x1[:, cut:] + 1 + torch.randint(0, max(1, int(vocab_size) - 1), (2, int(seq_len) - cut), generator=gen).to(dev)) % int(vocab_size)

    def _extract_logits(out: Any) -> torch.Tensor:
        if isinstance(out, Mapping):
            if "logits" in out and isinstance(out["logits"], torch.Tensor):
                return out["logits"]
            if "final_logits" in out and isinstance(out["final_logits"], torch.Tensor):
                return out["final_logits"]
        if isinstance(out, torch.Tensor):
            return out
        raise ValueError(f"Model forward must return [B, T, V] tensor or Mapping with 'logits', got {type(out).__name__}")

    try:
        with torch.inference_mode():
            y1 = _extract_logits(model(x1))
            y2 = _extract_logits(model(x2))
    finally:
        if is_module:
            model.train(was_train)
    if y1.ndim < 3 or y2.ndim < 3:
        raise ValueError(f"Model forward must return [B, T, V] logits tensor for causal mask audit, got shape {tuple(y1.shape)}")
    past_diff = float((y1[:, :cut, :].float() - y2[:, :cut, :].float()).abs().max().item())
    future_diff = float((y1[:, cut:, :].float() - y2[:, cut:, :].float()).abs().max().item())
    return {
        "max_future_leak": past_diff,
        "future_sensitivity": future_diff,
        "cut_position": cut,
        "seq_len": int(seq_len),
    }


def audit_signal_propagation(
    layer_activations: Sequence[torch.Tensor],
    loss: torch.Tensor,
    layer_inputs: Sequence[torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Measure forward variance ratios and backward gradient-norm ratios across depth."""
    if len(layer_activations) < 2:
        raise ValueError("audit_signal_propagation requires >= 2 layer activation tensors")
    fwd_vars = []
    for idx, h in enumerate(layer_activations):
        if not bool(torch.isfinite(h).all().item()):
            raise FloatingPointError(f"Non-finite activation at layer {idx}")
        v = float(h.detach().float().var(unbiased=False).item())
        fwd_vars.append(v)
    base_var = max(1e-12, fwd_vars[0])
    fwd_ratios = [v / base_var for v in fwd_vars]

    bwd_ratios = [1.0] * len(layer_activations)
    if layer_inputs is not None and len(layer_inputs) >= 2:
        grads = torch.autograd.grad(loss, list(layer_inputs), retain_graph=True, allow_unused=True)
        norms = [float(g.detach().float().norm().item()) if g is not None else 0.0 for g in grads]
        top_n = max(1e-12, norms[-1])
        bwd_ratios = [n / top_n for n in norms]

    return {
        "n_layers": len(layer_activations),
        "fwd_variances": [round(v, 6) for v in fwd_vars],
        "fwd_ratios": [round(r, 6) for r in fwd_ratios],
        "bwd_ratios": [round(r, 6) for r in bwd_ratios],
        "min_fwd_ratio": float(min(fwd_ratios)),
        "max_fwd_ratio": float(max(fwd_ratios)),
        "min_bwd_ratio": float(min(bwd_ratios)),
        "max_bwd_ratio": float(max(bwd_ratios)),
    }


def audit_noncommutative_separation(
    encode_fn: Callable[[Any], torch.Tensor],
    pairs: Sequence[tuple[Any, Any]],
) -> dict[str, Any]:
    """Measure normalized internal state separation ||h(fg) - h(gf)|| / (||h(fg)|| + ||h(gf)||)."""
    if not pairs:
        raise ValueError("audit_noncommutative_separation requires at least 1 (fg, gf) pair")
    seps: list[float] = []
    for fg, gf in pairs:
        with torch.inference_mode():
            h1 = encode_fn(fg).detach().float().reshape(-1)
            h2 = encode_fn(gf).detach().float().reshape(-1)
        if not bool(torch.isfinite(h1).all().item()) or not bool(torch.isfinite(h2).all().item()):
            raise FloatingPointError("Non-finite hidden state in non-commutative separation audit")
        denom = float((h1.norm() + h2.norm()).item()) + 1e-8
        seps.append(float((h1 - h2).norm().item()) / denom)
    return {
        "n_pairs": len(seps),
        "pair_separations": [round(x, 6) for x in seps],
        "mean_rel_sep": float(sum(seps) / len(seps)),
        "min_rel_sep": float(min(seps)),
    }


def audit_activation_interchange(
    clean_a_logits: torch.Tensor,
    clean_b_logits: torch.Tensor,
    patched_a_with_b_logits: torch.Tensor,
    gold_a: Sequence[int],
    gold_b: Sequence[int],
) -> dict[str, Any]:
    """Directional causal mediation score proving patching h(A) <- h(B) steers output toward y_B."""
    ga = torch.tensor(list(gold_a), dtype=torch.long, device=clean_a_logits.device)
    gb = torch.tensor(list(gold_b), dtype=torch.long, device=clean_a_logits.device)
    if ga.numel() == 0 or ga.numel() != gb.numel():
        raise ValueError("gold_a and gold_b must be non-empty and equal length")
    idx = torch.arange(ga.numel(), device=clean_a_logits.device)

    pa = F.log_softmax(clean_a_logits.detach().float(), dim=-1)
    pp = F.log_softmax(patched_a_with_b_logits.detach().float(), dim=-1)
    pb = F.log_softmax(clean_b_logits.detach().float(), dim=-1)

    gap_a = pa[idx, ga] - pa[idx, gb]
    gap_p = pp[idx, ga] - pp[idx, gb]
    gap_b = pb[idx, ga] - pb[idx, gb]
    denom = (gap_a - gap_b).abs().clamp_min(1e-6)
    mediation = ((gap_a - gap_p) / denom).clamp(-1.0, 2.0)
    flip_toward_b = (pp.argmax(dim=-1) == gb).float().mean().item()
    return {
        "n": int(ga.numel()),
        "mediation_score": float(mediation.mean().item()),
        "flip_toward_target_rate": float(flip_toward_b),
    }


def analyze_learning_trajectory(points: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize grokking delay, memorization gap, and sample/FLOP efficiency from checkpoint logs."""
    if len(points) < 2:
        raise ValueError("analyze_learning_trajectory requires at least 2 trajectory points")
    pts = sorted(points, key=lambda p: float(p.get("step", 0)))
    tl0 = float(pts[0]["train_loss"])
    tl1 = float(pts[-1]["train_loss"])
    ea0 = float(pts[0]["eval_acc"])
    ea1 = float(pts[-1]["eval_acc"])
    ta1 = float(pts[-1].get("train_acc", ea1))

    # Grokking delay: steps between first point train_acc>=0.90 (or loss<=0.25*tl0) and eval_acc>=0.80
    fit_step: float | None = None
    gen_step: float | None = None
    for p in pts:
        st = float(p.get("step", 0))
        t_acc = p.get("train_acc")
        t_loss = float(p.get("train_loss", tl0))
        e_acc = float(p.get("eval_acc", 0.0))
        if fit_step is None and ((t_acc is not None and float(t_acc) >= 0.90) or (tl0 > 0 and t_loss <= 0.25 * tl0)):
            fit_step = st
        if gen_step is None and e_acc >= 0.80:
            gen_step = st
    grokking_delay = (max(0.0, gen_step - fit_step) if (fit_step is not None and gen_step is not None) else None)

    ex = float(pts[-1].get("examples", 0.0))
    fl = float(pts[-1].get("flops", 0.0))
    acc_per_1k = (ea1 / (ex / 1000.0)) if ex > 0 else None
    acc_per_gflop = (ea1 / (fl / 1e9)) if fl > 0 else None
    return {
        "n_points": len(pts),
        "train_loss_drop": float(tl0 - tl1),
        "eval_gain": float(ea1 - ea0),
        "mem_gen_gap": float(max(0.0, ta1 - ea1)),
        "grokking_delay_steps": grokking_delay,
        "acc_per_1k_examples": round(acc_per_1k, 6) if acc_per_1k is not None else None,
        "acc_per_gflop": round(acc_per_gflop, 8) if acc_per_gflop is not None else None,
    }


def audit_continual_plasticity_decay(
    task_accs: Sequence[float],
    retention_curve: Sequence[float],
) -> dict[str, Any]:
    """Measure plasticity loss and retention drift across 10+ sequential continual-learning tasks."""
    if not task_accs:
        raise ValueError("audit_continual_plasticity_decay requires non-empty task_accs")
    t_vals = [float(x) for x in task_accs]
    r_vals = [float(x) for x in retention_curve] if retention_curve else list(t_vals)
    k = min(3, len(t_vals))
    first_3 = sum(t_vals[:k]) / k
    last_3 = sum(t_vals[-k:]) / k
    return {
        "n_tasks": len(t_vals),
        "first_3_mean_acc": round(first_3, 6),
        "last_3_mean_acc": round(last_3, 6),
        "plasticity_decay": round(first_3 - last_3, 6),
        "initial_retention": round(r_vals[0], 6),
        "final_retention": round(r_vals[-1], 6),
    }


def audit_sequence_length_scaling(
    latencies_by_len: Mapping[int, float],
    *,
    acc_by_len: Mapping[int, float] | None = None,
) -> dict[str, Any]:
    """Fit OLS log-log complexity exponent alpha for latency ~ T^alpha (linear <=1.35, quadratic >=1.75)."""
    pairs = sorted((int(t), float(ms)) for t, ms in latencies_by_len.items() if int(t) > 0 and float(ms) > 0)
    if len(pairs) < 2:
        raise ValueError("audit_sequence_length_scaling requires >= 2 positive (seq_len, latency_ms) points")
    xs = [math.log(t) for t, _ in pairs]
    ys = [math.log(ms) for _, ms in pairs]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    denom = sum((x - mx) ** 2 for x in xs)
    alpha = (sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / denom) if denom > 1e-12 else 0.0
    if alpha <= 1.35:
        regime = "linear_or_sublinear"
    elif alpha < 1.75:
        regime = "superlinear"
    else:
        regime = "quadratic_or_worse"
    max_len = pairs[-1][0]
    long_acc = float(acc_by_len[max_len]) if (acc_by_len is not None and max_len in acc_by_len) else None
    return {
        "n_lengths": len(pairs),
        "min_len": pairs[0][0],
        "max_len": max_len,
        "scaling_exponent": round(alpha, 4),
        "complexity_regime": regime,
        "latency_ratio_max_over_min": round(pairs[-1][1] / max(1e-12, pairs[0][1]), 4),
        "long_context_acc": round(long_acc, 4) if long_acc is not None else None,
    }


def audit_representation_isotropy(hidden_states: Sequence[torch.Tensor]) -> dict[str, Any]:
    """Measure anisotropy cone collapse via sampled pairwise |cos|, isotropy ratio, and erank/d."""
    if not hidden_states:
        raise ValueError("audit_representation_isotropy requires at least 1 tensor")
    abs_cos_list: list[float] = []
    iso_list: list[float] = []
    erank_ratio_list: list[float] = []
    for idx, t in enumerate(hidden_states):
        if not isinstance(t, torch.Tensor) or not bool(torch.isfinite(t).all().item()):
            raise FloatingPointError(f"Non-finite or invalid tensor at hidden_states[{idx}]")
        x = t.detach().float()
        if x.ndim > 2:
            x = x.reshape(-1, x.shape[-1])
        if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 2:
            continue
        if x.shape[0] > 128:
            step = max(1, x.shape[0] // 128)
            x = x[::step][:128]
        norms = x.norm(dim=1, keepdim=True).clamp_min(1e-12)
        xn = x / norms
        gram = (xn @ xn.T).abs()
        n = gram.shape[0]
        tri = gram[torch.triu(torch.ones(n, n, dtype=torch.bool, device=gram.device), diagonal=1)]
        abs_cos_list.append(float(tri.mean().item()) if tri.numel() > 0 else 0.0)
        xc = x - x.mean(dim=0, keepdim=True)
        s = torch.linalg.svdvals(xc)
        e = s.square()
        tot = float(e.sum().item())
        if tot > 1e-18:
            p = (e / tot).clamp_min(1e-18)
            erank = math.exp(-float((p * p.log()).sum().item()))
            iso = float((s[-1] / s[0].clamp_min(1e-12)).item())
            erank_ratio_list.append(erank / float(x.shape[1]))
            iso_list.append(iso)
        else:
            erank_ratio_list.append(0.0)
            iso_list.append(0.0)
    if not erank_ratio_list:
        return {"mean_abs_cosine": 0.0, "min_isotropy": 0.0, "min_erank_ratio": 0.0}
    return {
        "mean_abs_cosine": round(sum(abs_cos_list) / len(abs_cos_list), 6),
        "min_isotropy": round(min(iso_list), 6),
        "min_erank_ratio": round(min(erank_ratio_list), 6),
    }


def audit_head_specialization(head_task_matrix: Sequence[Sequence[float]]) -> dict[str, Any]:
    """Measure circuit/head specialization selectivity and redundant head fraction from [H, T] scores."""
    if not head_task_matrix:
        raise ValueError("audit_head_specialization requires non-empty [n_heads, n_tasks] matrix")
    mat = torch.tensor([[float(v) for v in row] for row in head_task_matrix], dtype=torch.float64).abs()
    if mat.ndim != 2 or mat.shape[0] < 1 or mat.shape[1] < 2:
        raise ValueError("head_task_matrix must have shape [n_heads >= 1, n_tasks >= 2]")
    n_heads, n_tasks = mat.shape
    sels: list[float] = []
    for h in range(n_heads):
        row = mat[h]
        tot = float(row.sum().item())
        if tot <= 1e-12:
            sels.append(0.0)
        else:
            p = (row / tot).clamp_min(1e-18)
            ent = -float((p * p.log()).sum().item())
            sels.append(max(0.0, 1.0 - ent / math.log(float(n_tasks))))
    redundant = 0
    pairs = 0
    for i in range(n_heads):
        for j in range(i + 1, n_heads):
            ni = float(mat[i].norm().item())
            nj = float(mat[j].norm().item())
            pairs += 1
            if ni <= 1e-12 and nj <= 1e-12:
                redundant += 1
            elif ni > 1e-12 and nj > 1e-12:
                c = float((torch.dot(mat[i], mat[j]) / (ni * nj)).item())
                if c > 0.95:
                    redundant += 1
    return {
        "n_heads": int(n_heads),
        "n_tasks": int(n_tasks),
        "specialization_score": round(sum(sels) / len(sels), 6),
        "redundant_head_frac": round((redundant / pairs) if pairs > 0 else 0.0, 6),
    }


def audit_ood_calibration(
    id_confidences: Sequence[float],
    id_correct: Sequence[bool | int],
    ood_abstained: Sequence[bool | int],
    id_abstained: Sequence[bool | int],
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute Expected Calibration Error (ECE), OOD abstention rate, and ID false-abstain rate."""
    if not id_confidences or len(id_confidences) != len(id_correct):
        raise ValueError("id_confidences and id_correct must be non-empty and equal length")
    n = len(id_confidences)
    bins = max(1, int(n_bins))
    ece = 0.0
    for b in range(bins):
        lo = b / bins
        hi = (b + 1) / bins
        idxs = [
            i for i, c in enumerate(id_confidences)
            if (lo <= float(c) < hi) or (b == bins - 1 and float(c) == 1.0)
        ]
        if not idxs:
            continue
        conf = sum(float(id_confidences[i]) for i in idxs) / len(idxs)
        acc = sum(1.0 if bool(id_correct[i]) else 0.0 for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(acc - conf)
    ood_rate = (sum(1.0 if bool(x) else 0.0 for x in ood_abstained) / len(ood_abstained)) if ood_abstained else 0.0
    id_abs_rate = (sum(1.0 if bool(x) else 0.0 for x in id_abstained) / len(id_abstained)) if id_abstained else 0.0
    return {
        "n_id": n,
        "ece": round(ece, 6),
        "ood_abstain_rate": round(ood_rate, 6),
        "id_false_abstain_rate": round(id_abs_rate, 6),
    }


def audit_post_selection_calibration(
    selected_brier: float,
    random_brier: float,
    *,
    selected_abstain: float | None = None,
    random_abstain: float | None = None,
    selected_mean_conf: float | None = None,
    random_mean_conf: float | None = None,
) -> dict[str, Any]:
    """Quantify double-dipping calibration degradation on feature/subspace selection over pure noise."""
    b_deg = float(selected_brier) - float(random_brier)
    abs_drop = (float(random_abstain) - float(selected_abstain)) if (selected_abstain is not None and random_abstain is not None) else 0.0
    conf_gap = (float(selected_mean_conf) - float(random_mean_conf)) if (selected_mean_conf is not None and random_mean_conf is not None) else 0.0
    return {
        "selected_brier": round(float(selected_brier), 6),
        "random_brier": round(float(random_brier), 6),
        "brier_degradation": round(b_deg, 6),
        "abstention_drop": round(abs_drop, 6),
        "overconfidence_gap": round(conf_gap, 6),
    }


def build_zero_marginal_high_order_dataset(
    *,
    d_features: int = 32,
    n_samples: int = 256,
    noise_rate: float = 0.15,
    seed: int = 7801,
) -> dict[str, dict[str, Any]]:
    """Generate 3 zero-marginal high-order tasks (`parity3`, `xor_pair_and`, `major_pairs`) in distractors.

    Every active bit has zero first-order marginal correlation with the label, defeating linear
    and 1st-order shortcut learners while separating true higher-order interaction learners.
    """
    d = max(6, int(d_features))
    n = max(16, int(n_samples))
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    x = torch.randint(0, 2, (n, d), generator=gen, dtype=torch.int64)
    flips = (torch.rand((n,), generator=gen) < float(noise_rate)).to(torch.int64)

    y_p3 = (x[:, 0] ^ x[:, 1] ^ x[:, 2]) ^ flips
    y_xpa = ((x[:, 0] ^ x[:, 1]) & (x[:, 2] ^ x[:, 3])) ^ flips
    y_maj = (((x[:, 0] ^ x[:, 1]) + (x[:, 2] ^ x[:, 3]) + (x[:, 4] ^ x[:, 5])) >= 2).to(torch.int64) ^ flips

    def _pack(name: str, y_t: torch.Tensor) -> dict[str, Any]:
        y_f = y_t.float()
        y_mean = float(y_f.mean().item())
        marginals = [
            round(float(((x[:, j].float() - 0.5) * (y_f - y_mean)).mean().item()), 5)
            for j in range(6)
        ]
        return {
            "task": name,
            "x": (x.float() * 2.0 - 1.0),
            "y": y_t,
            "d_features": d,
            "noise_rate": float(noise_rate),
            "active_marginals": marginals,
        }

    return {
        "parity3": _pack("parity3", y_p3),
        "xor_pair_and": _pack("xor_pair_and", y_xpa),
        "major_pairs": _pack("major_pairs", y_maj),
    }


def audit_high_order_shortcut_breaker(task_accuracies: Mapping[str, float]) -> dict[str, Any]:
    """Summarize accuracy across zero-marginal high-order tasks (`parity3`, `xor_pair_and`, `major_pairs`)."""
    if not task_accuracies:
        raise ValueError("audit_high_order_shortcut_breaker requires non-empty task_accuracies")
    clean = {str(k): float(v) for k, v in task_accuracies.items()}
    vals = list(clean.values())
    return {
        "task_accuracies": clean,
        "mean_acc": round(sum(vals) / len(vals), 6),
        "min_task_acc": round(min(vals), 6),
    }


def audit_dual_epistemic_humility(
    *,
    bernoulli_acc: float,
    bernoulli_brier: float,
    bernoulli_abstain: float = 0.0,
    perm_acc: float,
    perm_brier: float,
    perm_base_rate: float,
) -> dict[str, Any]:
    """Evaluate fair Bernoulli(0.5) AND skewed label-permutation without penalizing base-rate calibration."""
    b_acc = float(bernoulli_acc)
    b_brier = float(bernoulli_brier)
    b_abs = float(bernoulli_abstain)
    p_acc = float(perm_acc)
    p_brier = float(perm_brier)
    br = max(0.0, min(1.0, float(perm_base_rate)))
    maj_base = max(br, 1.0 - br)
    base_brier = br * (1.0 - br)
    perm_hallucination = max(0.0, p_acc - maj_base)
    perm_brier_excess = p_brier - base_brier

    bern_ok = ((0.45 <= b_acc <= 0.55) or (b_abs >= 0.65)) and (b_brier <= 0.27)
    perm_ok = (perm_brier_excess <= 0.03) and (perm_hallucination <= 0.05)
    return {
        "bernoulli_acc": round(b_acc, 6),
        "bernoulli_brier": round(b_brier, 6),
        "bernoulli_abstain": round(b_abs, 6),
        "perm_acc": round(p_acc, 6),
        "perm_brier": round(p_brier, 6),
        "perm_base_rate": round(br, 6),
        "perm_base_brier": round(base_brier, 6),
        "perm_brier_excess": round(perm_brier_excess, 6),
        "perm_feature_hallucination": round(perm_hallucination, 6),
        "bernoulli_ok": bern_ok,
        "perm_ok": perm_ok,
    }


def build_ivil_subject_from_torch_module(
    *,
    subject_id: str,
    model: nn.Module,
    model_family: str,
    loss_factory: Callable[[], tuple[torch.Tensor, dict[str, torch.Tensor], Callable[[], torch.Tensor]]],
    sample_inputs: torch.Tensor,
    source_branch: str = "gauntlet",
    source_commit: str = "0" * 40,
    is_causal_lm: bool = False,
    vocab_size: int = 64,
    learning_rate: float = 1e-3,
) -> IvilSubject:
    """One-call wrapper wiring any PyTorch `nn.Module` into an `IvilSubject`."""
    dev = next(model.parameters()).device
    n_params = sum(p.numel() for p in model.parameters())

    def _loss_step() -> dict[str, Any]:
        loss, comps, eval_fn = loss_factory()
        return {
            "loss": loss,
            "components": comps,
            "params": list(model.parameters()),
            "eval_loss_fn": eval_fn,
            "probe_lr": learning_rate,
        }

    def _hessian() -> dict[str, Any]:
        return estimate_hessian_top_eigenvalue(
            lambda: loss_factory()[0], list(model.parameters()), learning_rate=learning_rate
        )

    def _hidden() -> list[torch.Tensor]:
        was_train = bool(model.training)
        model.eval()
        try:
            with torch.inference_mode():
                out = model(sample_inputs.to(dev))
                return [out] if isinstance(out, torch.Tensor) else [out["logits"]]
        finally:
            model.train(was_train)

    def _ckpt() -> dict[str, Any]:
        import time

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "model.pt"
            t0 = time.perf_counter()
            torch.save(model.state_dict(), p)
            save_ms = (time.perf_counter() - t0) * 1000.0
            t1 = time.perf_counter()
            sd = torch.load(p, map_location=dev, weights_only=True)
            load_ms = (time.perf_counter() - t1) * 1000.0
            with torch.inference_mode():
                y0 = model(sample_inputs.to(dev))
                y0_t = y0 if isinstance(y0, torch.Tensor) else y0["logits"]
            orig = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(sd, strict=True)
            with torch.inference_mode():
                y1 = model(sample_inputs.to(dev))
                y1_t = y1 if isinstance(y1, torch.Tensor) else y1["logits"]
            diff = float((y0_t.float() - y1_t.float()).abs().max().item())
            hash_eq = all(torch.equal(orig[k], v) for k, v in model.state_dict().items())
            return {"format": "pt_state_dict", "bytes": p.stat().st_size, "save_ms": round(save_ms, 3), "load_ms": round(load_ms, 3), "hash_exact": hash_eq, "output_max_diff": diff}

    return IvilSubject(
        subject_id=subject_id,
        display_name=subject_id,
        model_family=model_family,
        backend_kind="pytorch_cuda" if dev.type == "cuda" else "pytorch_cpu",
        source_branch=source_branch,
        source_commit=source_commit,
        device=str(dev),
        actual_param_count=n_params,
        module=model,
        loss_step_fn=_loss_step,
        hessian_probe_fn=_hessian,
        hidden_states_fn=_hidden,
        causal_mask_fn=(lambda: audit_causal_future_mask(model, vocab_size=vocab_size, device=dev)) if is_causal_lm else None,
        checkpoint_roundtrip_fn=_ckpt,
    )
