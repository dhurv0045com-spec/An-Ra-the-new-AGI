"""Reusable, model-agnostic first-principles algorithm & architecture diagnostics for GAUNTLET IVIL."""

from __future__ import annotations

import math
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from gauntlet.ivil.contracts import IvilSubject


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
) -> dict[str, Any]:
    """Matrix-free Pearlmutter Hessian-vector product power iteration (`λ_max`) & Hutchinson trace.

    Computes the dominant curvature eigenvalue without materializing the Hessian matrix,
    reporting the Edge-of-Stability bound `eta * lambda_max < 2.0`.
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
    model: nn.Module,
    *,
    seq_len: int = 16,
    vocab_size: int = 64,
    device: str | torch.device = "cpu",
    seed: int = 31,
) -> dict[str, Any]:
    """Perturb future tokens `t >= seq_len // 2` and verify zero leak into past logits."""
    dev = torch.device(device)
    was_train = bool(model.training)
    model.eval()
    cut = max(1, int(seq_len) // 2)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    x1 = torch.randint(0, int(vocab_size), (2, int(seq_len)), generator=gen, dtype=torch.long).to(dev)
    x2 = x1.clone()
    x2[:, cut:] = (x1[:, cut:] + 1 + torch.randint(0, max(1, int(vocab_size) - 1), (2, int(seq_len) - cut), generator=gen).to(dev)) % int(vocab_size)
    try:
        with torch.inference_mode():
            y1 = model(x1)
            y2 = model(x2)
    finally:
        model.train(was_train)
    if not isinstance(y1, torch.Tensor) or not isinstance(y2, torch.Tensor) or y1.ndim < 3:
        raise ValueError("Model forward must return [B, T, V] logits tensor for causal mask audit")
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
