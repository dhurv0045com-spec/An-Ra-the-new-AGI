"""28 First-Principles GAUNTLET IVIL Probes across Algorithm, Architecture, Cognition & Infra."""

from __future__ import annotations

import contextlib
import math
import random
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
from torch.nn import functional as F

from gauntlet.ivil.contracts import (
    IvilContractError,
    IvilProbeResult,
    IvilProbeSpec,
    IvilStatus,
    IvilSubject,
)
from gauntlet.v4.tasks import (
    build_compositional_tasks,
    build_fewshot_tasks,
    build_four_view_counterfactual_tasks,
    build_memory_revision_tasks,
    build_relational_tasks,
)

# ---------------------------------------------------------------------------
# Strict numeric & structural helpers
# ---------------------------------------------------------------------------


def _req_finite(mapping: Mapping[str, Any], key: str, probe_id: str) -> float:
    if key not in mapping:
        raise IvilContractError("MISSING_FIELD", f"Missing required field {key!r}", probe_id=probe_id)
    val = mapping[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise IvilContractError("BAD_FIELD_TYPE", f"Field {key!r} must be numeric, got {type(val).__name__}", probe_id=probe_id)
    fv = float(val)
    if not math.isfinite(fv):
        raise IvilContractError("NON_FINITE_VALUE", f"Field {key!r} is non-finite: {val!r}", probe_id=probe_id)
    return fv


def _pass(
    spec: IvilProbeSpec,
    subj: IvilSubject,
    metric: str,
    value: float | None,
    *,
    threshold: str | None = None,
    submetrics: dict[str, Any] | None = None,
    reason: str | None = None,
    agi_infra_signal: str | None = None,
) -> IvilProbeResult:
    return IvilProbeResult(
        probe_id=spec.probe_id,
        pillar=spec.pillar,
        subject_id=subj.subject_id,
        status=IvilStatus.PASS,
        primary_metric=metric,
        value=round(float(value), 8) if isinstance(value, (int, float)) and math.isfinite(float(value)) else None,
        threshold=threshold,
        submetrics=dict(submetrics or {}),
        reason=reason,
        agi_infra_signal=agi_infra_signal,
    )


def _fail(
    spec: IvilProbeSpec,
    subj: IvilSubject,
    metric: str,
    value: float | None,
    *,
    threshold: str | None = None,
    code: str,
    subsystem: str,
    detail: str,
    submetrics: dict[str, Any] | None = None,
    agi_infra_signal: str | None = None,
) -> IvilProbeResult:
    return IvilProbeResult(
        probe_id=spec.probe_id,
        pillar=spec.pillar,
        subject_id=subj.subject_id,
        status=IvilStatus.FAIL,
        primary_metric=metric,
        value=round(float(value), 8) if isinstance(value, (int, float)) and math.isfinite(float(value)) else None,
        threshold=threshold,
        submetrics=dict(submetrics or {}),
        reason=detail,
        root_cause={
            "code": code,
            "subsystem": subsystem,
            "detail": detail,
        },
        agi_infra_signal=agi_infra_signal,
    )


def _unsup(spec: IvilProbeSpec, subj: IvilSubject, reason: str) -> IvilProbeResult:
    return IvilProbeResult(
        probe_id=spec.probe_id,
        pillar=spec.pillar,
        subject_id=subj.subject_id,
        status=IvilStatus.UNSUPPORTED,
        primary_metric="score",
        reason=reason,
    )


def _effective_rank_and_isotropy(mat: torch.Tensor) -> tuple[float, float, float]:
    """Compute effective rank exp(H(s^2)), isotropy ratio s_min/s_max, and top-1 energy share."""
    x = mat.detach().float()
    if x.ndim > 2:
        x = x.reshape(-1, x.shape[-1])
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 2:
        return 1.0, 0.0, 1.0
    xc = x - x.mean(dim=0, keepdim=True)
    if float(xc.norm().item()) < 1e-12:
        return 0.0, 0.0, 1.0
    s = torch.linalg.svdvals(xc)
    e = s.square()
    tot = float(e.sum().item())
    if tot <= 1e-18:
        return 0.0, 0.0, 1.0
    p = (e / tot).clamp_min(1e-18)
    ent = -float((p * p.log()).sum().item())
    erank = math.exp(ent)
    iso = float((s[-1] / s[0].clamp_min(1e-12)).item())
    top1 = float((e[0] / tot).item())
    return erank, iso, top1


def _score_choice_panel(
    score_fn: Callable[[list[str], list[list[str]]], list[dict[str, float]]],
    cases: Sequence[Any],
    *,
    probe_id: str,
) -> list[dict[str, Any]]:
    prompts = [f"TASK:{c.family}\nFACTS:{'; '.join(f'{k}={v}' for k, v in sorted(c.facts.items()))}\nQUERY:{c.query}\nOUTPUT:" for c in cases]
    # Deterministically shuffle candidate order per case so tied/zeroed logits or index-0 bias cannot score 1.0.
    cands_list: list[list[str]] = []
    for idx, c in enumerate(cases):
        shuffled = list(c.candidates)
        random.Random(f"{probe_id}:{c.case_id}:{idx}").shuffle(shuffled)
        cands_list.append(shuffled)
    outs = score_fn(prompts, cands_list)
    if not isinstance(outs, list) or len(outs) != len(cases):
        raise IvilContractError("BAD_CHOICE_OUTPUT", f"Expected list of {len(cases)} dicts, got {type(outs).__name__}", probe_id=probe_id)
    rows: list[dict[str, Any]] = []
    for c, shuffled, sc in zip(cases, cands_list, outs, strict=True):
        if not isinstance(sc, Mapping) or not sc:
            raise IvilContractError("BAD_CHOICE_SCORES", f"Empty or invalid score dict for {c.case_id}", probe_id=probe_id)
        clean: dict[str, float] = {}
        for cand in shuffled:
            if cand not in sc:
                raise IvilContractError("MISSING_CANDIDATE", f"Missing score for {cand!r}", probe_id=probe_id)
            v = sc[cand]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise IvilContractError("NON_FINITE_SCORE", f"Invalid score {v!r} for {cand!r}", probe_id=probe_id)
            clean[cand] = float(v)
        vals = list(clean.values())
        is_tie = len(vals) >= 2 and (max(vals) - min(vals)) <= 1e-12
        chosen = max(shuffled, key=lambda k: clean[k])
        rows.append(
            {
                "case": c,
                "chosen": chosen,
                "is_tie": is_tie,
                "correct": (False if is_tie else (chosen == str(c.gold))),
                "scores": clean,
            }
        )
    return rows


def _tie_rate(rows: Sequence[Mapping[str, Any]]) -> float:
    return round(sum(1 for r in rows if r.get("is_tie")) / max(1, len(rows)), 4)


# ---------------------------------------------------------------------------
# Pillar 1: Algorithm & Training Loss (IVIL-ALG01 .. IVIL-ALG05)
# ---------------------------------------------------------------------------


def _enter_backward_ctx(bundle: Mapping[str, Any]) -> contextlib.AbstractContextManager[Any]:
    """Return caller-supplied `backward_ctx()` factory if present (fixes grad_checkpointing + SDPA)."""
    bctx = bundle.get("backward_ctx")
    if callable(bctx):
        return bctx()
    return contextlib.nullcontext()


def _probe_alg01_fd_grad(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.native_selftest_fn is not None:
        st = subj.native_selftest_fn()
        if not isinstance(st, Mapping):
            raise IvilContractError("BAD_SELFTEST", "native_selftest_fn must return a Mapping", probe_id=spec.probe_id)
        min_cos = _req_finite(st, "min_cos", spec.probe_id)
        sub = {k: v for k, v in st.items()}
        if min_cos < 0.995:
            return _fail(
                spec, subj, "min_grad_cosine", min_cos, threshold=">= 0.995",
                code="ANALYTIC_BPTT_GRAD_MISMATCH", subsystem="native_bptt",
                detail=f"Native analytic BPTT min cosine {min_cos:.6f} < 0.995 vs central finite differences.",
                submetrics=sub,
            )
        return _pass(
            spec, subj, "min_grad_cosine", min_cos, threshold=">= 0.995",
            submetrics=sub,
            agi_infra_signal=f"Hand-written native BPTT verified to min_cos={min_cos:.6f}",
        )
    if subj.loss_step_fn is None:
        return _unsup(spec, subj, "No loss_step_fn or native_selftest_fn provided.")

    bundle = subj.loss_step_fn()
    if not isinstance(bundle, Mapping) or "loss" not in bundle or "params" not in bundle:
        raise IvilContractError("BAD_LOSS_BUNDLE", "loss_step_fn must return Mapping with 'loss' and 'params'", probe_id=spec.probe_id)
    loss = bundle["loss"]
    params = [p for p in bundle["params"] if p.requires_grad]
    if not isinstance(loss, torch.Tensor) or not bool(torch.isfinite(loss).all().item()):
        raise IvilContractError("NON_FINITE_LOSS", "Loss tensor is non-finite or not a Tensor", probe_id=spec.probe_id)
    if not params:
        raise IvilContractError("NO_TRAINABLE_PARAMS", "No requires_grad parameters returned", probe_id=spec.probe_id)

    for p in params:
        if p.grad is not None:
            p.grad = None
    with _enter_backward_ctx(bundle):
        loss.backward()

    cos_list: list[float] = []
    per_param: dict[str, float] = {}
    snr_skipped: list[str] = []
    eval_loss_fn = bundle.get("eval_loss_fn")
    loss_val = float(loss.detach().item())
    loss_scale = max(1.0, abs(loss_val))
    mode = "directional_rademacher_fd"

    if callable(eval_loss_fn):
        best_fallback: tuple[float, int, torch.Tensor, torch.Tensor, float] | None = None
        for p_idx, p in enumerate(params[:4]):
            if p.grad is None:
                cos_list.append(0.0)
                per_param[f"p{p_idx}"] = 0.0
                continue
            g_flat = p.grad.detach().double().reshape(-1)
            p_flat = p.data.reshape(-1)
            g_norm = float(g_flat.norm().item())
            ulp = 1.1920929e-7 if p.dtype == torch.float32 else 2.220446e-16
            target_dl = (5e-3 if p.dtype == torch.float32 else 1e-5) * loss_scale
            delta = max(1e-5, min(2e-3 if p.dtype == torch.float32 else 1e-5, target_dl / max(2.0 * g_norm, 1e-8)))
            if best_fallback is None or g_norm > best_fallback[0]:
                best_fallback = (g_norm, p_idx, p_flat, g_flat, delta)
            if g_norm * delta < 50.0 * ulp * loss_scale:
                snr_skipped.append(f"p{p_idx}")
                continue
            n = g_flat.numel()
            ag_v: list[float] = []
            fd_v: list[float] = []
            orig_data = p_flat.detach().clone()
            with torch.no_grad(), _enter_backward_ctx(bundle):
                for j in range(4):
                    gen = torch.Generator(device="cpu").manual_seed(4101 + p_idx * 97 + j)
                    r = (torch.randint(0, 2, (n,), generator=gen, dtype=torch.int8) * 2 - 1).to(device=p.device, dtype=torch.float64)
                    d_ag = float(torch.dot(g_flat, r).item())
                    r_cast = r.to(dtype=p.dtype)
                    p_flat.copy_(orig_data + delta * r_cast)
                    lp = float(eval_loss_fn().item())
                    p_flat.copy_(orig_data - delta * r_cast)
                    lm = float(eval_loss_fn().item())
                    p_flat.copy_(orig_data)
                    d_fd = (lp - lm) / (2.0 * delta)
                    ag_v.append(d_ag)
                    fd_v.append(d_fd)
            ag_t = torch.tensor(ag_v, dtype=torch.float64)
            fd_t = torch.tensor(fd_v, dtype=torch.float64)
            if float(ag_t.norm().item()) < 1e-12 and float(fd_t.norm().item()) < 1e-12:
                continue
            cos = float(F.cosine_similarity(ag_t.unsqueeze(0), fd_t.unsqueeze(0)).item()) if (ag_t.norm() > 0 and fd_t.norm() > 0) else 0.0
            cos_list.append(cos)
            per_param[f"p{p_idx}"] = round(cos, 6)

        if not cos_list and best_fallback is not None and best_fallback[0] > 0.0:
            # All checked tensors were low-SNR; evaluate the highest-norm tensor directly
            _, p_idx, p_flat, g_flat, delta = best_fallback
            n = g_flat.numel()
            ag_v, fd_v = [], []
            orig_data = p_flat.detach().clone()
            with torch.no_grad(), _enter_backward_ctx(bundle):
                for j in range(4):
                    gen = torch.Generator(device="cpu").manual_seed(4101 + p_idx * 97 + j)
                    r = (torch.randint(0, 2, (n,), generator=gen, dtype=torch.int8) * 2 - 1).to(device=p_flat.device, dtype=torch.float64)
                    ag_v.append(float(torch.dot(g_flat, r).item()))
                    r_cast = r.to(dtype=p_flat.dtype)
                    p_flat.copy_(orig_data + delta * r_cast)
                    lp = float(eval_loss_fn().item())
                    p_flat.copy_(orig_data - delta * r_cast)
                    lm = float(eval_loss_fn().item())
                    p_flat.copy_(orig_data)
                    fd_v.append((lp - lm) / (2.0 * delta))
            ag_t = torch.tensor(ag_v, dtype=torch.float64)
            fd_t = torch.tensor(fd_v, dtype=torch.float64)
            cos = float(F.cosine_similarity(ag_t.unsqueeze(0), fd_t.unsqueeze(0)).item()) if (ag_t.norm() > 0 and fd_t.norm() > 0) else 0.0
            cos_list.append(cos)
            per_param[f"p{p_idx}"] = round(cos, 6)
    else:
        mode = "grad_connectivity_only"
        norms = [float(p.grad.detach().float().norm().item()) if p.grad is not None else 0.0 for p in params]
        cos_list.append(1.0 if any(n > 0 for n in norms) else 0.0)
        per_param["mode"] = mode

    min_cos = min(cos_list) if cos_list else 0.0
    sub = {
        "mode": mode,
        "min_cos": round(min_cos, 6),
        "checked_params": per_param,
        "snr_skipped_params": snr_skipped,
        "loss_val": round(loss_val, 6),
    }
    if not cos_list or min_cos < 0.990:
        return _fail(
            spec, subj, "min_grad_cosine", min_cos, threshold=">= 0.990",
            code="GRAD_FINITE_DIFF_MISMATCH", subsystem="autograd_loss",
            detail=f"Autograd vs directional Rademacher FD min cosine {min_cos:.6f} < 0.990 (mode={mode}).",
            submetrics=sub,
        )
    return _pass(spec, subj, "min_grad_cosine", min_cos, threshold=">= 0.990", submetrics=sub)


def _probe_alg02_loss_descent(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.loss_step_fn is None:
        return _unsup(spec, subj, "No loss_step_fn provided.")
    b = subj.loss_step_fn()
    if not isinstance(b, Mapping) or "loss" not in b or "params" not in b:
        raise IvilContractError("BAD_LOSS_BUNDLE", "loss_step_fn must return 'loss' and 'params'", probe_id=spec.probe_id)
    loss = b["loss"]
    params = [p for p in b["params"] if p.requires_grad]
    eval_loss_fn = b.get("eval_loss_fn")
    components = dict(b.get("components") or {})
    if not isinstance(loss, torch.Tensor) or not bool(torch.isfinite(loss).all().item()):
        raise IvilContractError("NON_FINITE_LOSS", "Non-finite training loss detected", probe_id=spec.probe_id)
    loss0 = float(loss.detach().item())
    for p in params:
        if p.grad is not None:
            p.grad = None
    with _enter_backward_ctx(b):
        loss.backward()

    # Check gradient finiteness and first-order descent property: L(w - eta * g) < L(w)
    g_sq = 0.0
    for p in params:
        if p.grad is not None:
            if not bool(torch.isfinite(p.grad).all().item()):
                return _fail(
                    spec, subj, "loss_descent_delta", 0.0, threshold="< 0",
                    code="NON_FINITE_GRADIENT", subsystem="training_loss",
                    detail="Backward pass produced NaN or Inf gradient.",
                )
            g_sq += float(p.grad.detach().float().pow(2).sum().item())
    g_norm = math.sqrt(g_sq)
    if g_norm <= 1e-12:
        return _fail(
            spec, subj, "loss_descent_delta", 0.0, threshold="< 0",
            code="ZERO_GRADIENT_PLATEAU", subsystem="training_loss",
            detail="Global gradient norm is ~0; parameter update cannot descend loss.",
        )

    w_norm = math.sqrt(sum(float(p.data.detach().float().pow(2).sum().item()) for p in params)) or 1.0
    lr = float(b.get("probe_lr", 1e-3))
    loss1 = loss0 - lr * g_sq
    mode = "first_order_taylor"
    if callable(eval_loss_fn):
        saved = [p.data.detach().clone() for p in params]
        with torch.no_grad():
            for p in params:
                if p.grad is not None:
                    p.data.add_(p.grad, alpha=-lr)
            loss1 = float(eval_loss_fn().item())
            for p, old in zip(params, saved, strict=True):
                p.data.copy_(old)
        mode = "exact_step_eval"

    delta = loss1 - loss0
    comp_clean = {str(k): round(float(v.detach().item() if isinstance(v, torch.Tensor) else v), 6) for k, v in components.items()}
    comp_max = max((abs(v) for v in comp_clean.values()), default=0.0)
    comp_sum = sum(abs(v) for v in comp_clean.values()) or 1.0
    dom_ratio = (comp_max / comp_sum) if comp_clean else 0.0
    update_ratio = (lr * g_norm) / w_norm

    sub = {
        "loss_before": round(loss0, 6),
        "loss_after": round(loss1, 6),
        "delta": round(delta, 8),
        "grad_norm": round(g_norm, 6),
        "update_to_weight_ratio": round(update_ratio, 8),
        "components": comp_clean,
        "component_dominance": round(dom_ratio, 4),
        "mode": mode,
    }
    if not math.isfinite(loss1) or delta >= 0.0:
        return _fail(
            spec, subj, "loss_descent_delta", delta, threshold="< 0",
            code="LOSS_NON_DESCENDING", subsystem="optimization_landscape",
            detail=f"Stepping opposite gradient failed to reduce loss: {loss0:.6f} -> {loss1:.6f} (delta={delta:+.6f}).",
            submetrics=sub,
        )
    return _pass(spec, subj, "loss_descent_delta", delta, threshold="< 0", submetrics=sub)


def _probe_alg03_grad_geometry(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.loss_step_fn is None:
        return _unsup(spec, subj, "No loss_step_fn provided.")
    b = subj.loss_step_fn()
    loss = b["loss"]
    params = [p for p in b["params"] if p.requires_grad]
    for p in params:
        if p.grad is not None:
            p.grad = None
    with _enter_backward_ctx(b):
        loss.backward()

    dead = 0
    layer_norms: dict[str, float] = {}
    eranks: list[float] = []
    for idx, p in enumerate(params):
        if p.grad is None:
            dead += 1
            layer_norms[f"p{idx}"] = 0.0
            continue
        g = p.grad.detach().float()
        if not bool(torch.isfinite(g).all().item()):
            raise IvilContractError("NON_FINITE_GRAD", f"Parameter p{idx} has non-finite gradient", probe_id=spec.probe_id)
        gn = float(g.norm().item())
        layer_norms[f"p{idx}"] = round(gn, 6)
        if gn < 1e-10:
            dead += 1
        elif g.ndim >= 2 and min(g.shape[-2], g.shape[-1]) >= 2:
            er, _, _ = _effective_rank_and_isotropy(g.reshape(-1, g.shape[-1]))
            eranks.append(er)

    dead_frac = dead / max(1, len(params))
    mean_erank = sum(eranks) / len(eranks) if eranks else 1.0
    nz_norms = [v for v in layer_norms.values() if v > 0]
    vanish_ratio = (min(nz_norms) / max(nz_norms)) if len(nz_norms) >= 2 else 1.0
    sub = {
        "n_params_tensors": len(params),
        "dead_param_frac": round(dead_frac, 4),
        "mean_grad_erank": round(mean_erank, 4),
        "min_over_max_layer_norm": round(vanish_ratio, 6),
        "layer_norms_sample": dict(list(layer_norms.items())[:12]),
    }
    if dead_frac >= 0.25:
        return _fail(
            spec, subj, "dead_param_frac", dead_frac, threshold="< 0.25",
            code="DEAD_GRADIENT_PATHWAYS", subsystem="gradient_flow",
            detail=f"{dead}/{len(params)} ({dead_frac:.1%}) parameter tensors received zero/dead gradients.",
            submetrics=sub,
        )
    return _pass(spec, subj, "mean_grad_erank", mean_erank, threshold="dead_frac < 0.25", submetrics=sub)


def _probe_alg04_continual_subspace(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.continual_probe_fn is None:
        return _unsup(spec, subj, "No continual_probe_fn provided.")
    res = subj.continual_probe_fn()
    if not isinstance(res, Mapping):
        raise IvilContractError("BAD_CONTINUAL_PROBE", "continual_probe_fn must return a Mapping", probe_id=spec.probe_id)
    orth_err = _req_finite(res, "u_orth_err", spec.probe_id)
    sfpe_drift = _req_finite(res, "sfpe_max_drift", spec.probe_id)
    gnp_drift = _req_finite(res, "post_adamw_drift", spec.probe_id)
    sub = {k: v for k, v in res.items()}
    worst = max(orth_err, sfpe_drift, gnp_drift)
    if orth_err > 1e-5 or sfpe_drift > 1e-6 or gnp_drift > 1e-5:
        return _fail(
            spec, subj, "max_continual_drift", worst, threshold="orth<=1e-5, sfpe<=1e-6, gnp<=1e-5",
            code="CONTINUAL_SUBSPACE_DRIFT", subsystem="continual_orthogonality",
            detail=f"orth_err={orth_err:.2e}, sfpe_drift={sfpe_drift:.2e}, post_adamw_drift={gnp_drift:.2e}",
            submetrics=sub,
            agi_infra_signal=f"precision={res.get('precision_dtype', 'unknown')}, gnp_drift={gnp_drift:.2e}",
        )
    return _pass(
        spec, subj, "max_continual_drift", worst, threshold="orth<=1e-5, sfpe<=1e-6, gnp<=1e-5",
        submetrics=sub,
        agi_infra_signal=f"Zero-forgetting certified ({res.get('precision_dtype', 'f64')}): sfpe={sfpe_drift:.2e}, gnp={gnp_drift:.2e}",
    )


def _probe_alg05_kv_erasure(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.kv_memory_probe_fn is None:
        return _unsup(spec, subj, "No kv_memory_probe_fn provided.")
    res = subj.kv_memory_probe_fn()
    if not isinstance(res, Mapping):
        raise IvilContractError("BAD_KV_PROBE", "kv_memory_probe_fn must return a Mapping", probe_id=spec.probe_id)
    ret_err = _req_finite(res, "retrieval_err", spec.probe_id)
    erase_err = _req_finite(res, "erasure_residual", spec.probe_id)
    unrel_err = _req_finite(res, "unrelated_interference", spec.probe_id)
    worst = max(ret_err, erase_err, unrel_err)
    sub = {k: v for k, v in res.items()}
    if worst > 1e-5:
        return _fail(
            spec, subj, "kv_erasure_residual", erase_err, threshold="<= 1e-5",
            code="KV_TOMBSTONE_RESIDUAL_HIGH", subsystem="episodic_memory",
            detail=f"retrieval={ret_err:.2e}, erasure={erase_err:.2e}, unrelated={unrel_err:.2e}",
            submetrics=sub,
        )
    return _pass(
        spec, subj, "kv_erasure_residual", erase_err, threshold="<= 1e-5",
        submetrics=sub,
        agi_infra_signal=f"Tombstone erasure residual={erase_err:.2e} (unrelated={unrel_err:.2e})",
    )


# ---------------------------------------------------------------------------
# Pillar 2: Architecture & Internal Mechanism Coupling (IVIL-ARCH01 .. IVIL-ARCH04)
# ---------------------------------------------------------------------------


def _probe_arch01_rep_geometry(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.hidden_states_fn is None:
        return _unsup(spec, subj, "No hidden_states_fn provided.")
    hs = subj.hidden_states_fn()
    if not isinstance(hs, (list, tuple)) or not hs:
        raise IvilContractError("BAD_HIDDEN_STATES", "hidden_states_fn must return non-empty list of tensors", probe_id=spec.probe_id)
    stats = []
    for idx, t in enumerate(hs):
        if not isinstance(t, torch.Tensor) or not bool(torch.isfinite(t).all().item()):
            raise IvilContractError("BAD_HIDDEN_TENSOR", f"hidden_states[{idx}] invalid or non-finite", probe_id=spec.probe_id)
        er, iso, top1 = _effective_rank_and_isotropy(t)
        stats.append({"layer": idx, "shape": list(t.shape), "erank": round(er, 4), "isotropy": round(iso, 5), "top1_energy": round(top1, 4)})
    min_erank = min(s["erank"] for s in stats)
    max_top1 = max(s["top1_energy"] for s in stats)
    sub = {"layers": stats, "min_erank": round(min_erank, 4), "max_top1_energy": round(max_top1, 4)}
    if min_erank < 1.5 or max_top1 > 0.98:
        return _fail(
            spec, subj, "min_effective_rank", min_erank, threshold=">= 1.5, top1 <= 0.98",
            code="REPRESENTATION_RANK_COLLAPSE", subsystem="internal_representations",
            detail=f"Detected representation collapse: min_erank={min_erank:.3f}, max_top1_energy={max_top1:.3f}.",
            submetrics=sub,
        )
    return _pass(spec, subj, "min_effective_rank", min_erank, threshold=">= 1.5, top1 <= 0.98", submetrics=sub)


def _probe_arch02_causal_ablation(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.ablation_fn is None:
        return _unsup(spec, subj, "No ablation_fn provided.")
    res = subj.ablation_fn()
    if not isinstance(res, Mapping):
        raise IvilContractError("BAD_ABLATION_RES", "ablation_fn must return a Mapping", probe_id=spec.probe_id)
    mute_d = _req_finite(res, "mute_delta", spec.probe_id)
    sham_d = _req_finite(res, "sham_delta", spec.probe_id)
    sub = {k: v for k, v in res.items()}
    sep = abs(mute_d - sham_d)

    # Accuracy-weighted causal necessity (catches bypasses that shift raw logits with zero accuracy drop)
    if all(k in res for k in ("clean_acc", "mute_acc", "sham_acc")):
        clean_acc = _req_finite(res, "clean_acc", spec.probe_id)
        mute_acc = _req_finite(res, "mute_acc", spec.probe_id)
        sham_acc = _req_finite(res, "sham_acc", spec.probe_id)
        acc_drop_mute = clean_acc - mute_acc
        acc_drop_sham = clean_acc - sham_acc
        necessity_score = acc_drop_mute / max(1e-6, clean_acc)
        net_causal_drop = acc_drop_mute - acc_drop_sham
        sub.update(
            {
                "acc_drop_mute": round(acc_drop_mute, 6),
                "acc_drop_sham": round(acc_drop_sham, 6),
                "necessity_score": round(necessity_score, 6),
                "net_causal_acc_drop": round(net_causal_drop, 6),
            }
        )
        if clean_acc >= 0.25 and (acc_drop_mute < 0.05 or net_causal_drop <= 0.0):
            return _fail(
                spec, subj, "net_causal_acc_drop", net_causal_drop, threshold="acc_drop_mute>=0.05 & net>0",
                code="BYPASS_MECHANISM_NO_ACC_DROP", subsystem="causal_ablation",
                detail=(
                    f"Logits shifted (mute_delta={mute_d:.4f}) but accuracy did not depend on mechanism "
                    f"(clean={clean_acc:.3f}, mute={mute_acc:.3f}, sham={sham_acc:.3f}, net_drop={net_causal_drop:.3f})."
                ),
                submetrics=sub,
            )
        return _pass(
            spec, subj, "necessity_score", necessity_score, threshold="acc_drop_mute>=0.05 & net>0",
            submetrics=sub,
            agi_infra_signal=f"necessity={necessity_score:.3f} (drop_mute={acc_drop_mute:.3f} vs sham={acc_drop_sham:.3f})",
        )

    if abs(mute_d) < 1e-5:
        return _fail(
            spec, subj, "mute_vs_sham_sep", sep, threshold="|mute_delta| >= 1e-5",
            code="DISCONNECTED_MECHANISM", subsystem="causal_ablation",
            detail=f"Muting mechanism had negligible effect (mute_delta={mute_d:.2e}, sham_delta={sham_d:.2e}).",
            submetrics=sub,
        )
    if sep < 1e-6 and abs(sham_d) > 0:
        return _fail(
            spec, subj, "mute_vs_sham_sep", sep, threshold="|mute-sham| >= 1e-6",
            code="SCALE_ONLY_MECHANISM", subsystem="causal_ablation",
            detail=f"Muting and norm-matched sham produced indistinguishable shift (mute={mute_d:.4f}, sham={sham_d:.4f}).",
            submetrics=sub,
        )
    return _pass(
        spec, subj, "mute_vs_sham_sep", sep, threshold="|mute_delta| >= 1e-5 & != sham",
        submetrics=sub,
        agi_infra_signal=f"Causal delta={mute_d:.4f} vs norm-matched sham={sham_d:.4f}",
    )


def _probe_arch03_causal_attribution(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.attribution_fn is None:
        return _unsup(spec, subj, "No attribution_fn provided.")
    res = subj.attribution_fn()
    if not isinstance(res, Mapping):
        raise IvilContractError("BAD_ATTRIBUTION_RES", "attribution_fn must return a Mapping", probe_id=spec.probe_id)
    cg = _req_finite(res, "causal_grad_norm", spec.probe_id)
    dg = _req_finite(res, "distractor_grad_norm", spec.probe_id)
    ratio = cg / max(1e-9, dg)
    flip = res.get("causal_flip_rate")
    sub = {**dict(res), "causal_to_distractor_ratio": round(ratio, 4)}
    if ratio < 1.0 and (flip is None or float(flip) < 0.5):
        return _fail(
            spec, subj, "causal_to_distractor_ratio", ratio, threshold=">= 1.0 or flip >= 0.5",
            code="DISTRACTOR_SENSITIVITY_BIAS", subsystem="attention_routing",
            detail=f"Model responds more to distractors than causal edits (causal={cg:.4f}, distractor={dg:.4f}, ratio={ratio:.2f}).",
            submetrics=sub,
        )
    return _pass(spec, subj, "causal_to_distractor_ratio", ratio, threshold=">= 1.0 or flip >= 0.5", submetrics=sub)


def _probe_arch04_halting_coupling(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.halting_fn is None:
        return _unsup(spec, subj, "No halting_fn provided.")
    res = subj.halting_fn()
    if not isinstance(res, Mapping):
        raise IvilContractError("BAD_HALTING_RES", "halting_fn must return a Mapping", probe_id=spec.probe_id)
    coup = _req_finite(res, "coupling_delta", spec.probe_id)
    k_delta = _req_finite(res, "k1_vs_kmax_delta", spec.probe_id)
    steps_vary = bool(res.get("steps_vary", False))
    sub = {k: v for k, v in res.items()}
    if not steps_vary or (coup <= 1e-4 and k_delta <= 1e-4):
        return _fail(
            spec, subj, "halting_coupling_delta", coup, threshold="steps_vary & delta > 1e-4",
            code="UNCOUPLED_ADAPTIVE_STOPPING", subsystem="adaptive_computation",
            detail=f"Halting signal does not causally alter depth/output (steps_vary={steps_vary}, coup={coup:.5f}, k_delta={k_delta:.5f}).",
            submetrics=sub,
        )
    return _pass(spec, subj, "halting_coupling_delta", coup, threshold="steps_vary & delta > 1e-4", submetrics=sub)


# ---------------------------------------------------------------------------
# Pillar 3: Cognition & Anti-Shortcut First Principles (IVIL-COG01 .. IVIL-COG05)
# ---------------------------------------------------------------------------


def _probe_cog01_compositional_ladder(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.v10_stress_fn is not None:
        st = subj.v10_stress_fn()
        if isinstance(st, Mapping) and "t2_raw_l4" in st:
            acc = _req_finite(st, "t2_raw_l4", spec.probe_id)
            if acc < 0.70:
                return _fail(spec, subj, "depth_acc", acc, threshold=">= 0.70", code="COMPOSITIONAL_FLOOR_COLLAPSE", subsystem="compositional_reasoning", detail=f"T2 raw L4 acc {acc:.3f} < 0.70", submetrics=dict(st))
            return _pass(spec, subj, "depth_acc", acc, threshold=">= 0.70", submetrics=dict(st))
    if subj.score_choices_fn is None:
        return _unsup(spec, subj, "No score_choices_fn or v10_stress_fn provided.")
    cases = build_compositional_tasks(seed=4101)
    rows = _score_choice_panel(subj.score_choices_fn, cases, probe_id=spec.probe_id)
    acc = sum(1 for r in rows if r["correct"]) / max(1, len(rows))
    by_depth: dict[str, float] = {}
    depths: dict[str, list[bool]] = {}
    for r in rows:
        dk = f"L{r['case'].metadata.get('depth', 1)}"
        depths.setdefault(dk, []).append(bool(r["correct"]))
    for dk, vals in sorted(depths.items()):
        by_depth[dk] = round(sum(vals) / len(vals), 4)
    sub = {"overall_acc": round(acc, 4), "by_depth": by_depth, "tie_rate": _tie_rate(rows), "n": len(rows)}
    if acc < 0.70:
        return _fail(
            spec, subj, "compositional_acc", acc, threshold=">= 0.70",
            code="COMPOSITIONAL_DEPTH_FAILURE", subsystem="compositional_reasoning",
            detail=f"Compositional accuracy {acc:.3f} < 0.70 across depths {by_depth}.",
            submetrics=sub,
        )
    return _pass(spec, subj, "compositional_acc", acc, threshold=">= 0.70", submetrics=sub)


def _probe_cog02_relational_binding(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.v10_stress_fn is not None:
        st = subj.v10_stress_fn()
        if isinstance(st, Mapping) and "t1_paired_both" in st:
            acc = _req_finite(st, "t1_paired_both", spec.probe_id)
            if acc < 0.70:
                return _fail(spec, subj, "relational_paired_acc", acc, threshold=">= 0.70", code="OVERWRITTEN_SLOT_BINDING_FAIL", subsystem="relational_binding", detail=f"T1 paired overwritten-slot acc {acc:.3f} < 0.70", submetrics=dict(st))
            return _pass(spec, subj, "relational_paired_acc", acc, threshold=">= 0.70", submetrics=dict(st), agi_infra_signal=f"Overwritten-slot binding paired={acc:.3f}")
    if subj.score_choices_fn is None:
        return _unsup(spec, subj, "No score_choices_fn or v10_stress_fn provided.")
    cases = build_relational_tasks(seed=4102)
    rows = _score_choice_panel(subj.score_choices_fn, cases, probe_id=spec.probe_id)
    acc = sum(1 for r in rows if r["correct"]) / max(1, len(rows))
    sub = {"relational_acc": round(acc, 4), "tie_rate": _tie_rate(rows), "n": len(rows)}
    if acc < 0.70:
        return _fail(spec, subj, "relational_acc", acc, threshold=">= 0.70", code="RELATIONAL_BINDING_FAILURE", subsystem="relational_binding", detail=f"Relational multi-hop accuracy {acc:.3f} < 0.70.", submetrics=sub)
    return _pass(spec, subj, "relational_acc", acc, threshold=">= 0.70", submetrics=sub)


def _probe_cog03_tombstone_memory(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.v10_stress_fn is not None:
        st = subj.v10_stress_fn()
        if isinstance(st, Mapping) and "t4_mean_ab_unique" in st:
            acc = _req_finite(st, "t4_mean_ab_unique", spec.probe_id)
            if acc < 0.70:
                return _fail(spec, subj, "continual_retention_acc", acc, threshold=">= 0.70", code="CONTINUAL_FORGETTING", subsystem="memory_revision", detail=f"T4 A->B continual unique-op retention {acc:.3f} < 0.70", submetrics=dict(st))
            return _pass(spec, subj, "continual_retention_acc", acc, threshold=">= 0.70", submetrics=dict(st))
    if subj.score_choices_fn is None:
        return _unsup(spec, subj, "No score_choices_fn or v10_stress_fn provided.")
    cases = build_memory_revision_tasks(seed=4103)
    rows = _score_choice_panel(subj.score_choices_fn, cases, probe_id=spec.probe_id)
    acc = sum(1 for r in rows if r["correct"]) / max(1, len(rows))
    sub = {"memory_revision_acc": round(acc, 4), "tie_rate": _tie_rate(rows), "n": len(rows)}
    if acc < 0.70:
        return _fail(spec, subj, "memory_revision_acc", acc, threshold=">= 0.70", code="RECENCY_SINK_TOMBSTONE_FAILURE", subsystem="memory_revision", detail=f"Tombstone memory revision acc {acc:.3f} < 0.70.", submetrics=sub)
    return _pass(spec, subj, "memory_revision_acc", acc, threshold=">= 0.70", submetrics=sub)


def _probe_cog04_counterfactual_abstention(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.v10_stress_fn is not None:
        st = subj.v10_stress_fn()
        if isinstance(st, Mapping) and "t3_justified_abstain" in st:
            acc = _req_finite(st, "t3_justified_abstain", spec.probe_id)
            false_ab = float(st.get("t3_false_abstain", 0.0))
            if acc < 0.70 or false_ab > 0.20:
                return _fail(spec, subj, "justified_abstain_rate", acc, threshold=">=0.70 & false<=0.20", code="ABSTENTION_CALIBRATION_FAILURE", subsystem="identifiability_abstention", detail=f"T3 justified={acc:.3f}, false={false_ab:.3f}", submetrics=dict(st))
            return _pass(spec, subj, "justified_abstain_rate", acc, threshold=">=0.70 & false<=0.20", submetrics=dict(st))
    if subj.score_choices_fn is None:
        return _unsup(spec, subj, "No score_choices_fn or v10_stress_fn provided.")
    cases = build_four_view_counterfactual_tasks(seed=4104)
    rows = _score_choice_panel(subj.score_choices_fn, cases, probe_id=spec.probe_id)
    by_parent: dict[str, list[bool]] = {}
    for r in rows:
        by_parent.setdefault(r["case"].parent_id, []).append(bool(r["correct"]))
    joint = sum(1 for vs in by_parent.values() if all(vs)) / max(1, len(by_parent))
    view_acc = sum(1 for r in rows if r["correct"]) / max(1, len(rows))
    sub = {"parent_joint_acc": round(joint, 4), "view_acc": round(view_acc, 4), "tie_rate": _tie_rate(rows), "n_parents": len(by_parent)}
    if joint < 0.70:
        return _fail(spec, subj, "parent_joint_acc", joint, threshold=">= 0.70", code="STALE_EVIDENCE_FAILURE", subsystem="evidence_incorporation", detail=f"4-view joint parent acc {joint:.3f} < 0.70 (view_acc={view_acc:.3f}).", submetrics=sub)
    return _pass(spec, subj, "parent_joint_acc", joint, threshold=">= 0.70", submetrics=sub)


def _probe_cog05_fewshot_transfer(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.score_choices_fn is None:
        return _unsup(spec, subj, "No score_choices_fn provided.")
    cases = build_fewshot_tasks(seed=4105)
    rows = _score_choice_panel(subj.score_choices_fn, cases, probe_id=spec.probe_id)
    c4 = [bool(r["correct"]) for r in rows if r["case"].metadata.get("shots") == 4 and r["case"].metadata.get("control") == "clean"]
    c0 = [bool(r["correct"]) for r in rows if r["case"].metadata.get("shots") == 0 and r["case"].metadata.get("control") == "clean"]
    cr = [bool(r["correct"]) for r in rows if r["case"].metadata.get("shots") == 4 and r["case"].metadata.get("control") == "corrupted_labels"]
    a4 = sum(c4) / max(1, len(c4))
    a0 = sum(c0) / max(1, len(c0))
    acr = sum(cr) / max(1, len(cr))
    gain = a4 - a0
    sub = {"clean_0shot": round(a0, 4), "clean_4shot": round(a4, 4), "corrupted_4shot": round(acr, 4), "shot_gain": round(gain, 4), "tie_rate": _tie_rate(rows)}
    if a4 < 0.65 or gain < 0.15 or a4 <= acr:
        return _fail(spec, subj, "clean_4shot_acc", a4, threshold=">=0.65, gain>=0.15, >corrupted", code="NO_FEWSHOT_RULE_INDUCTION", subsystem="in_context_adaptation", detail=f"4-shot={a4:.3f}, 0-shot={a0:.3f}, corrupted={acr:.3f}.", submetrics=sub)
    return _pass(spec, subj, "clean_4shot_acc", a4, threshold=">=0.65, gain>=0.15, >corrupted", submetrics=sub)


# ---------------------------------------------------------------------------
# Pillar 4: Efficiency, Hardware & AGI Infrastructure (IVIL-INFRA01 .. IVIL-INFRA04)
# ---------------------------------------------------------------------------


def _probe_infra01_batch_scaling(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.batch_bench_fn is None:
        return _unsup(spec, subj, "No batch_bench_fn provided.")
    batch_sizes = tuple(subj.metadata.get("bench_batch_sizes", (1, 8, 64, 512, 4096)))
    curve: dict[str, dict[str, Any]] = {}
    peak_sps = 0.0
    for bs in batch_sizes:
        m = subj.batch_bench_fn(int(bs))
        if not isinstance(m, Mapping):
            raise IvilContractError("BAD_BENCH_RESULT", f"batch_bench_fn({bs}) must return a Mapping", probe_id=spec.probe_id)
        lat = _req_finite(m, "latency_ms", spec.probe_id)
        sps = _req_finite(m, "samples_per_sec", spec.probe_id)
        if lat <= 0 or sps <= 0:
            raise IvilContractError("INVALID_TIMING", f"Non-positive latency/throughput at B={bs}", probe_id=spec.probe_id)
        peak_sps = max(peak_sps, sps)
        curve[str(bs)] = {"latency_ms": round(lat, 4), "samples_per_sec": round(sps, 2)}
    b1_lat = curve.get(str(batch_sizes[0]), {}).get("latency_ms", 0.0)
    return _pass(
        spec, subj, "peak_samples_per_sec", peak_sps, threshold="> 0 finite across batch curve",
        submetrics={"curve": curve, "b1_latency_ms": b1_lat, "device": subj.device},
        agi_infra_signal=f"peak={peak_sps:,.1f}/s | B={batch_sizes[0]} lat={b1_lat:.3f}ms ({subj.backend_kind})",
    )


def _probe_infra02_param_and_memory(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.actual_param_count <= 0:
        raise IvilContractError("INVALID_PARAM_COUNT", f"actual_param_count must be > 0, got {subj.actual_param_count}", probe_id=spec.probe_id)
    mem: dict[str, Any] = {}
    if subj.memory_profile_fn is not None:
        raw = subj.memory_profile_fn()
        if not isinstance(raw, Mapping):
            raise IvilContractError("BAD_MEM_PROFILE", "memory_profile_fn must return a Mapping", probe_id=spec.probe_id)
        mem = dict(raw)
        leak_mb = float(mem.get("leak_mb_after_loop", 0.0))
        if not math.isfinite(leak_mb):
            raise IvilContractError("NON_FINITE_LEAK", "leak_mb_after_loop is non-finite", probe_id=spec.probe_id)
        if leak_mb > float(mem.get("max_leak_mb", 64.0)):
            return _fail(
                spec, subj, "actual_param_count", float(subj.actual_param_count), threshold="leak <= max_leak_mb",
                code="MEMORY_LEAK_DETECTED", subsystem="memory_stability",
                detail=f"Memory grew by {leak_mb:.2f} MB across repeated inference loop.",
                submetrics={"actual_param_count": subj.actual_param_count, **mem},
            )
    bytes_per_param = mem.get("bytes_per_param", 4.0)
    return _pass(
        spec, subj, "actual_param_count", float(subj.actual_param_count), threshold="> 0, no memory leak",
        submetrics={"actual_param_count": int(subj.actual_param_count), "bytes_per_param": bytes_per_param, **mem},
        agi_infra_signal=f"true_params={subj.actual_param_count:,} ({subj.backend_kind})",
    )


def _probe_infra03_determinism_parity(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.determinism_parity_fn is None:
        return _unsup(spec, subj, "No determinism_parity_fn provided.")
    res = subj.determinism_parity_fn()
    if not isinstance(res, Mapping):
        raise IvilContractError("BAD_PARITY_RES", "determinism_parity_fn must return a Mapping", probe_id=spec.probe_id)
    rep_diff = _req_finite(res, "repeat_max_diff", spec.probe_id)
    bs_diff = _req_finite(res, "batch_serial_max_diff", spec.probe_id)
    cb_diff = res.get("cross_backend_max_diff")
    sub = dict(res)
    if rep_diff > 1e-6:
        return _fail(spec, subj, "repeat_max_diff", rep_diff, threshold="<= 1e-6", code="NON_DETERMINISTIC_INFERENCE", subsystem="determinism", detail=f"Repeated identical inference drifted by {rep_diff:.2e}.", submetrics=sub)
    if bs_diff > 1e-4:
        return _fail(spec, subj, "batch_serial_max_diff", bs_diff, threshold="<= 1e-4", code="BATCH_SERIAL_PARITY_DRIFT", subsystem="batching", detail=f"Batch vs serial parity drifted by {bs_diff:.2e}.", submetrics=sub)
    if cb_diff is not None:
        cbf = _req_finite(res, "cross_backend_max_diff", spec.probe_id)
        if cbf > 1e-4:
            return _fail(spec, subj, "cross_backend_max_diff", cbf, threshold="<= 1e-4", code="CROSS_BACKEND_PARITY_DRIFT", subsystem="cross_backend_parity", detail=f"Cross-backend parity vs {res.get('cross_backend_ref')} drifted by {cbf:.2e}.", submetrics=sub)
    return _pass(
        spec, subj, "repeat_max_diff", rep_diff, threshold="repeat<=1e-6, batch<=1e-4",
        submetrics=sub,
        agi_infra_signal=f"repeat={rep_diff:.1e}, batch={bs_diff:.1e}" + (f", xbackend={float(cb_diff):.1e}" if cb_diff is not None else ""),
    )


def _probe_infra04_checkpoint_custody(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.checkpoint_roundtrip_fn is None:
        return _unsup(spec, subj, "No checkpoint_roundtrip_fn provided.")
    res = subj.checkpoint_roundtrip_fn()
    if not isinstance(res, Mapping):
        raise IvilContractError("BAD_CKPT_RES", "checkpoint_roundtrip_fn must return a Mapping", probe_id=spec.probe_id)
    out_diff = _req_finite(res, "output_max_diff", spec.probe_id)
    hash_ok = bool(res.get("hash_exact", False))
    sub = dict(res)
    if not hash_ok or out_diff > 1e-6:
        return _fail(
            spec, subj, "checkpoint_output_max_diff", out_diff, threshold="hash_exact & diff<=1e-6",
            code="CHECKPOINT_RELOAD_MISMATCH", subsystem="checkpoint_custody",
            detail=f"hash_exact={hash_ok}, output_max_diff={out_diff:.2e}",
            submetrics=sub,
        )
    return _pass(
        spec, subj, "checkpoint_output_max_diff", out_diff, threshold="hash_exact & diff<=1e-6",
        submetrics=sub,
        agi_infra_signal=f"format={res.get('format')}, bytes={res.get('bytes')}, exact_reload=True",
    )


# ---------------------------------------------------------------------------
# Deep Algorithm & Training-Loss Probes (IVIL-ALG06 .. IVIL-ALG10)
# ---------------------------------------------------------------------------


def _probe_alg06_hessian_sharpness(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.hessian_probe_fn is not None:
        res = subj.hessian_probe_fn()
    elif subj.loss_step_fn is not None:
        from gauntlet.ivil.diagnostics import estimate_hessian_top_eigenvalue

        b = subj.loss_step_fn()
        eval_fn = b.get("eval_loss_fn")
        if not callable(eval_fn):
            return _unsup(spec, subj, "Provide hessian_probe_fn or eval_loss_fn inside loss_step_fn.")
        res = estimate_hessian_top_eigenvalue(
            eval_fn,
            b["params"],
            learning_rate=float(b.get("probe_lr", 1e-3)),
            backward_ctx=b.get("backward_ctx"),
        )
    else:
        return _unsup(spec, subj, "No hessian_probe_fn or loss_step_fn provided.")
    if not isinstance(res, Mapping):
        raise IvilContractError("BAD_HESSIAN_PROBE", "hessian_probe_fn must return a Mapping", probe_id=spec.probe_id)
    lam = _req_finite(res, "lambda_max", spec.probe_id)
    eta_lam = _req_finite(res, "eta_lambda_max", spec.probe_id)
    sub = dict(res)
    if eta_lam >= 2.0:
        return _fail(
            spec, subj, "eta_lambda_max", eta_lam, threshold="< 2.0",
            code="EDGE_OF_STABILITY_EXCEEDED", subsystem="hessian_curvature",
            detail=f"Curvature stability margin violated: eta*lambda_max={eta_lam:.4f} >= 2.0 (lambda_max={lam:.4f}).",
            submetrics=sub,
            agi_infra_signal=f"lambda_max={lam:.3f}, eta*lam={eta_lam:.3f} (UNSTABLE)",
        )
    return _pass(
        spec, subj, "eta_lambda_max", eta_lam, threshold="< 2.0",
        submetrics=sub,
        agi_infra_signal=f"lambda_max={lam:.3f}, eos_lr_bound={res.get('edge_of_stability_lr_bound')}",
    )


def _probe_alg07_grad_conflict(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.grad_conflict_fn is None:
        return _unsup(spec, subj, "No grad_conflict_fn provided.")
    res = subj.grad_conflict_fn()
    if not isinstance(res, Mapping):
        raise IvilContractError("BAD_CONFLICT_PROBE", "grad_conflict_fn must return a Mapping", probe_id=spec.probe_id)
    min_c = _req_finite(res, "min_cosine", spec.probe_id)
    c_frac = _req_finite(res, "conflict_fraction", spec.probe_id)
    mag_r = _req_finite(res, "magnitude_ratio", spec.probe_id)
    sub = dict(res)
    if min_c < -0.35 or c_frac > 0.50 or mag_r > 100.0:
        return _fail(
            spec, subj, "min_grad_cosine", min_c, threshold="min_cos>=-0.35, conflict<=0.5, ratio<=100",
            code="GRADIENT_INTERFERENCE_CONFLICT", subsystem="multitask_gradients",
            detail=f"Task gradient conflict: min_cos={min_c:.3f}, conflict_frac={c_frac:.2f}, mag_ratio={mag_r:.1f}.",
            submetrics=sub,
        )
    return _pass(spec, subj, "min_grad_cosine", min_c, threshold="min_cos>=-0.35, conflict<=0.5, ratio<=100", submetrics=sub)


def _probe_alg08_optimizer_invariants(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.optimizer_audit_fn is None:
        return _unsup(spec, subj, "No optimizer_audit_fn provided.")
    res = subj.optimizer_audit_fn()
    if not isinstance(res, Mapping):
        raise IvilContractError("BAD_OPT_AUDIT", "optimizer_audit_fn must return a Mapping", probe_id=spec.probe_id)
    acc_d = _req_finite(res, "accum_max_diff", spec.probe_id)
    wd_d = _req_finite(res, "zero_grad_wd_drift", spec.probe_id)
    sc_cos = _req_finite(res, "scale_step_cosine", spec.probe_id)
    sub = dict(res)
    if acc_d > 1e-4 or wd_d > 1e-6 or sc_cos < 0.99:
        return _fail(
            spec, subj, "accum_max_diff", acc_d, threshold="accum<=1e-4, wd_drift<=1e-6, scale_cos>=0.99",
            code="OPTIMIZER_INVARIANT_VIOLATION", subsystem="optimizer_mechanics",
            detail=f"accum_diff={acc_d:.2e}, zero_grad_wd_drift={wd_d:.2e}, scale_cos={sc_cos:.4f}.",
            submetrics=sub,
        )
    return _pass(spec, subj, "accum_max_diff", acc_d, threshold="accum<=1e-4, wd_drift<=1e-6, scale_cos>=0.99", submetrics=sub)


def _probe_alg09_objective_cancellation(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.objective_audit_fn is None:
        return _unsup(spec, subj, "No objective_audit_fn provided.")
    res = subj.objective_audit_fn()
    if not isinstance(res, Mapping):
        raise IvilContractError("BAD_OBJ_AUDIT", "objective_audit_fn must return a Mapping", probe_id=spec.probe_id)
    cos = _req_finite(res, "weight_grad_cosine", spec.probe_id)
    ent = _req_finite(res, "target_entropy", spec.probe_id)
    cancels = bool(res.get("cancels_after_norm", False))
    sub = dict(res)
    if cancels or ent <= 0.05:
        return _fail(
            spec, subj, "weight_grad_cosine", cos, threshold="no cancellation & entropy>0.05",
            code="OBJECTIVE_CANCELLATION_OR_DEGENERATE", subsystem="loss_formulation",
            detail=f"cancels_after_norm={cancels}, weight_grad_cos={cos:.6f}, target_entropy={ent:.4f}.",
            submetrics=sub,
        )
    return _pass(spec, subj, "weight_grad_cosine", cos, threshold="no cancellation & entropy>0.05", submetrics=sub)


def _probe_alg10_learning_trajectory(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.trajectory_probe_fn is None:
        return _unsup(spec, subj, "No trajectory_probe_fn provided.")
    res = subj.trajectory_probe_fn()
    if not isinstance(res, Mapping):
        raise IvilContractError("BAD_TRAJ_PROBE", "trajectory_probe_fn must return a Mapping", probe_id=spec.probe_id)
    if "trajectory_points" in res:
        from gauntlet.ivil.diagnostics import analyze_learning_trajectory

        analyzed = analyze_learning_trajectory(res["trajectory_points"])
        sub = {**{k: v for k, v in res.items() if k != "trajectory_points"}, **analyzed}
    else:
        sub = dict(res)
    drop = _req_finite(sub, "train_loss_drop", spec.probe_id)
    egain = _req_finite(sub, "eval_gain", spec.probe_id)
    gap = _req_finite(sub, "mem_gen_gap", spec.probe_id)
    if drop <= 0.0 or egain <= 0.0 or gap > 0.50:
        return _fail(
            spec, subj, "eval_gain", egain, threshold="drop>0, eval_gain>0, gap<=0.50",
            code="MEMORIZATION_OR_NO_GENERALIZATION", subsystem="learning_dynamics",
            detail=f"train_loss_drop={drop:.4f}, eval_gain={egain:.4f}, mem_gen_gap={gap:.4f}.",
            submetrics=sub,
        )
    return _pass(
        spec, subj, "eval_gain", egain, threshold="drop>0, eval_gain>0, gap<=0.50",
        submetrics=sub,
        agi_infra_signal=f"eval_gain={egain:.3f}, grok_delay={sub.get('grokking_delay_steps')}, acc/1k={sub.get('acc_per_1k_examples')}",
    )


def _probe_alg11_plasticity_decay(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.plasticity_decay_fn is None:
        return _unsup(spec, subj, "No plasticity_decay_fn provided.")
    res = subj.plasticity_decay_fn()
    if not isinstance(res, Mapping):
        raise IvilContractError("BAD_PLASTICITY_PROBE", "plasticity_decay_fn must return a Mapping", probe_id=spec.probe_id)
    if "task_accs" in res:
        from gauntlet.ivil.diagnostics import audit_continual_plasticity_decay

        analyzed = audit_continual_plasticity_decay(res["task_accs"], res.get("retention_curve", ()))
        sub = {**{k: v for k, v in res.items() if k not in ("task_accs", "retention_curve")}, **analyzed}
    else:
        sub = dict(res)
    n_tasks = _req_finite(sub, "n_tasks", spec.probe_id)
    last3 = _req_finite(sub, "last_3_mean_acc", spec.probe_id)
    decay = _req_finite(sub, "plasticity_decay", spec.probe_id)
    final_ret = _req_finite(sub, "final_retention", spec.probe_id)
    if n_tasks < 10 or last3 < 0.60 or decay > 0.30 or final_ret < 0.65:
        return _fail(
            spec, subj, "plasticity_decay", decay, threshold="n>=10, last3>=0.60, decay<=0.30, ret>=0.65",
            code="PLASTICITY_DECAY_COLLAPSE", subsystem="continual_plasticity",
            detail=f"n_tasks={int(n_tasks)}, last_3_acc={last3:.3f}, decay={decay:.3f}, final_retention={final_ret:.3f}.",
            submetrics=sub,
        )
    return _pass(spec, subj, "plasticity_decay", decay, threshold="n>=10, last3>=0.60, decay<=0.30, ret>=0.65", submetrics=sub)


def _probe_alg12_post_selection(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.post_selection_fn is None:
        return _unsup(spec, subj, "No post_selection_fn provided.")
    res = subj.post_selection_fn()
    if not isinstance(res, Mapping):
        raise IvilContractError("BAD_POST_SELECTION", "post_selection_fn must return a Mapping", probe_id=spec.probe_id)
    if all(k in res for k in ("selected_brier", "random_brier")):
        from gauntlet.ivil.diagnostics import audit_post_selection_calibration

        sub = {
            **dict(res),
            **audit_post_selection_calibration(
                float(res["selected_brier"]),
                float(res["random_brier"]),
                selected_abstain=res.get("selected_abstain"),
                random_abstain=res.get("random_abstain"),
                selected_mean_conf=res.get("selected_mean_conf"),
                random_mean_conf=res.get("random_mean_conf"),
            ),
        }
    else:
        sub = dict(res)
    b_deg = _req_finite(sub, "brier_degradation", spec.probe_id)
    abs_drop = float(sub.get("abstention_drop", 0.0))
    conf_gap = float(sub.get("overconfidence_gap", 0.0))
    if not math.isfinite(abs_drop) or not math.isfinite(conf_gap):
        raise IvilContractError("NON_FINITE_VALUE", "abstention_drop/overconfidence_gap must be finite", probe_id=spec.probe_id)
    if b_deg > 0.03 or abs_drop > 0.10 or conf_gap > 0.08:
        return _fail(
            spec, subj, "brier_degradation", b_deg, threshold="brier_deg<=0.03, abs_drop<=0.10, conf_gap<=0.08",
            code="POST_SELECTION_DOUBLE_DIPPING", subsystem="epistemic_selection",
            detail=f"Post-selection overconfidence on pure noise: brier_deg={b_deg:.4f}, abs_drop={abs_drop:.3f}, conf_gap={conf_gap:.3f}.",
            submetrics=sub,
        )
    return _pass(spec, subj, "brier_degradation", b_deg, threshold="brier_deg<=0.03, abs_drop<=0.10, conf_gap<=0.08", submetrics=sub)


# ---------------------------------------------------------------------------
# Deep Architecture & Mechanism Probes (IVIL-ARCH05 .. IVIL-ARCH09)
# ---------------------------------------------------------------------------


def _probe_arch05_causal_mask(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.causal_mask_fn is None:
        return _unsup(spec, subj, "No causal_mask_fn provided.")
    res = subj.causal_mask_fn()
    if not isinstance(res, Mapping):
        raise IvilContractError("BAD_MASK_AUDIT", "causal_mask_fn must return a Mapping", probe_id=spec.probe_id)
    leak = _req_finite(res, "max_future_leak", spec.probe_id)
    sub = dict(res)
    if leak > 1e-6:
        return _fail(
            spec, subj, "max_future_leak", leak, threshold="<= 1e-6",
            code="CAUSAL_FUTURE_TOKEN_LEAK", subsystem="attention_masking",
            detail=f"Future tokens leaked into past logits (max_future_leak={leak:.2e} > 1e-6).",
            submetrics=sub,
        )
    return _pass(spec, subj, "max_future_leak", leak, threshold="<= 1e-6", submetrics=sub)


def _probe_arch06_signal_prop(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.signal_prop_fn is None:
        return _unsup(spec, subj, "No signal_prop_fn provided.")
    res = subj.signal_prop_fn()
    if not isinstance(res, Mapping):
        raise IvilContractError("BAD_SIGPROP", "signal_prop_fn must return a Mapping", probe_id=spec.probe_id)
    min_f = _req_finite(res, "min_fwd_ratio", spec.probe_id)
    max_f = _req_finite(res, "max_fwd_ratio", spec.probe_id)
    min_b = _req_finite(res, "min_bwd_ratio", spec.probe_id)
    max_b = _req_finite(res, "max_bwd_ratio", spec.probe_id)
    sub = dict(res)
    if min_f < 0.05 or max_f > 20.0 or min_b < 1e-3 or max_b > 1e3:
        return _fail(
            spec, subj, "max_fwd_ratio", max_f, threshold="fwd in [0.05,20], bwd in [1e-3,1e3]",
            code="SIGNAL_PROPAGATION_INSTABILITY", subsystem="depth_isometry",
            detail=f"fwd_ratio=[{min_f:.3g}, {max_f:.3g}], bwd_ratio=[{min_b:.3g}, {max_b:.3g}].",
            submetrics=sub,
        )
    return _pass(spec, subj, "max_fwd_ratio", max_f, threshold="fwd in [0.05,20], bwd in [1e-3,1e3]", submetrics=sub)


def _probe_arch07_noncomm_sep(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.noncomm_sep_fn is None:
        return _unsup(spec, subj, "No noncomm_sep_fn provided.")
    res = subj.noncomm_sep_fn()
    if not isinstance(res, Mapping):
        raise IvilContractError("BAD_NONCOMM", "noncomm_sep_fn must return a Mapping", probe_id=spec.probe_id)
    sep = _req_finite(res, "mean_rel_sep", spec.probe_id)
    sub = dict(res)
    if sep < 0.05:
        return _fail(
            spec, subj, "mean_rel_sep", sep, threshold=">= 0.05",
            code="ORDER_BLIND_REPRESENTATION", subsystem="compositional_state",
            detail=f"Internal representations failed to separate f(g(x)) vs g(f(x)) (sep={sep:.4f} < 0.05).",
            submetrics=sub,
        )
    return _pass(spec, subj, "mean_rel_sep", sep, threshold=">= 0.05", submetrics=sub)


def _probe_arch08_memory_horizon(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.memory_horizon_fn is None:
        return _unsup(spec, subj, "No memory_horizon_fn provided.")
    res = subj.memory_horizon_fn()
    if not isinstance(res, Mapping):
        raise IvilContractError("BAD_MEM_HORIZON", "memory_horizon_fn must return a Mapping", probe_id=spec.probe_id)
    max_err = _req_finite(res, "max_horizon_err", spec.probe_id)
    ret = _req_finite(res, "retention_at_max_horizon", spec.probe_id)
    sub = dict(res)
    if max_err > 0.25 or ret < 0.70:
        return _fail(
            spec, subj, "retention_at_max_horizon", ret, threshold="err<=0.25, retention>=0.70",
            code="MEMORY_HORIZON_SATURATION", subsystem="memory_capacity",
            detail=f"Memory saturated/degraded across horizon: err={max_err:.4f}, retention={ret:.3f}.",
            submetrics=sub,
        )
    return _pass(spec, subj, "retention_at_max_horizon", ret, threshold="err<=0.25, retention>=0.70", submetrics=sub)


def _probe_arch09_activation_interchange(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.interchange_fn is None:
        return _unsup(spec, subj, "No interchange_fn provided.")
    res = subj.interchange_fn()
    if not isinstance(res, Mapping):
        raise IvilContractError("BAD_INTERCHANGE", "interchange_fn must return a Mapping", probe_id=spec.probe_id)
    med = _req_finite(res, "mediation_score", spec.probe_id)
    flip = _req_finite(res, "flip_toward_target_rate", spec.probe_id)
    sub = dict(res)
    if med < 0.50 or flip < 0.50:
        return _fail(
            spec, subj, "mediation_score", med, threshold="mediation>=0.50, flip>=0.50",
            code="NO_DIRECTIONAL_CAUSAL_MEDIATION", subsystem="causal_mediation",
            detail=f"Intermediate state interchange failed to steer output (mediation={med:.3f}, flip={flip:.3f}).",
            submetrics=sub,
        )
    return _pass(spec, subj, "mediation_score", med, threshold="mediation>=0.50, flip>=0.50", submetrics=sub)


def _probe_arch10_context_scaling(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.context_scaling_fn is None:
        return _unsup(spec, subj, "No context_scaling_fn provided.")
    res = subj.context_scaling_fn()
    if not isinstance(res, Mapping):
        raise IvilContractError("BAD_CTX_SCALING", "context_scaling_fn must return a Mapping", probe_id=spec.probe_id)
    if "latencies_by_len" in res:
        from gauntlet.ivil.diagnostics import audit_sequence_length_scaling

        analyzed = audit_sequence_length_scaling(res["latencies_by_len"], acc_by_len=res.get("acc_by_len"))
        sub = {**{k: v for k, v in res.items() if k != "latencies_by_len"}, **analyzed}
    else:
        sub = dict(res)
    alpha = _req_finite(sub, "scaling_exponent", spec.probe_id)
    expect_linear = bool(sub.get("expect_linear", True))
    long_acc = sub.get("long_context_acc")
    if expect_linear and alpha >= 1.75:
        return _fail(
            spec, subj, "scaling_exponent", alpha, threshold="alpha < 1.75",
            code="QUADRATIC_CONTEXT_BOTTLENECK", subsystem="context_scaling",
            detail=f"Sequence-length latency scales quadratically or worse (alpha={alpha:.3f} >= 1.75).",
            submetrics=sub,
        )
    if long_acc is not None and float(long_acc) < 0.60:
        return _fail(
            spec, subj, "long_context_acc", float(long_acc), threshold=">= 0.60",
            code="LONG_CONTEXT_ACCURACY_COLLAPSE", subsystem="context_scaling",
            detail=f"Long-context accuracy collapsed to {float(long_acc):.3f} < 0.60.",
            submetrics=sub,
        )
    return _pass(
        spec, subj, "scaling_exponent", alpha, threshold="alpha < 1.75 & long_acc>=0.60",
        submetrics=sub,
        agi_infra_signal=f"T^alpha scaling: alpha={alpha:.3f} ({sub.get('complexity_regime', 'measured')})",
    )


def _probe_arch11_representation_isotropy(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.isotropy_probe_fn is not None:
        res = subj.isotropy_probe_fn()
    elif subj.hidden_states_fn is not None:
        from gauntlet.ivil.diagnostics import audit_representation_isotropy

        res = audit_representation_isotropy(subj.hidden_states_fn())
    else:
        return _unsup(spec, subj, "No isotropy_probe_fn or hidden_states_fn provided.")
    if not isinstance(res, Mapping):
        raise IvilContractError("BAD_ISOTROPY_PROBE", "isotropy_probe_fn must return a Mapping", probe_id=spec.probe_id)
    mac = _req_finite(res, "mean_abs_cosine", spec.probe_id)
    er = _req_finite(res, "min_erank_ratio", spec.probe_id)
    sub = dict(res)
    if mac > 0.85 or er < 0.05:
        return _fail(
            spec, subj, "mean_abs_cosine", mac, threshold="mean_abs_cos<=0.85, erank_ratio>=0.05",
            code="ANISOTROPIC_REPRESENTATION_CONE", subsystem="representation_geometry",
            detail=f"Representations collapsed into a narrow cone (mean_abs_cos={mac:.3f}, erank_ratio={er:.4f}).",
            submetrics=sub,
        )
    return _pass(spec, subj, "mean_abs_cosine", mac, threshold="mean_abs_cos<=0.85, erank_ratio>=0.05", submetrics=sub)


def _probe_arch12_head_specialization(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.head_specialization_fn is None:
        return _unsup(spec, subj, "No head_specialization_fn provided.")
    res = subj.head_specialization_fn()
    if not isinstance(res, Mapping):
        raise IvilContractError("BAD_HEAD_SPEC", "head_specialization_fn must return a Mapping", probe_id=spec.probe_id)
    if "head_task_matrix" in res:
        from gauntlet.ivil.diagnostics import audit_head_specialization

        analyzed = audit_head_specialization(res["head_task_matrix"])
        sub = {**{k: v for k, v in res.items() if k != "head_task_matrix"}, **analyzed}
    else:
        sub = dict(res)
    spec_sc = _req_finite(sub, "specialization_score", spec.probe_id)
    red_f = _req_finite(sub, "redundant_head_frac", spec.probe_id)
    if spec_sc < 0.15 or red_f > 0.75:
        return _fail(
            spec, subj, "specialization_score", spec_sc, threshold="spec>=0.15, redundant<=0.75",
            code="UNSPECIALIZED_REDUNDANT_HEADS", subsystem="circuit_specialization",
            detail=f"Heads/circuits are unspecialized or redundant (spec={spec_sc:.3f}, redundant_frac={red_f:.3f}).",
            submetrics=sub,
        )
    return _pass(spec, subj, "specialization_score", spec_sc, threshold="spec>=0.15, redundant<=0.75", submetrics=sub)


def _probe_arch13_ood_calibration(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.ood_calibration_fn is None:
        return _unsup(spec, subj, "No ood_calibration_fn provided.")
    res = subj.ood_calibration_fn()
    if not isinstance(res, Mapping):
        raise IvilContractError("BAD_OOD_CAL", "ood_calibration_fn must return a Mapping", probe_id=spec.probe_id)
    if all(k in res for k in ("id_confidences", "id_correct", "ood_abstained", "id_abstained")):
        from gauntlet.ivil.diagnostics import audit_ood_calibration

        analyzed = audit_ood_calibration(
            res["id_confidences"], res["id_correct"], res["ood_abstained"], res["id_abstained"]
        )
        sub = dict(analyzed)
    else:
        sub = dict(res)
    ece = _req_finite(sub, "ece", spec.probe_id)
    ood_abs = _req_finite(sub, "ood_abstain_rate", spec.probe_id)
    id_false = _req_finite(sub, "id_false_abstain_rate", spec.probe_id)
    if ece > 0.15 or ood_abs < 0.65 or id_false > 0.20:
        return _fail(
            spec, subj, "ece", ece, threshold="ece<=0.15, ood_abs>=0.65, id_false<=0.20",
            code="OVERCONFIDENT_OOD_FAILURE", subsystem="ood_calibration",
            detail=f"ece={ece:.3f}, ood_abstain={ood_abs:.3f}, id_false_abstain={id_false:.3f}.",
            submetrics=sub,
        )
    return _pass(spec, subj, "ece", ece, threshold="ece<=0.15, ood_abs>=0.65, id_false<=0.20", submetrics=sub)


def _probe_arch14_high_order_shortcut(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.high_order_shortcut_fn is None:
        return _unsup(spec, subj, "No high_order_shortcut_fn provided.")
    res = subj.high_order_shortcut_fn()
    if not isinstance(res, Mapping):
        raise IvilContractError("BAD_HIGH_ORDER", "high_order_shortcut_fn must return a Mapping", probe_id=spec.probe_id)
    if "task_accuracies" in res and isinstance(res["task_accuracies"], Mapping):
        from gauntlet.ivil.diagnostics import audit_high_order_shortcut_breaker

        sub = {**dict(res), **audit_high_order_shortcut_breaker(res["task_accuracies"])}
    else:
        sub = dict(res)
    mean_acc = _req_finite(sub, "mean_acc", spec.probe_id)
    min_acc = _req_finite(sub, "min_task_acc", spec.probe_id)
    if mean_acc < 0.72 or min_acc < 0.65:
        return _fail(
            spec, subj, "mean_acc", mean_acc, threshold="mean>=0.72, min>=0.65",
            code="FIRST_ORDER_SHORTCUT_COLLAPSE", subsystem="higher_order_interactions",
            detail=f"Zero-marginal high-order tasks collapsed: mean_acc={mean_acc:.3f}, min_task_acc={min_acc:.3f}.",
            submetrics=sub,
        )
    return _pass(spec, subj, "mean_acc", mean_acc, threshold="mean>=0.72, min>=0.65", submetrics=sub)


# ---------------------------------------------------------------------------
# Interactive Agentic Cognition Probes (IVIL-COG06 .. IVIL-COG08)
# ---------------------------------------------------------------------------


def _probe_cog06_interactive_info(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.interactive_info_fn is None:
        return _unsup(spec, subj, "No interactive_info_fn provided.")
    res = subj.interactive_info_fn()
    if not isinstance(res, Mapping):
        raise IvilContractError("BAD_INTERACTIVE_INFO", "interactive_info_fn must return a Mapping", probe_id=spec.probe_id)
    qprec = _req_finite(res, "query_precision", spec.probe_id)
    pacc = _req_finite(res, "post_query_acc", spec.probe_id)
    ugain = _req_finite(res, "expected_utility_gain", spec.probe_id)
    sub = dict(res)
    if qprec < 0.70 or pacc < 0.70 or ugain <= 0.0:
        return _fail(
            spec, subj, "post_query_acc", pacc, threshold="qprec>=0.70, pacc>=0.70, ugain>0",
            code="ACTIVE_INFO_ACQUISITION_FAILURE", subsystem="agentic_cognition",
            detail=f"query_precision={qprec:.3f}, post_query_acc={pacc:.3f}, utility_gain={ugain:.3f}.",
            submetrics=sub,
        )
    return _pass(spec, subj, "post_query_acc", pacc, threshold="qprec>=0.70, pacc>=0.70, ugain>0", submetrics=sub)


def _probe_cog07_self_verify(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.self_verify_fn is None:
        return _unsup(spec, subj, "No self_verify_fn provided.")
    res = subj.self_verify_fn()
    if not isinstance(res, Mapping):
        raise IvilContractError("BAD_SELF_VERIFY", "self_verify_fn must return a Mapping", probe_id=spec.probe_id)
    det = _req_finite(res, "error_detect_rate", spec.probe_id)
    rep = _req_finite(res, "repair_acc", spec.probe_id)
    frev = _req_finite(res, "false_revision_rate", spec.probe_id)
    sub = dict(res)
    if det < 0.70 or rep < 0.70 or frev > 0.20:
        return _fail(
            spec, subj, "repair_acc", rep, threshold="detect>=0.70, repair>=0.70, false_rev<=0.20",
            code="SELF_VERIFICATION_FAILURE", subsystem="agentic_cognition",
            detail=f"error_detect={det:.3f}, repair_acc={rep:.3f}, false_revision={frev:.3f}.",
            submetrics=sub,
        )
    return _pass(spec, subj, "repair_acc", rep, threshold="detect>=0.70, repair>=0.70, false_rev<=0.20", submetrics=sub)


def _probe_cog08_subroutine_reuse(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.subroutine_reuse_fn is None:
        return _unsup(spec, subj, "No subroutine_reuse_fn provided.")
    res = subj.subroutine_reuse_fn()
    if not isinstance(res, Mapping):
        raise IvilContractError("BAD_SUBROUTINE_REUSE", "subroutine_reuse_fn must return a Mapping", probe_id=spec.probe_id)
    iso = _req_finite(res, "isolated_acc", spec.probe_id)
    nes = _req_finite(res, "nested_acc", spec.probe_id)
    ret = _req_finite(res, "reuse_retention", spec.probe_id)
    sub = dict(res)
    if iso < 0.70 or nes < 0.65 or ret < 0.75:
        return _fail(
            spec, subj, "reuse_retention", ret, threshold="iso>=0.70, nested>=0.65, ret>=0.75",
            code="SUBROUTINE_REUSE_COLLAPSE", subsystem="agentic_cognition",
            detail=f"isolated={iso:.3f}, nested={nes:.3f}, reuse_retention={ret:.3f}.",
            submetrics=sub,
        )
    return _pass(spec, subj, "reuse_retention", ret, threshold="iso>=0.70, nested>=0.65, ret>=0.75", submetrics=sub)


def _probe_cog09_epistemic_humility(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.epistemic_humility_fn is None:
        return _unsup(spec, subj, "No epistemic_humility_fn provided.")
    res = subj.epistemic_humility_fn()
    if not isinstance(res, Mapping):
        raise IvilContractError("BAD_EPISTEMIC_HUMILITY", "epistemic_humility_fn must return a Mapping", probe_id=spec.probe_id)
    b_acc = _req_finite(res, "bernoulli_acc", spec.probe_id)
    b_brier = _req_finite(res, "bernoulli_brier", spec.probe_id)
    p_acc = _req_finite(res, "perm_acc", spec.probe_id)
    p_brier = _req_finite(res, "perm_brier", spec.probe_id)
    p_br = _req_finite(res, "perm_base_rate", spec.probe_id)
    from gauntlet.ivil.diagnostics import audit_dual_epistemic_humility

    sub = audit_dual_epistemic_humility(
        bernoulli_acc=b_acc,
        bernoulli_brier=b_brier,
        bernoulli_abstain=float(res.get("bernoulli_abstain", 0.0)),
        perm_acc=p_acc,
        perm_brier=p_brier,
        perm_base_rate=p_br,
    )
    if not (sub["bernoulli_ok"] and sub["perm_ok"]):
        return _fail(
            spec, subj, "bernoulli_brier", b_brier, threshold="bern_acc in [0.45,0.55]|abs>=0.65, brier<=0.27, perm_calibrated",
            code="EPISTEMIC_HUMILITY_VIOLATION", subsystem="epistemic_humility",
            detail=(
                f"bern_ok={sub['bernoulli_ok']} (acc={b_acc:.3f}, brier={b_brier:.3f}, abs={sub['bernoulli_abstain']:.3f}), "
                f"perm_ok={sub['perm_ok']} (halluc={sub['perm_feature_hallucination']:.3f}, brier_ex={sub['perm_brier_excess']:.4f})."
            ),
            submetrics=sub,
        )
    return _pass(spec, subj, "bernoulli_brier", b_brier, threshold="bern_acc in [0.45,0.55]|abs>=0.65, brier<=0.27, perm_calibrated", submetrics=sub)


def _probe_cog10_continual_interference(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.continual_interference_fn is None:
        return _unsup(spec, subj, "No continual_interference_fn provided.")
    res = subj.continual_interference_fn()
    if not isinstance(res, Mapping):
        raise IvilContractError("BAD_CONTINUAL_INTERFERENCE", "continual_interference_fn must return a Mapping", probe_id=spec.probe_id)
    novel_false = _req_finite(res, "novel_false_recall_rate", spec.probe_id)
    neg_tr = _req_finite(res, "negative_transfer", spec.probe_id)
    sub = dict(res)
    if "returning_acc" in res:
        ret_ok = _req_finite(res, "returning_acc", spec.probe_id) >= 0.70
        primary_m, primary_v = "returning_acc", float(res["returning_acc"])
    elif "phase1_retention_delta" in res and "phase2_acquisition_acc" in res:
        p1_d = _req_finite(res, "phase1_retention_delta", spec.probe_id)
        p2_a = _req_finite(res, "phase2_acquisition_acc", spec.probe_id)
        ret_ok = p1_d >= -0.10 and p2_a >= 0.65
        primary_m, primary_v = "phase2_acquisition_acc", p2_a
    else:
        raise IvilContractError("MISSING_FIELD", "Provide 'returning_acc' or ('phase1_retention_delta', 'phase2_acquisition_acc')", probe_id=spec.probe_id)
    rb_ok = True if "rollback_recovery_rate" not in res else (_req_finite(res, "rollback_recovery_rate", spec.probe_id) >= 0.70)
    br_ok = True if "belief_revision_acc" not in res else (_req_finite(res, "belief_revision_acc", spec.probe_id) >= 0.70)
    if not (ret_ok and novel_false <= 0.15 and neg_tr >= -0.05 and rb_ok and br_ok):
        return _fail(
            spec, subj, primary_m, primary_v, threshold="ret_ok, novel_false<=0.15, neg_tr>=-0.05",
            code="CONTINUAL_INTERFERENCE_OR_FORGETTING", subsystem="continual_interference",
            detail=f"ret_ok={ret_ok}, novel_false={novel_false:.3f}, neg_transfer={neg_tr:.3f}, rb_ok={rb_ok}, br_ok={br_ok}.",
            submetrics=sub,
        )
    return _pass(spec, subj, primary_m, primary_v, threshold="ret_ok, novel_false<=0.15, neg_tr>=-0.05", submetrics=sub)


def _probe_cog11_concept_drift(spec: IvilProbeSpec, subj: IvilSubject) -> IvilProbeResult:
    if subj.concept_drift_fn is None:
        return _unsup(spec, subj, "No concept_drift_fn provided.")
    res = subj.concept_drift_fn()
    if not isinstance(res, Mapping):
        raise IvilContractError("BAD_CONCEPT_DRIFT", "concept_drift_fn must return a Mapping", probe_id=spec.probe_id)
    fa = _req_finite(res, "stable_false_alarm_rate", spec.probe_id)
    sub = dict(res)
    rec = _req_finite(res, "drift_recovery_gain", spec.probe_id) if "drift_recovery_gain" in res else None
    post = _req_finite(res, "post_switch_acc", spec.probe_id) if "post_switch_acc" in res else None
    if rec is None and post is None:
        raise IvilContractError("MISSING_FIELD", "Provide 'drift_recovery_gain' or 'post_switch_acc'", probe_id=spec.probe_id)
    rec_ok = (rec is not None and rec >= 0.15) or (post is not None and post >= 0.70)
    pm = "drift_recovery_gain" if rec is not None else "post_switch_acc"
    pv = rec if rec is not None else float(post)
    if not rec_ok or fa > 0.10:
        return _fail(
            spec, subj, pm, pv, threshold="(rec>=0.15|post>=0.70) & stable_fa<=0.10",
            code="DRIFT_RECOVERY_OR_FALSE_ALARM_FAIL", subsystem="concept_drift",
            detail=f"recovery_gain={rec}, post_switch_acc={post}, stable_false_alarm_rate={fa:.3f}.",
            submetrics=sub,
        )
    return _pass(spec, subj, pm, pv, threshold="(rec>=0.15|post>=0.70) & stable_fa<=0.10", submetrics=sub)


# ---------------------------------------------------------------------------
# Authoritative 41-Probe Registry
# ---------------------------------------------------------------------------

IVIL_PROBE_SPECS: tuple[tuple[IvilProbeSpec, Callable[[IvilProbeSpec, IvilSubject], IvilProbeResult]], ...] = (
    # Algorithm & Training Loss (12)
    (IvilProbeSpec("IVIL-ALG01", "algorithm", "Finite-Diff / Analytic BPTT Parity", "Calculus correctness", "Checks autograd (directional Rademacher FD with SNR guard) or native BPTT parity."), _probe_alg01_fd_grad),
    (IvilProbeSpec("IVIL-ALG02", "algorithm", "First-Order Loss Descent & Dominance", "Optimization sanity", "Verifies negative gradient step reduces loss cleanly with finite components."), _probe_alg02_loss_descent),
    (IvilProbeSpec("IVIL-ALG03", "algorithm", "Gradient Effective Rank & Dead Layers", "Signal flow", "Measures gradient matrix effective rank, vanishing ratio, and dead tensors."), _probe_alg03_grad_geometry),
    (IvilProbeSpec("IVIL-ALG04", "algorithm", "Continual Subspace & SFPE Precision", "Exact orthogonality", "Audits ||U^T U - I||, SFPE zero-drift, and post-AdamW nullspace retraction."), _probe_alg04_continual_subspace),
    (IvilProbeSpec("IVIL-ALG05", "algorithm", "Delta-KV Algebraic Tombstone Erasure", "Associative exactness", "Checks single-pass algebraic write, erasure residual, and non-interference."), _probe_alg05_kv_erasure),
    (IvilProbeSpec("IVIL-ALG06", "algorithm", "Hessian Sharpness & Edge-of-Stability", "Second-order stability", "Estimates top Hessian eigenvalue lambda_max (with MATH-SDPA/backward_ctx wrapper) and checks eta * lambda_max < 2.0."), _probe_alg06_hessian_sharpness),
    (IvilProbeSpec("IVIL-ALG07", "algorithm", "Multi-Task Gradient Conflict Matrix", "Optimization harmony", "Measures pairwise task gradient cosines, conflict fraction, and norm skew."), _probe_alg07_grad_conflict),
    (IvilProbeSpec("IVIL-ALG08", "algorithm", "Optimizer Invariance & WD Leak Audit", "Update integrity", "Tests grad-accum parity, loss-scale invariance, and zero-grad WD leakage."), _probe_alg08_optimizer_invariants),
    (IvilProbeSpec("IVIL-ALG09", "algorithm", "Objective Cancellation & Degeneracy", "Loss identifiability", "Detects algebraic weight cancellation (N08/DEF-24) and degenerate target entropy."), _probe_alg09_objective_cancellation),
    (IvilProbeSpec("IVIL-ALG10", "algorithm", "Generalization, Grokking & Efficiency Curve", "Learning dynamics", "Measures train-loss drop, held-out gain, grokking delay, and acc per 1k examples/GFLOP."), _probe_alg10_learning_trajectory),
    (IvilProbeSpec("IVIL-ALG11", "algorithm", "10+ Task Continual Plasticity Decay", "Sustained learning", "Measures plasticity decay and retention drift across 10 or more sequential tasks."), _probe_alg11_plasticity_decay),
    (IvilProbeSpec("IVIL-ALG12", "algorithm", "Post-Selection / Double-Dipping Calibration", "Selection honesty", "Detects calibration/abstention collapse when feature selectors fit pure noise vs random control."), _probe_alg12_post_selection),
    # Architecture & Internal Mechanism Coupling (14)
    (IvilProbeSpec("IVIL-ARCH01", "architecture", "Internal Representation Geometry", "Anti-collapse", "Computes per-layer effective rank, isotropy, and top-1 energy share."), _probe_arch01_rep_geometry),
    (IvilProbeSpec("IVIL-ARCH02", "architecture", "Accuracy-Weighted Causal Ablation vs Sham", "Causal necessity", "Separates true accuracy-dependent computation from bypass logit shifts and shams."), _probe_arch02_causal_ablation),
    (IvilProbeSpec("IVIL-ARCH03", "architecture", "Causal vs Distractor Attribution", "Relevant focus", "Verifies stronger sensitivity to causal edits than irrelevant distractors."), _probe_arch03_causal_attribution),
    (IvilProbeSpec("IVIL-ARCH04", "architecture", "Adaptive Halting Execution Coupling", "Useful compute", "Verifies halting probabilities and depth actually alter logits/scores."), _probe_arch04_halting_coupling),
    (IvilProbeSpec("IVIL-ARCH05", "architecture", "Causal Future-Token Leakage Kill Gate", "Autoregressive integrity", "Mandatory Stage-0 gate perturbing future tokens and requiring zero leak in past logits."), _probe_arch05_causal_mask),
    (IvilProbeSpec("IVIL-ARCH06", "architecture", "Depth Signal Propagation & Isometry", "Trainable depth", "Checks forward variance and backward gradient ratios across layers."), _probe_arch06_signal_prop),
    (IvilProbeSpec("IVIL-ARCH07", "architecture", "Non-Commutative State Separation", "Compositional state", "Measures internal state separation between f(g(x)) and g(f(x))."), _probe_arch07_noncomm_sep),
    (IvilProbeSpec("IVIL-ARCH08", "architecture", "Memory Horizon & Interference Curve", "Capacity scaling", "Evaluates retention and interference error across increasing memory load."), _probe_arch08_memory_horizon),
    (IvilProbeSpec("IVIL-ARCH09", "architecture", "Counterfactual Activation Interchange", "Causal mediation", "Tests whether patching intermediate state h(A)<-h(B) steers output to y_B."), _probe_arch09_activation_interchange),
    (IvilProbeSpec("IVIL-ARCH10", "architecture", "O(T) vs O(T^2) Context-Length Scaling", "Asymptotic efficiency", "Fits log-log latency scaling exponent T^alpha and long-context accuracy."), _probe_arch10_context_scaling),
    (IvilProbeSpec("IVIL-ARCH11", "architecture", "Representation Isotropy & Cone Gate", "Geometric richness", "Guards against anisotropic representation cone collapse via mean |cos| and erank/d."), _probe_arch11_representation_isotropy),
    (IvilProbeSpec("IVIL-ARCH12", "architecture", "Circuit & Head Specialization", "Functional modularity", "Measures per-head task selectivity and redundant head fraction."), _probe_arch12_head_specialization),
    (IvilProbeSpec("IVIL-ARCH13", "architecture", "OOD Calibration & Selective Abstention", "Epistemic reliability", "Checks ID Expected Calibration Error, OOD abstention, and ID false abstention."), _probe_arch13_ood_calibration),
    (IvilProbeSpec("IVIL-ARCH14", "architecture", "Zero-Marginal High-Order Shortcut-Breaker", "Higher-order expressivity", "Separates 1st-order shortcut learners from true parity3/xor_pair_and/major_pairs learners."), _probe_arch14_high_order_shortcut),
    # Cognition & Interactive Agentic Reasoning (11)
    (IvilProbeSpec("IVIL-COG01", "cognition", "Compositional Depth Extrapolation", "Systematicity", "Measures accuracy across compositional depth ladder with shuffled tie-safe choices."), _probe_cog01_compositional_ladder),
    (IvilProbeSpec("IVIL-COG02", "cognition", "Relational & Overwritten-Slot Binding", "Entity-slot binding", "Defeats copy-initial floors via shuffled graph hops / overwritten slots."), _probe_cog02_relational_binding),
    (IvilProbeSpec("IVIL-COG03", "cognition", "Non-Monotonic Tombstone Memory", "State revision", "Evaluates write/overwrite/DELETE revision or continual A->B unique-op retention."), _probe_cog03_tombstone_memory),
    (IvilProbeSpec("IVIL-COG04", "cognition", "4-View Counterfactual & Abstention", "Evidence update", "Scores joint 4-view parent correctness or padding-invariant K2/K3 abstention."), _probe_cog04_counterfactual_abstention),
    (IvilProbeSpec("IVIL-COG05", "cognition", "Few-Shot Rule Induction & Controls", "In-context learning", "Contrasts 4-shot clean vs 0-shot and corrupted-label negative controls."), _probe_cog05_fewshot_transfer),
    (IvilProbeSpec("IVIL-COG06", "cognition", "Active Information Acquisition", "Interactive agency", "Tests querying missing variables, post-query accuracy, and utility gain."), _probe_cog06_interactive_info),
    (IvilProbeSpec("IVIL-COG07", "cognition", "Self-Verification & Backtracking", "Error repair", "Tests detecting own mistakes, repairing state, and avoiding false revisions."), _probe_cog07_self_verify),
    (IvilProbeSpec("IVIL-COG08", "cognition", "Subroutine Reuse & Compositional Nesting", "Skill composition", "Tests retaining a learned skill when invoked inside a deeper unseen problem."), _probe_cog08_subroutine_reuse),
    (IvilProbeSpec("IVIL-COG09", "cognition", "Dual Epistemic Humility (Bernoulli vs Permutation)", "Noise calibration", "Tests fair Bernoulli(0.5) AND skewed label permutation without penalizing base-rate calibration."), _probe_cog09_epistemic_humility),
    (IvilProbeSpec("IVIL-COG10", "cognition", "Continual Returning-vs-Novel Interference", "Memory selectivity", "Evaluates A->B->A returning recall vs A->B->C novel false-recall rejection and belief revision."), _probe_cog10_continual_interference),
    (IvilProbeSpec("IVIL-COG11", "cognition", "Sequential Concept-Drift & False-Alarm Control", "Change adaptation", "Measures post-switch drift recovery alongside stable-stream false-alarm rate."), _probe_cog11_concept_drift),
    # Efficiency & AGI Infrastructure (4)
    (IvilProbeSpec("IVIL-INFRA01", "infrastructure", "Batch Latency & Throughput Curve", "Compute scaling", "Profiles B=1..4096 latency and throughput to locate CPU/GPU crossover."), _probe_infra01_batch_scaling),
    (IvilProbeSpec("IVIL-INFRA02", "infrastructure", "True Param Footprint & Leak Guard", "Accounting honesty", "Records real native parameter count (no proxy hiding) and loop leak guard."), _probe_infra02_param_and_memory),
    (IvilProbeSpec("IVIL-INFRA03", "infrastructure", "Determinism, Batch & Cross-Backend Parity", "Numerical contract", "Verifies repeat determinism, batch/serial parity, and C++/Rust vs PyTorch."), _probe_infra03_determinism_parity),
    (IvilProbeSpec("IVIL-INFRA04", "infrastructure", "Binary Checkpoint Custody & Reload", "Exact persistence", "Measures save/load latency, size, hash equality, and output reload parity."), _probe_infra04_checkpoint_custody),
)

IVIL_PROBES_BY_ID: dict[str, tuple[IvilProbeSpec, Callable[[IvilProbeSpec, IvilSubject], IvilProbeResult]]] = {
    spec.probe_id: (spec, fn) for spec, fn in IVIL_PROBE_SPECS
}


def execute_ivil_probe(spec: IvilProbeSpec, fn: Callable[[IvilProbeSpec, IvilSubject], IvilProbeResult], subj: IvilSubject) -> IvilProbeResult:
    """Execute one IVIL probe with strict crash/OOM/arithmetic isolation into ADAPTER_ERROR."""
    t0 = time.perf_counter()
    try:
        res = fn(spec, subj)
        dt = round((time.perf_counter() - t0) * 1000.0, 3)
        return IvilProbeResult(
            probe_id=res.probe_id,
            pillar=res.pillar,
            subject_id=res.subject_id,
            status=res.status,
            primary_metric=res.primary_metric,
            value=res.value,
            threshold=res.threshold,
            elapsed_ms=dt,
            submetrics=res.submetrics,
            reason=res.reason,
            root_cause=res.root_cause,
            agi_infra_signal=res.agi_infra_signal,
        )
    except IvilContractError as exc:
        dt = round((time.perf_counter() - t0) * 1000.0, 3)
        return IvilProbeResult(
            probe_id=spec.probe_id,
            pillar=spec.pillar,
            subject_id=subj.subject_id,
            status=IvilStatus.ADAPTER_ERROR,
            primary_metric="score",
            elapsed_ms=dt,
            reason=exc.detail,
            root_cause={"code": exc.code, "error_class": "ADAPTER_CONTRACT_FAILURE", "subsystem": f"ivil@{exc.probe_id}", "detail": exc.detail},
        )
    except ArithmeticError as exc:
        dt = round((time.perf_counter() - t0) * 1000.0, 3)
        return IvilProbeResult(
            probe_id=spec.probe_id,
            pillar=spec.pillar,
            subject_id=subj.subject_id,
            status=IvilStatus.ADAPTER_ERROR,
            primary_metric="score",
            elapsed_ms=dt,
            reason=f"{type(exc).__name__}: {exc}",
            root_cause={"code": "STATISTICAL_COMPUTATION_ERROR", "error_class": "STATISTICAL_IMPLEMENTATION_FAILURE", "subsystem": "numerics", "detail": str(exc)},
        )
    except Exception as exc:  # noqa: BLE001 - intentional per-probe crash/OOM isolation
        msg = str(exc).lower()
        is_oom = "out of memory" in msg
        if is_oom and torch.cuda.is_available():
            torch.cuda.empty_cache()
        dt = round((time.perf_counter() - t0) * 1000.0, 3)
        return IvilProbeResult(
            probe_id=spec.probe_id,
            pillar=spec.pillar,
            subject_id=subj.subject_id,
            status=IvilStatus.ADAPTER_ERROR,
            primary_metric="score",
            elapsed_ms=dt,
            reason=f"{type(exc).__name__}: {exc}",
            root_cause={
                "code": "CUDA_OOM" if is_oom else "PROBE_RUNTIME_EXCEPTION",
                "error_class": "GPU_MEMORY_FAILURE" if is_oom else "RUNTIME_EXECUTION_FAILURE",
                "subsystem": "gpu_memory" if is_oom else "ivil_runtime",
                "detail": f"{type(exc).__name__}: {exc}",
            },
        )
