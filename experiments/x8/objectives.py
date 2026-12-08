"""X8 learning objectives integrating HEXCORE N07, N08, N09, endomorphic closure, and HexCoreMuonV2."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.x7.objectives import _encode
from experiments.x8.hexcore import HexCoreMuonV2

X8_OBJECTIVES: tuple[str, ...] = (
    "pure-ce",
    "n07-decoupled-ce",
    "n08-trajsup-ce",
    "hexcore-combined",
    "hexcore-dsr-continual",
    "naive-polarized-ce",
)


def _masked_token_ce(
    log_p: torch.Tensor,
    token_ids: torch.Tensor,
    eligible: torch.Tensor,
    *,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    dev_type = "cuda" if log_p.device.type == "cuda" else "cpu"
    with torch.amp.autocast(dev_type, enabled=False):
        lp = log_p[:, :-1].float()
        tgt = token_ids[:, 1:].long()
        mask = eligible[:, 1:].bool()
        nll = -lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        if weights is not None:
            w = weights[:, 1:].float() * mask.float()
        else:
            w = mask.float()
        denom = w.sum().clamp_min(1.0)
        return (nll * w).sum() / denom


def _trajectory_step_weights(cases: Sequence[Mapping[str, Any]], token_ids: torch.Tensor, eligible: torch.Tensor) -> torch.Tensor:
    """N08 trajectory supervision weight mask: emphasizes intermediate STEP traces + ANSWER tokens."""
    w = torch.ones_like(eligible, dtype=torch.float32)
    for b, case in enumerate(cases):
        has_trace = bool(case.get("trajectory_steps") or "STEP" in str(case.get("target", "")))
        if has_trace:
            # Upweight multi-step trajectory targets to break CE-32 terminal-only identifiability wall
            w[b] = torch.where(eligible[b], torch.full_like(w[b], 1.5), w[b])
    return w


def compute_x8_loss(
    model: nn.Module,
    cases: Sequence[Mapping[str, Any]],
    *,
    objective: str = "pure-ce",
    closure_weight: float = 0.05,
    max_length: int | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute X8 objective loss and rich telemetry for GAUNTLET diagnostics."""
    if objective not in X8_OBJECTIVES:
        raise ValueError(f"Unsupported X8 objective: {objective!r}")
    device = next(model.parameters()).device
    ctx = int(max_length if max_length is not None else getattr(model, "max_ctx", 640))
    ids, eligible, pos, mask, ends = _encode(cases, max_length=ctx, device=device)

    out = model(ids, pos, mask, prompt_end_positions=ends)
    log_p = out["log_p_unified"]
    base_ce = _masked_token_ce(log_p, ids, eligible)

    metrics: dict[str, Any] = {
        "objective": objective,
        "base_ce": float(base_ce.detach().item()),
        "alpha_mean": float(out["router_alpha"].detach().mean().item())
        if "router_alpha" in out
        else 0.0,
        "frac_alpha_lt_005": float((out["router_alpha"].detach() < 0.05).float().mean().item())
        if "router_alpha" in out
        else 0.0,
        "closure_loss": float(out["closure_loss"].detach().item())
        if "closure_loss" in out
        else 0.0,
    }

    if objective == "pure-ce":
        metrics["total_loss"] = metrics["base_ce"]
        return base_ce, metrics

    if objective == "naive-polarized-ce":
        # Negative-discovery comparator (CE-31): naive symmetric polarization drives alpha -> 0
        if "router_alpha" in out:
            alpha = out["router_alpha"].float()
            polar = 0.15 * (alpha * (1.0 - alpha)).mean()
            total = base_ce + polar
            metrics["polar_loss"] = float(polar.detach().item())
        else:
            total = base_ce
        metrics["total_loss"] = float(total.detach().item())
        return total, metrics

    if objective == "n07-decoupled-ce":
        if hasattr(model, "hexcore_router") and "z_lang" in out and "z_state" in out:
            n07_loss, n07_stats = model.hexcore_router.decoupled_training_loss(
                out["z_lang"][:, :-1],
                out["z_state"][:, :-1],
                out["router_alpha"][:, :-1],
                ids[:, 1:],
                mask=eligible[:, 1:],
            )
            closure = out.get("closure_loss", base_ce.new_zeros(()))
            total = 0.5 * base_ce + 0.5 * n07_loss + closure_weight * closure
            metrics.update(n07_stats)
        else:
            total = base_ce
        metrics["total_loss"] = float(total.detach().item())
        return total, metrics

    if objective == "n08-trajsup-ce":
        step_w = _trajectory_step_weights(cases, ids, eligible)
        traj_ce = _masked_token_ce(log_p, ids, eligible, weights=step_w)
        closure = out.get("closure_loss", base_ce.new_zeros(()))
        total = traj_ce + closure_weight * closure
        metrics["traj_ce"] = float(traj_ce.detach().item())
        metrics["total_loss"] = float(total.detach().item())
        return total, metrics

    if objective == "hexcore-combined":
        step_w = _trajectory_step_weights(cases, ids, eligible)
        traj_ce = _masked_token_ce(log_p, ids, eligible, weights=step_w)
        closure = out.get("closure_loss", base_ce.new_zeros(()))
        if hasattr(model, "hexcore_router") and "z_lang" in out and "z_state" in out:
            n07_loss, n07_stats = model.hexcore_router.decoupled_training_loss(
                out["z_lang"][:, :-1],
                out["z_state"][:, :-1],
                out["router_alpha"][:, :-1],
                ids[:, 1:],
                mask=eligible[:, 1:],
            )
            metrics.update(n07_stats)
            total = 0.5 * traj_ce + 0.5 * n07_loss + closure_weight * closure
        else:
            total = traj_ce + closure_weight * closure
        metrics["traj_ce"] = float(traj_ce.detach().item())
        metrics["total_loss"] = float(total.detach().item())
        return total, metrics

    if objective == "hexcore-dsr-continual":
        closure = out.get("closure_loss", base_ce.new_zeros(()))
        if hasattr(model, "hexcore_router") and "z_lang" in out and "z_state" in out:
            n07_loss, n07_stats = model.hexcore_router.decoupled_training_loss(
                out["z_lang"][:, :-1],
                out["z_state"][:, :-1],
                out["router_alpha"][:, :-1],
                ids[:, 1:],
                mask=eligible[:, 1:],
            )
            metrics.update(n07_stats)
            total = 0.5 * base_ce + 0.5 * n07_loss + closure_weight * closure
        else:
            total = base_ce + closure_weight * closure
        metrics["total_loss"] = float(total.detach().item())
        return total, metrics

    raise AssertionError(f"Unhandled objective: {objective}")


def build_x8_optimizer(
    model: nn.Module,
    *,
    objective: str,
    lr: float = 1e-4,
    weight_decay: float = 0.01,
) -> torch.optim.Optimizer:
    """Build HexCoreMuonV2 for HEXCORE combined objectives and AdamW for matched references."""
    if objective in ("hexcore-combined", "n07-decoupled-ce"):
        return HexCoreMuonV2(
            model.parameters(),
            lr=lr,
            muon_lr=lr * 2.0,
            weight_decay=weight_decay,
            spectral_clip=2.5,
        )
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
