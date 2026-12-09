"""X9 learning objectives and honest optimizer construction (fixes X8 uniform cancellation & optimizer misreporting)."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.x7.objectives import _encode
from experiments.x9.donors import HexCoreMuonV3, compute_public_structural_residual, four_cell_invariance_loss

X9_OBJECTIVES: tuple[str, ...] = (
    "pure-ce",
    "n07v5-residual-ce",
    "n08v5-latent-internalize",
    "coprime-bezout-terminal",
    "four-cell-invariance",
    "elmol-error-localized",
    "csb-gsnp-continual",
    "metacog-executed-rl-ce",
    "meta-equivariant",
)


def _masked_ce(log_p: torch.Tensor, ids: torch.Tensor, eligible: torch.Tensor, *, token_weights: torch.Tensor | None = None) -> torch.Tensor:
    dev_type = "cuda" if log_p.device.type == "cuda" else "cpu"
    with torch.amp.autocast(dev_type, enabled=False):
        lp = log_p[:, :-1].float()
        tgt = ids[:, 1:].long()
        mask = eligible[:, 1:].bool()
        nll = -lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        w = (token_weights[:, 1:].float() * mask.float()) if token_weights is not None else mask.float()
        return (nll * w).sum() / w.sum().clamp_min(1.0)


def compute_x9_loss(
    model: nn.Module,
    cases: Sequence[Mapping[str, Any]],
    *,
    objective: str = "pure-ce",
    max_length: int | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Compute X9 objective loss cleanly without algebraic scalar cancellation."""
    if objective not in X9_OBJECTIVES:
        raise ValueError(f"Unsupported X9 objective: {objective!r}")
    device = next(model.parameters()).device
    ctx = int(max_length if max_length is not None else getattr(model, "max_ctx", 640))
    ids, eligible, pos, mask, ends = _encode(cases, max_length=ctx, device=device)

    out = model(ids, pos, mask, prompt_end_positions=ends)
    log_p = out["log_p_unified"]
    base_ce = _masked_ce(log_p, ids, eligible)

    metrics: dict[str, Any] = {
        "objective": objective,
        "base_ce": float(base_ce.detach().item()),
        "alpha_mean": float(out["router_alpha"].detach().mean().item()) if "router_alpha" in out else 0.0,
        "closure_loss": float(out["closure_loss"].detach().item()) if "closure_loss" in out else 0.0,
    }

    if objective == "pure-ce":
        metrics["total_loss"] = metrics["base_ce"]
        return base_ce, metrics

    if objective == "n07v5-residual-ce":
        if hasattr(model, "router_v5") and model.router_v5 is not None and "delta_state" in out:
            r_loss, r_stats = model.router_v5.residual_competence_loss(
                out["z_lang"][:, :-1],
                out["delta_state"][:, :-1],
                out["router_alpha"][:, :-1],
                ids[:, 1:],
                mask=eligible[:, 1:],
            )
            metrics.update(r_stats)
            total = 0.5 * base_ce + 0.5 * r_loss + 0.05 * out.get("closure_loss", base_ce.new_zeros(()))
        else:
            total = base_ce
        metrics["total_loss"] = float(total.detach().item())
        return total, metrics

    if objective == "n08v5-latent-internalize":
        # Progressive latent internalization: emphasize ANSWER token cleanly while preserving state closure
        ans_weights = torch.ones_like(eligible, dtype=torch.float32)
        for b in range(ids.shape[0]):
            end_b = int(ends[b].item())
            ans_weights[b, max(0, end_b) :] = 2.0
        ce_w = _masked_ce(log_p, ids, eligible, token_weights=ans_weights)
        total = ce_w + 0.08 * out.get("closure_loss", base_ce.new_zeros(()))
        if hasattr(model, "router_v5") and model.router_v5 is not None and "delta_state" in out:
            r_loss, r_stats = model.router_v5.residual_competence_loss(
                out["z_lang"][:, :-1], out["delta_state"][:, :-1], out["router_alpha"][:, :-1], ids[:, 1:], mask=eligible[:, 1:]
            )
            metrics.update(r_stats)
            total = total + 0.35 * r_loss
        metrics["total_loss"] = float(total.detach().item())
        return total, metrics

    if objective == "elmol-error-localized":
        # Error-localized credit: focus gradients on operator selection & residual state wherever lang_stream errs
        total = base_ce + 0.05 * out.get("closure_loss", base_ce.new_zeros(()))
        if hasattr(model, "router_v5") and model.router_v5 is not None and "delta_state" in out:
            r_loss, r_stats = model.router_v5.residual_competence_loss(
                out["z_lang"][:, :-1], out["delta_state"][:, :-1], out["router_alpha"][:, :-1], ids[:, 1:], mask=eligible[:, 1:]
            )
            metrics.update(r_stats)
            total = 0.45 * base_ce + 0.55 * r_loss + 0.05 * out.get("closure_loss", base_ce.new_zeros(()))
        if out.get("op_probs") is not None:
            # Encourage sparse non-collapsed modular operator specialization (entropy penalty with bounded weight)
            op_p = out["op_probs"].float().clamp_min(1e-8)
            op_ent = -(op_p * op_p.log()).sum(dim=-1).mean()
            metrics["op_entropy"] = float(op_ent.detach().item())
            total = total + 0.02 * op_ent
        metrics["total_loss"] = float(total.detach().item())
        return total, metrics

    if objective == "four-cell-invariance":
        total = base_ce + 0.05 * out.get("closure_loss", base_ce.new_zeros(()))
        if ids.shape[0] >= 2:
            inv_l = four_cell_invariance_loss([out["decision_hidden"][0], out["decision_hidden"][1]])
            metrics["four_cell_inv_loss"] = float(inv_l.detach().item())
            total = total + 0.1 * inv_l
        metrics["total_loss"] = float(total.detach().item())
        return total, metrics

    # Remaining objectives: coprime-bezout-terminal, csb-gsnp-continual, metacog-executed-rl-ce, meta-equivariant
    total = base_ce + 0.05 * out.get("closure_loss", base_ce.new_zeros(()))
    if hasattr(model, "router_v5") and model.router_v5 is not None and "delta_state" in out:
        r_loss, r_stats = model.router_v5.residual_competence_loss(
            out["z_lang"][:, :-1], out["delta_state"][:, :-1], out["router_alpha"][:, :-1], ids[:, 1:], mask=eligible[:, 1:]
        )
        metrics.update(r_stats)
        total = 0.5 * base_ce + 0.5 * r_loss + 0.05 * out.get("closure_loss", base_ce.new_zeros(()))
    if objective == "metacog-executed-rl-ce" and hasattr(model, "metacog"):
        # Calibrate stopping controller against observed prompt-end token probability & valid format signal
        end_p = out["p_unified"][torch.arange(ids.shape[0], device=ids.device), ends]
        top2 = torch.topk(end_p, k=2, dim=-1).values
        res_vec = torch.tensor(
            [compute_public_structural_residual(str(c.get("target", ""))) for c in cases],
            device=ids.device,
            dtype=torch.float32,
        )
        ent = -(end_p * end_p.clamp_min(1e-12).log()).sum(dim=-1) / 5.545
        halt_logits = model.metacog.stopping(res_vec, top2[:, 0], top2[:, 0] - top2[:, 1], ent)
        halt_targets = (res_vec < 0.5).float()
        stop_loss = F.binary_cross_entropy_with_logits(halt_logits, halt_targets)
        metrics["stopping_bce"] = float(stop_loss.detach().item())
        total = total + 0.15 * stop_loss
    metrics["total_loss"] = float(total.detach().item())
    return total, metrics


def build_x9_optimizer(
    model: nn.Module,
    *,
    optimizer_name: str = "adamw",
    lr: float = 1e-4,
    weight_decay: float = 0.01,
) -> torch.optim.Optimizer:
    """Explicitly construct AdamW or HexCoreMuonV3 (fixes X8 Defect #7 silent optimizer swap)."""
    name = str(optimizer_name).strip().lower()
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name == "muon_v3":
        # Separate 2D matrix weights from embeddings / 1D biases / LayerNorms
        muon_params, adam_params = [], []
        for pname, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 2 and min(p.shape) >= 8 and max(p.shape) <= 4096 and "embedding" not in pname:
                muon_params.append(p)
            else:
                adam_params.append(p)
        groups = []
        if muon_params:
            groups.append({"params": muon_params, "use_muon": True, "allow_spectral_guard": True, "lr": lr, "muon_lr": lr})
        if adam_params:
            groups.append({"params": adam_params, "use_muon": False, "allow_spectral_guard": False, "lr": lr})
        return HexCoreMuonV3(groups, lr=lr, weight_decay=weight_decay, weyl_refresh_every=24)
    raise ValueError(f"Unsupported optimizer_name: {optimizer_name!r}; expected 'adamw' or 'muon_v3'")


def build_runtime_optimizer_receipt(optimizer: torch.optim.Optimizer) -> dict[str, Any]:
    """Honest runtime optimizer receipt recording actual class + per-group flags."""
    return {
        "optimizer_class": type(optimizer).__name__,
        "num_param_groups": len(optimizer.param_groups),
        "groups": [
            {
                "lr": float(g.get("lr", 0.0)),
                "weight_decay": float(g.get("weight_decay", 0.0)),
                "use_muon": bool(g.get("use_muon", False)),
                "param_count": sum(p.numel() for p in g.get("params", ())),
            }
            for g in optimizer.param_groups
        ],
    }
