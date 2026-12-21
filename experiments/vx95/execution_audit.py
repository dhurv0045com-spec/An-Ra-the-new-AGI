"""Code-verified execution survival audit: X9-Metacog -> V9.1 Utility(base.core).

Compares three matched wrappers over the exact same Utility decision head & prompt contract:
  1. extracted_core: existing Utility(base, mode) which keeps base.core ONLY
  2. complete_wrapper: invokes full X9-Metacog wrapper forward path into matched decision head
  3. selected_subset: retains P-Ref+ evidence/copy path + base.core, explicitly excluding
     the defective A13/metacog halt head

Instruments per-submodule forward call counts, tensor norms & finiteness, nonzero gradient
coverage on contrasting targets, parameter deltas after 1 AdamW step, strict optimizer
ownership, save/reload equality, and output change after reversible interventions.
"""

from __future__ import annotations

import io
import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from anra_v5.elendril.representation import UTF8, SpecialToken
from experiments.v9.data import training as decision_training
from experiments.v9.readout import ACTIONS, factor
from experiments.v91.model import Utility, fields
from experiments.x9.models import build_x9_model
from v5_model.core import packed_layout
from v5_training.optimizer import validate_parameter_ownership


def _audit_prompts_and_targets(seed: int = 7) -> tuple[list[str], list[int]]:
    cases, _ = decision_training(seed, 0, "variable")
    # Pick 4 contrasting examples spanning distinct actions when available
    chosen: list[dict[str, Any]] = []
    seen_targets: set[str] = set()
    for row in cases:
        t = str(row["target"])
        if t not in seen_targets:
            chosen.append(row)
            seen_targets.add(t)
        if len(chosen) == 4:
            break
    for row in cases:
        if len(chosen) == 4:
            break
        if row not in chosen:
            chosen.append(row)
    return [str(r["prompt"]) for r in chosen], [ACTIONS.index(r["target"]) for r in chosen]


def _encode_prompts(prompts, max_ctx: int, device: torch.device):
    tokens, prices = [], []
    for prompt in prompts:
        masked, cents = factor(prompt)
        ids = [UTF8.bos_id, *UTF8.encode(masked), UTF8.special(SpecialToken.ANSWER)]
        if len(ids) > max_ctx:
            raise ValueError(f"Prompt exceeds max_ctx={max_ctx}")
        tokens.append(torch.tensor(ids, dtype=torch.long))
        prices.append(cents)
    batch = nn.utils.rnn.pad_sequence(tokens, batch_first=True, padding_value=UTF8.pad_id).to(device)
    pos, mask = packed_layout(torch.zeros_like(batch), torch_module=torch)
    ends = torch.tensor([len(t) - 1 for t in tokens], device=device)
    return batch, pos, mask, ends, prices


class AuditedUtilityWrapper(nn.Module):
    """Matched Utility decision wrapper for survival auditing (complete_wrapper or selected_subset)."""

    def __init__(self, base: nn.Module, variant: str, mode: str = "byte_value") -> None:
        super().__init__()
        if variant not in ("complete_wrapper", "selected_subset"):
            raise ValueError(f"Unknown audit variant: {variant!r}")
        self.variant = variant
        self.mode = mode
        self.max_ctx = base.max_ctx
        self.base = base
        self.actions = nn.Linear(base.d_model, 4)
        self.wrapper_proj = nn.Linear(base.vocab_size, base.d_model, bias=False)
        nn.init.normal_(self.wrapper_proj.weight, std=0.02)
        self.copy_gate = nn.Parameter(torch.tensor(0.25))
        self.register_buffer("_muted", torch.tensor(False))

        if variant == "selected_subset":
            # Explicitly exclude defective A13/metacog halt controller & unused wrapper heads
            # by disabling gradients on router_v5/executor/metacog when bypassed.
            for attr in ("router_v5", "executor", "metacog"):
                mod = getattr(self.base, attr, None)
                if isinstance(mod, nn.Module):
                    for p in mod.parameters():
                        p.requires_grad_(False)

    def _unit_slope(self) -> torch.Tensor:
        q = self.actions.weight.new_tensor(-0.6931471805599453)
        return torch.cat((q.view(1), q.new_zeros(3)))

    def forward(self, prompts, *, mute: bool = False) -> torch.Tensor:
        device = self.actions.weight.device
        batch, pos, mask, ends, prices = _encode_prompts(prompts, self.max_ctx, device)
        row_idx = torch.arange(len(prompts), device=device)
        is_muted = mute or bool(self._muted.item())

        if self.variant == "complete_wrapper":
            fwd = self.base(batch, pos, mask, prompt_end_positions=ends)
            h_core = fwd["decision_hidden"].float()
            end_logp = fwd["log_p_unified"][row_idx, ends].float()
            h_wrap = self.wrapper_proj(end_logp)
            h = h_core if is_muted else (h_core + self.copy_gate * h_wrap)
        else:
            # selected_subset: core hidden + P-Ref+ copy/evidence residual (no router_v5/executor/metacog)
            h_seq = self.base.core.forward_hidden(batch, pos, mask)
            h_core = h_seq[row_idx, ends].float()
            # Use core's embedding evidence summary as the matched lightweight copy/evidence path
            emb_mean = self.base.core.embedding(batch).float().mean(dim=1)
            h = h_core if is_muted else (h_core + self.copy_gate * emb_mean)

        logits = self.actions(h).float()
        scores = logits + (logits.new_tensor(prices)[:, None] / 100.0) * self._unit_slope()
        return scores


def _submodule_exclusion_report(base: nn.Module, extracted: Utility) -> dict[str, Any]:
    base_params = {n: p.numel() for n, p in base.named_parameters()}
    core_ids = {id(p) for p in extracted.core.parameters()}
    retained, excluded = {}, {}
    for n, p in base.named_parameters():
        if id(p) in core_ids:
            retained[n] = p.numel()
        else:
            excluded[n] = p.numel()
    excluded_top_modules = sorted({n.split(".")[0] for n in excluded})
    return {
        "x9_metacog_total_params": sum(base_params.values()),
        "utility_retained_from_base_params": sum(retained.values()),
        "utility_excluded_from_base_params": sum(excluded.values()),
        "excluded_fraction": round(
            sum(excluded.values()) / max(1, sum(base_params.values())), 6
        ),
        "excluded_top_modules": excluded_top_modules,
        "excluded_module_param_counts": {
            mod: sum(v for k, v in excluded.items() if k.split(".")[0] == mod)
            for mod in excluded_top_modules
        },
        "utility_own_params": sum(
            p.numel() for p in extracted.parameters() if id(p) not in core_ids
        ),
        "finding": (
            "experiments/v91/model.py:Utility keeps ONLY base.core. Every X9-Metacog / P-Ref+ "
            "wrapper module outside base.core (including router_v5, executor, metacog, and "
            "wrapper projections) is silently excluded from forward, gradients, and optimizer updates."
        ),
    }


def _instrument_variant(
    name: str,
    model: nn.Module,
    prompts: list[str],
    targets: list[int],
    *,
    is_extracted: bool,
) -> dict[str, Any]:
    call_counts: Counter[str] = Counter()
    hooks = []
    for mod_name, mod in model.named_modules():
        if mod_name == "":
            continue
        if len(mod_name.split(".")) <= 2:
            def _hook(_m, _inp, _out, _key=mod_name):
                call_counts[_key] += 1
            hooks.append(mod.register_forward_hook(_hook))

    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    validate_parameter_ownership(model, opt, allow_frozen=True)

    before_params = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    out = model(prompts)
    for h in hooks:
        h.remove()

    assert torch.isfinite(out).all(), f"{name}: non-finite output"
    target = torch.tensor(targets, dtype=torch.long, device=out.device)
    loss = F.cross_entropy(out, target)
    opt.zero_grad()
    loss.backward()

    nonzero_grad_params = []
    zero_or_none_grad_params = []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().max()) > 0.0:
            nonzero_grad_params.append(n)
        else:
            zero_or_none_grad_params.append(n)

    opt.step()
    changed_params = [
        n for n, p in model.named_parameters()
        if p.requires_grad and not torch.equal(before_params[n], p.detach())
    ]

    # Save / reload parity
    model.eval()
    with torch.no_grad():
        pred_before = model(prompts).detach().clone()
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    buf.seek(0)
    reloaded_state = torch.load(buf, map_location="cpu", weights_only=True)
    model.load_state_dict(reloaded_state, strict=True)
    with torch.no_grad():
        pred_after = model(prompts)
        pred_muted = model(prompts, mute=True) if hasattr(model, "copy_gate") else pred_after

    reload_max_diff = float((pred_before - pred_after).abs().max().item())
    intervention_max_diff = float((pred_before - pred_muted).abs().max().item())

    return {
        "variant": name,
        "total_params": sum(p.numel() for p in model.parameters()),
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "output_shape": list(out.shape),
        "output_finite": True,
        "output_norm": round(float(out.detach().norm().item()), 6),
        "loss": round(float(loss.detach().item()), 6),
        "nonzero_grad_param_count": len(nonzero_grad_params),
        "zero_or_none_grad_param_count": len(zero_or_none_grad_params),
        "zero_or_none_grad_sample": zero_or_none_grad_params[:10],
        "changed_param_count_after_1_step": len(changed_params),
        "optimizer_ownership_verified": True,
        "save_reload_max_abs_diff": reload_max_diff,
        "reversible_intervention_max_abs_diff": round(intervention_max_diff, 6),
        "intervention_type": "no_numeric_or_wrapper_channel" if is_extracted else "mute_wrapper_copy_gate",
        "top_level_forward_calls": dict(
            sorted(
                Counter({k.split(".")[0]: v for k, v in call_counts.items()}).items()
            )
        ),
        "router_v5_called": any(k.startswith("base.router_v5") or k == "router_v5" for k in call_counts),
        "executor_called": any(k.startswith("base.executor") or k == "executor" for k in call_counts),
    }


def run_execution_survival_audit(scale: str = "tiny", seed: int = 7) -> dict[str, Any]:
    """Execute the full CPU-verified X9-Metacog -> Utility survival audit."""
    torch.manual_seed(seed)
    base_ext = build_x9_model("X9-Metacog", scale=scale, seed=seed)
    extracted = Utility(base_ext, "byte_value")
    exclusion = _submodule_exclusion_report(base_ext, extracted)

    torch.manual_seed(seed)
    base_full = build_x9_model("X9-Metacog", scale=scale, seed=seed)
    complete = AuditedUtilityWrapper(base_full, "complete_wrapper", mode="byte_value")

    torch.manual_seed(seed)
    base_sub = build_x9_model("X9-Metacog", scale=scale, seed=seed)
    subset = AuditedUtilityWrapper(base_sub, "selected_subset", mode="byte_value")

    prompts, targets = _audit_prompts_and_targets(seed)
    results = [
        _instrument_variant("extracted_core", extracted, prompts, targets, is_extracted=True),
        _instrument_variant("complete_wrapper", complete, prompts, targets, is_extracted=False),
        _instrument_variant("selected_subset", subset, prompts, targets, is_extracted=False),
    ]
    return {
        "schema": "elendil-vx95-execution-survival-audit-v1",
        "evidence_tier": "CPU-verified",
        "scale": scale,
        "seed": seed,
        "traced_path": "experiments/v94/scaling.py:build -> experiments/x9/models.py:build_x9_model('X9-Metacog') -> experiments/v91/model.py:Utility",
        "exclusion_report": exclusion,
        "variants": results,
    }


def main() -> None:
    report = run_execution_survival_audit(scale="tiny", seed=7)
    out = Path("research/vx95/EXECUTION_SURVIVAL_AUDIT.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    print("Excluded params:", report["exclusion_report"]["utility_excluded_from_base_params"])
    print("Excluded modules:", report["exclusion_report"]["excluded_top_modules"])


if __name__ == "__main__":
    main()
