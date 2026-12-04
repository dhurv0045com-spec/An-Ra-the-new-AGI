"""Palantiri Level-7 Scientific Observatory for Generation C: Shields, Causal Probes, Process Funnel & Custody."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from anra_v5.palantiri import Palantiri
from anra_v5.planthir.custody import ConfirmLock
from anra_v5.planthir.design import (
    bootstrap_paired_families,
    exact_mcnemar_test,
    holm_bonferroni_adjust,
)
from anra_v5.planthir.execution import dump_json_safe
from anra_v5.planthir.instrument import (
    audit_fp16_autocast_source,
    validate_fp16_autocast_forward_backward,
)


def run_preflight_shields(
    models: Dict[str, nn.Module],
    sample_tokens: torch.Tensor,
    sample_targets: torch.Tensor,
    source_modules: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Run AST FP16 audit, CPU CUDA-Half emulation forward+backward, and u0000 gradient flow checks."""
    ast_reports: Dict[str, Any] = {}
    if source_modules:
        for mod in source_modules:
            rep = audit_fp16_autocast_source(mod, label=getattr(mod, "__name__", str(mod)))
            ast_reports[getattr(mod, "__name__", str(mod))] = {
                "passed": bool(rep.get("passed", len(rep.get("errors", [])) == 0)),
                "errors": rep.get("errors", []),
                "warnings": rep.get("warnings", []),
            }

    model_reports: Dict[str, Any] = {}
    for name, model in models.items():
        model.train()

        def _loss_fn(m: nn.Module) -> torch.Tensor:
            out = m(sample_tokens)
            return F.cross_entropy(out["logits"], sample_targets) + out.get("aux_loss", 0.0)

        fp16_res = validate_fp16_autocast_forward_backward(
            model,
            _loss_fn,
            emulate_cuda_half_ops=True,
            audit_source=False,
            use_amp=True,
        )
        # Separate standard FP32 gradient check ensuring nonzero gradient flow
        model.zero_grad(set_to_none=True)
        loss = _loss_fn(model)
        loss.backward()
        grad_norm = math.sqrt(
            sum(float(p.grad.detach().float().pow(2).sum().item()) for p in model.parameters() if p.grad is not None)
        )
        model.zero_grad(set_to_none=True)
        model_reports[name] = {
            "fp16_passed": bool(fp16_res.get("passed", False)),
            "fp16_defects": fp16_res.get("defects", []),
            "init_loss": float(loss.detach().item()),
            "grad_norm": grad_norm,
            "healthy_init_loss": bool(float(loss.detach().item()) < 20.0),
        }

    all_passed = all(r["passed"] for r in ast_reports.values()) and all(
        r["fp16_passed"] and r["healthy_init_loss"] and r["grad_norm"] > 0.0 for r in model_reports.values()
    )
    return {"passed": all_passed, "ast_reports": ast_reports, "model_reports": model_reports}


@torch.no_grad()
def _set_switch(model: nn.Module, attr: str, value: Any) -> Any:
    """Safely toggle causal switch across top-level or nested Hexcore/CDCE/Router submodules."""
    prev: List[tuple[Any, str, Any]] = []
    # nn.Module.modules() already yields `model` itself first; never prepend `model` twice.
    for sub in model.modules():
        if hasattr(sub, attr):
            prev.append((sub, attr, getattr(sub, attr)))
            setattr(sub, attr, value)
    if attr == "disable_attention" and hasattr(model, "set_disable_attention"):
        model.set_disable_attention(bool(value))
    return prev


@torch.no_grad()
def _restore_switch(saved: List[tuple[Any, str, Any]], model: nn.Module, attr: str) -> None:
    if attr == "disable_attention" and hasattr(model, "set_disable_attention"):
        model.set_disable_attention(False)
    for sub, name, val in reversed(saved):
        setattr(sub, name, val)


@torch.no_grad()
def run_frozen_causal_suite(
    model: nn.Module,
    tokens: torch.Tensor,
    targets: torch.Tensor,
    lengths: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Run frozen surgical ablations measuring top-1 flip rate, accuracy drop, KL shift, and target margin."""
    model.eval()
    base_out = model(tokens, lengths=lengths)
    base_logits = base_out["logits"].float()
    base_probs = F.softmax(base_logits, dim=-1)
    base_preds = base_logits.argmax(dim=-1)
    base_acc = float((base_preds == targets).float().mean().item())
    n = max(1, int(tokens.shape[0]))

    switches = (
        "disable_state_transport",
        "disable_attention",
        "invert_router",
        "disable_donor",
        "disable_pointer",
        "disable_discrete_fiber",
        "disable_polar_fiber",
    )
    interventions: Dict[str, Any] = {}
    for sw in switches:
        has_any = any(hasattr(sub, sw) for sub in model.modules()) or (
            sw == "disable_attention" and hasattr(model, "set_disable_attention")
        )
        if not has_any:
            continue
        saved = _set_switch(model, sw, True)
        try:
            alt_logits = model(tokens, lengths=lengths)["logits"].float()
        finally:
            _restore_switch(saved, model, sw)

        alt_probs = F.softmax(alt_logits, dim=-1)
        alt_preds = alt_logits.argmax(dim=-1)
        flip_rate = float((alt_preds != base_preds).float().mean().item())
        alt_acc = float((alt_preds == targets).float().mean().item())
        kl_div = float((base_probs * (base_probs.clamp(min=1e-8).log() - alt_probs.clamp(min=1e-8).log())).sum(dim=-1).mean().item())
        max_logit_delta = float((base_logits - alt_logits).abs().max().item())
        interventions[sw] = {
            "flip_count": int((alt_preds != base_preds).sum().item()),
            "total": int(n),
            "flip_rate": flip_rate,
            "acc_delta": alt_acc - base_acc,
            "kl_div": kl_div,
            "max_logit_delta": max_logit_delta,
        }

    # Check router alpha contrast if present
    alpha_mean = base_out.get("diagnostics", {}).get("alpha_mean", None)
    return {
        "base_accuracy": base_acc,
        "base_entropy": float(-(base_probs * base_probs.clamp(min=1e-8).log()).sum(dim=-1).mean().item()),
        "top_pred_concentration": float(torch.bincount(base_preds, minlength=base_logits.shape[-1]).max().item() / n),
        "alpha_mean": alpha_mean,
        "interventions": interventions,
    }


@torch.no_grad()
def compute_process_funnel(
    model: nn.Module,
    families: Sequence[Dict[str, Any]],
    collate_fn: Callable[[Sequence[Dict[str, Any]], torch.device], tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> Dict[str, Any]:
    """5-stage bottleneck decomposition over 4-view families: view acc -> world discrimination -> joint success."""
    model.eval()
    view_rows = [v for fam in families for v in fam["views"]]
    if not view_rows:
        return {"families": 0}
    tokens, targets, lengths = collate_fn(view_rows, device)
    logits = model(tokens, lengths=lengths)["logits"].float()
    preds = logits.argmax(dim=-1)

    total_views = len(view_rows)
    valid_state_sym = int(((preds >= 65) & (preds < 81)).sum().item())
    exact_view = int((preds == targets).sum().item())

    idx = 0
    world_responsive = 0
    renderer_invariant = 0
    joint_4view = 0
    for _ in families:
        p00, p01, p10, p11 = [int(preds[idx + k].item()) for k in range(4)]
        t0, t1 = int(targets[idx].item()), int(targets[idx + 2].item())
        idx += 4
        if p00 != p10 or p01 != p11:
            world_responsive += 1
        if p00 == p01 and p10 == p11:
            renderer_invariant += 1
        if p00 == t0 and p01 == t0 and p10 == t1 and p11 == t1:
            joint_4view += 1

    nf = max(1, len(families))
    return {
        "families": len(families),
        "stage1_valid_state_rate": valid_state_sym / total_views,
        "stage2_view_accuracy": exact_view / total_views,
        "stage3_world_responsive_rate": world_responsive / nf,
        "stage4_renderer_invariant_rate": renderer_invariant / nf,
        "stage5_4view_joint_accuracy": joint_4view / nf,
    }


def paired_statistical_report(
    arm_a_correct: Sequence[bool],
    arm_b_correct: Sequence[bool],
    arm_a_family_scores: Optional[Sequence[float]] = None,
    arm_b_family_scores: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Wrap Palantiri's exact McNemar test + paired family bootstrap CI + Holm-Bonferroni check."""
    mcnemar = exact_mcnemar_test(list(arm_a_correct), list(arm_b_correct))
    report: Dict[str, Any] = {"mcnemar": mcnemar}
    if arm_a_family_scores is not None and arm_b_family_scores is not None and len(arm_a_family_scores) > 0:
        boot = bootstrap_paired_families(list(arm_a_family_scores), list(arm_b_family_scores), resamples=1000, seed=1801)
        report["paired_bootstrap"] = boot
    return report


def holm_adjust_map(pvals: Dict[str, float]) -> Dict[str, Any]:
    return holm_bonferroni_adjust(pvals)


def write_atomic_json_safe(path: Path, obj: Any) -> Path:
    """Atomically write any Python/PyTorch/NumPy object using Palantiri sanitize_for_json."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(dump_json_safe(obj), encoding="utf-8")
    tmp.replace(path)
    return path


def export_verified_bundle(
    out_dir: Path,
    run_name: str,
    summary: Dict[str, Any],
    require_confirm_lock: bool = False,
    required_arms: Optional[Sequence[str]] = None,
    completed_arms: Optional[Sequence[str]] = None,
) -> Path:
    """Persist sanitized atomic JSON results and optional Palantiri ConfirmLock custody."""
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = write_atomic_json_safe(out_dir / f"{run_name}.json", summary)

    if require_confirm_lock and required_arms is not None:
        lock = ConfirmLock(out_dir / f"{run_name}_confirm_lock.json")
        lock.seal(list(required_arms))
        status = lock.unlock_if_ready(list(completed_arms or []))
        write_atomic_json_safe(out_dir / f"{run_name}_lock_status.json", status)
    return result_path
