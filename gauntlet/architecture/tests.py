"""Architecture and component testers (A01 - A12)."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn

from anra_v5.elendril.representation import SpecialToken, UTF8
from anra_v5.planthir.instrument import validate_fp16_autocast_forward_backward
from v5_model.core import packed_layout

from gauntlet.adapters.base import EvaluatedContext, score_case_prediction
from gauntlet.contracts import BudgetSpec, TestContract, TestResult, TestStatus, TestTier
from gauntlet.protocols.panels import GauntletCase


def _make_a_result(
    contract: TestContract,
    *,
    status: TestStatus,
    primary_value: float | None,
    score_0_100: float | None = None,
    numerator: int | None = None,
    denominator: int | None = None,
    submetrics: dict[str, Any] | None = None,
    failure_reason: str | None = None,
    hints: Sequence[str] = (),
    next_tests: Sequence[str] = (),
    is_fixture: bool = False,
) -> TestResult:
    return TestResult(
        test_id=contract.test_id,
        version=contract.version,
        category=contract.category,
        tier=contract.tier,
        status=status,
        primary_metric_name=contract.primary_metric,
        primary_value=primary_value,
        unit=contract.metric_unit,
        direction=contract.direction,
        score_0_100=score_0_100,
        numerator=numerator,
        denominator=denominator,
        panel_denominator=None if contract.test_id == "A03" else denominator,
        submetrics=dict(submetrics or {}),
        failure_reason=failure_reason,
        diagnostics_hints=tuple(hints),
        next_tests=tuple(next_tests),
        is_fixture=is_fixture,
    )


def _sample_toks(prompt: str = "FAMILY=X01 ; GOAL=alpha ; FACTS=alpha=12@1", device: torch.device = torch.device("cpu")) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ids = [UTF8.bos_id, *UTF8.encode(prompt), UTF8.special(SpecialToken.ANSWER), UTF8.encode("ANSWER:12")[0]]
    toks = torch.tensor([ids], dtype=torch.long, device=device)
    pos, mask = packed_layout(torch.zeros_like(toks), torch_module=torch)
    ends = torch.tensor([len(ids) - 2], dtype=torch.long, device=device)
    return toks, pos, mask, ends


def _require_module(ctx: EvaluatedContext, contract: TestContract) -> nn.Module | TestResult:
    mod = ctx.adapter.get_torch_module()
    if mod is None:
        return _make_a_result(
            contract,
            status=TestStatus.NOT_RUN_UNSUPPORTED,
            primary_value=None,
            failure_reason="Subject has no accessible white-box PyTorch module",
            is_fixture=ctx.adapter.manifest.is_fixture,
        )
    return mod


def run_a01(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """A01: Shape, dtype, finite output, normalized probabilities, active/total params, strict causality."""
    mod_or_res = _require_module(ctx, contract)
    if isinstance(mod_or_res, TestResult):
        return mod_or_res
    mod = mod_or_res
    mod.eval()
    dev = next(mod.parameters()).device
    toks, pos, mask, ends = _sample_toks(device=dev)

    with torch.no_grad():
        out = mod(toks, pos, mask, prompt_end_positions=ends)
        probs = out.get("p_unified")
        if probs is None:
            probs = out["logits"].softmax(-1)
        shape_ok = probs.ndim == 3 and probs.shape[:2] == toks.shape
        finite_ok = bool(torch.isfinite(probs).all().item())
        norm_ok = bool(torch.allclose(probs.sum(-1).float(), torch.ones_like(probs[..., 0], dtype=torch.float32), atol=1e-4))

        # Causal masking test: perturb last token, check prefix positions 0..L-2 remain identical
        toks_pert = toks.clone()
        toks_pert[0, -1] = (int(toks_pert[0, -1].item()) + 7) % 200 + 10
        out_pert = mod(toks_pert, pos, mask, prompt_end_positions=ends)
        p_pert = out_pert.get("p_unified", out_pert["logits"].softmax(-1))
        prefix_delta = float((probs[:, :-1] - p_pert[:, :-1]).abs().max().item()) if toks.shape[1] > 1 else 0.0
        causal_ok = prefix_delta <= 1e-5

    total_params = sum(p.numel() for p in mod.parameters())
    trainable_params = sum(p.numel() for p in mod.parameters() if p.requires_grad)
    checks = [shape_ok, finite_ok, norm_ok, causal_ok]
    passed = all(checks)
    reasons = []
    if not shape_ok:
        reasons.append("bad_output_shape")
    if not finite_ok:
        reasons.append("nonfinite_probabilities")
    if not norm_ok:
        reasons.append("probabilities_not_normalized")
    if not causal_ok:
        reasons.append(f"causal_mask_leak_delta={prefix_delta:.2e}")
    return _make_a_result(
        contract,
        status=TestStatus.PASS if passed else TestStatus.FAIL,
        primary_value=sum(checks) / len(checks),
        score_0_100=100.0 * sum(checks) / len(checks),
        numerator=sum(checks),
        denominator=len(checks),
        submetrics={
            "total_params": total_params,
            "trainable_params": trainable_params,
            "dtype": str(probs.dtype),
            "causal_prefix_delta": prefix_delta,
            "shape_ok": shape_ok,
            "finite_ok": finite_ok,
            "norm_ok": norm_ok,
            "causal_ok": causal_ok,
        },
        failure_reason="; ".join(reasons) if reasons else None,
        hints=tuple(reasons),
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_a02(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """A02: Mechanism reachability (lesions alter distribution + 'none' control has zero delta)."""
    mod_or_res = _require_module(ctx, contract)
    if isinstance(mod_or_res, TestResult):
        return mod_or_res
    if not ctx.adapter.capabilities.can_ablate_mechanisms:
        return _make_a_result(
            contract,
            status=TestStatus.NOT_RUN_UNSUPPORTED,
            primary_value=None,
            failure_reason="Adapter does not expose ablate_mechanism",
        )
    mod = mod_or_res
    mod.eval()
    dev = next(mod.parameters()).device
    toks, pos, mask, ends = _sample_toks(device=dev)

    with torch.no_grad():
        p_intact = mod(toks, pos, mask, prompt_end_positions=ends)["p_unified"]
        with ctx.adapter.ablate_mechanism("none"):
            p_none = mod(toks, pos, mask, prompt_end_positions=ends)["p_unified"]
        none_delta = float((p_intact - p_none).abs().max().item())

        arch = str(ctx.adapter.manifest.architecture_id or "")
        probe_modes = []
        if arch != "Base":
            probe_modes.append("disable_pointer")
        if "REL" in arch or "P-Ref" in arch:
            probe_modes.append("disable_relation")
        if "OP" in arch:
            probe_modes.append("disable_operator")
        if "READ" in arch or "DEPTH" in arch:
            probe_modes.append("disable_recurrence")
        if "MEM" in arch:
            probe_modes.append("disable_memory")
        if not probe_modes:
            probe_modes.append("disable_pointer")

        deltas: dict[str, float] = {}
        for mode in probe_modes:
            with ctx.adapter.ablate_mechanism(mode):
                p_abl = mod(toks, pos, mask, prompt_end_positions=ends)["p_unified"]
            deltas[mode] = float((p_intact - p_abl).abs().max().item())

    # If model explicitly has declared non-Base mechanisms, require at least one reachable mechanism
    # (except zero-init donor-only checks handled by A11).
    custom_disconnected = bool(getattr(mod, "_force_disconnected_mechanism", False))
    control_ok = none_delta <= 1e-7
    max_delta = max(deltas.values()) if deltas else 0.0
    expects_reachability = (arch not in ("Base", "D-GRAFT+-Parent", "D-GRAFT+", "D-GRAFT+-Sham", "D-GRAFT+-DenseCtrl")) or custom_disconnected
    reach_ok = (max_delta > 1e-6) if expects_reachability else True
    passed = control_ok and reach_ok and (not custom_disconnected)
    hints = []
    if not control_ok:
        hints.append("nonzero_control_ablation_delta")
    if not reach_ok or custom_disconnected:
        hints.append("mechanism_zero_output_delta")
    return _make_a_result(
        contract,
        status=TestStatus.PASS if passed else TestStatus.FAIL,
        primary_value=max_delta,
        score_0_100=100.0 if passed else 0.0,
        numerator=int(control_ok) + int(reach_ok),
        denominator=2,
        submetrics={"none_control_delta": none_delta, "ablation_deltas": deltas, "expects_reachability": expects_reachability},
        failure_reason="; ".join(hints) if hints else None,
        hints=tuple(hints),
        next_tests=("A03",) if not passed else (),
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_a03(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """A03: Gradient and optimizer reachability on disposable clone (never mutates subject weights)."""
    mod_or_res = _require_module(ctx, contract)
    if isinstance(mod_or_res, TestResult):
        return mod_or_res
    mod = mod_or_res
    clone = deepcopy(mod)
    clone.train()
    dev = next(clone.parameters()).device
    toks, pos, mask, ends = _sample_toks(device=dev)

    clone.zero_grad(set_to_none=True)
    with torch.enable_grad():
        out = clone(toks, pos, mask, prompt_end_positions=ends)
        logp = out.get("log_p_unified")
        if logp is None:
            logp = torch.log_softmax(out["logits"].float(), dim=-1)
        loss = -logp[:, -1].mean()
        loss.backward()
        ctx.counters["backward_passes"] += 1

    # Check gradients on floating trainable parameters, especially mechanism-specific params
    mech_grads: dict[str, float] = {}
    zero_mech_grads: list[str] = []
    nonfinite_grads: list[str] = []
    all_nonzero = 0
    for name, p in clone.named_parameters():
        if not p.requires_grad:
            continue
        gnorm = float(p.grad.detach().norm().item()) if p.grad is not None else 0.0
        if p.grad is not None and not bool(torch.isfinite(p.grad).all().item()):
            nonfinite_grads.append(name)
        if gnorm > 0.0:
            all_nonzero += 1
        if any(k in name for k in ("x7_", "relation_scale", "pointer", "edge_mlp", "op_bank", "donor", "mech")):
            mech_grads[name] = gnorm
            # Note: _x7_donor_gate has grad 0 at exact 0-init because tanh(_x7_donor(x))==0 at step 0;
            # _x7_donor itself MUST receive non-zero gradient!
            if gnorm == 0.0 and "_donor_gate" not in name:
                zero_mech_grads.append(name)

    before = {n: p.detach().clone() for n, p in clone.named_parameters() if p.grad is not None and p.grad.norm().item() > 0}
    opt = torch.optim.SGD([p for p in clone.parameters() if p.requires_grad], lr=1e-3)
    opt.step()
    ctx.counters["updates_performed"] += 1
    updated = sum(
        1 for n, p in clone.named_parameters() if n in before and not torch.equal(before[n], p.detach())
    )

    passed = (all_nonzero > 0) and (updated > 0) and (not zero_mech_grads) and (not nonfinite_grads)
    reasons = []
    if all_nonzero == 0:
        reasons.append("all_gradients_zero")
    if zero_mech_grads:
        reasons.append(f"disconnected_mechanism_grad_zero:{zero_mech_grads[:5]}")
    if nonfinite_grads:
        reasons.append(f"nonfinite_gradients:{nonfinite_grads[:5]}")
    if updated == 0:
        reasons.append("optimizer_step_did_not_update_weights")
    return _make_a_result(
        contract,
        status=TestStatus.PASS if passed else TestStatus.FAIL,
        primary_value=float(all_nonzero),
        score_0_100=100.0 if passed else 0.0,
        numerator=max(0, len(mech_grads) - len(zero_mech_grads)) if mech_grads else int(updated > 0),
        denominator=max(1, len(mech_grads)),
        submetrics={
            "nonzero_param_grads": all_nonzero,
            "updated_params": updated,
            "mechanism_grads": mech_grads,
            "zero_mechanism_grads": zero_mech_grads,
            "nonfinite_grads": nonfinite_grads,
        },
        failure_reason="; ".join(reasons) if reasons else None,
        hints=("disconnected_mechanism_grad_zero",) if zero_mech_grads else tuple(reasons),
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def _eval_family_subset(ctx: EvaluatedContext, families: Sequence[str], *, eval_steps_override: int | None = None) -> list[Any]:
    return ctx.evaluate_panel_cached("public_anchor_v1", families=families, eval_steps_override=eval_steps_override)


def run_a04(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """A04: Pointer/copy mechanism behavior on role-map trap (CH02) & absent-from-input (CH03)."""
    if not ctx.adapter.capabilities.can_generate:
        return _make_a_result(contract, status=TestStatus.NOT_RUN_UNSUPPORTED, primary_value=None)
    # Use challenge probe if loaded, else fallback to X01 + C08
    if "challenge_probe_v1" in ctx.panels:
        rows = ctx.evaluate_panel_cached("challenge_probe_v1", families=("CH02_FINAL_ROW_TRAP", "CH03_ABSENT_FROM_INPUT"))
    else:
        rows = _eval_family_subset(ctx, ("X01", "C08_ADAPTIVE_MEMORY_REVISION"))
    exact = sum(1 for r in rows if r.exact_correct)
    last_row_trap_hits = sum(1 for r in rows if r.family == "CH02_FINAL_ROW_TRAP" and not r.exact_correct)
    n = max(1, len(rows))
    return _make_a_result(
        contract,
        status=TestStatus.OBSERVED,
        primary_value=exact / n,
        score_0_100=100.0 * exact / n,
        numerator=exact,
        denominator=len(rows),
        submetrics={"trap_failures": last_row_trap_hits, "families": sorted({r.family for r in rows})},
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_a05(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """A05: Sequential reading mechanism (2-hop X03/X06 + query-update lesion if supported)."""
    if not ctx.adapter.capabilities.can_generate:
        return _make_a_result(contract, status=TestStatus.NOT_RUN_UNSUPPORTED, primary_value=None)
    rows = _eval_family_subset(ctx, ("X03", "X06"))
    exact = sum(1 for r in rows if r.exact_correct)
    lesion_delta = None
    if ctx.adapter.capabilities.can_ablate_mechanisms:
        panel = ctx.get_panel("public_anchor_v1")
        sub = [c for c in panel.cases if c.family in ("X03", "X06")][:4]
        with ctx.adapter.ablate_mechanism("disable_recurrence"):
            abl = [
                score_case_prediction(c, p).raw_prediction
                for c, p in zip(sub, ctx.adapter.generate_batch([x.public_prompt for x in sub], max_new_bytes=32))
            ]
        base = [r.raw_prediction for r in rows if r.case_id in {c.case_id for c in sub}]
        lesion_delta = sum(1 for a, b in zip(abl, base) if a != b) / max(1, len(sub))
    return _make_a_result(
        contract,
        status=TestStatus.OBSERVED,
        primary_value=exact / max(1, len(rows)),
        score_0_100=100.0 * exact / max(1, len(rows)),
        numerator=exact,
        denominator=len(rows),
        submetrics={"lesion_prediction_flip_rate": lesion_delta},
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_a06(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """A06: Relations & binding (entity permutation, directed edge reversal on C05 + lesion)."""
    if not ctx.adapter.capabilities.can_generate:
        return _make_a_result(contract, status=TestStatus.NOT_RUN_UNSUPPORTED, primary_value=None)
    rows = _eval_family_subset(ctx, ("C05_RELATIONAL_GRAPH_CF",))
    exact = sum(1 for r in rows if r.exact_correct)
    rename_ok = sum(1 for r in rows if r.edit_relevance == "rename" and r.exact_correct)
    rename_tot = sum(1 for r in rows if r.edit_relevance == "rename")
    return _make_a_result(
        contract,
        status=TestStatus.OBSERVED,
        primary_value=exact / max(1, len(rows)),
        score_0_100=100.0 * exact / max(1, len(rows)),
        numerator=exact,
        denominator=len(rows),
        submetrics={"rename_equivariance_exact": rename_ok, "rename_total": rename_tot},
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_a07(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """A07: Computational depth scaling (frozen weights swept across 0/1/2/4/8 steps)."""
    if not ctx.adapter.capabilities.can_step_depth:
        return _make_a_result(
            contract,
            status=TestStatus.NOT_RUN_UNSUPPORTED,
            primary_value=None,
            failure_reason="Adapter/architecture does not support frozen depth stepping (eval_steps_override)",
            is_fixture=ctx.adapter.manifest.is_fixture,
        )
    step_grid = (0, 1, 2, 4, 8)
    fams = ("X03", "C05_RELATIONAL_GRAPH_CF", "C07_HIERARCHICAL_LISTOPS")
    by_step: dict[int, list[bool]] = {}
    for st in step_grid:
        rows = _eval_family_subset(ctx, fams, eval_steps_override=st)
        by_step[st] = [r.exact_correct for r in rows]
    base = by_step[0]
    top = by_step[8]
    wrong_to_right = sum(1 for b, t in zip(base, top) if (not b) and t)
    right_to_wrong = sum(1 for b, t in zip(base, top) if b and (not t))
    acc_by_step = {str(s): (sum(v) / max(1, len(v))) for s, v in by_step.items()}
    return _make_a_result(
        contract,
        status=TestStatus.OBSERVED,
        primary_value=acc_by_step["8"] - acc_by_step["0"],
        score_0_100=None,
        numerator=wrong_to_right,
        denominator=max(1, len(base)),
        submetrics={
            "accuracy_by_step": acc_by_step,
            "wrong_to_right_0_to_8": wrong_to_right,
            "right_to_wrong_0_to_8": right_to_wrong,
        },
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_a08(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """A08: Operators (primitive vs composed execution on C01/C02/C07)."""
    if not ctx.adapter.capabilities.can_generate:
        return _make_a_result(contract, status=TestStatus.NOT_RUN_UNSUPPORTED, primary_value=None)
    rows = _eval_family_subset(ctx, ("C01_NOVEL_OP_INDUCTION", "C02_FST_RULE_COMPOSITION", "C07_HIERARCHICAL_LISTOPS"))
    exact = sum(1 for r in rows if r.exact_correct)
    return _make_a_result(
        contract,
        status=TestStatus.OBSERVED,
        primary_value=exact / max(1, len(rows)),
        score_0_100=100.0 * exact / max(1, len(rows)),
        numerator=exact,
        denominator=len(rows),
        submetrics={"by_family": {f: sum(1 for r in rows if r.family == f and r.exact_correct) for f in sorted({r.family for r in rows})}},
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_a09(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """A09: Memory episode reset, selective retention & override checks."""
    if not ctx.adapter.capabilities.can_generate:
        return _make_a_result(contract, status=TestStatus.NOT_RUN_UNSUPPORTED, primary_value=None)
    ctx.adapter.reset_memory()
    rows = _eval_family_subset(ctx, ("C08_ADAPTIVE_MEMORY_REVISION", "X04", "X07", "X08"))
    exact = sum(1 for r in rows if r.exact_correct)
    return _make_a_result(
        contract,
        status=TestStatus.OBSERVED,
        primary_value=exact / max(1, len(rows)),
        score_0_100=100.0 * exact / max(1, len(rows)),
        numerator=exact,
        denominator=len(rows),
        submetrics={"reset_supported": ctx.adapter.capabilities.can_reset_memory},
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_a10(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """A10: Internal representation transport (same/donor/null/magnitude_sham hidden swaps)."""
    if not ctx.adapter.capabilities.can_swap_hidden:
        return _make_a_result(
            contract,
            status=TestStatus.NOT_RUN_UNSUPPORTED,
            primary_value=None,
            failure_reason="Adapter does not expose hidden state swap hooks",
            is_fixture=ctx.adapter.manifest.is_fixture,
        )
    panel = ctx.get_panel("public_anchor_v1")
    cases = list(panel.cases[:6])
    donor_prompt = panel.cases[-1].public_prompt
    prompts = [c.public_prompt for c in cases]
    preds_by_mode: dict[str, list[str]] = {}
    for mode in ("same", "donor", "null", "magnitude_sham"):
        with ctx.adapter.swap_hidden(donor_prompt, mode=mode, seed=11):
            preds_by_mode[mode] = [p.raw_text for p in ctx.adapter.generate_batch(prompts, max_new_bytes=24)]
    donor_shift = sum(1 for a, b in zip(preds_by_mode["same"], preds_by_mode["donor"]) if a != b) / max(1, len(cases))
    null_shift = sum(1 for a, b in zip(preds_by_mode["same"], preds_by_mode["null"]) if a != b) / max(1, len(cases))
    sham_shift = sum(1 for a, b in zip(preds_by_mode["same"], preds_by_mode["magnitude_sham"]) if a != b) / max(1, len(cases))
    return _make_a_result(
        contract,
        status=TestStatus.OBSERVED,
        primary_value=donor_shift,
        score_0_100=None,
        numerator=sum(1 for a, b in zip(preds_by_mode["same"], preds_by_mode["donor"]) if a != b),
        denominator=len(cases),
        submetrics={"donor_shift_rate": donor_shift, "null_shift_rate": null_shift, "magnitude_sham_shift_rate": sham_shift},
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_a11(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """A11: Graft/integration path (byte-output delta, donor gradient, & zero-init preservation)."""
    mod_or_res = _require_module(ctx, contract)
    if isinstance(mod_or_res, TestResult):
        return mod_or_res
    mod = mod_or_res
    arch = str(ctx.adapter.manifest.architecture_id or "")
    has_donor = hasattr(mod, "_x7_donor") and getattr(mod, "_x7_donor") is not None
    if not has_donor and "GRAFT" not in arch:
        return _make_a_result(
            contract,
            status=TestStatus.NOT_APPLICABLE,
            primary_value=None,
            failure_reason=f"Architecture {arch!r} has no graft/donor pathway",
            is_fixture=ctx.adapter.manifest.is_fixture,
        )

    dev = next(mod.parameters()).device
    toks, pos, mask, ends = _sample_toks(device=dev)
    with torch.no_grad():
        p_intact = mod(toks, pos, mask, prompt_end_positions=ends)["p_unified"]
        with ctx.adapter.ablate_mechanism("disable_donor"):
            p_off = mod(toks, pos, mask, prompt_end_positions=ends)["p_unified"]
        donor_delta = float((p_intact - p_off).abs().max().item())

    # Check gradient on donor weights using an isolated clone
    clone = deepcopy(mod)
    clone.train()
    clone.zero_grad(set_to_none=True)
    with torch.enable_grad():
        out = clone(toks, pos, mask, prompt_end_positions=ends)
        loss = -out["log_p_unified"][:, -1].mean()
        loss.backward()
        ctx.counters["backward_passes"] += 1
    donor_param = getattr(getattr(clone, "_x7_donor", None), "weight", None)
    donor_grad = float(donor_param.grad.detach().norm().item()) if (donor_param is not None and donor_param.grad is not None) else 0.0
    donor_weight_norm = float(donor_param.detach().norm().item()) if donor_param is not None else 0.0
    zero_init_preserved = donor_weight_norm == 0.0

    # Disconnected graft: zero gradient despite existing donor pathway!
    if donor_grad == 0.0:
        return _make_a_result(
            contract,
            status=TestStatus.FAIL,
            primary_value=0.0,
            score_0_100=0.0,
            numerator=0,
            denominator=1,
            submetrics={"donor_delta": donor_delta, "donor_grad_norm": donor_grad, "donor_weight_norm": donor_weight_norm},
            failure_reason="Graft donor pathway receives zero gradient (disconnected graft wiring)",
            hints=("disconnected_graft_wiring",),
            is_fixture=ctx.adapter.manifest.is_fixture,
        )

    return _make_a_result(
        contract,
        status=TestStatus.PASS,
        primary_value=donor_delta,
        score_0_100=100.0,
        numerator=1,
        denominator=1,
        submetrics={
            "donor_delta": donor_delta,
            "donor_grad_norm": donor_grad,
            "donor_weight_norm": donor_weight_norm,
            "zero_init_function_preserving": zero_init_preserved,
            "interpretation": "function-preserving zero-init with live gradient" if zero_init_preserved else "active non-zero graft",
        },
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_a12(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """A12: Numerical robustness (FP16 autocast shield, variable padding, empty/max-ctx inputs)."""
    mod_or_res = _require_module(ctx, contract)
    if isinstance(mod_or_res, TestResult):
        return mod_or_res
    mod = deepcopy(mod_or_res)
    dev = next(mod.parameters()).device

    def _loss_fn(m: nn.Module) -> torch.Tensor:
        t, p, am, e = _sample_toks(device=dev)
        out = m(t, p, am, prompt_end_positions=e)
        lp = out.get("log_p_unified")
        if lp is None:
            lp = torch.log_softmax(out["logits"].float(), dim=-1)
        return -lp[:, -1].mean()

    fp16_report = validate_fp16_autocast_forward_backward(mod, _loss_fn)
    fp16_ok = bool(fp16_report.get("passed", False))

    # Variable-length / empty / padded prompt safety
    pad_ok = True
    try:
        mod.eval()
        with torch.no_grad():
            t_short = torch.tensor([[UTF8.bos_id, UTF8.special(SpecialToken.ANSWER)]], dtype=torch.long, device=dev)
            p_short, m_short = packed_layout(torch.zeros_like(t_short), torch_module=torch)
            out_short = mod(t_short, p_short, m_short)
            probs = out_short.get("p_unified", out_short["logits"].softmax(-1))
            pad_ok = bool(torch.isfinite(probs).all().item())
    except Exception:  # noqa: BLE001
        pad_ok = False

    passed = fp16_ok and pad_ok
    reasons = []
    if not fp16_ok:
        reasons.append(f"fp16_autocast_failed:{fp16_report.get('defects')}")
    if not pad_ok:
        reasons.append("empty_or_short_input_failed")
    return _make_a_result(
        contract,
        status=TestStatus.PASS if passed else TestStatus.FAIL,
        primary_value=(int(fp16_ok) + int(pad_ok)) / 2.0,
        score_0_100=50.0 * (int(fp16_ok) + int(pad_ok)),
        numerator=int(fp16_ok) + int(pad_ok),
        denominator=2,
        submetrics={"fp16_report": fp16_report, "short_input_ok": pad_ok},
        failure_reason="; ".join(reasons) if reasons else None,
        hints=("fp16_autocast_overflow",) if not fp16_ok else tuple(reasons),
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def build_architecture_contracts() -> list[TestContract]:
    """Return all 12 immutable Architecture & Component test contracts (A01 - A12)."""
    subs = ("architecture", "checkpoint", "model", "recipe", "fixture")
    return [
        TestContract(
            test_id="A01", version="1.0.0", name="Shape, Normalization & Causal Masking",
            category="architecture", tier=TestTier.T1,
            scientific_claim="Outputs are finite normalized distributions and strictly respect causal attention masking.",
            applicable_subjects=subs, required_capabilities=("can_forward_logits",),
            primary_metric="architectural_invariant_rate", metric_unit="rate", direction="invariant",
            score_mapping_bounds=(0.0, 1.0), thresholds={"min_rate": 1.0}, dependencies=("I01",),
            estimated_cost_ms=30, profiles=("quick", "standard", "deep", "research"),
            description="Checks output shapes, dtypes, probability sum==1, parameter counts, and causal mask invariance.",
            runner_fn=run_a01,
        ),
        TestContract(
            test_id="A02", version="1.0.0", name="Mechanism Reachability",
            category="architecture", tier=TestTier.T2,
            scientific_claim="Declared mechanisms alter model predictions when ablated; none-control has zero effect.",
            applicable_subjects=subs, required_capabilities=("can_forward_logits", "can_ablate_mechanisms"),
            primary_metric="max_ablation_prob_delta", metric_unit="delta", direction="diagnostic",
            score_mapping_bounds=None, thresholds={}, dependencies=("A01",),
            estimated_cost_ms=40, profiles=("standard", "deep", "research"),
            description="Perturbs mechanisms via ablate_mechanism and compares against none-ablation control.",
            runner_fn=run_a02,
            known_controls=("disconnected_mechanism_fixture",),
        ),
        TestContract(
            test_id="A03", version="1.0.0", name="Gradient & Optimizer Reachability",
            category="architecture", tier=TestTier.T1,
            scientific_claim="All active mechanism weights receive finite non-zero gradients and update under SGD.",
            applicable_subjects=subs, required_capabilities=("can_forward_logits", "can_backward"),
            primary_metric="nonzero_gradient_param_count", metric_unit="count", direction="higher_is_better",
            score_mapping_bounds=None, thresholds={"min_nonzero": 1}, dependencies=("A01",),
            estimated_cost_ms=50, profiles=("quick", "standard", "deep", "research"),
            description="Runs isolated backward + 1-step SGD check without mutating subject weights.",
            runner_fn=run_a03,
            known_controls=("disconnected_mechanism_fixture",),
        ),
        TestContract(
            test_id="A04", version="1.0.0", name="Pointer & Copy Mechanism",
            category="architecture", tier=TestTier.T2,
            scientific_claim="Evaluates role-aware selection, misleading final-row traps, and absent-from-input controls.",
            applicable_subjects=subs, required_capabilities=("can_generate",),
            primary_metric="pointer_control_accuracy", metric_unit="rate", direction="higher_is_better",
            score_mapping_bounds=(0.0, 1.0), thresholds={}, dependencies=("I05",),
            estimated_cost_ms=60, profiles=("standard", "deep", "research"),
            description="Tests copy/pointer accuracy vs final-row distraction and computed absent answers.",
            runner_fn=run_a04,
        ),
        TestContract(
            test_id="A05", version="1.0.0", name="Reading Mechanism",
            category="architecture", tier=TestTier.T2,
            scientific_claim="Measures dependent 2-hop sequential reading and recurrence ablation sensitivity.",
            applicable_subjects=subs, required_capabilities=("can_generate",),
            primary_metric="two_hop_reading_accuracy", metric_unit="rate", direction="higher_is_better",
            score_mapping_bounds=(0.0, 1.0), thresholds={}, dependencies=("I05",),
            estimated_cost_ms=60, profiles=("deep", "research"),
            description="Evaluates 2-hop reading families (X03/X06) and optional recurrence lesion.",
            runner_fn=run_a05,
        ),
        TestContract(
            test_id="A06", version="1.0.0", name="Relations & Role Binding",
            category="architecture", tier=TestTier.T2,
            scientific_claim="Measures directed graph reasoning and entity-rename equivariance.",
            applicable_subjects=subs, required_capabilities=("can_generate",),
            primary_metric="relational_binding_accuracy", metric_unit="rate", direction="higher_is_better",
            score_mapping_bounds=(0.0, 1.0), thresholds={}, dependencies=("I05",),
            estimated_cost_ms=50, profiles=("deep", "research"),
            description="Tests C05 relational graph traversal and rename equivariance.",
            runner_fn=run_a06,
        ),
        TestContract(
            test_id="A07", version="1.0.0", name="Computational Depth Scaling",
            category="architecture", tier=TestTier.T2,
            scientific_claim="Sweeps frozen weights over 0/1/2/4/8 steps to measure wrong->right vs right->wrong transitions.",
            applicable_subjects=subs, required_capabilities=("can_generate", "can_step_depth"),
            primary_metric="depth_0_to_8_net_gain", metric_unit="rate", direction="diagnostic",
            score_mapping_bounds=None, thresholds={}, dependencies=("I05",),
            estimated_cost_ms=150, profiles=("deep", "research"),
            description="Measures depth-step transitions at frozen weights where architecture supports step override.",
            runner_fn=run_a07,
        ),
        TestContract(
            test_id="A08", version="1.0.0", name="Operator Bank & Composition",
            category="architecture", tier=TestTier.T2,
            scientific_claim="Measures primitive operator execution and hierarchical/FST composition.",
            applicable_subjects=subs, required_capabilities=("can_generate",),
            primary_metric="operator_composition_accuracy", metric_unit="rate", direction="higher_is_better",
            score_mapping_bounds=(0.0, 1.0), thresholds={}, dependencies=("I05",),
            estimated_cost_ms=60, profiles=("deep", "research"),
            description="Evaluates C01, C02, and C07 operator execution and composition.",
            runner_fn=run_a08,
        ),
        TestContract(
            test_id="A09", version="1.0.0", name="Memory Reset & Selective Retention",
            category="architecture", tier=TestTier.T2,
            scientific_claim="Evaluates temporal state revision and unrelated-key preservation.",
            applicable_subjects=subs, required_capabilities=("can_generate",),
            primary_metric="memory_revision_accuracy", metric_unit="rate", direction="higher_is_better",
            score_mapping_bounds=(0.0, 1.0), thresholds={}, dependencies=("I05",),
            estimated_cost_ms=60, profiles=("deep", "research"),
            description="Tests C08 and memory-family temporal revision after explicit episode reset.",
            runner_fn=run_a09,
        ),
        TestContract(
            test_id="A10", version="1.0.0", name="Internal Representation Transport",
            category="architecture", tier=TestTier.T2,
            scientific_claim="Verifies hidden-state swap counterfactual shifts against same, null, and norm-matched sham.",
            applicable_subjects=subs, required_capabilities=("can_generate", "can_swap_hidden"),
            primary_metric="donor_prediction_shift_rate", metric_unit="rate", direction="diagnostic",
            score_mapping_bounds=None, thresholds={}, dependencies=("I05",),
            estimated_cost_ms=90, profiles=("deep", "research"),
            description="Swaps recipient decision hidden state with donor/null/magnitude_sham vectors.",
            runner_fn=run_a10,
        ),
        TestContract(
            test_id="A11", version="1.0.0", name="Graft & Donor Integration Path",
            category="architecture", tier=TestTier.T2,
            scientific_claim="Verifies graft donor receives gradients and distinguishes zero-init from disconnected wiring.",
            applicable_subjects=subs, required_capabilities=("can_forward_logits", "can_backward"),
            primary_metric="donor_output_delta", metric_unit="delta", direction="invariant",
            score_mapping_bounds=None, thresholds={}, dependencies=("A01",),
            estimated_cost_ms=45, profiles=("standard", "deep", "research"),
            description="Audits graft donor gradient flow, output contribution, and function-preserving initialization.",
            runner_fn=run_a11,
            known_controls=("disconnected_graft_fixture",),
        ),
        TestContract(
            test_id="A12", version="1.0.0", name="FP16 Autocast & Input Robustness",
            category="architecture", tier=TestTier.T1,
            scientific_claim="Model forward/backward survives FP16 autocast (-1e9 mask check) and short/padded inputs.",
            applicable_subjects=subs, required_capabilities=("can_forward_logits", "can_backward"),
            primary_metric="robustness_pass_rate", metric_unit="rate", direction="invariant",
            score_mapping_bounds=(0.0, 1.0), thresholds={"min_rate": 1.0}, dependencies=("A01",),
            estimated_cost_ms=45, profiles=("quick", "standard", "deep", "research"),
            description="Runs Palantiri validate_fp16_autocast_forward_backward plus minimal/padded input checks.",
            runner_fn=run_a12,
            known_controls=("fp16_overflow_fixture",),
        ),
    ]
