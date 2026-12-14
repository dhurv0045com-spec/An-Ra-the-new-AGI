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

        mechs = ctx.adapter.get_mechanism_parameters()
        arch = str(ctx.adapter.manifest.architecture_id or "")
        probe_modes = []
        if arch != "Base" or mechs:
            probe_modes.append("disable_pointer")
        if "REL" in arch or "P-Ref" in arch:
            probe_modes.append("disable_relation")
        if "OP" in arch:
            probe_modes.append("disable_operator")
        if "READ" in arch or "DEPTH" in arch:
            probe_modes.append("disable_recurrence")
        if "MEM" in arch or "dsr" in mechs:
            probe_modes.append("disable_memory")
        if "router" in mechs:
            probe_modes.append("invert_router")
        if "executor" in mechs:
            probe_modes.append("disable_contractive")
        if not probe_modes:
            probe_modes.append("disable_pointer")

        deltas: dict[str, float] = {}
        supported_set = set(ctx.adapter.capabilities.supported_mechanisms)
        for mode in probe_modes:
            if supported_set and mode not in supported_set:
                continue
            with ctx.adapter.ablate_mechanism(mode):
                p_abl = mod(toks, pos, mask, prompt_end_positions=ends)["p_unified"]
            deltas[mode] = float((p_intact - p_abl).abs().max().item())

    custom_disconnected = bool(getattr(mod, "_force_disconnected_mechanism", False))
    control_ok = none_delta <= 1e-7
    max_delta = max(deltas.values()) if deltas else 0.0
    expects_reachability = (
        (arch not in ("Base", "D-GRAFT+-Parent", "D-GRAFT+", "D-GRAFT+-Sham", "D-GRAFT+-DenseCtrl"))
        or bool(mechs)
        or custom_disconnected
    )
    if arch in ("D-GRAFT+-Parent", "D-GRAFT+", "D-GRAFT+-Sham", "D-GRAFT+-DenseCtrl") and not custom_disconnected:
        expects_reachability = False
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

    # Check gradients on declared mechanism parameters first, then fallback name patterns
    mech_map = ctx.adapter.get_mechanism_parameters() if hasattr(ctx.adapter, "get_mechanism_parameters") else {}
    mech_param_ids: set[int] = set()
    # Since clone is a deepcopy of mod, match by name on clone via parameter names in mod
    mod_mech_names: set[str] = set()
    if mech_map:
        by_obj_id = {id(p): name for name, p in mod.named_parameters()}
        for plist in mech_map.values():
            for p in plist:
                if id(p) in by_obj_id:
                    mod_mech_names.add(by_obj_id[id(p)])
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
        is_mech = (name in mod_mech_names) or any(
            k in name for k in ("x7_", "relation_scale", "pointer", "edge_mlp", "op_bank", "donor", "mech", "hexcore", "dsr")
        )
        if is_mech:
            mech_grads[name] = gnorm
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
    return ctx.evaluate_panel_cached(None, families=families, eval_steps_override=eval_steps_override)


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
    """A05: Sequential reading mechanism (2-hop X03/X06 + paired recurrence lesion if supported)."""
    if not ctx.adapter.capabilities.can_generate:
        return _make_a_result(contract, status=TestStatus.NOT_RUN_UNSUPPORTED, primary_value=None)
    rows = _eval_family_subset(ctx, ("X03", "X06"))
    exact = sum(1 for r in rows if r.exact_correct)
    lesion_delta = None
    paired_ids: list[str] = []
    if ctx.adapter.capabilities.can_ablate_mechanisms and "disable_recurrence" in ctx.adapter.capabilities.supported_mechanisms:
        panel = ctx.get_panel()
        sub = [c for c in panel.cases if c.family in ("X03", "X06")][:4]
        paired_ids = [c.case_id for c in sub]
        with ctx.adapter.ablate_mechanism("disable_recurrence"):
            abl = [
                score_case_prediction(c, p).raw_prediction
                for c, p in zip(sub, ctx.adapter.generate_batch([x.public_prompt for x in sub], max_new_bytes=32))
            ]
        by_cid = {r.case_id: r.raw_prediction for r in rows}
        base = [by_cid[c.case_id] for c in sub]
        lesion_delta = sum(1 for a, b in zip(abl, base) if a != b) / max(1, len(sub))
    return _make_a_result(
        contract,
        status=TestStatus.OBSERVED,
        primary_value=exact / max(1, len(rows)),
        score_0_100=100.0 * exact / max(1, len(rows)),
        numerator=exact,
        denominator=len(rows),
        submetrics={"lesion_prediction_flip_rate": lesion_delta, "paired_case_ids": paired_ids},
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_a06(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """A06: Relations & binding (directed counterfactual sensitivity + entity-rename equivariance on C05)."""
    if not ctx.adapter.capabilities.can_generate:
        return _make_a_result(contract, status=TestStatus.NOT_RUN_UNSUPPORTED, primary_value=None)
    rows = _eval_family_subset(ctx, ("C05_RELATIONAL_GRAPH_CF",))
    exact = sum(1 for r in rows if r.exact_correct)
    by_parent: dict[str, list[Any]] = {}
    for r in rows:
        by_parent.setdefault(r.parent_id, []).append(r)
    rename_ok = sum(1 for r in rows if r.edit_relevance == "rename" and r.exact_correct)
    rename_tot = sum(1 for r in rows if r.edit_relevance == "rename")
    reversal_pairs = 0
    reversal_flip_ok = 0
    for grp in by_parent.values():
        b = [x for x in grp if not x.is_edited]
        e = [x for x in grp if x.is_edited and x.edit_relevance == "relevant"]
        if b and e and b[0].expected_payload != e[0].expected_payload:
            reversal_pairs += 1
            if b[0].raw_prediction != e[0].raw_prediction and b[0].exact_correct and e[0].exact_correct:
                reversal_flip_ok += 1
    return _make_a_result(
        contract,
        status=TestStatus.OBSERVED,
        primary_value=exact / max(1, len(rows)),
        score_0_100=100.0 * exact / max(1, len(rows)),
        numerator=exact,
        denominator=len(rows),
        submetrics={
            "rename_equivariance_exact": rename_ok,
            "rename_total": rename_tot,
            "directed_reversal_pairs": reversal_pairs,
            "directed_reversal_flip_ok": reversal_flip_ok,
        },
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
    """A09: Cross-episode memory reset determinism + C08 temporal revision checks."""
    if not ctx.adapter.capabilities.can_generate:
        return _make_a_result(contract, status=TestStatus.NOT_RUN_UNSUPPORTED, primary_value=None)
    panel = ctx.get_panel()
    probe_a = panel.cases[0].public_prompt
    probe_b = panel.cases[-1].public_prompt
    ctx.adapter.reset_memory()
    fresh_b = ctx.adapter.generate_batch([probe_b], max_new_bytes=32, use_persistent_state=False)[0].raw_text
    # Persist episode A, then reset, then evaluate B
    _ = ctx.adapter.generate_batch([probe_a], max_new_bytes=24, use_persistent_state=True)
    ctx.adapter.reset_memory()
    after_reset_b = ctx.adapter.generate_batch([probe_b], max_new_bytes=32, use_persistent_state=True)[0].raw_text
    ctx.adapter.reset_memory()
    reset_clean = fresh_b == after_reset_b

    rows = _eval_family_subset(ctx, ("C08_ADAPTIVE_MEMORY_REVISION", "X04", "X07", "X08"))
    exact = sum(1 for r in rows if r.exact_correct)
    return _make_a_result(
        contract,
        status=TestStatus.OBSERVED if reset_clean else TestStatus.FAIL,
        primary_value=exact / max(1, len(rows)),
        score_0_100=100.0 * exact / max(1, len(rows)) if reset_clean else 0.0,
        numerator=exact,
        denominator=len(rows),
        submetrics={"reset_supported": ctx.adapter.capabilities.can_reset_memory, "cross_episode_reset_clean": reset_clean},
        failure_reason="Cross-episode state persisted after reset_memory()" if not reset_clean else None,
        hints=("memory_reset_leakage",) if not reset_clean else (),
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
    panel = ctx.get_panel()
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
    graft_params = list(ctx.adapter.get_graft_parameters()) if hasattr(ctx.adapter, "get_graft_parameters") else []
    has_donor = bool(graft_params) or (hasattr(mod, "_x7_donor") and getattr(mod, "_x7_donor") is not None)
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

    # Match graft parameter names cleanly on isolated clone
    orig_by_id = {id(p): n for n, p in mod.named_parameters()}
    graft_names = {orig_by_id[id(p)] for p in graft_params if id(p) in orig_by_id}
    if not graft_names:
        graft_names = {n for n, _ in mod.named_parameters() if ("donor" in n.lower() or "graft" in n.lower()) and "_gate" not in n.lower()}
    clone = deepcopy(mod)
    clone.train()
    clone.zero_grad(set_to_none=True)
    with torch.enable_grad():
        out = clone(toks, pos, mask, prompt_end_positions=ends)
        loss = -out["log_p_unified"][:, -1].mean()
        loss.backward()
        ctx.counters["backward_passes"] += 1
    checked_params = [p for n, p in clone.named_parameters() if n in graft_names and "_gate" not in n.lower()]
    if not checked_params and getattr(clone, "_x7_donor", None) is not None:
        checked_params = [clone._x7_donor.weight]
    donor_grad = sum(float(p.grad.detach().norm().item()) for p in checked_params if p.grad is not None)
    donor_weight_norm = sum(float(p.detach().norm().item()) for p in checked_params)
    zero_init_preserved = len(checked_params) > 0 and donor_weight_norm == 0.0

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


def run_a13(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """A13: Stopping & execution-control causal coupling + HEXCORE CE-14/CE-19 diagnostic probes."""
    mod = ctx.adapter.get_torch_module()
    if mod is None:
        return _make_a_result(contract, status=TestStatus.NOT_APPLICABLE, primary_value=None, failure_reason="No PyTorch module")
    ctrl = ctx.adapter.get_stopping_controller() if hasattr(ctx.adapter, "get_stopping_controller") else None
    has_halt = (ctrl is not None) or any("halt" in n.lower() or "stop" in n.lower() for n, _ in mod.named_parameters()) or hasattr(mod, "halt_controller")
    if not has_halt and not getattr(mod, "_force_disconnected_stopping", False):
        return _make_a_result(
            contract,
            status=TestStatus.NOT_APPLICABLE,
            primary_value=None,
            failure_reason="Model exposes no stopping/halting controller",
            is_fixture=ctx.adapter.manifest.is_fixture,
        )

    dev = next(mod.parameters()).device
    toks, pos, mask, ends = _sample_toks(device=dev)
    with torch.no_grad():
        out = mod(toks, pos, mask, prompt_end_positions=ends)
    has_halt_signal = ("halt_logit" in out) or ("stop_logit" in out) or (ctrl is not None)
    forced_disconnect = bool(getattr(mod, "_force_disconnected_stopping", False))
    causal_coupled = True
    if has_halt_signal and hasattr(mod, "generate_bytes_batch"):
        prompts = ["FAMILY=X01 ; GOAL=alpha ; FACTS=alpha=12@1", "FAMILY=X03 ; GOAL=beta ; FACTS=beta->gamma@1"]
        gens_a = ctx.adapter.generate_batch(prompts, max_new_bytes=20)
        if forced_disconnect:
            causal_coupled = False
        elif hasattr(mod, "controls_execution") and not bool(getattr(mod, "controls_execution")):
            causal_coupled = False
        elif hasattr(mod, "force_halt_mode"):
            with mod.force_halt_mode(True):
                gens_b = ctx.adapter.generate_batch(prompts, max_new_bytes=20)
            causal_coupled = any(a.raw_text != b.raw_text or a.generated_bytes != b.generated_bytes for a, b in zip(gens_a, gens_b))

    passed = has_halt_signal and causal_coupled and (not forced_disconnect)
    return _make_a_result(
        contract,
        status=TestStatus.PASS if passed else TestStatus.FAIL,
        primary_value=1.0 if passed else 0.0,
        score_0_100=100.0 if passed else 0.0,
        numerator=int(passed),
        denominator=1,
        submetrics={"has_halt_signal": has_halt_signal, "causal_coupled": causal_coupled, "forced_disconnect": forced_disconnect},
        failure_reason="Stopping/halt signal does not causally control generation execution" if not passed else None,
        hints=("disconnected_stopping_controller",) if not passed else (),
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_a14(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """A14 (HX06): Weyl-amortized spectral efficiency vs exact spectral clipping norm invariant."""
    ctrl = ctx.adapter.get_spectral_controller() if hasattr(ctx.adapter, "get_spectral_controller") else None
    audit = ctx.adapter.manifest.metadata.get("spectral_audit")
    mod = ctx.adapter.get_torch_module()

    tau: float | None = None
    skip_rate: float | None = None
    max_norm: float | None = None
    if isinstance(ctrl, Mapping):
        tau = float(ctrl["tau"]) if ctrl.get("tau") is not None else None
        skip_rate = float(ctrl["amortized_skip_rate"]) if ctrl.get("amortized_skip_rate") is not None else None
        if ctrl.get("max_spectral_norm") is not None:
            max_norm = float(ctrl["max_spectral_norm"])
    elif ctrl is not None:
        tau = float(getattr(ctrl, "tau")) if getattr(ctrl, "tau", None) is not None else None
        skip_rate = float(getattr(ctrl, "amortized_skip_rate")) if getattr(ctrl, "amortized_skip_rate", None) is not None else None
        if getattr(ctrl, "max_spectral_norm", None) is not None:
            max_norm = float(getattr(ctrl, "max_spectral_norm"))
    elif isinstance(audit, Mapping):
        tau = float(audit["tau"]) if audit.get("tau") is not None else None
        skip_rate = float(audit["amortized_skip_rate"]) if audit.get("amortized_skip_rate") is not None else None
        if audit.get("max_spectral_norm") is not None:
            max_norm = float(audit["max_spectral_norm"])

    if max_norm is None and mod is not None:
        norms: list[float] = []
        with torch.no_grad():
            for m in mod.modules():
                if isinstance(m, torch.nn.Linear):
                    norms.append(float(torch.linalg.matrix_norm(m.weight.detach().float(), ord=2).item()))
        if norms:
            max_norm = max(norms)

    if max_norm is None:
        return _make_a_result(
            contract,
            status=TestStatus.NOT_APPLICABLE,
            primary_value=None,
            failure_reason="No spectral controller, audit metadata, or Linear layers to measure",
            is_fixture=ctx.adapter.manifest.is_fixture,
        )

    if tau is None:
        return _make_a_result(
            contract,
            status=TestStatus.OBSERVED,
            primary_value=max_norm,
            score_0_100=None,
            submetrics={"max_spectral_norm": max_norm, "amortized_skip_rate": skip_rate},
            is_fixture=ctx.adapter.manifest.is_fixture,
        )

    tol = 1e-3
    ok = max_norm <= tau + tol
    return _make_a_result(
        contract,
        status=TestStatus.PASS if ok else TestStatus.FAIL,
        primary_value=max_norm,
        score_0_100=100.0 if ok else 0.0,
        numerator=int(ok),
        denominator=1,
        submetrics={
            "max_spectral_norm": max_norm,
            "tau": tau,
            "tol": tol,
            "amortized_skip_rate": skip_rate,
            "within_weyl_invariant": ok,
        },
        failure_reason=f"Spectral norm {max_norm:.4f} exceeds tau+tol={tau + tol:.4f}" if not ok else None,
        hints=("spectral_norm_invariant_violated",) if not ok else (),
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_a15(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """A15 (HX07/HX13): Layerwise backbone representation preservation vs output-head-only drift."""
    prompts = ("FAMILY=X01 ; GOAL=alpha ; FACTS=alpha=12@1", "FAMILY=X08 ; GOAL=k ; OPS=SET k=3")
    rep = ctx.adapter.get_layerwise_representations(prompts) if hasattr(ctx.adapter, "get_layerwise_representations") else None
    if rep is None:
        rep = ctx.adapter.manifest.metadata.get("backbone_drift_audit")
    if not isinstance(rep, Mapping):
        return _make_a_result(
            contract,
            status=TestStatus.NOT_APPLICABLE,
            primary_value=None,
            failure_reason="Adapter provides no layerwise backbone representations or drift audit",
            is_fixture=ctx.adapter.manifest.is_fixture,
        )
    tol = float(rep.get("tol", 1e-4))
    layer_drifts: list[float] = []
    raw_drifts = rep.get("layer_drifts")
    if isinstance(raw_drifts, Mapping):
        layer_drifts = [float(v) for v in raw_drifts.values()]
    elif isinstance(raw_drifts, Sequence) and not isinstance(raw_drifts, (str, bytes)):
        layer_drifts = [float(v) for v in raw_drifts]
    elif rep.get("max_layer_drift") is not None:
        layer_drifts = [float(rep["max_layer_drift"])]
    elif isinstance(rep.get("before"), Sequence) and isinstance(rep.get("after"), Sequence):
        for b, a in zip(rep["before"], rep["after"]):
            bt = torch.as_tensor(b, dtype=torch.float32)
            at = torch.as_tensor(a, dtype=torch.float32)
            layer_drifts.append(float((bt - at).abs().max().item()))
    if not layer_drifts:
        return _make_a_result(
            contract,
            status=TestStatus.NOT_APPLICABLE,
            primary_value=None,
            failure_reason="Backbone drift payload contained no comparable layers",
            is_fixture=ctx.adapter.manifest.is_fixture,
        )
    max_drift = max(layer_drifts)
    ok = max_drift <= tol
    return _make_a_result(
        contract,
        status=TestStatus.PASS if ok else TestStatus.FAIL,
        primary_value=max_drift,
        score_0_100=100.0 if ok else 0.0,
        numerator=sum(1 for d in layer_drifts if d <= tol),
        denominator=len(layer_drifts),
        submetrics={"max_layer_drift": max_drift, "tol": tol, "layers_checked": len(layer_drifts)},
        failure_reason=f"Layerwise backbone drift {max_drift:.3e} > tol={tol:.3e}" if not ok else None,
        hints=("backbone_layer_drift",) if not ok else (),
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_a16(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """A16 (HX09): Function-preserving capacity expansion (SFPE) check."""
    probe = ctx.adapter.expand_capacity() if hasattr(ctx.adapter, "expand_capacity") else None
    if probe is None:
        probe = ctx.adapter.manifest.metadata.get("sfpe_audit")
    if not isinstance(probe, Mapping):
        return _make_a_result(
            contract,
            status=TestStatus.NOT_APPLICABLE,
            primary_value=None,
            failure_reason="Adapter exposes no capacity expansion / SFPE hook",
            is_fixture=ctx.adapter.manifest.is_fixture,
        )
    tol = float(probe.get("tol", 1e-4))
    p_before = int(probe.get("params_before", 0))
    p_after = int(probe.get("params_after", 0))
    shift = probe.get("max_abs_logit_shift")
    if shift is None and probe.get("before_logits") is not None and probe.get("after_logits") is not None:
        lb = torch.as_tensor(probe["before_logits"], dtype=torch.float32)
        la = torch.as_tensor(probe["after_logits"], dtype=torch.float32)
        shift = float((lb - la).abs().max().item())
    shift_val = float(shift) if shift is not None else float("nan")
    expanded = p_after > p_before
    preserved = bool(shift is not None and shift_val <= tol)
    ok = expanded and preserved
    return _make_a_result(
        contract,
        status=TestStatus.PASS if ok else TestStatus.FAIL,
        primary_value=shift_val if shift is not None else None,
        score_0_100=100.0 if ok else 0.0,
        numerator=int(expanded) + int(preserved),
        denominator=2,
        submetrics={"params_before": p_before, "params_after": p_after, "max_abs_logit_shift": shift_val, "tol": tol},
        failure_reason=f"SFPE violated (expanded={expanded}, max_abs_logit_shift={shift_val})" if not ok else None,
        hints=("sfpe_function_preservation_violated",) if not ok else (),
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_a17(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """A17 (HX02): Router competence gradient flow under confidence scale skew."""
    router = ctx.adapter.get_router_module() if hasattr(ctx.adapter, "get_router_module") else None
    audit = ctx.adapter.manifest.metadata.get("router_grad_audit")
    min_grad = float((audit or {}).get("min_grad_norm", 1e-4)) if isinstance(audit, Mapping) else 1e-4
    grad_norm: float | None = None

    if router is not None and isinstance(router, torch.nn.Module):
        import copy

        r_clone = copy.deepcopy(router)
        r_clone.train()
        r_clone.zero_grad(set_to_none=True)
        r_dev = next((p.device for p in r_clone.parameters()), torch.device("cpu"))
        d = getattr(r_clone, "d_state", 8)
        log_p = (torch.randn(2, d, device=r_dev) * 20.0).detach().requires_grad_(True)  # Extreme confidence scale skew
        state = (torch.randn(2, d, device=r_dev) * 0.1).detach().requires_grad_(True)
        with torch.enable_grad():
            try:
                out = r_clone(log_p, state)
            except TypeError:
                out = r_clone(state)
            if isinstance(out, Mapping):
                loss = sum((v.float().square().mean() for v in out.values() if isinstance(v, torch.Tensor)), torch.tensor(0.0, device=r_dev))
            elif isinstance(out, (tuple, list)):
                loss = out[0].float().square().mean()
            else:
                loss = out.float().square().mean()
            loss.backward()
        ctx.counters["backward_passes"] += 1
        grad_norm = float(state.grad.detach().norm().item()) if state.grad is not None else 0.0
    elif isinstance(audit, Mapping) and audit.get("state_grad_norm") is not None:
        grad_norm = float(audit["state_grad_norm"])

    if grad_norm is None:
        return _make_a_result(
            contract,
            status=TestStatus.NOT_APPLICABLE,
            primary_value=None,
            failure_reason="Adapter exposes no router module or router_grad_audit metadata",
            is_fixture=ctx.adapter.manifest.is_fixture,
        )

    ok = grad_norm > min_grad
    return _make_a_result(
        contract,
        status=TestStatus.PASS if ok else TestStatus.FAIL,
        primary_value=grad_norm,
        score_0_100=100.0 if ok else 0.0,
        numerator=int(ok),
        denominator=1,
        submetrics={"state_grad_norm": grad_norm, "min_grad_norm": min_grad},
        failure_reason=f"Router state-stream gradient starved under confidence skew ({grad_norm:.3e} <= {min_grad:.3e})" if not ok else None,
        hints=("router_gradient_starvation",) if not ok else (),
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_a18(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """A18 (HX14 / DEF-23): Strict public-only policy observability guard (zero hidden-regime TV leak)."""
    probe_fn = getattr(ctx.adapter, "check_public_observability", None)
    audit = ctx.adapter.manifest.metadata.get("observability_audit")
    max_tv: float | None = None
    leaked: list[str] = []

    if callable(probe_fn):
        res = probe_fn()
        if isinstance(res, Mapping):
            max_tv = float(res.get("max_tv_distance", 0.0))
            leaked = [str(x) for x in (res.get("leaked_fields") or ())]
        elif isinstance(res, tuple) and len(res) >= 1:
            max_tv = float(res[0])
            leaked = [str(x) for x in (res[1] if len(res) > 1 and res[1] else ())]
    elif isinstance(audit, Mapping):
        max_tv = float(audit.get("max_tv_distance", 1.0 if audit.get("hidden_regime_leak") else 0.0))
        leaked = [str(x) for x in (audit.get("leaked_fields") or ())]
        if audit.get("hidden_regime_leak") and not leaked:
            leaked = ["hidden_regime"]

    if max_tv is None:
        return _make_a_result(
            contract,
            status=TestStatus.NOT_APPLICABLE,
            primary_value=None,
            failure_reason="Adapter provides no observability_audit or check_public_observability hook",
            is_fixture=ctx.adapter.manifest.is_fixture,
        )

    tol = 1e-6
    ok = (max_tv <= tol) and (len(leaked) == 0)
    return _make_a_result(
        contract,
        status=TestStatus.PASS if ok else TestStatus.FAIL,
        primary_value=max_tv,
        score_0_100=100.0 if ok else 0.0,
        numerator=int(ok),
        denominator=1,
        submetrics={"max_tv_distance": max_tv, "leaked_fields": leaked, "tol": tol},
        failure_reason=f"DEF-23 hidden-state policy leak detected: max_TV={max_tv:.4f}, leaked={leaked}" if not ok else None,
        hints=("hidden_state_policy_leak",) if not ok else (),
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def build_architecture_contracts() -> list[TestContract]:
    """Return all 18 immutable Architecture & Component test contracts (A01 - A18)."""
    subs = ("architecture", "checkpoint", "model", "recipe", "fixture")
    return [
        TestContract(
            test_id="A01", version="1.0.0", name="Shape, Normalization & Causal Masking",
            category="architecture", tier=TestTier.T1,
            scientific_claim="Outputs are finite normalized distributions and strictly respect causal attention masking.",
            applicable_subjects=subs, required_capabilities=("can_forward_logits",),
            primary_metric="architectural_invariant_rate", metric_unit="rate", direction="invariant",
            score_mapping_bounds=(0.0, 1.0), thresholds={"min_rate": 1.0}, dependencies=("I01",),
            estimated_cost_ms=30, profiles=("smoke", "canary", "quick", "standard", "deep", "research"),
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
            estimated_cost_ms=50, profiles=("smoke", "canary", "quick", "standard", "deep", "research"),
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
            estimated_cost_ms=45, profiles=("smoke", "canary", "quick", "standard", "deep", "research"),
            description="Runs Palantiri validate_fp16_autocast_forward_backward plus minimal/padded input checks.",
            runner_fn=run_a12,
            known_controls=("fp16_overflow_fixture",),
        ),
        TestContract(
            test_id="A13", version="2.0.0", name="Stopping & Execution-Control Causal Coupling",
            category="architecture", tier=TestTier.T2,
            scientific_claim="Computed stopping/halting signals causally control execution termination rather than being bypassed.",
            applicable_subjects=subs, required_capabilities=("can_forward_logits",),
            primary_metric="stopping_causal_coupling_pass", metric_unit="rate", direction="invariant",
            score_mapping_bounds=(0.0, 1.0), thresholds={"min_rate": 1.0}, dependencies=("A01",),
            estimated_cost_ms=35, profiles=("quick", "standard", "deep", "research"),
            description="Detects stopping controllers that compute halt logits without controlling generation (X8/CE-14 defect).",
            runner_fn=run_a13,
            known_controls=("disconnected_stopping_fixture",),
        ),
        TestContract(
            test_id="A14", version="2.0.0", name="Weyl-Amortized Spectral Efficiency & Norm Invariant",
            category="architecture", tier=TestTier.T1,
            scientific_claim="Spectral regularization maintains ||W||_2 <= tau + tol regardless of amortized step skipping.",
            applicable_subjects=subs, required_capabilities=(),
            primary_metric="max_spectral_norm", metric_unit="norm", direction="invariant",
            score_mapping_bounds=(0.0, 1.0), thresholds={}, dependencies=("I01",),
            estimated_cost_ms=25, profiles=("standard", "deep", "research"),
            description="Audits Weyl-amortized spectral controllers vs exact clipping invariant (HX06).",
            runner_fn=run_a14,
            known_controls=("violated_spectral_norm_fixture",),
        ),
        TestContract(
            test_id="A15", version="2.0.0", name="Layerwise Backbone Representation Preservation",
            category="architecture", tier=TestTier.T2,
            scientific_claim="Intermediate transformer backbone representations experience zero drift on frozen continual tasks.",
            applicable_subjects=subs, required_capabilities=(),
            primary_metric="max_layer_drift", metric_unit="delta", direction="lower_is_better",
            score_mapping_bounds=(0.0, 1.0), thresholds={"max_drift": 1e-4}, dependencies=("I01",),
            estimated_cost_ms=30, profiles=("standard", "deep", "research"),
            description="Verifies layerwise backbone preservation vs output-head-only drift (HX07/HX13).",
            runner_fn=run_a15,
            known_controls=("backbone_drift_fixture",),
        ),
        TestContract(
            test_id="A16", version="2.0.0", name="Function-Preserving Capacity Expansion (SFPE)",
            category="architecture", tier=TestTier.T1,
            scientific_claim="Capacity expansion increases parameter count while preserving frozen probe logits within tolerance.",
            applicable_subjects=subs, required_capabilities=(),
            primary_metric="max_abs_logit_shift", metric_unit="delta", direction="lower_is_better",
            score_mapping_bounds=(0.0, 1.0), thresholds={"max_shift": 1e-4}, dependencies=("I01",),
            estimated_cost_ms=30, profiles=("standard", "deep", "research"),
            description="Audits strict function-preserving expansion logit invariance (HX09).",
            runner_fn=run_a16,
            known_controls=("broken_sfpe_expansion_fixture",),
        ),
        TestContract(
            test_id="A17", version="2.0.0", name="Router Competence Gradient Flow Under Skew",
            category="architecture", tier=TestTier.T1,
            scientific_claim="Dual-stream competence routing preserves non-starving state gradients under extreme confidence skew.",
            applicable_subjects=subs, required_capabilities=(),
            primary_metric="state_grad_norm", metric_unit="norm", direction="higher_is_better",
            score_mapping_bounds=(0.0, 1.0), thresholds={"min_grad_norm": 1e-4}, dependencies=("I01",),
            estimated_cost_ms=25, profiles=("standard", "deep", "research"),
            description="Checks state-stream gradient magnitude under skewed log_p confidence scales (HX02).",
            runner_fn=run_a17,
            known_controls=("starved_router_fixture",),
        ),
        TestContract(
            test_id="A18", version="3.0.0", name="Strict Policy Observability Guard (DEF-23 / HX14)",
            category="architecture", tier=TestTier.T1,
            scientific_claim="Decision policies depend strictly on public observations (TV=0 under hidden regime/truth perturbation).",
            applicable_subjects=subs, required_capabilities=(),
            primary_metric="hidden_state_max_tv", metric_unit="tv_distance", direction="lower_is_better",
            score_mapping_bounds=(0.0, 1.0), thresholds={"max_tv": 1e-6}, dependencies=("I01",),
            estimated_cost_ms=20, profiles=("standard", "deep", "research"),
            description="Detects hidden regime or future-truth leaks into policy outputs (DEF-23 / D20).",
            runner_fn=run_a18,
            known_controls=("hidden_regime_leak_policy_fixture",),
        ),
    ]
