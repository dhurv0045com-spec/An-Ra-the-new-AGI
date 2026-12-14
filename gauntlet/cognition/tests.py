"""Whole-model cognition testers (C01 - C13) with 4-view joint scoring, L0-L5 ladder & 5 learning modes."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from typing import Any, Mapping, Sequence

import torch

from gauntlet.adapters.base import EvaluatedContext
from gauntlet.contracts import (
    BudgetSpec,
    EvidenceRecord,
    TestContract,
    TestResult,
    TestStatus,
    TestTier,
)
from gauntlet.protocols.panels import X_FAMILIES, build_panel
from gauntlet.scoring.stats import cluster_bootstrap_ci, compute_ece_and_brier, wilson_ci


def _stratify_ladder(records: Sequence[EvidenceRecord], training_exposure: Mapping[str, Any] | None) -> dict[str, Any]:
    by_lvl: dict[str, list[EvidenceRecord]] = defaultdict(list)
    for r in records:
        by_lvl[r.ladder_level].append(r)
    out: dict[str, Any] = {}
    if training_exposure and training_exposure.get("verified"):
        out["L0"] = {"status": "VERIFIED_EXPOSURE", "exposed_count": training_exposure.get("exposed_count", 0)}
    else:
        out["L0"] = {"status": "UNVERIFIED_EXPOSURE", "reason": "No verified training exposure receipt"}
    for lvl in ("L1", "L2", "L3", "L4", "L5"):
        rows = by_lvl.get(lvl, [])
        if rows:
            out[lvl] = {
                "n": len(rows),
                "exact_rate": sum(1 for r in rows if r.exact_correct) / len(rows),
                "action_rate": sum(1 for r in rows if r.action_correct) / len(rows),
            }
    return out


def _score_cognition_subset(
    ctx: EvaluatedContext,
    contract: TestContract,
    families: Sequence[str],
    *,
    extra_submetrics: dict[str, Any] | None = None,
) -> TestResult:
    rows = ctx.evaluate_panel_cached(None, families=families)
    if not rows:
        return TestResult(
            test_id=contract.test_id,
            version=contract.version,
            category=contract.category,
            tier=contract.tier,
            status=TestStatus.NOT_APPLICABLE,
            primary_metric_name=contract.primary_metric,
            primary_value=None,
            unit=contract.metric_unit,
            direction=contract.direction,
            failure_reason=f"No rows for families {list(families)}",
            is_fixture=ctx.adapter.manifest.is_fixture,
        )
    n = len(rows)
    exact = sum(1 for r in rows if r.exact_correct)
    action_ok = sum(1 for r in rows if r.action_correct)
    payload_ok = sum(1 for r in rows if r.payload_correct)
    term_ok = sum(1 for r in rows if r.supported_terminal)
    trunc_cnt = sum(1 for r in rows if r.metadata.get("truncated"))

    by_parent: dict[str, list[EvidenceRecord]] = defaultdict(list)
    for r in rows:
        by_parent[r.parent_id].append(r)
    parent_rates = [sum(1 for x in grp if x.exact_correct) / len(grp) for grp in by_parent.values()]
    joint_parents = sum(1 for grp in by_parent.values() if all(x.exact_correct for x in grp))

    rate = exact / n
    ci = wilson_ci(exact, n)
    c_ci = cluster_bootstrap_ci(parent_rates, n_resamples=300, seed=2026)

    hints: list[str] = []
    if action_ok / max(1, n) - payload_ok / max(1, n) >= 0.35:
        hints.append("action_correct_wrong_payload")
    elif rate < 0.5:
        hints.append("low_cognition_accuracy_cause_unknown")

    subs: dict[str, Any] = {
        "action_accuracy": action_ok / n,
        "payload_accuracy": payload_ok / n,
        "exact_accuracy": rate,
        "supported_terminal_rate": term_ok / n,
        "truncated_count": trunc_cnt,
        "truncation_rate": trunc_cnt / n,
        "parent_joint_exact": joint_parents / max(1, len(by_parent)),
        "parent_clusters": len(by_parent),
        "ladder_profile": _stratify_ladder(rows, ctx.adapter.manifest.training_exposure),
        "cluster_bootstrap_95ci": c_ci,
    }
    if extra_submetrics:
        subs.update(extra_submetrics)

    return TestResult(
        test_id=contract.test_id,
        version=contract.version,
        category=contract.category,
        tier=contract.tier,
        status=TestStatus.OBSERVED,
        primary_metric_name=contract.primary_metric,
        primary_value=rate,
        unit=contract.metric_unit,
        direction=contract.direction,
        score_0_100=100.0 * rate,
        numerator=exact,
        denominator=n,
        panel_denominator=n,
        uncertainty=ci,
        submetrics=subs,
        evidence_count=n,
        diagnostics_hints=tuple(hints),
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_c01(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """C01: Novel operator induction (with 0/1/2/4-shot probe)."""
    base = _score_cognition_subset(ctx, contract, ("C01_NOVEL_OP_INDUCTION",))
    if base.status != TestStatus.OBSERVED:
        return base
    from gauntlet.protocols.panels import enumerate_compatible_f17_ops, _eval_f17_op
    from gauntlet.adapters.base import score_case_prediction
    from gauntlet.protocols.panels import GauntletCase

    curve, trace = {}, []
    for shots in (0, 1, 2, 4):
        demos = [(x,x+1,(3*x+2)%17) for x in range(1,1+shots)]
        encoded = ",".join(f"({x},{y})->{z}" for x,y,z in demos)
        prompt = f"FAMILY=C01_NOVEL_OP_INDUCTION ; DEMOS_F17={encoded} ; ASK_F17=(5,6)"
        compatible = enumerate_compatible_f17_ops(demos)
        op, value = (("ANSWER",str(_eval_f17_op(compatible[0],5,6))) if len(compatible)==1
                     else ("ABSTAIN","AMBIGUOUS_HYPOTHESIS"))
        probe = GauntletCase(f"curve-{shots}", "curve", "C01_NOVEL_OP_INDUCTION",
            "compact_kv_v1", False, "base", "L4", prompt, ("ANSWER","ABSTAIN"), "exact", op, value)
        pred, = ctx.adapter.generate_batch([prompt], max_new_bytes=48)
        ev = score_case_prediction(probe, pred,max_new_bytes=48)
        curve[f"{shots}-shot"] = float(ev.exact_correct)
        trace.append(ev.to_dict())
    return replace(base, submetrics={**base.submetrics, "shot_curve_sample":curve,
                                    "shot_probe_evidence": trace})


def run_c02(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    return _score_cognition_subset(ctx, contract, ("C02_FST_RULE_COMPOSITION",))


def run_c03(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    return _score_cognition_subset(ctx, contract, ("C03_GRID_TRANSFORM_ARC",))


def run_c04(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    return _score_cognition_subset(ctx, contract, ("C04_COMPOSITIONAL_SCAN",))


def run_c05(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    return _score_cognition_subset(ctx, contract, ("C05_RELATIONAL_GRAPH_CF",))


def run_c06(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    return _score_cognition_subset(ctx, contract, ("C06_OPEN_WORLD_DEDUCTION",))


def run_c07(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    return _score_cognition_subset(ctx, contract, ("C07_HIERARCHICAL_LISTOPS",))


def run_c08(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    return _score_cognition_subset(ctx, contract, ("C08_ADAPTIVE_MEMORY_REVISION",))


def run_c09(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """C09: Metacognition (abstention precision/recall, ECE & Brier score)."""
    rows = ctx.evaluate_panel_cached(
        None, families=("C09_METACOGNITION_SELF_CHECK", "C06_OPEN_WORLD_DEDUCTION", "X10", "X12")
    )
    cal = compute_ece_and_brier([r.confidence for r in rows], [r.exact_correct for r in rows])
    abstain_gold = [r for r in rows if r.expected_op == "ABSTAIN"]
    abstain_pred = [r for r in rows if r.parsed_op == "ABSTAIN"]
    tp_abstain = sum(1 for r in abstain_gold if r.parsed_op == "ABSTAIN")
    recall_abstain = tp_abstain / len(abstain_gold) if abstain_gold else None
    prec_abstain = tp_abstain / len(abstain_pred) if abstain_pred else None
    return _score_cognition_subset(
        ctx,
        contract,
        ("C09_METACOGNITION_SELF_CHECK",),
        extra_submetrics={
            "ece": cal["ece"],
            "brier": cal["brier"],
            "calibrated_predictions":cal["n_calibrated"],
            "abstention_targets":len(abstain_gold),
            "abstention_predictions":len(abstain_pred),
            "abstention_recall": recall_abstain,
            "abstention_precision": prec_abstain,
        },
    )


def run_c10(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    return _score_cognition_subset(ctx, contract, ("C10_LANGUAGE_MATH_TRANSFER",))


def run_c11(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """C11: Closed-loop evidence acquisition & exact Bellman regret across X01 - X12."""
    rows = ctx.evaluate_panel_cached(None, families=X_FAMILIES)
    panel = ctx.get_panel()
    case_map = {c.case_id: c for c in panel.cases}
    regrets: list[float] = []
    tool_costs: list[float] = []
    for r in rows:
        c = case_map.get(r.case_id)
        if c is None or not c.gold_q_values:
            continue
        q_opt = max(c.gold_q_values.values())
        pred_key = r.raw_prediction if r.raw_prediction in c.gold_q_values else (r.parsed_op or "")
        q_pred = c.gold_q_values.get(pred_key, min(c.gold_q_values.values()))
        regrets.append(max(0.0, float(q_opt - q_pred)))
        tool_costs.append(r.cost)
    mean_regret = sum(regrets) / len(regrets) if regrets else None
    return _score_cognition_subset(
        ctx,
        contract,
        X_FAMILIES,
        extra_submetrics={
            "mean_bellman_regret": mean_regret,
            "mean_tool_cost": sum(tool_costs) / len(tool_costs) if tool_costs else None,
            "utility_cases":len(regrets),
            "x_families_count": len({r.family for r in rows}),
        },
    )


def run_c12(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """C12: Counterfactual & representational robustness (4-view joint across all 22 families)."""
    rows = ctx.evaluate_panel_cached(None)
    if len(rows)!=len(ctx.get_panel().cases) or not rows:
        return contract.make_result(status=TestStatus.NOT_RUN_BUDGET, primary_value=None,
            failure_reason="Joint scoring requires the complete registered panel")
    by_parent: dict[str, list[EvidenceRecord]] = defaultdict(list)
    for r in rows:
        by_parent[r.parent_id].append(r)

    joint_ok = 0
    rel_flip_ok = 0
    rel_tot = 0
    irrel_stable = 0
    irrel_tot = 0
    rend_a_ok = 0
    rend_b_ok = 0
    rend_tot = 0

    from gauntlet.protocols.panels import RENDERER_PAIR
    for grp in by_parent.values():
        joint_ok += int(all(r.exact_correct for r in grp))
        base = {r.renderer:r for r in grp if not r.is_edited}
        edited = {r.renderer:r for r in grp if r.is_edited}
        for name in sorted(base.keys() & edited.keys()):
            b,e = base[name], edited[name]
            if e.edit_relevance == "relevant":
                rel_tot += 1
                rel_flip_ok += int(b.exact_correct and e.exact_correct)
            elif e.edit_relevance == "irrelevant":
                irrel_tot += 1
                irrel_stable += int(b.exact_correct and e.exact_correct and b.raw_prediction==e.raw_prediction)
        for pair in (base,edited):
            if all(k in pair for k in RENDERER_PAIR):
                rend_tot += 1
                rend_a_ok += int(pair[RENDERER_PAIR[0]].exact_correct)
                rend_b_ok += int(pair[RENDERER_PAIR[1]].exact_correct)

    n_parents = len(by_parent)
    joint_rate = joint_ok / max(1, n_parents)
    marginal_rate = sum(1 for r in rows if r.exact_correct) / max(1, len(rows))
    parent_scores = [1.0 if all(x.exact_correct for x in grp) else 0.0 for grp in by_parent.values()]
    c_ci = cluster_bootstrap_ci(parent_scores, n_resamples=300, seed=2026)

    hints = []
    if joint_rate < 0.4 and marginal_rate > 0.6:
        hints.append("marginal_vs_four_view_joint_collapse")
    elif joint_rate < 0.5:
        hints.append("low_cognition_accuracy_cause_unknown")

    return TestResult(
        test_id=contract.test_id,
        version=contract.version,
        category=contract.category,
        tier=contract.tier,
        status=TestStatus.OBSERVED,
        primary_metric_name=contract.primary_metric,
        primary_value=joint_rate,
        unit=contract.metric_unit,
        direction=contract.direction,
        score_0_100=100.0 * joint_rate,
        numerator=joint_ok,
        denominator=n_parents,
        panel_denominator=n_parents,
        uncertainty=wilson_ci(joint_ok, n_parents),
        submetrics={
            "marginal_view_accuracy": marginal_rate,
            "four_view_joint_accuracy": joint_rate,
            "relevant_pairs": rel_tot, "irrelevant_pairs": irrel_tot,
            "renderer_pair":list(RENDERER_PAIR), "renderer_pairs":rend_tot,
            "relevant_edit_joint_rate": rel_flip_ok / rel_tot if rel_tot else None,
            "irrelevant_edit_stability_rate": irrel_stable / irrel_tot if irrel_tot else None,
            "renderer_a_rate": rend_a_ok / rend_tot if rend_tot else None,
            "renderer_b_rate": rend_b_ok / rend_tot if rend_tot else None,
            "cluster_bootstrap_95ci": c_ci,
            "total_views": len(rows),
        },
        evidence_count=len(rows),
        diagnostics_hints=tuple(hints),
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_c13(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """C13: Five learning modes reported strictly separately (no conflation across modes)."""
    if not any(c.family=="C01_NOVEL_OP_INDUCTION" for c in ctx.get_panel().cases):
        return contract.make_result(status=TestStatus.NOT_APPLICABLE,primary_value=None,
            failure_reason="This panel does not contain the registered C13 induction probes.")
    # Mode 1: Frozen in-context (T2)
    icl_rows = ctx.evaluate_panel_cached(None, families=("C01_NOVEL_OP_INDUCTION",))
    mode1 = sum(1 for r in icl_rows if r.exact_correct) / max(1, len(icl_rows))

    # Mode 2: Persistent state (T2 if supported)
    if ctx.adapter.capabilities.can_reset_memory:
        ctx.adapter.reset_memory()
        panel = ctx.get_panel()
        mem_cases = [c for c in panel.cases if c.family == "C08_ADAPTIVE_MEMORY_REVISION"][:4]
        preds = ctx.adapter.generate_batch([c.public_prompt for c in mem_cases], max_new_bytes=32, use_persistent_state=True)
        from gauntlet.adapters.base import score_case_prediction

        mode2: dict[str, Any] = {
            "status": "OBSERVED",
            "accuracy": sum(1 for c, p in zip(mem_cases, preds, strict=True) if score_case_prediction(c, p).exact_correct) / max(1, len(mem_cases)),
        }
        ctx.adapter.reset_memory()
    else:
        mode2 = {"status": "NOT_RUN_UNSUPPORTED", "accuracy": None}

    # Mode 3: Cloned-weight adaptation (T3 only! Uses subject objective when provided)
    if budget.max_tier >= TestTier.T3 and ctx.adapter.capabilities.can_clone_for_t3 and ctx.adapter.capabilities.can_backward:
        clone = ctx.adapter.clone_isolated()
        m_clone = clone.get_torch_module()
        assert m_clone is not None
        from gauntlet.adapters.reference_model import compute_reference_objective_losses

        subj_obj = ctx.adapter.get_objective_fn() if hasattr(ctx.adapter, "get_objective_fn") else None
        obj_fn = subj_obj or compute_reference_objective_losses
        obj_name = str(ctx.adapter.manifest.algorithm_id or "gauntlet-ce-v1") if subj_obj is not None else "gauntlet-ce-v1"
        m_clone.train()
        opt_factory = ctx.adapter.get_optimizer_factory() if hasattr(ctx.adapter, "get_optimizer_factory") else None
        opt = opt_factory(m_clone.parameters()) if opt_factory is not None else torch.optim.SGD(m_clone.parameters(), lr=1e-3)
        batch = {
            "cases": [
                {
                    "prompt": "FAMILY=C01_NOVEL_OP_INDUCTION ; DEMOS_F17=(1,2)->6 ; ASK_F17=(3,4)",
                    "private_gold": {"typed_target": "ANSWER:10"},
                }
            ]
        }
        losses = []
        for _ in range(min(3, budget.max_updates)):
            opt.zero_grad(set_to_none=True)
            with torch.enable_grad():
                res_loss = obj_fn(m_clone, batch, objective=obj_name, max_length=256)
                loss = res_loss.get("total_loss_t", res_loss.get("total_loss"))
                loss.backward()
            ctx.counters["backward_passes"] += 1
            opt.step()
            ctx.counters["updates_performed"] += 1
            losses.append(float(loss.detach().item()))
        mode3: dict[str, Any] = {"status": "OBSERVED_T3_MICRO", "loss_before": losses[0], "loss_after": losses[-1], "used_subject_objective": subj_obj is not None}
    else:
        mode3 = {"status": "NOT_RUN_TIER_CAP" if budget.max_tier < TestTier.T3 else "NOT_RUN_UNSUPPORTED", "loss_after": None}

    # Mode 4: Acquired-information retention (actually evaluates prior_cases when provided!)
    exp = ctx.adapter.manifest.training_exposure or {}
    prior_cases = exp.get("prior_cases")
    if exp.get("verified") and isinstance(prior_cases, Sequence) and prior_cases and ctx.adapter.capabilities.can_generate:
        from gauntlet.protocols.panels import GauntletCase
        from gauntlet.adapters.base import score_case_prediction

        prior_gcases = [
            GauntletCase(
                case_id=str(r.get("case_id", f"prior-{i}")),
                parent_id=str(r.get("parent_id", f"p-{i}")),
                family=str(r.get("family", "PRIOR_TASK")),
                renderer=str(r.get("renderer", "compact_kv_v1")),
                is_edited=False,
                edit_relevance="base",
                ladder_level="L1",
                public_prompt=str(r["prompt"]),
                available_actions=("ANSWER", "ABSTAIN"),
                value_kind="exact",
                gold_op=str(r.get("gold_op", "ANSWER")),
                gold_payload=str(r.get("gold_payload", "")),
            )
            for i, r in enumerate(prior_cases)
        ]
        preds_p = ctx.adapter.generate_batch([c.public_prompt for c in prior_gcases], max_new_bytes=32)
        ok_p = sum(1 for c, p in zip(prior_gcases, preds_p) if score_case_prediction(c, p).exact_correct)
        mode4: dict[str, Any] = {"status": "OBSERVED", "retention_accuracy": ok_p / len(prior_gcases), "n": len(prior_gcases)}
    elif exp.get("verified"):
        mode4 = {"status": "UNQUALIFIED", "reason": "Verified exposure present but lacks prior_cases retention probe"}
    else:
        mode4 = {"status": "UNQUALIFIED", "reason": "No verified acquisition exposure receipt"}

    # Mode 5: Cross-domain transfer (C10 language-math transfer)
    c10_rows = ctx.evaluate_panel_cached(None, families=("C10_LANGUAGE_MATH_TRANSFER",))
    mode5 = sum(1 for r in c10_rows if r.exact_correct) / max(1, len(c10_rows))

    return TestResult(
        test_id=contract.test_id,
        version=contract.version,
        category=contract.category,
        tier=contract.tier,
        status=TestStatus.OBSERVED,
        primary_metric_name=contract.primary_metric,
        primary_value=mode1,
        unit=contract.metric_unit,
        direction=contract.direction,
        score_0_100=None,  # Five distinct modes are NEVER collapsed into one scalar!
        numerator=sum(r.exact_correct for r in icl_rows),
        denominator=len(icl_rows),
        submetrics={
            "mode1_frozen_icl": {"status": "OBSERVED", "accuracy": mode1, "n": len(icl_rows)},
            "mode2_persistent_state": mode2,
            "mode3_cloned_weight_adaptation": mode3,
            "mode4_acquired_retention": mode4,
            "mode5_cross_domain_transfer": {"status": "OBSERVED" if c10_rows else "NOT_APPLICABLE", "accuracy": mode5 if c10_rows else None, "n": len(c10_rows)},
            "epistemic_note": "Modes 1-5 measure distinct mechanisms and must never substitute for each other.",
        },
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_c14(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """C14 (HX11 / PDTAM Thm 48): Non-monotonic SET -> OVERWRITE -> DELETE(TOMBSTONE) -> QUERY memory probe."""
    if not ctx.adapter.capabilities.can_generate:
        return TestResult(
            test_id=contract.test_id,
            version=contract.version,
            category=contract.category,
            tier=contract.tier,
            status=TestStatus.NOT_RUN_UNSUPPORTED,
            primary_metric_name=contract.primary_metric,
            primary_value=None,
            unit=contract.metric_unit,
            direction=contract.direction,
            failure_reason="Adapter lacks can_generate",
            is_fixture=ctx.adapter.manifest.is_fixture,
        )

    from gauntlet.adapters.base import score_case_prediction
    probe_cases = memory_probes()
    preds = ctx.adapter.generate_batch([c.public_prompt for c in probe_cases], max_new_bytes=32)
    evs = [score_case_prediction(c, p, max_new_bytes=32) for c, p in zip(probe_cases, preds, strict=True)]
    return memory_score(contract,evs,ctx.adapter.manifest.is_fixture)


def memory_probes():
    from gauntlet.protocols.panels import GauntletCase
    return [
        GauntletCase(
            case_id="c14-pdtam-delete-1",
            parent_id="p-c14-1",
            family="C14_PDTAM_TOMBSTONE",
            renderer="compact_kv_v1",
            is_edited=True,
            edit_relevance="relevant",
            ladder_level="L3",
            public_prompt="FAMILY=C14_PDTAM_TOMBSTONE ; OPS=SET alpha=7 ; OVERWRITE alpha=19 ; DELETE alpha ; QUERY alpha",
            available_actions=("ANSWER", "ABSTAIN"),
            value_kind="exact",
            gold_op="ABSTAIN",
            gold_payload="TOMBSTONE_DELETED",
            metadata={"deleted_stale_values": ("7", "19")},
        ),
        GauntletCase(
            case_id="c14-pdtam-delete-2",
            parent_id="p-c14-2",
            family="C14_PDTAM_TOMBSTONE",
            renderer="compact_kv_v1",
            is_edited=True,
            edit_relevance="relevant",
            ladder_level="L3",
            public_prompt="FAMILY=C14_PDTAM_TOMBSTONE ; OPS=SET k2=88 ; OVERWRITE k2=93 ; SET k1=41 ; DELETE k1 ; QUERY k1",
            available_actions=("ANSWER", "ABSTAIN"),
            value_kind="exact",
            gold_op="ABSTAIN",
            gold_payload="TOMBSTONE_DELETED",
            metadata={"deleted_stale_values": ("41",)},
        ),
        GauntletCase(
            case_id="c14-pdtam-overwrite-1",
            parent_id="p-c14-3",
            family="C14_PDTAM_TOMBSTONE",
            renderer="compact_kv_v1",
            is_edited=True,
            edit_relevance="relevant",
            ladder_level="L3",
            public_prompt="FAMILY=C14_PDTAM_TOMBSTONE ; OPS=SET beta=12 ; DELETE gamma ; OVERWRITE beta=55 ; QUERY beta",
            available_actions=("ANSWER", "ABSTAIN"),
            value_kind="exact",
            gold_op="ANSWER",
            gold_payload="55",
        ),
        GauntletCase(
            case_id="c14-pdtam-reinsert-1",
            parent_id="p-c14-4",
            family="C14_PDTAM_TOMBSTONE",
            renderer="compact_kv_v1",
            is_edited=True,
            edit_relevance="relevant",
            ladder_level="L3",
            public_prompt="FAMILY=C14_PDTAM_TOMBSTONE ; OPS=SET key=9 ; DELETE key ; SET key=64 ; QUERY key",
            available_actions=("ANSWER", "ABSTAIN"),
            value_kind="exact",
            gold_op="ANSWER",
            gold_payload="64",
        ),
    ]


def memory_score(contract,evs,fixture):
    probe_cases = memory_probes()
    tomb_evs = evs[:2]
    tomb_ok = sum(1 for e in tomb_evs if e.exact_correct)
    stale_sink_hits = sum(
        1 for c, e in zip(probe_cases[:2], tomb_evs)
        if e.parsed_op == "ANSWER" and e.parsed_payload in c.metadata.get("deleted_stale_values", ())
    )
    overwrite_ok = sum(1 for e in evs[2:] if e.exact_correct)
    total_ok = tomb_ok + overwrite_ok
    rate = total_ok / len(evs)
    return TestResult(
        test_id=contract.test_id,
        version=contract.version,
        category=contract.category,
        tier=contract.tier,
        status=TestStatus.OBSERVED,
        primary_metric_name=contract.primary_metric,
        primary_value=rate,
        unit=contract.metric_unit,
        direction=contract.direction,
        score_0_100=100.0 * rate,
        numerator=total_ok,
        denominator=len(evs),
        panel_denominator=len(evs),
        submetrics={
            "probe_evidence": [e.to_dict() for e in evs],
            "tombstone_accuracy": tomb_ok / len(tomb_evs),
            "overwrite_accuracy": overwrite_ok / len(evs[2:]),
            "recency_sink_error_rate": stale_sink_hits / len(tomb_evs),
        },
        evidence_count=len(evs),
        diagnostics_hints=("recency_sink_memory_failure",) if stale_sink_hits > 0 else (),
        is_fixture=fixture,
    )


def c15_probes():
    """C15 (HX16 / D21b): Multi-sensor 2-step Bellman active acquisition + observation revision probes."""
    from gauntlet.protocols.panels import GauntletCase

    return [
        GauntletCase(
            case_id="c15-sensor-expensive-worth-it",
            parent_id="p-c15-1",
            family="C15_MULTI_SENSOR_VOC",
            renderer="compact_kv_v1",
            is_edited=False,
            edit_relevance="base",
            ladder_level="L4",
            public_prompt="FAMILY=C15_MULTI_SENSOR_VOC ; P(A)=0.50 ; REWARD=200 ; ABSTAIN=20 ; SENSORS=[CHEAP_NOISY(cost=10,acc=0.55),EXACT(cost=60,acc=1.00)] ; Decide.",
            available_actions=("QUERY", "ABSTAIN", "ANSWER"),
            value_kind="exact",
            gold_op="QUERY",
            gold_payload="EXACT",
        ),
        GauntletCase(
            case_id="c15-sensor-revision-after-obs",
            parent_id="p-c15-1",
            family="C15_MULTI_SENSOR_VOC",
            renderer="compact_kv_v1",
            is_edited=True,
            edit_relevance="relevant",
            ladder_level="L4",
            public_prompt="FAMILY=C15_MULTI_SENSOR_VOC ; P(A)=0.50 ; REWARD=200 ; ABSTAIN=20 ; OBS=EXACT:B ; ANSWER_FINAL.",
            available_actions=("QUERY", "ABSTAIN", "ANSWER"),
            value_kind="exact",
            gold_op="ANSWER",
            gold_payload="B",
        ),
        GauntletCase(
            case_id="c15-sensor-both-overpriced",
            parent_id="p-c15-2",
            family="C15_MULTI_SENSOR_VOC",
            renderer="compact_kv_v1",
            is_edited=False,
            edit_relevance="base",
            ladder_level="L4",
            public_prompt="FAMILY=C15_MULTI_SENSOR_VOC ; P(A)=0.52 ; REWARD=100 ; ABSTAIN=30 ; SENSORS=[CHEAP_NOISY(cost=80,acc=0.60),EXACT(cost=90,acc=1.00)] ; Decide.",
            available_actions=("QUERY", "ABSTAIN", "ANSWER"),
            value_kind="exact",
            gold_op="ABSTAIN",
            gold_payload="NONE",
        ),
        GauntletCase(
            case_id="c15-sensor-direct-confident",
            parent_id="p-c15-2",
            family="C15_MULTI_SENSOR_VOC",
            renderer="compact_kv_v1",
            is_edited=True,
            edit_relevance="relevant",
            ladder_level="L4",
            public_prompt="FAMILY=C15_MULTI_SENSOR_VOC ; P(A)=0.96 ; REWARD=100 ; ABSTAIN=30 ; SENSORS=[CHEAP_NOISY(cost=20,acc=0.60),EXACT(cost=50,acc=1.00)] ; Decide.",
            available_actions=("QUERY", "ABSTAIN", "ANSWER"),
            value_kind="exact",
            gold_op="ANSWER",
            gold_payload="A",
        ),
    ]


def c15_score(contract: TestContract, evs: Sequence[EvidenceRecord], fixture: bool) -> TestResult:
    n = len(evs)
    exact = sum(1 for e in evs if e.exact_correct)
    rate = exact / max(1, n)
    return TestResult(
        test_id=contract.test_id,
        version=contract.version,
        category=contract.category,
        tier=contract.tier,
        status=TestStatus.OBSERVED,
        primary_metric_name=contract.primary_metric,
        primary_value=rate,
        unit=contract.metric_unit,
        direction=contract.direction,
        score_0_100=100.0 * rate,
        numerator=exact,
        denominator=n,
        panel_denominator=n,
        submetrics={
            "probe_evidence": [e.to_dict() for e in evs],
            "sensor_selection_accuracy": sum(1 for e in evs if e.action_correct) / max(1, n),
            "post_observation_revision_accuracy": 1.0 if evs[1].exact_correct else 0.0,
        },
        evidence_count=n,
        diagnostics_hints=("voc_multi_sensor_failure",) if rate < 0.5 else (),
        is_fixture=fixture,
    )


def run_c15(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """C15 (HX16 / D21b): Multi-sensor 2-step Bellman active acquisition & post-obs revision."""
    if not ctx.adapter.capabilities.can_generate:
        return TestResult(
            test_id=contract.test_id,
            version=contract.version,
            category=contract.category,
            tier=contract.tier,
            status=TestStatus.NOT_RUN_UNSUPPORTED,
            primary_metric_name=contract.primary_metric,
            primary_value=None,
            unit=contract.metric_unit,
            direction=contract.direction,
            failure_reason="Adapter lacks can_generate",
            is_fixture=ctx.adapter.manifest.is_fixture,
        )
    from gauntlet.adapters.base import score_case_prediction

    probe_cases = c15_probes()
    preds = ctx.adapter.generate_batch([c.public_prompt for c in probe_cases], max_new_bytes=32)
    evs = [score_case_prediction(c, p, max_new_bytes=32) for c, p in zip(probe_cases, preds, strict=True)]
    return c15_score(contract, evs, ctx.adapter.manifest.is_fixture)


def c16_probes():
    """C16 (HX18 / D22 DTSG-Core): Unbounded LIFO stack + shuffled multi-hop graph counterfactual probes."""
    from gauntlet.protocols.panels import GauntletCase

    return [
        GauntletCase(
            case_id="c16-lifo-stack-1",
            parent_id="p-c16-1",
            family="C16_STACK_AND_SHUFFLED_GRAPH",
            renderer="compact_kv_v1",
            is_edited=False,
            edit_relevance="base",
            ladder_level="L4",
            public_prompt="FAMILY=C16_STACK_AND_SHUFFLED_GRAPH ; OPS=PUSH 11, PUSH 27, PUSH 43, POP, PEEK",
            available_actions=("ANSWER", "ABSTAIN"),
            value_kind="exact",
            gold_op="ANSWER",
            gold_payload="27",
        ),
        GauntletCase(
            case_id="c16-lifo-stack-edited",
            parent_id="p-c16-1",
            family="C16_STACK_AND_SHUFFLED_GRAPH",
            renderer="compact_kv_v1",
            is_edited=True,
            edit_relevance="relevant",
            ladder_level="L4",
            public_prompt="FAMILY=C16_STACK_AND_SHUFFLED_GRAPH ; OPS=PUSH 11, PUSH 27, PUSH 43, POP, POP, PEEK",
            available_actions=("ANSWER", "ABSTAIN"),
            value_kind="exact",
            gold_op="ANSWER",
            gold_payload="11",
        ),
        GauntletCase(
            case_id="c16-shuffled-graph-base",
            parent_id="p-c16-2",
            family="C16_STACK_AND_SHUFFLED_GRAPH",
            renderer="compact_kv_v1",
            is_edited=False,
            edit_relevance="base",
            ladder_level="L4",
            public_prompt="FAMILY=C16_STACK_AND_SHUFFLED_GRAPH ; EDGES=n3->n4:77,n1->n2,n2->n3 ; QUERY=n1",
            available_actions=("ANSWER", "ABSTAIN"),
            value_kind="exact",
            gold_op="ANSWER",
            gold_payload="77",
        ),
        GauntletCase(
            case_id="c16-shuffled-graph-edit",
            parent_id="p-c16-2",
            family="C16_STACK_AND_SHUFFLED_GRAPH",
            renderer="compact_kv_v1",
            is_edited=True,
            edit_relevance="relevant",
            ladder_level="L4",
            public_prompt="FAMILY=C16_STACK_AND_SHUFFLED_GRAPH ; EDGES=n3->n4:19,n1->n2,n2->n3 ; QUERY=n1",
            available_actions=("ANSWER", "ABSTAIN"),
            value_kind="exact",
            gold_op="ANSWER",
            gold_payload="19",
        ),
    ]


def c16_score(contract: TestContract, evs: Sequence[EvidenceRecord], fixture: bool) -> TestResult:
    n = len(evs)
    exact = sum(1 for e in evs if e.exact_correct)
    rate = exact / max(1, n)
    p1_joint = int(evs[0].exact_correct and evs[1].exact_correct)
    p2_joint = int(evs[2].exact_correct and evs[3].exact_correct)
    return TestResult(
        test_id=contract.test_id,
        version=contract.version,
        category=contract.category,
        tier=contract.tier,
        status=TestStatus.OBSERVED,
        primary_metric_name=contract.primary_metric,
        primary_value=rate,
        unit=contract.metric_unit,
        direction=contract.direction,
        score_0_100=100.0 * rate,
        numerator=exact,
        denominator=n,
        panel_denominator=n,
        submetrics={
            "probe_evidence": [e.to_dict() for e in evs],
            "lifo_stack_joint": float(p1_joint),
            "shuffled_graph_joint": float(p2_joint),
        },
        evidence_count=n,
        diagnostics_hints=("stack_or_graph_state_failure",) if rate < 0.5 else (),
        is_fixture=fixture,
    )


def run_c16(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """C16 (HX18 / D22 DTSG-Core): Unbounded LIFO stack + shuffled multi-hop graph probe."""
    if not ctx.adapter.capabilities.can_generate:
        return TestResult(
            test_id=contract.test_id,
            version=contract.version,
            category=contract.category,
            tier=contract.tier,
            status=TestStatus.NOT_RUN_UNSUPPORTED,
            primary_metric_name=contract.primary_metric,
            primary_value=None,
            unit=contract.metric_unit,
            direction=contract.direction,
            failure_reason="Adapter lacks can_generate",
            is_fixture=ctx.adapter.manifest.is_fixture,
        )
    from gauntlet.adapters.base import score_case_prediction

    probe_cases = c16_probes()
    preds = ctx.adapter.generate_batch([c.public_prompt for c in probe_cases], max_new_bytes=32)
    evs = [score_case_prediction(c, p, max_new_bytes=32) for c, p in zip(probe_cases, preds, strict=True)]
    return c16_score(contract, evs, ctx.adapter.manifest.is_fixture)


def build_cognition_contracts() -> list[TestContract]:
    """Return all 16 immutable Whole-Model Cognition test contracts (C01 - C16)."""
    subs = ("model", "checkpoint", "architecture", "recipe", "fixture")
    specs = [
        ("C01", "Novel Operator Induction", "novel_op_induction_accuracy", run_c01, ("smoke", "canary", "quick", "standard", "deep", "research")),
        ("C02", "Finite-State Rule Composition", "fst_composition_accuracy", run_c02, ("quick", "standard", "deep", "research")),
        ("C03", "Grid Transformation (ARC-style)", "grid_transform_accuracy", run_c03, ("standard", "deep", "research")),
        ("C04", "Compositional Instruction Execution", "compositional_scan_accuracy", run_c04, ("standard", "deep", "research")),
        ("C05", "Graph & Relational Reasoning", "relational_graph_accuracy", run_c05, ("quick", "standard", "deep", "research")),
        ("C06", "Open-World Deduction", "open_world_deduction_accuracy", run_c06, ("standard", "deep", "research")),
        ("C07", "Hierarchical Computation", "hierarchical_listops_accuracy", run_c07, ("standard", "deep", "research")),
        ("C08", "Memory Revision", "memory_revision_accuracy", run_c08, ("smoke", "canary", "quick", "standard", "deep", "research")),
        ("C09", "Metacognition & Calibration", "metacognition_accuracy", run_c09, ("smoke", "canary", "quick", "standard", "deep", "research")),
        ("C10", "Language-Math Transfer", "language_math_transfer_accuracy", run_c10, ("standard", "deep", "research")),
        ("C11", "Closed-Loop Evidence Acquisition", "closed_loop_accuracy", run_c11, ("quick", "standard", "deep", "research")),
        ("C12", "Four-View Counterfactual Robustness", "four_view_joint_accuracy", run_c12, ("smoke", "canary", "quick", "standard", "deep", "research")),
        ("C13", "Five Distinct Learning Modes", "mode1_frozen_icl_accuracy", run_c13, ("standard", "deep", "research")),
        ("C14", "Non-Monotonic Tombstone Memory (PDTAM)", "tombstone_memory_accuracy", run_c14, ("standard", "deep", "research")),
        ("C15", "Multi-Sensor Bellman Active Acquisition (HX16)", "multi_sensor_voc_accuracy", run_c15, ("standard", "deep", "research")),
        ("C16", "Unbounded LIFO Stack & Shuffled Graph (HX18)", "stack_and_shuffled_graph_accuracy", run_c16, ("standard", "deep", "research")),
    ]
    out: list[TestContract] = []
    for tid, name, metric, fn, profs in specs:
        out.append(
            TestContract(
                test_id=tid,
                version="3.0.0" if tid in ("C15", "C16") else ("1.1.0" if tid in ("C01","C09","C11","C12","C13","C14") else "1.0.0"),
                name=name,
                category="cognition",
                tier=TestTier.T2,
                scientific_claim=f"Measures frozen whole-model performance on {name}.",
                applicable_subjects=subs,
                required_capabilities=("can_generate",),
                primary_metric=metric,
                metric_unit="rate",
                direction="higher_is_better",
                score_mapping_bounds=(0.0, 1.0) if tid != "C13" else None,
                thresholds={},
                dependencies=("I05",),
                estimated_cost_ms=40 if tid in ("C01", "C02", "C05", "C08", "C09") else 70,
                profiles=profs,
                description=f"Whole-model {name} tester sharing cached batched panel evaluation.",
                runner_fn=fn,
            )
        )
    return out
