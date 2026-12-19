"""Evidence-backed diagnostic graph with strict anti-fabrication guarantees."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from anra_v5.planthir.interpretation import synthesize_scientific_interpretation

from gauntlet.contracts import (
    DiagnosticFinding,
    EpistemicStatus,
    EvidenceRecord,
    Scorecard,
    TestResult,
    TestStatus,
)


def _priority(info_value: float, impact: float, cost_s: float) -> float:
    """Transparent expected-information-value-per-second heuristic."""
    return round((float(info_value) * float(impact)) / max(0.1, float(cost_s)), 3)


def diagnose_run(
    *,
    run_id: str,
    results: Sequence[TestResult],
    scorecard: Scorecard,
    evidence: Sequence[EvidenceRecord] = (),
) -> dict[str, Any]:
    """Map observed test results & evidence into confirmed defects, bottlenecks, and unresolved causes."""
    by_id = {r.test_id: r for r in results}
    findings: list[DiagnosticFinding] = []
    idx = 0

    def _next_id() -> str:
        nonlocal idx
        idx += 1
        return f"DIAG-{idx:03d}"

    # 1. Hard instrument / integrity failures -> CONFIRMED_DEFECT
    for tid in ("I01", "I02", "I03", "I04", "I05", "I06", "I07", "I08"):
        r = by_id.get(tid)
        if r is not None and r.status in (TestStatus.FAIL, TestStatus.ERROR):
            t_layer = "training" if tid == "I08" else ("custody" if tid in ("I01", "I06") else "instrument")
            findings.append(
                DiagnosticFinding(
                    finding_id=_next_id(),
                    severity="critical",
                    epistemic_status=EpistemicStatus.CONFIRMED_DEFECT,
                    symptom=f"Integrity test {tid} failed: {r.failure_reason or 'invariant violated'}",
                    evidence_ids=(tid,),
                    affected_locations=("subject/instrument",),
                    competing_hypotheses=(f"Direct invariant violation measured by {tid}",),
                    discriminating_next_tests=(
                        {
                            "test_id": tid,
                            "reason": f"Repair the {tid} defect and re-verify before trusting downstream scores.",
                            "priority": _priority(10.0, 10.0, 0.2),
                        },
                    ),
                    suggested_remedy=f"Inspect {tid} submetrics ({list(r.submetrics.keys())[:5]}) and fix root invariant.",
                    priority_score=_priority(10.0, 10.0, 0.2),
                    confidence_note="Confirmed directly by deterministic integrity fixture.",
                    target_layer=t_layer,
                    blocking=True,
                    action_code=f"FIX_{tid}",
                    numerical_evidence=dict(r.submetrics),
                    estimated_cost_s=0.2,
                    confidence=1.0,
                )
            )

    # 2. Data defects -> CONFIRMED_DEFECT
    for tid in ("D01", "D02", "D05", "D06", "D07", "D08", "D10"):
        r = by_id.get(tid)
        if r is not None and r.status == TestStatus.FAIL:
            findings.append(
                DiagnosticFinding(
                    finding_id=_next_id(),
                    severity="critical" if tid == "D10" else "high",
                    epistemic_status=EpistemicStatus.CONFIRMED_DEFECT,
                    symptom=f"Data quality test {tid} failed: {r.failure_reason}",
                    evidence_ids=(tid,),
                    affected_locations=("dataset_generator_or_splits",),
                    competing_hypotheses=(f"Dataset violates {tid} contract",),
                    discriminating_next_tests=(
                        {
                            "test_id": "D03",
                            "reason": "Inspect family/renderer coverage after repairing dataset defect.",
                            "priority": _priority(6.0, 7.0, 0.2),
                        },
                    ),
                    suggested_remedy=f"Repair flagged rows/splits in {tid} submetrics without training models.",
                    priority_score=_priority(9.0 if tid == "D10" else 8.0, 8.0, 0.3),
                    confidence_note="Confirmed directly on dataset records without model training.",
                    target_layer="data",
                    blocking=True,
                    action_code=f"FIX_{tid}_DATA",
                    numerical_evidence=dict(r.submetrics),
                    estimated_cost_s=0.3,
                    confidence=1.0,
                )
            )

    # 3. Disconnected mechanism / graft / stopping wiring -> CONFIRMED_DEFECT
    a02 = by_id.get("A02")
    a03 = by_id.get("A03")
    a11 = by_id.get("A11")
    a13 = by_id.get("A13")
    if a13 is not None and a13.status == TestStatus.FAIL:
        findings.append(
            DiagnosticFinding(
                finding_id=_next_id(),
                severity="critical",
                epistemic_status=EpistemicStatus.CONFIRMED_DEFECT,
                symptom=f"Stopping controller defect: {a13.failure_reason}",
                evidence_ids=("A13",),
                affected_locations=("model.stopping_controller",),
                competing_hypotheses=("Halt signal is computed mathematically without controlling generation termination.",),
                discriminating_next_tests=(),
                suggested_remedy="Wire stopping_controller decision directly into generation termination loop.",
                priority_score=_priority(9.5, 9.5, 0.2),
                confidence_note="Confirmed directly by causal execution-control perturbation.",
                target_layer="architecture",
                blocking=True,
                action_code="FIX_A13_STOPPING_COUPLING",
                numerical_evidence=dict(a13.submetrics),
                estimated_cost_s=0.2,
                confidence=1.0,
            )
        )
    if a03 is not None and a03.status == TestStatus.FAIL:
        zero_grads = a03.submetrics.get("zero_mechanism_grads", [])
        findings.append(
            DiagnosticFinding(
                finding_id=_next_id(),
                severity="critical",
                epistemic_status=EpistemicStatus.CONFIRMED_DEFECT,
                symptom=f"Zero gradient on active mechanism parameter(s): {zero_grads}",
                evidence_ids=("A03",) + (("A02",) if a02 else ()),
                affected_locations=tuple(str(x) for x in zero_grads) or ("model.forward",),
                competing_hypotheses=(
                    "Mechanism output is detached, zero-multiplied, or bypassed before log_p_unified.",
                ),
                discriminating_next_tests=(
                    {
                        "test_id": "A02",
                        "reason": "Confirm whether ablating the mechanism also gives 0 output delta.",
                        "priority": _priority(9.0, 9.0, 0.2),
                    },
                ),
                suggested_remedy="Wire mechanism feature directly into log_p_unified without .detach() or dead gating.",
                priority_score=_priority(9.5, 9.5, 0.2),
                confidence_note="Confirmed by exact backward pass gradient probe.",
                target_layer="architecture",
                blocking=True,
                action_code="FIX_A03_DISCONNECTED_MECHANISM",
                numerical_evidence=dict(a03.submetrics),
                estimated_cost_s=0.2,
                confidence=1.0,
            )
        )
    elif a11 is not None and a11.status == TestStatus.FAIL:
        findings.append(
            DiagnosticFinding(
                finding_id=_next_id(),
                severity="critical",
                epistemic_status=EpistemicStatus.CONFIRMED_DEFECT,
                symptom=f"Graft integration defect: {a11.failure_reason}",
                evidence_ids=("A11",),
                affected_locations=("model.graft_or_donor",),
                competing_hypotheses=("Donor branch is disconnected from loss/output.",),
                discriminating_next_tests=(),
                suggested_remedy="Verify donor projection enters normalized logit sum and receives non-zero gradient.",
                priority_score=_priority(9.5, 9.0, 0.2),
                confidence_note="Confirmed by A11 forward + backward graft probe.",
                target_layer="architecture",
                blocking=True,
                action_code="FIX_A11_DISCONNECTED_GRAFT",
                numerical_evidence=dict(a11.submetrics),
                estimated_cost_s=0.2,
                confidence=1.0,
            )
        )
    elif a02 is not None and a02.status == TestStatus.FAIL and (a03 is None or a03.status == TestStatus.PASS):
        findings.append(
            DiagnosticFinding(
                finding_id=_next_id(),
                severity="high",
                epistemic_status=EpistemicStatus.LOCALIZED_MECHANISM_BOTTLENECK,
                symptom="Mechanism receives non-zero gradients (A03 PASS) yet ablation produces zero output delta (A02 FAIL).",
                evidence_ids=("A02", "A03"),
                affected_locations=("model.mechanism_gate_or_init",),
                competing_hypotheses=(
                    "Function-preserving zero initialization at step 0.",
                    "Learned non-use / gate collapse where checkpoint learned to ignore the mechanism.",
                ),
                discriminating_next_tests=(
                    {
                        "test_id": "L09",
                        "reason": "Run bounded T3 micro-step probe to see if mechanism activates under gradient descent.",
                        "priority": _priority(7.5, 7.0, 1.0),
                    },
                ),
                suggested_remedy="Inspect mechanism gate values across prompts or run L09 T3 micro-probe.",
                priority_score=_priority(7.5, 7.0, 0.5),
                confidence_note="A03 vs A02 separates disconnected wiring from learned non-use / zero-init.",
            )
        )

    # 4. FP16 or A01/A12 defects -> CONFIRMED_DEFECT
    for tid in ("A01", "A12"):
        r = by_id.get(tid)
        if r is not None and r.status == TestStatus.FAIL:
            findings.append(
                DiagnosticFinding(
                    finding_id=_next_id(),
                    severity="critical",
                    epistemic_status=EpistemicStatus.CONFIRMED_DEFECT,
                    symptom=f"Architecture safety/invariant test {tid} failed: {r.failure_reason}",
                    evidence_ids=(tid,),
                    affected_locations=("model.attention_or_masking",),
                    competing_hypotheses=(f"Direct numerical or causal masking failure in {tid}.",),
                    discriminating_next_tests=(),
                    suggested_remedy="Cast attention scores and softmax to float32 inside autocast; verify causal mask.",
                    priority_score=_priority(9.0, 9.0, 0.2),
                    confidence_note="Confirmed directly by T1 forward/backward fixture.",
                    target_layer="architecture",
                    blocking=True,
                    action_code=f"FIX_{tid}_ARCHITECTURE",
                    numerical_evidence=dict(r.submetrics),
                    estimated_cost_s=0.2,
                    confidence=1.0,
                )
            )

    # 5. Algorithm defects (L01..L08) -> CONFIRMED_DEFECT
    for tid in ("L01", "L02", "L03", "L04", "L05", "L06", "L08"):
        r = by_id.get(tid)
        if r is not None and r.status == TestStatus.FAIL:
            findings.append(
                DiagnosticFinding(
                    finding_id=_next_id(),
                    severity="critical",
                    epistemic_status=EpistemicStatus.CONFIRMED_DEFECT,
                    symptom=f"Algorithm/objective test {tid} failed: {r.failure_reason}",
                    evidence_ids=(tid,),
                    affected_locations=("objective_or_optimizer",),
                    competing_hypotheses=(f"Mathematical implementation mismatch detected by {tid}.",),
                    discriminating_next_tests=(),
                    suggested_remedy=f"Repair {tid} objective/scoring equation against independent reference.",
                    priority_score=_priority(9.5, 9.0, 0.2),
                    confidence_note="Confirmed by exact mathematical reference fixture.",
                    target_layer="algorithm",
                    blocking=True,
                    action_code=f"FIX_{tid}_OBJECTIVE",
                    numerical_evidence=dict(r.submetrics),
                    estimated_cost_s=0.2,
                    confidence=1.0,
                )
            )

    # 6. Action-correct vs payload-wrong bottleneck -> LOCALIZED_MECHANISM_BOTTLENECK
    action_payload_gaps = [
        r for r in results
        if r.category == "cognition" and "action_correct_wrong_payload" in r.diagnostics_hints
    ]
    if action_payload_gaps:
        eids = tuple(r.test_id for r in action_payload_gaps)
        findings.append(
            DiagnosticFinding(
                finding_id=_next_id(),
                severity="high",
                epistemic_status=EpistemicStatus.LOCALIZED_MECHANISM_BOTTLENECK,
                symptom=f"Correct action selection but wrong payload on {list(eids)}.",
                evidence_ids=eids,
                affected_locations=("payload_decoding_or_grounding",),
                competing_hypotheses=(
                    "Output envelope formatting/EOS termination defect during generation.",
                    "Weak payload teacher-forcing / pointer grounding despite intact operation prefix choice.",
                    "Missing intermediate computation / multi-hop retrieval binding.",
                ),
                discriminating_next_tests=(
                    {
                        "test_id": "L04",
                        "reason": "Verify action-prefix vs complete-payload teacher-forced scoring.",
                        "priority": _priority(8.0, 8.0, 0.2),
                    },
                    {
                        "test_id": "A04",
                        "reason": "Isolate pointer/copy vs absent-from-input payload extraction.",
                        "priority": _priority(7.5, 7.5, 0.4),
                    },
                ),
                suggested_remedy="Check generated raw_prediction strings in EVIDENCE.jsonl and test teacher-forced payload scoring.",
                priority_score=_priority(8.0, 8.0, 0.3),
                confidence_note="Localized to payload stage; exact internal cause requires L04/A04/A10 probes.",
            )
        )

    # 7. Marginal vs 4-view joint collapse -> LOCALIZED_MECHANISM_BOTTLENECK
    c12 = by_id.get("C12")
    if c12 is not None and "marginal_vs_four_view_joint_collapse" in c12.diagnostics_hints:
        marg = c12.submetrics.get("marginal_view_accuracy", 0.0)
        joint = c12.submetrics.get("four_view_joint_accuracy", 0.0)
        findings.append(
            DiagnosticFinding(
                finding_id=_next_id(),
                severity="high",
                epistemic_status=EpistemicStatus.LOCALIZED_MECHANISM_BOTTLENECK,
                symptom=f"Large gap between marginal accuracy ({marg:.1%}) and 4-view joint accuracy ({joint:.1%}).",
                evidence_ids=("C12",),
                affected_locations=("renderer_invariance_or_counterfactual_sensitivity",),
                competing_hypotheses=(
                    "Renderer sensitivity (model succeeds on one surface form and fails the other).",
                    "Shortcut reliance failing relevant counterfactual edits.",
                ),
                discriminating_next_tests=(
                    {
                        "test_id": "A10",
                        "reason": "Run internal representation swap to separate surface rendering from latent representation.",
                        "priority": _priority(7.0, 7.0, 0.5),
                    },
                ),
                suggested_remedy="Inspect C12 renderer_a_rate vs renderer_b_rate and relevant_edit_joint_rate.",
                priority_score=_priority(7.5, 7.5, 0.4),
                confidence_note="Localized to cross-view/counterfactual consistency; causal origin not yet proven.",
            )
        )

    # 8. STRICT ANTI-FABRICATION RULE:
    # Low cognition score WITHOUT white-box lesion/probe evidence MUST report CAUSE_UNKNOWN!
    low_cog = [
        r for r in results
        if r.category == "cognition"
        and r.primary_value is not None
        and r.primary_value < 0.50
        and "action_correct_wrong_payload" not in r.diagnostics_hints
        and "marginal_vs_four_view_joint_collapse" not in r.diagnostics_hints
    ]
    if low_cog:
        eids = tuple(r.test_id for r in low_cog)
        has_whitebox = any(by_id.get(x) is not None and by_id[x].status in (TestStatus.PASS, TestStatus.OBSERVED, TestStatus.FAIL) for x in ("A02", "A03", "A10"))
        unknown_reason = (
            "White-box probes ran without isolating a single wiring bug; learned competence deficit remains unresolved."
            if has_whitebox
            else "No white-box mechanism lesion (A02/A10) or gradient probe (A03) was executed to localize the failure."
        )
        next_cands = []
        for probe_id, desc, cost in (
            ("A03", "Check mechanism gradient reachability on a disposable clone.", 0.2),
            ("A02", "Run mechanism ablation lesions to measure causal output sensitivity.", 0.3),
            ("A10", "Run donor/null/sham representation swap to test internal transport.", 0.5),
            ("L09", "Run bounded T3 micro-adaptation probe to test learning signal.", 1.0),
        ):
            if probe_id not in by_id or by_id[probe_id].status in (TestStatus.NOT_RUN_TIER_CAP, TestStatus.NOT_RUN_BUDGET):
                next_cands.append({"test_id": probe_id, "reason": desc, "priority": _priority(8.0, 7.0, cost)})
        if not next_cands:
            next_cands.append({"test_id": "T4_PROPOSAL", "reason": "Requires matched controlled training (T4) to separate capacity vs data vs objective.", "priority": 1.0})

        findings.append(
            DiagnosticFinding(
                finding_id=_next_id(),
                severity="medium",
                epistemic_status=EpistemicStatus.OBSERVED_LIMITATION_CAUSE_UNKNOWN,
                symptom=f"Low observed cognition score (<50%) on {list(eids)} without proven causal mechanism failure.",
                evidence_ids=eids,
                affected_locations=(),
                competing_hypotheses=(
                    "Subject is an untrained/randomly-initialized model or heuristic baseline.",
                    "Learned competence deficit from insufficient training data, steps, or objective mismatch.",
                    "Internal mechanism or decoding bottleneck not yet probed by lesions/interventions.",
                ),
                discriminating_next_tests=tuple(next_cands),
                suggested_remedy="Do NOT infer an architectural defect from score alone; run the ranked discriminating probes next.",
                priority_score=max((c["priority"] for c in next_cands), default=5.0),
                confidence_note=f"Anti-fabrication rule enforced: {unknown_reason}",
            )
        )

    # HEXCORE Gen C-V5/V6/V7/V8/V9 native mechanism diagnostics (A14-A18, D11-D12, I09, L11, C14-C16)
    hx_defect_specs = (
        ("I09", "custody", "FIX_I09_REPLICATION_ACCOUNTING", "custody.replication_ledger", "CE-61 pseudoreplication or duplicate parameter hash counted as independent."),
        ("A14", "architecture", "FIX_A14_SPECTRAL_BOUND", "model.spectral_guard", "Weyl-amortized spectral norm exceeds tau bound."),
        ("A15", "architecture", "FIX_A15_BACKBONE_DRIFT", "model.backbone_layers", "Intermediate backbone layers drifted on frozen task."),
        ("A16", "architecture", "FIX_A16_SFPE_EXPANSION", "model.capacity_expansion", "Capacity expansion failed strict function preservation."),
        ("A17", "architecture", "FIX_A17_ROUTER_STARVATION", "model.competence_router", "State-stream gradient starved under confidence scale skew."),
        ("A18", "architecture", "FIX_A18_POLICY_OBSERVABILITY", "model.policy_interface", "DEF-23 hidden-state policy leak (TV > 0 under identical public observation)."),
        ("L11", "algorithm", "FIX_L11_STOPPING_BALANCE", "algorithm.stopping_objective", "DEF-24 single-class stopping collapse or N08 uniform weight cancellation."),
        ("D11", "data", "FIX_D11_OPERATOR_BIJECTIVITY", "data.operator_transitions", "Operator bank exhibits CE-52 semigroup collapse or non-coprime depths."),
        ("D12", "data", "FIX_D12_CATALYST_BARRIER", "data.semigroup_alphabet", "CE-58 purely-singular semigroup alphabet lacks an invertible catalyst."),
    )
    for h_tid, h_layer, h_code, h_loc, h_hyp in hx_defect_specs:
        hr = by_id.get(h_tid)
        if hr is not None and hr.status == TestStatus.FAIL:
            findings.append(
                DiagnosticFinding(
                    finding_id=_next_id(),
                    severity="high",
                    epistemic_status=EpistemicStatus.CONFIRMED_DEFECT,
                    symptom=f"{h_tid} failed: {hr.failure_reason or h_hyp}",
                    evidence_ids=(h_tid,),
                    affected_locations=(h_loc,),
                    competing_hypotheses=(h_hyp,),
                    discriminating_next_tests=(),
                    suggested_remedy=f"Repair {h_loc} to satisfy {h_tid} contract.",
                    priority_score=_priority(8.5, 8.5, 0.3),
                    confidence_note=f"Confirmed directly by native {h_tid} mechanism probe.",
                    target_layer=h_layer,
                    blocking=True,
                    action_code=h_code,
                    numerical_evidence=dict(hr.submetrics),
                    estimated_cost_s=0.3,
                    confidence=1.0,
                )
            )
    c14 = by_id.get("C14")
    if c14 is not None and "recency_sink_memory_failure" in c14.diagnostics_hints:
        findings.append(
            DiagnosticFinding(
                finding_id=_next_id(),
                severity="high",
                epistemic_status=EpistemicStatus.LOCALIZED_MECHANISM_BOTTLENECK,
                symptom="C14 detected deleted-key recency-sink leakage on PDTAM tombstone queries.",
                evidence_ids=("C14",),
                affected_locations=("model.dynamic_memory",),
                competing_hypotheses=(
                    "Memory module behaves as a monotonic recency sink without explicit tombstone erasure.",
                ),
                discriminating_next_tests=(),
                suggested_remedy="Use explicit DELETE tombstone masking rather than recency overwrite heuristics.",
                priority_score=_priority(8.0, 8.0, 0.3),
                confidence_note="Confirmed directly on C14 SET->OVERWRITE->DELETE->QUERY probe.",
                target_layer="architecture",
                blocking=False,
                action_code="FIX_C14_TOMBSTONE_MEMORY",
                numerical_evidence=dict(c14.submetrics),
                estimated_cost_s=0.3,
                confidence=0.95,
            )
        )

    # Integrate Palantiri synthesize_scientific_interpretation with matching signature params
    c12 = by_id.get("C12")
    a07 = by_id.get("A07")
    invariance_map = dict(c12.submetrics) if c12 is not None and c12.submetrics else None
    depth_map = dict(a07.submetrics) if a07 is not None and a07.submetrics else None
    surgical_map = {
        r.test_id: {"status": r.status.value, "value": r.primary_value, "submetrics": dict(r.submetrics)}
        for r in results
        if r.test_id in ("A02", "A05", "A10", "A11", "A13")
        and r.status in (TestStatus.PASS, TestStatus.FAIL, TestStatus.OBSERVED)
    } or None
    subgoal_map = (
        {
            "action_rate": sum(1 for e in evidence if e.action_correct) / len(evidence),
            "payload_rate": sum(1 for e in evidence if e.payload_correct) / len(evidence),
            "exact_rate": sum(1 for e in evidence if e.exact_correct) / len(evidence),
            "n": len(evidence),
        }
        if evidence
        else None
    )
    obs_metrics = {
        r.test_id: float(r.primary_value)
        for r in results
        if r.primary_value is not None
    } or None
    pal_report = synthesize_scientific_interpretation(
        experiment_id=run_id,
        instrument_validation={
            "passed": scorecard.integrity_gate_passed,
            "kernel_id": "gauntlet-v2",
            "status": "PASS" if scorecard.integrity_gate_passed else "FAIL",
            "defects": [{"test_id": fid} for fid in scorecard.integrity_failures],
        },
        subgoal_decomposition=subgoal_map,
        invariance_counterfactuals=invariance_map,
        surgical_ablation=surgical_map,
        compute_depth_scaling=depth_map,
        observed_metrics_for_falsifiers=obs_metrics,
    )

    findings.sort(key=lambda f: -f.priority_score)
    return {
        "schema": "gauntlet-diagnostics-v2",
        "run_id": run_id,
        "integrity_gate_passed": scorecard.integrity_gate_passed,
        "finding_count": len(findings),
        "findings": [f.to_dict() for f in findings],
        "palantiri_interpretation_status": pal_report.status,
        "epistemic_summary": {
            "confirmed_defects": sum(1 for f in findings if f.epistemic_status == EpistemicStatus.CONFIRMED_DEFECT),
            "localized_bottlenecks": sum(1 for f in findings if f.epistemic_status == EpistemicStatus.LOCALIZED_MECHANISM_BOTTLENECK),
            "unknown_causes": sum(1 for f in findings if f.epistemic_status == EpistemicStatus.OBSERVED_LIMITATION_CAUSE_UNKNOWN),
        },
    }
