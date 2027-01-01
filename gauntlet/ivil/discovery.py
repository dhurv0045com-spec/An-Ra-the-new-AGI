"""First-principles AGI structure, algorithm, and architecture discovery engine.

Decomposes the 28 IVIL probes into 6 orthogonal AGI computational primitives,
localizes the earliest causal failure stage with competing hypotheses and mutation
recommendations, surfaces shared frontier blind spots across architectures, and
generates strictly evidence-gated donor-hybrid transfer proposals.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from gauntlet.ivil.contracts import (
    AgiPrimitiveAssessment,
    BottleneckDiagnosis,
    HybridProposal,
)

AGI_PRIMITIVES: dict[str, dict[str, Any]] = {
    "state_persistence_and_overwrite": {
        "name": "State Persistence, Overwrite & Tombstone Erasure",
        "probes": ("IVIL-ALG05", "IVIL-ARCH08", "IVIL-ARCH10", "IVIL-COG03", "IVIL-COG10"),
        "mechanistic_evidence_probes": ("IVIL-ALG05",),
        "description": "Exact algebraic write/overwrite/delete without ghost interference across horizon load, O(T) scaling, and returning-vs-novel interference.",
    },
    "noncommutative_operator_composition": {
        "name": "Non-Commutative Operator Composition & Subroutine Reuse",
        "probes": ("IVIL-ARCH07", "IVIL-ARCH14", "IVIL-COG01", "IVIL-COG08"),
        "mechanistic_evidence_probes": ("IVIL-ARCH07",),
        "description": "Order-sensitive internal operator state, zero-marginal high-order expressivity, depth scaling, and nested subroutine reuse.",
    },
    "variable_binding_and_mediation": {
        "name": "Variable Binding, Circuit Specialization & Causal Mediation",
        "probes": ("IVIL-ARCH02", "IVIL-ARCH09", "IVIL-ARCH12", "IVIL-COG02"),
        "mechanistic_evidence_probes": ("IVIL-ARCH02", "IVIL-ARCH09"),
        "description": "Accuracy-weighted causal ablation vs sham, activation interchange mediation, head specialization, and slot binding.",
    },
    "counterfactual_evidence_sensitivity": {
        "name": "Counterfactual Evidence Sensitivity, Calibration & Abstention",
        "probes": ("IVIL-ARCH03", "IVIL-ARCH13", "IVIL-COG04", "IVIL-COG09"),
        "mechanistic_evidence_probes": ("IVIL-ARCH03",),
        "description": "Stronger sensitivity to causal edits than distractors, OOD calibration, dual epistemic humility, and 4-view counterfactual updates.",
    },
    "identifiability_and_adaptive_compute": {
        "name": "Identifiability, Active Info Acquisition & Self-Verification",
        "probes": ("IVIL-ARCH04", "IVIL-ALG09", "IVIL-ALG12", "IVIL-COG05", "IVIL-COG06", "IVIL-COG07", "IVIL-COG11"),
        "mechanistic_evidence_probes": ("IVIL-ARCH04", "IVIL-ALG09"),
        "description": "Execution-coupled halting, non-canceling objectives, post-selection calibration, few-shot induction, active querying, drift recovery & error repair.",
    },
    "continual_plasticity_stability": {
        "name": "Continual Plasticity-Stability & Optimization Geometry",
        "probes": ("IVIL-ALG01", "IVIL-ALG04", "IVIL-ALG06", "IVIL-ALG07", "IVIL-ALG10", "IVIL-ALG11"),
        "mechanistic_evidence_probes": ("IVIL-ALG04",),
        "description": "Gradient exactness, nullspace/SFPE precision, EoS curvature, conflict, grokking efficiency & 10+ task plasticity.",
    },
}

_BOTTLENECK_STAGES: tuple[tuple[int, str, tuple[str, ...]], ...] = (
    (
        0,
        "Stage 0 — Optimization, Calculus & Loss Identifiability",
        ("IVIL-ALG01", "IVIL-ALG02", "IVIL-ALG03", "IVIL-ALG06", "IVIL-ALG07", "IVIL-ALG08", "IVIL-ALG09", "IVIL-ALG12"),
    ),
    (
        1,
        "Stage 1 — Representation Geometry, Masking & Depth Signal Flow",
        ("IVIL-ARCH01", "IVIL-ARCH05", "IVIL-ARCH06", "IVIL-ARCH11"),
    ),
    (
        2,
        "Stage 2 — Internal Mechanism Coupling, Memory, Scaling & Continual Precision",
        ("IVIL-ALG04", "IVIL-ALG05", "IVIL-ALG11", "IVIL-ARCH02", "IVIL-ARCH03", "IVIL-ARCH04", "IVIL-ARCH07", "IVIL-ARCH08", "IVIL-ARCH09", "IVIL-ARCH10", "IVIL-ARCH12", "IVIL-ARCH13", "IVIL-ARCH14"),
    ),
    (
        3,
        "Stage 3 — Anti-Shortcut Cognition, Composition & Interactive Agency",
        ("IVIL-ALG10", "IVIL-COG01", "IVIL-COG02", "IVIL-COG03", "IVIL-COG04", "IVIL-COG05", "IVIL-COG06", "IVIL-COG07", "IVIL-COG08", "IVIL-COG09", "IVIL-COG10", "IVIL-COG11"),
    ),
)

_ROOT_CAUSE_PLAYBOOK: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "WRONG_GRADIENT_DIRECTION": (
        ("Sign or adjoint error in hand-written native BPTT or custom autograd backward.", "Numerical step-size mismatch in finite-difference comparison."),
        ("Audit backward Jacobian signs against float64 central differences per layer.", "Isolate offending op via layer-by-layer gradient checkpoint comparison."),
    ),
    "EDGE_OF_STABILITY_BREACH": (
        ("Learning rate exceeds 2/lambda_max stability margin.", "Sharpness spike caused by unnormalized residuals or extreme logit scale."),
        ("Add warmup/cosine decay or halve learning rate until eta*lambda_max < 1.5.", "Insert RMSNorm/Pre-Norm or spectral norm clipping on high-curvature blocks."),
    ),
    "DESTRUCTIVE_GRADIENT_CONFLICT": (
        ("Auxiliary and primary objectives pull shared trunk parameters in opposing directions.", "Dominant loss scale (>100x) starves secondary skill gradients."),
        ("Apply PCGrad/CAGrad projection or separate objective-specific adapter heads.", "Rebalance loss weights via gradient-norm equalization (GradNorm)."),
    ),
    "ALGEBRAIC_WEIGHT_CANCELLATION": (
        ("Uniform loss weighting cancels identically after denominator normalization (N08/DEF-24).", "Target entropy collapse removes discriminative gradient signal."),
        ("Replace global scalar weight with per-example/per-token non-uniform weighting.", "Verify target label balance and entropy before allocating GPU steps."),
    ),
    "CAUSAL_FUTURE_LEAKAGE": (
        ("Missing or inverted causal attention mask allows future tokens to influence past logits.", "Sequence pooling or bidirectional normalization leaks right context."),
        ("Enforce strictly lower-triangular additive -inf mask and re-run IVIL-ARCH05.", "Replace sequence-wide norm/mean pooling with causal prefix-only statistics."),
    ),
    "SIGNAL_PROPAGATION_COLLAPSE": (
        ("Forward activations or backward gradients shrink/explode exponentially with depth.", "Missing residual scaling or improper initialization variance."),
        ("Add residual skip scaling (1/sqrt(2L)) and Pre-RMSNorm blocks.", "Verify per-layer variance ratio stays within [0.5, 2.0] at initialization."),
    ),
    "SHAM_DOMINATED_MECHANISM": (
        ("Target module is bypassed or contributes only constant activation scale (not computation).", "Downstream layers ignore mechanism semantics."),
        ("Prune or re-parameterize the bypassed branch with direct gradient supervision.", "Add auxiliary loss forcing output sensitivity to mechanism perturbations vs sham."),
    ),
    "NO_DIRECTIONAL_CAUSAL_MEDIATION": (
        ("Intermediate hidden state does not causally encode the manipulated task variable.", "Residual shortcut carries the answer around the inspected bottleneck."),
        ("Constrain information flow through an explicit slot/relational bottleneck.", "Verify alternative layer sites before concluding mechanism is uncoupled."),
    ),
    "NONCOMMUTATIVE_STATE_COLLAPSE": (
        ("Encoder acts like a commutative bag-of-operators (sum/mean pooling erases order).", "State transition matrices nearly commute, collapsing f(g(x)) and g(f(x))."),
        ("Replace commutative pooling with sequential non-commutative state updates or RoPE.", "Introduce structured group/matrix operator composition blocks."),
    ),
    "RECENCY_SINK_TOMBSTONE_FAILURE": (
        ("Memory retains overwritten values (ghost interference) or drops early keys under load.", "Attention sink bias overwhelms explicit key-value binding."),
        ("Adopt exact algebraic Delta-KV or differentiable tombstone stack memory.", "Train with explicit write/overwrite/DELETE sequences beyond recency horizon."),
    ),
    "CONTINUAL_PRECISION_DRIFT": (
        ("Float32 matmul drift degrades orthogonal nullspace basis U_old or SFPE zero-drift.", "Optimizer weight decay leaks into frozen-subspace coordinates."),
        ("Keep U_old projection bases and post-AdamW retraction strictly in float64.", "Mask optimizer updates and weight decay inside the protected subspace."),
    ),
    "STALE_EVIDENCE_FAILURE": (
        ("Model relies on memorized priors or unedited template features instead of updated evidence.", "Insufficient counterfactual pair variance in training data."),
        ("Train with 4-view counterfactual pairs (orig, equiv, relevant edit, irrelevant edit).", "Add paired margin loss between relevant-edit and stale answers."),
    ),
    "NO_FEWSHOT_RULE_INDUCTION": (
        ("Model memorizes fixed task mappings rather than binding in-context demonstrations.", "Output distribution ignores novel label conventions from prompt context."),
        ("Meta-train on randomized symbol-mapping episodes with length-matched controls.", "Include corrupted-label negative controls to penalize blind copying."),
    ),
    "COMPOSITIONAL_DEPTH_FAILURE": (
        ("Model memorizes shallow terminal mappings instead of learning reusable operators.", "Hidden state capacity saturates before required compositional depth."),
        ("Train on depth curriculum with held-out deeper evaluations (k -> k+2).", "Evaluate recurrent/looped operator-sharing blocks vs fixed-depth stacks."),
    ),
    "RELATIONAL_BINDING_FAILURE": (
        ("Model exploits positional/copy-initial shortcuts instead of tracking entity-slot bindings.", "Cross-entity interference blurs overwritten slot states."),
        ("Randomize entity names and graph layouts with overwritten-slot paired episodes.", "Evaluate explicit slot-keyed relational attention or Delta-KV binding."),
    ),
    "OVERWRITTEN_SLOT_BINDING_FAIL": (
        ("Model fails paired overwritten-slot consistency, reverting to stale initial values.", "Binding heads confuse entity identity with slot position."),
        ("Add paired overwrite-contrast supervision and test relational slot-binding donor.", "Run IVIL-ARCH09 interchange on slot-state vectors to localize binding loss."),
    ),
    "HALTING_UNCOUPLED": (
        ("Halting probabilities exist mathematically but do not gate executed compute or logits.", "Depth loop executes constant steps regardless of early-exit threshold."),
        ("Wire halting gate directly into forward loop termination and logit mixture.", "Re-verify K=1 vs K=max_k delta and executed step variance."),
    ),
    "BYPASS_MECHANISM_NO_ACC_DROP": (
        ("Attention or residual skip bypasses the muted mechanism, shifting logits slightly without affecting accuracy.", "Mechanism was trained as a minor regularizer rather than a primary computation path."),
        ("Route task-critical state exclusively through the target mechanism during ablation audits.", "Add dropout/gating pressure on bypass paths or remove the redundant branch."),
    ),
    "PLASTICITY_DECAY_COLLAPSE": (
        ("Accumulated weight norms, dead units, or over-constrained nullspaces extinguish plasticity over 10+ tasks.", "Replay buffer or subspace capacity saturates before later tasks arrive."),
        ("Apply periodic shrink-and-perturb / dormant-neuron reinitialization or SFPE expansion.", "Measure effective rank of trunk activations across task boundaries."),
    ),
    "QUADRATIC_CONTEXT_BOTTLENECK": (
        ("Full quadratic attention dominates compute as sequence length scales T=64 -> 4096.", "Python loop over tokens prevents linear-time DeltaKV parallelism."),
        ("Replace quadratic global attention with chunked/fused linear-time DeltaKV state memory.", "Benchmark exact T* crossover length via detect_context_crossover_length."),
    ),
    "ANISOTROPIC_REPRESENTATION_CONE": (
        ("Hidden vectors collapse into a narrow cone (high mean |cos|, low erank/d).", "Unnormalized residual growth or dominant frequency token bias skews embedding geometry."),
        ("Add Pre-RMSNorm / whitening regularization or cosine-margin contrastive objectives.", "Re-check IVIL-ARCH11 after training warmup."),
    ),
    "UNSPECIALIZED_REDUNDANT_HEADS": (
        ("Attention heads learn near-identical uniform routing rather than distinct primitive circuits.", "Insufficient task diversity or head-level symmetry breaking."),
        ("Introduce task-routed MoE/head gating or head-diversity orthogonality penalties.", "Prune redundant heads after verifying zero accuracy drop."),
    ),
    "OVERCONFIDENT_OOD_FAILURE": (
        ("Softmax logits remain overconfident on unidentifiable or out-of-distribution inputs.", "Absence of explicit abstention supervision or temperature scaling."),
        ("Add abstention-calibrated loss on unidentifiable inputs and verify ECE <= 0.15.", "Apply post-hoc temperature scaling as a baseline control."),
    ),
    "ACTIVE_INFO_ACQUISITION_FAILURE": (
        ("Agent guesses under missing evidence rather than issuing targeted queries.", "Query cost or lack of closed-loop post-query feedback prevents learning value of information."),
        ("Train with explicit closed-loop QUERY -> observation -> revision utility rewards.", "Compare against exact Bellman reference utility ceiling."),
    ),
    "SELF_VERIFICATION_FAILURE": (
        ("Model cannot detect its own intermediate errors or overwrites valid answers blindly.", "Single-pass decoding lacks an error-localization feedback step."),
        ("Train paired corrupted-state detection + localized repair supervision.", "Track false revision rate alongside repair accuracy."),
    ),
    "SUBROUTINE_REUSE_COLLAPSE": (
        ("Skills acquired in isolation fail when invoked inside deeper unseen compositions.", "Surface template memorization prevents binding skill inputs/outputs inside nested contexts."),
        ("Train on compositional nesting curricula with randomized interface symbols.", "Audit intermediate subroutine outputs via IVIL-ARCH09 interchange."),
    ),
    "POST_SELECTION_DOUBLE_DIPPING": (
        ("Feature/subspace selector overfits pure noise, inflating confidence and degrading Brier vs random control.", "Selection and uncertainty estimation share the same noisy sample without sample splitting."),
        ("Use cross-fitted/sample-split uncertainty estimation and apply null-hypothesis shrinkage.", "Compare against random-subspace controls under wide distractor widths (D=32, 64)."),
    ),
    "FIRST_ORDER_SHORTCUT_COLLAPSE": (
        ("Model relies on 1st-order marginal correlations and collapses to ~50% chance on zero-marginal parity/XOR.", "Insufficient multiplicative/nonlinear interaction capacity or over-regularization."),
        ("Introduce explicit product/XOR interaction features, deeper residual MLPs, or neuro-symbolic structure search.", "Evaluate on D=32/64 zero-marginal tasks with 15% label noise."),
    ),
    "EPISTEMIC_HUMILITY_VIOLATION": (
        ("Model hallucinates spurious features on fair Bernoulli noise or miscalibrates under skewed label permutation.", "Naive chance thresholds conflate class imbalance with feature memorization."),
        ("Separate fair Bernoulli(0.5) uncertainty checks from skewed label-permutation marginal calibration.", "Add explicit abstention/null-model evidence weighting."),
    ),
    "CONTINUAL_INTERFERENCE_OR_FORGETTING": (
        ("Returning task A regresses, novel task C triggers false recall, or belief updates fail to overwrite stale priors.", "Slot-memory capacity saturation or missing novelty rejection threshold."),
        ("Add explicit novelty detection + automatic rollback on forced false recall.", "Pair Phase-1 retention delta with Phase-2 acquisition accuracy in G03."),
    ),
    "DRIFT_RECOVERY_OR_FALSE_ALARM_FAIL": (
        ("Unmarked concept drift causes slow recovery or repeated change checks inflate stable-stream false alarms.", "Missing multiple-testing correction on sequential drift detectors."),
        ("Apply alpha-spending / e-value sequential testing and bounded reset windows on confirmed switches.", "Monitor recovery gain and stable false-alarm rate jointly."),
    ),
}


def _probe_map(subject_report: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(p["probe_id"]): dict(p) for p in subject_report.get("probes", ())}


def decompose_agi_primitives(subject_report: Mapping[str, Any]) -> dict[str, Any]:
    """Map one subject's IVIL probe results onto 6 orthogonal AGI computational primitives."""
    subject_id = str(subject_report.get("identity", {}).get("subject_id", "unknown"))
    pmap = _probe_map(subject_report)
    assessments: dict[str, dict[str, Any]] = {}
    summary_counts = {"VERIFIED": 0, "PARTIAL": 0, "FAILED": 0, "UNMEASURED": 0, "ADAPTER_ERROR": 0}

    for prim_id, cfg in AGI_PRIMITIVES.items():
        pids: tuple[str, ...] = cfg["probes"]
        n_pass = 0
        n_fail = 0
        n_unsup = 0
        n_err = 0
        measured: list[str] = []
        missing: list[str] = []

        for pid in pids:
            pr = pmap.get(pid)
            if pr is None:
                n_unsup += 1
                missing.append(pid)
                continue
            st = str(pr.get("status", "UNSUPPORTED"))
            if st == "PASS":
                n_pass += 1
                measured.append(pid)
            elif st == "FAIL":
                n_fail += 1
                measured.append(pid)
            elif st == "ADAPTER_ERROR":
                n_err += 1
                missing.append(pid)
            else:
                # UNSUPPORTED or NOT_APPLICABLE — never coerced to 0 or FAIL
                n_unsup += 1
                missing.append(pid)

        if n_err > 0:
            status = "ADAPTER_ERROR"
        elif n_pass + n_fail == 0:
            status = "UNMEASURED"
        elif n_fail > 0:
            status = "FAILED"
        elif n_pass == len(pids):
            status = "VERIFIED"
        else:
            status = "PARTIAL"

        summary_counts[status] += 1
        evidence_summary = (
            f"{n_pass} PASS, {n_fail} FAIL, {n_unsup} UNMEASURED/NA, {n_err} ADAPTER_ERROR "
            f"out of {len(pids)} primitive probes."
        )
        assessments[prim_id] = AgiPrimitiveAssessment(
            primitive_id=prim_id,
            name=str(cfg["name"]),
            status=status,
            probes_passed=n_pass,
            probes_failed=n_fail,
            probes_unsupported=n_unsup,
            probes_error=n_err,
            measured_probe_ids=tuple(measured),
            missing_probe_ids=tuple(missing),
            evidence_summary=evidence_summary,
        ).to_dict()

    return {
        "subject_id": subject_id,
        "primitives": assessments,
        "verified_count": summary_counts["VERIFIED"],
        "partial_count": summary_counts["PARTIAL"],
        "failed_count": summary_counts["FAILED"],
        "unmeasured_count": summary_counts["UNMEASURED"],
        "error_count": summary_counts["ADAPTER_ERROR"],
    }


def localize_earliest_agi_bottleneck(subject_report: Mapping[str, Any]) -> BottleneckDiagnosis:
    """Locate the earliest causal stage failing in a subject without fabricating unknown causes."""
    subject_id = str(subject_report.get("identity", {}).get("subject_id", "unknown"))
    pmap = _probe_map(subject_report)

    any_measured = any(str(p.get("status")) in ("PASS", "FAIL") for p in pmap.values())
    if not any_measured:
        return BottleneckDiagnosis(
            subject_id=subject_id,
            earliest_stage_index=None,
            earliest_stage_name="UNMEASURED",
            failing_probes=(),
            root_codes=(),
            competing_hypotheses=("No probes were measured (PASS/FAIL) for this subject.",),
            recommended_mutations=("Wire applicable subject hooks and re-run before drawing architectural conclusions.",),
            evidence_level="unmeasured",
        )

    for stage_idx, stage_name, stage_probes in _BOTTLENECK_STAGES:
        failing: list[str] = []
        codes: list[str] = []
        hyps: list[str] = []
        muts: list[str] = []

        for pid in stage_probes:
            pr = pmap.get(pid)
            if not pr or str(pr.get("status")) != "FAIL":
                continue
            failing.append(pid)
            rc = pr.get("root_cause") or {}
            code = str(rc.get("code") or "UNKNOWN_FAILURE")
            if code not in codes:
                codes.append(code)
            play = _ROOT_CAUSE_PLAYBOOK.get(code)
            if play is not None:
                for h in play[0]:
                    if h not in hyps:
                        hyps.append(h)
                for m in play[1]:
                    if m not in muts:
                        muts.append(m)
            else:
                unresolved = f"Unresolved cause for {pid} ({code}): isolate via controlled single-factor ablation."
                if unresolved not in hyps:
                    hyps.append(unresolved)
                rec = f"Inspect submetrics for {pid} and run matched positive/negative control fixture."
                if rec not in muts:
                    muts.append(rec)

        if failing:
            return BottleneckDiagnosis(
                subject_id=subject_id,
                earliest_stage_index=stage_idx,
                earliest_stage_name=stage_name,
                failing_probes=tuple(failing),
                root_codes=tuple(codes),
                competing_hypotheses=tuple(hyps),
                recommended_mutations=tuple(muts),
                evidence_level="measured" if all(c in _ROOT_CAUSE_PLAYBOOK for c in codes) else "partial",
            )

    return BottleneckDiagnosis(
        subject_id=subject_id,
        earliest_stage_index=None,
        earliest_stage_name="NONE_DETECTED",
        failing_probes=(),
        root_codes=(),
        competing_hypotheses=(),
        recommended_mutations=("No measured bottlenecks detected; advance to harder out-of-distribution challenge panels.",),
        evidence_level="measured",
    )


def compare_agi_architectures(subject_reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compare subjects across AGI primitives, bottlenecks, blind spots, and evidence-gated hybrids."""
    primitive_profiles: dict[str, dict[str, Any]] = {}
    bottlenecks: dict[str, dict[str, Any]] = {}
    probe_matrix: dict[str, dict[str, str]] = {}
    families_by_id: dict[str, str] = {}

    for rep in subject_reports:
        idn = rep.get("identity", {})
        sid = str(idn.get("subject_id", "unknown"))
        families_by_id[sid] = str(idn.get("model_family", sid))
        primitive_profiles[sid] = decompose_agi_primitives(rep)
        bottlenecks[sid] = localize_earliest_agi_bottleneck(rep).to_dict()
        for pr in rep.get("probes", ()):
            pid = str(pr["probe_id"])
            probe_matrix.setdefault(pid, {})[sid] = str(pr.get("status", "UNSUPPORTED"))

    # Per-primitive winners (VERIFIED preferred, else highest PASS with 0 FAIL)
    per_primitive_winners: dict[str, list[str]] = {}
    shared_primitive_blind_spots: list[str] = []
    for prim_id in AGI_PRIMITIVES:
        statuses = {sid: prof["primitives"][prim_id]["status"] for sid, prof in primitive_profiles.items()}
        verified = sorted(sid for sid, st in statuses.items() if st == "VERIFIED")
        if verified:
            per_primitive_winners[prim_id] = verified
        else:
            candidates = [
                (prof["primitives"][prim_id]["probes_passed"], sid)
                for sid, prof in primitive_profiles.items()
                if prof["primitives"][prim_id]["status"] == "PARTIAL"
                and prof["primitives"][prim_id]["probes_passed"] > 0
            ]
            if candidates:
                best_n = max(n for n, _ in candidates)
                per_primitive_winners[prim_id] = sorted(sid for n, sid in candidates if n == best_n)
            else:
                per_primitive_winners[prim_id] = []

        measured_sts = [st for st in statuses.values() if st in ("VERIFIED", "PARTIAL", "FAILED")]
        if measured_sts and all(st == "FAILED" for st in measured_sts):
            shared_primitive_blind_spots.append(prim_id)

    # Unique mechanistic strengths & shared frontier probe blind spots
    unique_strengths: list[dict[str, Any]] = []
    shared_probe_blind_spots: list[str] = []
    for pid, smap in sorted(probe_matrix.items()):
        passed_sids = sorted(sid for sid, st in smap.items() if st == "PASS")
        failed_sids = sorted(sid for sid, st in smap.items() if st == "FAIL")
        if len(passed_sids) >= 1 and len(failed_sids) >= 1:
            passed_families = sorted({families_by_id[s] for s in passed_sids})
            if len(passed_sids) == 1 or len(passed_families) == 1:
                unique_strengths.append(
                    {
                        "probe_id": pid,
                        "winner_subjects": passed_sids,
                        "winner_families": passed_families,
                        "failing_subjects": failed_sids,
                    }
                )
        if failed_sids and not passed_sids:
            shared_probe_blind_spots.append(pid)

    # Strictly evidence-gated donor -> recipient hybrid proposals
    hybrid_proposals: list[dict[str, Any]] = []
    sids_sorted = sorted(primitive_profiles.keys())
    for prim_id, cfg in AGI_PRIMITIVES.items():
        mech_probes: tuple[str, ...] = cfg["mechanistic_evidence_probes"]
        prim_probes: tuple[str, ...] = cfg["probes"]
        donors: list[tuple[str, tuple[str, ...]]] = []
        for sid in sids_sorted:
            pst = primitive_profiles[sid]["primitives"][prim_id]["status"]
            if pst not in ("VERIFIED", "PARTIAL"):
                continue
            verified_mech = tuple(mp for mp in mech_probes if probe_matrix.get(mp, {}).get(sid) == "PASS")
            if verified_mech:
                donors.append((sid, verified_mech))
        recipients = [
            sid for sid in sids_sorted if primitive_profiles[sid]["primitives"][prim_id]["status"] == "FAILED"
        ]
        for d_sid, d_ev in donors:
            for r_sid in recipients:
                if d_sid == r_sid:
                    continue
                conf = "strong" if primitive_profiles[d_sid]["primitives"][prim_id]["status"] == "VERIFIED" else "measured"
                hybrid_proposals.append(
                    HybridProposal(
                        proposal_id=f"HYB-{prim_id.upper()}-{d_sid}-TO-{r_sid}",
                        target_primitive=prim_id,
                        donor_subject_id=d_sid,
                        recipient_subject_id=r_sid,
                        donor_mechanism_evidence=d_ev,
                        verification_probes=prim_probes,
                        rationale=(
                            f"Donor '{d_sid}' satisfied '{prim_id}' with mechanistic proof on {list(d_ev)}, "
                            f"while recipient '{r_sid}' failed this primitive."
                        ),
                        confidence=conf,
                    ).to_dict()
                )

    return {
        "primitive_profiles": primitive_profiles,
        "bottlenecks": bottlenecks,
        "per_primitive_winners": per_primitive_winners,
        "unique_mechanistic_strengths": unique_strengths,
        "shared_frontier_blind_spots": {
            "primitives": shared_primitive_blind_spots,
            "probes": shared_probe_blind_spots,
        },
        "donor_hybrid_proposals": hybrid_proposals,
    }
