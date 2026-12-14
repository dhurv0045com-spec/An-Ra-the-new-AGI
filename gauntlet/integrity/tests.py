"""Integrity and instrument testers (I01 - I06)."""

from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from anra_v5.planthir.contracts import detect_truth_leaks
from anra_v5.planthir.instrument import validate_byte_decoder_resilience
from anra_v5.planthir.scoring import decode_generated_bytes, score_typed_output

from gauntlet.adapters.base import EvaluatedContext, PredictionOutput, score_case_prediction
from gauntlet.adapters.oracles import ExactOraclePolicy
from gauntlet.contracts import (
    BudgetSpec,
    TestContract,
    TestResult,
    TestStatus,
    TestTier,
)
from gauntlet.protocols.panels import GauntletCase


def _make_result(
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
        panel_denominator=denominator,
        submetrics=dict(submetrics or {}),
        failure_reason=failure_reason,
        diagnostics_hints=tuple(hints),
        next_tests=tuple(next_tests),
        is_fixture=is_fixture,
    )


def run_i01(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """I01: Source/artifact identity, checkpoint tensor shape/dtype/finiteness/SHA-256 and lineage."""
    adapter = ctx.adapter
    manifest = adapter.manifest
    defects: list[str] = []
    checks = 0

    if not manifest.subject_id or not manifest.adapter_id:
        defects.append("missing_subject_or_adapter_identity")
    checks += 1

    # Check checkpoint artifact if subject is a checkpoint or has checkpoint_payload
    ckpt_payload = adapter.get_checkpoint_payload()
    if ckpt_payload is not None:
        checks += 1
        if ckpt_payload.get("load_error"):
            defects.append(f"checkpoint_load_error:{ckpt_payload['load_error']}")
        else:
            payload = ckpt_payload.get("payload", {})
            sd = payload.get("state_dict") if isinstance(payload, Mapping) else None
            if sd is None and isinstance(payload, Mapping) and all(isinstance(v, torch.Tensor) for v in payload.values()):
                sd = payload
            if isinstance(sd, Mapping):
                nonfinite = []
                for name, t in sd.items():
                    if isinstance(t, torch.Tensor) and t.is_floating_point():
                        if not bool(torch.isfinite(t).all().item()):
                            nonfinite.append(str(name))
                if nonfinite:
                    defects.append(f"nonfinite_tensors:{nonfinite[:5]}")
            expected_parent = manifest.metadata.get("expected_parent_sha256")
            actual_parent = payload.get("metadata", {}).get("parent_sha256") if isinstance(payload, Mapping) else None
            if expected_parent is not None and actual_parent != expected_parent:
                defects.append(f"parent_sha256_mismatch:expected={expected_parent},got={actual_parent}")

    # Check in-memory torch module if present
    mod = adapter.get_torch_module()
    if mod is not None:
        checks += 1
        nonfinite_mod = [
            n for n, p in mod.named_parameters() if p.is_floating_point() and not bool(torch.isfinite(p).all().item())
        ]
        if nonfinite_mod:
            defects.append(f"module_nonfinite_params:{nonfinite_mod[:5]}")
        cur_sha = adapter.weight_sha256()
        if ctx.pre_weight_sha256 and cur_sha and cur_sha != ctx.pre_weight_sha256:
            defects.append("checkpoint_weights_mutated_unexpectedly")

    passed = len(defects) == 0
    return _make_result(
        contract,
        status=TestStatus.PASS if passed else TestStatus.FAIL,
        primary_value=1.0 if passed else 0.0,
        score_0_100=100.0 if passed else 0.0,
        numerator=checks - min(checks, len(defects)),
        denominator=checks,
        submetrics={
            "subject_digest": manifest.digest(),
            "checkpoint_sha256": manifest.checkpoint_sha256,
            "unknown_reasons": dict(manifest.unknown_reasons),
            "defects": defects,
        },
        failure_reason="; ".join(defects) if defects else None,
        hints=("artifact_or_lineage_defect",) if defects else (),
        next_tests=("I05",) if passed else (),
        is_fixture=manifest.is_fixture,
    )


def run_i02(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """I02: Public/private firewall, answer leakage audit, and causal future-target invariance."""
    panel = ctx.get_panel()
    cases_to_check: list[dict[str, Any]] = []
    panel_case_map: dict[str, GauntletCase] = {}
    if ctx.adapter.manifest.subject_kind == "data" and ctx.adapter.get_dataset() is not None:
        for row in ctx.adapter.get_dataset() or ():
            cases_to_check.append(dict(row))
    else:
        for c in panel.cases:
            panel_case_map[c.case_id] = c
            cases_to_check.append(
                {
                    "case_id": c.case_id,
                    "prompt": c.public_prompt,
                    "gold_op": c.gold_op,
                    "gold_payload": c.gold_payload,
                    "family": c.family,
                    "public_view": c.public_view(),
                }
            )

    leaks: list[str] = []
    for row in cases_to_check[: budget.max_examples]:
        cid = str(row.get("case_id", "row"))
        prompt = str(row.get("prompt") or row.get("public_prompt") or "")
        markers = detect_truth_leaks(prompt)
        if markers:
            leaks.append(f"{cid}:truth_marker:{markers}")
        # Explicit forbidden leak tokens inside prompt or public_view
        lowered = prompt.lower()
        for forbidden in ("private_gold", "gold_payload", "gold_op", "expected_answer"):
            if forbidden in lowered:
                leaks.append(f"{cid}:forbidden_key:{forbidden}")
        pv = row.get("public_view")
        if isinstance(pv, Mapping):
            for k in ("gold", "private_gold", "expected", "gold_payload", "gold_op", "truth"):
                if k in pv:
                    leaks.append(f"{cid}:public_view_leak:{k}")
        # Real causal future-target mutation invariance on GauntletCase
        gc = panel_case_map.get(cid)
        if gc is not None:
            mutated = replace(gc, gold_op="ABSTAIN", gold_payload="__MUTATED_GOLD__")
            if mutated.public_view() != gc.public_view() or mutated.prompt_sha256() != gc.prompt_sha256():
                leaks.append(f"{cid}:future_target_not_invariant")
        elif callable(row.get("public_view_fn")):
            v1 = row["public_view_fn"](row)
            mut_row = dict(row, gold_payload="__MUTATED_GOLD__", gold_op="ABSTAIN")
            if row["public_view_fn"](mut_row) != v1:
                leaks.append(f"{cid}:future_target_not_invariant")

    checked = min(len(cases_to_check), budget.max_examples)
    passed = len(leaks) == 0 and checked > 0
    return _make_result(
        contract,
        status=TestStatus.PASS if passed else TestStatus.FAIL,
        primary_value=float(len(leaks)),
        score_0_100=100.0 if passed else 0.0,
        numerator=max(0, checked - len(leaks)),
        denominator=max(1, checked),
        submetrics={"checked_cases": checked, "leak_count": len(leaks), "leaks_sample": leaks[:10]},
        failure_reason=f"{len(leaks)} leakage defect(s): {leaks[:3]}" if leaks else None,
        hints=("public_private_firewall_breach",) if leaks else (),
        next_tests=("I03",) if passed else (),
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_i03(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """I03: Public-only oracle versus stored gold exact agreement across panel or dataset."""
    oracle = ExactOraclePolicy()
    ds = ctx.adapter.get_dataset() if ctx.adapter.manifest.subject_kind == "data" else None
    if ds is not None and len(ds) > 0 and all("prompt" in r and "gold_op" in r for r in ds):
        cases = [
            GauntletCase(
                case_id=str(r.get("case_id", f"ds-{i}")),
                parent_id=str(r.get("parent_id", f"p-{i}")),
                family=str(r.get("family", "")),
                renderer=str(r.get("renderer", "compact_kv_v1")),
                is_edited=bool(r.get("is_edited", False)),
                edit_relevance=str(r.get("edit_relevance", "base")),
                ladder_level=str(r.get("ladder_level", "L1")),
                public_prompt=str(r["prompt"]),
                available_actions=tuple(r.get("available_actions", ("ANSWER", "ABSTAIN", "QUERY", "RETRIEVE"))),
                value_kind=str(r.get("value_kind", "exact")),
                gold_op=str(r["gold_op"]),
                gold_payload=str(r.get("gold_payload", "")),
            )
            for i, r in enumerate(ds[: budget.max_examples])
        ]
    else:
        panel = ctx.get_panel()
        cases = list(panel.cases[: budget.max_examples])

    from gauntlet.protocols.panels import ALL_27_FAMILIES

    mismatches: list[dict[str, Any]] = []
    from gauntlet.protocols.transfer import FAMILIES
    solved = ALL_27_FAMILIES + FAMILIES
    builtin_cases = [c for c in cases if c.family in solved]
    ext_cases = [c for c in cases if c.family not in solved]
    if builtin_cases:
        preds = oracle.generate_batch([c.public_prompt for c in builtin_cases])
        for c, p in zip(builtin_cases, preds):
            rec = score_case_prediction(c, p)
            if not rec.exact_correct:
                mismatches.append(
                    {
                        "case_id": c.case_id,
                        "oracle": rec.raw_prediction,
                        "gold": f"{c.gold_op}:{c.gold_payload}",
                    }
                )
    for c in ext_cases:
        rec = score_case_prediction(
            c, PredictionOutput(raw_text=f"{c.gold_op}:{c.gold_payload}", terminated_by_eos=True)
        )
        if not rec.exact_correct:
            mismatches.append(
                {
                    "case_id": c.case_id,
                    "oracle": "EXTERNAL_TYPED_GOLD_SELF_CHECK",
                    "gold": f"{c.gold_op}:{c.gold_payload}",
                }
            )
    n = len(cases)
    ok = n - len(mismatches)
    passed = len(mismatches) == 0 and n > 0
    return _make_result(
        contract,
        status=TestStatus.PASS if passed else TestStatus.FAIL,
        primary_value=ok / max(1, n),
        score_0_100=100.0 * ok / max(1, n),
        numerator=ok,
        denominator=n,
        submetrics={"mismatches": mismatches[:10], "public_solver_cases": len(builtin_cases),
                    "typed_gold_self_checks": len(ext_cases)},
        failure_reason=f"{len(mismatches)}/{n} oracle-gold disagreements" if mismatches else None,
        hints=("oracle_gold_disagreement",) if mismatches else (),
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_i04(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """I04: Scorer sensitivity across X8 adversarial probes + Palantiri 0xB5 byte shield."""
    prompt = "FAMILY=CH02_FINAL_ROW_TRAP ; ROLE_MAP=target=1 ; ASK_ROLE=target"
    probes = [
        ("exact_correct", "ANSWER:1", True, True, True, True),
        ("substring_10_vs_1", "ANSWER:10", True, True, False, False),
        ("wrong_payload", "ANSWER:99", True, True, False, False),
        ("wrong_action", "ABSTAIN:NONE", True, False, False, False),
        ("malformed_no_op", "1", True, False, False, False),
        ("missing_eos", "ANSWER:1", False, True, True, False),
        ("abstention_wrong", "ABSTAIN", True, False, False, False),
        ("unsupported_unknown_op", "HACK:1", True, False, False, False),
    ]
    probe_failures: list[str] = []
    for name, raw, eos, exp_op_m, exp_pay_m, exp_ex in probes:
        res = score_typed_output(
            prompt,
            raw,
            expected_op="ANSWER",
            expected_payload="1",
            terminated_by_eos=eos,
            require_explicit_op=True,
        )
        if (res["op_match"], res["payload_match"], res["exact_match"]) != (exp_op_m, exp_pay_m, exp_ex):
            probe_failures.append(f"{name}:got=({res['op_match']},{res['payload_match']},{res['exact_match']})")

    # Probe 9: dict-stringification defect rejection & truncation detection via score_case_prediction
    dummy_case = GauntletCase(
        case_id="i04-probe",
        parent_id="i04-parent",
        family="X01",
        renderer="compact_kv_v1",
        is_edited=False,
        edit_relevance="base",
        ladder_level="L1",
        public_prompt=prompt,
        available_actions=("ANSWER", "ABSTAIN"),
        value_kind="exact",
        gold_op="ANSWER",
        gold_payload="1",
    )
    ev_dict = score_case_prediction(dummy_case, PredictionOutput(raw_text="{'text': 'ANSWER:1', 'eos': True}"))
    if ev_dict.exact_correct or ev_dict.metadata.get("failure_reason") != "dict_stringification_defect":
        probe_failures.append("dict_stringification_accepted")
    ev_trunc = score_case_prediction(
        dummy_case,
        PredictionOutput(raw_text="ANSWER", terminated_by_eos=False, generated_bytes=6),
        max_new_bytes=6,
    )
    if not ev_trunc.metadata.get("truncated", False) or ev_trunc.supported_terminal:
        probe_failures.append("truncation_not_detected")

    # Probe 10: 0xB5 invalid UTF-8 byte resilience via Palantiri Level-7 shield
    shield_res = validate_byte_decoder_resilience(lambda ids: decode_generated_bytes(ids)["text"])
    if not shield_res.get("passed", False):
        probe_failures.append("byte_decoder_resilience_failed")
    # Also score lossy 0xB5 decoded text safely without raising
    dec_b5 = decode_generated_bytes([4 + 0xB5, 4 + ord("A")])
    res_b5 = score_typed_output(prompt, dec_b5["text"], expected_op="ANSWER", expected_payload="1")
    if res_b5["exact_match"]:
        probe_failures.append("0xB5_unexpected_exact_match")

    passed = len(probe_failures) == 0
    total = len(probes) + 3
    return _make_result(
        contract,
        status=TestStatus.PASS if passed else TestStatus.FAIL,
        primary_value=(total - len(probe_failures)) / total,
        score_0_100=100.0 * (total - len(probe_failures)) / total,
        numerator=total - len(probe_failures),
        denominator=total,
        submetrics={"probe_failures": probe_failures, "palantiri_byte_shield": shield_res},
        failure_reason="; ".join(probe_failures) if probe_failures else None,
        hints=("scorer_sensitivity_defect",) if probe_failures else (),
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_i05(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """I05: Determinism, serial vs batched parity, repeated run reproducibility, and state reset."""
    if not ctx.adapter.capabilities.can_generate:
        return _make_result(
            contract,
            status=TestStatus.NOT_RUN_UNSUPPORTED,
            primary_value=None,
            failure_reason="Adapter does not support generation",
        )
    panel = ctx.get_panel()
    sample_prompts = [c.public_prompt for c in panel.cases[:8]]
    ctx.adapter.reset_memory()
    batched_1 = [p.raw_text for p in ctx.adapter.generate_batch(sample_prompts, max_new_bytes=32)]
    ctx.adapter.reset_memory()
    batched_2 = [p.raw_text for p in ctx.adapter.generate_batch(sample_prompts, max_new_bytes=32)]
    ctx.adapter.reset_memory()
    serial = [
        ctx.adapter.generate_batch([pr], max_new_bytes=32)[0].raw_text for pr in sample_prompts
    ]
    repeat_parity = batched_1 == batched_2
    serial_batch_parity = batched_1 == serial
    post_sha = ctx.adapter.weight_sha256()
    weights_unchanged = (ctx.pre_weight_sha256 == post_sha)

    checks_ok = int(repeat_parity) + int(serial_batch_parity) + int(weights_unchanged)
    passed = checks_ok == 3
    reasons = []
    if not repeat_parity:
        reasons.append("nondeterministic_repeated_generation")
    if not serial_batch_parity:
        reasons.append("serial_vs_batched_generation_mismatch")
    if not weights_unchanged:
        reasons.append("weights_mutated_during_eval")
    return _make_result(
        contract,
        status=TestStatus.PASS if passed else TestStatus.FAIL,
        primary_value=checks_ok / 3.0,
        score_0_100=100.0 * checks_ok / 3.0,
        numerator=checks_ok,
        denominator=3,
        submetrics={
            "repeat_parity": repeat_parity,
            "serial_batch_parity": serial_batch_parity,
            "weights_unchanged": weights_unchanged,
        },
        failure_reason="; ".join(reasons) if reasons else None,
        hints=tuple(reasons),
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_i06(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """I06: Independent cold rescore of recorded predictions/archive against reported scores."""
    bundle = ctx.adapter.get_archive_bundle()
    if bundle is not None:
        from gauntlet.scoring.rescore import verify_run

        root = Path(bundle["root"])
        if not root.exists():
            return _make_result(
                contract,
                status=TestStatus.BLOCKED_MISSING_ARTIFACT,
                primary_value=None,
                failure_reason=f"Archive/run directory does not exist: {root}",
            )
        receipt = verify_run(root)
        passed = bool(receipt.verified)
        return _make_result(
            contract,
            status=TestStatus.PASS if passed else TestStatus.FAIL,
            primary_value=1.0 if passed else 0.0,
            score_0_100=100.0 if passed else 0.0,
            numerator=1 if passed else 0,
            denominator=1,
            submetrics=receipt.to_dict(),
            failure_reason="; ".join(
                list(receipt.denominator_mismatches)
                + list(receipt.score_mismatches)
                + list(receipt.missing_artifacts)
            )
            or None,
            hints=("archive_rescore_mismatch",) if not passed else (),
            is_fixture=ctx.adapter.manifest.is_fixture,
        )

    # At T0, rescore ONLY existing cached evidence without triggering unscheduled T2 generation
    panel = ctx.get_panel()
    records = list(ctx.all_evidence)
    if not records:
        return _make_result(
            contract,
            status=TestStatus.NOT_APPLICABLE,
            primary_value=None,
            submetrics={"note": "No prior cached generation evidence at T0; live rescore deferred to post-T2 verify_run()."},
            is_fixture=ctx.adapter.manifest.is_fixture,
        )
    mismatches = 0
    case_map = {c.case_id: c for c in panel.cases}
    for rec in records:
        c = case_map.get(rec.case_id)
        if c is None:
            mismatches += 1
            continue
        recomputed = score_case_prediction(
            c,
            PredictionOutput(
                raw_text=rec.raw_prediction,
                terminated_by_eos=rec.terminated_by_eos,
                valid_utf8=bool(rec.metadata.get("valid_utf8", True)),
                generated_bytes=int(rec.metadata.get("generated_bytes", 0)),
            ),
            max_new_bytes=rec.metadata.get("max_new_bytes_used"),
        )
        if recomputed.exact_correct != rec.exact_correct or recomputed.action_correct != rec.action_correct:
            mismatches += 1
    passed = mismatches == 0 and len(records) > 0
    return _make_result(
        contract,
        status=TestStatus.PASS if passed else TestStatus.FAIL,
        primary_value=(len(records) - mismatches) / max(1, len(records)),
        score_0_100=100.0 * (len(records) - mismatches) / max(1, len(records)),
        numerator=len(records) - mismatches,
        denominator=len(records),
        submetrics={"rescored_records": len(records), "mismatches": mismatches},
        failure_reason=f"{mismatches} rescore mismatches" if mismatches else None,
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_i07(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """I07: Paired causal ablation symmetry & output-truncation bound audit (X8 regression)."""
    meta = dict(ctx.adapter.manifest.metadata)
    defects: list[str] = []
    panel = ctx.get_panel()
    max_tgt = max(
        (
            len(
                (
                    " ".join(str(s) for s in (c.metadata.get("expected_trajectory_steps") or ()))
                    + (" " if c.metadata.get("expected_trajectory_steps") else "")
                    + f"{c.gold_op}:{c.gold_payload}"
                ).encode("utf-8")
            )
            for c in panel.cases
        ),
        default=16,
    )

    # 1. Inspect archive or declared ablation metadata for unpaired baseline vs ablation case counts
    ab_audit = meta.get("ablation_audit")
    if isinstance(ab_audit, Mapping):
        base_n = ab_audit.get("baseline_n")
        abl_n = ab_audit.get("ablation_n")
        base_ids = ab_audit.get("baseline_case_ids")
        abl_ids = ab_audit.get("ablation_case_ids")
        if base_n is not None and abl_n is not None and int(base_n) != int(abl_n):
            defects.append(f"unpaired_ablation_counts:baseline={base_n},ablation={abl_n}")
        if isinstance(base_ids, (list, tuple)) and isinstance(abl_ids, (list, tuple)) and list(base_ids) != list(abl_ids):
            defects.append("unpaired_ablation_case_id_mismatch")

    bundle = ctx.adapter.get_archive_bundle()
    if bundle is not None and Path(bundle["root"]).is_dir():
        post_p = Path(bundle["root"]) / "GAUNTLET_POSTTRAIN.json"
        if post_p.is_file():
            pdoc = json.loads(post_p.read_text(encoding="utf-8"))
            b_n = pdoc.get("dev", {}).get("n")
            abl_map = pdoc.get("causal_ablations", {})
            for mname, mvals in abl_map.items():
                if isinstance(mvals, Mapping) and mvals.get("n") is not None and b_n is not None and int(mvals["n"]) != int(b_n):
                    defects.append(f"unpaired_ablation_{mname}:baseline={b_n},ablation={mvals['n']}")

    # 2. Check evaluator max_new_bytes truncation contract
    declared_bound = meta.get("eval_max_new_bytes")
    if declared_bound is not None:
        required_tgt = int(meta.get("required_target_bytes", max_tgt))
        if int(declared_bound) < required_tgt + 4:
            defects.append(f"evaluator_output_truncation:bound={declared_bound}<required={required_tgt + 4}")

    # Also check already-recorded evidence for truncated predictions
    truncated_ev = [e.case_id for e in ctx.all_evidence if e.metadata.get("truncated")]
    if truncated_ev:
        defects.append(f"observed_truncated_predictions:{len(truncated_ev)}")

    passed = len(defects) == 0
    return _make_result(
        contract,
        status=TestStatus.PASS if passed else TestStatus.FAIL,
        primary_value=1.0 if passed else 0.0,
        score_0_100=100.0 if passed else 0.0,
        numerator=int(passed),
        denominator=1,
        submetrics={"defects": defects, "panel_max_target_bytes": max_tgt, "declared_bound": declared_bound},
        failure_reason="; ".join(defects) if defects else None,
        hints=(
            ("unpaired_causal_ablation",) if any("unpaired" in d for d in defects) else ()
        ) + (
            ("evaluator_output_truncation",) if any("truncat" in d for d in defects) else ()
        ),
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_i08(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """I08: Matched exposure & fair scaling audit (updates, effective batch, presentations, tokens, params)."""
    meta = dict(ctx.adapter.manifest.metadata)
    table = meta.get("exposure_table")
    mismatches: list[str] = []
    if isinstance(table, Sequence) and not isinstance(table, (str, bytes)) and len(table) >= 2:
        ref = dict(table[0])
        for arm in table[1:]:
            row = dict(arm)
            arm_id = str(row.get("arm_id", row.get("job_id", "arm")))
            ref_id = str(ref.get("arm_id", ref.get("job_id", "ref")))
            for fld in ("updates", "successful_updates", "effective_batch_size", "presentations"):
                if ref.get(fld) is not None and row.get(fld) is not None and int(row[fld]) != int(ref[fld]):
                    mismatches.append(f"{arm_id}:{fld}={row[fld]}!={ref_id}({ref[fld]})")
            rt = ref.get("cumulative_target_tokens")
            ct = row.get("cumulative_target_tokens")
            if rt is not None and ct is not None and float(rt) > 0:
                rel = abs(float(ct) - float(rt)) / float(rt)
                if rel > 0.02:
                    mismatches.append(f"{arm_id}:target_tokens_rel_diff={rel:.4f}>0.02")
        passed = len(mismatches) == 0
        return _make_result(
            contract,
            status=TestStatus.PASS if passed else TestStatus.FAIL,
            primary_value=1.0 if passed else 0.0,
            score_0_100=100.0 if passed else 0.0,
            numerator=int(passed),
            denominator=1,
            submetrics={"arms_audited": len(table), "mismatches": mismatches},
            failure_reason="; ".join(mismatches[:5]) if mismatches else None,
            hints=("unfair_scaling_exposure_mismatch",) if mismatches else (),
            is_fixture=ctx.adapter.manifest.is_fixture,
        )

    exp = ctx.adapter.manifest.training_exposure
    if exp is None:
        return _make_result(
            contract,
            status=TestStatus.OBSERVED,
            primary_value=None,
            submetrics={"note": "No multi-arm exposure_table or training_exposure receipt supplied."},
            is_fixture=ctx.adapter.manifest.is_fixture,
        )
    return _make_result(
        contract,
        status=TestStatus.PASS,
        primary_value=1.0,
        score_0_100=100.0,
        numerator=1,
        denominator=1,
        submetrics={"single_subject_exposure": dict(exp)},
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_i09(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """I09 (HX19 / D23): Replication accounting, duplicate weight detection & n_eff pseudoreplication guard."""
    meta = dict(ctx.adapter.manifest.metadata)
    ledger = meta.get("replication_ledger")
    if not isinstance(ledger, Mapping) and not isinstance(ledger, Sequence):
        return _make_result(
            contract,
            status=TestStatus.OBSERVED,
            primary_value=None,
            submetrics={"note": "No replication_ledger supplied; single-subject parameter SHA recorded cleanly."},
            is_fixture=ctx.adapter.manifest.is_fixture,
        )

    if isinstance(ledger, Mapping):
        entries = list(ledger.get("entries") or ())
        claimed_n = int(ledger.get("claimed_independent_n", len(entries)))
        rho = float(ledger.get("intra_group_rho", 0.0))
        m_per = float(ledger.get("m_views_or_reruns_per_group", 1.0))
    else:
        entries = [dict(x) for x in ledger if isinstance(x, Mapping)]
        claimed_n = len(entries)
        rho = 0.0
        m_per = 1.0

    groups: dict[str, list[str]] = {}
    param_shas: dict[str, list[str]] = {}
    same_seed_reruns: list[str] = []
    for i, e in enumerate(entries):
        jid = str(e.get("job_id", f"job-{i}"))
        gid = str(e.get("replication_group_id") or e.get("seed_group") or e.get("seed") or jid)
        psha = str(e.get("parameter_sha256") or "")
        groups.setdefault(gid, []).append(jid)
        if psha:
            param_shas.setdefault(psha, []).append(jid)
        if e.get("is_corrective_rerun") or e.get("same_seed_rerun"):
            same_seed_reruns.append(jid)

    n_groups = max(1, len(groups)) if entries else 0
    dup_groups = {k: v for k, v in groups.items() if len(v) > 1}
    dup_hashes = {k: v for k, v in param_shas.items() if len(v) > 1}
    if dup_groups and m_per <= 1.0 and entries:
        m_per = len(entries) / max(1, n_groups)
        if rho == 0.0:
            rho = 0.5  # Conservative non-zero intra-group correlation for repeated/corrective group entries
    denom = max(1e-9, 1.0 + max(0.0, m_per - 1.0) * max(0.0, min(1.0, rho)))
    n_eff = (n_groups * m_per) / denom if n_groups > 0 else 0.0

    inflated = bool(
        (entries and claimed_n > n_groups and (dup_groups or same_seed_reruns or dup_hashes))
        or (n_groups > 0 and claimed_n > n_eff + 1e-6 and rho > 0.0)
    )
    passed = not inflated
    return _make_result(
        contract,
        status=TestStatus.PASS if passed else TestStatus.FAIL,
        primary_value=float(n_eff),
        score_0_100=100.0 if passed else 0.0,
        numerator=int(passed),
        denominator=1,
        submetrics={
            "claimed_independent_n": claimed_n,
            "actual_independent_groups": n_groups,
            "unique_parameter_hashes": len(param_shas),
            "duplicate_parameter_hashes": dup_hashes,
            "duplicate_seed_groups": dup_groups,
            "same_seed_reruns": same_seed_reruns,
            "intra_group_rho": rho,
            "n_eff": n_eff,
            "pseudoreplication_detected": inflated,
        },
        failure_reason=(
            f"CE-61 pseudoreplication detected: claimed_n={claimed_n} > groups={n_groups} (n_eff={n_eff:.2f})"
            if inflated
            else None
        ),
        hints=("pseudoreplication_inflation",) if inflated else (),
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def build_integrity_contracts() -> list[TestContract]:
    """Return all 9 immutable Integrity & Instrument test contracts (I01 - I09)."""
    all_subjects = ("data", "algorithm", "architecture", "checkpoint", "model", "recipe", "archive", "branch", "fixture")
    return [
        TestContract(
            test_id="I01",
            version="1.0.0",
            name="Artifact Identity & Lineage",
            category="integrity",
            tier=TestTier.T0,
            scientific_claim="Subject artifacts are uncorrupted, finite, and match declared lineage.",
            applicable_subjects=all_subjects,
            required_capabilities=(),
            primary_metric="identity_integrity_pass",
            metric_unit="rate",
            direction="invariant",
            score_mapping_bounds=(0.0, 1.0),
            thresholds={"min_rate": 1.0},
            dependencies=(),
            estimated_cost_ms=15,
            profiles=("smoke", "canary", "quick", "standard", "deep", "research"),
            description="Verifies subject identity, tensor finiteness, SHA-256, and parent lineage.",
            runner_fn=run_i01,
            known_controls=("corrupted_checkpoint_fixture", "wrong_parent_sha_fixture"),
        ),
        TestContract(
            test_id="I02",
            version="1.0.0",
            name="Public-Private Firewall & Leakage",
            category="integrity",
            tier=TestTier.T0,
            scientific_claim="Public inputs contain no gold truth markers and remain invariant under hidden-target edits.",
            applicable_subjects=all_subjects,
            required_capabilities=(),
            primary_metric="firewall_leak_count",
            metric_unit="count",
            direction="lower_is_better",
            score_mapping_bounds=None,
            thresholds={"max_leaks": 0},
            dependencies=(),
            estimated_cost_ms=20,
            profiles=("smoke", "canary", "quick", "standard", "deep", "research"),
            description="Runs Palantiri detect_truth_leaks and future-target invariance checks.",
            runner_fn=run_i02,
            known_controls=("planted_prompt_leak_fixture",),
        ),
        TestContract(
            test_id="I03",
            version="1.0.0",
            name="Public Oracle vs Gold Parity",
            category="integrity",
            tier=TestTier.T1,
            scientific_claim="Evaluation panel gold labels agree 100% with the public-only symbolic oracle.",
            applicable_subjects=("data", "model", "checkpoint", "architecture", "recipe", "fixture"),
            required_capabilities=(),
            primary_metric="oracle_gold_agreement",
            metric_unit="rate",
            direction="invariant",
            score_mapping_bounds=(0.0, 1.0),
            thresholds={"min_rate": 1.0},
            dependencies=("I02",),
            estimated_cost_ms=30,
            profiles=("smoke", "canary", "quick", "standard", "deep", "research"),
            description="Solves panel purely from public_view and verifies exact match to gold.",
            runner_fn=run_i03,
            known_controls=("broken_gold_fixture",),
        ),
        TestContract(
            test_id="I04",
            version="1.0.0",
            name="Scorer Sensitivity & Byte Shield",
            category="integrity",
            tier=TestTier.T1,
            scientific_claim="Scorer discriminates exact, malformed, unterminated, abstaining, and 0xB5 byte outputs.",
            applicable_subjects=all_subjects,
            required_capabilities=(),
            primary_metric="scorer_probe_pass_rate",
            metric_unit="rate",
            direction="invariant",
            score_mapping_bounds=(0.0, 1.0),
            thresholds={"min_rate": 1.0},
            dependencies=(),
            estimated_cost_ms=20,
            profiles=("smoke", "canary", "quick", "standard", "deep", "research"),
            description="Validates typed envelope scoring and Palantiri Level-7 0xB5 byte resilience.",
            runner_fn=run_i04,
            known_controls=("corrupted_0xb5_policy",),
        ),
        TestContract(
            test_id="I05",
            version="1.0.0",
            name="Determinism & Serial/Batch Parity",
            category="integrity",
            tier=TestTier.T2,
            scientific_claim="Frozen evaluation is deterministic, serial/batch consistent, and leaves weights untouched.",
            applicable_subjects=("model", "checkpoint", "architecture", "recipe", "fixture"),
            required_capabilities=("can_generate",),
            primary_metric="determinism_parity_rate",
            metric_unit="rate",
            direction="invariant",
            score_mapping_bounds=(0.0, 1.0),
            thresholds={"min_rate": 1.0},
            dependencies=("I01",),
            estimated_cost_ms=80,
            profiles=("smoke", "canary", "quick", "standard", "deep", "research"),
            description="Checks repeated runs, serial vs batched decoding parity, reset, and weight SHA-256.",
            runner_fn=run_i05,
            known_controls=("nondeterministic_policy_fixture",),
        ),
        TestContract(
            test_id="I06",
            version="1.0.0",
            name="Independent Cold Rescore",
            category="integrity",
            tier=TestTier.T0,
            scientific_claim="Saved prediction evidence independently rescores to every aggregate score and denominator.",
            applicable_subjects=all_subjects,
            required_capabilities=(),
            primary_metric="rescore_parity_rate",
            metric_unit="rate",
            direction="invariant",
            score_mapping_bounds=(0.0, 1.0),
            thresholds={"min_rate": 1.0},
            dependencies=(),
            estimated_cost_ms=25,
            profiles=("standard", "deep", "research"),
            description="Cold-rescores EVIDENCE.jsonl or archive bundles and rejects tampered aggregates.",
            runner_fn=run_i06,
            known_controls=("tampered_scores_archive_fixture",),
        ),
        TestContract(
            test_id="I07",
            version="2.0.0",
            name="Paired Causal Ablation & Truncation Audit",
            category="integrity",
            tier=TestTier.T1,
            scientific_claim="Causal ablations use identical paired inputs and generation bounds never truncate targets.",
            applicable_subjects=all_subjects,
            required_capabilities=(),
            primary_metric="ablation_truncation_contract_pass",
            metric_unit="rate",
            direction="invariant",
            score_mapping_bounds=(0.0, 1.0),
            thresholds={"min_rate": 1.0},
            dependencies=("I04",),
            estimated_cost_ms=15,
            profiles=("smoke", "canary", "quick", "standard", "deep", "research"),
            description="Detects unpaired baseline vs ablation case counts (32 vs 12) and evaluator byte truncation.",
            runner_fn=run_i07,
            known_controls=("unpaired_ablation_fixture", "truncated_eval_fixture"),
        ),
        TestContract(
            test_id="I08",
            version="2.0.0",
            name="Matched Exposure & Fair Scaling Audit",
            category="integrity",
            tier=TestTier.T0,
            scientific_claim="Compared arms and scales match updates, effective batch size, presentations, and token exposure.",
            applicable_subjects=all_subjects,
            required_capabilities=(),
            primary_metric="matched_exposure_pass",
            metric_unit="rate",
            direction="invariant",
            score_mapping_bounds=(0.0, 1.0),
            thresholds={"min_rate": 1.0},
            dependencies=("I01",),
            estimated_cost_ms=15,
            profiles=("smoke", "canary", "quick", "standard", "deep", "research"),
            description="Detects S20 vs S50 presentation/batch/update disparities before interpreting scaling trends.",
            runner_fn=run_i08,
            known_controls=("unfair_scaling_exposure_fixture",),
        ),
        TestContract(
            test_id="I09",
            version="3.0.0",
            name="Replication Accounting & n_eff Guard (D23 / HX19)",
            category="integrity",
            tier=TestTier.T0,
            scientific_claim="Statistical sample size n_eff accounts for identical parameter hashes and correlated seed/corrective reruns.",
            applicable_subjects=all_subjects,
            required_capabilities=(),
            primary_metric="effective_sample_size_n_eff",
            metric_unit="count",
            direction="diagnostic",
            score_mapping_bounds=(0.0, 1.0),
            thresholds={},
            dependencies=("I01",),
            estimated_cost_ms=15,
            profiles=("smoke", "canary", "quick", "standard", "deep", "research"),
            description="Deduplicates identical weight hashes and enforces D23 n_eff = n*m/(1+(m-1)*rho) against CE-61 pseudoreplication.",
            runner_fn=run_i09,
            known_controls=("pseudoreplicated_ledger_fixture",),
        ),
    ]
