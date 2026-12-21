"""Stage 0/1/2 V9.5 evaluation pipeline, independent cold rescoring, comparison matrix & owner report."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from gauntlet.contracts import canonical_sha256, serialize_json
from gauntlet.v95.adapters import V95Prediction, V95PredictionCache, V95SubjectAdapter, verify_adapter_contract
from gauntlet.v95.audits import validate_panel_health
from gauntlet.v95.schema import (
    CanonicalCase,
    CaseStatus,
    ExpectedCaseManifest,
    PredeclaredLimits,
    V95_BENCHMARK_VERSION,
    V95_PROTOCOL_VERSION,
)
from gauntlet.v95.scoring import (
    build_worked_average_vs_guard_example,
    check_two_cent_per_seed_guard,
    compare_clustered_arms,
    score_v95_predictions,
)


def run_v95_stage0(
    adapter: V95SubjectAdapter,
    cases: Sequence[CanonicalCase],
    *,
    manifest: ExpectedCaseManifest | None = None,
    fail_fast: bool = True,
) -> dict[str, Any]:
    """Stage 0 fail-fast: validate panel health (dedup, answerability, oracle, shortcuts) + adapter contract."""
    exp_manifest = manifest or ExpectedCaseManifest.from_cases("v95_stage0", cases)
    panel = validate_panel_health(cases)
    sample = cases[: min(6, len(cases))]
    adp_check = verify_adapter_contract(adapter, sample)
    passed = bool(panel["accepted"] and adp_check["passed"])
    report = {
        "schema": "gauntlet-v95-stage0-v1",
        "benchmark_version": V95_BENCHMARK_VERSION,
        "protocol_version": V95_PROTOCOL_VERSION,
        "subject_id": adapter.subject_id,
        "passed": passed,
        "fail_fast": bool(fail_fast),
        "manifest_digest": exp_manifest.digest,
        "panel_health": panel,
        "adapter_contract": adp_check,
    }
    if fail_fast and not passed:
        raise RuntimeError(
            f"V9.5 Stage 0 FAILED: panel_reasons={panel['broken_reasons']}, adapter_errors={adp_check['adapter_errors']}"
        )
    return report


def run_v95_stage1(
    adapter: V95SubjectAdapter,
    cases: Sequence[CanonicalCase],
    *,
    manifest: ExpectedCaseManifest | None = None,
    cache: V95PredictionCache | None = None,
    limits: PredeclaredLimits | None = None,
    out_dir: str | Path | None = None,
    gpu_seconds: float | None = None,
    old_skill_before: Mapping[str, float] | None = None,
    old_skill_after: Mapping[str, float] | None = None,
    regrets_by_seed: Mapping[int, float] | None = None,
    has_controlled_sham: bool = False,
) -> dict[str, Any]:
    """Stage 1 hot-device evaluation with strict identity-bound caching and custody bundle export."""
    exp_manifest = manifest or ExpectedCaseManifest.from_cases("v95_stage1", cases)
    dig = adapter.parameter_digest()
    meta_sig = f"{dig}:{canonical_sha256(adapter.decoder_config)}:{V95_PROTOCOL_VERSION}"
    preds: list[V95Prediction] = []
    cache_hits = 0

    for c in cases:
        if cache is not None:
            ckey = cache.build_key(
                subject_id=adapter.subject_id,
                parameter_digest=dig,
                decoder_config=adapter.decoder_config,
                case=c,
            )
            hit = cache.get(ckey, expected_meta_sig=meta_sig)
            if hit is not None:
                preds.append(hit)
                cache_hits += 1
                continue
        pred = adapter.predict_one(c)
        if cache is not None and pred.status != CaseStatus.ADAPTER_ERROR:
            cache.put(ckey, pred, metadata_signature=meta_sig)
        preds.append(pred)

    scores = score_v95_predictions(
        cases,
        preds,
        expected_manifest=exp_manifest,
        limits=limits,
        seed_range=str(adapter.seed),
        gpu_seconds=gpu_seconds,
        old_skill_before=old_skill_before,
        old_skill_after=old_skill_after,
        has_controlled_sham=has_controlled_sham,
    )
    bundle_digest = canonical_sha256(
        {
            "subject_id": adapter.subject_id,
            "parameter_digest": dig,
            "manifest_digest": exp_manifest.digest,
            "predictions": [p.to_dict() for p in preds],
        }
    )
    result: dict[str, Any] = {
        "schema": "gauntlet-v95-stage1-v1",
        "benchmark_version": V95_BENCHMARK_VERSION,
        "protocol_version": V95_PROTOCOL_VERSION,
        "subject_id": adapter.subject_id,
        "architecture_id": adapter.architecture_id,
        "seed": adapter.seed,
        "device": str(adapter.expected_device),
        "parameter_digest": dig,
        "manifest_digest": exp_manifest.digest,
        "bundle_digest": bundle_digest,
        "cache_hits": cache_hits,
        "predictions": [p.to_dict() for p in preds],
        "scores": scores,
        "regrets_by_seed": {str(k): float(v) for k, v in (regrets_by_seed or {}).items()},
        "training_metadata": dict(adapter.training_metadata),
    }

    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        (od / "RAW_PREDICTIONS.json").write_text(serialize_json({"bundle_digest": bundle_digest, "subject_id": adapter.subject_id, "parameter_digest": dig, "manifest_digest": exp_manifest.digest, "predictions": result["predictions"]}), encoding="utf-8")
        (od / "STAGE1_RESULT.json").write_text(serialize_json(result), encoding="utf-8")
        result["bundle_dir"] = str(od)
    return result


def cold_rescore_bundle(
    bundle_dir: str | Path,
    cases: Sequence[CanonicalCase],
    *,
    expected_manifest: ExpectedCaseManifest | None = None,
    limits: PredeclaredLimits | None = None,
) -> dict[str, Any]:
    """Independently reload RAW_PREDICTIONS.json and recompute all metrics without trusting summaries."""
    bd = Path(bundle_dir)
    raw_doc = json.loads((bd / "RAW_PREDICTIONS.json").read_text(encoding="utf-8"))
    exp_manifest = expected_manifest or ExpectedCaseManifest.from_cases("v95_cold_rescore", cases)
    recomputed_digest = canonical_sha256(
        {
            "subject_id": raw_doc["subject_id"],
            "parameter_digest": raw_doc["parameter_digest"],
            "manifest_digest": raw_doc["manifest_digest"],
            "predictions": raw_doc["predictions"],
        }
    )
    digest_ok = (recomputed_digest == raw_doc["bundle_digest"]) and (raw_doc["manifest_digest"] == exp_manifest.digest)
    preds = [
        V95Prediction(
            case_id=d["case_id"],
            status=CaseStatus(d["status"]),
            answer=d.get("answer"),
            trace=tuple(d.get("trace") or ()),
            confidence=d.get("confidence"),
            numeric_value=d.get("numeric_value"),
            error_code=d.get("error_code"),
            error_detail=d.get("error_detail"),
        )
        for d in raw_doc["predictions"]
    ]
    rescored = score_v95_predictions(cases, preds, expected_manifest=exp_manifest, limits=limits)
    return {
        "schema": "gauntlet-v95-cold-rescore-v1",
        "digest_verified": digest_ok,
        "recomputed_digest": recomputed_digest,
        "recorded_digest": raw_doc["bundle_digest"],
        "scores": rescored,
    }


def _render_owner_report_md(matrix: Mapping[str, Any]) -> str:
    lines = [
        f"# GAUNTLET V9.5 Independent Evaluation — One-Page Owner Report",
        "",
        f"- **Benchmark:** `{matrix['benchmark_version']}` | **Protocol:** `{matrix['protocol_version']}` | **Generated:** `{matrix['generated_at']}`",
        "- **Rule:** Distinct tracks are NEVER averaged into one scalar percentage.",
        "",
        "## Arm Summary (Per Track — Never Cross-Averaged)",
        "| Arm | Weakest Family | GPU s | 2-Cent Guard | Unsup / Err |",
        "|---|---|---:|---|---|",
    ]
    for arm in matrix["arms"]:
        wf = arm.get("weakest_family")
        wf_s = f"`{wf['track']}/{wf['scenario']}` ({wf['complete_family_accuracy']})" if wf else "-"
        g = arm.get("two_cent_guard") or {}
        g_s = g.get("status", "NOT_EVALUATED")
        err_u = f"{arm['unsupported_cases']} / {arm['adapter_error_cases']}"
        gpu_s = str(arm["gpu_seconds"]) if arm.get("gpu_seconds") is not None else "CPU"
        lines.append(f"| `{arm['subject_id']}` | {wf_s} | {gpu_s} | **{g_s}** | {err_u} |")
    lines.extend(["", "## Per-Scenario Breakdown (First Arm / Baseline & Failures)", "| Track | Scenario | Status | OK/Tot | Fail/Inv/Miss | Trace | Regret(c) | Failing IDs |", "|---|---|---|---:|---|---:|---:|---|"])
    if matrix["arms"]:
        for r in matrix["arms"][0]["scenarios"]:
            ids = ", ".join(r["supporting_failing_case_ids"][:3]) or "-"
            tr = f"{r['exact_trace_accuracy']:.2f}" if r["exact_trace_accuracy"] is not None else "-"
            rg = f"{r['decision_regret_cents']:.2f}" if r["decision_regret_cents"] is not None else "-"
            lines.append(f"| `{r['track']}` | `{r['scenario']}` | **{r['status']}** | {r['correct']}/{r['total']} | {r['failed']}/{r['invalid']}/{r['missing']} | {tr} | {rg} | {ids} |")
    wx = matrix["worked_example"]
    lines.extend([
        "",
        f"## Worked Example — {wx['title']}",
        f"- Average accuracy: `{wx['headline_average_accuracy']:.0%}`, mean regret delta: `{wx['mean_regret_delta_cents']:+.2f}c`",
        f"- 2-cent per-seed guard: **`{wx['two_cent_per_seed_guard']['status']}`** (violating seeds: `{wx['two_cent_per_seed_guard']['violating_seeds']}`)",
        f"- Decision: **`{wx['promotion_decision']}`** — {wx['lesson']}",
        "",
        "## Unsupported Paths & Cost Estimate",
        "- External structured register models lacking text interface report `UNSUPPORTED` (never counted as `PASS`).",
        "- CPU suite runs in `< 1s` per fixture; live GPU cost depends on batch size & track length (unmeasured on CPU hosts).",
        "",
    ])
    return "\n".join(lines)


def run_v95_stage2(
    arm_results: Sequence[Mapping[str, Any]],
    *,
    baseline_arm_id: str | None = None,
    out_dir: str | Path | None = None,
    include_worked_example: bool = True,
) -> dict[str, Any]:
    """Stage 2: produce V95_COMPARISON_MATRIX.json, V95_OWNER_REPORT.md, and V95_HANDOFF_CONTRACT.json."""
    if not arm_results:
        raise ValueError("arm_results cannot be empty")
    base = next((a for a in arm_results if a["subject_id"] == baseline_arm_id), arm_results[0]) if baseline_arm_id else arm_results[0]
    base_reg = {int(k): float(v) for k, v in (base.get("regrets_by_seed") or {}).items()}
    base_parents = base["scores"]["parent_joint_outcomes"]

    arms_out: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []
    for arm in arm_results:
        scs = arm["scores"]["scenarios"]
        unsup_n = sum(int(r["unsupported"]) for r in scs)
        err_n = sum(int(r["invalid"]) for r in scs)
        arm_reg = {int(k): float(v) for k, v in (arm.get("regrets_by_seed") or {}).items()}
        guard = check_two_cent_per_seed_guard(base_reg, arm_reg) if (base_reg and arm_reg) else {"status": "NOT_EVALUATED", "passed": None}
        arms_out.append(
            {
                "subject_id": arm["subject_id"],
                "architecture_id": arm["architecture_id"],
                "seed": arm["seed"],
                "device": arm["device"],
                "gpu_seconds": arm["scores"].get("gpu_seconds"),
                "weakest_family": arm["scores"].get("weakest_family"),
                "two_cent_guard": guard,
                "unsupported_cases": unsup_n,
                "adapter_error_cases": err_n,
                "tracks": arm["scores"]["tracks"],
                "scenarios": scs,
                "old_skill_retention": arm["scores"].get("old_skill_retention", {}),
            }
        )
        if arm["subject_id"] != base["subject_id"]:
            cmp = compare_clustered_arms(
                base_parents,
                arm["scores"]["parent_joint_outcomes"],
                n_independent_seeds=len(arm_reg) or 1,
            )
            comparisons.append({"baseline": base["subject_id"], "candidate": arm["subject_id"], **cmp})

    matrix = {
        "schema": "gauntlet-v95-comparison-matrix-v1",
        "benchmark_version": V95_BENCHMARK_VERSION,
        "protocol_version": V95_PROTOCOL_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "no_cross_task_average": True,
        "baseline_arm_id": base["subject_id"],
        "arms": arms_out,
        "clustered_comparisons": comparisons,
        "worked_example": build_worked_average_vs_guard_example() if include_worked_example else None,
    }
    handoff = {
        "schema": "gauntlet-v95-handoff-contract-v1",
        "benchmark_version": V95_BENCHMARK_VERSION,
        "protocol_version": V95_PROTOCOL_VERSION,
        "canonical_branch": "gauntlet",
        "sealed_access_rule": "sealed_confirm excluded by default (include_sealed=False); never exposed to tuning.",
        "unsupported_paths": [
            "Structured-only executors without text heads report UNSUPPORTED on text tracks (never PASS).",
            "Native XLA/TPU latency/HBM unmeasured on CPU mirrors.",
        ],
        "cost_estimate": {
            "cpu_fixture_suite_seconds": "< 1.0",
            "gpu_live_seconds": "GPU_RUNTIME_UNMEASURED_ON_CPU_HOST",
        },
        "custom_panel_hook_note": "Use V95SubjectAdapter + ExpectedCaseManifest directly for external domain panels; Stage 1 built-in hook remains deferred in v4.",
    }
    report_md = _render_owner_report_md(matrix)

    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        (od / "V95_COMPARISON_MATRIX.json").write_text(serialize_json(matrix), encoding="utf-8")
        (od / "V95_OWNER_REPORT.md").write_text(report_md, encoding="utf-8")
        (od / "V95_HANDOFF_CONTRACT.json").write_text(serialize_json(handoff), encoding="utf-8")

    return {"matrix": matrix, "owner_report_md": report_md, "handoff_contract": handoff}
