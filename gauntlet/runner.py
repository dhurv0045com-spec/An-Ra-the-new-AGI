"""Gauntlet execution engine: budget enforcement, error isolation, caching, and artifact custody."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import tempfile
import time
import traceback
from typing import Any, Mapping, Sequence

import torch

from anra_v5.planthir.resources import measure_process_memory_bytes

from gauntlet.adapters.base import EvaluatedContext, SubjectAdapter
from gauntlet.contracts import (
    GAUNTLET_VERSION,
    SCORER_VERSION,
    BudgetSpec,
    EvidenceRecord,
    ExecutionPlan,
    QualificationVerdict,
    RunManifest,
    TestResult,
    TestStatus,
    TestTier,
    canonical_sha256,
    serialize_json,
)
from gauntlet.diagnostics import diagnose_run
from gauntlet.planner import build_execution_plan
from gauntlet.protocols.custody import PROFILE_CONFIGS, PROTOCOL_VERSION, SealedPanelCustody
from gauntlet.protocols.panels import PanelManifest, build_panel
from gauntlet.registry import TestRegistry, build_default_registry
from gauntlet.scoring import build_scorecard


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _cache_key(
    *,
    subject_digest: str,
    test_id: str,
    test_version: str,
    panel_digest: str,
    profile: str,
    max_tier: str,
    max_examples: int,
    max_updates: int,
    batch_size: int,
    include_challenge_panel: bool,
) -> str:
    return canonical_sha256(
        {
            "gauntlet_version": GAUNTLET_VERSION,
            "scorer_version": SCORER_VERSION,
            "protocol_version": PROTOCOL_VERSION,
            "subject_digest": subject_digest,
            "test_id": test_id,
            "test_version": test_version,
            "panel_digest": panel_digest,
            "profile": profile,
            "max_tier": max_tier,
            "max_examples": int(max_examples),
            "max_updates": int(max_updates),
            "batch_size": int(batch_size),
            "include_challenge_panel": bool(include_challenge_panel),
        }
    )


def _deserialize_result(raw: Mapping[str, Any]) -> TestResult:
    return TestResult(
        test_id=str(raw["test_id"]),
        version=str(raw["version"]),
        category=str(raw["category"]),
        tier=TestTier(raw["tier"]),
        status=TestStatus(raw["status"]),
        primary_metric_name=str(raw["primary_metric_name"]),
        primary_value=raw.get("primary_value"),
        unit=str(raw["unit"]),
        direction=str(raw["direction"]),
        score_0_100=raw.get("score_0_100"),
        numerator=raw.get("numerator"),
        denominator=raw.get("denominator"),
        panel_denominator=raw.get("panel_denominator"),
        uncertainty=dict(raw.get("uncertainty", {})),
        submetrics=dict(raw.get("submetrics", {})),
        evidence_count=int(raw.get("evidence_count", 0)),
        evidence_digest=raw.get("evidence_digest"),
        elapsed_ms=float(raw.get("elapsed_ms", 0.0)),
        resources=dict(raw.get("resources", {})),
        failure_reason=raw.get("failure_reason"),
        diagnostics_hints=tuple(raw.get("diagnostics_hints", ())),
        next_tests=tuple(raw.get("next_tests", ())),
        from_cache=True,
        is_fixture=bool(raw.get("is_fixture", False)),
        metadata=dict(raw.get("metadata", {})),
    )


def _deserialize_evidence(raw: Mapping[str, Any]) -> EvidenceRecord:
    return EvidenceRecord(
        case_id=str(raw["case_id"]),
        parent_id=str(raw["parent_id"]),
        family=str(raw["family"]),
        view_id=str(raw["view_id"]),
        renderer=str(raw["renderer"]),
        is_edited=bool(raw["is_edited"]),
        edit_relevance=str(raw["edit_relevance"]),
        ladder_level=str(raw["ladder_level"]),
        prompt_sha256=str(raw["prompt_sha256"]),
        raw_prediction=str(raw["raw_prediction"]),
        parsed_op=raw.get("parsed_op"),
        parsed_payload=str(raw.get("parsed_payload", "")),
        expected_op=str(raw["expected_op"]),
        expected_payload=str(raw["expected_payload"]),
        action_correct=bool(raw["action_correct"]),
        payload_correct=bool(raw["payload_correct"]),
        exact_correct=bool(raw["exact_correct"]),
        supported_terminal=bool(raw["supported_terminal"]),
        terminated_by_eos=bool(raw["terminated_by_eos"]),
        confidence=raw.get("confidence"),
        cost=float(raw.get("cost", 0.0)),
        value_kind=str(raw.get("value_kind", "exact")),
        metadata=dict(raw.get("metadata", {})),
    )


def _merge_evidence(target: list[EvidenceRecord], incoming: Sequence[EvidenceRecord]) -> None:
    seen = {e.case_id for e in target}
    for ev in incoming:
        if ev.case_id not in seen:
            target.append(ev)
            seen.add(ev.case_id)


def _render_report_md(
    manifest: RunManifest,
    scorecard: Any,
    diagnostics: Mapping[str, Any],
    results: Sequence[TestResult],
    resource_usage: Mapping[str, Any],
) -> str:
    lines: list[str] = []
    lines.append(f"# GAUNTLET Evaluation Report — `{manifest.run_id}`")
    lines.append("")
    lines.append(f"- **Gauntlet Version:** `{manifest.gauntlet_version}` | **Scorer:** `{manifest.scorer_version}`")
    lines.append(f"- **Subject:** `{manifest.subject.subject_id}` (`{manifest.subject.subject_kind}`, adapter `{manifest.subject.adapter_id}`)")
    if manifest.subject.is_fixture:
        lines.append("- **Fixture Notice:** `is_fixture=True` — verifies measurement instrument, not trained model competence.")
    lines.append(
        f"- **Profile / Panel:** `{scorecard.profile}` (rankable=`{scorecard.rankable}`) on `{scorecard.panel_id}` (`{scorecard.panel_digest[:12]}`)"
    )
    lines.append(
        f"- **Integrity Gate:** `{'PASS' if scorecard.integrity_gate_passed else 'FAIL'}`"
        + (f" (failures: `{list(scorecard.integrity_failures)}`)" if scorecard.integrity_failures else "")
    )
    lines.append(
        f"- **Checkpoint Non-Mutation:** `pre={str(manifest.pre_checkpoint_sha256)[:12]}`, "
        f"`post={str(manifest.post_checkpoint_sha256)[:12]}`, `mutated={manifest.weights_mutated}`"
    )
    lines.append(
        f"- **Coverage:** executed `{scorecard.coverage['executed_count']}` / planned `{scorecard.coverage['planned_count']}` "
        f"(excluded `{scorecard.coverage['excluded_count']}`, budget-skipped `{scorecard.coverage['not_run_budget_count']}`)"
    )
    if scorecard.published_overall_score is not None:
        lines.append(f"- **Cognition Family-Balanced Macro Score (L1–L5 anchor):** `{scorecard.published_overall_score:.2f}%`")
    else:
        lines.append("- **Cognition Macro Score:** `null` (not applicable, non-rankable, or insufficient cognition coverage)")

    lines.append("")
    lines.append("## Caveats & Provenance Limits")
    if scorecard.caveats:
        for c in scorecard.caveats:
            lines.append(f"- {c}")
    else:
        lines.append("- None.")

    lines.append("")
    lines.append("## Diagnostics & Next Discriminating Tests")
    for f in diagnostics.get("findings", ()):
        lines.append(f"- **[{f['severity'].upper()} | {f['epistemic_status']}] {f['finding_id']}**: {f['symptom']}")
        lines.append(f"  - Evidence: `{f['evidence_ids']}` | Remedy: {f['suggested_remedy']}")
        if f.get("discriminating_next_tests"):
            nxt = f["discriminating_next_tests"][0]
            lines.append(f"  - Next Test (priority={nxt['priority']}): `{nxt['test_id']}` — {nxt['reason']}")
    if not diagnostics.get("findings"):
        lines.append("- No defects or unexplained low-capability warnings triggered.")

    lines.append("")
    lines.append("## Per-Test Results")
    lines.append("| ID | Category | Tier | Status | Metric | Value | 0-100 | Num/Denom | Elapsed (ms) |")
    lines.append("|---|---|---|---|---|---:|---:|---:|---:|")
    for r in results:
        val_s = f"{r.primary_value:.4g}" if r.primary_value is not None else "—"
        sc_s = f"{r.score_0_100:.2f}" if r.score_0_100 is not None else "—"
        nd_s = f"{r.numerator}/{r.denominator}" if r.denominator is not None else "—"
        lines.append(
            f"| `{r.test_id}` | {r.category} | {r.tier.value} | `{r.status.value}` | `{r.primary_metric_name}` | {val_s} | {sc_s} | {nd_s} | {r.elapsed_ms:.1f} |"
        )

    lines.append("")
    lines.append("## Resource Usage")
    lines.append(
        f"- Wall time: `{resource_usage.get('wall_seconds', 0.0):.3f}s` | "
        f"Peak RSS: `{resource_usage.get('peak_rss_mb', 0.0):.1f} MB` | "
        f"Inference tokens: `{resource_usage.get('inference_tokens', 0)}` | "
        f"Examples: `{resource_usage.get('examples_evaluated', 0)}` | "
        f"Backward passes: `{resource_usage.get('backward_passes', 0)}` | "
        f"Updates: `{resource_usage.get('updates_performed', 0)}`"
    )
    return "\n".join(lines) + "\n"


def execute_gauntlet_run(
    adapter: SubjectAdapter,
    *,
    budget: BudgetSpec,
    out_dir: Path | str,
    registry: TestRegistry | None = None,
    plan: ExecutionPlan | None = None,
    panel_id: str = "public_anchor_v1",
    external_panel: PanelManifest | None = None,
    requested_tests: Sequence[str] | None = None,
    cache_dir: Path | str | None = None,
    resume: bool = False,
    run_id: str | None = None,
    include_challenge_panel: bool = False,
    custody_dir: Path | str | None = None,
    custody: SealedPanelCustody | None = None,
    cohort_id: str | None = None,
    completed_job_ids: Sequence[str] = (),
    allow_repeated_access: bool = False,
) -> dict[str, Any]:
    """Execute a Gauntlet plan with budget enforcement, custody, caching, and full evidence custody."""
    reg = registry or build_default_registry()
    if plan is None:
        plan = build_execution_plan(
            adapter.manifest,
            budget,
            reg,
            requested_tests=requested_tests,
            panel_id=external_panel.panel_id if external_panel is not None else panel_id,
            external_panel=external_panel,
        )

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    effective_run_id = run_id or f"{adapter.manifest.subject_id}-{plan.plan_id[:10]}"

    prof_cfg = PROFILE_CONFIGS.get(budget.profile, PROFILE_CONFIGS["standard"])
    primary_panel = (
        external_panel
        if external_panel is not None
        else build_panel(plan.panel_id, parents_per_family=int(prof_cfg["parents_per_family"]))
    )
    panels = {primary_panel.panel_id: primary_panel}
    if include_challenge_panel or budget.profile == "deep":
        panels["challenge_probe_v1"] = build_panel("challenge_probe_v1", parents_per_family=1)

    # P0-2: Enforce SealedPanelCustody whenever panel.sealed is True
    active_custody = custody or (SealedPanelCustody(custody_dir) if custody_dir is not None else None)
    if primary_panel.sealed:
        eff_cohort = cohort_id or effective_run_id
        if active_custody is None:
            custody_res = {"status": "PENDING_CONFIRMATION", "allowed": False, "reason": "Sealed panel requested without custody/custody_dir"}
        else:
            custody_res = active_custody.request_access(
                accessor_id=adapter.manifest.subject_id,
                cohort_id=eff_cohort,
                completed_job_ids=completed_job_ids,
                allow_repeated_access=allow_repeated_access,
            )
        if not custody_res.get("allowed", False):
            st_enum = (
                TestStatus.SEALED_REPEATED_ACCESS
                if custody_res.get("status") == "SEALED_REPEATED_ACCESS"
                else TestStatus.PENDING_CONFIRMATION
            )
            blocked_res = [
                reg.get(tid).make_result(
                    status=st_enum,
                    primary_value=None,
                    failure_reason=str(custody_res.get("reason", st_enum.value)),
                    is_fixture=adapter.manifest.is_fixture,
                )
                for tid in plan.selected_tests
            ]
            scorecard = build_scorecard(plan, blocked_res, [])
            diagnostics = diagnose_run(run_id=effective_run_id, results=blocked_res, scorecard=scorecard, evidence=[])
            manifest = RunManifest(
                schema="gauntlet-run-manifest-v2",
                run_id=effective_run_id,
                gauntlet_version=GAUNTLET_VERSION,
                scorer_version=SCORER_VERSION,
                created_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                subject=adapter.manifest,
                plan=plan,
                environment={"platform": platform.platform(), "python": platform.python_version(), "torch": torch.__version__, "cuda_available": torch.cuda.is_available()},
                pre_checkpoint_sha256=adapter.weight_sha256(),
                post_checkpoint_sha256=adapter.weight_sha256(),
                weights_mutated=False,
                artifacts={"manifest": "RUN_MANIFEST.json", "scores": "SCORES.json", "evidence": "EVIDENCE.jsonl", "diagnostics": "DIAGNOSTICS.json", "resources": "RESOURCE_USAGE.json", "report": "REPORT.md"},
            )
            resource_usage = {"schema": "gauntlet-resource-usage-v2", "run_id": effective_run_id, "wall_seconds": 0.0, "custody": custody_res, "budget": budget.to_dict()}
            verdict = QualificationVerdict(
                verdict=st_enum.value,
                subject_id=adapter.manifest.subject_id,
                subject_kind=adapter.manifest.subject_kind,
                profile=budget.profile,
                integrity_gate_passed=False,
                blocking_failures=(st_enum.value,),
                rating_profiles=scorecard.rating_profiles,
                findings=tuple(diagnostics.get("findings", ())),
                verified=False,
                manifest_sha256=canonical_sha256(manifest.to_dict()),
            )
            _atomic_write_text(out_root / "RUN_MANIFEST.json", serialize_json(manifest))
            _atomic_write_text(out_root / "SCORES.json", serialize_json({"schema": "gauntlet-scores-v2", "run_id": effective_run_id, "scorecard": scorecard.to_dict(), "results": [r.to_dict() for r in blocked_res]}))
            _atomic_write_text(out_root / "EVIDENCE.jsonl", "")
            _atomic_write_text(out_root / "DIAGNOSTICS.json", serialize_json(diagnostics))
            _atomic_write_text(out_root / "RESOURCE_USAGE.json", serialize_json(resource_usage))
            _atomic_write_text(out_root / "REPORT.md", _render_report_md(manifest, scorecard, diagnostics, blocked_res, resource_usage))
            return {
                "run_id": effective_run_id,
                "out_dir": str(out_root),
                "manifest": manifest,
                "plan": plan,
                "results": blocked_res,
                "scorecard": scorecard,
                "diagnostics": diagnostics,
                "resource_usage": resource_usage,
                "verdict": verdict,
                "custody": custody_res,
            }

    ctx = EvaluatedContext(
        adapter,
        panels,
        primary_panel_id=primary_panel.panel_id,
        batch_size=budget.batch_size,
        max_examples=budget.max_examples,
    )
    cache_root = Path(cache_dir) if cache_dir is not None else None
    if cache_root is not None:
        cache_root.mkdir(parents=True, exist_ok=True)

    # Load partial results AND restored evidence if resuming (P0-3)
    partial_path = out_root / ".partial_results.json"
    prior_by_id: dict[str, tuple[TestResult, list[EvidenceRecord]]] = {}
    if resume and partial_path.is_file():
        loaded_partial = json.loads(partial_path.read_text(encoding="utf-8"))
        for entry in loaded_partial:
            if isinstance(entry, Mapping) and "result" in entry:
                res_obj = _deserialize_result(entry["result"])
                evs = [_deserialize_evidence(e) for e in entry.get("evidence", ())]
            else:
                res_obj = _deserialize_result(entry)
                evs = []
            prior_by_id[res_obj.test_id] = (res_obj, evs)

    prior_threads = torch.get_num_threads()
    if budget.max_cpu_threads > 0:
        try:
            torch.set_num_threads(int(budget.max_cpu_threads))
        except Exception:
            pass

    t_start = time.perf_counter()
    results: list[TestResult] = []
    partial_payload: list[dict[str, Any]] = []
    hard_integrity_failed = False
    subj_digest = adapter.manifest.digest()
    challenge_panel_loaded = "challenge_probe_v1" in panels

    try:
        for tid in plan.selected_tests:
            contract = reg.get(tid)
            if tid in prior_by_id:
                res, evs = prior_by_id[tid]
                _merge_evidence(ctx.all_evidence, evs)
                results.append(res)
                ctx.test_results[tid] = res
                partial_payload.append({"result": res.to_dict(), "evidence": [e.to_dict() for e in evs]})
                if tid in ("I01", "I02", "I03", "I04") and res.status in (TestStatus.FAIL, TestStatus.ERROR):
                    hard_integrity_failed = True
                continue

            # P1-2: Enforce BudgetSpec wall, example, inference-token, backward-pass & update limits
            elapsed_total = time.perf_counter() - t_start
            budget_reason: str | None = None
            if elapsed_total >= budget.max_wall_seconds:
                budget_reason = f"Wall budget exhausted ({elapsed_total:.2f}s >= {budget.max_wall_seconds:.2f}s)"
            elif ctx.counters["examples_evaluated"] > budget.max_examples:
                budget_reason = f"Example budget exhausted ({ctx.counters['examples_evaluated']} > {budget.max_examples})"
            elif budget.max_inference_tokens > 0 and ctx.counters["inference_tokens"] >= budget.max_inference_tokens and contract.category in ("cognition", "integration", "efficiency"):
                budget_reason = f"Inference token budget exhausted ({ctx.counters['inference_tokens']} >= {budget.max_inference_tokens})"
            elif budget.max_backward_passes > 0 and ctx.counters["backward_passes"] >= budget.max_backward_passes and "can_backward" in contract.required_capabilities:
                budget_reason = f"Backward pass budget exhausted ({ctx.counters['backward_passes']} >= {budget.max_backward_passes})"
            elif contract.tier == TestTier.T3 and (
                budget.max_updates <= 0 or ctx.counters["updates_performed"] >= budget.max_updates * 3
            ):
                budget_reason = (
                    f"T3 update budget exhausted ({ctx.counters['updates_performed']} updates, cap={budget.max_updates}/probe)"
                )

            if budget_reason is not None:
                res = contract.make_result(
                    status=TestStatus.NOT_RUN_BUDGET,
                    primary_value=None,
                    failure_reason=budget_reason,
                    is_fixture=adapter.manifest.is_fixture,
                )
                results.append(res)
                partial_payload.append({"result": res.to_dict(), "evidence": []})
                continue

            # Propagate hard integrity block onto learned cognition/integration evaluation
            if hard_integrity_failed and contract.category in ("cognition", "integration"):
                res = contract.make_result(
                    status=TestStatus.INVALID_INSTRUMENT,
                    primary_value=None,
                    failure_reason="Blocked by hard integrity gate failure (I01-I04)",
                    is_fixture=adapter.manifest.is_fixture,
                )
                results.append(res)
                partial_payload.append({"result": res.to_dict(), "evidence": []})
                continue

            # Check content-addressed cache (P0-3: includes full budget scope + restores EvidenceRecords)
            ckey = _cache_key(
                subject_digest=subj_digest,
                test_id=contract.test_id,
                test_version=contract.version,
                panel_digest=plan.panel_digest,
                profile=budget.profile,
                max_tier=budget.max_tier.value,
                max_examples=budget.max_examples,
                max_updates=budget.max_updates,
                batch_size=budget.batch_size,
                include_challenge_panel=challenge_panel_loaded,
            )
            cpath = (cache_root / f"{ckey}.json") if cache_root is not None else None
            if cpath is not None and cpath.is_file():
                cached_doc = json.loads(cpath.read_text(encoding="utf-8"))
                if isinstance(cached_doc, Mapping) and "result" in cached_doc:
                    res = _deserialize_result(cached_doc["result"])
                    cached_evs = [_deserialize_evidence(e) for e in cached_doc.get("evidence", ())]
                else:
                    res = _deserialize_result(cached_doc)
                    cached_evs = []
                _merge_evidence(ctx.all_evidence, cached_evs)
                ctx.counters["cache_hits"] += 1
                results.append(res)
                ctx.test_results[tid] = res
                partial_payload.append({"result": res.to_dict(), "evidence": [e.to_dict() for e in cached_evs]})
                if tid in ("I01", "I02", "I03", "I04") and res.status in (TestStatus.FAIL, TestStatus.ERROR):
                    hard_integrity_failed = True
                continue

            ev_before = len(ctx.all_evidence)
            ch_before = len(ctx.challenge_evidence)
            t0 = time.perf_counter()
            try:
                res = contract.runner_fn(ctx, contract, budget)
                el_ms = (time.perf_counter() - t0) * 1000.0
                if (el_ms / 1000.0) > budget.per_test_timeout_seconds and res.status == TestStatus.OBSERVED:
                    meta = dict(res.metadata)
                    meta["exceeded_per_test_timeout_s"] = round(el_ms / 1000.0, 3)
                    res = replace(res, elapsed_ms=el_ms, metadata=meta)
                else:
                    res = replace(res, elapsed_ms=el_ms)
            except Exception as exc:  # noqa: BLE001
                el_ms = (time.perf_counter() - t0) * 1000.0
                res = contract.make_result(
                    status=TestStatus.ERROR,
                    primary_value=None,
                    failure_reason=f"{type(exc).__name__}: {exc}",
                    metadata={"traceback": traceback.format_exc(limit=8)},
                    is_fixture=adapter.manifest.is_fixture,
                )
                res = replace(res, elapsed_ms=el_ms)

            new_evs = ctx.all_evidence[ev_before:] + ctx.challenge_evidence[ch_before:]
            results.append(res)
            ctx.test_results[tid] = res
            if tid in ("I01", "I02", "I03", "I04") and res.status in (TestStatus.FAIL, TestStatus.ERROR):
                hard_integrity_failed = True
            shard_doc = {"result": res.to_dict(), "evidence": [e.to_dict() for e in new_evs]}
            if cpath is not None and res.status != TestStatus.ERROR:
                _atomic_write_text(cpath, serialize_json(shard_doc))
            partial_payload.append(shard_doc)
            _atomic_write_text(partial_path, serialize_json(partial_payload))
    finally:
        try:
            torch.set_num_threads(prior_threads)
        except Exception:
            pass

    wall_s = time.perf_counter() - t_start
    post_sha = adapter.weight_sha256()
    weights_mutated = (
        ctx.pre_weight_sha256 is not None and post_sha is not None and ctx.pre_weight_sha256 != post_sha
    )

    combined_evidence = list(ctx.all_evidence)
    _merge_evidence(combined_evidence, ctx.challenge_evidence)

    scorecard = build_scorecard(plan, results, combined_evidence)
    diagnostics = diagnose_run(
        run_id=effective_run_id,
        results=results,
        scorecard=scorecard,
        evidence=combined_evidence,
    )

    cur_rss, peak_rss, rss_src = measure_process_memory_bytes()
    resource_usage = {
        "schema": "gauntlet-resource-usage-v2",
        "run_id": effective_run_id,
        "wall_seconds": wall_s,
        "current_rss_mb": cur_rss / (1024.0 * 1024.0),
        "peak_rss_mb": peak_rss / (1024.0 * 1024.0),
        "rss_source": rss_src,
        "inference_tokens": ctx.counters["inference_tokens"],
        "examples_evaluated": ctx.counters["examples_evaluated"],
        "backward_passes": ctx.counters["backward_passes"],
        "updates_performed": ctx.counters["updates_performed"],
        "cache_hits": ctx.counters["cache_hits"],
        "budget": budget.to_dict(),
    }

    manifest = RunManifest(
        schema="gauntlet-run-manifest-v2",
        run_id=effective_run_id,
        gauntlet_version=GAUNTLET_VERSION,
        scorer_version=SCORER_VERSION,
        created_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        subject=adapter.manifest,
        plan=plan,
        environment={
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
        },
        pre_checkpoint_sha256=ctx.pre_weight_sha256,
        post_checkpoint_sha256=post_sha,
        weights_mutated=weights_mutated,
        artifacts={
            "manifest": "RUN_MANIFEST.json",
            "scores": "SCORES.json",
            "evidence": "EVIDENCE.jsonl",
            "diagnostics": "DIAGNOSTICS.json",
            "resources": "RESOURCE_USAGE.json",
            "report": "REPORT.md",
        },
    )

    _atomic_write_text(out_root / "RUN_MANIFEST.json", serialize_json(manifest))
    _atomic_write_text(
        out_root / "SCORES.json",
        serialize_json(
            {
                "schema": "gauntlet-scores-v2",
                "run_id": effective_run_id,
                "scorecard": scorecard.to_dict(),
                "results": [r.to_dict() for r in results],
            }
        ),
    )
    ev_lines = "".join(serialize_json(ev, indent=None) for ev in combined_evidence)
    _atomic_write_text(out_root / "EVIDENCE.jsonl", ev_lines)
    _atomic_write_text(out_root / "DIAGNOSTICS.json", serialize_json(diagnostics))
    _atomic_write_text(out_root / "RESOURCE_USAGE.json", serialize_json(resource_usage))
    _atomic_write_text(
        out_root / "REPORT.md",
        _render_report_md(manifest, scorecard, diagnostics, results, resource_usage),
    )
    if partial_path.is_file():
        partial_path.unlink(missing_ok=True)

    blocking_failures = tuple(
        f"{r.test_id}:{r.status.value}"
        for r in results
        if r.status in (TestStatus.FAIL, TestStatus.ERROR, TestStatus.INVALID_INSTRUMENT)
    )
    verdict_str = (
        "INVALID_INSTRUMENT"
        if not scorecard.integrity_gate_passed
        else ("REJECTED" if blocking_failures or weights_mutated else "QUALIFIED")
    )
    verdict = QualificationVerdict(
        verdict=verdict_str,
        subject_id=adapter.manifest.subject_id,
        subject_kind=adapter.manifest.subject_kind,
        profile=budget.profile,
        integrity_gate_passed=scorecard.integrity_gate_passed,
        blocking_failures=blocking_failures,
        rating_profiles=scorecard.rating_profiles,
        findings=tuple(diagnostics.get("findings", ())),
        verified=True,
        manifest_sha256=canonical_sha256(manifest.to_dict()),
    )

    if primary_panel.sealed and active_custody is not None:
        from gauntlet.scoring.rescore import verify_run

        vr = verify_run(out_root, external_panel=primary_panel, write_receipt=True)
        ev_sha = canonical_sha256(ev_lines)
        active_custody.record_execution(
            cohort_id=cohort_id or effective_run_id,
            completed_job_ids=completed_job_ids,
            evidence_sha256=ev_sha,
            evaluated_checkpoints={adapter.manifest.subject_id: str(post_sha or adapter.manifest.digest())},
            cold_rescore_verified=vr.verified,
            panel_id=primary_panel.panel_id,
        )

    return {
        "run_id": effective_run_id,
        "out_dir": str(out_root),
        "manifest": manifest,
        "plan": plan,
        "results": results,
        "scorecard": scorecard,
        "diagnostics": diagnostics,
        "resource_usage": resource_usage,
        "verdict": verdict,
    }
