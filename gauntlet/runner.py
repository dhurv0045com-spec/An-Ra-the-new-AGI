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
    ExecutionPlan,
    RunManifest,
    TestResult,
    TestStatus,
    TestTier,
    canonical_sha256,
    serialize_json,
)
from gauntlet.diagnostics import diagnose_run
from gauntlet.planner import build_execution_plan
from gauntlet.protocols.custody import PROFILE_CONFIGS, PROTOCOL_VERSION
from gauntlet.protocols.panels import build_panel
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
        }
    )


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
    requested_tests: Sequence[str] | None = None,
    cache_dir: Path | str | None = None,
    resume: bool = False,
    run_id: str | None = None,
    include_challenge_panel: bool = False,
) -> dict[str, Any]:
    """Execute a Gauntlet plan with budget enforcement, isolation, caching, and full evidence custody."""
    reg = registry or build_default_registry()
    if plan is None:
        plan = build_execution_plan(
            adapter.manifest,
            budget,
            reg,
            requested_tests=requested_tests,
            panel_id=panel_id,
        )

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    effective_run_id = run_id or f"{adapter.manifest.subject_id}-{plan.plan_id[:10]}"

    prof_cfg = PROFILE_CONFIGS.get(budget.profile, PROFILE_CONFIGS["standard"])
    panels = {
        plan.panel_id: build_panel(plan.panel_id, parents_per_family=int(prof_cfg["parents_per_family"]))
    }
    if include_challenge_panel or budget.profile == "deep":
        panels["challenge_probe_v1"] = build_panel("challenge_probe_v1", parents_per_family=1)

    ctx = EvaluatedContext(adapter, panels, batch_size=16, max_examples=budget.max_examples)
    cache_root = Path(cache_dir) if cache_dir is not None else None
    if cache_root is not None:
        cache_root.mkdir(parents=True, exist_ok=True)

    # Load partial results if resuming
    partial_path = out_root / ".partial_results.json"
    prior_by_id: dict[str, TestResult] = {}
    if resume and partial_path.is_file():
        for raw in json.loads(partial_path.read_text(encoding="utf-8")):
            prior_by_id[raw["test_id"]] = TestResult(
                test_id=raw["test_id"],
                version=raw["version"],
                category=raw["category"],
                tier=TestTier(raw["tier"]),
                status=TestStatus(raw["status"]),
                primary_metric_name=raw["primary_metric_name"],
                primary_value=raw["primary_value"],
                unit=raw["unit"],
                direction=raw["direction"],
                score_0_100=raw.get("score_0_100"),
                numerator=raw.get("numerator"),
                denominator=raw.get("denominator"),
                panel_denominator=raw.get("panel_denominator"),
                uncertainty=raw.get("uncertainty", {}),
                submetrics=raw.get("submetrics", {}),
                evidence_count=raw.get("evidence_count", 0),
                evidence_digest=raw.get("evidence_digest"),
                elapsed_ms=raw.get("elapsed_ms", 0.0),
                resources=raw.get("resources", {}),
                failure_reason=raw.get("failure_reason"),
                diagnostics_hints=tuple(raw.get("diagnostics_hints", ())),
                next_tests=tuple(raw.get("next_tests", ())),
                from_cache=True,
                is_fixture=bool(raw.get("is_fixture", False)),
                metadata=raw.get("metadata", {}),
            )

    t_start = time.perf_counter()
    results: list[TestResult] = []
    hard_integrity_failed = False
    subj_digest = adapter.manifest.digest()

    for tid in plan.selected_tests:
        contract = reg.get(tid)
        if tid in prior_by_id:
            res = prior_by_id[tid]
            results.append(res)
            if tid in ("I01", "I02", "I03", "I04") and res.status in (TestStatus.FAIL, TestStatus.ERROR):
                hard_integrity_failed = True
            continue

        elapsed_total = time.perf_counter() - t_start
        if elapsed_total >= budget.max_wall_seconds or ctx.counters["examples_evaluated"] > budget.max_examples:
            results.append(
                TestResult(
                    test_id=contract.test_id,
                    version=contract.version,
                    category=contract.category,
                    tier=contract.tier,
                    status=TestStatus.NOT_RUN_BUDGET,
                    primary_metric_name=contract.primary_metric,
                    primary_value=None,
                    unit=contract.metric_unit,
                    direction=contract.direction,
                    failure_reason=f"Budget exhausted (wall={elapsed_total:.2f}s >= {budget.max_wall_seconds:.2f}s)",
                    is_fixture=adapter.manifest.is_fixture,
                )
            )
            continue

        # Propagate hard integrity block onto learned cognition/integration evaluation
        if hard_integrity_failed and contract.category in ("cognition", "integration"):
            results.append(
                TestResult(
                    test_id=contract.test_id,
                    version=contract.version,
                    category=contract.category,
                    tier=contract.tier,
                    status=TestStatus.INVALID_INSTRUMENT,
                    primary_metric_name=contract.primary_metric,
                    primary_value=None,
                    unit=contract.metric_unit,
                    direction=contract.direction,
                    failure_reason="Blocked by hard integrity gate failure (I01-I04)",
                    is_fixture=adapter.manifest.is_fixture,
                )
            )
            continue

        # Check content-addressed cache
        ckey = _cache_key(
            subject_digest=subj_digest,
            test_id=contract.test_id,
            test_version=contract.version,
            panel_digest=plan.panel_digest,
            profile=budget.profile,
            max_tier=budget.max_tier.value,
        )
        cpath = (cache_root / f"{ckey}.json") if cache_root is not None else None
        if cpath is not None and cpath.is_file():
            cached = json.loads(cpath.read_text(encoding="utf-8"))
            res = TestResult(
                test_id=cached["test_id"],
                version=cached["version"],
                category=cached["category"],
                tier=TestTier(cached["tier"]),
                status=TestStatus(cached["status"]),
                primary_metric_name=cached["primary_metric_name"],
                primary_value=cached["primary_value"],
                unit=cached["unit"],
                direction=cached["direction"],
                score_0_100=cached.get("score_0_100"),
                numerator=cached.get("numerator"),
                denominator=cached.get("denominator"),
                panel_denominator=cached.get("panel_denominator"),
                uncertainty=cached.get("uncertainty", {}),
                submetrics=cached.get("submetrics", {}),
                evidence_count=cached.get("evidence_count", 0),
                evidence_digest=cached.get("evidence_digest"),
                elapsed_ms=cached.get("elapsed_ms", 0.0),
                resources=cached.get("resources", {}),
                failure_reason=cached.get("failure_reason"),
                diagnostics_hints=tuple(cached.get("diagnostics_hints", ())),
                next_tests=tuple(cached.get("next_tests", ())),
                from_cache=True,
                is_fixture=bool(cached.get("is_fixture", False)),
                metadata=cached.get("metadata", {}),
            )
            ctx.counters["cache_hits"] += 1
            results.append(res)
            if tid in ("I01", "I02", "I03", "I04") and res.status in (TestStatus.FAIL, TestStatus.ERROR):
                hard_integrity_failed = True
            continue

        t0 = time.perf_counter()
        try:
            res = contract.runner_fn(ctx, contract, budget)
            el_ms = (time.perf_counter() - t0) * 1000.0
            res = replace(res, elapsed_ms=el_ms)
        except Exception as exc:  # noqa: BLE001
            el_ms = (time.perf_counter() - t0) * 1000.0
            res = TestResult(
                test_id=contract.test_id,
                version=contract.version,
                category=contract.category,
                tier=contract.tier,
                status=TestStatus.ERROR,
                primary_metric_name=contract.primary_metric,
                primary_value=None,
                unit=contract.metric_unit,
                direction=contract.direction,
                elapsed_ms=el_ms,
                failure_reason=f"{type(exc).__name__}: {exc}",
                metadata={"traceback": traceback.format_exc(limit=8)},
                is_fixture=adapter.manifest.is_fixture,
            )

        results.append(res)
        ctx.test_results[tid] = res
        if tid in ("I01", "I02", "I03", "I04") and res.status in (TestStatus.FAIL, TestStatus.ERROR):
            hard_integrity_failed = True
        if cpath is not None and res.status != TestStatus.ERROR:
            _atomic_write_text(cpath, serialize_json(res))
        _atomic_write_text(partial_path, serialize_json([r.to_dict() for r in results]))

    wall_s = time.perf_counter() - t_start
    post_sha = adapter.weight_sha256()
    weights_mutated = (
        ctx.pre_weight_sha256 is not None and post_sha is not None and ctx.pre_weight_sha256 != post_sha
    )

    scorecard = build_scorecard(plan, results, ctx.all_evidence)
    diagnostics = diagnose_run(
        run_id=effective_run_id,
        results=results,
        scorecard=scorecard,
        evidence=ctx.all_evidence,
    )

    cur_rss, peak_rss, rss_src = measure_process_memory_bytes()
    resource_usage = {
        "schema": "gauntlet-resource-usage-v1",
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
        schema="gauntlet-run-manifest-v1",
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
                "schema": "gauntlet-scores-v1",
                "run_id": effective_run_id,
                "scorecard": scorecard.to_dict(),
                "results": [r.to_dict() for r in results],
            }
        ),
    )
    ev_lines = "".join(serialize_json(ev, indent=None) for ev in ctx.all_evidence)
    _atomic_write_text(out_root / "EVIDENCE.jsonl", ev_lines)
    _atomic_write_text(out_root / "DIAGNOSTICS.json", serialize_json(diagnostics))
    _atomic_write_text(out_root / "RESOURCE_USAGE.json", serialize_json(resource_usage))
    _atomic_write_text(
        out_root / "REPORT.md",
        _render_report_md(manifest, scorecard, diagnostics, results, resource_usage),
    )
    if partial_path.is_file():
        partial_path.unlink(missing_ok=True)

    return {
        "run_id": effective_run_id,
        "out_dir": str(out_root),
        "manifest": manifest,
        "plan": plan,
        "results": results,
        "scorecard": scorecard,
        "diagnostics": diagnostics,
        "resource_usage": resource_usage,
    }
