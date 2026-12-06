"""Multi-axis Scorecard builder and cross-run statistical comparison engine."""

from __future__ import annotations

from collections import defaultdict
import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from gauntlet.contracts import (
    GAUNTLET_VERSION,
    SCORECARD_VERSION,
    SCORER_VERSION,
    ComparisonReport,
    EvidenceRecord,
    ExecutionPlan,
    Scorecard,
    TestResult,
    TestStatus,
)
from gauntlet.protocols.custody import check_run_comparability

from .stats import cluster_bootstrap_ci, cohens_h, exact_mcnemar_test, holm_bonferroni_adjust, wilson_ci


def build_scorecard(
    plan: ExecutionPlan,
    results: Sequence[TestResult],
    evidence: Sequence[EvidenceRecord],
) -> Scorecard:
    """Aggregate test results into a multi-axis Scorecard without collapsing orthogonal dimensions."""
    by_cat: dict[str, list[TestResult]] = defaultdict(list)
    for r in results:
        by_cat[r.category].append(r)

    # Integrity gate: any FAIL / ERROR / INVALID_INSTRUMENT on I01..I04 invalidates dependent learned scores
    hard_integrity = {"I01", "I02", "I03", "I04"}
    integrity_failures = tuple(
        r.test_id
        for r in results
        if r.test_id in hard_integrity and r.status in (TestStatus.FAIL, TestStatus.ERROR, TestStatus.INVALID_INSTRUMENT)
    )
    integrity_ok = len(integrity_failures) == 0

    axes: dict[str, dict[str, Any]] = {}
    for cat in ("integrity", "data", "architecture", "algorithm", "cognition", "integration", "efficiency"):
        rows = by_cat.get(cat, [])
        if not rows:
            axes[cat] = {"executed": 0, "status": "NOT_RUN", "summary": None}
            continue
        passed = sum(1 for r in rows if r.status == TestStatus.PASS)
        failed = sum(1 for r in rows if r.status == TestStatus.FAIL)
        errored = sum(1 for r in rows if r.status == TestStatus.ERROR)
        scored_vals = [r.score_0_100 for r in rows if r.score_0_100 is not None and r.status in (TestStatus.PASS, TestStatus.FAIL, TestStatus.OBSERVED)]
        mean_score = (sum(scored_vals) / len(scored_vals)) if scored_vals else None
        axes[cat] = {
            "executed": len(rows),
            "passed": passed,
            "failed": failed,
            "errored": errored,
            "mean_score_0_100": mean_score,
            "tests": {
                r.test_id: {
                    "status": r.status.value,
                    "primary_metric": r.primary_metric_name,
                    "value": r.primary_value,
                    "unit": r.unit,
                    "score_0_100": r.score_0_100,
                    "numerator": r.numerator,
                    "denominator": r.denominator,
                }
                for r in rows
            },
        }

    # Family vector and L0-L5 ladder over evidence
    by_fam: dict[str, list[EvidenceRecord]] = defaultdict(list)
    by_ladder: dict[str, list[EvidenceRecord]] = defaultdict(list)
    for ev in evidence:
        by_fam[ev.family].append(ev)
        by_ladder[ev.ladder_level].append(ev)

    family_vector: dict[str, dict[str, Any]] = {}
    for fam in sorted(by_fam):
        frows = by_fam[fam]
        ok = sum(1 for x in frows if x.exact_correct)
        act_ok = sum(1 for x in frows if x.action_correct)
        family_vector[fam] = {
            "n": len(frows),
            "exact_correct": ok,
            "exact_rate": ok / len(frows),
            "action_rate": act_ok / len(frows),
            "wilson_95ci": wilson_ci(ok, len(frows)),
        }

    ladder_profile: dict[str, dict[str, Any]] = {}
    exp = plan.subject.training_exposure
    ladder_profile["L0"] = (
        {"status": "VERIFIED_EXPOSURE", "exposed_count": exp.get("exposed_count", 0)}
        if (exp and exp.get("verified"))
        else {"status": "UNVERIFIED_EXPOSURE"}
    )
    for lvl in ("L1", "L2", "L3", "L4", "L5"):
        lrows = by_ladder.get(lvl, [])
        if lrows:
            ok = sum(1 for x in lrows if x.exact_correct)
            ladder_profile[lvl] = {"n": len(lrows), "exact_correct": ok, "exact_rate": ok / len(lrows)}

    # Strongest / weakest capabilities among numeric-scored tests
    ranked_caps = [
        {"test_id": r.test_id, "category": r.category, "score_0_100": float(r.score_0_100), "value": r.primary_value}
        for r in results
        if r.score_0_100 is not None and r.category in ("cognition", "architecture", "data", "algorithm")
    ]
    ranked_caps.sort(key=lambda x: (-x["score_0_100"], x["test_id"]))
    strongest = tuple(ranked_caps[:3])
    weakest = tuple(sorted(ranked_caps, key=lambda x: (x["score_0_100"], x["test_id"]))[:3])

    caveats: list[str] = []
    if not plan.budget.rankable:
        caveats.append(f"Profile {plan.budget.profile!r} is non-rankable (quick triage only).")
    if not integrity_ok:
        caveats.append(f"Hard integrity failure on {list(integrity_failures)}: dependent learned metrics invalidated.")
    if plan.subject.is_fixture:
        caveats.append("Subject is marked is_fixture=True: scores verify the instrument, not trained AGI research.")
    if plan.subject.unknown_reasons:
        caveats.append(f"Unknown provenance fields: {sorted(plan.subject.unknown_reasons)}")
    not_run = [r.test_id for r in results if r.status in (TestStatus.NOT_RUN_BUDGET, TestStatus.NOT_RUN_TIER_CAP, TestStatus.NOT_RUN_UNSUPPORTED, TestStatus.BLOCKED_MISSING_ARTIFACT)]
    if not_run:
        caveats.append(f"Skipped/blocked tests: {not_run}")

    # Optional overall cognition macro score ONLY on rankable profile with valid integrity & >= 6 family rates
    cog_fam_rates = [v["exact_rate"] for v in family_vector.values()]
    published_overall = None
    if plan.budget.rankable and integrity_ok and len(cog_fam_rates) >= 6:
        published_overall = 100.0 * sum(cog_fam_rates) / len(cog_fam_rates)

    coverage = {
        "planned_count": len(plan.selected_tests),
        "executed_count": len(results),
        "excluded_count": len(plan.excluded_tests),
        "passed_count": sum(1 for r in results if r.status == TestStatus.PASS),
        "failed_count": sum(1 for r in results if r.status == TestStatus.FAIL),
        "error_count": sum(1 for r in results if r.status == TestStatus.ERROR),
        "not_run_budget_count": sum(1 for r in results if r.status == TestStatus.NOT_RUN_BUDGET),
    }

    return Scorecard(
        schema=f"gauntlet-scorecard-{SCORECARD_VERSION}",
        gauntlet_version=GAUNTLET_VERSION,
        scorer_version=SCORER_VERSION,
        profile=plan.budget.profile,
        rankable=plan.budget.rankable,
        panel_id=plan.panel_id,
        panel_digest=plan.panel_digest,
        integrity_gate_passed=integrity_ok,
        integrity_failures=integrity_failures,
        coverage=coverage,
        axes=axes,
        family_vector=family_vector,
        ladder_profile=ladder_profile,
        strongest_capabilities=strongest,
        weakest_capabilities=weakest,
        caveats=tuple(caveats),
        published_overall_score=published_overall,
    )


def _load_run_bundle(run_dir: Path | str) -> dict[str, Any]:
    root = Path(run_dir)
    manifest = json.loads((root / "RUN_MANIFEST.json").read_text(encoding="utf-8"))
    scores = json.loads((root / "SCORES.json").read_text(encoding="utf-8"))
    ev_path = root / "EVIDENCE.jsonl"
    evidence: list[dict[str, Any]] = []
    if ev_path.is_file():
        for line in ev_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                evidence.append(json.loads(line))
    return {"dir": str(root), "manifest": manifest, "scores": scores, "evidence": evidence}


def compare_runs(
    run_dirs: Sequence[Path | str],
    *,
    require_compatible: bool = True,
) -> ComparisonReport:
    """Compare two or more Gauntlet runs using paired McNemar, cluster bootstrap CI, & Holm-Bonferroni."""
    if len(run_dirs) < 2:
        raise ValueError("compare_runs requires at least 2 run directories")
    bundles = [_load_run_bundle(d) for d in run_dirs]
    manifests = [b["manifest"] for b in bundles]
    compat, reasons, fp = check_run_comparability(manifests)

    base = bundles[0]
    base_id = str(base["manifest"]["run_id"])
    cand_ids = tuple(str(b["manifest"]["run_id"]) for b in bundles[1:])

    # Also verify shared test denominators match across compared runs
    base_tests = {r["test_id"]: r for r in base["scores"].get("results", ())}
    denom_reasons = list(reasons)
    for b in bundles[1:]:
        rid = str(b["manifest"]["run_id"])
        cand_tests = {r["test_id"]: r for r in b["scores"].get("results", ())}
        for tid, br in base_tests.items():
            cr = cand_tests.get(tid)
            if (
                cr is not None
                and br.get("panel_denominator") is not None
                and cr.get("panel_denominator") is not None
                and br.get("panel_denominator") != cr.get("panel_denominator")
            ):
                denom_reasons.append(
                    f"{rid}: test {tid} denominator {cr.get('panel_denominator')} != {br.get('panel_denominator')}"
                )
    compat = len(denom_reasons) == 0

    if require_compatible and not compat:
        return ComparisonReport(
            schema="gauntlet-comparison-v1",
            compatible=False,
            incompatibility_reasons=tuple(denom_reasons),
            baseline_run_id=base_id,
            candidate_run_ids=cand_ids,
            protocol_fingerprint=fp,
            paired_tests={},
            per_test_deltas=[],
            caveats=("Comparison blocked under require_compatible=True due to instrument/denominator mismatch.",),
        )

    # Build paired case-level comparison against baseline
    base_ev = {r["case_id"]: r for r in base["evidence"]}
    paired_tests: dict[str, Any] = {}
    for b in bundles[1:]:
        cid_run = str(b["manifest"]["run_id"])
        cand_ev = {r["case_id"]: r for r in b["evidence"]}
        shared_ids = sorted(set(base_ev) & set(cand_ev))
        if shared_ids:
            b_vec = [bool(base_ev[k]["exact_correct"]) for k in shared_ids]
            c_vec = [bool(cand_ev[k]["exact_correct"]) for k in shared_ids]
            mcnemar = exact_mcnemar_test(b_vec, c_vec)
            # Parent-cluster paired deltas
            by_parent_b: dict[str, list[bool]] = defaultdict(list)
            by_parent_c: dict[str, list[bool]] = defaultdict(list)
            for k in shared_ids:
                pid = str(base_ev[k]["parent_id"])
                by_parent_b[pid].append(bool(base_ev[k]["exact_correct"]))
                by_parent_c[pid].append(bool(cand_ev[k]["exact_correct"]))
            parent_deltas = [
                (sum(by_parent_c[p]) / len(by_parent_c[p])) - (sum(by_parent_b[p]) / len(by_parent_b[p]))
                for p in sorted(by_parent_b)
            ]
            p_boot = cluster_bootstrap_ci(parent_deltas, n_resamples=300, seed=2026)
            p0 = sum(b_vec) / len(b_vec)
            p1 = sum(c_vec) / len(c_vec)
            paired_tests[cid_run] = {
                "shared_cases": len(shared_ids),
                "baseline_exact_rate": p0,
                "candidate_exact_rate": p1,
                "delta_rate": p1 - p0,
                "cohens_h": cohens_h(p1, p0),
                "mcnemar": mcnemar,
                "parent_cluster_delta_95ci": p_boot,
            }
        else:
            paired_tests[cid_run] = {"shared_cases": 0, "note": "No case-level evidence rows to pair."}

    # Per-test table with Holm-Bonferroni adjustment across candidates
    per_test_deltas: list[dict[str, Any]] = []
    for tid in sorted(base_tests):
        br = base_tests[tid]
        row: dict[str, Any] = {
            "test_id": tid,
            "category": br.get("category"),
            "baseline_status": br.get("status"),
            "baseline_value": br.get("primary_value"),
            "unit": br.get("unit"),
            "candidates": {},
        }
        for b in bundles[1:]:
            rid = str(b["manifest"]["run_id"])
            cr = {r["test_id"]: r for r in b["scores"].get("results", ())}.get(tid)
            if cr is not None:
                bv = br.get("primary_value")
                cv = cr.get("primary_value")
                delta = (float(cv) - float(bv)) if (bv is not None and cv is not None) else None
                row["candidates"][rid] = {
                    "status": cr.get("status"),
                    "value": cv,
                    "delta": delta,
                }
        per_test_deltas.append(row)

    # Apply Holm-Bonferroni across paired candidate p-values
    pvals = {rid: float(info["mcnemar"]["p_value"]) for rid, info in paired_tests.items() if "mcnemar" in info}
    if pvals:
        adj = holm_bonferroni_adjust(pvals)
        adj_p = adj.get("adjusted_p_values", {})
        adj_rej = adj.get("rejected", {})
        for rid in pvals:
            paired_tests[rid]["holm_bonferroni"] = {
                "adjusted_p_value": adj_p.get(rid),
                "rejected": adj_rej.get(rid),
            }

    caveats = []
    if not compat:
        caveats.append(f"Runs are NOT strictly comparable: {denom_reasons}")
    if any(b["manifest"]["subject"].get("is_fixture") for b in bundles):
        caveats.append("Includes disposable fixture subjects.")

    return ComparisonReport(
        schema="gauntlet-comparison-v1",
        compatible=compat,
        incompatibility_reasons=tuple(denom_reasons),
        baseline_run_id=base_id,
        candidate_run_ids=cand_ids,
        protocol_fingerprint=fp,
        paired_tests=paired_tests,
        per_test_deltas=per_test_deltas,
        caveats=tuple(caveats),
    )


def export_comparison_csv(report: ComparisonReport, path: Path | str) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["test_id", "category", "unit", "baseline_status", "baseline_value"]
    for cid in report.candidate_run_ids:
        fieldnames.extend([f"{cid}_status", f"{cid}_value", f"{cid}_delta"])
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in report.per_test_deltas:
            flat = {
                "test_id": row["test_id"],
                "category": row["category"],
                "unit": row["unit"],
                "baseline_status": row["baseline_status"],
                "baseline_value": row["baseline_value"],
            }
            for cid in report.candidate_run_ids:
                cinfo = row["candidates"].get(cid, {})
                flat[f"{cid}_status"] = cinfo.get("status")
                flat[f"{cid}_value"] = cinfo.get("value")
                flat[f"{cid}_delta"] = cinfo.get("delta")
            writer.writerow(flat)
    return out
