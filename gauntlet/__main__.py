"""Command-line interface for GAUNTLET (`python -m gauntlet ...`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

from gauntlet.adapters import (
    CheckpointArtifactAdapter,
    DatasetAdapter,
    ObjectiveAlgorithmAdapter,
    X7ModelAdapter,
    build_branch_subject_manifest,
    build_gauntlet_model,
    discover_local_subjects,
    get_default_objective_fn,
    load_builtin_policy,
    load_subject_from_manifest,
)
from gauntlet.contracts import TestTier, serialize_json
from gauntlet.diagnostics import diagnose_run
from gauntlet.planner import analyze_git_diff, build_execution_plan
from gauntlet.protocols import build_budget_spec, build_panel
from gauntlet.registry import build_default_registry
from gauntlet.runner import execute_gauntlet_run
from gauntlet.scoring import compare_runs, export_comparison_csv, verify_run


def _resolve_subject(args: argparse.Namespace) -> Any:
    kind = str(args.subject).strip().lower()
    if getattr(args, "manifest", None):
        return load_subject_from_manifest(args.manifest)
    if getattr(args, "policy", None):
        return load_builtin_policy(args.policy)
    if getattr(args, "checkpoint", None):
        return CheckpointArtifactAdapter(args.checkpoint)
    if kind == "data":
        panel = build_panel("public_anchor_v1", parents_per_family=2)
        rows = [
            {
                "case_id": c.case_id,
                "parent_id": c.parent_id,
                "family": c.family,
                "renderer": c.renderer,
                "is_edited": c.is_edited,
                "edit_relevance": c.edit_relevance,
                "ladder_level": c.ladder_level,
                "prompt": c.public_prompt,
                "available_actions": list(c.available_actions),
                "value_kind": c.value_kind,
                "gold_op": c.gold_op,
                "gold_payload": c.gold_payload,
                "structural_key": c.structural_key,
            }
            for c in panel.cases
        ]
        return DatasetAdapter(subject_id="public_anchor_v1", splits={"public_anchor": rows})
    if kind == "algorithm":
        fn, obj_name = get_default_objective_fn()
        return ObjectiveAlgorithmAdapter(
            subject_id=f"gauntlet:{obj_name}",
            objective_fn=fn,
            objective_name=obj_name,
        )
    if kind == "architecture":
        arch = getattr(args, "arch", None) or "Base"
        scale = getattr(args, "scale", None) or "tiny"
        return X7ModelAdapter(build_gauntlet_model(arch, scale, seed=7), architecture_id=arch, is_fixture=True)
    if kind == "archive":
        if not getattr(args, "archive", None):
            raise SystemExit("--archive <dir> is required for --subject archive")
        from gauntlet.adapters import ArchiveReceiptAdapter

        return ArchiveReceiptAdapter(args.archive)
    raise SystemExit(f"Cannot resolve subject {kind!r}; provide --manifest, --checkpoint, --policy, or supported kind")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gauntlet", description="GAUNTLET Universal AN-RA Evaluation Instrument")
    sub = parser.add_subparsers(dest="command", required=True)

    p_disc = sub.add_parser("discover", help="Discover local checkpoints, archives, modules & built-in subjects")
    p_disc.add_argument("--root", default=".")

    p_list = sub.add_parser("list", help="List registered Gauntlet tests")
    p_list.add_argument("--category", default=None)
    p_list.add_argument("--tier", default=None)
    p_list.add_argument("--subject", default=None)
    p_list.add_argument("--profile", default=None)
    p_list.add_argument("--json", action="store_true")

    p_plan = sub.add_parser("plan", help="Dry-run test selection plan for a subject or Git branch diff")
    p_plan.add_argument("--subject", required=True)
    p_plan.add_argument("--ref", default="HEAD")
    p_plan.add_argument("--base", default="HEAD~1")
    p_plan.add_argument("--root", default=".")
    p_plan.add_argument("--manifest", default=None)
    p_plan.add_argument("--checkpoint", default=None)
    p_plan.add_argument("--policy", default=None)
    p_plan.add_argument("--arch", default="Base")
    p_plan.add_argument("--profile", default="standard")
    p_plan.add_argument("--max-tier", default=None)
    p_plan.add_argument("--tests", default=None, help="Comma-separated test IDs")
    p_plan.add_argument("--out", default=None)

    p_run = sub.add_parser("run", help="Execute a Gauntlet evaluation plan")
    p_run.add_argument("--subject", required=True)
    p_run.add_argument("--manifest", default=None)
    p_run.add_argument("--checkpoint", default=None)
    p_run.add_argument("--policy", default=None)
    p_run.add_argument("--arch", default="Base")
    p_run.add_argument("--scale", default="tiny")
    p_run.add_argument("--archive", default=None)
    p_run.add_argument("--profile", default="standard")
    p_run.add_argument("--max-tier", default=None)
    p_run.add_argument("--tests", default=None)
    p_run.add_argument("--budget-seconds", type=float, default=None)
    p_run.add_argument("--cache-dir", default=None)
    p_run.add_argument("--resume", action="store_true")
    p_run.add_argument("--run-id", default=None)
    p_run.add_argument("--panel", default="public_anchor_v1")
    p_run.add_argument("--custody-dir", default=None)
    p_run.add_argument("--cohort-id", default=None)
    p_run.add_argument("--completed-jobs", default="", help="Comma-separated completed job IDs for sealed confirmation")
    p_run.add_argument("--allow-repeated-access", action="store_true", default=False)
    p_run.add_argument("--batch-size", type=int, default=16)
    p_run.add_argument("--out", required=True)

    p_cmp = sub.add_parser("compare", help="Compare two or more Gauntlet run directories")
    p_cmp.add_argument("--runs", nargs="+", required=True)
    p_cmp.add_argument("--require-compatible", action="store_true", default=False)
    p_cmp.add_argument("--out", default=None)
    p_cmp.add_argument("--csv", default=None)

    p_diag = sub.add_parser("diagnose", help="Recompute diagnostics on a Gauntlet run directory")
    p_diag.add_argument("--run", required=True)
    p_diag.add_argument("--profile", default="deep")
    p_diag.add_argument("--max-tier", default="T2")
    p_diag.add_argument("--out", default=None)

    p_ver = sub.add_parser("verify", help="Independently cold-rescore and verify a Gauntlet run directory")
    p_ver.add_argument("--run", required=True)
    p_ver.add_argument("--strict", action="store_true", default=False)
    p_ver.add_argument("--write-receipt", action="store_true", default=False)

    p_x8 = sub.add_parser("audit-x8", help="Audit X8 69-job receipts, exposure parity, leakage & optional checkpoints")
    p_x8.add_argument("--archive", required=True)
    p_x8.add_argument("--checkpoints-zip", default=None)
    p_x8.add_argument("--out", default=None)

    args = parser.parse_args(argv)
    reg = build_default_registry()

    if args.command == "discover":
        info = discover_local_subjects(args.root)
        print(serialize_json(info))
        return 0

    if args.command == "list":
        tests = reg.list_tests(
            category=args.category,
            tier=args.tier,
            subject_kind=args.subject,
            profile=args.profile,
        )
        if args.json:
            print(serialize_json([t.metadata_dict() for t in tests]))
        else:
            for t in tests:
                print(f"{t.test_id}@{t.version} [{t.tier.value} | {t.category}] {t.name}")
        return 0

    if args.command == "plan":
        budget = build_budget_spec(args.profile, max_tier=args.max_tier)
        diff_summary = None
        if args.subject == "branch":
            diff_summary = analyze_git_diff(args.root, base_ref=args.base, target_ref=args.ref)
            subject = build_branch_subject_manifest(
                branch=args.ref,
                commit=diff_summary.get("commit"),
                changed_paths=diff_summary.get("changed_paths", ()),
                inferred_kind=diff_summary.get("inferred_subject_kind", "branch"),
            )
        else:
            subject = _resolve_subject(args).manifest
        req = [x.strip() for x in args.tests.split(",") if x.strip()] if args.tests else None
        plan = build_execution_plan(subject, budget, reg, requested_tests=req, diff_summary=diff_summary)
        txt = serialize_json(plan)
        if args.out:
            Path(args.out).write_text(txt, encoding="utf-8")
        print(txt)
        return 0

    if args.command == "run":
        budget = build_budget_spec(
            args.profile,
            max_tier=args.max_tier,
            max_wall_seconds=args.budget_seconds,
            batch_size=args.batch_size,
        )
        adapter = _resolve_subject(args)
        req = [x.strip() for x in args.tests.split(",") if x.strip()] if args.tests else None
        completed = [x.strip() for x in args.completed_jobs.split(",") if x.strip()]
        res = execute_gauntlet_run(
            adapter,
            budget=budget,
            out_dir=args.out,
            registry=reg,
            panel_id=args.panel,
            requested_tests=req,
            cache_dir=args.cache_dir,
            resume=args.resume,
            run_id=args.run_id,
            custody_dir=args.custody_dir,
            cohort_id=args.cohort_id,
            completed_job_ids=completed,
            allow_repeated_access=args.allow_repeated_access,
        )
        summary = {
            "run_id": res["run_id"],
            "out_dir": res["out_dir"],
            "verdict": res["verdict"].verdict,
            "integrity_gate_passed": res["scorecard"].integrity_gate_passed,
            "coverage": res["scorecard"].coverage,
            "published_overall_score": res["scorecard"].published_overall_score,
            "finding_count": res["diagnostics"]["finding_count"],
        }
        print(serialize_json(summary))
        return 0

    if args.command == "compare":
        report = compare_runs(args.runs, require_compatible=args.require_compatible)
        txt = serialize_json(report)
        if args.out:
            out_p = Path(args.out)
            out_p.mkdir(parents=True, exist_ok=True)
            (out_p / "COMPARISON.json").write_text(txt, encoding="utf-8")
        if args.csv:
            export_comparison_csv(report, args.csv)
        print(txt)
        return 0 if (report.compatible or not args.require_compatible) else 2

    if args.command == "diagnose":
        from gauntlet.runner import _deserialize_evidence, _deserialize_result
        from gauntlet.scoring.scorecard import build_scorecard

        run_root = Path(args.run)
        manifest_raw = json.loads((run_root / "RUN_MANIFEST.json").read_text(encoding="utf-8"))
        scores_raw = json.loads((run_root / "SCORES.json").read_text(encoding="utf-8"))
        results_obj = [_deserialize_result(r) for r in scores_raw.get("results", ())]
        ev_objs = []
        ev_file = run_root / "EVIDENCE.jsonl"
        if ev_file.is_file():
            for ln in ev_file.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    ev_objs.append(_deserialize_evidence(json.loads(ln)))
        sc_raw = scores_raw.get("scorecard", {})
        from gauntlet.contracts import Scorecard

        # Reconstruct lightweight Scorecard wrapper from stored + recomputed data
        sc_obj = Scorecard(
            schema=str(sc_raw.get("schema", "gauntlet-scorecard-v2")),
            gauntlet_version=str(sc_raw.get("gauntlet_version", "2.0.0")),
            scorer_version=str(sc_raw.get("scorer_version", "gauntlet-scorer-v2.0")),
            profile=str(sc_raw.get("profile", "standard")),
            rankable=bool(sc_raw.get("rankable", True)),
            panel_id=str(sc_raw.get("panel_id", "public_anchor_v1")),
            panel_digest=str(sc_raw.get("panel_digest", "")),
            integrity_gate_passed=bool(sc_raw.get("integrity_gate_passed", True)),
            integrity_failures=tuple(sc_raw.get("integrity_failures", ())),
            coverage=dict(sc_raw.get("coverage", {})),
            axes=dict(sc_raw.get("axes", {})),
            family_vector=dict(sc_raw.get("family_vector", {})),
            ladder_profile=dict(sc_raw.get("ladder_profile", {})),
            strongest_capabilities=tuple(sc_raw.get("strongest_capabilities", ())),
            weakest_capabilities=tuple(sc_raw.get("weakest_capabilities", ())),
            caveats=tuple(sc_raw.get("caveats", ())),
            published_overall_score=sc_raw.get("published_overall_score"),
            rating_profiles=dict(sc_raw.get("rating_profiles", {})),
        )
        diag = diagnose_run(
            run_id=str(manifest_raw.get("run_id", run_root.name)),
            results=results_obj,
            scorecard=sc_obj,
            evidence=ev_objs,
        )
        followup_ids = sorted(
            {
                str(nt["test_id"])
                for f in diag.get("findings", ())
                for nt in f.get("discriminating_next_tests", ())
                if str(nt.get("test_id", "")).strip() in {t.test_id for t in reg.list_tests()}
            }
        )
        diag["recomputed"] = True
        diag["requested_followup_profile"] = args.profile
        diag["requested_followup_max_tier"] = args.max_tier
        diag["recommended_followup_test_ids"] = followup_ids
        if args.out:
            out_p = Path(args.out)
            out_p.mkdir(parents=True, exist_ok=True)
            (out_p / "DIAGNOSTICS.json").write_text(serialize_json(diag), encoding="utf-8")
        print(serialize_json(diag))
        return 0

    if args.command == "verify":
        receipt = verify_run(args.run, write_receipt=args.write_receipt)
        print(serialize_json(receipt))
        if args.strict and not receipt.verified:
            return 2
        return 0 if receipt.verified else 1

    if args.command == "audit-x8":
        from gauntlet.x8_audit import audit_x8_campaign_archive

        rep = audit_x8_campaign_archive(
            args.archive,
            checkpoints_zip=args.checkpoints_zip,
            out_dir=args.out,
        )
        print(serialize_json(rep))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
