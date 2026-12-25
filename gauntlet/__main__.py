"""Command-line interface for GAUNTLET (`python -m gauntlet ...`)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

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
from gauntlet.contracts import serialize_json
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
        return X7ModelAdapter(
            build_gauntlet_model(arch, scale, seed=7), architecture_id=arch, is_fixture=True
        )
    if kind == "archive":
        if not getattr(args, "archive", None):
            raise SystemExit("--archive <dir> is required for --subject archive")
        from gauntlet.adapters import ArchiveReceiptAdapter

        return ArchiveReceiptAdapter(args.archive)
    raise SystemExit(
        f"Cannot resolve subject {kind!r}; provide --manifest, --checkpoint, --policy, or supported kind"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="gauntlet", description="GAUNTLET Universal AN-RA Evaluation Instrument"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_disc = sub.add_parser(
        "discover", help="Discover local checkpoints, archives, modules & built-in subjects"
    )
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
    p_plan.add_argument("--archive", default=None)
    p_plan.add_argument("--scale", default="tiny")
    p_plan.add_argument("--panel", default="public_anchor_v1")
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
    p_run.add_argument(
        "--completed-jobs", default="", help="Comma-separated completed job IDs for sealed confirmation"
    )
    p_run.add_argument("--allow-repeated-access", action="store_true", default=False)
    p_run.add_argument("--batch-size", type=int, default=16)
    p_run.add_argument(
        "--strict", action="store_true", help="Exit 2 for incomplete or rejected executions"
    )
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

    p_ver = sub.add_parser(
        "verify", help="Independently cold-rescore and verify a Gauntlet run directory"
    )
    p_ver.add_argument("--run", required=True)
    p_ver.add_argument("--digest", help="Expected bundle SHA-256 kept separately from the run")
    p_ver.add_argument("--strict", action="store_true", default=False)
    p_ver.add_argument("--write-receipt", action="store_true", default=False)

    p_x8 = sub.add_parser(
        "audit-x8", help="Audit X8 69-job receipts, exposure parity, leakage & optional checkpoints"
    )
    p_x8.add_argument("--archive", required=True)
    p_x8.add_argument("--checkpoints-zip", default=None)
    p_x8.add_argument("--out", default=None)

    check = sub.add_parser(
        "selfcheck", help="Verify the public oracle, shortcut controls and stale evidence injection"
    )
    check.add_argument("--out", help="Optional JSON report path")

    p_ext = sub.add_parser(
        "extract",
        help="Run GAUNTLET v3 Knowledge Extraction across X9A, V9, V9.1 or directory archives (zero training)",
    )
    p_ext.add_argument("--archives", nargs="+", required=True, help="Archive .zip files or checkpoint directories")
    p_ext.add_argument("--out", required=True, help="Output directory for 13 JSON deliverables and Markdown reports")
    p_ext.add_argument("--mode", default="full", help="full | inventory | qualify | screen | benchmark | deep_diagnostics | historical_compare | report | resume")
    p_ext.add_argument("--max-eval-models", type=int, default=16, help="Max non-duplicate checkpoints to hydrate on local compute (0 = all)")
    p_ext.add_argument("--pairs-per-stake", type=int, default=6)
    p_ext.add_argument("--cache-dir", default=".gauntlet_cache/v3_extract")
    p_ext.add_argument("--no-resume", action="store_true", default=False)
    p_ext.add_argument("--time-budget", type=float, default=300.0)
    p_ext.add_argument("--atlas-path", default=None)

    p_inv = sub.add_parser(
        "inventory",
        help="Inspect checkpoint archives, verify canonical parameter SHA-256 hashes, and detect duplicates",
    )
    p_inv.add_argument("--archives", nargs="+", required=True)
    p_inv.add_argument("--out", default=None)
    p_inv.add_argument("--include-slot-states", action="store_true", default=False)

    p_atl = sub.add_parser("atlas", help="Inspect or summarize an incremental ModelResearchAtlas JSON")
    p_atl.add_argument("--atlas-path", required=True)
    p_atl.add_argument("--summary", action="store_true", default=True)

    p_cal4 = sub.add_parser("calibrate-v4", help="Run full 28/28 GAUNTLET v4 self-calibration (PASS / FAIL / ADAPTER_ERROR)")
    p_cal4.add_argument("--out", default=None, help="Optional output JSON report path")

    p_cal_ivil = sub.add_parser("calibrate-ivil", help="Run full 28/28 GAUNTLET IVIL first-principles self-calibration")
    p_cal_ivil.add_argument("--out", default=None, help="Optional output JSON report path")

    p_ivil = sub.add_parser("ivil", help="List or run GAUNTLET IVIL first-principles Algorithm & Architecture probes")
    p_ivil.add_argument("--list-probes", action="store_true", default=False)
    p_ivil.add_argument("--subjects", nargs="*", default=[], help="xavier12 xavier_c_plus xavier_iron briareus_v4 briareus_transformer_control")
    p_ivil.add_argument("--hexcore-root", default=None)
    p_ivil.add_argument("--elendril-root", default=None)
    p_ivil.add_argument("--cpp-build-dir", default=None)
    p_ivil.add_argument("--iron-build-dir", default=None)
    p_ivil.add_argument("--device", default="auto")
    p_ivil.add_argument("--scale", default="tiny")
    p_ivil.add_argument("--no-cross-runtime", action="store_true", default=False)
    p_ivil.add_argument("--batch-sizes", default="1,8,64,512,4096", help="Comma-separated batch sizes for cross-runtime latency matrix")
    p_ivil.add_argument("--out", default=None)

    p_eb = sub.add_parser("eval-bundle", help="Evaluate any universal checkpoint bundle/zip governed by EVALUATION_HANDOFF_MANIFEST.json")
    p_eb.add_argument("bundle", help="Path to bundle directory, manifest JSON, or .zip archive")
    p_eb.add_argument("--out", required=True, help="Output directory for GAUNTLET_GPU_SCORECARD.md/.json")
    p_eb.add_argument("--device", default="auto", help="auto | cuda | cuda:0 | cpu")
    p_eb.add_argument("--batch-size", type=int, default=32)
    p_eb.add_argument("--leaderboard", default=None, help="Optional persistent GAUNTLET_LEADERBOARD.jsonl path")

    args = parser.parse_args(argv)
    if args.command == "selfcheck":
        from gauntlet.selfcheck import selfcheck

        summary = selfcheck()
        txt = serialize_json(summary)
        if args.out:
            Path(args.out).write_text(txt, encoding="utf-8")
        print(txt)
        return 0 if summary["passed"] else 2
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
        plan = build_execution_plan(
            subject,
            budget,
            reg,
            requested_tests=req,
            include_dependencies=True,
            panel_id=args.panel,
            diff_summary=diff_summary,
        )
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
            include_dependencies=True,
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
            "verified": res["verdict"].verified,
            "blocking_failures": res["verdict"].blocking_failures,
            "bundle_sha256": json.loads((Path(args.out) / "BUNDLE.json").read_bytes())["digest"],
            "review": json.loads((Path(args.out) / "REVIEW.json").read_bytes()),
        }
        print(serialize_json(summary))
        measured = {r.test_id for r in res["results"] if r.status.value in ("PASS", "OBSERVED")}
        missed = {k.upper() for k in req or ()} - measured
        return (
            2
            if args.strict
            and (
                summary["verdict"] != "QUALIFIED" or missed or summary["review"]["unavailable_requests"]
            )
            else 0
        )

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
        receipt = verify_run(args.run)
        if not receipt.verified:
            print(serialize_json(receipt))
            return 2
        diag = json.loads((Path(args.run) / "DIAGNOSTICS.json").read_bytes())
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
            name = "FOLLOWUP.json" if out_p.resolve() == Path(args.run).resolve() else "DIAGNOSTICS.json"
            (out_p / name).write_text(serialize_json(diag), encoding="utf-8")
        print(serialize_json(diag))
        return 0

    if args.command == "verify":
        receipt = verify_run(args.run, write_receipt=args.write_receipt, expected_digest=args.digest)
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

    if args.command == "extract":
        from gauntlet.v3.campaign import run_knowledge_extraction_campaign

        res = run_knowledge_extraction_campaign(
            args.archives,
            out_dir=args.out,
            mode=args.mode,
            max_eval_models=args.max_eval_models,
            cache_dir=args.cache_dir,
            resume=not args.no_resume,
            pairs_per_stake=args.pairs_per_stake,
            time_budget_s=args.time_budget,
            atlas_path=args.atlas_path,
        )
        print(serialize_json(res["final_status"]))
        return 0

    if args.command == "inventory":
        from gauntlet.v3.custody import inspect_checkpoint_archive, merge_inventories

        invs = [inspect_checkpoint_archive(a, include_slot_states=args.include_slot_states) for a in args.archives]
        merged = merge_inventories(invs)
        txt = serialize_json(merged)
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(txt, encoding="utf-8")
        print(txt)
        return 0

    if args.command == "atlas":
        from gauntlet.v3.atlas import ModelResearchAtlas

        atl = ModelResearchAtlas(args.atlas_path)
        st = atl.state
        summary = {
            "schema": st.get("schema"),
            "atlas_digest": st.get("atlas_digest"),
            "updated_at": st.get("updated_at"),
            "campaigns_count": len(st.get("campaigns", ())),
            "checkpoints_count": len(st.get("checkpoints", {})),
            "unique_parameter_hashes": len(st.get("unique_parameter_hashes", {})),
            "profiles_count": len(st.get("profiles", {})),
            "findings_count": len(st.get("findings", ())),
            "capability_registry_count": len(st.get("capability_registry", ())),
        }
        print(serialize_json(summary))
        return 0

    if args.command == "calibrate-v4":
        from gauntlet.v4 import run_full_self_calibration

        cal = run_full_self_calibration()
        txt = serialize_json(cal)
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(txt, encoding="utf-8")
        print(txt)
        return 0 if cal["passed"] else 2

    if args.command == "calibrate-ivil":
        from gauntlet.ivil import run_ivil_self_calibration

        cal = run_ivil_self_calibration()
        txt = serialize_json(cal)
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(txt, encoding="utf-8")
        print(txt)
        return 0 if cal["passed"] else 2

    if args.command == "ivil":
        from gauntlet.ivil import (
            IVIL_PROBE_SPECS,
            build_briareus_v4_subject,
            build_xavier12_subject,
            build_xavier_c_plus_subject,
            build_xavier_iron_subject,
            run_ivil_suite,
        )

        if args.list_probes or not args.subjects:
            print(serialize_json([spec.to_dict() for spec, _ in IVIL_PROBE_SPECS]))
            return 0
        subjs = []
        for sname in args.subjects:
            key = str(sname).strip().lower()
            if key == "xavier12":
                if not args.hexcore_root:
                    raise SystemExit("--hexcore-root is required for xavier12")
                subjs.append(build_xavier12_subject(args.hexcore_root, device=args.device))
            elif key == "xavier_c_plus":
                if not args.hexcore_root or not args.cpp_build_dir:
                    raise SystemExit("--hexcore-root and --cpp-build-dir are required for xavier_c_plus")
                subjs.append(build_xavier_c_plus_subject(args.hexcore_root, build_dir=args.cpp_build_dir))
            elif key == "xavier_iron":
                if not args.hexcore_root or not args.iron_build_dir:
                    raise SystemExit("--hexcore-root and --iron-build-dir are required for xavier_iron")
                subjs.append(build_xavier_iron_subject(args.hexcore_root, build_dir=args.iron_build_dir))
            elif key in ("briareus_v4", "briareus_transformer_control"):
                if not args.elendril_root:
                    raise SystemExit("--elendril-root is required for Briareus subjects")
                rec = "v10_briareus_v4_unified" if key == "briareus_v4" else "v10_transformer_unified"
                subjs.append(build_briareus_v4_subject(args.elendril_root, device=args.device, scale=args.scale, recipe_id=rec))
            else:
                raise SystemExit(f"Unknown IVIL subject: {sname!r}")
        b_sizes = tuple(int(x.strip()) for x in str(args.batch_sizes).split(",") if x.strip())
        rep = run_ivil_suite(
            subjs,
            out_dir=args.out,
            run_cross_runtime=not args.no_cross_runtime,
            batch_sizes=b_sizes or (1, 8, 64, 512, 4096),
        )
        disc = rep.get("agi_discovery") or {}
        bs = disc.get("shared_frontier_blind_spots") or {}
        print(
            serialize_json(
                {
                    "totals": rep["totals"],
                    "output_paths": rep.get("output_paths"),
                    "findings_count": len(rep["findings"]),
                    "agi_discovery_summary": {
                        "blind_spot_primitives": len(bs.get("primitives", ())),
                        "blind_spot_probes": len(bs.get("probes", ())),
                        "hybrid_proposals": len(disc.get("donor_hybrid_proposals", ())),
                    },
                    "cross_runtime_outputs": (rep.get("cross_runtime") or {}).get("output_paths"),
                }
            )
        )
        return 0

    if args.command == "eval-bundle":
        from gauntlet.v4 import (
            load_handoff_bundle,
            run_stage0_preflight,
            run_stage1_checkpoint,
            write_gpu_scorecard,
        )

        adp = load_handoff_bundle(args.bundle, device=args.device, batch_size=args.batch_size)
        s0 = run_stage0_preflight(adp, tester_ids=("H01", "A01", "A02"))
        s1 = run_stage1_checkpoint(adp)
        paths = write_gpu_scorecard([s0, s1], args.out, leaderboard_path=args.leaderboard)
        out_summary = {
            "model_id": adp.model_id,
            "architecture_id": adp.architecture_id,
            "device": str(adp.expected_device),
            "stage0_counts": s0["counts"],
            "stage1_counts": s1["counts"],
            "scorecard_json": str(paths["json"]),
            "scorecard_md": str(paths["md"]),
        }
        print(serialize_json(out_summary))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
