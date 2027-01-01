"""Command-line entry point for Planthir declarative experiments, diagnostics, and verification."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Sequence

from .backend import load_backend_modules
from .archive_replay import render_owner_first_page, replay_archive
from .briefing import generate_agent_brief, resolve_capabilities
from .compiler import compile_campaign_plan
from .design_guide import design_guide
from .gauntlet_bridge import GauntletBridge
from .v91_replay import replay_v91_archive
from .obligations import ScientificObligationLedger
from .reporting import rescore_compact_analysis_archive
from .resources import estimate_production_preflight, plan_notebook_sessions
from .tpu import (
    StaticShapeBucketer,
    TPU_PREFLIGHT_SCHEMA,
    TPU_V5E_8_SPEC,
    TpuExecutionMode,
    audit_tpu_xla_hygiene,
    compute_spmd_batch_plan,
    detect_tpu_runtime,
    estimate_tpu_hbm_budget,
    plan_tpu_v5e8_sessions,
)
from .studio import inspect_campaign_status, level_info, scaffold_experiment_module
from .active_science import verify_deterministic_audit
from .archives import (
    audit_portable_archive_hygiene,
    verify_campaign_bundle_completeness,
    verify_session_archive,
)
from .compute_ledger import audit_token_starvation_and_compute_ledger

from .agent_tools import (
    LEGACY_GPU_ERROR,
    LEGACY_STUDY_CLI_ERROR,
    InspectionError,
    agent_info,
    build_cartridge_from_spec,
    explain_error_code,
    init_spec_template,
    inspect_run,
    planthir_doctor,
    planthir_spec_schema,
    run_boot_all,
    validate_spec_document,
)
from .cartridge import CartridgeRunner
from .evidence import DEFAULT_RESULT_ZIP_MAX_BYTES, resolve_published_generation, verify_result_bundle
from .instrument import (
    run_fault_injection_suite,
    run_level7_runtime_shield_suite,
    run_level8_scientific_shield_suite,
    run_level9_scientific_shield_suite,
    run_level10_scientific_shield_suite,
    run_production_hardening_shield_suite,
)
from .native_runtime import (
    NativeRuntimeSpec,
    audit_no_tracked_native_binaries,
    audit_true_parameter_count,
    verify_native_binary_custody,
)
from .registry import build_historical_atlas
from .replay import ReplayVerificationError, build_custody_receipt, independent_replay_bundle
from .validation_study import (
    run_exp_004_live_gpu_cartridge_validation,
    run_validation_study,
)


def _emit(payload: Any) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, default=str))


def _load_spec_json(spec_path: str | Path) -> Any:
    path = Path(spec_path)
    if not path.is_file():
        raise FileNotFoundError(f"spec file not found: {path}")
    return json.loads(
        path.read_text(encoding="utf-8"),
        parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"non-JSON constant {c}")),
    )


def _execute_spec(args: argparse.Namespace, *, resume_flag: bool) -> int:
    canary_override = None if getattr(args, "canary", None) is None else bool(args.canary)
    try:
        doc = _load_spec_json(args.spec)
        validation = validate_spec_document(doc, canary_override=canary_override)
        if not validation["valid"]:
            _emit(
                {
                    "status": "INVALID_SPEC",
                    "error": "INVALID_SPEC",
                    "validation": validation,
                    "hint": explain_error_code(validation["errors"][0]["code"]) if validation.get("errors") else None,
                }
            )
            return 1
        cartridge, run_kwargs = build_cartridge_from_spec(doc, canary_override=canary_override)
        if getattr(args, "device", None) is not None:
            run_kwargs["device"] = str(args.device)
        out = CartridgeRunner().run(
            cartridge,
            work_root=Path(args.work_root),
            resume=resume_flag,
            **run_kwargs,
        )
        _emit(
            {
                "status": "COMPLETE",
                "campaign_id": out["campaign_id"],
                "backend_id": cartridge.backend_id,
                "device": out["device"],
                "work_root": str(Path(args.work_root)),
                "generation_id": out["bundle_receipt"].get("generation_id"),
                "bundle_dir": out["bundle_receipt"].get("output_dir"),
                "gates_passed": out["gates"]["all_5_gates_passed"],
                "checkpoint_sha256_by_arm": {
                    aid: info["checkpoint_sha256"] for aid, info in out["arms"].items()
                },
                "ai_handoff_brief": out["ai_handoff_brief"],
            }
        )
        return 0
    except Exception as exc:
        msg = str(exc)
        code = "RESUME_REQUIRED" if "resume required" in msg.lower() else type(exc).__name__
        _emit(
            {
                "status": "FAILED",
                "error": code,
                "detail": msg,
                "work_root": str(getattr(args, "work_root", "")),
                "explanation": explain_error_code(code),
            }
        )
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m anra_v5.planthir",
        description="Planthir Universal Research Infrastructure CLI (declarative data-only JSON workflows)",
    )
    parser.add_argument(
        "--backend-module",
        dest="backend_modules",
        action="append",
        default=[],
        help="Dotted plugin module(s) exposing custom ExperimentModule / register_planthir_backends() (repeatable).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_lvl = sub.add_parser("level", help="Print Level-10 platform architecture, subsystems, backends, and quickstart CLI.")
    p_ai = sub.add_parser("agent-info", help="Print read-only contract derived from dataclasses and registered backends.")
    p_doc = sub.add_parser("doctor", help="Run fast read-only binding & installation integrity self-check (`green_signal`).")
    p_sch = sub.add_parser("schema", help="Print strict anra-planthir-spec-v1 data-only JSON schema.")

    p_stat = sub.add_parser("status", help="Inspect a campaign work directory read-only and print JSON or Markdown dashboard.")
    p_stat.add_argument("--work-root", required=True)
    p_stat.add_argument("--markdown", action="store_true", default=False)

    p_var = sub.add_parser("verify-archive", help="Verify a session ZIP archive and optional SHA-256 sidecar / v6 manifest.")
    p_var.add_argument("--archive", required=True)
    p_var.add_argument("--expected-commit", default=None)
    p_var.add_argument("--max-bytes", type=int, default=None)
    p_var.add_argument("--no-sidecar", action="store_true", default=False)
    p_var.add_argument("--no-v6-manifest", action="store_true", default=False)

    p_scaf = sub.add_parser("scaffold", help="Generate a runnable Level-8 ExperimentModule plugin package and smoke test.")
    p_scaf.add_argument("--name", required=True)
    p_scaf.add_argument("--out-dir", required=True)
    p_scaf.add_argument("--overwrite", action="store_true", default=False)
    p_scaf.add_argument("--include-verify-module", action="store_true", default=False)

    p_init = sub.add_parser("init", help="Generate a valid canary anra-planthir-spec-v1 JSON template.")
    p_init.add_argument("--backend", default="x1_rd2", help="Registered backend ID (e.g. v8, x1_rd2, x1_s20, or custom).")
    p_init.add_argument("--out", default=None, help="Optional output file path to write JSON template.")
    p_init.add_argument("--no-canary", action="store_true", help="Disable CPU canary flag in template.")

    p_val = sub.add_parser("validate", help="Fail-closed preflight validation of a data-only spec JSON.")
    p_val.add_argument("--spec", required=True)
    p_val.add_argument("--canary", dest="canary", action="store_true", default=None)
    p_val.add_argument("--no-canary", dest="canary", action="store_false")

    p_pre = sub.add_parser(
        "preflight",
        help="Estimate full total_updates VRAM/prepack bloat, generator scaling, wall-clock, and disk budgets.",
    )
    p_pre.add_argument("--spec", default=None, help="Optional anra-planthir-spec-v1 JSON spec to read schedule defaults.")
    p_pre.add_argument("--total-updates", type=int, default=None, help="Total training updates (default 1024 or spec value).")
    p_pre.add_argument("--num-jobs", type=int, default=None, help="Number of registered campaign jobs (default 1 or spec arms).")
    p_pre.add_argument("--parallel-workers", type=int, default=1, help="Parallel worker lanes (e.g. 2 for Kaggle 2xT4).")
    p_pre.add_argument("--model-params", type=int, default=0, help="Approximate parameters per worker.")
    p_pre.add_argument("--batch-size", type=int, default=None, help="Micro-batch / batch size per worker.")
    p_pre.add_argument("--seq-len", type=int, default=0, help="Maximum sequence length for activation estimation.")
    p_pre.add_argument("--hidden-dim", type=int, default=0, help="Model hidden width for activation estimation.")
    p_pre.add_argument("--num-layers", type=int, default=0, help="Model depth for activation estimation.")
    p_pre.add_argument("--precision", default=None, help="Numeric precision (fp16, amp, bf16, fp32).")
    p_pre.add_argument("--seconds-per-update", type=float, default=None, help="Measured seconds per update.")
    p_pre.add_argument("--prepack-mb", type=float, default=None, help="Prepacked payload / mask bytes per worker in MiB.")
    p_pre.add_argument("--per-job-disk-mb", type=float, default=128.0, help="Estimated disk bytes per job in MiB.")
    p_pre.add_argument("--startup-overhead-seconds", type=float, default=0.0, help="Per-wave startup overhead seconds.")
    p_pre.add_argument("--max-vram-gb", type=float, default=14.0, help="Per-worker VRAM budget in GiB (default 14.0).")
    p_pre.add_argument("--max-prepack-mb", type=float, default=1024.0, help="Per-worker prepack limit in MiB (default 1024.0).")
    p_pre.add_argument("--session-minutes", type=float, default=None, help="Session time ceiling in minutes (default 660.0).")
    p_pre.add_argument("--reserve-minutes", type=float, default=45.0, help="Session reserve minutes (default 45.0).")
    p_pre.add_argument("--max-disk-gb", type=float, default=None, help="Total disk budget in GiB (default 18.0).")
    p_pre.add_argument("--output", default=None, help="Optional file path to write JSON preflight receipt.")

    run_parsers: list[argparse.ArgumentParser] = []
    for cmd_name, help_text in (
        ("run", "Validate and execute a declarative Planthir experiment spec."),
        ("resume", "Resume an interrupted Planthir run cleanly from committed checkpoints."),
    ):
        p_run = sub.add_parser(cmd_name, help=help_text)
        p_run.add_argument("--spec", required=True)
        p_run.add_argument("--work-root", required=True)
        p_run.add_argument("--device", default=None)
        p_run.add_argument("--canary", dest="canary", action="store_true", default=None)
        p_run.add_argument("--no-canary", dest="canary", action="store_false")
        if cmd_name == "run":
            p_run.add_argument("--resume", action="store_true", default=False)
        run_parsers.append(p_run)

    p_insp = sub.add_parser("inspect-run", help="Inspect a run directory without modifying files.")
    p_insp.add_argument("--work-root", required=True)

    p_ver = sub.add_parser("verify-bundle", help="Verify exported result.zip, checkpoint_full.zip, CURRENT.json, and custody sidecars.")
    p_ver.add_argument("--bundle-dir", required=True)
    p_ver.add_argument("--expected-source-commit", default=None)
    p_ver.add_argument("--max-result-zip-bytes", type=int, default=DEFAULT_RESULT_ZIP_MAX_BYTES)
    p_ver.add_argument("--raw-evidence-dir", default=None)

    p_rep = sub.add_parser("replay-bundle", help="Extract bundle in isolation and independently replay checkpoints.")
    p_rep.add_argument("--bundle-dir", required=True)
    p_rep.add_argument("--expected-source-commit", default=None)
    p_rep.add_argument("--expected-backend", default=None)
    p_rep.add_argument("--require-reference", action="store_true", default=False)
    p_rep.add_argument("--worlds-json", default=None)
    p_rep.add_argument("--raw-evidence-dir", default=None)
    p_rep.add_argument("--device", default="cpu")
    p_rep.add_argument("--max-result-zip-bytes", type=int, default=DEFAULT_RESULT_ZIP_MAX_BYTES)
    p_rep.add_argument("--output", default=None)

    for sp in (p_lvl, p_ai, p_doc, p_sch, p_init, p_val, *run_parsers, p_rep):
        sp.add_argument(
            "--backend-module",
            dest="sub_backend_modules",
            action="append",
            default=[],
            help="Dotted plugin module(s) exposing custom ExperimentModule / register_planthir_backends() (repeatable).",
        )

    p_exp = sub.add_parser("explain-error", help="Explain a Planthir validation/runtime error code and remediation.")
    p_exp.add_argument("--code", required=True)

    sub.add_parser("calibrate", help="Run the 6-fault controlled instrument calibration suite + Level-7 shield on CPU.")
    p_shd = sub.add_parser("shield", help="Run adversarial Level-7 runtime, Level-8, Level-9, or Level-10 shield suite.")
    p_shd.add_argument("--level", type=int, choices=(7, 8, 9, 10), default=7, help="Shield suite level (7, 8, 9, or 10).")
    sub.add_parser("scientific-shield", help="Run all 10 Level-8 scientific & runtime integrity shields on CPU.")
    sub.add_parser("level9-shield", help="Run all 15 Level-9 scientific, native runtime, parity, retry, and IVIL shields on CPU.")
    sub.add_parser("level10-shield", help="Run all 20 Level-10 scientific, causal-kill, hook-preflight, precision, resume, and bundle shields on CPU.")
    sub.add_parser("production-shield", help="Run all 5 production-hardening shields (token starvation, budget lock, stale opt/SDPA, portable ZIP, dual-GPU safety).")

    p_ba = sub.add_parser("boot-all", help="Single-process preflight running doctor, brief, design, IVIL self-check, native hygiene & GAUNTLET calibrations.")
    p_ba.add_argument("--out", default=None, help="Optional directory to write BOOT_RECEIPT.json, doctor.json, and brief.md.")
    p_ba.add_argument("--focus", nargs="*", default=["core", "measurement", "delivery"])
    p_ba.add_argument("--repo-root", default=".")

    p_at = sub.add_parser("audit-tokens", help="Audit real non-pad tokens, padding waste, supervision density, 6ND FLOPs, and MFU.")
    p_at.add_argument("--params", type=int, required=True)
    p_at.add_argument("--real-tokens", type=int, required=True)
    p_at.add_argument("--padding-tokens", type=int, default=0)
    p_at.add_argument("--supervised-tokens", type=int, default=None)
    p_at.add_argument("--wall-seconds", type=float, default=None)
    p_at.add_argument("--hardware", default="t4_fp16")
    p_at.add_argument("--min-tok-per-param", type=float, default=0.5)
    p_at.add_argument("--max-padding-waste", type=float, default=0.25)

    p_azp = sub.add_parser("audit-zip-portability", help="Check a ZIP archive for Windows backslash member names, backslash manifest keys, and unsafe paths.")
    p_azp.add_argument("--archive", required=True)

    p_vda = sub.add_parser("verify-deterministic-audit", help="Run a command twice and assert byte-identical SHA-256 output.")
    p_vda.add_argument("--cmd", nargs="+", required=True)
    p_vda.add_argument("--output-file", default=None)

    p_gd = sub.add_parser("gauntlet-discover", help="Discover registered GAUNTLET testers read-only.")
    p_gd.add_argument("--category", default=None)
    p_gd.add_argument("--tier", default=None)
    p_gd.add_argument("--subject-kind", default=None)
    p_gd.add_argument("--profile", default=None)

    sub.add_parser("tpu-info", help="Inspect Kaggle TPU v5e-8 spec and live XLA runtime availability read-only.")
    p_tpup = sub.add_parser("tpu-preflight", help="Audit XLA hygiene, MXU alignment, HBM budget, SPMD batch split, and Kaggle TPU v5e-8 session budget.")
    p_tpup.add_argument("--source", dest="sources", action="append", default=[], help="Python source file(s) to audit for XLA/BF16 hygiene.")
    p_tpup.add_argument("--mode", choices=("sweep_8way", "spmd_8chip"), default="sweep_8way")
    p_tpup.add_argument("--num-jobs", type=int, default=8)
    p_tpup.add_argument("--updates", type=int, default=1000)
    p_tpup.add_argument("--params-millions", type=float, default=20.0)
    p_tpup.add_argument("--global-batch", type=int, default=64)
    p_tpup.add_argument("--per-chip-microbatch", type=int, default=None)
    p_tpup.add_argument("--seq-len", type=int, default=256)
    p_tpup.add_argument("--hidden-dim", type=int, default=512)
    p_tpup.add_argument("--n-layers", type=int, default=8)
    p_tpup.add_argument("--seconds-per-update", type=float, default=0.08)
    p_tpup.add_argument("--strict-hygiene", action="store_true", default=False)
    p_tpup.add_argument("--output", default=None)

    p_g4d = sub.add_parser("gauntlet-v4-discover", help="Discover curated GAUNTLET v4.0 live-GPU testers read-only.")
    p_g4d.add_argument("--stage", type=int, choices=(0, 1, 2), default=None)
    p_g4d.add_argument("--category", default=None)

    p_g4e = sub.add_parser("gauntlet-v4-eval-bundle", help="Evaluate a GAUNTLET v4 handoff bundle or .zip archive.")
    p_g4e.add_argument("--bundle", required=True)
    p_g4e.add_argument("--out", default=None)
    p_g4e.add_argument("--device", default="auto")
    p_g4e.add_argument("--batch-size", type=int, default=32)
    p_g4e.add_argument("--leaderboard", default=None)

    p_ivd = sub.add_parser("gauntlet-ivil-discover", help="Discover GAUNTLET IVIL v2.0 probes and AGI primitives read-only.")
    p_ivd.add_argument("--category", default=None)

    sub.add_parser("gauntlet-ivil-calibrate", help="Run GAUNTLET IVIL v2.0 self-calibration across all 28 probes.")

    p_na = sub.add_parser("native-audit", help="Audit multi-language native runtime binary hygiene, true param count, and SHA-256 custody.")
    p_na.add_argument("--path", dest="paths", action="append", default=[], help="Candidate tracked file path(s) to check for binary extensions.")
    p_na.add_argument("--declared-params", type=int, default=None, help="True native parameter count.")
    p_na.add_argument("--reported-params", type=int, default=None, help="Reported/proxy parameter count to compare against --declared-params.")
    p_na.add_argument("--binary", default=None, help="Compiled native binary path (.dll/.so/.exe) for SHA-256 custody check.")
    p_na.add_argument("--expected-sha256", default=None, help="Expected SHA-256 hex digest for --binary.")
    p_na.add_argument("--language", choices=("python", "cpp20", "rust", "c17", "cuda_nvrtc"), default="rust")
    p_na.add_argument("--subject-id", default="native_subject")

    p_cis = sub.add_parser("check-ivil-subject", help="Fast Stage-0 dry-run validator for IvilSubject hook schemas.")
    p_cis.add_argument("--subject-factory", default=None, help="Dotted factory reference 'pkg.mod:build_subject'.")
    p_cis.add_argument("--self-check", action="store_true", default=False, help="Run built-in valid+invalid hook schema self-check.")

    p_vcb = sub.add_parser("verify-campaign-bundle", help="Pre-zip completeness gate verifying synthesis, joint tables, scorecard, and obligations.")
    p_vcb.add_argument("--bundle", required=True, help="Path to campaign .zip archive or directory.")
    p_vcb.add_argument("--require-member", dest="required_members", action="append", default=[])
    p_vcb.add_argument("--require-glob", dest="required_globs", action="append", default=[])
    p_vcb.add_argument("--no-synthesis", action="store_true", default=False)
    p_vcb.add_argument("--no-obligations", action="store_true", default=False)
    p_vcb.add_argument("--no-scorecard", action="store_true", default=False)
    p_vcb.add_argument("--require-confirmation", action="store_true", default=False)

    p_ob = sub.add_parser("obligations", help="Evaluate a persistent ScientificObligationLedger JSON file read-only.")
    p_ob.add_argument("--ledger", required=True)
    p_ob.add_argument("--completed-job", dest="completed_jobs", action="append", default=[])
    p_ob.add_argument("--confirmed-job", dest="confirmed_jobs", action="append", default=[])
    p_ob.add_argument("--total-jobs", type=int, default=None)
    p_ob.add_argument("--confirmation-executed", action="store_true", default=False)

    p_pn = sub.add_parser("plan-notebooks", help="Plan single vs multi-notebook Kaggle sessions under wall-clock and disk budgets.")
    p_pn.add_argument("--num-jobs", type=int, default=12)
    p_pn.add_argument("--updates", type=int, default=1024)
    p_pn.add_argument("--seconds-per-update", type=float, default=0.5)
    p_pn.add_argument("--eval-seconds", type=float, default=60.0)
    p_pn.add_argument("--per-job-disk-mb", type=float, default=256.0)
    p_pn.add_argument("--parallel-workers", type=int, default=2)
    p_pn.add_argument("--session-minutes", type=float, default=660.0)
    p_pn.add_argument("--reserve-minutes", type=float, default=45.0)
    p_pn.add_argument("--max-disk-gb", type=float, default=18.0)

    p_atlas = sub.add_parser("historical-atlas", help="Print historical AN-RA version registry summary.")
    p_atlas.add_argument("--output-json", default=None)

    p_rescore = sub.add_parser("rescore-archive", help="Verify a compact analysis archive and rebuild RESULTS.md + METRICS.json in a fresh dir.")
    p_rescore.add_argument("--archive", required=True)
    p_rescore.add_argument("--out", required=True)

    sub.add_parser("run-validation-study", help="Deprecated CLI alias; directs callers to schema/init/validate/run.")
    sub.add_parser("run-gpu-validation", help="Legacy command rejected until interactive GPU qualification completes.")
    p_brief = sub.add_parser("brief", help="Print a compact task-specific Palantiri brief with known gaps and next commands.")
    p_brief.add_argument("--focus", nargs="*", default=[])
    p_brief.add_argument("--query", default=None)
    p_brief.add_argument("--repo-root", default=".")
    p_brief.add_argument("--json", action="store_true", default=False)

    p_v91 = sub.add_parser("replay-v91", help="Read-only V9.1 FULL archive adapter reproducing §3 metrics & exploratory slices.")
    p_v91.add_argument("archive", help="Path to ELENDRIL_V91_FULL.zip")
    p_v91.add_argument("--out", default=None)
    p_v91.add_argument("--no-verify-sha", action="store_true", default=False)

    p_ra = sub.add_parser("replay-archive", help="Universal read-only archive verifier & adapter replay (auto|v91|jsonl).")
    p_ra.add_argument("--archive", required=True)
    p_ra.add_argument("--adapter", default="auto", choices=("auto", "v91", "jsonl"))
    p_ra.add_argument("--expected-commit", default=None)
    p_ra.add_argument("--out", default=None)
    p_ra.add_argument("--markdown", action="store_true", default=False)

    p_cp = sub.add_parser("compile-plan", help="Compile a declarative palantiri-campaign-design-v1 JSON spec.")
    p_cp.add_argument("--spec", required=True)
    p_cp.add_argument("--out", default=None)

    guide = sub.add_parser("design", help="Show core research checks and optional diagnostic sections.")
    guide.add_argument("--capabilities", nargs="*", default=[], help="Alias for --focus (matches capabilities_resolution output key).")
    for command in (guide, p_pre, p_scaf):
        command.add_argument("--focus", nargs="*", default=[], help="Design sections listed by the design command")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    mods = [*getattr(args, "backend_modules", ()), *getattr(args, "sub_backend_modules", ())]
    if mods:
        loaded = load_backend_modules(mods)
        existing = [x.strip() for x in os.environ.get("PLANTHIR_BACKEND_MODULES", "").split(",") if x.strip()]
        os.environ["PLANTHIR_BACKEND_MODULES"] = ",".join(dict.fromkeys([*existing, *loaded]))

    if args.command in ("design", "preflight", "scaffold"):
        merged_focus = list(dict.fromkeys([*(args.focus or []), *(getattr(args, "capabilities", None) or [])]))
        try:
            guide = design_guide(merged_focus)
        except ValueError as exc:
            _emit({"error": str(exc)})
            return 2
        if args.command == "design":
            caps = resolve_capabilities(merged_focus)
            _emit({**guide, "capabilities_resolution": caps})
            return 0

    if args.command == "brief":
        try:
            rep = generate_agent_brief(args.repo_root, focus=args.focus, query=args.query)
            if args.json:
                _emit(rep)
            else:
                print(rep["brief_markdown"])
            return 0
        except ValueError as exc:
            _emit({"status": "INVALID_BRIEF_REQUEST", "error": str(exc)})
            return 2

    if args.command == "replay-v91":
        try:
            rep = replay_v91_archive(
                args.archive,
                verify_archive_sha=not bool(args.no_verify_sha),
                out_path=args.out,
            )
            _emit(rep)
            return 0
        except (ValueError, FileNotFoundError, ImportError) as exc:
            _emit({"replay_verified": False, "error": type(exc).__name__, "detail": str(exc)})
            return 2

    if args.command == "replay-archive":
        try:
            rep = replay_archive(
                args.archive,
                adapter=args.adapter,
                expected_source_commit=args.expected_commit,
                out_json=args.out,
            )
            if args.markdown:
                print(render_owner_first_page(rep)["markdown"])
            else:
                _emit(rep)
            return 0
        except (ValueError, FileNotFoundError, OSError) as exc:
            _emit({"replay_verified": False, "error": type(exc).__name__, "detail": str(exc)})
            return 2

    if args.command == "compile-plan":
        try:
            raw_spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
            compiled = compile_campaign_plan(raw_spec)
            if args.out:
                Path(args.out).write_text(json.dumps(compiled, indent=2), encoding="utf-8")
            _emit(compiled)
            return 0
        except (ValueError, FileNotFoundError, KeyError, json.JSONDecodeError) as exc:
            _emit({"compiled": False, "error": type(exc).__name__, "detail": str(exc)})
            return 2

    if args.command == "level":
        _emit(level_info())
        return 0

    if args.command == "status":
        rep = inspect_campaign_status(args.work_root)
        if args.markdown:
            print(rep["dashboard_markdown"])
        else:
            _emit(rep)
        return 0

    if args.command == "verify-archive":
        try:
            res = verify_session_archive(
                args.archive,
                max_bytes=args.max_bytes,
                expected_source_commit=args.expected_commit,
                require_sidecar_sha256=not bool(args.no_sidecar),
                require_v6_manifest=not bool(args.no_v6_manifest),
            )
            _emit(res)
            return 0
        except (ValueError, FileNotFoundError, OSError) as exc:
            _emit({"verified": False, "error": type(exc).__name__, "detail": str(exc)})
            return 2

    if args.command == "scaffold":
        try:
            res = scaffold_experiment_module(
                args.name,
                args.out_dir,
                focus=args.focus,
                overwrite=bool(args.overwrite),
                include_verify_module=bool(args.include_verify_module),
            )
            _emit(res)
            return 0
        except (ValueError, FileExistsError) as exc:
            _emit({"created": False, "error": type(exc).__name__, "detail": str(exc)})
            return 2

    if args.command == "agent-info":
        _emit(agent_info())
        return 0

    if args.command == "doctor":
        rep = planthir_doctor()
        _emit(rep)
        return 0 if rep["green_signal"] else 1

    if args.command == "schema":
        _emit(planthir_spec_schema())
        return 0

    if args.command == "init":
        tpl = init_spec_template(backend_id=args.backend, canary=not bool(args.no_canary))
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(tpl, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            _emit({"status": "TEMPLATE_WRITTEN", "out": str(out_path), "spec": tpl})
        else:
            _emit(tpl)
        return 0

    if args.command == "validate":
        canary_override = None if args.canary is None else bool(args.canary)
        try:
            doc = _load_spec_json(args.spec)
            report = validate_spec_document(doc, canary_override=canary_override)
            _emit(report)
            return 0 if report["valid"] else 1
        except Exception as exc:
            _emit({"valid": False, "status": "INVALID_SPEC", "errors": [{"code": type(exc).__name__, "detail": str(exc)}]})
            return 1

    if args.command == "run":
        return _execute_spec(args, resume_flag=bool(args.resume))

    if args.command == "resume":
        return _execute_spec(args, resume_flag=True)

    if args.command == "inspect-run":
        try:
            _emit(inspect_run(args.work_root))
            return 0
        except InspectionError as exc:
            _emit({"error": {"file": exc.file, "detail": exc.detail}})
            return 1

    if args.command == "verify-bundle":
        bdir = Path(args.bundle_dir)
        try:
            if (bdir / "CURRENT.json").is_file():
                ptr = resolve_published_generation(
                    bdir,
                    expected_source_commit=args.expected_source_commit,
                    max_result_zip_bytes=int(args.max_result_zip_bytes),
                    verify=True,
                )
                custody = build_custody_receipt(
                    bdir,
                    expected_source_commit=args.expected_source_commit,
                    max_result_zip_bytes=int(args.max_result_zip_bytes),
                    raw_evidence_dir=args.raw_evidence_dir,
                )
                _emit({"verified": True, "pointer": ptr, "custody": custody})
            else:
                res = verify_result_bundle(
                    bdir,
                    expected_source_commit=args.expected_source_commit,
                    max_result_zip_bytes=int(args.max_result_zip_bytes),
                )
                _emit(res)
            return 0
        except Exception as exc:
            _emit({"verified": False, "error": type(exc).__name__, "detail": str(exc)})
            return 1

    if args.command == "replay-bundle":
        try:
            loaded_worlds = (
                json.loads(Path(args.worlds_json).read_text(encoding="utf-8"))
                if args.worlds_json
                else None
            )
            receipt = independent_replay_bundle(
                args.bundle_dir,
                expected_source_commit=args.expected_source_commit,
                worlds=loaded_worlds,
                raw_evidence_dir=args.raw_evidence_dir,
                device=str(args.device),
                max_result_zip_bytes=int(args.max_result_zip_bytes),
                output_path=args.output,
                independent_environment=True,
                expected_backend_id=args.expected_backend,
                require_reference=bool(args.require_reference),
                use_archived_reference=bool(loaded_worlds is not None),
            )
            _emit(receipt)
            return 0 if receipt["verified"] else 1
        except ReplayVerificationError as exc:
            msg = str(exc)
            rec_status = str(exc.receipt.get("status", ""))
            if "INSUFFICIENT_REPLAY_EVIDENCE" in msg or rec_status == "INSUFFICIENT_REPLAY_EVIDENCE":
                err_payload: dict[str, Any] = {
                    "verified": False,
                    "status": "INSUFFICIENT_REPLAY_EVIDENCE",
                    "error": type(exc).__name__,
                    "detail": msg,
                    "defects": exc.defects,
                    "supported_recovery_path": exc.receipt.get(
                        "supported_recovery_path",
                        "Re-export bundle with current Planthir (embedding REPLAY_COHORT.json) "
                        "or supply --worlds-json / explicit reference_predictions.",
                    ),
                }
            else:
                err_payload = {
                    "verified": False,
                    "status": rec_status or "REPLAY_FAILED",
                    "error": type(exc).__name__,
                    "detail": msg,
                    "defects": exc.defects,
                    "mismatch_reasons": exc.mismatch_reasons,
                    "mismatch_counts_by_reason": exc.mismatch_counts_by_reason,
                    "total_mismatch_count": len(exc.mismatches),
                    "mismatches": exc.mismatches[:10],
                    "triage_hints": exc.triage_hints,
                    "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
                }
            _emit(err_payload)
            if exc.mismatch_reasons:
                first_m = exc.mismatches[0] if exc.mismatches else {}
                hint = exc.triage_hints[0] if exc.triage_hints else ""
                print(
                    f"[replay-bundle] ORIGINAL_PREDICTION_MISMATCH reasons={exc.mismatch_reasons} "
                    f"first_world={first_m.get('world_id')!r} first_reason={first_m.get('reason')!r} "
                    f"PYTHONHASHSEED={os.environ.get('PYTHONHASHSEED')!r} hint={hint}",
                    file=sys.stderr,
                )
            return 1
        except Exception as exc:
            msg = str(exc)
            if "INSUFFICIENT_REPLAY_EVIDENCE" in msg:
                _emit(
                    {
                        "verified": False,
                        "status": "INSUFFICIENT_REPLAY_EVIDENCE",
                        "error": type(exc).__name__,
                        "detail": msg,
                        "supported_recovery_path": (
                            "Re-export bundle with current Planthir (embedding REPLAY_COHORT.json) "
                            "or supply --worlds-json / explicit reference_predictions."
                        ),
                    }
                )
            else:
                _emit({"verified": False, "status": "REPLAY_FAILED", "error": type(exc).__name__, "detail": msg})
            return 1

    if args.command == "preflight":
        try:
            spec_doc = _load_spec_json(args.spec) if args.spec else {}
            ctrl = spec_doc.get("control_arm") if isinstance(spec_doc.get("control_arm"), dict) else {}
            trts = spec_doc.get("treatment_arms") if isinstance(spec_doc.get("treatment_arms"), list) else []
            ctrl_rec = ctrl.get("recipe") if isinstance(ctrl.get("recipe"), dict) else {}
            exe = spec_doc.get("execution") if isinstance(spec_doc.get("execution"), dict) else {}

            tot_u = int(args.total_updates) if args.total_updates is not None else int(ctrl_rec.get("total_updates", 1024))
            n_jobs = int(args.num_jobs) if args.num_jobs is not None else (1 + len(trts) if ctrl else 1)
            bs = int(args.batch_size) if args.batch_size is not None else int(ctrl_rec.get("batch_size", 1))
            prec = str(args.precision) if args.precision is not None else str(ctrl_rec.get("precision", "fp16"))
            max_vram_gb = (
                float(args.max_vram_gb)
                if args.max_vram_gb is not None
                else (
                    float(exe["max_cuda_allocated_bytes"]) / float(1024**3)
                    if exe.get("max_cuda_allocated_bytes") is not None
                    else 14.0
                )
            )
            sess_min = (
                float(args.session_minutes)
                if args.session_minutes is not None
                else (
                    float(exe["max_wall_seconds"]) / 60.0
                    if exe.get("max_wall_seconds") is not None
                    else 660.0
                )
            )
            max_disk_gb = (
                float(args.max_disk_gb)
                if args.max_disk_gb is not None
                else (
                    float(exe["max_total_disk_bytes"]) / float(1024**3)
                    if exe.get("max_total_disk_bytes") is not None
                    else 18.0
                )
            )
            prepack_bytes = int(round(float(args.prepack_mb) * 1024.0 * 1024.0)) if args.prepack_mb is not None else None
            report = estimate_production_preflight(
                total_updates=tot_u,
                num_jobs=n_jobs,
                parallel_workers=int(args.parallel_workers),
                model_params=int(args.model_params),
                batch_size=bs,
                seq_len=int(args.seq_len),
                hidden_dim=int(args.hidden_dim),
                num_layers=int(args.num_layers),
                precision=prec,
                seconds_per_update=args.seconds_per_update,
                prepack_bytes_per_worker=prepack_bytes,
                per_job_disk_bytes=int(round(float(args.per_job_disk_mb) * 1024.0 * 1024.0)),
                startup_overhead_seconds_per_job=float(args.startup_overhead_seconds),
                max_vram_bytes_per_worker=int(round(max_vram_gb * float(1024**3))),
                max_prepack_bytes_per_worker=int(round(float(args.max_prepack_mb) * 1024.0 * 1024.0)),
                max_session_minutes=sess_min,
                reserve_minutes=float(args.reserve_minutes),
                max_disk_bytes=int(round(max_disk_gb * float(1024**3))),
            )
            report["experiment_design"] = guide
            if args.output:
                out_path = Path(args.output)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            _emit(report)
            return 0 if report["passed"] else 1
        except Exception as exc:
            _emit({"passed": False, "status": "PREFLIGHT_ERROR", "error": type(exc).__name__, "detail": str(exc)})
            return 1

    if args.command == "explain-error":
        _emit(explain_error_code(args.code))
        return 0

    if args.command == "calibrate":
        report = run_fault_injection_suite()
        _emit(report)
        return 0 if report["all_detected"] else 1

    if args.command == "shield":
        lvl_choice = int(getattr(args, "level", 7))
        if lvl_choice >= 10:
            report = run_level10_scientific_shield_suite()
        elif lvl_choice == 9:
            report = run_level9_scientific_shield_suite()
        elif lvl_choice == 8:
            report = run_level8_scientific_shield_suite()
        else:
            report = run_level7_runtime_shield_suite()
        _emit(report)
        return 0 if report["passed"] else 1

    if args.command == "scientific-shield":
        report = run_level8_scientific_shield_suite()
        _emit(report)
        return 0 if report["passed"] else 1

    if args.command == "level9-shield":
        report = run_level9_scientific_shield_suite()
        _emit(report)
        return 0 if report["passed"] else 1

    if args.command == "level10-shield":
        report = run_level10_scientific_shield_suite()
        _emit(report)
        return 0 if report["passed"] else 1

    if args.command == "production-shield":
        report = run_production_hardening_shield_suite()
        _emit(report)
        return 0 if report["passed"] else 1

    if args.command == "boot-all":
        rep = run_boot_all(out_dir=args.out, focus=args.focus, repo_root=args.repo_root)
        _emit(rep)
        return 0 if rep["passed"] else 1

    if args.command == "audit-tokens":
        rep = audit_token_starvation_and_compute_ledger(
            param_count=int(args.params),
            real_nonpad_tokens=int(args.real_tokens),
            padding_tokens=int(args.padding_tokens),
            supervised_tokens=args.supervised_tokens,
            wall_seconds=args.wall_seconds,
            hardware_profile=str(args.hardware),
            min_tokens_per_param=float(args.min_tok_per_param),
            max_padding_waste=float(args.max_padding_waste),
        )
        _emit(rep)
        return 0 if rep["passed"] else 1

    if args.command == "audit-zip-portability":
        rep = audit_portable_archive_hygiene(args.archive)
        _emit(rep)
        return 0 if rep["passed"] else 1

    if args.command == "verify-deterministic-audit":
        rep = verify_deterministic_audit(args.cmd, output_path=args.output_file)
        _emit(rep)
        return 0 if rep["passed"] else 1

    if args.command == "check-ivil-subject":
        if args.subject_factory:
            import importlib

            mod_name, _, attr = str(args.subject_factory).partition(":")
            if not mod_name or not attr:
                _emit({"passed": False, "error": "INVALID_SUBJECT_FACTORY", "detail": "expected module:callable"})
                return 2
            factory = getattr(importlib.import_module(mod_name), attr)
            subj = factory()
            rep = GauntletBridge.validate_ivil_subject_hooks(subj)
            _emit(rep)
            return 0 if rep["passed"] else 1
        if args.self_check or not args.subject_factory:
            from gauntlet.ivil import IvilSubject

            good = IvilSubject(
                subject_id="self_check_valid",
                display_name="Self Check Valid",
                model_family="SelfCheck",
                backend_kind="fixture",
                source_branch="palantiri",
                source_commit="0" * 40,
                device="cpu",
                actual_param_count=16,
                causal_mask_fn=lambda: {"max_future_leak": 0.0, "future_sensitivity": 1.0},
            )
            bad = IvilSubject(
                subject_id="self_check_missing_key",
                display_name="Self Check Missing Key",
                model_family="SelfCheck",
                backend_kind="fixture",
                source_branch="palantiri",
                source_commit="0" * 40,
                device="cpu",
                actual_param_count=16,
                causal_mask_fn=dict,
            )
            g_rep = GauntletBridge.validate_ivil_subject_hooks(good)
            b_rep = GauntletBridge.validate_ivil_subject_hooks(bad)
            ok = bool(g_rep["passed"] and (not b_rep["passed"]) and b_rep["adapter_error_count"] >= 1)
            _emit(
                {
                    "schema": "anra-planthir-ivil-hook-selfcheck-v1",
                    "passed": ok,
                    "self_check_passed": ok,
                    "expected_broken_subject_caught": bool(not b_rep["passed"]),
                    "summary": "SELF_CHECK_PASSED_BROKEN_HOOK_CAUGHT" if ok else "SELF_CHECK_FAILED",
                    "status": "PASS" if ok else "FAIL",
                    "valid_subject": g_rep,
                    "broken_subject_expected_failure": b_rep,
                }
            )
            return 0 if ok else 1

    if args.command == "verify-campaign-bundle":
        rep = verify_campaign_bundle_completeness(
            args.bundle,
            required_members=list(args.required_members),
            required_globs=list(args.required_globs),
            require_synthesis=not bool(args.no_synthesis),
            require_obligations_resolved=not bool(args.no_obligations),
            require_gauntlet_scorecard=not bool(args.no_scorecard),
            require_confirmation_receipt=bool(args.require_confirmation),
        )
        _emit(rep)
        return 0 if rep["passed"] else 1

    if args.command == "gauntlet-discover":
        rep = GauntletBridge.discover_testers(
            category=args.category,
            tier=args.tier,
            subject_kind=args.subject_kind,
            profile=args.profile,
        )
        _emit(rep)
        return 0

    if args.command == "gauntlet-v4-discover":
        rep = GauntletBridge.discover_v4_testers(
            stage=args.stage,
            category=args.category,
        )
        _emit(rep)
        return 0

    if args.command == "gauntlet-v4-eval-bundle":
        rep = GauntletBridge.evaluate_v4_handoff_bundle(
            args.bundle,
            out_dir=args.out,
            device=args.device,
            batch_size=int(args.batch_size),
            leaderboard_path=args.leaderboard,
        )
        _emit(rep)
        return 0 if rep.get("passed") else 1

    if args.command == "gauntlet-ivil-discover":
        rep = GauntletBridge.discover_ivil_probes(category=args.category)
        _emit(rep)
        return 0

    if args.command == "gauntlet-ivil-calibrate":
        rep = GauntletBridge.calibrate_ivil()
        _emit(rep)
        return 0 if rep.get("passed") else 1

    if args.command == "native-audit":
        checks_out: dict[str, Any] = {}
        passed_all = True
        scan_paths = list(args.paths or [])
        if not scan_paths and args.declared_params is None and args.binary is None:
            # Default: never return a vacuous PASS — scan current Git tracked files (or directory walk)
            import subprocess as _sp

            cwd = Path.cwd()
            probe = _sp.run(
                ["git", "rev-parse", "--is-inside-work-tree"],
                cwd=cwd,
                stdout=_sp.PIPE,
                stderr=_sp.DEVNULL,
                text=True,
                check=False,
            )
            if probe.returncode == 0 and probe.stdout.strip().lower() == "true":
                ls_p = _sp.run(
                    ["git", "ls-files"],
                    cwd=cwd,
                    stdout=_sp.PIPE,
                    stderr=_sp.DEVNULL,
                    text=True,
                    check=False,
                )
                scan_paths = [line.strip() for line in ls_p.stdout.splitlines() if line.strip()]
            else:
                scan_paths = [
                    str(p.relative_to(cwd))
                    for p in cwd.rglob("*")
                    if p.is_file() and ".git" not in p.parts
                ][:5000]
        if scan_paths:
            hyg = audit_no_tracked_native_binaries(scan_paths)
            checks_out["binary_hygiene"] = hyg
            if not hyg["passed"]:
                passed_all = False
        if args.declared_params is not None:
            p_res = audit_true_parameter_count(
                int(args.declared_params),
                reported_param_count=args.reported_params,
            )
            checks_out["parameter_count"] = p_res
            if not p_res["passed"]:
                passed_all = False
        if args.binary is not None:
            spec = NativeRuntimeSpec(
                subject_id=str(args.subject_id),
                runtime_language=str(args.language),
                backend_kind="cli_native_audit",
                actual_param_count=int(args.declared_params) if args.declared_params is not None else 1,
                binary_path=str(args.binary),
            )
            c_res = verify_native_binary_custody(spec, expected_sha256=args.expected_sha256)
            checks_out["binary_custody"] = c_res
            if not c_res["passed"]:
                passed_all = False
        if not checks_out:
            _emit(
                {
                    "schema": "anra-planthir-native-audit-cli-v1",
                    "passed": False,
                    "status": "NO_CHECKS_EXECUTED",
                    "checks": {},
                }
            )
            return 2
        _emit(
            {
                "schema": "anra-planthir-native-audit-cli-v1",
                "passed": passed_all,
                "status": "PASS" if passed_all else "AUDIT_FAILED",
                "checks": checks_out,
            }
        )
        return 0 if passed_all else 1

    if args.command == "tpu-info":
        rep = {
            "schema": "anra-planthir-tpu-info-v1",
            "mutates_files": False,
            "spec": TPU_V5E_8_SPEC.to_dict(),
            "runtime": detect_tpu_runtime(),
        }
        _emit(rep)
        return 0

    if args.command == "tpu-preflight":
        mode = str(args.mode)
        hygiene_reports = [audit_tpu_xla_hygiene(Path(s), strict=bool(args.strict_hygiene)) for s in (args.sources or [])]
        hygiene_ok = all(r["passed"] for r in hygiene_reports)
        bucketer = StaticShapeBucketer()
        per_chip_b = max(1, int(args.global_batch) // TPU_V5E_8_SPEC.num_chips) if mode == TpuExecutionMode.SPMD_8CHIP.value else int(args.global_batch)
        mxu = bucketer.check_mxu_alignment(hidden_dim=int(args.hidden_dim), per_chip_batch=per_chip_b)
        spmd_plan = None
        spmd_ok = True
        spmd_err = None
        if mode == TpuExecutionMode.SPMD_8CHIP.value:
            try:
                spmd_plan = compute_spmd_batch_plan(
                    global_effective_batch=int(args.global_batch),
                    num_chips=TPU_V5E_8_SPEC.num_chips,
                    per_chip_microbatch=args.per_chip_microbatch,
                )
            except Exception as exc:
                spmd_ok = False
                spmd_err = str(exc)
        hbm = estimate_tpu_hbm_budget(
            param_count=max(1, int(round(float(args.params_millions) * 1_000_000.0))),
            per_chip_batch=int(spmd_plan["per_chip_microbatch"]) if isinstance(spmd_plan, dict) else per_chip_b,
            seq_len=int(args.seq_len),
            hidden_dim=int(args.hidden_dim),
            n_layers=int(args.n_layers),
            mode=mode,
        )
        jobs = [
            {"job_id": f"tpu_job_{i:03d}", "updates": int(args.updates), "architecture": "tpu_arm"}
            for i in range(max(1, int(args.num_jobs)))
        ]
        sess = plan_tpu_v5e8_sessions(
            jobs=jobs,
            mode=mode,
            default_seconds_per_update=float(args.seconds_per_update),
        )
        passed = bool(hygiene_ok and spmd_ok and hbm["fits_16gb_hbm"])
        rep = {
            "schema": TPU_PREFLIGHT_SCHEMA,
            "passed": passed,
            "runtime": detect_tpu_runtime(),
            "hygiene_passed": hygiene_ok,
            "hygiene_reports": hygiene_reports,
            "mxu_alignment": mxu,
            "spmd_batch_plan": spmd_plan,
            "spmd_error": spmd_err,
            "hbm_budget": hbm,
            "session_plan": sess,
        }
        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        _emit(rep)
        return 0 if passed else 1

    if args.command == "obligations":
        try:
            led = ScientificObligationLedger(args.ledger)
            confirmed_ids = (
                list(args.confirmed_jobs)
                if args.confirmed_jobs
                else (list(args.completed_jobs) if args.confirmation_executed else [])
            )
            rep = led.evaluate_completion(
                completed_job_ids=list(args.completed_jobs),
                total_registered_jobs=args.total_jobs,
                confirmed_job_ids=confirmed_ids,
                confirmation_executed=bool(args.confirmation_executed),
            )
            _emit(rep)
            return 0 if rep["scientifically_complete"] else 1
        except Exception as exc:
            _emit({"scientifically_complete": False, "error": type(exc).__name__, "detail": str(exc)})
            return 1

    if args.command == "plan-notebooks":
        jobs = [
            {"job_id": f"job_{idx:03d}", "updates": int(args.updates), "architecture": "default"}
            for idx in range(max(1, int(args.num_jobs)))
        ]
        rep = plan_notebook_sessions(
            jobs=jobs,
            default_seconds_per_update=float(args.seconds_per_update),
            default_eval_seconds=float(args.eval_seconds),
            parallel_workers=int(args.parallel_workers),
            session_minutes=float(args.session_minutes),
            reserve_minutes=float(args.reserve_minutes),
            max_disk_bytes=int(round(float(args.max_disk_gb) * float(1024**3))),
            default_disk_bytes=int(round(float(args.per_job_disk_mb) * 1024.0 * 1024.0)),
        )
        _emit(rep)
        return 0

    if args.command == "historical-atlas":
        report = build_historical_atlas(output_json=Path(args.output_json) if args.output_json else None)
        _emit(report)
        return 0

    if args.command == "rescore-archive":
        try:
            receipt = rescore_compact_analysis_archive(args.archive, args.out)
            _emit(receipt)
            return 0 if receipt["verified"] else 1
        except Exception as exc:
            _emit({"verified": False, "error": type(exc).__name__, "detail": str(exc)})
            return 1

    if args.command == "run-validation-study":
        _emit(
            {
                "error": LEGACY_STUDY_CLI_ERROR,
                "detail": "Hardcoded CLI validation study launcher is deprecated on CLI; use the declarative anra-planthir-spec-v1 workflow.",
                "migrate_to": [
                    "python -m anra_v5.planthir schema",
                    "python -m anra_v5.planthir init --backend x1_rd2 --out spec.json",
                    "python -m anra_v5.planthir validate --spec spec.json",
                    "python -m anra_v5.planthir run --spec spec.json --work-root runs/exp1 --canary",
                ],
                "python_api_note": "anra_v5.planthir.validation_study.run_validation_study remains importable in Python for backward compatibility.",
            }
        )
        return 1

    if args.command == "run-gpu-validation":
        _emit(
            {
                "error": LEGACY_GPU_ERROR,
                "detail": "GPU cloud launcher requires interactive owner GPU qualification first; use `agent-info` / `schema` / `run`.",
            }
        )
        return 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
