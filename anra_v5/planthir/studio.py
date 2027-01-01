"""Level-8 Front Door (`Palantiri`), read-only campaign dashboard status, and plugin scaffolder."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from anra_v5.elendril.representation import UTF8

from .active_science import (
    ContinualEpisodeLedger,
    LaptopGuard,
    audit_active_chunk_schedule_parity,
    audit_disjoint_active_splits,
    audit_post_selection_double_dipping,
    verify_deterministic_audit,
)
from .archives import (
    assert_exact_resume_capable,
    audit_portable_archive_hygiene,
    audit_zip_binary_members,
    export_session_archives,
    inspect_checkpoint_type,
    mirror_to_working_dir,
    prune_completed_job_artifacts,
    verify_and_load_weights,
    verify_campaign_bundle_completeness,
    verify_session_archive,
    win_long_path,
)
from .backend import get_backend, list_backends, load_backend_modules
from .checkpoint_intelligence import CheckpointCatalog
from .compute_ledger import (
    audit_token_starvation_and_compute_ledger,
    calibrate_and_lock_budget,
)
from .discovery_scorecard import (
    build_three_axis_scorecard,
    compute_iso_quality_cost_to_threshold,
    compute_shortcut_gap,
)
from .custody import (
    CampaignLedgerVerifier,
    ConfirmLock,
    canonical_structural_hash,
    verify_campaign_ledger,
    verify_production_split_disjointness,
    verify_split_disjointness,
)
from .design import audit_matched_exposure, validate_paired_arm_records_preflight
from .execution import dump_json_safe, sanitize_for_json, write_json_safe
from .gauntlet_bridge import GauntletBridge
from .instrument import (
    amp_autocast_context,
    audit_fp16_autocast_source,
    run_level7_runtime_shield_suite,
    run_level8_scientific_shield_suite,
    run_level9_scientific_shield_suite,
    run_level10_scientific_shield_suite,
    run_production_hardening_shield_suite,
    validate_byte_decoder_resilience,
    validate_end_to_end_lifecycle,
    validate_fp16_autocast_forward_backward,
)
from .native_runtime import (
    NativeRuntimeSpec,
    audit_attempted_vs_successful_retries,
    audit_dual_gpu_worker_safety,
    audit_hardware_precision_honesty,
    audit_no_tracked_native_binaries,
    audit_optimizer_param_binding,
    audit_serial_vs_batched_parity,
    audit_true_parameter_count,
    compile_ivil_hybrid_plan,
    compute_module_weight_digest,
    deterministic_kernel_context,
    verify_ablation_weight_restoration,
    verify_interrupt_resume_bit_exactness,
    verify_native_binary_custody,
)
from .notebooks import (
    build_pinned_kaggle_notebook,
    verify_commit_pushed_to_remote,
    verify_pinned_notebook_bytes,
)
from .session import PalantiriExperimentSession
from .obligations import ScientificObligationLedger
from .reporting import render_campaign_dashboard, rescore_compact_analysis_archive
from .resources import (
    audit_generator_scaling,
    estimate_production_preflight,
    measure_tensor_container_bytes,
    plan_notebook_sessions,
)
from .runtime import build_runtime_optimizer_receipt, build_x1_spec, migrate_optimizer_state
from .scoring import (
    MultiTurnBellmanKernelEvaluator,
    ShardedEvaluationRunner,
    batched_candidate_score,
    batched_greedy_generate,
    decode_bytes_safe,
    decode_generated_bytes,
    generate_telemetry_batch,
    infer_public_byte_bound,
    normalize_generation_output,
    score_typed_output,
    solve_bellman_dp,
)

PLANTHIR_LEVEL = 10
PLANTHIR_LEVEL_NAME = (
    "Level 10 — Stage-0 Causal Kill Gate, IVIL Hook Preflight, 3-Axis Iso-Quality Discovery, Hardware Honesty, L10-RESUME & 20-Shield Governance"
)
_VALID_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,48}$")


def level_info() -> dict[str, Any]:
    """Return Level-10 architecture metadata, subsystems, registered backends, capabilities, and quickstart CLI."""

    return {
        "schema": "anra-planthir-level10-v1",
        "level": PLANTHIR_LEVEL,
        "name": PLANTHIR_LEVEL_NAME,
        "subsystems": {
            "archives": "Streaming v6 archives, 5 typed checkpoint classes + exact-resume enforcement, compaction protection, summary_first/ENOSPC split, verify_campaign_bundle_completeness, win_long_path",
            "custody": "ConfirmLock execution-bound confirmation & access logs, CampaignLedgerVerifier & structural split disjointness",
            "discovery_scorecard": "3-axis split scorecard (runtime/mechanism/generalization), iso-quality cost-to-threshold ledger & shortcut-gap tracker",
            "gauntlet_bridge": "Read-only independent GAUNTLET integration (v2/v3, v4 live-GPU + native true_param_count + Stage-0 ARCH05 gate, v95 judge, IVIL v3.0 36-probe discovery, hook preflight validator, multi-seed aggregation & hybrid compiler)",
            "native_runtime": "Multi-language Python/C17/C++20/Rust/CUDA-NVRTC custody, NativeProfileReceipt, SM precision honesty audit, L10-RESUME bit-exactness, proxy-param hiding guard, binary hygiene, ablation hash restoration, serial-batch parity & retry audit",
            "obligations": "Persistent cross-version ScientificObligationLedger separating training completion from scientific completion",
            "notebooks": "Preflight-before-launch Kaggle 2xT4 & TPU v5e-8 notebook generator (determinism env, output_root mirroring, crash salvage) & multi-notebook planner",
            "reporting": "Analyst-first campaign & integrated scientific reports, archive rescoring & live Level-9 dashboard",
            "runtime": "ExperimentModule, GenericExperimentTrainer (explicit optimizers, honest receipts, token/update accounting), DynamicLaneScheduler, CampaignOrchestrator",
            "scoring": "Length-aware batched greedy generation, candidate batching, EvaluationCache, resumable ShardedEvaluationRunner, typed scoring & Bellman DP",
            "tpu": "Kaggle TPU v5e-8 SWEEP_8WAY / SPMD_8CHIP engine, StaticShapeBucketer, XlaCompileGuard, native BF16 gate & portable checkpoints",
            "v95_campaign": "Unified multi-session dual-T4 campaign runner, SelectionReceipt hydration, atomic os.link warm-parent sharing, exact resume & 256 MiB chunking",
            "causal_science": "McNemar (exact ldexp/log-binomial) + Holm-Bonferroni, linear+MLP probe manifolds, N-hop decomposition, matched-exposure S20/S50 audit",
            "studio": "Unified Palantiri facade, read-only status dashboard & runnable plugin scaffolder",
        },
        "registered_backends": sorted(list_backends()),
        "capabilities": [
            "streaming_v6_archives",
            "win_long_path_max_path_bypass",
            "confirm_lock_custody",
            "campaign_ledger_verifier",
            "stage_gates_and_blocked_parent_isolation",
            "live_wall_clock_preemption",
            "u0000_every_architecture_smoke",
            "batched_serial_parity_guard",
            "preflight_before_launch_notebooks",
            "exact_mcnemar_and_holm_bonferroni",
            "nonlinear_mlp_probe_comparison",
            "n_hop_subgoal_decomposition",
            "cli_level_status_verify_archive_scaffold",
            "exact_typed_byte_sequence_scoring",
            "canonical_ast_graph_horn_split_disjointness",
            "dependency_aware_leaf_optimizer_compaction",
            "compacted_weights_only_verification",
            "cuda_safe_cpu_representation_handoff",
            "trainer_post_step_and_loop_hooks",
            "u0000_fp16_autocast_gate",
            "lossy_byte_decoding_shield",
            "sanitize_for_json_telemetry",
            "archive_full_evidence_before_summary_cap",
            "notebook_try_finally_crash_mirror",
            "trainer_native_amp_grad_scaler",
            "wave_crash_partial_receipt_persistence",
            "cli_shield_runtime_suite",
            "multi_stage_paired_arm_preflight",
            "fp16_static_ast_and_half_emulation",
            "production_quota_split_disjointness",
            "production_stress_preflight_estimator",
            "multiturn_bellman_evaluator",
            "full_rng_amp_sampler_cursor_hooks",
            "custom_analysis_rescore_hook",
            "write_json_safe_helper",
            "custom_optimizer_and_post_opt_hooks",
            "dynamic_job_resolver_routing",
            "native_gauntlet_bridge",
            "scientific_obligation_ledger",
            "dynamic_first_completed_gpu_scheduling",
            "six_phase_timing_and_notebook_planner",
            "batched_generation_and_sharded_eval",
            "honest_runtime_optimizer_receipt",
            "typed_checkpoints_and_exact_resume_guard",
            "matched_exposure_s20_s50_audit",
            "execution_bound_independent_confirmation",
            "level8_scientific_shield_suite",
            "gauntlet_v2_rating_profiles_and_cohorts",
            "dynamic_optimizer_migration_and_partial_freeze",
            "native_multilang_runtime_custody",
            "proxy_parameter_hiding_guard",
            "ablation_weight_hash_restoration_guard",
            "serial_vs_batched_parity_hard_gate",
            "retry_exposure_overflow_audit",
            "gauntlet_ivil_v2_discovery_and_hybrid_compiler",
            "v95_dual_gpu_recovery_and_enospc_summary_first",
            "kaggle_tpu_v5e8_xla_orchestration",
            "level9_fifteen_shield_suite",
            "stage0_causal_leakage_kill_gate",
            "ivil_hook_schema_preflight_validator",
            "native_v4_true_param_count_override",
            "three_axis_split_scorecard_and_iso_quality_ledger",
            "shortcut_gap_tracker",
            "c17_cuda_nvrtc_profile_and_hardware_precision_honesty",
            "l10_interrupt_resume_bit_exactness_shield",
            "campaign_bundle_completeness_gate",
            "level10_twenty_shield_suite",
            "token_starvation_and_iso_token_compute_ledger",
            "immutable_calibrated_budget_lock",
            "deterministic_sdpa_and_optimizer_binding_guards",
            "portable_zip_backslash_hygiene_audit",
            "dual_gpu_cuda_threadpool_safety_ast_guard",
            "unified_palantiri_experiment_session",
            "single_process_boot_all_preflight",
            "active_chunk_parity_post_selection_and_laptop_guard",
            "production_hardening_five_shield_suite",
        ],
        "quickstart_cli": [
            "python -m anra_v5.palantiri level",
            "python -m anra_v5.palantiri doctor",
            "python -m anra_v5.palantiri calibrate",
            "python -m anra_v5.palantiri shield",
            "python -m anra_v5.palantiri scientific-shield",
            "python -m anra_v5.palantiri level9-shield",
            "python -m anra_v5.palantiri level10-shield",
            "python -m anra_v5.palantiri check-ivil-subject --self-check",
            "python -m anra_v5.palantiri verify-campaign-bundle --bundle <zip_or_dir>",
            "python -m anra_v5.palantiri gauntlet-discover",
            "python -m anra_v5.palantiri gauntlet-ivil-discover",
            "python -m anra_v5.palantiri gauntlet-ivil-calibrate",
            "python -m anra_v5.palantiri native-audit --declared-params 124491 --reported-params 124491",
            "python -m anra_v5.palantiri tpu-info",
            "python -m anra_v5.palantiri preflight --total-updates 1024 --num-jobs 12 --parallel-workers 2",
            "python -m anra_v5.palantiri plan-notebooks --num-jobs 40 --updates 1024",
            "python -m anra_v5.palantiri status --work-root <dir>",
            "python -m anra_v5.palantiri verify-archive --archive <zip>",
            "python -m anra_v5.palantiri scaffold --name <backend_id> --out-dir <dir>",
        ],
    }


def _read_opt_json(path: Path) -> Any:
    lp = win_long_path(path)
    if not lp.is_file():
        return None
    try:
        return json.loads(lp.read_text(encoding="utf-8"))
    except Exception:
        return None


def inspect_campaign_status(work_root: Path | str) -> dict[str, Any]:
    """Read-only inspection of a Level-7 CampaignOrchestrator / run work directory plus Markdown dashboard."""

    root = Path(work_root)
    lp_root = win_long_path(root)
    artifact_names = (
        "CAMPAIGN_STATUS.json",
        "STAGE_GATES.json",
        "BLOCKED_JOBS.json",
        "U0000_SMOKE_RECEIPT.json",
        "STAGE5_PREFLIGHT_RECEIPT.json",
        "CONFIRM_LOCK.json",
        "PENDING_QUEUE.json",
        "FINAL_STATUS.json",
        "DELIVERY_RECEIPT.json",
        "DISPATCH_AUDIT.json",
        "REGISTERED_PLAN_STATUS.json",
        "COMPLETED_JOBS.json",
        "JOB_RECEIPTS.json",
        "TIMING_BREAKDOWN.json",
        "SCIENTIFIC_OBLIGATIONS.json",
        "GAUNTLET_QUALIFICATION.json",
        "CONFIRMATION_REPORT.json",
    )
    docs: dict[str, Any] = {}
    artifacts_present: list[str] = []
    if lp_root.is_dir():
        for name in artifact_names:
            val = _read_opt_json(root / name)
            if val is not None:
                docs[name] = val
                artifacts_present.append(name)

    c_stat = docs.get("CAMPAIGN_STATUS.json") or {}
    r_stat = docs.get("REGISTERED_PLAN_STATUS.json") or {}
    p_queue = docs.get("PENDING_QUEUE.json") or {}
    b_jobs = docs.get("BLOCKED_JOBS.json") or {}
    s_gates = docs.get("STAGE_GATES.json") or {}
    u0 = docs.get("U0000_SMOKE_RECEIPT.json")
    f_stat = docs.get("FINAL_STATUS.json") or {}
    d_rec = docs.get("DELIVERY_RECEIPT.json") or {}
    comp_doc = docs.get("COMPLETED_JOBS.json") or {}

    completed_jobs = list(
        c_stat.get("completed_jobs")
        or comp_doc.get("completed_jobs")
        or r_stat.get("completed_jobs")
        or []
    )
    pending_jobs = list(
        p_queue.get("pending_job_ids")
        or r_stat.get("deferred_pending_job_ids")
        or []
    )
    blocked_jobs = list(
        b_jobs.get("blocked_job_ids")
        or r_stat.get("blocked_job_ids")
        or []
    )
    failed_jobs = list(r_stat.get("failed_job_ids") or [])
    total_jobs = int(
        c_stat.get("total_jobs")
        or r_stat.get("total_jobs")
        or (len(completed_jobs) + len(pending_jobs) + len(blocked_jobs) + len(failed_jobs))
    )

    lock_report: dict[str, Any] | None = None
    if (root / "CONFIRM_LOCK.json").is_file():
        lock_report = ConfirmLock(root / "CONFIRM_LOCK.json").inspect(completed_jobs)
    elif isinstance(c_stat.get("confirm_lock"), Mapping):
        lock_report = dict(c_stat["confirm_lock"])

    archives: dict[str, str] = {}
    if isinstance(d_rec.get("archives"), Mapping):
        archives = {str(k): str(v) for k, v in d_rec["archives"].items()}
    else:
        for key, field in (("analysis", "analysis_zip"), ("summary", "summary_zip"), ("evidence", "evidence_zip"), ("full", "full_zip")):
            if isinstance(f_stat.get(field), str):
                archives[key] = str(root / f_stat[field])
        exports_dir = root / "exports"
        if not archives and win_long_path(exports_dir).is_dir():
            for zp in sorted(win_long_path(exports_dir).glob("*.zip")):
                archives[zp.stem] = str(exports_dir / zp.name)

    campaign_id = str(
        c_stat.get("campaign_id")
        or r_stat.get("campaign_id")
        or f_stat.get("prefix")
        or root.name
    )
    if not lp_root.exists() or not artifacts_present:
        status = "NOT_STARTED"
    else:
        status = str(c_stat.get("status") or r_stat.get("status") or f_stat.get("status") or "UNKNOWN")

    if not lp_root.exists() or not artifacts_present:
        next_action = "INITIALIZE_CAMPAIGN_OR_CHECK_WORK_ROOT"
    elif failed_jobs:
        next_action = "INSPECT_FAILED_JOBS_AND_LOGS"
    elif pending_jobs or blocked_jobs or (lock_report is not None and lock_report.get("pending_confirm_jobs")):
        next_action = "RESUME_PENDING_JOBS_WITH_PREVIOUS_ARCHIVE"
    elif status == "COMPLETE" and not archives:
        next_action = "EXPORT_SESSION_ARCHIVES"
    elif status == "COMPLETE":
        next_action = "VERIFY_ARCHIVES_AND_RUN_CONFIRM"
    else:
        next_action = "RUN_DOCTOR_AND_INSPECT_ARTIFACTS"

    payload: dict[str, Any] = {
        "schema": "anra-planthir-campaign-dashboard-v1",
        "mutates_files": False,
        "exists": lp_root.exists(),
        "work_root": str(root),
        "campaign_id": campaign_id,
        "status": status,
        "counts": {
            "total": total_jobs,
            "completed": len(completed_jobs),
            "pending": len(pending_jobs),
            "blocked": len(blocked_jobs),
            "failed": len(failed_jobs),
        },
        "completed_jobs": completed_jobs,
        "pending_jobs": pending_jobs,
        "blocked_jobs": blocked_jobs,
        "failed_jobs": failed_jobs,
        "stage_gates": dict(s_gates.get("stage_gate_results") or r_stat.get("stage_gate_results") or {}),
        "u0000_smoke": u0,
        "confirm_lock": lock_report,
        "training_complete": r_stat.get("training_complete", c_stat.get("training_complete")),
        "scientifically_complete": r_stat.get("scientifically_complete", c_stat.get("scientifically_complete")),
        "confirmation_executed": r_stat.get("confirmation_executed", c_stat.get("confirmation_executed")),
        "obligation_report": docs.get("SCIENTIFIC_OBLIGATIONS.json") or r_stat.get("obligation_report"),
        "timing_breakdown": docs.get("TIMING_BREAKDOWN.json") or r_stat.get("timing_breakdown"),
        "gauntlet_qualification": docs.get("GAUNTLET_QUALIFICATION.json") or r_stat.get("gauntlet_qualification"),
        "confirmation_receipt": docs.get("CONFIRMATION_REPORT.json") or r_stat.get("confirmation_receipt"),
        "archives": archives,
        "dispatch_audit": docs.get("DISPATCH_AUDIT.json"),
        "artifacts_present": artifacts_present,
        "recommended_next_action": next_action,
    }
    payload["dashboard_markdown"] = render_campaign_dashboard(payload)
    return payload


def scaffold_experiment_module(
    name: str,
    out_dir: Path | str,
    *,
    overwrite: bool = False,
    include_verify_module: bool = False,
    focus: Sequence[str] = (),
) -> dict[str, Any]:
    """Generate a runnable, Level-8 compliant ExperimentModule package + pytest smoke test."""

    from .design_guide import design_guide

    guide = design_guide(focus)
    if not isinstance(name, str) or not _VALID_NAME_RE.fullmatch(name):
        raise ValueError(
            f"invalid backend identifier {name!r}: expected lowercase snake_case matching ^[a-z][a-z0-9_]{{1,48}}$"
        )

    base = Path(out_dir)
    pkg_dir = base / name
    init_file = pkg_dir / "__init__.py"
    mod_file = pkg_dir / "module.py"
    verify_file = pkg_dir / "verify.py"
    test_file = base / f"test_{name}.py"

    targets = [init_file, mod_file, test_file]
    if include_verify_module:
        targets.append(verify_file)
    if not overwrite:
        for p in targets:
            if win_long_path(p).exists():
                raise FileExistsError(f"refusing to overwrite existing scaffold file: {p}")

    win_long_path(pkg_dir).mkdir(parents=True, exist_ok=True)
    win_long_path(init_file).write_text(
        f'"""Planthir Level-8 plugin package for `{name}`."""\n\n'
        "from .module import BACKEND_ID, build_module, confirm_lock, register_planthir_backends\n\n"
        '__all__ = ["BACKEND_ID", "build_module", "confirm_lock", "register_planthir_backends"]\n',
        encoding="utf-8",
    )
    if include_verify_module:
        verify_src = "\n".join(
            [
                f'"""Independent receipt and study claim verifier for `{name}`."""',
                "",
                "from __future__ import annotations",
                "",
                "from typing import Any, Mapping, Sequence",
                "",
                "from anra_v5.palantiri import CampaignLedgerVerifier, verify_session_archive",
                "",
                "",
                "def verify_campaign_claims(",
                "    job_receipts: Mapping[str, Mapping[str, Any]],",
                "    expected_job_ids: Sequence[str] = (),",
                ") -> dict[str, Any]:",
                '    """Audit completed campaign records and release gates before unsealing confirm."""',
                "    ledger = CampaignLedgerVerifier.verify(",
                "        expected_job_ids=list(expected_job_ids),",
                "        job_receipts=dict(job_receipts),",
                "    )",
                "    return {",
                '        "passed": bool(ledger.get("verified", False)),',
                '        "ledger": ledger,',
                '        "records_audited": len(job_receipts),',
                "    }",
                "",
                "",
                '__all__ = ["CampaignLedgerVerifier", "verify_campaign_claims", "verify_session_archive"]',
                "",
            ]
        )
        win_long_path(verify_file).write_text(verify_src, encoding="utf-8")

    net_cls = "".join(part.capitalize() for part in name.split("_")) + "Net"
    mod_src = "\n".join(
        [
            f'"""Planthir Level-8 ExperimentModule for `{name}`."""',
            "# Before editing and launch, review the experiment design checklist.",
            "# python -m anra_v5.palantiri design --focus " + " ".join(guide["selected"]),
            "",
            "from __future__ import annotations",
            "",
            "from pathlib import Path",
            "from typing import Any, Mapping, Sequence",
            "",
            "import torch",
            "import torch.nn as nn",
            "import torch.nn.functional as F",
            "",
            "from anra_v5.planthir import (",
            "    ConfirmLock,",
            "    ExperimentModule,",
            "    GenericDatasetBundle,",
            "    StaticPromptKernel,",
            ")",
            "",
            f'BACKEND_ID = "{name}"',
            "",
            "",
            f"class {net_cls}(nn.Module):",
            "    def __init__(self, width: int = 16, seed: int = 7) -> None:",
            "        super().__init__()",
            "        torch.manual_seed(int(seed))",
            "        self.fc1 = nn.Linear(4, int(width))",
            "        self.fc2 = nn.Linear(int(width), 2)",
            "",
            "    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:",
            "        h = torch.tanh(self.fc1(x))",
            "        return self.fc2(h), h",
            "",
            "",
            "def _build_dataset(cfg: Mapping[str, Any], cpu_canary: bool) -> dict[str, Any]:",
            "    n_tr = 8 if cpu_canary else int(cfg.get('num_samples', 32))",
            "    n_ev = max(4, n_tr // 2)",
            "",
            "    def _mk(prefix: str, count: int) -> list[dict[str, Any]]:",
            "        return [",
            "            {",
            "                'world_id': f'{prefix}_{idx}',",
            "                'sig': f'{prefix}_{idx}',",
            "                'hops': 1,",
            "                'feat': [1.0 if idx % 2 == 0 else -1.0, 0.25, -0.15, 0.1],",
            "                'label': idx % 2,",
            "                'hidden': {'expected': 'A' if idx % 2 == 0 else 'B'},",
            "            }",
            "            for idx in range(count)",
            "        ]",
            "",
            "    tr = _mk('tr', n_tr)",
            "    ev = _mk('ev', n_ev)",
            "    mh = _mk('mh', 2)",
            "    pr = _mk('pr', 4)",
            "    return {",
            "        'train_data': GenericDatasetBundle(",
            f"            dataset_name='{name}_v1',",
            "            items=tuple(tr),",
            f"            data_identity='{name}-dataset-v1',",
            "            manifest={'train': len(tr), 'eval': len(ev)},",
            "        ),",
            "        'train_worlds': tr,",
            "        'eval_worlds': ev,",
            "        'multihop_worlds': mh,",
            "        'probe_train_worlds': pr,",
            "    }",
            "",
            "",
            "def _loss_fn(model: nn.Module, chunk: Sequence[Mapping[str, Any]], recipe: Any) -> torch.Tensor:",
            "    device = next(model.parameters()).device",
            "    x = torch.tensor([row['feat'] for row in chunk], dtype=torch.float32, device=device)",
            "    y = torch.tensor([row['label'] for row in chunk], dtype=torch.int64, device=device)",
            "    logits, _ = model(x)",
            "    return F.cross_entropy(logits, y)",
            "",
            "",
            "def build_module() -> ExperimentModule:",
            "    return ExperimentModule(",
            "        backend_id=BACKEND_ID,",
            "        architectures=('baseline', 'treatment'),",
            "        objectives=('ce',),",
            f"        model_factory=lambda _arch, cfg, seed: {net_cls}(int(cfg.get('width', 16)), seed),",
            "        dataset_factory=_build_dataset,",
            "        loss_fn=_loss_fn,",
            "        kernel_factory=lambda: StaticPromptKernel(action_labels=('A', 'B')),",
            "        action_labels=('A', 'B'),",
            "        default_model_config={'width': 16},",
            "        treatment_model_config={'width': 16},",
            "        extra_model_keys=('width',),",
            "    )",
            "",
            "",
            "def confirm_lock(work_root: Path | str) -> ConfirmLock:",
            '    return ConfirmLock(Path(work_root) / "CONFIRM_LOCK.json")',
            "",
            "",
            "def register_planthir_backends() -> ExperimentModule:",
            "    return build_module().register()",
            "",
            "",
            "module = register_planthir_backends()",
            "",
        ]
    )
    win_long_path(mod_file).write_text(mod_src, encoding="utf-8")

    test_src = "\n".join(
        [
            f'"""Smoke test for scaffolded Level-8 module `{name}`."""',
            "",
            "from __future__ import annotations",
            "",
            "from pathlib import Path",
            "",
            "from anra_v5.palantiri import planthir_doctor",
            f"from {name}.module import BACKEND_ID, confirm_lock, register_planthir_backends",
            "",
            "",
            f"def test_{name}_level8_scaffold(tmp_path: Path) -> None:",
            "    mod = register_planthir_backends()",
            "    assert mod.backend_id == BACKEND_ID",
            "    doc = planthir_doctor()",
            "    assert doc['green_signal'] is True and BACKEND_ID in doc['checks']['backends_and_contracts']['registered']",
            "    lock = confirm_lock(tmp_path)",
            "    lock.seal(['job_a'])",
            "    assert lock.unlock_if_ready(['job_a'])['unlocked'] is True",
            "",
        ]
    )
    win_long_path(test_file).write_text(test_src, encoding="utf-8")

    return {
        "schema": "anra-planthir-scaffold-v1",
        "experiment_design": guide,
        "backend_id": name,
        "out_dir": str(base),
        "module_dotted_path": f"{name}.module",
        "created_files": [
            str(init_file),
            str(mod_file),
            *([str(verify_file)] if include_verify_module else []),
            str(test_file),
        ],
        "next_command": f"python -m anra_v5.palantiri --backend-module {name}.module doctor",
    }


class Palantiri:
    """Unified Level-8 Front Door exposing experiment authoring, GAUNTLET integration, obligations & custody."""

    level = PLANTHIR_LEVEL
    level_name = PLANTHIR_LEVEL_NAME

    @staticmethod
    def level_info() -> dict[str, Any]:
        return level_info()

    @staticmethod
    def doctor() -> dict[str, Any]:
        from .agent_tools import planthir_doctor

        return planthir_doctor()

    @staticmethod
    def calibrate() -> dict[str, Any]:
        from .instrument import run_fault_injection_suite

        return run_fault_injection_suite()

    @staticmethod
    def agent_info() -> dict[str, Any]:
        from .agent_tools import agent_info

        return agent_info()

    @staticmethod
    def backends(modules: Sequence[str] = ()) -> dict[str, Any]:
        if modules:
            load_backend_modules(modules)
        return list_backends()

    @staticmethod
    def get_backend(backend_id: str) -> Any:
        return get_backend(backend_id)

    @staticmethod
    def experiment(*args: Any, **kwargs: Any) -> Any:
        from .runtime import ExperimentModule

        return ExperimentModule(*args, **kwargs)

    @staticmethod
    def campaign(*args: Any, **kwargs: Any) -> Any:
        from .runtime import CampaignOrchestrator

        return CampaignOrchestrator(*args, **kwargs)

    @staticmethod
    def confirm_lock(lock_path: Path | str) -> ConfirmLock:
        return ConfirmLock(lock_path)

    @staticmethod
    def status(work_root: Path | str) -> dict[str, Any]:
        return inspect_campaign_status(work_root)

    @staticmethod
    def dashboard(work_root: Path | str) -> str:
        return str(inspect_campaign_status(work_root)["dashboard_markdown"])

    @staticmethod
    def export_archives(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return export_session_archives(*args, **kwargs)

    @staticmethod
    def verify_archive(archive_path: Path | str, **kwargs: Any) -> dict[str, Any]:
        return verify_session_archive(archive_path, **kwargs)

    @staticmethod
    def verify_ledger(**kwargs: Any) -> dict[str, Any]:
        return verify_campaign_ledger(**kwargs)

    @staticmethod
    def rescore(archive_path: Path | str, output_dir: Path | str) -> dict[str, Any]:
        return rescore_compact_analysis_archive(archive_path, output_dir)

    @staticmethod
    def kaggle_notebook(**kwargs: Any) -> dict[str, Any]:
        return build_pinned_kaggle_notebook(**kwargs)

    @staticmethod
    def verify_notebook(notebook_path: Path | str, expected_notebook: Mapping[str, Any]) -> dict[str, Any]:
        return verify_pinned_notebook_bytes(notebook_path, expected_notebook)

    @staticmethod
    def prune_job_artifacts(job_root: Path | str, **kwargs: Any) -> dict[str, Any]:
        return prune_completed_job_artifacts(job_root, **kwargs)

    @staticmethod
    def mirror_to_working(src_paths: Sequence[Path | str], working_dir: Path | str) -> list[dict[str, str]]:
        return mirror_to_working_dir(src_paths, working_dir)

    @staticmethod
    def build_x1_spec(architecture: str, **kwargs: Any) -> Any:
        return build_x1_spec(architecture, **kwargs)

    @staticmethod
    def scaffold(
        name: str,
        out_dir: Path | str,
        *,
        overwrite: bool = False,
        include_verify_module: bool = False,
        focus: Sequence[str] = (),
    ) -> dict[str, Any]:
        return scaffold_experiment_module(
            name,
            out_dir,
            overwrite=overwrite,
            include_verify_module=include_verify_module,
            focus=focus,
        )

    @staticmethod
    def score_typed_output(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return score_typed_output(*args, **kwargs)

    @staticmethod
    def infer_public_byte_bound(*args: Any, **kwargs: Any) -> int:
        return infer_public_byte_bound(*args, **kwargs)

    @staticmethod
    def structural_hash(record: Mapping[str, Any], *, custom_hash_fn: Any = None) -> str | None:
        return canonical_structural_hash(record, custom_hash_fn=custom_hash_fn)

    @staticmethod
    def verify_splits(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return verify_split_disjointness(*args, **kwargs)

    @staticmethod
    def verify_production_splits(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return verify_production_split_disjointness(*args, **kwargs)

    @staticmethod
    def validate_fp16_autocast(model: Any, loss_fn: Any, **kwargs: Any) -> dict[str, Any]:
        return validate_fp16_autocast_forward_backward(model, loss_fn, **kwargs)

    @staticmethod
    def amp_context(device: Any = None, *, use_amp: bool | None = None, dtype: Any = None) -> Any:
        import torch

        return amp_autocast_context(device, use_amp=use_amp, dtype=(dtype if dtype is not None else torch.float16))

    @staticmethod
    def audit_fp16_source(source_or_obj: Any, *, label: str = "<source>") -> dict[str, Any]:
        return audit_fp16_autocast_source(source_or_obj, label=label)

    @staticmethod
    def decode_lossy(token_ids: Sequence[Any], *, strip_special: bool = True, errors: str = "replace") -> tuple[str, bool]:
        return UTF8.decode_lossy(token_ids, strip_special=strip_special, errors=errors)

    @staticmethod
    def decode_generated_bytes(token_ids: Sequence[Any], **kwargs: Any) -> dict[str, Any]:
        return decode_generated_bytes(token_ids, **kwargs)

    @staticmethod
    def validate_byte_decoder(decode_fn: Any = None) -> dict[str, Any]:
        return validate_byte_decoder_resilience(decode_fn=decode_fn)

    @staticmethod
    def validate_lifecycle(policy: Any, kernel: Any, worlds: Sequence[Mapping[str, Any]], **kwargs: Any) -> dict[str, Any]:
        return validate_end_to_end_lifecycle(policy, kernel, worlds, **kwargs)

    @staticmethod
    def runtime_shield() -> dict[str, Any]:
        return run_level7_runtime_shield_suite()

    @staticmethod
    def sanitize_json(obj: Any) -> Any:
        return sanitize_for_json(obj)

    @staticmethod
    def dump_json_safe(obj: Any, *, indent: int | None = 2) -> str:
        return dump_json_safe(obj, indent=indent)

    @staticmethod
    def write_json_safe(path: Path | str, obj: Any, *, indent: int | None = 2, atomic: bool = True) -> Path:
        return write_json_safe(path, obj, indent=indent, atomic=atomic)

    @staticmethod
    def validate_paired_arm_records(records: Sequence[Mapping[str, Any]], **kwargs: Any) -> dict[str, Any]:
        return validate_paired_arm_records_preflight(records, **kwargs)

    @staticmethod
    def measure_tensor_bytes(obj: Any, **kwargs: Any) -> dict[str, Any]:
        return measure_tensor_container_bytes(obj, **kwargs)

    @staticmethod
    def audit_generator_scaling(generator_fn: Any = None, **kwargs: Any) -> dict[str, Any]:
        return audit_generator_scaling(generator_fn, **kwargs)

    @staticmethod
    def preflight(**kwargs: Any) -> dict[str, Any]:
        return estimate_production_preflight(**kwargs)

    @staticmethod
    def verify_and_load_weights(checkpoint_path: Path | str, **kwargs: Any) -> dict[str, Any]:
        return verify_and_load_weights(checkpoint_path, **kwargs)

    @staticmethod
    def decode_bytes_safe(token_ids: Sequence[Any], **kwargs: Any) -> str:
        return decode_bytes_safe(token_ids, **kwargs)

    @staticmethod
    def solve_bellman_dp(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return solve_bellman_dp(*args, **kwargs)

    @staticmethod
    def multiturn_evaluator(kernel: Any, **kwargs: Any) -> MultiTurnBellmanKernelEvaluator:
        return MultiTurnBellmanKernelEvaluator(kernel, **kwargs)

    @staticmethod
    def gauntlet_bridge() -> type[GauntletBridge]:
        return GauntletBridge

    @staticmethod
    def obligations(ledger_path: Path | str, *, program: str = "AN-RA", source_commit: str | None = None) -> ScientificObligationLedger:
        return ScientificObligationLedger(ledger_path, program=program, source_commit=source_commit)

    @staticmethod
    def scientific_shield() -> dict[str, Any]:
        return run_level8_scientific_shield_suite()

    @staticmethod
    def level9_shield() -> dict[str, Any]:
        return run_level9_scientific_shield_suite()

    @staticmethod
    def audit_true_parameter_count(declared_actual_params: int, **kwargs: Any) -> dict[str, Any]:
        return audit_true_parameter_count(declared_actual_params, **kwargs)

    @staticmethod
    def verify_native_binary_custody(spec: NativeRuntimeSpec, **kwargs: Any) -> dict[str, Any]:
        return verify_native_binary_custody(spec, **kwargs)

    @staticmethod
    def audit_no_tracked_native_binaries(paths: Sequence[str | Path]) -> dict[str, Any]:
        return audit_no_tracked_native_binaries(paths)

    @staticmethod
    def compute_module_weight_digest(module: Any) -> str:
        return compute_module_weight_digest(module)

    @staticmethod
    def verify_ablation_weight_restoration(before: Any, after: Any) -> dict[str, Any]:
        return verify_ablation_weight_restoration(before, after)

    @staticmethod
    def audit_serial_vs_batched_parity(
        serial_outputs: Sequence[Any],
        batched_outputs: Sequence[Any],
        **kwargs: Any,
    ) -> dict[str, Any]:
        return audit_serial_vs_batched_parity(serial_outputs, batched_outputs, **kwargs)

    @staticmethod
    def audit_attempted_vs_successful_retries(
        arm_exposures: Sequence[Mapping[str, Any]],
        **kwargs: Any,
    ) -> dict[str, Any]:
        return audit_attempted_vs_successful_retries(arm_exposures, **kwargs)

    @staticmethod
    def compile_ivil_hybrid_plan(ivil_report: Mapping[str, Any], **kwargs: Any) -> dict[str, Any]:
        return compile_ivil_hybrid_plan(ivil_report, **kwargs)

    @staticmethod
    def ivil_stage0_kill_gate(subject: Any, **kwargs: Any) -> dict[str, Any]:
        return GauntletBridge.run_ivil_stage0_kill_gate(subject, **kwargs)

    @staticmethod
    def ivil_assess_horizon(param_count: int, training_steps: int | None, **kwargs: Any) -> dict[str, Any]:
        return GauntletBridge.assess_ivil_horizon(param_count, training_steps, **kwargs)

    @staticmethod
    def ivil_aggregate_multiseed(
        arm_seed_reports: Mapping[str, Sequence[Mapping[str, Any]]],
        **kwargs: Any,
    ) -> dict[str, Any]:
        return GauntletBridge.aggregate_ivil_multiseed(arm_seed_reports, **kwargs)

    @staticmethod
    def level10_shield() -> dict[str, Any]:
        return run_level10_scientific_shield_suite()

    @staticmethod
    def validate_ivil_subject_hooks(subject: Any) -> dict[str, Any]:
        return GauntletBridge.validate_ivil_subject_hooks(subject)

    @staticmethod
    def build_three_axis_scorecard(
        stage1_report: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return build_three_axis_scorecard(stage1_report, **kwargs)

    @staticmethod
    def compute_iso_quality_cost_to_threshold(
        arm_trajectories: Mapping[str, Sequence[Mapping[str, Any]]],
        **kwargs: Any,
    ) -> dict[str, Any]:
        return compute_iso_quality_cost_to_threshold(arm_trajectories, **kwargs)

    @staticmethod
    def compute_shortcut_gap(
        paired_records: Sequence[Mapping[str, Any]],
        **kwargs: Any,
    ) -> dict[str, Any]:
        return compute_shortcut_gap(paired_records, **kwargs)

    @staticmethod
    def audit_hardware_precision_honesty(
        hardware: Any,
        claimed_precisions: Sequence[str],
    ) -> dict[str, Any]:
        return audit_hardware_precision_honesty(hardware, claimed_precisions)

    @staticmethod
    def verify_interrupt_resume_bit_exactness(
        step_runner_factory: Any = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return verify_interrupt_resume_bit_exactness(step_runner_factory, **kwargs)

    @staticmethod
    def verify_campaign_bundle_completeness(
        bundle_path: Path | str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return verify_campaign_bundle_completeness(bundle_path, **kwargs)

    @staticmethod
    def production_shield() -> dict[str, Any]:
        return run_production_hardening_shield_suite()

    @staticmethod
    def boot_all(**kwargs: Any) -> dict[str, Any]:
        from .agent_tools import run_boot_all

        return run_boot_all(**kwargs)

    @staticmethod
    def session(campaign_id: str, work_dir: Path | str, **kwargs: Any) -> PalantiriExperimentSession:
        return PalantiriExperimentSession(campaign_id, work_dir, **kwargs)

    @staticmethod
    def audit_tokens(**kwargs: Any) -> dict[str, Any]:
        return audit_token_starvation_and_compute_ledger(**kwargs)

    @staticmethod
    def calibrate_and_lock_budget(lock_path: Path | str, **kwargs: Any) -> dict[str, Any]:
        return calibrate_and_lock_budget(lock_path, **kwargs)

    @staticmethod
    def audit_optimizer_param_binding(model: Any, optimizer: Any, **kwargs: Any) -> dict[str, Any]:
        return audit_optimizer_param_binding(model, optimizer, **kwargs)

    @staticmethod
    def audit_dual_gpu_worker_safety(source_or_path: str | Path) -> dict[str, Any]:
        return audit_dual_gpu_worker_safety(source_or_path)

    @staticmethod
    def audit_portable_archive_hygiene(archive_path: Path | str, **kwargs: Any) -> dict[str, Any]:
        return audit_portable_archive_hygiene(archive_path, **kwargs)

    @staticmethod
    def deterministic_kernel_context(**kwargs: Any) -> Any:
        return deterministic_kernel_context(**kwargs)

    @staticmethod
    def verify_commit_pushed_to_remote(source_commit: str, **kwargs: Any) -> dict[str, Any]:
        return verify_commit_pushed_to_remote(source_commit, **kwargs)

    @staticmethod
    def continual_episode_ledger(campaign_id: str) -> ContinualEpisodeLedger:
        return ContinualEpisodeLedger(campaign_id)

    @staticmethod
    def audit_active_chunk_schedule_parity(arm_schedules: Mapping[str, Sequence[int]]) -> dict[str, Any]:
        return audit_active_chunk_schedule_parity(arm_schedules)

    @staticmethod
    def audit_disjoint_active_splits(
        train_ids: Sequence[Any],
        active_query_ids: Sequence[Any],
        eval_ids: Sequence[Any],
    ) -> dict[str, Any]:
        return audit_disjoint_active_splits(train_ids, active_query_ids, eval_ids)

    @staticmethod
    def audit_post_selection_double_dipping(
        selection_ids: Sequence[Any],
        inference_ids: Sequence[Any],
        **kwargs: Any,
    ) -> dict[str, Any]:
        return audit_post_selection_double_dipping(selection_ids, inference_ids, **kwargs)

    @staticmethod
    def laptop_guard(**kwargs: Any) -> LaptopGuard:
        return LaptopGuard(**kwargs)

    @staticmethod
    def verify_deterministic_audit(audit_fn_or_cmd: Any, **kwargs: Any) -> dict[str, Any]:
        return verify_deterministic_audit(audit_fn_or_cmd, **kwargs)

    @staticmethod
    def audit_matched_exposure(arm_receipts: Sequence[Mapping[str, Any]], **kwargs: Any) -> dict[str, Any]:
        return audit_matched_exposure(arm_receipts, **kwargs)

    @staticmethod
    def plan_notebooks(**kwargs: Any) -> dict[str, Any]:
        return plan_notebook_sessions(**kwargs)

    @staticmethod
    def batched_generate(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return batched_greedy_generate(*args, **kwargs)

    @staticmethod
    def batched_candidate_score(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return batched_candidate_score(*args, **kwargs)

    @staticmethod
    def sharded_eval(items: Sequence[Any], **kwargs: Any) -> dict[str, Any]:
        return ShardedEvaluationRunner.run(items, **kwargs)

    @staticmethod
    def inspect_checkpoint_type(checkpoint_path: Path | str) -> dict[str, Any]:
        return inspect_checkpoint_type(checkpoint_path)

    @staticmethod
    def assert_exact_resume_capable(checkpoint_path: Path | str) -> dict[str, Any]:
        return assert_exact_resume_capable(checkpoint_path)

    @staticmethod
    def runtime_optimizer_receipt(model: Any, optimizer: Any, **kwargs: Any) -> dict[str, Any]:
        return build_runtime_optimizer_receipt(model, optimizer, **kwargs)

    @staticmethod
    def inspect_pt_file(path: Path | str) -> dict[str, Any]:
        return CheckpointCatalog.inspect_pt_file(path)

    @staticmethod
    def gauntlet_compare_cohorts(
        control_run_dirs: Sequence[Path | str],
        treatment_run_dirs: Sequence[Path | str],
        **kwargs: Any,
    ) -> dict[str, Any]:
        return GauntletBridge.compare_cohorts(control_run_dirs, treatment_run_dirs, **kwargs)

    @staticmethod
    def gauntlet_audit_x8_archive(archive_zip: Path | str, **kwargs: Any) -> dict[str, Any]:
        return GauntletBridge.audit_x8_archive(archive_zip, **kwargs)

    @staticmethod
    def migrate_optimizer_state(optimizer: Any, model: Any, **kwargs: Any) -> dict[str, Any]:
        return migrate_optimizer_state(optimizer, model, **kwargs)

    @staticmethod
    def gauntlet_build_external_panel(panel_id: str, cases: Sequence[Any], **kwargs: Any) -> Any:
        return GauntletBridge.build_external_panel(panel_id, cases, **kwargs)

    @staticmethod
    def audit_zip_binary_members(archive_path: Path | str, **kwargs: Any) -> dict[str, Any]:
        return audit_zip_binary_members(archive_path, **kwargs)

    @staticmethod
    def inspect_zip_archive(zip_path: Path | str) -> dict[str, Any]:
        return CheckpointCatalog.inspect_zip_archive(zip_path)

    @staticmethod
    def normalize_generation_output(raw: Any) -> Any:
        return normalize_generation_output(raw)

    @staticmethod
    def generate_telemetry_batch(model: Any, prompts: Sequence[str], **kwargs: Any) -> list[Any]:
        return generate_telemetry_batch(model, prompts, **kwargs)

    @staticmethod
    def brief(
        repo_root: Path | str = ".",
        *,
        focus: Sequence[str] = (),
        query: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        from .briefing import generate_agent_brief

        return generate_agent_brief(repo_root, focus=focus, query=query, **kwargs)

    @staticmethod
    def design(focus: Sequence[str] = ()) -> dict[str, Any]:
        from .briefing import resolve_capabilities

        return resolve_capabilities(focus)

    @staticmethod
    def decompose_regret(rows: Sequence[Mapping[str, Any]], **kwargs: Any) -> dict[str, Any]:
        from .knowledge import decompose_decision_regret

        return decompose_decision_regret(rows, **kwargs)

    @staticmethod
    def discover_anomalies(rows: Sequence[Mapping[str, Any]], *, group_keys: Sequence[str], **kwargs: Any) -> dict[str, Any]:
        from .knowledge import discover_anomalous_error_slices

        return discover_anomalous_error_slices(rows, group_keys=group_keys, **kwargs)

    @staticmethod
    def invalidation_plan(prev_manifest: Mapping[str, Any], next_manifest: Mapping[str, Any]) -> dict[str, Any]:
        from .incremental import compute_incremental_invalidation

        return compute_incremental_invalidation(prev_manifest, next_manifest)

    @staticmethod
    def replay_v91(archive_path: Path | str, **kwargs: Any) -> dict[str, Any]:
        from .v91_replay import replay_v91_archive

        return replay_v91_archive(archive_path, **kwargs)

    @staticmethod
    def compile_plan(spec: Any) -> dict[str, Any]:
        from .compiler import compile_campaign_plan

        return compile_campaign_plan(spec)

    @staticmethod
    def replay_archive(archive_path: Path | str, **kwargs: Any) -> dict[str, Any]:
        from .archive_replay import replay_archive

        return replay_archive(archive_path, **kwargs)

    @staticmethod
    def owner_first_page(replay_result: Mapping[str, Any], **kwargs: Any) -> dict[str, Any]:
        from .archive_replay import render_owner_first_page

        return render_owner_first_page(replay_result, **kwargs)

    @staticmethod
    def save_checkpoint_with_providers(ckpt_dir: Path | str, **kwargs: Any) -> dict[str, Any]:
        from .checkpoint_intelligence import save_exact_checkpoint_with_providers

        return save_exact_checkpoint_with_providers(ckpt_dir, **kwargs)

    @staticmethod
    def restore_checkpoint_with_providers(ckpt_dir: Path | str, **kwargs: Any) -> dict[str, Any]:
        from .checkpoint_intelligence import restore_exact_checkpoint_with_providers

        return restore_exact_checkpoint_with_providers(ckpt_dir, **kwargs)


__all__ = [
    "PLANTHIR_LEVEL",
    "PLANTHIR_LEVEL_NAME",
    "Palantiri",
    "inspect_campaign_status",
    "level_info",
    "scaffold_experiment_module",
]
