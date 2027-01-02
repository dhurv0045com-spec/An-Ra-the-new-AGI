"""Zero-boilerplate unified Level-10 experiment session wrapping preflight, budget lock, arms, synthesis, and portable bundles."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .archives import (
    audit_portable_archive_hygiene,
    export_session_archives,
    verify_campaign_bundle_completeness,
    win_long_path,
)
from .compute_ledger import (
    audit_token_starvation_and_compute_ledger,
    calibrate_and_lock_budget,
)
from .discovery_scorecard import (
    build_three_axis_scorecard,
    compute_iso_quality_cost_to_threshold,
    compute_shortcut_gap,
)
from .execution import dump_json_safe
from .gauntlet_bridge import GauntletBridge
from .native_runtime import (
    HardwareAttestation,
    NativeProfileReceipt,
    audit_dual_gpu_worker_safety,
    audit_hardware_precision_honesty,
    audit_no_tracked_native_binaries,
    audit_optimizer_param_binding,
)

SESSION_MANIFEST_SCHEMA = "anra-planthir-experiment-session-v1"


def _write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    lp = win_long_path(path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    lp.write_text(dump_json_safe(dict(payload)) + "\n", encoding="utf-8")
    return path


class PalantiriExperimentSession:
    """Single-object lifecycle connecting all Palantiri Level-10 + GAUNTLET + production-hardening safeguards."""

    def __init__(
        self,
        campaign_id: str,
        work_dir: Path | str,
        *,
        source_commit: str,
        protocol_sha256: str,
        prefix: str | None = None,
    ) -> None:
        self.campaign_id = str(campaign_id)
        self.work_dir = Path(work_dir)
        self.source_commit = str(source_commit)
        self.protocol_sha256 = str(protocol_sha256)
        self.prefix = str(prefix or campaign_id).replace(" ", "_")
        self.arms: dict[str, dict[str, Any]] = {}
        self.trajectories: dict[str, list[dict[str, Any]]] = {}
        self.shortcut_pairs: list[dict[str, Any]] = []
        self.preflight_receipt: dict[str, Any] | None = None
        self.budget_lock: dict[str, Any] | None = None
        win_long_path(self.work_dir / "arms").mkdir(parents=True, exist_ok=True)

    def preflight(
        self,
        *,
        adapter: Any = None,
        causal_subject: Any = None,
        causal_mask_fn: Any = None,
        require_causal_mask: bool = False,
        ivil_subject: Any = None,
        hardware: HardwareAttestation | Mapping[str, Any] | None = None,
        claimed_precisions: Sequence[str] = (),
        tracked_paths: Sequence[str | Path] = (),
        worker_sources: Sequence[str | Path] = (),
        fail_fast: bool = True,
    ) -> dict[str, Any]:
        """Run all applicable Stage-0 safety, causal-leak, hook-schema, precision, binary, and worker checks."""

        checks: dict[str, Any] = {}
        failures: list[str] = []

        if adapter is not None:
            s0 = GauntletBridge.run_v4_stage0_preflight(
                adapter,
                causal_subject=causal_subject,
                causal_mask_fn=causal_mask_fn,
                require_causal_mask=bool(require_causal_mask),
                fail_fast=False,
            )
            checks["v4_stage0"] = s0
            if not s0.get("preflight_passed", False):
                failures.append("v4_stage0")
        elif causal_subject is not None or causal_mask_fn is not None or require_causal_mask:
            if causal_subject is not None:
                cg = GauntletBridge.run_ivil_stage0_kill_gate(
                    causal_subject,
                    require_causal_mask=bool(require_causal_mask),
                    fail_fast=False,
                )
            elif causal_mask_fn is not None:
                res = dict(causal_mask_fn())
                leak = float(res.get("max_future_leak", float("nan")))
                ok = math.isfinite(leak) and leak <= 1e-6
                cg = {
                    "passed": ok,
                    "blocked_training": not ok,
                    "causal_mask_status": "PASS" if ok else "FAIL",
                    "max_future_leak": leak if math.isfinite(leak) else None,
                }
            else:
                cg = {
                    "passed": False,
                    "blocked_training": True,
                    "causal_mask_status": "UNSUPPORTED",
                }
            checks["causal_leakage_gate"] = cg
            if not cg["passed"]:
                failures.append("causal_leakage_gate")

        if ivil_subject is not None:
            hv = GauntletBridge.validate_ivil_subject_hooks(ivil_subject)
            checks["ivil_hooks"] = hv
            if not hv["passed"]:
                failures.append("ivil_hooks")

        if hardware is not None and claimed_precisions:
            hp = audit_hardware_precision_honesty(hardware, claimed_precisions)
            checks["hardware_precision"] = hp
            if not hp["passed"]:
                failures.append("hardware_precision")

        if tracked_paths:
            bh = audit_no_tracked_native_binaries(tracked_paths)
            checks["tracked_binaries"] = bh
            if not bh["passed"]:
                failures.append("tracked_binaries")

        if worker_sources:
            ws_reports = [audit_dual_gpu_worker_safety(s) for s in worker_sources]
            ws_ok = all(r["passed"] for r in ws_reports)
            checks["dual_gpu_worker_safety"] = {"passed": ws_ok, "reports": ws_reports}
            if not ws_ok:
                failures.append("dual_gpu_worker_safety")

        passed = len(failures) == 0
        receipt = {
            "schema": "anra-planthir-session-preflight-v1",
            "campaign_id": self.campaign_id,
            "source_commit": self.source_commit,
            "protocol_sha256": self.protocol_sha256,
            "passed": passed,
            "failed_gates": failures,
            "checks": checks,
        }
        _write_json(self.work_dir / "PREFLIGHT_RECEIPT.json", receipt)
        self.preflight_receipt = receipt
        if fail_fast and not passed:
            raise RuntimeError(f"SESSION_PREFLIGHT_FAILED: {failures}")
        return receipt

    def lock_budget(self, **kwargs: Any) -> dict[str, Any]:
        """Calibrate once and lock immutable stage_steps inside work_dir/CALIBRATED_BUDGET_LOCK.json."""

        res = calibrate_and_lock_budget(self.work_dir / "CALIBRATED_BUDGET_LOCK.json", **kwargs)
        self.budget_lock = res
        return res

    def verify_resume_binding(self, model: Any, optimizer: Any, *, allow_frozen_excluded: bool = True) -> dict[str, Any]:
        """Verify resumed model parameters are bound identically inside optimizer.param_groups."""

        res = audit_optimizer_param_binding(
            model, optimizer, allow_frozen_excluded=allow_frozen_excluded
        )
        if not res["passed"]:
            raise RuntimeError(f"RESUME_OPTIMIZER_BINDING_FAILED: {res['status']}")
        return res

    def record_arm(
        self,
        arm_id: str,
        *,
        stage1_report: Mapping[str, Any] | None = None,
        ivil_report: Mapping[str, Any] | None = None,
        token_ledger_kwargs: Mapping[str, Any] | None = None,
        trajectory: Sequence[Mapping[str, Any]] | None = None,
        shortcut_pair: Mapping[str, Any] | None = None,
        profile_receipt: NativeProfileReceipt | Mapping[str, Any] | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record an arm with 3-axis scorecard, token/compute ledger, trajectory, shortcut pair, and profile."""

        aid = str(arm_id)
        scorecard = build_three_axis_scorecard(stage1_report, ivil_report=ivil_report)
        tok_ledger = (
            audit_token_starvation_and_compute_ledger(**dict(token_ledger_kwargs))
            if token_ledger_kwargs is not None
            else None
        )
        prof_dict = (
            profile_receipt.to_dict()
            if isinstance(profile_receipt, NativeProfileReceipt)
            else (dict(profile_receipt) if isinstance(profile_receipt, Mapping) else None)
        )
        rec = {
            "arm_id": aid,
            "three_axis_scorecard": scorecard,
            "token_compute_ledger": tok_ledger,
            "profile_receipt": prof_dict,
            "extra": dict(extra or {}),
        }
        self.arms[aid] = rec
        if trajectory is not None:
            self.trajectories[aid] = [dict(pt) for pt in trajectory]
        if shortcut_pair is not None:
            self.shortcut_pairs.append({"arm_id": aid, **dict(shortcut_pair)})
        _write_json(self.work_dir / "arms" / f"{aid}.json", rec)
        return rec

    def _render_synthesis_md(
        self,
        *,
        iso_ledger: dict[str, Any],
        shortcut_report: dict[str, Any] | None,
        obligations_doc: dict[str, Any],
        notes: str,
    ) -> str:
        lines = [
            f"# AGI Discovery Synthesis — `{self.campaign_id}`",
            "",
            f"- **Source Commit:** `{self.source_commit}`",
            f"- **Protocol SHA-256:** `{self.protocol_sha256}`",
            f"- **Arms Recorded:** `{len(self.arms)}`",
            f"- **Unresolved Required Obligations:** `{len(obligations_doc.get('unresolved_obligation_ids', []))}`",
            "",
            "## 1. 3-Axis Scorecard & Compute Health",
            "",
            "| Arm | Runtime | Mechanism | Generalization | Tok/Param | Pad Waste | MFU % | Flags |",
            "|---|---|---|---|---:|---:|---:|---|",
        ]
        for aid, rec in sorted(self.arms.items()):
            axes = rec["three_axis_scorecard"]["axes"]
            tl = rec.get("token_compute_ledger") or {}
            tpp = f"{tl['tokens_per_param']:.3f}" if tl.get("tokens_per_param") is not None else "n/a"
            pw = f"{tl['padding_waste_frac'] * 100:.1f}%" if tl.get("padding_waste_frac") is not None else "n/a"
            mfu = f"{tl['mfu_pct']:.1f}%" if tl.get("mfu_pct") is not None else "n/a"
            flags = ", ".join(rec["three_axis_scorecard"].get("honesty_flags") or ()) or "-"
            lines.append(
                f"| `{aid}` | {axes['runtime_integrity']['status']} | "
                f"{axes['mechanism_causality']['status']} | "
                f"{axes['learned_generalization']['status']} | {tpp} | {pw} | {mfu} | {flags} |"
            )

        if shortcut_report is not None and shortcut_report.get("ranked_arms"):
            lines.extend(
                [
                    "",
                    "## 2. True-Reasoning vs Shortcut Gap",
                    "",
                    "| Arm | Standard | Counterfactual | `delta_shortcut` | Floor | Status |",
                    "|---|---:|---:|---:|---:|---|",
                ]
            )
            for row in shortcut_report["ranked_arms"]:
                lines.append(
                    f"| `{row['arm_id']}` | {row['standard_acc']:.3f} | {row['counterfactual_acc']:.3f} | "
                    f"{row['delta_shortcut']:.3f} | {row['genuine_reasoning_floor']:.3f} | {row['status']} |"
                )

        if iso_ledger.get("metrics"):
            lines.extend(["", "## 3. Iso-Quality Cost-to-Threshold", ""])
            for m_name, m_info in sorted(iso_ledger["metrics"].items()):
                lines.append(
                    f"- **`{m_name} >= {m_info['target']}`:** fastest={m_info['fastest_arm_by_wall']}, "
                    f"cheapest_flops={m_info['cheapest_arm_by_flops']}"
                )

        if notes.strip():
            lines.extend(["", "## 4. Notes", "", notes.strip()])
        lines.append("")
        return "\n".join(lines)

    def finalize(
        self,
        *,
        out_dir: Path | str | None = None,
        obligations: Sequence[Mapping[str, Any]] = (),
        thresholds: Mapping[str, float] | None = None,
        required_globs: Sequence[str] = ("joint_*",),
        synthesis_notes: str = "",
        summary_first: bool = True,
        fallback_on_enospc: bool = True,
    ) -> dict[str, Any]:
        """Compute cross-arm discovery tables, write synthesis + verified portable ZIP, and run completeness gate."""

        export_dir = Path(out_dir) if out_dir is not None else (self.work_dir / "exports")
        win_long_path(export_dir).mkdir(parents=True, exist_ok=True)

        iso_ledger = compute_iso_quality_cost_to_threshold(self.trajectories, thresholds=thresholds)
        shortcut_report = compute_shortcut_gap(self.shortcut_pairs) if self.shortcut_pairs else None

        unresolved = [
            str(o.get("obligation_id") or "")
            for o in obligations
            if not bool(o.get("is_optional", False))
            and str(o.get("status") or "").lower() in ("pending", "open", "blocked")
        ]
        obligations_doc = {
            "campaign_id": self.campaign_id,
            "obligations": [dict(o) for o in obligations],
            "unresolved_obligation_ids": unresolved,
        }
        joint_doc = {
            "schema": "anra-planthir-joint-comparison-v1",
            "campaign_id": self.campaign_id,
            "source_commit": self.source_commit,
            "protocol_sha256": self.protocol_sha256,
            "arms": self.arms,
            "iso_quality_ledger": iso_ledger,
            "shortcut_gap_report": shortcut_report,
        }
        scorecard_doc = {
            "schema": "gauntlet-gpu-scorecard-v4",
            "campaign_id": self.campaign_id,
            "arm_scorecards": {aid: r["three_axis_scorecard"] for aid, r in self.arms.items()},
        }

        joint_p = _write_json(self.work_dir / "joint_comparison.json", joint_doc)
        sc_p = _write_json(self.work_dir / "GAUNTLET_GPU_SCORECARD.json", scorecard_doc)
        ob_p = _write_json(self.work_dir / "SCIENTIFIC_OBLIGATIONS.json", obligations_doc)
        synth_p = self.work_dir / "AGI_DISCOVERY_SYNTHESIS.md"
        win_long_path(synth_p).write_text(
            self._render_synthesis_md(
                iso_ledger=iso_ledger,
                shortcut_report=shortcut_report,
                obligations_doc=obligations_doc,
                notes=synthesis_notes,
            ),
            encoding="utf-8",
        )

        bundle_files: dict[str, Path] = {
            "AGI_DISCOVERY_SYNTHESIS.md": synth_p,
            "joint_comparison.json": joint_p,
            "GAUNTLET_GPU_SCORECARD.json": sc_p,
            "SCIENTIFIC_OBLIGATIONS.json": ob_p,
        }
        pf_p = self.work_dir / "PREFLIGHT_RECEIPT.json"
        if win_long_path(pf_p).is_file():
            bundle_files["PREFLIGHT_RECEIPT.json"] = pf_p
        bl_p = self.work_dir / "CALIBRATED_BUDGET_LOCK.json"
        if win_long_path(bl_p).is_file():
            bundle_files["CALIBRATED_BUDGET_LOCK.json"] = bl_p

        archive_receipt = export_session_archives(
            self.work_dir,
            export_dir,
            prefix=self.prefix,
            summary_files=bundle_files,
            analysis_files=bundle_files,
            full_files=bundle_files,
            status="COMPLETE" if not unresolved else "INCOMPLETE_OBLIGATIONS",
            source_commit=self.source_commit,
            summary_first=bool(summary_first),
            fallback_on_enospc=bool(fallback_on_enospc),
        )
        summary_zip = archive_receipt["archives"]["summary"]
        portability = audit_portable_archive_hygiene(summary_zip)
        completeness = verify_campaign_bundle_completeness(
            summary_zip,
            required_globs=required_globs,
        )

        manifest = {
            "schema": SESSION_MANIFEST_SCHEMA,
            "campaign_id": self.campaign_id,
            "source_commit": self.source_commit,
            "protocol_sha256": self.protocol_sha256,
            "arm_count": len(self.arms),
            "preflight_passed": bool(self.preflight_receipt["passed"]) if self.preflight_receipt else None,
            "portable_archive": portability,
            "bundle_completeness": completeness,
            "archives": dict(archive_receipt["archives"]),
            "scientifically_complete_eligible": bool(
                portability["passed"] and completeness["passed"]
            ),
            "summary_markdown_path": str(synth_p),
            "joint_comparison_path": str(joint_p),
        }
        _write_json(self.work_dir / "SESSION_MANIFEST.json", manifest)
        return manifest


__all__ = [
    "SESSION_MANIFEST_SCHEMA",
    "PalantiriExperimentSession",
]
