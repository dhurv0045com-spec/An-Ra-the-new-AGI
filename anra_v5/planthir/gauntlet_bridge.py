"""Level-8 native bridge integrating GAUNTLET as Palantiri's independent scientific judge."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

from anra_v5.elendril.codec import canonical

from .archives import win_long_path
from .custody import ConfirmLock
from .design import (
    PairedSeedObservation,
    analyze_paired_seed_runs,
    audit_matched_exposure,
    bootstrap_paired_families,
    exact_mcnemar_test,
    holm_bonferroni_adjust,
)
from .execution import dump_json_safe, sanitize_for_json, write_json_safe
from .obligations import ScientificObligationLedger

GAUNTLET_BRIDGE_SCHEMA = "anra-planthir-gauntlet-bridge-v1"
CONFIRMATION_EVIDENCE_SCHEMA = "anra-planthir-confirmation-evidence-v1"
CORRECTIVE_PLAN_SCHEMA = "anra-planthir-corrective-plan-v1"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _coerce_v4_io_contract(io_contract: Any) -> Any:
    """Normalize IOContract | IOContractKind | str | Mapping into a gauntlet.v4.IOContract."""
    from gauntlet.v4 import IOContract, IOContractKind

    if isinstance(io_contract, IOContract):
        return io_contract
    if isinstance(io_contract, IOContractKind):
        return IOContract(kind=io_contract)
    if isinstance(io_contract, str):
        return IOContract(kind=IOContractKind(io_contract.strip().lower()))
    if isinstance(io_contract, Mapping):
        return IOContract.from_dict(io_contract)
    raise TypeError(f"Unsupported v4 io_contract type: {type(io_contract).__name__}")


def _enrich_v4_report(report: Mapping[str, Any]) -> dict[str, Any]:
    """Attach Palantiri G-CORR / ADAPTER_ERROR separation and benchmark-coverage warnings to a GAUNTLET v4 report."""
    rep = dict(sanitize_for_json(report))
    diag = GauntletBridge.v4_report_to_diagnostics_payload(rep)
    counts = rep.get("counts") or {}
    pass_n = int(counts.get("PASS", 0))
    fail_n = int(counts.get("FAIL", 0))
    na_n = int(counts.get("NOT_APPLICABLE", 0))
    err_n = int(counts.get("ADAPTER_ERROR", 0))
    measured_n = pass_n + fail_n

    verdicts = list(rep.get("verdicts") or ())
    cog_measured = sum(
        1
        for v in verdicts
        if str(v.get("test_id", "")).startswith("C") and str(v.get("status", "")) in ("PASS", "FAIL")
    )
    cog_na = sum(
        1
        for v in verdicts
        if str(v.get("test_id", "")).startswith("C") and str(v.get("status", "")) == "NOT_APPLICABLE"
    )
    warnings: list[str] = []
    if rep.get("stage") == 1 and cog_measured == 0 and cog_na > 0:
        warnings.append(
            "GAUNTLET_NO_COGNITIVE_BENCHMARKS_MEASURED: all C01-C07 testers reported NOT_APPLICABLE; "
            "surface native domain benchmark scores alongside explicit N/A explanation in the final report."
        )
    if na_n > measured_n:
        warnings.append(
            f"GAUNTLET_MAJORITY_NOT_APPLICABLE: {na_n} NOT_APPLICABLE vs {measured_n} measured (PASS+FAIL)."
        )

    rep["passed"] = fail_n == 0 and err_n == 0
    rep["has_adapter_error"] = bool(diag["has_adapter_error"])
    rep["adapter_errors"] = list(diag["adapter_errors"])
    rep["g_corr_hints"] = list(diag["g_corr_hints"])
    rep["coverage_summary"] = {
        "measured": measured_n,
        "pass": pass_n,
        "fail": fail_n,
        "not_applicable": na_n,
        "adapter_error": err_n,
        "cognitive_measured": cog_measured,
        "cognitive_not_applicable": cog_na,
    }
    rep["warnings"] = warnings
    rep["diagnostics_payload"] = diag
    return rep


def _file_or_dir_sha256(path: Path) -> str:
    lp = win_long_path(path)
    if lp.is_file():
        h = sha256()
        with lp.open("rb") as fh:
            while chunk := fh.read(1024 * 1024):
                h.update(chunk)
        return h.hexdigest()
    if lp.is_dir():
        h = sha256()
        for sub in sorted(lp.rglob("*"), key=lambda p: str(p)):
            if sub.is_file():
                rel = sub.relative_to(lp).as_posix()
                h.update(rel.encode("utf-8"))
                with sub.open("rb") as fh:
                    while chunk := fh.read(1024 * 1024):
                        h.update(chunk)
        return h.hexdigest()
    raise FileNotFoundError(f"checkpoint artifact not found for SHA-256: {path}")


@dataclass(frozen=True, slots=True)
class GauntletQualificationVerdict:
    """Machine-readable pre-training scientific & instrument qualification verdict from GAUNTLET."""

    verdict: str  # QUALIFIED | REJECTED | INVALID_INSTRUMENT | BLOCKED
    subject_id: str
    subject_kind: str
    profile: str
    run_dir: str
    integrity_gate_passed: bool
    blocking_failures: tuple[str, ...]
    findings: tuple[dict[str, Any], ...]
    next_tests: tuple[dict[str, Any], ...]
    verified: bool
    manifest_sha256: str
    rating_profiles: dict[str, dict[str, Any]] = field(default_factory=dict)
    gauntlet_version: str = ""
    schema: str = "anra-planthir-gauntlet-qualification-v1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "verdict": self.verdict,
            "subject_id": self.subject_id,
            "subject_kind": self.subject_kind,
            "profile": self.profile,
            "gauntlet_version": self.gauntlet_version,
            "run_dir": self.run_dir,
            "integrity_gate_passed": self.integrity_gate_passed,
            "blocking_failures": list(self.blocking_failures),
            "rating_profiles": dict(sanitize_for_json(self.rating_profiles)),
            "findings": list(self.findings),
            "next_tests": list(self.next_tests),
            "verified": self.verified,
            "manifest_sha256": self.manifest_sha256,
        }


@dataclass(frozen=True, slots=True)
class PreregisteredCorrectiveRule:
    """Deterministic preregistered rule mapping GAUNTLET diagnostics to a downstream job patch."""

    rule_id: str
    action_id: str
    job_patch: dict[str, Any] = field(default_factory=dict)
    trigger_test_ids: tuple[str, ...] = ()
    trigger_epistemic_statuses: tuple[str, ...] = ()
    trigger_symptom_substring: str | None = None
    trigger_action_codes: tuple[str, ...] = ()
    trigger_target_layers: tuple[str, ...] = ()
    require_blocking: bool = False
    target_job_ids: tuple[str, ...] = ()
    rationale: str = ""
    max_triggers: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": str(self.rule_id),
            "action_id": str(self.action_id),
            "job_patch": dict(sanitize_for_json(self.job_patch)),
            "trigger_test_ids": list(self.trigger_test_ids),
            "trigger_epistemic_statuses": list(self.trigger_epistemic_statuses),
            "trigger_symptom_substring": self.trigger_symptom_substring,
            "trigger_action_codes": list(self.trigger_action_codes),
            "trigger_target_layers": list(self.trigger_target_layers),
            "require_blocking": bool(self.require_blocking),
            "target_job_ids": list(self.target_job_ids),
            "rationale": str(self.rationale),
            "max_triggers": int(self.max_triggers),
        }


@dataclass(frozen=True, slots=True)
class ConfirmationExecutionReceipt:
    """Custody-bound independent confirmation execution & cold-rescore receipt."""

    campaign_id: str
    cohort_id: str
    status: str  # CONFIRMED | PENDING_CONFIRMATION | SEALED_REPEATED_ACCESS | DEFECTS_DETECTED
    lock_sha256: str | None
    panel_id: str
    panel_digest: str
    evaluated_checkpoints: dict[str, str]
    evidence_path: str | None
    evidence_sha256: str | None
    cold_rescore_verified: bool
    weights_mutated: bool
    per_job_scores: dict[str, dict[str, Any]]
    paired_statistics: dict[str, Any]
    defects: tuple[str, ...] = ()
    schema: str = CONFIRMATION_EVIDENCE_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "campaign_id": self.campaign_id,
            "cohort_id": self.cohort_id,
            "status": self.status,
            "lock_sha256": self.lock_sha256,
            "panel_id": self.panel_id,
            "panel_digest": self.panel_digest,
            "evaluated_checkpoints": dict(self.evaluated_checkpoints),
            "evidence_path": self.evidence_path,
            "evidence_sha256": self.evidence_sha256,
            "cold_rescore_verified": self.cold_rescore_verified,
            "weights_mutated": self.weights_mutated,
            "per_job_scores": dict(self.per_job_scores),
            "paired_statistics": dict(self.paired_statistics),
            "defects": list(self.defects),
        }


class GauntletBridge:
    """Permanent Palantiri <-> GAUNTLET bridge keeping evaluator independence strictly intact."""

    @staticmethod
    def verify_decision_receipt(receipt: Mapping[str, Any], *, pairs_per_stake: int) -> dict[str, Any]:
        """Rebuild Gauntlet's v3 public task and replay saved actions without model access."""
        from gauntlet.v3.benchmarks import build_v3_fresh_decision_panel, score_decision_predictions

        panel = build_v3_fresh_decision_panel(pairs_per_stake=pairs_per_stake)
        if receipt["benchmark_digest"] != panel["digest"]:
            raise ValueError("Decision panel digest mismatch")
        scores = score_decision_predictions(
            panel["cases"], receipt["actions"], format_cases=panel["format_cases"],
            format_predictions=receipt["format_actions"],
        )
        if (scores["by_split"] != receipt["scores_by_split"]
                or scores["by_stake"] != receipt["scores_by_stake"]):
            raise ValueError("Saved decision scores disagree with cold replay")
        return scores

    @staticmethod
    def discover_testers(
        *,
        category: str | None = None,
        tier: str | None = None,
        subject_kind: str | None = None,
        profile: str | None = None,
    ) -> dict[str, Any]:
        """Discover applicable GAUNTLET testers read-only via GAUNTLET's default registry."""

        from gauntlet.contracts import GAUNTLET_VERSION, SCORER_VERSION, TestTier
        from gauntlet.registry import build_default_registry

        reg = build_default_registry()
        tier_obj = TestTier(str(tier).strip().upper()) if tier is not None else None
        selected = reg.list_tests(
            category=category,
            tier=tier_obj,
            subject_kind=subject_kind,
            profile=profile,
        )
        return {
            "schema": GAUNTLET_BRIDGE_SCHEMA,
            "mutates_files": False,
            "gauntlet_version": GAUNTLET_VERSION,
            "scorer_version": SCORER_VERSION,
            "total_tests": len(reg.list_tests()),
            "matched_count": len(selected),
            "filters": {
                "category": category,
                "tier": tier_obj.value if tier_obj is not None else None,
                "subject_kind": subject_kind,
                "profile": profile,
            },
            "tests": [t.metadata_dict() for t in selected],
            "coverage_matrix": reg.coverage_matrix(),
        }

    @staticmethod
    def plan_for_subject(
        subject_manifest: Any,
        *,
        profile: str = "standard",
        max_tier: str | None = None,
        requested_tests: Sequence[str] | None = None,
        panel_id: str = "public_anchor_v1",
        diff_summary: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build an immutable GAUNTLET ExecutionPlan for a subject manifest."""

        from gauntlet.planner import build_execution_plan
        from gauntlet.protocols.custody import build_budget_spec
        from gauntlet.registry import build_default_registry

        reg = build_default_registry()
        budget = build_budget_spec(profile=profile, max_tier=max_tier)
        plan = build_execution_plan(
            subject_manifest,
            budget,
            reg,
            requested_tests=requested_tests,
            panel_id=panel_id,
            diff_summary=diff_summary,
        )
        return {
            "schema": GAUNTLET_BRIDGE_SCHEMA,
            "plan": plan,
            "plan_dict": plan.to_dict(),
        }

    @staticmethod
    def build_external_panel(
        panel_id: str,
        cases: Sequence[Any],
        *,
        panel_class: str = "public_anchor",
        sealed: bool = False,
        seed: int = 0,
        renderers: tuple[str, str] = ("compact_kv_v1", "structured_prose_v1"),
    ) -> Any:
        """Build a valid GAUNTLET v2.0.0 `PanelManifest` from domain-specific `dict`/`Mapping` or `GauntletCase` items."""

        from gauntlet.contracts import canonical_sha256
        from gauntlet.protocols.panels import GauntletCase, PANEL_GENERATOR_VERSION, PanelManifest

        built: list[GauntletCase] = []
        for idx, item in enumerate(cases):
            if isinstance(item, GauntletCase):
                built.append(item)
                continue
            if not isinstance(item, Mapping):
                raise TypeError(f"external_panel case[{idx}] must be Mapping or GauntletCase, got {type(item).__name__}")
            cid = str(item.get("case_id", f"{panel_id}_{idx:04d}"))
            pid = str(item.get("parent_id", cid))
            fam = str(item.get("family", item.get("task_family", "EXTERNAL")))
            rend = str(item.get("renderer", renderers[0] if renderers else "compact_kv_v1"))
            prompt = str(item.get("public_prompt", item.get("prompt", "")))
            actions = tuple(str(a) for a in (item.get("available_actions") or ("ANSWER", "ABSTAIN")))
            qvals_raw = item.get("gold_q_values")
            qvals = {str(k): float(v) for k, v in qvals_raw.items()} if isinstance(qvals_raw, Mapping) else {}
            meta_raw = item.get("metadata")
            meta = dict(sanitize_for_json(meta_raw)) if isinstance(meta_raw, Mapping) else {}
            built.append(
                GauntletCase(
                    case_id=cid,
                    parent_id=pid,
                    family=fam,
                    renderer=rend,
                    is_edited=bool(item.get("is_edited", False)),
                    edit_relevance=str(item.get("edit_relevance", "base")),
                    ladder_level=str(item.get("ladder_level", "L1")),
                    public_prompt=prompt,
                    available_actions=actions,
                    value_kind=str(item.get("value_kind", "exact")),
                    gold_op=str(item.get("gold_op", "ANSWER")),
                    gold_payload=str(item.get("gold_payload", "")),
                    gold_q_values=qvals,
                    structural_key=str(item.get("structural_key", pid)),
                    metadata=meta,
                )
            )

        families = tuple(sorted({c.family for c in built})) or ("EXTERNAL",)
        total_parents = len({c.parent_id for c in built})
        parents_per_fam = max(1, total_parents // max(1, len(families))) if total_parents else 0
        rend_pair = tuple(dict.fromkeys(c.renderer for c in built))
        used_renderers: tuple[str, str] = (
            (rend_pair[0], rend_pair[1])
            if len(rend_pair) >= 2
            else (rend_pair[0] if len(rend_pair) == 1 else renderers[0], renderers[1] if len(renderers) > 1 else renderers[0])
        )
        digest_val = canonical_sha256(
            {
                "panel_id": str(panel_id),
                "panel_class": str(panel_class),
                "generator_version": PANEL_GENERATOR_VERSION,
                "sealed": bool(sealed),
                "seed": int(seed),
                "cases": [
                    {
                        "case_id": c.case_id,
                        "parent_id": c.parent_id,
                        "family": c.family,
                        "renderer": c.renderer,
                        "prompt_sha256": c.prompt_sha256(),
                        "gold_op": c.gold_op,
                        "gold_payload": c.gold_payload,
                    }
                    for c in built
                ],
            }
        )
        return PanelManifest(
            panel_id=str(panel_id),
            panel_class=str(panel_class),
            generator_version=PANEL_GENERATOR_VERSION,
            renderers=used_renderers,
            seed=int(seed),
            families=families,
            parents_per_family=int(parents_per_fam),
            total_parents=int(total_parents),
            total_views=len(built),
            sealed=bool(sealed),
            panel_digest=digest_val,
            cases=tuple(built),
        )

    @staticmethod
    def _coerce_external_panel(external_panel: Any, *, default_panel_id: str = "external_panel_v1") -> Any:
        if external_panel is None or hasattr(external_panel, "panel_id"):
            return external_panel
        if isinstance(external_panel, Mapping) and "cases" in external_panel:
            return GauntletBridge.build_external_panel(
                str(external_panel.get("panel_id", default_panel_id)),
                external_panel["cases"],
                panel_class=str(external_panel.get("panel_class", "public_anchor")),
                sealed=bool(external_panel.get("sealed", False)),
                seed=int(external_panel.get("seed", 0)),
            )
        if isinstance(external_panel, Sequence) and not isinstance(external_panel, (str, bytes, bytearray)):
            return GauntletBridge.build_external_panel(default_panel_id, external_panel)
        return external_panel

    @staticmethod
    def qualify_before_training(
        adapter: Any,
        *,
        out_dir: Path | str,
        profile: str = "quick",
        max_tier: str = "T1",
        requested_tests: Sequence[str] | None = None,
        blocking_test_ids: Sequence[str] | None = None,
        budget_seconds: float = 30.0,
        batch_size: int = 16,
        external_panel: Any = None,
        cache_dir: Path | str | None = None,
        resume: bool = False,
        write_verify_receipt: bool = False,
    ) -> GauntletQualificationVerdict:
        """Run pre-training GAUNTLET qualification using v2.0.0 contracts, rating profiles & read-only verification."""

        from gauntlet.contracts import TestStatus
        from gauntlet.protocols.custody import build_budget_spec
        from gauntlet.runner import execute_gauntlet_run
        from gauntlet.scoring import verify_run

        resolved_panel = GauntletBridge._coerce_external_panel(external_panel)
        mod = adapter.get_torch_module() if hasattr(adapter, "get_torch_module") else None
        was_training = bool(mod.training) if isinstance(mod, torch.nn.Module) else None
        out_root = Path(out_dir)
        budget = build_budget_spec(
            profile=profile,
            max_tier=max_tier,
            max_wall_seconds=float(budget_seconds),
            batch_size=max(1, int(batch_size)),
        )
        try:
            run_out = execute_gauntlet_run(
                adapter,
                budget=budget,
                out_dir=out_root,
                panel_id=(resolved_panel.panel_id if resolved_panel is not None else "public_anchor_v1"),
                external_panel=resolved_panel,
                requested_tests=requested_tests,
                cache_dir=cache_dir,
                resume=resume,
            )
            ver = verify_run(out_root, external_panel=resolved_panel, write_receipt=write_verify_receipt)
        finally:
            if isinstance(mod, torch.nn.Module) and was_training is not None:
                mod.train(was_training)

        scorecard = run_out["scorecard"]
        results = run_out["results"]
        diagnostics = run_out["diagnostics"]
        block_set = {str(x).strip().upper() for x in blocking_test_ids} if blocking_test_ids is not None else None
        blocking_failures: list[str] = []
        for r in results:
            in_scope = True if block_set is None else (r.test_id in block_set)
            if in_scope and r.status in (TestStatus.FAIL, TestStatus.ERROR, TestStatus.INVALID_INSTRUMENT):
                blocking_failures.append(f"{r.test_id}:{r.status.value}")

        if not scorecard.integrity_gate_passed:
            verdict_str = "INVALID_INSTRUMENT"
        elif run_out["verdict"].verdict != "QUALIFIED" or blocking_failures or not ver.verified:
            blocking_failures.extend(reason for reason in run_out["verdict"].blocking_failures
                                     if reason not in blocking_failures)
            if not ver.verified:
                blocking_failures.append("GAUNTLET_VERIFY_RUN_FAILED")
            verdict_str = "REJECTED"
        else:
            verdict_str = "QUALIFIED"

        findings = tuple(dict(f) for f in diagnostics.get("findings", ()))
        next_tests: list[dict[str, Any]] = []
        for f in findings:
            for nt in f.get("discriminating_next_tests", ()):
                next_tests.append(dict(nt))

        verdict = GauntletQualificationVerdict(
            verdict=verdict_str,
            subject_id=str(adapter.manifest.subject_id),
            subject_kind=str(adapter.manifest.subject_kind),
            profile=str(profile),
            run_dir=str(out_root),
            integrity_gate_passed=bool(scorecard.integrity_gate_passed),
            blocking_failures=tuple(blocking_failures),
            findings=findings,
            next_tests=tuple(next_tests),
            verified=bool(ver.verified),
            manifest_sha256=sha256(canonical(run_out["manifest"].to_dict())).hexdigest(),
            rating_profiles=dict(sanitize_for_json(getattr(scorecard, "rating_profiles", {}) or {})),
            gauntlet_version=str(getattr(scorecard, "gauntlet_version", "")),
        )
        write_json_safe(out_root / "GAUNTLET_QUALIFICATION.json", verdict.to_dict(), indent=2, atomic=True)
        return verdict

    @staticmethod
    def evaluate_checkpoint(
        adapter: Any,
        *,
        out_dir: Path | str,
        stage: str = "final",
        profile: str = "quick",
        max_tier: str = "T2",
        requested_tests: Sequence[str] | None = None,
        budget_seconds: float = 120.0,
        batch_size: int = 16,
        panel_id: str = "public_anchor_v1",
        external_panel: Any = None,
        cache_dir: Path | str | None = None,
        resume: bool = False,
        custody_dir: Path | str | None = None,
        cohort_id: str | None = None,
        completed_job_ids: Sequence[str] = (),
        allow_repeated_access: bool = False,
        include_challenge_panel: bool = False,
        verify_strict: bool = True,
        write_verify_receipt: bool = False,
    ) -> dict[str, Any]:
        """Evaluate an intermediate or complete trained checkpoint via GAUNTLET v2.0.0 while preserving model mode."""

        from gauntlet.protocols.custody import build_budget_spec
        from gauntlet.runner import execute_gauntlet_run
        from gauntlet.scoring import verify_run

        resolved_panel = GauntletBridge._coerce_external_panel(external_panel, default_panel_id=str(panel_id))
        mod = adapter.get_torch_module() if hasattr(adapter, "get_torch_module") else None
        was_training = bool(mod.training) if isinstance(mod, torch.nn.Module) else None
        out_root = Path(out_dir)
        budget = build_budget_spec(
            profile=profile,
            max_tier=max_tier,
            max_wall_seconds=float(budget_seconds),
            batch_size=max(1, int(batch_size)),
        )
        try:
            run_out = execute_gauntlet_run(
                adapter,
                budget=budget,
                out_dir=out_root,
                panel_id=(resolved_panel.panel_id if resolved_panel is not None else panel_id),
                external_panel=resolved_panel,
                requested_tests=requested_tests,
                cache_dir=cache_dir,
                resume=resume,
                include_challenge_panel=include_challenge_panel,
                custody_dir=custody_dir,
                cohort_id=cohort_id,
                completed_job_ids=completed_job_ids,
                allow_repeated_access=allow_repeated_access,
            )
            ver = verify_run(out_root, external_panel=resolved_panel, write_receipt=write_verify_receipt)
        finally:
            if isinstance(mod, torch.nn.Module) and was_training is not None:
                mod.train(was_training)

        manifest = run_out["manifest"]
        scorecard = run_out["scorecard"]
        g_verdict = run_out.get("verdict")
        defects: list[str] = []
        if g_verdict is None or g_verdict.verdict != "QUALIFIED":
            defects.append("GAUNTLET_EXECUTION_NOT_QUALIFIED")
        if manifest.weights_mutated:
            defects.append("CHECKPOINT_WEIGHTS_MUTATED")
        if verify_strict and not ver.verified:
            defects.append("VERIFICATION_RECEIPT_FAILED")
        if not scorecard.integrity_gate_passed:
            defects.append("INTEGRITY_GATE_FAILED")

        payload = {
            "schema": "anra-planthir-gauntlet-checkpoint-eval-v1",
            "stage": str(stage),
            "run_id": run_out["run_id"],
            "out_dir": str(out_root),
            "subject_id": str(adapter.manifest.subject_id),
            "profile": str(profile),
            "gauntlet_version": str(getattr(scorecard, "gauntlet_version", "")),
            "weights_mutated": bool(manifest.weights_mutated),
            "integrity_gate_passed": bool(scorecard.integrity_gate_passed),
            "published_overall_score": scorecard.published_overall_score,
            "rating_profiles": dict(sanitize_for_json(getattr(scorecard, "rating_profiles", {}) or {})),
            "verdict": g_verdict.to_dict() if hasattr(g_verdict, "to_dict") else sanitize_for_json(g_verdict),
            "verified": bool(ver.verified),
            "defects": defects,
            "passed": not defects,
            "scorecard": scorecard.to_dict(),
            "diagnostics": run_out["diagnostics"],
            "verification": ver.to_dict(),
        }
        write_json_safe(out_root / "GAUNTLET_CHECKPOINT_EVAL.json", payload, indent=2, atomic=True)
        return payload

    @staticmethod
    def compare_subjects(
        run_dirs: Sequence[Path | str],
        *,
        out_dir: Path | str | None = None,
        require_compatible: bool = True,
        exposure_by_run: Mapping[str, Mapping[str, Any]] | None = None,
        require_matched_exposure: bool = True,
        csv_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Compare multiple GAUNTLET runs, enforcing both benchmark compatibility & matched training exposure."""

        from gauntlet.scoring import compare_runs, export_comparison_csv

        report = compare_runs(
            run_dirs,
            require_compatible=require_compatible,
            exposure_by_run=exposure_by_run,
            require_matched_exposure=require_matched_exposure,
        )
        exposure_audit: dict[str, Any] | None = None
        defects: list[str] = list(report.incompatibility_reasons)
        compatible = bool(report.compatible)

        if exposure_by_run is not None:
            rows = [{"arm_id": str(k), **dict(v)} for k, v in exposure_by_run.items()]
            exposure_audit = audit_matched_exposure(rows, arm_key="arm_id")
            if require_matched_exposure and not exposure_audit["passed"]:
                compatible = False
                if "MATCHED_EXPOSURE_VIOLATION" not in defects:
                    defects.append("MATCHED_EXPOSURE_VIOLATION")
                if require_compatible:
                    raise ValueError(
                        f"MATCHED_EXPOSURE_VIOLATION: {exposure_audit['mismatches']}"
                    )

        if csv_path is not None:
            export_comparison_csv(report, csv_path)

        payload = {
            "schema": "anra-planthir-gauntlet-comparison-v1",
            "compatible": compatible,
            "defects": defects,
            "comparison": report.to_dict(),
            "exposure_audit": exposure_audit,
        }
        if out_dir is not None:
            write_json_safe(Path(out_dir) / "GAUNTLET_COMPARISON.json", payload, indent=2, atomic=True)
        return payload

    @staticmethod
    def compare_cohorts(
        control_run_dirs: Sequence[Path | str],
        treatment_run_dirs: Sequence[Path | str],
        *,
        exposure_by_run: Mapping[str, Mapping[str, Any]] | None = None,
        require_compatible: bool = True,
        require_matched_exposure: bool = True,
        out_dir: Path | str | None = None,
    ) -> dict[str, Any]:
        """Compare seed-replicated control vs treatment cohorts via GAUNTLET v2.0.0 `compare_cohorts` & matched exposure."""

        from gauntlet.scoring import compare_cohorts as _gauntlet_compare_cohorts

        report = _gauntlet_compare_cohorts(
            control_run_dirs,
            treatment_run_dirs,
            exposure_by_run=exposure_by_run,
            require_compatible=require_compatible,
            require_matched_exposure=require_matched_exposure,
        )
        exposure_audit: dict[str, Any] | None = None
        compatible = bool(report.get("compatible", False))
        defects: list[str] = list(report.get("incompatibility_reasons", ()))
        if exposure_by_run is not None:
            rows = [{"arm_id": str(k), **dict(v)} for k, v in exposure_by_run.items()]
            exposure_audit = audit_matched_exposure(rows, arm_key="arm_id")
            if require_matched_exposure and not exposure_audit["passed"]:
                compatible = False
                if "MATCHED_EXPOSURE_VIOLATION" not in defects:
                    defects.append("MATCHED_EXPOSURE_VIOLATION")
                if require_compatible:
                    raise ValueError(
                        f"MATCHED_EXPOSURE_VIOLATION: {exposure_audit['mismatches']}"
                    )

        payload = {
            "schema": "anra-planthir-gauntlet-cohort-comparison-v1",
            "compatible": compatible,
            "defects": defects,
            "cohort_report": dict(sanitize_for_json(report)),
            "exposure_audit": exposure_audit,
        }
        if out_dir is not None:
            write_json_safe(Path(out_dir) / "GAUNTLET_COHORT_COMPARISON.json", payload, indent=2, atomic=True)
        return payload

    @staticmethod
    def audit_x8_archive(
        archive_zip: Path | str,
        *,
        checkpoints_zip: Path | str | None = None,
        out_dir: Path | str | None = None,
    ) -> dict[str, Any]:
        """Run GAUNTLET v2.0.0 zero-retraining X8 campaign archive audit (`audit-x8`)."""

        from gauntlet.x8_audit import audit_x8_campaign_archive

        rep = audit_x8_campaign_archive(
            archive_zip,
            checkpoints_zip=checkpoints_zip,
            out_dir=out_dir,
        )
        return dict(sanitize_for_json(rep))

    @staticmethod
    def route_corrective_action(
        diagnostics_payload: Mapping[str, Any],
        *,
        rules: Sequence[PreregisteredCorrectiveRule],
        triggered_counts: Mapping[str, int] | None = None,
        target_job_id: str | None = None,
    ) -> dict[str, Any]:
        """Match GAUNTLET diagnostic findings (v1 & v2 action_code/target_layer/blocking) against preregistered rules."""

        counts = dict(triggered_counts or {})
        findings = [dict(f) for f in diagnostics_payload.get("findings", ())]
        matched_actions: list[dict[str, Any]] = []
        unknown_findings: list[dict[str, Any]] = []

        for f in findings:
            if str(f.get("epistemic_status", "")) == "OBSERVED_LIMITATION_CAUSE_UNKNOWN":
                unknown_findings.append(f)
            ev_ids = {str(x).upper() for x in f.get("evidence_ids", ())}
            ep_status = str(f.get("epistemic_status", ""))
            symptom = str(f.get("symptom", "")).lower()
            action_code = str(f.get("action_code", "")).upper()
            target_layer = str(f.get("target_layer", "")).lower()
            is_blocking = bool(f.get("blocking", False))

            for rule in rules:
                if rule.target_job_ids and target_job_id is not None and target_job_id not in rule.target_job_ids:
                    continue
                if int(counts.get(rule.rule_id, 0)) >= int(rule.max_triggers):
                    continue
                t_ok = (not rule.trigger_test_ids) or bool(
                    ev_ids & {str(t).upper() for t in rule.trigger_test_ids}
                )
                e_ok = (not rule.trigger_epistemic_statuses) or (
                    ep_status in {str(s) for s in rule.trigger_epistemic_statuses}
                )
                s_ok = (not rule.trigger_symptom_substring) or (
                    rule.trigger_symptom_substring.lower() in symptom
                )
                a_ok = (not rule.trigger_action_codes) or (
                    action_code in {str(x).upper() for x in rule.trigger_action_codes}
                )
                l_ok = (not rule.trigger_target_layers) or (
                    target_layer in {str(x).lower() for x in rule.trigger_target_layers}
                )
                b_ok = (not rule.require_blocking) or is_blocking
                if t_ok and e_ok and s_ok and a_ok and l_ok and b_ok:
                    counts[rule.rule_id] = int(counts.get(rule.rule_id, 0)) + 1
                    matched_actions.append(
                        {
                            "rule_id": rule.rule_id,
                            "action_id": rule.action_id,
                            "finding_id": f.get("finding_id"),
                            "action_code": f.get("action_code"),
                            "target_layer": f.get("target_layer"),
                            "blocking": is_blocking,
                            "evidence_ids": list(f.get("evidence_ids", ())),
                            "epistemic_status": ep_status,
                            "rationale": rule.rationale,
                            "job_patch": dict(sanitize_for_json(rule.job_patch)),
                        }
                    )

        return {
            "schema": CORRECTIVE_PLAN_SCHEMA,
            "finding_count": len(findings),
            "matched_count": len(matched_actions),
            "matched_actions": matched_actions,
            "unknown_cause_findings": unknown_findings,
            "updated_trigger_counts": counts,
        }

    @staticmethod
    def classify_resolved_job(
        job: Any,
        *,
        lineage: Any = None,
        reservation_ledger: Any = None,
        existing_identities: Sequence[Any] = (),
        campaign_id: str = "default",
        intent: str = "NEW_INDEPENDENT",
    ) -> dict[str, Any]:
        """Classify a resolved job against prior samples or an AttemptReservationLedger before GPU allocation."""

        from .replication import ScientificReceiptLineage

        lin = (
            lineage
            if isinstance(lineage, ScientificReceiptLineage)
            else (ScientificReceiptLineage.from_dict(lineage) if isinstance(lineage, Mapping) else None)
        )
        if lin is None:
            return {
                "classification": "UNKNOWN_DEPENDENCE",
                "previously_sampled": False,
                "independent_draw": False,
                "reservation_key": None,
                "job_id": getattr(job, "job_id", None),
            }

        if reservation_ledger is not None:
            res = reservation_ledger.reserve(campaign_id, lin, intent=intent)
            return {
                "classification": str(res["classification"]),
                "previously_sampled": not bool(res["acquired"]),
                "independent_draw": bool(res["acquired"]),
                "reservation_key": str(res["reservation_key"]),
                "seed_substituted": bool(res.get("seed_substituted", False)),
                "job_id": getattr(job, "job_id", None),
            }

        target_rk = lin.reservation_key()
        prior_list = [
            x if isinstance(x, ScientificReceiptLineage) else ScientificReceiptLineage.from_dict(x)
            for x in existing_identities
        ]
        exact_reuse = any(p.reservation_key() == target_rk for p in prior_list)
        if exact_reuse:
            return {
                "classification": "PREVIOUSLY_EXECUTED_REUSE",
                "previously_sampled": True,
                "independent_draw": False,
                "reservation_key": target_rk,
                "job_id": getattr(job, "job_id", None),
            }
        paired_seed = any(p.stochastic_ancestry.digest == lin.stochastic_ancestry.digest for p in prior_list)
        return {
            "classification": "PAIRED_EXISTING_SEED" if paired_seed else "NEW_INDEPENDENT",
            "previously_sampled": False,
            "independent_draw": not paired_seed,
            "reservation_key": target_rk,
            "job_id": getattr(job, "job_id", None),
        }

    @staticmethod
    def build_job_resolver(
        rules: Sequence[PreregisteredCorrectiveRule],
        *,
        diagnostic_key: str = "gauntlet_diagnostics",
        fallback_resolver: Callable[[Any, Mapping[str, Mapping[str, Any]]], Any] | None = None,
        reservation_ledger: Any = None,
        lineage_builder: Callable[[Any, Mapping[str, Mapping[str, Any]]], Any] | None = None,
        campaign_id: str = "default",
    ) -> Callable[[Any, Mapping[str, Mapping[str, Any]]], Any]:
        """Build a CampaignOrchestrator `job_resolver` executing preregistered GAUNTLET corrective rules."""

        from dataclasses import replace as dc_replace

        trigger_counts: dict[str, int] = {}

        def _resolve(job: Any, completed_receipts: Mapping[str, Mapping[str, Any]]) -> Any:
            cur_job = fallback_resolver(job, completed_receipts) if fallback_resolver is not None else job
            dep_ids: list[str] = []
            for key in ("parent_job_id", "adaptation_parent_id"):
                if cur_job.extra.get(key):
                    dep_ids.append(str(cur_job.extra[key]))
            deps_raw = cur_job.extra.get("depends_on")
            if isinstance(deps_raw, (list, tuple)):
                dep_ids.extend(str(d) for d in deps_raw)
            candidate_ids = [d for d in dep_ids if d in completed_receipts] or sorted(completed_receipts)

            for r_id in candidate_ids:
                diag = completed_receipts[r_id].get(diagnostic_key)
                if not isinstance(diag, Mapping):
                    continue
                routed = GauntletBridge.route_corrective_action(
                    diag,
                    rules=rules,
                    triggered_counts=trigger_counts,
                    target_job_id=cur_job.job_id,
                )
                trigger_counts.update(routed["updated_trigger_counts"])
                if routed["matched_actions"]:
                    act = routed["matched_actions"][0]
                    patch = dict(act["job_patch"])
                    new_extra = {
                        **dict(cur_job.extra),
                        **(dict(patch.get("extra", {})) if isinstance(patch.get("extra"), Mapping) else {}),
                        "corrective_rule_id": act["rule_id"],
                        "corrective_action_id": act["action_id"],
                        "corrective_source_job": r_id,
                        "spec_sha256": None,
                    }
                    new_extra.pop("spec_sha256", None)
                    cur_job = dc_replace(
                        cur_job,
                        architecture=str(patch.get("architecture", cur_job.architecture)),
                        updates=int(patch.get("updates", cur_job.updates)),
                        extra=new_extra,
                    )
                    break

            if lineage_builder is not None:
                lin = lineage_builder(cur_job, completed_receipts)
                cls_info = GauntletBridge.classify_resolved_job(
                    cur_job,
                    lineage=lin,
                    reservation_ledger=reservation_ledger,
                    campaign_id=campaign_id,
                )
                cur_job = dc_replace(
                    cur_job,
                    extra={**dict(cur_job.extra), "replication_classification": cls_info},
                )
            return cur_job

        return _resolve

    @staticmethod
    def execute_independent_confirmation(
        *,
        campaign_id: str,
        cohort_id: str,
        custody_dir: Path | str,
        required_job_ids: Sequence[str],
        checkpoint_paths: Mapping[str, Path | str],
        checkpoint_loader: Callable[[str, Path], Any],
        completed_job_ids: Sequence[str] | None = None,
        panel_id: str = "sealed_confirm_v1",
        parents_per_family: int = 1,
        families: Sequence[str] | None = None,
        evaluator_fn: Callable[[str, Any, Sequence[Any]], Sequence[Mapping[str, Any]]] | None = None,
        control_arm: str | None = None,
        treatment_arm: str | None = None,
        job_arms: Mapping[str, str] | None = None,
        job_seeds: Mapping[str, tuple[int, int]] | None = None,
        source_commit: str | None = None,
        out_dir: Path | str | None = None,
        allow_repeated_access: bool = False,
        task_commitment: Mapping[str, Any] | str | None = None,
        decoder_id: str | None = None,
    ) -> ConfirmationExecutionReceipt:
        """Load eligible checkpoints, run held-out confirmation, cold-rescore predictions, and stamp ConfirmLock."""

        from gauntlet.adapters.base import PredictionOutput, score_case_prediction
        from gauntlet.protocols.panels import build_panel

        cust_path = Path(custody_dir)
        out_path = Path(out_dir) if out_dir is not None else cust_path
        win_long_path(out_path).mkdir(parents=True, exist_ok=True)

        req_ids = sorted({str(x).strip() for x in required_job_ids if str(x).strip()})
        done_ids = sorted({str(x).strip() for x in (completed_job_ids if completed_job_ids is not None else checkpoint_paths.keys()) if str(x).strip()})

        panel = build_panel(panel_id, parents_per_family=max(1, int(parents_per_family)), families=families)
        if task_commitment is not None or decoder_id is not None:
            effective_commitment_sha256 = sha256(
                json.dumps(
                    sanitize_for_json(
                        {
                            "panel_digest": panel.panel_digest,
                            "task_commitment": task_commitment,
                            "decoder_id": str(decoder_id) if decoder_id is not None else None,
                        }
                    ),
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()
        else:
            effective_commitment_sha256 = panel.panel_digest

        lock = ConfirmLock(cust_path / "CONFIRM_LOCK.json")
        lp_lock = win_long_path(lock.lock_path)
        if not lp_lock.is_file():
            lock.seal(
                req_ids,
                protocol_sha256=effective_commitment_sha256,
                source_commit=source_commit,
                metadata={
                    "campaign_id": str(campaign_id),
                    "panel_id": panel.panel_id,
                    "task_commitment_sha256": effective_commitment_sha256,
                    "decoder_id": str(decoder_id) if decoder_id is not None else None,
                },
            )
        else:
            existing_lock_doc = json.loads(lp_lock.read_text(encoding="utf-8"))
            existing_proto = existing_lock_doc.get("protocol_sha256")
            if existing_proto is not None and str(existing_proto) != effective_commitment_sha256:
                lock.log_access(
                    accessor_id="gauntlet_confirmation",
                    cohort_id=cohort_id,
                    status="CONFIRM_COMMITMENT_MISMATCH",
                    allowed=False,
                    details={
                        "expected_protocol_sha256": str(existing_proto),
                        "actual_protocol_sha256": effective_commitment_sha256,
                        "decoder_id": decoder_id,
                    },
                )
                receipt = ConfirmationExecutionReceipt(
                    campaign_id=str(campaign_id),
                    cohort_id=str(cohort_id),
                    status="CONFIRM_COMMITMENT_MISMATCH",
                    lock_sha256=existing_lock_doc.get("lock_sha256"),
                    panel_id=panel.panel_id,
                    panel_digest=panel.panel_digest,
                    evaluated_checkpoints={},
                    evidence_path=None,
                    evidence_sha256=None,
                    cold_rescore_verified=False,
                    weights_mutated=False,
                    per_job_scores={},
                    paired_statistics={},
                    defects=(
                        f"CONFIRM_COMMITMENT_MISMATCH:expected={existing_proto}:actual={effective_commitment_sha256}",
                    ),
                )
                write_json_safe(out_path / "CONFIRMATION_REPORT.json", receipt.to_dict(), indent=2, atomic=True)
                return receipt

        lock_state = lock.inspect(done_ids)

        # Fail closed if cohort is incomplete
        if lock_state.get("defects") or lock_state.get("pending_confirm_jobs"):
            lock.log_access(
                accessor_id="gauntlet_confirmation",
                cohort_id=cohort_id,
                status="PENDING_CONFIRMATION",
                allowed=False,
                details={"pending_confirm_jobs": lock_state.get("pending_confirm_jobs", [])},
            )
            receipt = ConfirmationExecutionReceipt(
                campaign_id=str(campaign_id),
                cohort_id=str(cohort_id),
                status="PENDING_CONFIRMATION",
                lock_sha256=lock_state.get("lock_sha256"),
                panel_id=panel.panel_id,
                panel_digest=panel.panel_digest,
                evaluated_checkpoints={},
                evidence_path=None,
                evidence_sha256=None,
                cold_rescore_verified=False,
                weights_mutated=False,
                per_job_scores={},
                paired_statistics={},
                defects=tuple(lock_state.get("defects") or [f"PENDING_CONFIRM_JOBS:{lock_state.get('pending_confirm_jobs')}"]),
            )
            write_json_safe(out_path / "CONFIRMATION_REPORT.json", receipt.to_dict(), indent=2, atomic=True)
            return receipt

        # Guard against silent repeated access on sealed panels
        prior_hits = [
            ev
            for ev in lock.read_access_log()
            if ev.get("cohort_id") == cohort_id and ev.get("allowed") is True
        ]
        if prior_hits and not allow_repeated_access:
            lock.log_access(
                accessor_id="gauntlet_confirmation",
                cohort_id=cohort_id,
                status="SEALED_REPEATED_ACCESS",
                allowed=False,
                details={"prior_hits": len(prior_hits)},
            )
            receipt = ConfirmationExecutionReceipt(
                campaign_id=str(campaign_id),
                cohort_id=str(cohort_id),
                status="SEALED_REPEATED_ACCESS",
                lock_sha256=lock_state.get("lock_sha256"),
                panel_id=panel.panel_id,
                panel_digest=panel.panel_digest,
                evaluated_checkpoints={},
                evidence_path=None,
                evidence_sha256=None,
                cold_rescore_verified=False,
                weights_mutated=False,
                per_job_scores={},
                paired_statistics={},
                defects=(f"SEALED_REPEATED_ACCESS:{cohort_id}",),
            )
            write_json_safe(out_path / "CONFIRMATION_REPORT.json", receipt.to_dict(), indent=2, atomic=True)
            return receipt

        # Verify every required checkpoint artifact exists on disk before loading
        evaluated_ckpts: dict[str, str] = {}
        missing_ckpts: list[str] = []
        for jid in req_ids:
            raw_p = checkpoint_paths.get(jid)
            if raw_p is None or not win_long_path(Path(raw_p)).exists():
                missing_ckpts.append(jid)
            else:
                evaluated_ckpts[jid] = _file_or_dir_sha256(Path(raw_p))

        if missing_ckpts:
            receipt = ConfirmationExecutionReceipt(
                campaign_id=str(campaign_id),
                cohort_id=str(cohort_id),
                status="DEFECTS_DETECTED",
                lock_sha256=lock_state.get("lock_sha256"),
                panel_id=panel.panel_id,
                panel_digest=panel.panel_digest,
                evaluated_checkpoints=evaluated_ckpts,
                evidence_path=None,
                evidence_sha256=None,
                cold_rescore_verified=False,
                weights_mutated=False,
                per_job_scores={},
                paired_statistics={},
                defects=(f"MISSING_CHECKPOINTS_FOR_CONFIRMATION:{missing_ckpts}",),
            )
            write_json_safe(out_path / "CONFIRMATION_REPORT.json", receipt.to_dict(), indent=2, atomic=True)
            return receipt

        if lock_state.get("confirmation_executed") and isinstance(lock_state.get("confirmation_receipt"), Mapping):
            prior_ckpts = dict(lock_state["confirmation_receipt"].get("evaluated_checkpoints", {}) or {})
            if prior_ckpts and prior_ckpts != evaluated_ckpts:
                lock.log_access(
                    accessor_id="gauntlet_confirmation",
                    cohort_id=cohort_id,
                    status="CONFIRM_COMMITMENT_MISMATCH",
                    allowed=False,
                    details={"prior_checkpoints": prior_ckpts, "actual_checkpoints": evaluated_ckpts},
                )
                receipt = ConfirmationExecutionReceipt(
                    campaign_id=str(campaign_id),
                    cohort_id=str(cohort_id),
                    status="CONFIRM_COMMITMENT_MISMATCH",
                    lock_sha256=lock_state.get("lock_sha256"),
                    panel_id=panel.panel_id,
                    panel_digest=panel.panel_digest,
                    evaluated_checkpoints=evaluated_ckpts,
                    evidence_path=None,
                    evidence_sha256=None,
                    cold_rescore_verified=False,
                    weights_mutated=False,
                    per_job_scores={},
                    paired_statistics={},
                    defects=("CONFIRM_COMMITMENT_MISMATCH:PARENT_CHECKPOINT_CHANGED",),
                )
                write_json_safe(out_path / "CONFIRMATION_REPORT.json", receipt.to_dict(), indent=2, atomic=True)
                return receipt

        cases_by_id = {c.case_id: c for c in panel.cases}
        prompts = [c.public_prompt for c in panel.cases]
        evidence_rows: list[dict[str, Any]] = []
        per_job_scores: dict[str, dict[str, Any]] = {}
        any_weights_mutated = False
        per_job_case_correct: dict[str, list[bool]] = {}

        for jid in req_ids:
            subj = checkpoint_loader(jid, Path(checkpoint_paths[jid]))
            pre_wsha = subj.weight_sha256() if hasattr(subj, "weight_sha256") else evaluated_ckpts[jid]
            if evaluator_fn is not None:
                raw_preds = list(evaluator_fn(jid, subj, panel.cases))
            elif hasattr(subj, "generate_batch"):
                raw_preds = list(subj.generate_batch(prompts))
            else:
                raise TypeError(f"loaded checkpoint subject for {jid!r} must implement generate_batch() or use evaluator_fn")
            post_wsha = subj.weight_sha256() if hasattr(subj, "weight_sha256") else evaluated_ckpts[jid]
            if pre_wsha is not None and post_wsha is not None and pre_wsha != post_wsha:
                any_weights_mutated = True

            if len(raw_preds) != len(panel.cases):
                raise ValueError(f"confirmation prediction count mismatch for {jid!r}: {len(raw_preds)} != {len(panel.cases)}")

            job_correct_vec: list[bool] = []
            exact_hits = 0
            for case, rp in zip(panel.cases, raw_preds):
                if isinstance(rp, PredictionOutput):
                    pred = rp
                elif isinstance(rp, Mapping):
                    pred = PredictionOutput(
                        raw_text=str(rp.get("raw_text", "")),
                        terminated_by_eos=bool(rp.get("terminated_by_eos", True)),
                        valid_utf8=bool(rp.get("valid_utf8", True)),
                        generated_bytes=int(rp.get("generated_bytes", len(str(rp.get("raw_text", "")).encode("utf-8", errors="replace")))),
                        confidence=rp.get("confidence"),
                    )
                else:
                    txt = str(rp)
                    pred = PredictionOutput(raw_text=txt, terminated_by_eos=True, valid_utf8=True, generated_bytes=len(txt.encode("utf-8")))
                ev = score_case_prediction(case, pred)
                exact_ok = bool(ev.exact_correct)
                exact_hits += int(exact_ok)
                job_correct_vec.append(exact_ok)
                row = ev.to_dict()
                row["job_id"] = jid
                row["checkpoint_sha256"] = evaluated_ckpts[jid]
                evidence_rows.append(row)

            per_job_case_correct[jid] = job_correct_vec
            n_cases = len(panel.cases)
            per_job_scores[jid] = {
                "checkpoint_sha256": evaluated_ckpts[jid],
                "exact_hits": exact_hits,
                "total_cases": n_cases,
                "exact_rate": round(float(exact_hits) / float(max(1, n_cases)), 6),
            }

        ev_path = out_path / "CONFIRM_EVIDENCE.jsonl"
        ev_text = "".join(dump_json_safe(r, indent=None) for r in evidence_rows)
        win_long_path(ev_path).write_text(ev_text, encoding="utf-8")
        ev_sha = sha256(ev_text.encode("utf-8")).hexdigest()

        # Independent cold rescore of every emitted line in CONFIRM_EVIDENCE.jsonl
        rescore_defects: list[str] = []
        cold_rows = [json.loads(ln) for ln in win_long_path(ev_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(cold_rows) != len(panel.cases) * len(req_ids):
            rescore_defects.append("COLD_RESCORE_ROW_COUNT_MISMATCH")
        for r in cold_rows:
            cid = str(r.get("case_id", ""))
            case = cases_by_id.get(cid)
            if case is None or case.prompt_sha256() != r.get("prompt_sha256"):
                rescore_defects.append(f"COLD_RESCORE_CASE_OR_PROMPT_MISMATCH:{cid}")
                break
            rescored = score_case_prediction(
                case,
                PredictionOutput(
                    raw_text=str(r.get("raw_prediction", "")),
                    terminated_by_eos=bool(r.get("terminated_by_eos", True)),
                ),
            )
            if bool(rescored.exact_correct) != bool(r.get("exact_correct")):
                rescore_defects.append(f"COLD_RESCORE_SCORE_MISMATCH:{cid}")
                break

        cold_ok = not rescore_defects and not any_weights_mutated
        if any_weights_mutated:
            rescore_defects.append("CONFIRMATION_WEIGHTS_MUTATED")

        paired_stats: dict[str, Any] = {}
        if control_arm and treatment_arm and job_arms and job_seeds:
            ctrl_jobs = [j for j in req_ids if job_arms.get(j) == control_arm]
            trt_jobs = [j for j in req_ids if job_arms.get(j) == treatment_arm]
            if ctrl_jobs and trt_jobs:
                ctrl_by_seed = {job_seeds[j]: j for j in ctrl_jobs if j in job_seeds}
                trt_by_seed = {job_seeds[j]: j for j in trt_jobs if j in job_seeds}
                common_seeds = sorted(set(ctrl_by_seed) & set(trt_by_seed))
                obs_list: list[PairedSeedObservation] = []
                p_vals: list[float] = []
                mcnemar_by_seed: dict[str, Any] = {}
                for idx_s, sk in enumerate(common_seeds):
                    cj = ctrl_by_seed[sk]
                    tj = trt_by_seed[sk]
                    mc = exact_mcnemar_test(per_job_case_correct[cj], per_job_case_correct[tj])
                    mcnemar_by_seed[f"{sk[0]}_{sk[1]}"] = mc
                    p_vals.append(float(mc["p_value"]))
                    obs_list.append(
                        PairedSeedObservation(
                            contrast_id="CONFIRM",
                            pair_id=f"pair_{idx_s}",
                            init_seed=int(sk[0]),
                            order_seed=int(sk[1]),
                            control_arm_id=str(control_arm),
                            treatment_arm_id=str(treatment_arm),
                            control_value=float(per_job_scores[cj]["exact_rate"]),
                            treatment_value=float(per_job_scores[tj]["exact_rate"]),
                        )
                    )
                if obs_list:
                    paired_stats["paired_seed_analysis"] = analyze_paired_seed_runs([o.to_dict() for o in obs_list])
                    paired_stats["bootstrap_families"] = bootstrap_paired_families(
                        [o.control_value for o in obs_list],
                        [o.treatment_value for o in obs_list],
                        resamples=400,
                    )
                    paired_stats["mcnemar_by_seed"] = mcnemar_by_seed
                    paired_stats["holm_bonferroni"] = holm_bonferroni_adjust(p_vals)

        status = "CONFIRMED" if cold_ok else "DEFECTS_DETECTED"
        prelim = ConfirmationExecutionReceipt(
            campaign_id=str(campaign_id),
            cohort_id=str(cohort_id),
            status=status,
            lock_sha256=lock_state.get("lock_sha256"),
            panel_id=panel.panel_id,
            panel_digest=panel.panel_digest,
            evaluated_checkpoints=evaluated_ckpts,
            evidence_path=str(ev_path),
            evidence_sha256=ev_sha,
            cold_rescore_verified=bool(not rescore_defects),
            weights_mutated=any_weights_mutated,
            per_job_scores=per_job_scores,
            paired_statistics=paired_stats,
            defects=tuple(rescore_defects),
        )
        rep_path = out_path / "CONFIRMATION_REPORT.json"
        write_json_safe(rep_path, prelim.to_dict(), indent=2, atomic=True)
        rep_sha = sha256(win_long_path(rep_path).read_bytes()).hexdigest()

        if cold_ok:
            lock.record_confirmation_execution(
                completed_job_ids=done_ids,
                confirmation_evidence_sha256=ev_sha,
                evaluated_checkpoints=evaluated_ckpts,
                cold_rescore_verified=True,
                panel_id=panel.panel_id,
                report_sha256=rep_sha,
                cohort_id=cohort_id,
            )

        lines = [
            f"# Independent Confirmation Report — `{campaign_id}` (`{cohort_id}`)",
            "",
            f"- **Status:** `{status}` | **Panel:** `{panel.panel_id}` (`{panel.panel_digest[:12]}`)",
            f"- **Cold Rescore Verified:** `{not rescore_defects}` | **Weights Mutated:** `{any_weights_mutated}`",
            f"- **Evidence SHA-256:** `{ev_sha}`",
            "",
            "| Job | Checkpoint SHA-256 | Exact / Total | Rate |",
            "|---|---|---:|---:|",
        ]
        for jid in sorted(per_job_scores):
            sc = per_job_scores[jid]
            lines.append(
                f"| `{jid}` | `{sc['checkpoint_sha256'][:12]}` | {sc['exact_hits']}/{sc['total_cases']} | {sc['exact_rate']:.4f} |"
            )
        win_long_path(out_path / "CONFIRMATION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return prelim

    @staticmethod
    def build_scientific_report(
        *,
        campaign_id: str,
        source_commit: str | None,
        obligation_report: Mapping[str, Any],
        qualification_verdicts: Sequence[Mapping[str, Any]] = (),
        checkpoint_evaluations: Sequence[Mapping[str, Any]] = (),
        comparison_report: Mapping[str, Any] | None = None,
        confirmation_receipt: Mapping[str, Any] | None = None,
        timing_breakdown: Mapping[str, Any] | None = None,
        out_dir: Path | str | None = None,
    ) -> dict[str, Any]:
        """Build an integrated Level-8 scientific report separating engineering, training, confirmation & obligations."""

        payload = {
            "schema": "anra-planthir-level8-scientific-report-v1",
            "campaign_id": str(campaign_id),
            "source_commit": str(source_commit) if source_commit is not None else None,
            "generated_utc": _utc_now(),
            "training_complete": bool(obligation_report.get("training_complete", False)),
            "scientifically_complete": bool(obligation_report.get("scientifically_complete", False)),
            "confirmation_executed": bool(
                isinstance(confirmation_receipt, Mapping)
                and confirmation_receipt.get("status") == "CONFIRMED"
                and confirmation_receipt.get("cold_rescore_verified") is True
            ),
            "obligation_report": dict(sanitize_for_json(obligation_report)),
            "qualification_verdicts": [dict(sanitize_for_json(v)) for v in qualification_verdicts],
            "checkpoint_evaluations": [dict(sanitize_for_json(v)) for v in checkpoint_evaluations],
            "comparison_report": dict(sanitize_for_json(comparison_report)) if comparison_report is not None else None,
            "confirmation_receipt": dict(sanitize_for_json(confirmation_receipt)) if confirmation_receipt is not None else None,
            "timing_breakdown": dict(sanitize_for_json(timing_breakdown)) if timing_breakdown is not None else None,
        }
        md_lines = [
            f"# Palantiri Level-8 Scientific Report — `{campaign_id}`",
            "",
            f"- **Training Complete:** `{payload['training_complete']}`",
            f"- **Scientifically Complete:** `{payload['scientifically_complete']}`",
            f"- **Confirmation Executed:** `{payload['confirmation_executed']}`",
            f"- **Unresolved Obligations:** `{obligation_report.get('unresolved_obligation_ids', [])}`",
            "",
            "## Scientific Obligations Summary",
            f"- Counts by status: `{obligation_report.get('counts_by_status', {})}`",
        ]
        if qualification_verdicts:
            md_lines.extend(["", "## GAUNTLET Pre-Training Qualification", ""])
            for q in qualification_verdicts:
                md_lines.append(f"- `{q.get('subject_id')}`: `{q.get('verdict')}` (failures=`{q.get('blocking_failures', [])}`)")
        if checkpoint_evaluations:
            md_lines.extend(["", "## GAUNTLET Checkpoint Evaluations", ""])
            for ce in checkpoint_evaluations:
                rp = ce.get("rating_profiles") if isinstance(ce.get("rating_profiles"), Mapping) else {}
                rp_str = ", ".join(
                    f"{k}={rp[k].get('rating')}"
                    for k in sorted(rp)
                    if isinstance(rp.get(k), Mapping) and rp[k].get("rating") is not None
                )
                md_lines.append(
                    f"- `{ce.get('subject_id')}` ({ce.get('stage')}): `passed={ce.get('passed')}`, score=`{ce.get('published_overall_score')}`"
                    + (f", profiles=[{rp_str}]" if rp_str else "")
                )
        if confirmation_receipt is not None:
            md_lines.extend(
                [
                    "",
                    "## Independent Confirmation",
                    f"- Status: `{confirmation_receipt.get('status')}` | Cold Rescore Verified: `{confirmation_receipt.get('cold_rescore_verified')}`",
                ]
            )
        if timing_breakdown is not None:
            md_lines.extend(
                [
                    "",
                    "## End-to-End 6-Phase Timing Breakdown",
                    f"- Wall seconds: `{timing_breakdown.get('total_wall_seconds')}` | Phases: `{timing_breakdown.get('phases_seconds')}`",
                ]
            )
        md_text = "\n".join(md_lines) + "\n"
        payload["markdown"] = md_text
        if out_dir is not None:
            op = Path(out_dir)
            write_json_safe(op / "SCIENTIFIC_REPORT.json", payload, indent=2, atomic=True)
            win_long_path(op / "SCIENTIFIC_REPORT.md").write_text(md_text, encoding="utf-8")
        return payload

    # ------------------------------------------------------------------
    # GAUNTLET v4.0 Native Live-GPU & Handoff Bundle Integration
    # ------------------------------------------------------------------

    @staticmethod
    def discover_v4_testers(
        *,
        stage: int | None = None,
        category: str | None = None,
    ) -> dict[str, Any]:
        """Discover curated GAUNTLET v4.0 testers read-only."""

        from gauntlet.v4 import GAUNTLET_V4_VERSION, list_v4_testers

        all_specs = list(list_v4_testers())
        cat_norm = str(category).strip().lower() if category is not None else None
        matched = []
        by_stage: dict[str, int] = {"0": 0, "1": 0, "2": 0}
        for spec in all_specs:
            d = spec.to_dict() if hasattr(spec, "to_dict") else dict(spec)
            s_key = str(d.get("stage", ""))
            by_stage[s_key] = by_stage.get(s_key, 0) + 1
            if stage is not None and int(d.get("stage", -1)) != int(stage):
                continue
            if cat_norm is not None and str(d.get("category", "")).strip().lower() != cat_norm:
                continue
            matched.append(d)

        return {
            "schema": "anra-planthir-gauntlet-v4-discovery-v1",
            "mutates_files": False,
            "gauntlet_v4_version": GAUNTLET_V4_VERSION,
            "total_tests": len(all_specs),
            "matched_count": len(matched),
            "by_stage": by_stage,
            "tests": matched,
        }

    @staticmethod
    def build_live_adapter(
        *,
        model_id: str,
        architecture_id: str,
        io_contract: Any,
        module: Any = None,
        device: str = "auto",
        batch_size: int = 32,
        generate_fn: Callable[[Sequence[str], int], Sequence[Any]] | None = None,
        score_choices_fn: Callable[[Sequence[str], Sequence[Sequence[str]]], Sequence[Mapping[str, float]]] | None = None,
        predict_actions_fn: Callable[[Sequence[str], tuple[str, ...]], Sequence[Any]] | None = None,
        predict_numeric_fn: Callable[[Sequence[str]], Sequence[Any]] | None = None,
        forward_logits_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        ablate_fn: Callable[..., Sequence[Any]] | None = None,
        stopping_diag_fn: Callable[..., Mapping[str, Any]] | None = None,
        training_metadata: Mapping[str, Any] | None = None,
        true_param_count: int | None = None,
        param_count_fn: Callable[[], int] | None = None,
        is_native_runtime: bool = False,
    ) -> Any:
        """Build a typed gauntlet.v4.LiveModelAdapter around a live CPU/GPU module or policy hook."""

        from gauntlet.v4 import LiveModelAdapter

        resolved_true_params: int | None = None
        if param_count_fn is not None:
            resolved_true_params = int(param_count_fn())
        elif true_param_count is not None:
            resolved_true_params = int(true_param_count)

        if is_native_runtime and resolved_true_params is None:
            raise ValueError(
                "NATIVE_ADAPTER_MISSING_TRUE_PARAM_COUNT: supply true_param_count or param_count_fn for native engines"
            )

        meta = dict(training_metadata or {})
        if resolved_true_params is not None:
            meta["actual_param_count"] = resolved_true_params
            meta["is_native_runtime"] = bool(is_native_runtime)
            if module is not None and callable(getattr(module, "parameters", None)):
                try:
                    meta["proxy_param_count"] = int(sum(int(p.numel()) for p in module.parameters()))
                except Exception:  # noqa: BLE001
                    pass

        contract = _coerce_v4_io_contract(io_contract)
        return LiveModelAdapter(
            model_id=str(model_id),
            architecture_id=str(architecture_id),
            io_contract=contract,
            module=module,
            device=device,
            batch_size=int(batch_size),
            generate_fn=generate_fn,
            score_choices_fn=score_choices_fn,
            predict_actions_fn=predict_actions_fn,
            predict_numeric_fn=predict_numeric_fn,
            forward_logits_fn=forward_logits_fn,
            ablate_fn=ablate_fn,
            stopping_diag_fn=stopping_diag_fn,
            training_metadata=meta,
        )

    @staticmethod
    def v4_report_to_diagnostics_payload(v4_report: Mapping[str, Any]) -> dict[str, Any]:
        """Separate GAUNTLET v4 ADAPTER_ERROR instrumentation failures from scientific FAIL findings."""

        findings: list[dict[str, Any]] = []
        adapter_errors: list[dict[str, Any]] = []

        for v in v4_report.get("verdicts", ()):
            status = str(v.get("status", ""))
            test_id = str(v.get("test_id", ""))
            rc = dict(v.get("root_cause") or {})
            if status == "ADAPTER_ERROR":
                adapter_errors.append(
                    {
                        "test_id": test_id,
                        "name": v.get("name"),
                        "stage": v.get("stage"),
                        "code": str(rc.get("code") or "ADAPTER_CONTRACT_ERROR"),
                        "subsystem": str(rc.get("subsystem") or "adapter"),
                        "detail": str(rc.get("detail") or v.get("reason") or ""),
                        "next_action": str(rc.get("next_action") or ""),
                        "g_corr_hint": v.get("g_corr_hint"),
                    }
                )
            elif status == "FAIL":
                action_code = str(v.get("g_corr_hint") or rc.get("code") or "")
                findings.append(
                    {
                        "finding_id": f"v4::{test_id}",
                        "evidence_ids": [test_id],
                        "action_code": action_code,
                        "target_layer": str(rc.get("subsystem", "unknown")),
                        "symptom": str(rc.get("detail") or v.get("reason") or ""),
                        "blocking": True,
                        "epistemic_status": "CONFIRMED_DEFECT",
                        "next_action": str(rc.get("next_action") or ""),
                        "value": v.get("value"),
                    }
                )

        return {
            "schema": "anra-planthir-gauntlet-v4-diagnostics-v1",
            "model_id": v4_report.get("model_id"),
            "stage": v4_report.get("stage"),
            "findings": findings,
            "adapter_errors": adapter_errors,
            "g_corr_hints": [f["action_code"] for f in findings if f["action_code"]],
            "has_adapter_error": bool(adapter_errors),
        }

    @staticmethod
    def run_v4_stage0_preflight(
        adapter: Any,
        *,
        dataset: Mapping[str, Any] | None = None,
        loss_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        weighted_loss_fn: Callable[[Sequence[float]], torch.Tensor] | None = None,
        train_step_fn: Callable[[str], torch.Tensor] | None = None,
        limits: Mapping[str, Any] | None = None,
        out_dir: Path | str | None = None,
        fail_fast: bool = True,
        tester_ids: Sequence[str] | None = None,
        causal_subject: Any = None,
        causal_mask_fn: Callable[[], Mapping[str, Any]] | None = None,
        require_causal_mask: bool = False,
    ) -> dict[str, Any]:
        """Execute GAUNTLET v4 Stage 0 pre-train gate (handshake, data, algorithm, architecture, causal leak)."""

        from gauntlet.v4 import run_stage0_preflight

        causal_gate: dict[str, Any] | None = None
        if causal_subject is not None or causal_mask_fn is not None or require_causal_mask:
            if causal_subject is not None:
                causal_gate = GauntletBridge.run_ivil_stage0_kill_gate(
                    causal_subject,
                    require_causal_mask=bool(require_causal_mask),
                    fail_fast=False,
                )
            elif causal_mask_fn is not None:
                cm_res = dict(causal_mask_fn())
                leak_val = float(cm_res.get("max_future_leak", float("nan")))
                ok_cm = (leak_val == leak_val) and leak_val <= 1e-6
                causal_gate = {
                    "passed": ok_cm,
                    "blocked_training": not ok_cm,
                    "causal_mask_status": "PASS" if ok_cm else "FAIL",
                    "max_future_leak": leak_val if (leak_val == leak_val) else None,
                    "kill_reasons": (
                        []
                        if ok_cm
                        else [f"CAUSAL_LEAKAGE_KILL:max_future_leak={leak_val!r} > 1e-6"]
                    ),
                }
            else:
                causal_gate = {
                    "passed": False,
                    "blocked_training": True,
                    "causal_mask_status": "UNSUPPORTED",
                    "kill_reasons": ["CAUSAL_MASK_UNVERIFIED:provide causal_subject or causal_mask_fn"],
                }

        if causal_gate is not None and not causal_gate["passed"] and fail_fast:
            raise RuntimeError(
                f"STAGE0_CAUSAL_LEAKAGE_GATE_FAILED: {'; '.join(causal_gate.get('kill_reasons', ()))}"
            )

        raw = run_stage0_preflight(
            adapter,
            dataset=dataset,
            loss_fn=loss_fn,
            weighted_loss_fn=weighted_loss_fn,
            train_step_fn=train_step_fn,
            limits=limits,
            out_dir=out_dir,
            fail_fast=bool(fail_fast),
            tester_ids=tester_ids,
        )
        enriched = _enrich_v4_report(raw)
        if causal_gate is not None:
            enriched["causal_leakage_gate"] = dict(sanitize_for_json(causal_gate))
            if not causal_gate["passed"]:
                enriched["preflight_passed"] = False
        return enriched

    @staticmethod
    def run_v4_stage1_checkpoint(
        adapter: Any,
        *,
        limits: Mapping[str, Any] | None = None,
        batch_size: int = 64,
        out_dir: Path | str | None = None,
        leaderboard_path: Path | str | None = None,
        per_job_leaderboard_dir: Path | str | None = None,
        tester_overrides: Mapping[str, Callable[..., Any]] | None = None,
        role: str | None = None,
        domain_axes: Mapping[str, float] | None = None,
        domain_axes_higher_is_better: Mapping[str, bool] | None = None,
        case_scores: Mapping[str, float] | None = None,
        score_higher_is_better: bool = True,
        continual_metrics: Mapping[str, float] | None = None,
    ) -> dict[str, Any]:
        """Execute GAUNTLET v4.1 Stage 1 live-GPU checkpoint evaluation without reloading weights."""

        from gauntlet.v4 import run_stage1_checkpoint

        from .discovery_scorecard import build_three_axis_scorecard

        resolved_lb = leaderboard_path
        if per_job_leaderboard_dir is not None:
            pj_dir = Path(per_job_leaderboard_dir)
            win_long_path(pj_dir).mkdir(parents=True, exist_ok=True)
            resolved_lb = pj_dir / "GAUNTLET_LEADERBOARD.jsonl"

        raw = run_stage1_checkpoint(
            adapter,
            limits=limits,
            batch_size=int(batch_size),
            out_dir=out_dir,
            leaderboard_path=resolved_lb,
            tester_overrides=tester_overrides,
            role=role,
            domain_axes=domain_axes,
            domain_axes_higher_is_better=domain_axes_higher_is_better,
            case_scores=case_scores,
            score_higher_is_better=score_higher_is_better,
            continual_metrics=continual_metrics,
        )
        enriched = _enrich_v4_report(raw)
        enriched["three_axis_scorecard"] = build_three_axis_scorecard(enriched)

        meta = getattr(adapter, "training_metadata", None) or {}
        if isinstance(meta, Mapping) and meta.get("actual_param_count") is not None:
            true_p = int(meta["actual_param_count"])
            proxy_p = meta.get("proxy_param_count")
            e01_val = None
            for v in enriched.get("verdicts") or ():
                if str(v.get("test_id")) == "E01":
                    e01_val = v.get("value")
                    break
            overridden = bool(proxy_p is not None and int(proxy_p) != true_p)
            enriched["native_param_audit"] = {
                "true_param_count": true_p,
                "proxy_param_count": int(proxy_p) if proxy_p is not None else None,
                "e01_reported_value": e01_val,
                "is_native_runtime": bool(meta.get("is_native_runtime", False)),
                "status": (
                    "E01_PROXY_PARAM_OVERRIDDEN_BY_TRUE_NATIVE_COUNT"
                    if overridden
                    else "PARAM_COUNT_MATCHED"
                ),
            }
        return enriched

    @staticmethod
    def run_v4_stage2_campaign(
        arm_reports: Sequence[Mapping[str, Any]],
        *,
        baseline_model_id: str | None = None,
        sealed_cases: Mapping[str, Any] | None = None,
        out_dir: Path | str | None = None,
        leaderboard_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Execute GAUNTLET v4.1 Stage 2 cross-arm integration, stats, and sealed confirmation."""

        from gauntlet.v4 import run_stage2_campaign

        raw = run_stage2_campaign(
            arm_reports,
            baseline_model_id=baseline_model_id,
            sealed_cases=sealed_cases,
            out_dir=out_dir,
            leaderboard_path=leaderboard_path,
        )
        return _enrich_v4_report(raw)

    @staticmethod
    def export_v4_handoff_bundle(
        out_path: Path | str,
        *,
        model_id: str,
        architecture_id: str,
        source_commit_sha: str,
        checkpoint_path: Path | str,
        io_contract: Any,
        loader_entrypoint: str,
        init_kwargs: Mapping[str, Any] | None = None,
        training_metadata: Mapping[str, Any] | None = None,
        snapshot_files: Sequence[Path | str] = (),
        as_zip: bool = True,
    ) -> dict[str, Any]:
        """Write a self-describing GAUNTLET v4 EVALUATION_HANDOFF_MANIFEST bundle or .zip archive."""

        from gauntlet.v4 import write_handoff_bundle

        contract = _coerce_v4_io_contract(io_contract)
        out = write_handoff_bundle(
            out_path,
            model_id=str(model_id),
            architecture_id=str(architecture_id),
            source_commit_sha=str(source_commit_sha),
            checkpoint_path=checkpoint_path,
            io_contract=contract,
            loader_entrypoint=str(loader_entrypoint),
            init_kwargs=init_kwargs,
            training_metadata=training_metadata,
            snapshot_files=snapshot_files,
            as_zip=bool(as_zip),
        )
        out_p = Path(out)
        digest = _file_or_dir_sha256(out_p)
        return {
            "schema": "anra-planthir-gauntlet-v4-bundle-export-v1",
            "bundle_path": str(out_p),
            "as_zip": bool(as_zip),
            "bundle_sha256": digest,
            "model_id": str(model_id),
            "architecture_id": str(architecture_id),
            "io_contract": contract.to_dict(),
        }

    @staticmethod
    def evaluate_v4_handoff_bundle(
        bundle_path: Path | str,
        *,
        out_dir: Path | str | None = None,
        device: str = "auto",
        batch_size: int = 32,
        leaderboard_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Load any GAUNTLET v4 handoff bundle/zip and evaluate Stage 1; surface load errors cleanly."""

        from gauntlet.v4 import AdapterContractError, load_handoff_bundle

        try:
            adapter = load_handoff_bundle(bundle_path, device=device, batch_size=int(batch_size))
        except AdapterContractError as exc:
            err_entry = {
                "test_id": "BUNDLE_LOAD",
                "name": "Handoff Bundle Load",
                "stage": 1,
                "category": "bundle",
                "status": "ADAPTER_ERROR",
                "metric_name": "score",
                "value": None,
                "ci95": None,
                "n": 0,
                "elapsed_ms": 0.0,
                "reason": exc.detail,
                "root_cause": {
                    "code": exc.code,
                    "subsystem": f"adapter@{exc.probe_name}",
                    "detail": exc.detail,
                    "next_action": "Fix EVALUATION_HANDOFF_MANIFEST.json, checkpoint SHA-256, or loader entrypoint.",
                },
                "g_corr_hint": f"FIX_ADAPTER_{exc.code}",
            }
            raw_err = {
                "schema": "gauntlet-v4-stage-report",
                "stage": 1,
                "model_id": Path(bundle_path).name,
                "architecture_id": "unknown",
                "device": str(device),
                "contract_kind": None,
                "elapsed_ms": 0.0,
                "counts": {"PASS": 0, "FAIL": 0, "NOT_APPLICABLE": 0, "ADAPTER_ERROR": 1},
                "preflight_passed": False,
                "verdicts": [err_entry],
                "case_outcomes": {},
                "training_metadata": {},
            }
            return _enrich_v4_report(raw_err)

        return GauntletBridge.run_v4_stage1_checkpoint(
            adapter,
            batch_size=int(batch_size),
            out_dir=out_dir,
            leaderboard_path=leaderboard_path,
        )

    @staticmethod
    def run_v95_stage0_gate(
        adapter: Any,
        cases: Sequence[Any],
        *,
        manifest: Any | None = None,
        fail_fast: bool = True,
    ) -> dict[str, Any]:
        """Run GAUNTLET V9.5 Stage 0 (panel health + adapter contract) through Palantiri custody."""

        from gauntlet.v95 import run_v95_stage0

        raw = run_v95_stage0(adapter, cases, manifest=manifest, fail_fast=bool(fail_fast))
        out = dict(sanitize_for_json(raw))
        adp = out.get("adapter_contract") or {}
        panel = out.get("panel_health") or {}
        if adp.get("adapter_errors"):
            cat = "ADAPTER_ERROR"
        elif panel.get("broken_reasons"):
            cat = "MODEL_FAIL"
        elif not out.get("passed"):
            cat = "INCOMPLETE_EVIDENCE"
        else:
            cat = "PASS"
        out["outcome_category"] = cat
        out["blocks_training"] = not bool(out.get("passed"))
        return out

    @staticmethod
    def run_v95_stage1_eval(
        adapter: Any,
        cases: Sequence[Any],
        *,
        manifest: Any | None = None,
        cache: Any | None = None,
        limits: Any | None = None,
        out_dir: Path | str | None = None,
        gpu_seconds: float | None = None,
        old_skill_before: Mapping[str, float] | None = None,
        old_skill_after: Mapping[str, float] | None = None,
        regrets_by_seed: Mapping[int, float] | None = None,
        has_controlled_sham: bool = False,
    ) -> dict[str, Any]:
        """Run GAUNTLET V9.5 Stage 1 hot-device evaluation preserving no-cross-task-average semantics."""

        from gauntlet.v95 import run_v95_stage1

        raw = run_v95_stage1(
            adapter,
            cases,
            manifest=manifest,
            cache=cache,
            limits=limits,
            out_dir=out_dir,
            gpu_seconds=gpu_seconds,
            old_skill_before=old_skill_before,
            old_skill_after=old_skill_after,
            regrets_by_seed=regrets_by_seed,
            has_controlled_sham=bool(has_controlled_sham),
        )
        out = dict(sanitize_for_json(raw))
        out["no_cross_task_average"] = True
        return out

    @staticmethod
    def cold_rescore_v95_bundle(
        bundle_dir: Path | str,
        cases: Sequence[Any],
        *,
        expected_manifest: Any | None = None,
        limits: Any | None = None,
    ) -> dict[str, Any]:
        """Independently cold-rescore a GAUNTLET V9.5 RAW_PREDICTIONS.json bundle."""

        from gauntlet.v95 import cold_rescore_bundle

        return dict(
            sanitize_for_json(
                cold_rescore_bundle(
                    bundle_dir,
                    cases,
                    expected_manifest=expected_manifest,
                    limits=limits,
                )
            )
        )

    @staticmethod
    def run_v95_stage2_comparison(
        arm_results: Sequence[Mapping[str, Any]],
        *,
        baseline_arm_id: str | None = None,
        out_dir: Path | str | None = None,
        include_worked_example: bool = True,
    ) -> dict[str, Any]:
        """Run GAUNTLET V9.5 Stage 2 cross-arm comparison (enforces 2-cent per-seed guard)."""

        from gauntlet.v95 import run_v95_stage2

        return dict(
            sanitize_for_json(
                run_v95_stage2(
                    arm_results,
                    baseline_arm_id=baseline_arm_id,
                    out_dir=out_dir,
                    include_worked_example=bool(include_worked_example),
                )
            )
        )

    @staticmethod
    def discover_ivil_probes(
        *,
        category: str | None = None,
    ) -> dict[str, Any]:
        """Discover GAUNTLET IVIL v2.0 first-principles probes and AGI primitives read-only."""

        from gauntlet.ivil import (
            AGI_PRIMITIVES,
            GAUNTLET_IVIL_VERSION,
            IVIL_PROBE_SPECS,
        )

        cat_norm = category.strip().lower() if isinstance(category, str) and category.strip() else None
        probes: list[dict[str, Any]] = []
        for spec, _ in IVIL_PROBE_SPECS:
            pillar = str(getattr(spec, "pillar", "")).lower()
            if cat_norm is not None and pillar != cat_norm:
                continue
            probes.append(
                {
                    "probe_id": str(spec.probe_id),
                    "pillar": str(getattr(spec, "pillar", "")),
                    "name": str(spec.name),
                    "description": str(getattr(spec, "description", "")),
                }
            )
        return {
            "schema": "anra-planthir-gauntlet-ivil-discovery-v1",
            "gauntlet_ivil_version": str(GAUNTLET_IVIL_VERSION),
            "total_probes": len(IVIL_PROBE_SPECS),
            "matched_count": len(probes),
            "agi_primitives": list(AGI_PRIMITIVES),
            "probes": probes,
        }

    @staticmethod
    def calibrate_ivil() -> dict[str, Any]:
        """Run GAUNTLET IVIL v2.0 self-calibration across all registered probes."""

        from gauntlet.ivil import run_ivil_self_calibration

        return dict(sanitize_for_json(run_ivil_self_calibration()))

    @staticmethod
    def run_ivil_discovery(
        subjects: Sequence[Any],
        *,
        probe_ids: Sequence[str] | None = None,
        out_dir: Path | str | None = None,
        run_cross_runtime: bool = True,
        batch_sizes: Sequence[int] = (1, 8, 64, 512, 4096),
        bench_repeats: int = 5,
    ) -> dict[str, Any]:
        """Run GAUNTLET IVIL v2.0 suite with honest routing_summary separating ADAPTER_ERROR from model failures."""

        from gauntlet.ivil import GAUNTLET_IVIL_VERSION, run_ivil_suite

        raw = run_ivil_suite(
            subjects,
            probe_ids=probe_ids,
            out_dir=out_dir,
            run_cross_runtime=bool(run_cross_runtime),
            batch_sizes=tuple(int(b) for b in batch_sizes),
            bench_repeats=int(bench_repeats),
        )
        rep = dict(sanitize_for_json(raw))

        adapter_errors: list[dict[str, Any]] = []
        for sr in rep.get("subjects") or ():
            sid = str((sr.get("identity") or {}).get("subject_id") or "")
            for pr in sr.get("probes") or ():
                if str(pr.get("status")) == "ADAPTER_ERROR":
                    rc = dict(pr.get("root_cause") or {})
                    adapter_errors.append(
                        {
                            "subject_id": sid,
                            "probe_id": str(pr.get("probe_id") or ""),
                            "error_class": str(rc.get("error_class") or "RUNTIME_EXECUTION_FAILURE"),
                            "code": str(rc.get("code") or "ADAPTER_ERROR"),
                            "detail": str(rc.get("detail") or pr.get("reason") or ""),
                        }
                    )

        agi = dict(rep.get("agi_discovery") or {})
        bottlenecks_by_subject: dict[str, dict[str, Any]] = {}
        for sid, bn in dict(agi.get("bottlenecks") or {}).items():
            bn_d = dict(bn or {})
            bottlenecks_by_subject[str(sid)] = {
                "earliest_stage_index": bn_d.get("earliest_stage_index"),
                "earliest_stage_name": bn_d.get("earliest_stage_name"),
                "failing_probes": list(bn_d.get("failing_probes") or ()),
                "root_codes": list(bn_d.get("root_codes") or ()),
                "recommended_mutations": list(bn_d.get("recommended_mutations") or ()),
            }

        artifact_files = dict(rep.get("output_paths") or {})
        rep["gauntlet_ivil_version"] = str(rep.get("gauntlet_ivil_version") or GAUNTLET_IVIL_VERSION)
        rep["routing_summary"] = {
            "schema": "anra-planthir-ivil-routing-v1",
            "totals": dict(rep.get("totals") or {}),
            "adapter_errors": adapter_errors,
            "has_adapter_error": bool(adapter_errors),
            "bottlenecks_by_subject": bottlenecks_by_subject,
            "shared_frontier_blind_spots": dict(agi.get("shared_frontier_blind_spots") or {}),
            "donor_hybrid_proposals": list(agi.get("donor_hybrid_proposals") or ()),
            "artifact_files": artifact_files,
        }
        return rep

    @staticmethod
    def compile_ivil_hybrid_plan(
        ivil_report: Mapping[str, Any],
        *,
        source_commit: str,
        protocol_sha256: str,
        require_mechanistic_proof: bool = True,
        reject_on_adapter_error: bool = True,
    ) -> dict[str, Any]:
        """Compile evidence-gated Level-9 hybridization plans from a GAUNTLET IVIL v2.0 report."""

        from .native_runtime import compile_ivil_hybrid_plan as _compile_plan

        return _compile_plan(
            ivil_report,
            source_commit=source_commit,
            protocol_sha256=protocol_sha256,
            require_mechanistic_proof=require_mechanistic_proof,
            reject_on_adapter_error=reject_on_adapter_error,
        )

    @staticmethod
    def run_ivil_stage0_kill_gate(
        subject: Any,
        *,
        require_causal_mask: bool = True,
        fail_fast: bool = False,
    ) -> dict[str, Any]:
        """Run mandatory GAUNTLET IVIL v3.0 Stage-0 causal-leakage & calculus kill gate."""

        from dataclasses import asdict, is_dataclass

        from gauntlet.ivil import run_ivil_stage0_kill_gate as _run_gate

        rep = _run_gate(
            subject,
            require_causal_mask=bool(require_causal_mask),
            fail_fast=bool(fail_fast),
        )
        if hasattr(rep, "to_dict"):
            raw = rep.to_dict()
        elif is_dataclass(rep):
            raw = asdict(rep)
        else:
            raw = dict(rep)
        return dict(sanitize_for_json(raw))

    @staticmethod
    def assess_ivil_horizon(
        param_count: int,
        training_steps: int | None,
        *,
        examples_seen: int | None = None,
    ) -> dict[str, Any]:
        """Evaluate GAUNTLET IVIL v3.0 training horizon adequacy (flags undertrained regimes)."""

        from gauntlet.ivil import assess_training_horizon_adequacy

        return dict(
            sanitize_for_json(
                assess_training_horizon_adequacy(
                    int(param_count),
                    None if training_steps is None else int(training_steps),
                    examples_seen=None if examples_seen is None else int(examples_seen),
                )
            )
        )

    @staticmethod
    def aggregate_ivil_multiseed(
        arm_seed_reports: Mapping[str, Sequence[Mapping[str, Any]]],
        *,
        min_seeds: int = 3,
        out_dir: Path | str | None = None,
    ) -> dict[str, Any]:
        """Aggregate multi-seed IVIL v3.0 reports with 95% Student-t CIs and power classification."""

        from gauntlet.ivil import aggregate_multiseed_ivil_reports

        return dict(
            sanitize_for_json(
                aggregate_multiseed_ivil_reports(
                    arm_seed_reports,
                    min_seeds=int(min_seeds),
                    out_dir=out_dir,
                )
            )
        )

    @staticmethod
    def validate_ivil_subject_hooks(subject: Any) -> dict[str, Any]:
        """Fast Stage-0 dry-run validator executing attached IvilSubject hooks to catch ADAPTER_ERROR early."""

        from gauntlet.ivil import IVIL_PROBE_SPECS, IvilStatus, execute_ivil_probe

        hook_errors: list[dict[str, Any]] = []
        probe_statuses: dict[str, str] = {}
        checked_count = 0
        unsupported_count = 0

        for spec, fn in IVIL_PROBE_SPECS:
            res = execute_ivil_probe(spec, fn, subject)
            st = res.status.value
            probe_statuses[str(spec.probe_id)] = st
            if res.status == IvilStatus.UNSUPPORTED:
                unsupported_count += 1
                continue
            checked_count += 1
            if res.status == IvilStatus.ADAPTER_ERROR:
                rc = dict(res.root_cause or {})
                hook_errors.append(
                    {
                        "probe_id": str(spec.probe_id),
                        "code": str(rc.get("code") or "ADAPTER_ERROR"),
                        "error_class": str(rc.get("error_class") or "ADAPTER_CONTRACT_FAILURE"),
                        "detail": str(rc.get("detail") or res.reason or ""),
                        "remediation": (
                            f"Fix hook return schema/types for {spec.probe_id} before starting training."
                        ),
                    }
                )

        passed = len(hook_errors) == 0
        return dict(
            sanitize_for_json(
                {
                    "schema": "anra-planthir-ivil-hook-validation-v1",
                    "passed": passed,
                    "status": "HOOKS_VALID" if passed else "HOOK_SCHEMA_DEFECT",
                    "subject_id": str(getattr(subject, "subject_id", "unknown")),
                    "checked_probe_count": checked_count,
                    "unsupported_probe_count": unsupported_count,
                    "adapter_error_count": len(hook_errors),
                    "hook_errors": hook_errors,
                    "probe_statuses": probe_statuses,
                }
            )
        )

    @staticmethod
    def diagnostic_probe_context(
        model: Any,
        *,
        optimizer: Any = None,
        scaler: Any = None,
        free_vram: bool = False,
    ) -> Any:
        """Temporarily disable gradient checkpointing during tiny diagnostic probes and optionally free VRAM."""

        import gc
        from contextlib import contextmanager

        @contextmanager
        def _ctx():
            saved_attrs: list[tuple[str, Any]] = []
            for attr in ("grad_checkpointing", "gradient_checkpointing", "use_checkpoint"):
                if hasattr(model, attr):
                    val = getattr(model, attr)
                    if isinstance(val, bool):
                        saved_attrs.append((attr, val))
                        setattr(model, attr, False)
            used_disable_fn = False
            if callable(getattr(model, "gradient_checkpointing_disable", None)):
                try:
                    model.gradient_checkpointing_disable()
                    used_disable_fn = True
                except Exception:  # noqa: BLE001
                    pass
            if free_vram:
                del_opt = optimizer is not None or scaler is not None
                if del_opt:
                    gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            try:
                yield model
            finally:
                for attr, orig_val in saved_attrs:
                    setattr(model, attr, orig_val)
                if used_disable_fn and callable(getattr(model, "gradient_checkpointing_enable", None)):
                    try:
                        model.gradient_checkpointing_enable()
                    except Exception:  # noqa: BLE001
                        pass

        return _ctx()

    @staticmethod
    def preflight_all_variants(
        variants: Sequence[Mapping[str, Any]],
        *,
        fail_fast: bool = True,
    ) -> dict[str, Any]:
        """Deduplicate and smoke-test every unique (arch, grad_checkpointing, sham_mode, max_tier) variant."""

        seen: set[tuple[Any, ...]] = set()
        results: list[dict[str, Any]] = []
        failed_variants: list[str] = []

        for idx, spec in enumerate(variants):
            key = (
                str(spec.get("arch", f"var_{idx}")),
                bool(spec.get("grad_checkpointing", False)),
                bool(spec.get("sham_mode", False)),
                spec.get("max_tier"),
            )
            if key in seen:
                continue
            seen.add(key)
            vid = f"{key[0]}|gc={int(key[1])}|sham={int(key[2])}|tier={key[3]}"
            smoke_fn = spec.get("smoke_fn")
            ivil_subj = spec.get("ivil_subject")
            entry: dict[str, Any] = {
                "variant_id": vid,
                "arch": key[0],
                "grad_checkpointing": key[1],
                "sham_mode": key[2],
                "max_tier": key[3],
                "passed": True,
                "errors": [],
            }
            if callable(smoke_fn):
                try:
                    smoke_res = smoke_fn()
                    if isinstance(smoke_res, Mapping) and smoke_res.get("passed") is False:
                        entry["passed"] = False
                        entry["errors"].append(f"smoke_failed:{smoke_res}")
                except Exception as exc:  # noqa: BLE001
                    entry["passed"] = False
                    entry["errors"].append(f"{type(exc).__name__}:{exc}")
            if ivil_subj is not None:
                hv = GauntletBridge.validate_ivil_subject_hooks(ivil_subj)
                entry["ivil_hook_check"] = hv
                if not hv["passed"]:
                    entry["passed"] = False
                    entry["errors"].append(f"ivil_hook_errors:{hv['adapter_error_count']}")
            results.append(entry)
            if not entry["passed"]:
                failed_variants.append(vid)
                if fail_fast:
                    raise RuntimeError(f"VARIANT_PREFLIGHT_FAILED: {vid} -> {entry['errors']}")

        passed = len(failed_variants) == 0
        return {
            "schema": "anra-planthir-variant-preflight-v1",
            "passed": passed,
            "status": "ALL_VARIANTS_VERIFIED" if passed else "VARIANT_PREFLIGHT_FAILED",
            "unique_variant_count": len(results),
            "failed_variants": failed_variants,
            "variants": results,
        }

    @staticmethod
    def merge_stage1_leaderboards(
        leaderboard_paths: Sequence[Path | str],
        out_path: Path | str,
    ) -> dict[str, Any]:
        """Race-free Stage-2 merge of per-job Stage-1 `GAUNTLET_LEADERBOARD.jsonl` files."""

        lines: list[str] = []
        source_files: list[str] = []
        for raw_p in leaderboard_paths:
            lp = win_long_path(Path(raw_p))
            if not lp.is_file():
                continue
            source_files.append(str(raw_p))
            for line in lp.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    lines.append(line.strip())
        dest = Path(out_path)
        win_long_path(dest).parent.mkdir(parents=True, exist_ok=True)
        win_long_path(dest).write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
        return {
            "schema": "anra-planthir-leaderboard-merge-v1",
            "passed": True,
            "merged_count": len(lines),
            "source_file_count": len(source_files),
            "out_path": str(dest),
        }


__all__ = [
    "CONFIRMATION_EVIDENCE_SCHEMA",
    "CORRECTIVE_PLAN_SCHEMA",
    "ConfirmationExecutionReceipt",
    "GAUNTLET_BRIDGE_SCHEMA",
    "GauntletBridge",
    "GauntletQualificationVerdict",
    "PreregisteredCorrectiveRule",
]
