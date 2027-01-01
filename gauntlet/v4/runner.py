"""Live-GPU 3-stage runner with shared LiveEvalContext, prediction cache, and crash/OOM isolation."""

from __future__ import annotations

import json
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from gauntlet.contracts import serialize_json
from gauntlet.v4.io_contract import (
    NATIVE_KV_RENDERER,
    AdapterContractError,
    IOContractKind,
    LiveModelAdapter,
    PromptRenderer,
    StatisticalComputationError,
    StructuredTaskCase,
    VerdictStatus,
    strict_parse_and_score,
)
from gauntlet.v4.scorecard import write_gpu_scorecard
from gauntlet.v4.testers import (
    TESTERS_BY_ID,
    V4_TESTER_SPECS,
    TesterSpec,
    TesterVerdict,
)


def _is_oom_error(exc: BaseException) -> bool:
    if hasattr(torch.cuda, "OutOfMemoryError") and isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


@dataclass
class LiveEvalContext:
    """Shared per-checkpoint evaluation context avoiding redundant forward passes."""

    adapter: LiveModelAdapter | None = None
    dataset: Mapping[str, Any] | None = None
    loss_fn: Callable[[torch.Tensor], torch.Tensor] | None = None
    weighted_loss_fn: Callable[[Sequence[float]], torch.Tensor] | None = None
    train_step_fn: Callable[[str], torch.Tensor] | None = None
    arm_reports: Sequence[Mapping[str, Any]] = ()
    baseline_model_id: str | None = None
    sealed_cases: Mapping[str, Any] | None = None
    limits: Mapping[str, Any] = field(default_factory=dict)
    comparisons_path: Path | None = None
    initial_digest: str | None = None
    initial_digest_error: BaseException | None = None
    _cache: dict[tuple[str, str], list[Any]] = field(default_factory=dict)
    eval_case_counts: dict[str, int] = field(default_factory=dict)
    eval_latencies_ms: dict[str, float] = field(default_factory=dict)
    case_outcomes: dict[str, bool] = field(default_factory=dict)
    case_scores: dict[str, float] = field(default_factory=dict)
    domain_axes: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.initial_digest is None and self.adapter is not None:
            try:
                self.initial_digest = self.adapter.get_parameter_digest()
            except Exception as exc:  # noqa: BLE001 - intentional isolation boundary for user adapter digest hook
                self.initial_digest_error = exc

    @property
    def native_renderer(self) -> PromptRenderer:
        if self.adapter is not None:
            return PromptRenderer(self.adapter.io_contract.native_renderer_id)
        return NATIVE_KV_RENDERER

    def predict_cached(
        self,
        panel_key: str,
        cases: Sequence[StructuredTaskCase],
        renderer: PromptRenderer,
    ) -> list[Any]:
        if self.adapter is None:
            raise AdapterContractError("NO_ADAPTER", "Cannot evaluate tasks without an adapter")
        ckey = (str(panel_key), str(renderer.renderer_id))
        if ckey not in self._cache:
            t0 = time.perf_counter()
            outs = self.adapter.predict_batch(cases, renderer=renderer)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self._cache[ckey] = outs
            self.eval_case_counts[f"{ckey[0]}::{ckey[1]}"] = len(cases)
            self.eval_latencies_ms[f"{ckey[0]}::{ckey[1]}"] = dt_ms
            for c, raw in zip(cases, outs):
                if self.adapter.io_contract.kind == IOContractKind.NUMERIC_READOUT and c.value_kind != "numeric":
                    continue
                try:
                    parsed = strict_parse_and_score(raw, c, contract=self.adapter.io_contract)
                    self.case_outcomes[f"{c.family}::{c.case_id}::{ckey[1]}"] = bool(parsed["correct"])
                except AdapterContractError:
                    pass
        return self._cache[ckey]


def _execute_tester_isolated(
    spec: TesterSpec,
    fn: Callable[[TesterSpec, LiveEvalContext], TesterVerdict],
    ctx: LiveEvalContext,
) -> TesterVerdict:
    """Execute one tester with strict 4-state crash and CUDA OOM isolation."""
    t0 = time.perf_counter()
    if (
        spec.applicable_contracts is not None
        and ctx.adapter is not None
        and ctx.adapter.io_contract.kind not in spec.applicable_contracts
    ):
        return TesterVerdict(
            test_id=spec.test_id,
            name=spec.name,
            stage=spec.stage,
            category=spec.category,
            status=VerdictStatus.NOT_APPLICABLE,
            metric_name="score",
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            reason=f"Contract {ctx.adapter.io_contract.kind.value!r} not in {[c.value for c in spec.applicable_contracts]}",
        )
    try:
        verdict = fn(spec, ctx)
        dt = round((time.perf_counter() - t0) * 1000.0, 3)
        return TesterVerdict(
            test_id=verdict.test_id,
            name=verdict.name,
            stage=verdict.stage,
            category=verdict.category,
            status=verdict.status,
            metric_name=verdict.metric_name,
            value=verdict.value,
            ci95=verdict.ci95,
            n=verdict.n,
            elapsed_ms=dt,
            reason=verdict.reason,
            root_cause=verdict.root_cause,
            submetrics=verdict.submetrics,
            g_corr_hint=verdict.g_corr_hint,
        )
    except AdapterContractError as exc:
        dt = round((time.perf_counter() - t0) * 1000.0, 3)
        return TesterVerdict(
            test_id=spec.test_id,
            name=spec.name,
            stage=spec.stage,
            category=spec.category,
            status=VerdictStatus.ADAPTER_ERROR,
            metric_name="score",
            elapsed_ms=dt,
            reason=exc.detail,
            root_cause={"code": exc.code, "subsystem": f"adapter@{exc.probe_name}", "detail": exc.detail, "next_action": "Fix adapter IOContract / device / output schema."},
            g_corr_hint=f"FIX_ADAPTER_{exc.code}",
        )
    except StatisticalComputationError as exc:
        dt = round((time.perf_counter() - t0) * 1000.0, 3)
        return TesterVerdict(
            test_id=spec.test_id,
            name=spec.name,
            stage=spec.stage,
            category=spec.category,
            status=VerdictStatus.ADAPTER_ERROR,
            metric_name="score",
            elapsed_ms=dt,
            reason=exc.detail,
            root_cause={
                "code": exc.code,
                "error_class": "STATISTICAL_IMPLEMENTATION_FAILURE",
                "subsystem": "statistics",
                "detail": exc.detail,
                "next_action": "Fix numerical stability in the statistical implementation (do NOT reduce batch size or blame the model).",
                "context": exc.context,
            },
            g_corr_hint="FIX_STATISTICAL_IMPLEMENTATION",
        )
    except ArithmeticError as exc:
        dt = round((time.perf_counter() - t0) * 1000.0, 3)
        tb_tail = "".join(traceback.format_exception_only(type(exc), exc)).strip()
        return TesterVerdict(
            test_id=spec.test_id,
            name=spec.name,
            stage=spec.stage,
            category=spec.category,
            status=VerdictStatus.ADAPTER_ERROR,
            metric_name="score",
            elapsed_ms=dt,
            reason=tb_tail,
            root_cause={
                "code": "STATISTICAL_COMPUTATION_ERROR",
                "error_class": "STATISTICAL_IMPLEMENTATION_FAILURE",
                "subsystem": "statistics",
                "detail": tb_tail,
                "next_action": "Fix numerical overflow/precision in the statistical calculation (do NOT reduce batch size or blame the model).",
            },
            g_corr_hint="FIX_STATISTICAL_IMPLEMENTATION",
        )
    except Exception as exc:  # noqa: BLE001 - intentional per-tester crash/OOM isolation into ADAPTER_ERROR
        is_oom = _is_oom_error(exc)
        if is_oom and torch.cuda.is_available():
            torch.cuda.empty_cache()
        code = "CUDA_OOM" if is_oom else "TESTER_RUNTIME_EXCEPTION"
        error_class = "GPU_MEMORY_FAILURE" if is_oom else "RUNTIME_EXECUTION_FAILURE"
        subsystem = "gpu_memory" if is_oom else "runtime_execution"
        next_action = (
            "Reduce batch size or free CUDA VRAM, then retry."
            if is_oom
            else "Inspect the failing runtime traceback and error context (this is NOT a CUDA OOM failure)."
        )
        dt = round((time.perf_counter() - t0) * 1000.0, 3)
        tb_tail = "".join(traceback.format_exception_only(type(exc), exc)).strip()
        return TesterVerdict(
            test_id=spec.test_id,
            name=spec.name,
            stage=spec.stage,
            category=spec.category,
            status=VerdictStatus.ADAPTER_ERROR,
            metric_name="score",
            elapsed_ms=dt,
            reason=tb_tail,
            root_cause={
                "code": code,
                "error_class": error_class,
                "subsystem": subsystem,
                "detail": tb_tail,
                "next_action": next_action,
            },
            g_corr_hint=f"RESOLVE_{code}",
        )


def _summarize_verdicts(verdicts: Sequence[TesterVerdict]) -> dict[str, int]:
    counts = {s.value: 0 for s in VerdictStatus}
    for v in verdicts:
        counts[v.status.value] = counts.get(v.status.value, 0) + 1
    return counts


def _build_stage_report(
    *,
    stage: int,
    model_id: str,
    architecture_id: str,
    device: str,
    contract_kind: str | None,
    verdicts: Sequence[TesterVerdict],
    ctx: LiveEvalContext,
    elapsed_ms: float,
    role: str | None = None,
    domain_axes: Mapping[str, float] | None = None,
    domain_axes_higher_is_better: Mapping[str, bool] | None = None,
    case_scores: Mapping[str, float] | None = None,
    score_higher_is_better: bool = True,
    continual_metrics: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    counts = _summarize_verdicts(verdicts)
    has_blocking = counts["FAIL"] > 0 or counts["ADAPTER_ERROR"] > 0
    failure_summary = [
        f"{v.test_id}:{(v.root_cause or {}).get('code', v.status.value)}:{((v.root_cause or {}).get('detail') or v.reason or '')[:120]}"
        for v in verdicts
        if v.status in (VerdictStatus.FAIL, VerdictStatus.ADAPTER_ERROR)
    ]
    rep: dict[str, Any] = {
        "schema": "gauntlet-v4-stage-report",
        "stage": stage,
        "generated_at": datetime.now(UTC).isoformat(),
        "model_id": model_id,
        "architecture_id": architecture_id,
        "device": device,
        "contract_kind": contract_kind,
        "elapsed_ms": round(elapsed_ms, 2),
        "counts": counts,
        "preflight_passed": not has_blocking,
        "failure_summary": failure_summary,
        "verdicts": [v.to_dict() for v in verdicts],
        "case_outcomes": dict(ctx.case_outcomes),
        "training_metadata": dict(ctx.adapter.training_metadata) if ctx.adapter is not None else {},
    }
    if role is not None:
        rep["role"] = str(role)
    merged_axes = dict(domain_axes) if domain_axes is not None else dict(ctx.domain_axes)
    if merged_axes:
        rep["domain_axes"] = merged_axes
    if domain_axes_higher_is_better is not None:
        rep["domain_axes_higher_is_better"] = dict(domain_axes_higher_is_better)
    merged_scores = dict(case_scores) if case_scores is not None else dict(ctx.case_scores)
    if merged_scores:
        rep["case_scores"] = merged_scores
        rep["score_higher_is_better"] = bool(score_higher_is_better)
    if continual_metrics is not None:
        rep["continual_metrics"] = dict(continual_metrics)
    return rep


def run_stage0_preflight(
    adapter: LiveModelAdapter | None = None,
    *,
    dataset: Mapping[str, Any] | None = None,
    loss_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    weighted_loss_fn: Callable[[Sequence[float]], torch.Tensor] | None = None,
    train_step_fn: Callable[[str], torch.Tensor] | None = None,
    limits: Mapping[str, Any] | None = None,
    out_dir: str | Path | None = None,
    fail_fast: bool = False,
    tester_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Stage 0 (Pre-train): Fast CUDA 3-probe handshake + Data (D) + Algorithm (L) + Arch (A01-A02)."""
    t0 = time.perf_counter()
    ctx = LiveEvalContext(
        adapter=adapter,
        dataset=dataset,
        loss_fn=loss_fn,
        weighted_loss_fn=weighted_loss_fn,
        train_step_fn=train_step_fn,
        limits=dict(limits or {}),
    )
    verdicts: list[TesterVerdict] = []
    wanted = set(tester_ids) if tester_ids is not None else None
    for spec, fn in V4_TESTER_SPECS:
        if spec.stage != 0:
            continue
        if wanted is not None and spec.test_id not in wanted:
            continue
        v = _execute_tester_isolated(spec, fn, ctx)
        verdicts.append(v)
        if fail_fast and v.status in (VerdictStatus.FAIL, VerdictStatus.ADAPTER_ERROR):
            break

    rep = _build_stage_report(
        stage=0,
        model_id=adapter.model_id if adapter else "stage0_preflight",
        architecture_id=adapter.architecture_id if adapter else "none",
        device=str(adapter.expected_device) if adapter else "cpu",
        contract_kind=adapter.io_contract.kind.value if adapter else None,
        verdicts=verdicts,
        ctx=ctx,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )
    if out_dir is not None:
        paths = write_gpu_scorecard(rep, out_dir)
        rep["scorecard_paths"] = {k: str(v) for k, v in paths.items()}
    return rep


def run_stage1_checkpoint(
    adapter: LiveModelAdapter,
    *,
    limits: Mapping[str, Any] | None = None,
    batch_size: int | None = None,
    out_dir: str | Path | None = None,
    leaderboard_path: str | Path | None = None,
    tester_overrides: Mapping[str, Callable[[TesterSpec, LiveEvalContext], TesterVerdict]] | None = None,
    role: str | None = None,
    domain_axes: Mapping[str, float] | None = None,
    domain_axes_higher_is_better: Mapping[str, bool] | None = None,
    case_scores: Mapping[str, float] | None = None,
    score_higher_is_better: bool = True,
    continual_metrics: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Stage 1 (Live GPU Checkpoint): Integrity, Architecture ablation/halting, Cognition (C01-C11), Efficiency."""
    t0 = time.perf_counter()
    if batch_size is not None:
        adapter.batch_size = max(1, int(batch_size))
    resolved_axes = dict(domain_axes) if domain_axes is not None else (adapter.get_domain_axes() or {})
    ctx = LiveEvalContext(adapter=adapter, limits=dict(limits or {}), domain_axes=resolved_axes)
    overrides = dict(tester_overrides or {})
    verdicts: list[TesterVerdict] = []
    for spec, fn in V4_TESTER_SPECS:
        if spec.stage != 1:
            continue
        chosen_fn = overrides.get(spec.test_id, fn)
        verdicts.append(_execute_tester_isolated(spec, chosen_fn, ctx))

    rep = _build_stage_report(
        stage=1,
        model_id=adapter.model_id,
        architecture_id=adapter.architecture_id,
        device=str(adapter.expected_device),
        contract_kind=adapter.io_contract.kind.value,
        verdicts=verdicts,
        ctx=ctx,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        role=role,
        domain_axes=resolved_axes or None,
        domain_axes_higher_is_better=domain_axes_higher_is_better,
        case_scores=case_scores,
        score_higher_is_better=score_higher_is_better,
        continual_metrics=continual_metrics,
    )
    if out_dir is not None:
        paths = write_gpu_scorecard(rep, out_dir, leaderboard_path=leaderboard_path)
        rep["scorecard_paths"] = {k: str(v) for k, v in paths.items()}
    return rep


def run_stage2_campaign(
    arm_reports: Sequence[Mapping[str, Any]],
    *,
    baseline_model_id: str | None = None,
    sealed_cases: Mapping[str, Any] | None = None,
    out_dir: str | Path | None = None,
    leaderboard_path: str | Path | None = None,
    comparisons_path: str | Path | None = None,
    predictions_path: str | Path | None = None,
) -> dict[str, Any]:
    """Stage 2 (Campaign End): Matched exposure, paired stats, regression matrix, sealed confirmation.

    Requires explicit `role: "baseline" | "candidate"` on arm reports or `baseline_model_id=`.
    Persists comparisons incrementally (JSONL) and saves replay inputs for independent Stage 2 replay
    without retraining whenever `out_dir` (or explicit paths) is supplied.
    """
    t0 = time.perf_counter()
    out_p = Path(out_dir) if out_dir is not None else None
    if out_p is not None:
        out_p.mkdir(parents=True, exist_ok=True)
    comp_p = Path(comparisons_path) if comparisons_path is not None else (out_p / "STAGE2_COMPARISONS.jsonl" if out_p is not None else None)
    if comp_p is not None:
        comp_p.parent.mkdir(parents=True, exist_ok=True)
        # Start fresh JSONL for this Stage 2 invocation so re-runs do not silently duplicate lines
        comp_p.write_text("", encoding="utf-8")

    replay_p = Path(predictions_path) if predictions_path is not None else (out_p / "STAGE2_REPLAY_INPUTS.json" if out_p is not None else None)
    if replay_p is not None:
        replay_p.parent.mkdir(parents=True, exist_ok=True)
        replay_payload = {
            "schema": "gauntlet-v4-stage2-replay-inputs-v1",
            "saved_at": datetime.now(UTC).isoformat(),
            "baseline_model_id": baseline_model_id,
            "arm_reports": [
                dict(r) if isinstance(r, Mapping) else r
                for r in arm_reports
            ],
            "sealed_cases_included": False,
        }
        replay_p.write_text(serialize_json(replay_payload), encoding="utf-8")

    ctx = LiveEvalContext(
        arm_reports=list(arm_reports),
        baseline_model_id=baseline_model_id,
        sealed_cases=sealed_cases,
        comparisons_path=comp_p,
    )
    verdicts = [_execute_tester_isolated(spec, fn, ctx) for spec, fn in V4_TESTER_SPECS if spec.stage == 2]
    rep = _build_stage_report(
        stage=2,
        model_id=f"campaign_{len(arm_reports)}_arms",
        architecture_id="cross_arm",
        device=str(arm_reports[0].get("device", "unknown")) if (arm_reports and isinstance(arm_reports[0], Mapping)) else "unknown",
        contract_kind=arm_reports[0].get("contract_kind") if (arm_reports and isinstance(arm_reports[0], Mapping)) else None,
        verdicts=verdicts,
        ctx=ctx,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )
    if comp_p is not None:
        rep["comparisons_path"] = str(comp_p)
    if replay_p is not None:
        rep["replay_inputs_path"] = str(replay_p)
    if out_p is not None:
        paths = write_gpu_scorecard(list(arm_reports) + [rep], out_p, leaderboard_path=leaderboard_path)
        rep["scorecard_paths"] = {k: str(v) for k, v in paths.items()}
    return rep


def replay_stage2_from_saved(
    inputs_path: str | Path,
    *,
    baseline_model_id: str | None = None,
    sealed_cases: Mapping[str, Any] | None = None,
    out_dir: str | Path | None = None,
    leaderboard_path: str | Path | None = None,
) -> dict[str, Any]:
    """Independently replay Stage 2 cross-arm comparisons from saved predictions without retraining."""
    p = Path(inputs_path)
    if p.is_dir():
        p = p / "STAGE2_REPLAY_INPUTS.json"
    if not p.is_file():
        raise FileNotFoundError(f"Saved Stage 2 replay inputs not found: {p}")
    payload = json.loads(p.read_text(encoding="utf-8"))
    if payload.get("schema") != "gauntlet-v4-stage2-replay-inputs-v1":
        raise ValueError(f"Unexpected replay inputs schema: {payload.get('schema')!r}")
    arm_reports = payload.get("arm_reports")
    if not isinstance(arm_reports, Sequence) or isinstance(arm_reports, (str, bytes)):
        raise TypeError("Saved replay inputs missing valid 'arm_reports' sequence")
    eff_base = baseline_model_id if baseline_model_id is not None else payload.get("baseline_model_id")
    rep = run_stage2_campaign(
        arm_reports,
        baseline_model_id=eff_base,
        sealed_cases=sealed_cases,
        out_dir=out_dir,
        leaderboard_path=leaderboard_path,
    )
    rep["replayed_from"] = str(p)
    return rep


def run_single_tester(
    test_id: str,
    *,
    adapter: LiveModelAdapter | None = None,
    dataset: Mapping[str, Any] | None = None,
    loss_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    weighted_loss_fn: Callable[[Sequence[float]], torch.Tensor] | None = None,
    train_step_fn: Callable[[str], torch.Tensor] | None = None,
    arm_reports: Sequence[Mapping[str, Any]] = (),
    baseline_model_id: str | None = None,
    sealed_cases: Mapping[str, Any] | None = None,
    limits: Mapping[str, Any] | None = None,
) -> TesterVerdict:
    """Execute one tester by ID with crash/contract isolation (used by calibration & targeted probes)."""
    spec, fn = TESTERS_BY_ID[test_id]
    ctx = LiveEvalContext(
        adapter=adapter,
        dataset=dataset,
        loss_fn=loss_fn,
        weighted_loss_fn=weighted_loss_fn,
        train_step_fn=train_step_fn,
        arm_reports=arm_reports,
        baseline_model_id=baseline_model_id,
        sealed_cases=sealed_cases,
        limits=dict(limits or {}),
    )
    return _execute_tester_isolated(spec, fn, ctx)
