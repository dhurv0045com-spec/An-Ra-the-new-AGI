"""Live-GPU 3-stage runner with shared LiveEvalContext, prediction cache, and crash/OOM isolation."""

from __future__ import annotations

import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from gauntlet.v4.io_contract import (
    NATIVE_KV_RENDERER,
    AdapterContractError,
    IOContractKind,
    LiveModelAdapter,
    PromptRenderer,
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
    sealed_cases: Mapping[str, Any] | None = None
    limits: Mapping[str, Any] = field(default_factory=dict)
    initial_digest: str | None = None
    initial_digest_error: BaseException | None = None
    _cache: dict[tuple[str, str], list[Any]] = field(default_factory=dict)
    eval_case_counts: dict[str, int] = field(default_factory=dict)
    eval_latencies_ms: dict[str, float] = field(default_factory=dict)
    case_outcomes: dict[str, bool] = field(default_factory=dict)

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
    except Exception as exc:  # noqa: BLE001 - intentional per-tester crash/OOM isolation into ADAPTER_ERROR
        if _is_oom_error(exc) and torch.cuda.is_available():
            torch.cuda.empty_cache()
        code = "CUDA_OOM" if _is_oom_error(exc) else "TESTER_RUNTIME_EXCEPTION"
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
            root_cause={"code": code, "subsystem": "runtime_execution", "detail": tb_tail, "next_action": "Reduce batch size or inspect failing runtime hook."},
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
) -> dict[str, Any]:
    counts = _summarize_verdicts(verdicts)
    has_blocking = counts["FAIL"] > 0 or counts["ADAPTER_ERROR"] > 0
    return {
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
        "verdicts": [v.to_dict() for v in verdicts],
        "case_outcomes": dict(ctx.case_outcomes),
        "training_metadata": dict(ctx.adapter.training_metadata) if ctx.adapter is not None else {},
    }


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
) -> dict[str, Any]:
    """Stage 1 (Live GPU Checkpoint): Integrity, Architecture ablation/halting, Cognition (C01-C07), Efficiency."""
    t0 = time.perf_counter()
    if batch_size is not None:
        adapter.batch_size = max(1, int(batch_size))
    ctx = LiveEvalContext(adapter=adapter, limits=dict(limits or {}))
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
    )
    if out_dir is not None:
        paths = write_gpu_scorecard(rep, out_dir, leaderboard_path=leaderboard_path)
        rep["scorecard_paths"] = {k: str(v) for k, v in paths.items()}
    return rep


def run_stage2_campaign(
    arm_reports: Sequence[Mapping[str, Any]],
    *,
    sealed_cases: Mapping[str, Any] | None = None,
    out_dir: str | Path | None = None,
    leaderboard_path: str | Path | None = None,
) -> dict[str, Any]:
    """Stage 2 (Campaign End): Matched exposure, paired stats, regression matrix, sealed confirmation."""
    t0 = time.perf_counter()
    ctx = LiveEvalContext(arm_reports=list(arm_reports), sealed_cases=sealed_cases)
    verdicts = [_execute_tester_isolated(spec, fn, ctx) for spec, fn in V4_TESTER_SPECS if spec.stage == 2]
    rep = _build_stage_report(
        stage=2,
        model_id=f"campaign_{len(arm_reports)}_arms",
        architecture_id="cross_arm",
        device=str(arm_reports[0].get("device", "unknown")) if arm_reports else "unknown",
        contract_kind=arm_reports[0].get("contract_kind") if arm_reports else None,
        verdicts=verdicts,
        ctx=ctx,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )
    if out_dir is not None:
        paths = write_gpu_scorecard(list(arm_reports) + [rep], out_dir, leaderboard_path=leaderboard_path)
        rep["scorecard_paths"] = {k: str(v) for k, v in paths.items()}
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
        sealed_cases=sealed_cases,
        limits=dict(limits or {}),
    )
    return _execute_tester_isolated(spec, fn, ctx)
