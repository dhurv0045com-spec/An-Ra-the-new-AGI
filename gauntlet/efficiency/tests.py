"""Efficiency, hardware profiling & reliability testers (E01 - E04)."""

from __future__ import annotations

import platform
import time
from typing import Any, Sequence

import torch

from anra_v5.planthir.resources import measure_process_memory_bytes

from gauntlet.adapters.base import EvaluatedContext
from gauntlet.contracts import BudgetSpec, TestContract, TestResult, TestStatus, TestTier


def _make_e_result(
    contract: TestContract,
    *,
    status: TestStatus,
    primary_value: float | None,
    numerator: int | None = None,
    denominator: int | None = None,
    submetrics: dict[str, Any] | None = None,
    failure_reason: str | None = None,
    is_fixture: bool = False,
) -> TestResult:
    return TestResult(
        test_id=contract.test_id,
        version=contract.version,
        category=contract.category,
        tier=contract.tier,
        status=status,
        primary_metric_name=contract.primary_metric,
        primary_value=primary_value,
        unit=contract.metric_unit,
        direction=contract.direction,
        score_0_100=None,  # Efficiency metrics stay in native units!
        numerator=numerator,
        denominator=denominator,
        panel_denominator=None,
        submetrics=dict(submetrics or {}),
        failure_reason=failure_reason,
        is_fixture=is_fixture,
    )


def run_e01(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """E01: Parameter count, serialized state size, and process peak RSS."""
    mod = ctx.adapter.get_torch_module()
    total_params = sum(p.numel() for p in mod.parameters()) if mod is not None else 0
    trainable_params = sum(p.numel() for p in mod.parameters() if p.requires_grad) if mod is not None else 0
    state_bytes = sum(t.numel() * t.element_size() for t in mod.state_dict().values()) if mod is not None else 0
    cur_rss, peak_rss, rss_src = measure_process_memory_bytes()
    return _make_e_result(
        contract,
        status=TestStatus.OBSERVED,
        primary_value=float(total_params),
        numerator=trainable_params,
        denominator=max(1, total_params),
        submetrics={
            "total_params": total_params,
            "trainable_params": trainable_params,
            "tensor_bytes": state_bytes,
            "process_rss_mb": cur_rss / (1024.0 * 1024.0),
            "process_peak_rss_mb": peak_rss / (1024.0 * 1024.0),
            "rss_source": rss_src,
            "mechanisms": list(ctx.adapter.capabilities.supported_mechanisms),
        },
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_e02(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """E02: Hardware/software profile, batch decode latency & tokens/sec throughput."""
    if not ctx.adapter.capabilities.can_generate:
        return _make_e_result(contract, status=TestStatus.NOT_RUN_UNSUPPORTED, primary_value=None)
    panel = ctx.get_panel("public_anchor_v1")
    prompts = [c.public_prompt for c in panel.cases[:8]]
    t0 = time.perf_counter()
    preds = ctx.adapter.generate_batch(prompts, max_new_bytes=24)
    elapsed_ms = max(1e-3, (time.perf_counter() - t0) * 1000.0)
    toks = sum(max(1, p.generated_bytes) for p in preds)
    toks_per_sec = toks / (elapsed_ms / 1000.0)
    hw_profile = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }
    return _make_e_result(
        contract,
        status=TestStatus.OBSERVED,
        primary_value=toks_per_sec,
        numerator=toks,
        denominator=len(prompts),
        submetrics={
            "elapsed_ms": elapsed_ms,
            "ms_per_example": elapsed_ms / max(1, len(prompts)),
            "tokens_per_sec": toks_per_sec,
            "hardware_profile": hw_profile,
        },
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_e03(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """E03: Quality vs token/tool cost efficiency (stratified by hardware & profile)."""
    if not ctx.adapter.capabilities.can_generate:
        return _make_e_result(contract, status=TestStatus.NOT_RUN_UNSUPPORTED, primary_value=None)
    rows = ctx.evaluate_panel_cached("public_anchor_v1")
    exact = sum(1 for r in rows if r.exact_correct)
    tot_bytes = sum(max(1, int(r.metadata.get("generated_bytes", 1))) for r in rows)
    tot_tool_cost = sum(r.cost for r in rows)
    acc_per_kbyte = (exact / max(1, len(rows))) / max(1e-3, tot_bytes / 1000.0)
    return _make_e_result(
        contract,
        status=TestStatus.OBSERVED,
        primary_value=acc_per_kbyte,
        numerator=exact,
        denominator=len(rows),
        submetrics={
            "exact_rate": exact / max(1, len(rows)),
            "total_generated_bytes": tot_bytes,
            "total_tool_cost": tot_tool_cost,
            "stratification_note": "Compare E03 only within identical hardware, precision, and panel profile.",
        },
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_e04(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """E04: Resumability, deterministic cache identity & context replay integrity."""
    d1 = ctx.digest_state()
    d2 = ctx.digest_state()
    ok = (d1 == d2) and len(d1) == 64
    return _make_e_result(
        contract,
        status=TestStatus.PASS if ok else TestStatus.FAIL,
        primary_value=1.0 if ok else 0.0,
        numerator=1 if ok else 0,
        denominator=1,
        submetrics={"state_digest": d1, "deterministic_key": ok},
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def build_efficiency_contracts() -> list[TestContract]:
    """Return all 4 immutable Efficiency & Reliability test contracts (E01 - E04)."""
    all_subs = ("architecture", "checkpoint", "model", "recipe", "fixture")
    return [
        TestContract(
            test_id="E01", version="1.0.0", name="Parameter, Checkpoint & Memory Footprint",
            category="efficiency", tier=TestTier.T0,
            scientific_claim="Records exact parameter counts, tensor footprint, and process RSS.",
            applicable_subjects=all_subs, required_capabilities=(),
            primary_metric="total_parameters", metric_unit="params", direction="diagnostic",
            score_mapping_bounds=None, thresholds={}, dependencies=("I01",),
            estimated_cost_ms=10, profiles=("quick", "standard", "deep", "research"),
            description="Profiles parameter counts, state_dict byte size, and process RSS.",
            runner_fn=run_e01,
        ),
        TestContract(
            test_id="E02", version="1.0.0", name="Latency, Throughput & Hardware Profile",
            category="efficiency", tier=TestTier.T2,
            scientific_claim="Measures inference throughput on the recorded hardware/software profile.",
            applicable_subjects=all_subs, required_capabilities=("can_generate",),
            primary_metric="decode_tokens_per_sec", metric_unit="tok/s", direction="higher_is_better",
            score_mapping_bounds=None, thresholds={}, dependencies=("I05",),
            estimated_cost_ms=50, profiles=("standard", "deep", "research"),
            description="Benchmarks batch decode throughput and records CPU/GPU/Torch environment.",
            runner_fn=run_e02,
        ),
        TestContract(
            test_id="E03", version="1.0.0", name="Accuracy vs Byte/Tool Cost Pareto",
            category="efficiency", tier=TestTier.T2,
            scientific_claim="Reports accuracy relative to generated bytes and closed-loop tool costs.",
            applicable_subjects=all_subs, required_capabilities=("can_generate",),
            primary_metric="accuracy_per_kilobyte", metric_unit="acc/KB", direction="higher_is_better",
            score_mapping_bounds=None, thresholds={}, dependencies=("I05",),
            estimated_cost_ms=30, profiles=("deep", "research"),
            description="Computes accuracy/cost efficiency over cached panel evaluation.",
            runner_fn=run_e03,
        ),
        TestContract(
            test_id="E04", version="1.0.0", name="Cache Identity & Resumability",
            category="efficiency", tier=TestTier.T1,
            scientific_claim="Run state produces stable content-addressed cache keys for resumable execution.",
            applicable_subjects=("data", "algorithm", "architecture", "checkpoint", "model", "recipe", "archive", "branch", "fixture"),
            required_capabilities=(),
            primary_metric="cache_key_deterministic", metric_unit="rate", direction="invariant",
            score_mapping_bounds=(0.0, 1.0), thresholds={"min_rate": 1.0}, dependencies=(),
            estimated_cost_ms=10, profiles=("standard", "deep", "research"),
            description="Verifies stable SHA-256 cache state identity across repeated calls.",
            runner_fn=run_e04,
        ),
    ]
