"""Integration testers (G01 - G03): triplet compatibility, graft preservation, closed-loop lifecycle."""

from __future__ import annotations

from typing import Any, Sequence

from anra_v5.planthir.contracts import UniversalObservation
from anra_v5.planthir.instrument import validate_end_to_end_lifecycle
from anra_v5.planthir.scoring import TypedByteSequenceKernel

from gauntlet.adapters.base import EvaluatedContext
from gauntlet.contracts import BudgetSpec, TestContract, TestResult, TestStatus, TestTier
from gauntlet.protocols.panels import X_FAMILIES


def _make_g_result(
    contract: TestContract,
    *,
    status: TestStatus,
    primary_value: float | None,
    score_0_100: float | None = None,
    numerator: int | None = None,
    denominator: int | None = None,
    submetrics: dict[str, Any] | None = None,
    failure_reason: str | None = None,
    hints: Sequence[str] = (),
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
        score_0_100=score_0_100,
        numerator=numerator,
        denominator=denominator,
        panel_denominator=denominator,
        submetrics=dict(submetrics or {}),
        failure_reason=failure_reason,
        diagnostics_hints=tuple(hints),
        is_fixture=is_fixture,
    )


def run_g01(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """G01: Architecture/algorithm/data triplet compatibility & train/infer context contract."""
    m = ctx.adapter.manifest
    mod = ctx.adapter.get_torch_module()
    checks = []
    notes: list[str] = []
    if mod is not None:
        max_ctx = int(getattr(mod, "max_ctx", 512))
        panel = ctx.get_panel()
        max_prompt_bytes = max(len(c.public_prompt.encode("utf-8")) for c in panel.cases)
        ctx_ok = max_prompt_bytes + 48 <= max_ctx
        checks.append(ctx_ok)
        if not ctx_ok:
            notes.append(f"prompt_plus_answer_exceeds_max_ctx:{max_prompt_bytes}+48>{max_ctx}")
        vocab_ok = int(getattr(mod, "vocab_size", 260)) >= 260
        checks.append(vocab_ok)
        if not vocab_ok:
            notes.append("vocab_size_lt_260_byte_alphabet")
    else:
        checks.append(bool(m.adapter_id))
    ok = all(checks) and len(checks) > 0
    return _make_g_result(
        contract,
        status=TestStatus.PASS if ok else TestStatus.FAIL,
        primary_value=sum(checks) / max(1, len(checks)),
        score_0_100=100.0 if ok else 0.0,
        numerator=sum(checks),
        denominator=max(1, len(checks)),
        submetrics={"tokenizer_id": m.tokenizer_id, "notes": notes},
        failure_reason="; ".join(notes) if notes else None,
        is_fixture=m.is_fixture,
    )


def run_g02(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """G02: Parent/graft function preservation & old-capability retention under matched controls."""
    arch = str(ctx.adapter.manifest.architecture_id or "")
    if "GRAFT" not in arch:
        return _make_g_result(
            contract,
            status=TestStatus.NOT_APPLICABLE,
            primary_value=None,
            failure_reason=f"Subject {arch!r} is not a grafted architecture",
            is_fixture=ctx.adapter.manifest.is_fixture,
        )
    if not ctx.adapter.capabilities.can_ablate_mechanisms or not ctx.adapter.capabilities.can_generate:
        return _make_g_result(
            contract,
            status=TestStatus.NOT_RUN_UNSUPPORTED,
            primary_value=None,
            failure_reason="Graft preservation check requires generation and disable_donor ablation",
            is_fixture=ctx.adapter.manifest.is_fixture,
        )
    panel = ctx.get_panel()
    sample = [c for c in panel.cases if c.family in X_FAMILIES[:4]][:4]
    prompts = [c.public_prompt for c in sample]
    intact = [p.raw_text for p in ctx.adapter.generate_batch(prompts, max_new_bytes=24)]
    with ctx.adapter.ablate_mechanism("disable_donor"):
        parent_only = [p.raw_text for p in ctx.adapter.generate_batch(prompts, max_new_bytes=24)]
    preservation = sum(1 for a, b in zip(intact, parent_only) if a == b) / max(1, len(sample))
    a11_res = ctx.test_results.get("A11")
    donor_dead_zero_grad = bool(a11_res is not None and a11_res.status == TestStatus.FAIL)
    return _make_g_result(
        contract,
        status=TestStatus.FAIL if donor_dead_zero_grad else TestStatus.OBSERVED,
        primary_value=0.0 if donor_dead_zero_grad else preservation,
        score_0_100=0.0 if donor_dead_zero_grad else (100.0 * preservation),
        numerator=0 if donor_dead_zero_grad else sum(1 for a, b in zip(intact, parent_only) if a == b),
        denominator=max(1, len(sample)),
        submetrics={
            "intact_vs_donor_off_agreement": preservation,
            "paired_case_ids": [c.case_id for c in sample],
            "donor_disconnected": donor_dead_zero_grad,
        },
        failure_reason="Preservation is vacuous because graft/donor pathway receives zero gradient (A11 FAIL)" if donor_dead_zero_grad else None,
        hints=("disconnected_graft_wiring",) if donor_dead_zero_grad else (),
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_g03(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """G03: End-to-end public observation -> action -> terminal answer lifecycle & Palantiri shield."""
    if not ctx.adapter.capabilities.can_generate:
        return _make_g_result(contract, status=TestStatus.NOT_RUN_UNSUPPORTED, primary_value=None)
    kernel = TypedByteSequenceKernel()
    panel = ctx.get_panel()
    ans_case = next((c for c in panel.cases if c.gold_op == "ANSWER"), panel.cases[0])
    abs_case = next((c for c in panel.cases if c.gold_op == "ABSTAIN"), panel.cases[-1])
    worlds = [
        {
            "world_id": ans_case.case_id,
            "prompt": ans_case.public_prompt,
            "expected_op": ans_case.gold_op,
            "expected_payload": ans_case.gold_payload,
            "value_kind": ans_case.value_kind,
        },
        {
            "world_id": abs_case.case_id,
            "prompt": abs_case.public_prompt,
            "expected_op": abs_case.gold_op,
            "expected_payload": abs_case.gold_payload,
            "value_kind": abs_case.value_kind,
        },
    ]

    class _PolicyBridge:
        def propose_with_telemetry(self, obs: UniversalObservation):
            from anra_v5.planthir.contracts import UniversalAction
            from anra_v5.planthir.scoring import parse_typed_output_envelope

            pred = ctx.adapter.generate_batch([obs.rendered_text], max_new_bytes=32)[0]
            env = parse_typed_output_envelope(pred.raw_text, require_explicit_op=False)
            op = str(env["op"] or "ANSWER")
            act = UniversalAction(
                operation=op,
                argument=env["payload"] or None,
                log_probability=float(pred.seq_log_prob or 0.0),
                action_distribution={op: 1.0},
                mode="raw",
                raw_operation=op,
                raw_argument=env["payload"] or None,
                telemetry={"valid_utf8": pred.valid_utf8},
            )
            return act, {"valid_utf8": pred.valid_utf8}

    report = validate_end_to_end_lifecycle(_PolicyBridge(), kernel, worlds, check_json_roundtrip=True)
    ok = bool(report.get("passed", False))
    return _make_g_result(
        contract,
        status=TestStatus.PASS if ok else TestStatus.FAIL,
        primary_value=1.0 if ok else 0.0,
        score_0_100=100.0 if ok else 0.0,
        numerator=1 if ok else 0,
        denominator=1,
        submetrics=report,
        failure_reason=str(report.get("defects")) if not ok else None,
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def build_integration_contracts() -> list[TestContract]:
    """Return all 3 immutable Integration test contracts (G01 - G03)."""
    subs = ("model", "checkpoint", "architecture", "recipe", "fixture")
    return [
        TestContract(
            test_id="G01", version="1.0.0", name="Triplet & Context Compatibility",
            category="integration", tier=TestTier.T1,
            scientific_claim="Architecture, tokenizer, context window, and data prompts fit together without truncation.",
            applicable_subjects=subs, required_capabilities=(),
            primary_metric="compatibility_pass_rate", metric_unit="rate", direction="invariant",
            score_mapping_bounds=(0.0, 1.0), thresholds={"min_rate": 1.0}, dependencies=("I01",),
            estimated_cost_ms=15, profiles=("quick", "standard", "deep", "research"),
            description="Verifies vocab/context length bounds and triplet compatibility.",
            runner_fn=run_g01,
        ),
        TestContract(
            test_id="G02", version="1.0.0", name="Parent/Graft Preservation",
            category="integration", tier=TestTier.T2,
            scientific_claim="Compares grafted model outputs against donor-disabled parent baseline.",
            applicable_subjects=subs, required_capabilities=("can_generate", "can_ablate_mechanisms"),
            primary_metric="parent_preservation_rate", metric_unit="rate", direction="diagnostic",
            score_mapping_bounds=None, thresholds={}, dependencies=("I05",),
            estimated_cost_ms=50, profiles=("standard", "deep", "research"),
            description="Measures agreement between full graft and isolated disable_donor parent behavior.",
            runner_fn=run_g02,
        ),
        TestContract(
            test_id="G03", version="1.0.0", name="End-to-End Closed-Loop Lifecycle",
            category="integration", tier=TestTier.T2,
            scientific_claim="Subject completes Palantiri end-to-end observation->action->score->JSON lifecycle cleanly.",
            applicable_subjects=subs, required_capabilities=("can_generate",),
            primary_metric="lifecycle_pass_rate", metric_unit="rate", direction="invariant",
            score_mapping_bounds=(0.0, 1.0), thresholds={"min_rate": 1.0}, dependencies=("I04", "I05"),
            estimated_cost_ms=40, profiles=("standard", "deep", "research"),
            description="Executes Palantiri validate_end_to_end_lifecycle over TypedByteSequenceKernel.",
            runner_fn=run_g03,
        ),
    ]
