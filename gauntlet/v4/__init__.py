"""GAUNTLET v4.0 — Clean AGI Evaluation Engine & Direct Palantiri GPU Integration."""

from __future__ import annotations

from gauntlet.v4.bundle import (
    load_handoff_bundle,
    validate_handoff_manifest,
    write_handoff_bundle,
)
from gauntlet.v4.calibration import run_full_self_calibration
from gauntlet.v4.io_contract import (
    GAUNTLET_V4_VERSION,
    HANDOFF_MANIFEST_SCHEMA,
    NATIVE_KV_RENDERER,
    SCORECARD_V4_SCHEMA,
    UNSEEN_PROSE_RENDERER,
    AdapterContractError,
    IOContract,
    IOContractKind,
    LiveModelAdapter,
    PromptRenderer,
    StatisticalComputationError,
    StructuredTaskCase,
    VerdictStatus,
    run_io_handshake,
    strict_parse_and_score,
)
from gauntlet.v4.runner import (
    LiveEvalContext,
    replay_stage2_from_saved,
    run_single_tester,
    run_stage0_preflight,
    run_stage1_checkpoint,
    run_stage2_campaign,
)
from gauntlet.v4.scorecard import write_gpu_scorecard
from gauntlet.v4.tasks import (
    build_active_acquisition_tasks,
    build_all_v4_benchmark_tasks,
    build_belief_revision_tasks,
    build_compositional_tasks,
    build_fewshot_tasks,
    build_four_view_counterfactual_tasks,
    build_memory_revision_tasks,
    build_relational_tasks,
    build_unseen_rule_induction_tasks,
    solve_structured_case_oracle,
)
from gauntlet.v4.testers import (
    TESTERS_BY_ID,
    V4_TESTER_SPECS,
    TesterSpec,
    TesterVerdict,
    list_v4_testers,
)

__all__ = [
    "GAUNTLET_V4_VERSION",
    "HANDOFF_MANIFEST_SCHEMA",
    "NATIVE_KV_RENDERER",
    "SCORECARD_V4_SCHEMA",
    "TESTERS_BY_ID",
    "UNSEEN_PROSE_RENDERER",
    "V4_TESTER_SPECS",
    "AdapterContractError",
    "IOContract",
    "IOContractKind",
    "LiveEvalContext",
    "LiveModelAdapter",
    "PromptRenderer",
    "StatisticalComputationError",
    "StructuredTaskCase",
    "TesterSpec",
    "TesterVerdict",
    "VerdictStatus",
    "build_active_acquisition_tasks",
    "build_all_v4_benchmark_tasks",
    "build_belief_revision_tasks",
    "build_compositional_tasks",
    "build_fewshot_tasks",
    "build_four_view_counterfactual_tasks",
    "build_memory_revision_tasks",
    "build_relational_tasks",
    "build_unseen_rule_induction_tasks",
    "list_v4_testers",
    "load_handoff_bundle",
    "replay_stage2_from_saved",
    "run_full_self_calibration",
    "run_io_handshake",
    "run_single_tester",
    "run_stage0_preflight",
    "run_stage1_checkpoint",
    "run_stage2_campaign",
    "solve_structured_case_oracle",
    "strict_parse_and_score",
    "validate_handoff_manifest",
    "write_gpu_scorecard",
    "write_handoff_bundle",
]
