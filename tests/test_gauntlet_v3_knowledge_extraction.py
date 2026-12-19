"""Comprehensive tests for GAUNTLET v3.0: D20-D23 native testers, 9-state missingness, custody, benchmarks, statistics, atlas & campaign."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from gauntlet.adapters import ExactOraclePolicy
from gauntlet.contracts import (
    ClaimState,
    EvidenceLevel,
    FailureClass,
    GAUNTLET_ENGINE_VERSION,
    GAUNTLET_VERSION,
    MeasurementStatus,
    TestStatus,
    TestTier,
)
from gauntlet.fixtures import (
    build_hidden_regime_leak_policy_adapter,
    build_pseudoreplicated_ledger_adapter,
    build_purely_singular_semigroup_dataset_adapter,
    build_single_class_stopping_objective_adapter,
)
from gauntlet.protocols import build_budget_spec
from gauntlet.registry import build_default_registry
from gauntlet.runner import execute_gauntlet_run
from gauntlet.v3 import (
    CAPABILITY_AXES_18,
    ClaimLedger,
    ModelResearchAtlas,
    adjust_multiple_comparisons,
    assemble_18_axis_profile,
    build_compositional_depth_ladder,
    build_fewshot_adaptation_ladder,
    build_v3_fresh_decision_panel,
    compute_canonical_parameter_sha256,
    compute_d23_effective_n,
    compute_pareto_frontier,
    crossed_seed_parent_bootstrap,
    detect_capability_regressions,
    detect_failure_signatures,
    evaluate_engineered_decision_baselines,
    inspect_checkpoint_archive,
    localize_earliest_failure,
    make_axis_measurement,
    paired_treatment_comparison,
    qualify_and_hydrate_checkpoint,
    run_knowledge_extraction_campaign,
    run_numeric_branch_intervention,
    score_decision_predictions,
)


def test_registry_preserves_l8_contract_and_adds_73_native_testers() -> None:
    reg = build_default_registry()
    tests = reg.list_tests()
    assert GAUNTLET_VERSION == "2.0.0"
    assert GAUNTLET_ENGINE_VERSION == "3.0.0"
    assert len(tests) == 73
    ids = {t.test_id for t in tests}
    assert {"I09", "D12", "A18", "L11", "C15", "C16"}.issubset(ids)


def test_hexcore_d20_d23_negative_fixtures_detected(tmp_path: Path) -> None:
    budget_t1 = build_budget_spec("standard", max_tier=TestTier.T1)

    r_i09 = execute_gauntlet_run(
        build_pseudoreplicated_ledger_adapter(),
        budget=budget_t1,
        out_dir=tmp_path / "i09",
        requested_tests=("I09",),
    )
    assert {r.test_id: r for r in r_i09["results"]}["I09"].status == TestStatus.FAIL

    r_d12 = execute_gauntlet_run(
        build_purely_singular_semigroup_dataset_adapter(),
        budget=budget_t1,
        out_dir=tmp_path / "d12",
        requested_tests=("D12",),
    )
    assert {r.test_id: r for r in r_d12["results"]}["D12"].status == TestStatus.FAIL

    r_a18 = execute_gauntlet_run(
        build_hidden_regime_leak_policy_adapter(),
        budget=budget_t1,
        out_dir=tmp_path / "a18",
        requested_tests=("A18",),
    )
    assert {r.test_id: r for r in r_a18["results"]}["A18"].status == TestStatus.FAIL

    r_l11 = execute_gauntlet_run(
        build_single_class_stopping_objective_adapter(),
        budget=budget_t1,
        out_dir=tmp_path / "l11",
        requested_tests=("L11",),
    )
    assert {r.test_id: r for r in r_l11["results"]}["L11"].status == TestStatus.FAIL


def test_c15_bellman_acquisition_and_c16_lifo_graph_oracle_pass(tmp_path: Path) -> None:
    budget = build_budget_spec("standard", max_tier=TestTier.T2)
    res = execute_gauntlet_run(
        ExactOraclePolicy(),
        budget=budget,
        out_dir=tmp_path / "c15_c16",
        requested_tests=("I01", "I04", "I05", "C15", "C16"),
    )
    by_id = {r.test_id: r for r in res["results"]}
    assert by_id["C15"].status in (TestStatus.PASS, TestStatus.OBSERVED)
    assert by_id["C15"].primary_value == 1.0
    assert by_id["C16"].status in (TestStatus.PASS, TestStatus.OBSERVED)
    assert by_id["C16"].primary_value == 1.0


def test_missingness_18_axis_profile_and_pareto_frontier() -> None:
    with pytest.raises(ValueError):
        make_axis_measurement(
            "compositional_reasoning",
            status=MeasurementStatus.UNSUPPORTED,
            value=0.0,
            metric_definition="bad",
            evaluation_version="v3",
        )

    prof = assemble_18_axis_profile(
        subject_id="m1",
        generation="V9.1",
        parameter_sha256="abc",
        measurements={
            "evidence_incorporation": make_axis_measurement(
                "evidence_incorporation",
                status=MeasurementStatus.MEASURED,
                value=0.75,
                metric_definition="joint",
                evaluation_version="v3",
                sample_size=24,
            ),
            "compositional_reasoning": make_axis_measurement(
                "compositional_reasoning",
                status=MeasurementStatus.UNSUPPORTED,
                value=None,
                metric_definition="requires open bytes",
                evaluation_version="v3",
            ),
        },
    )
    assert len(prof["axes"]) == len(CAPABILITY_AXES_18) == 18
    assert prof["axes"]["compositional_reasoning"]["status"] == "UNSUPPORTED"
    assert prof["axes"]["compositional_reasoning"]["value"] is None
    assert prof["axes"]["working_memory"]["status"] == "NOT_EVALUATED"
    assert prof["axes"]["working_memory"]["value"] is None
    assert prof["axes_measured_count"] == 1

    pts = [
        {"checkpoint_id": "small_weak", "parameter_count": 1000, "q": 0.4},
        {"checkpoint_id": "mid_strong", "parameter_count": 2000, "q": 0.8},
        {"checkpoint_id": "big_dominated", "parameter_count": 4000, "q": 0.7},
    ]
    front = compute_pareto_frontier(pts, cost_key="parameter_count", quality_key="q")
    assert [p["checkpoint_id"] for p in front] == ["small_weak", "mid_strong"]


def test_fresh_benchmarks_engineered_baselines_and_ladders() -> None:
    panel = build_v3_fresh_decision_panel(pairs_per_stake=4)
    prompts = [c["prompt"] for c in panel["cases"]]
    assert len(prompts) == len(set(prompts))  # Zero duplicate prompts allowed
    fresh_gold = {c["gold_action"] for c in panel["cases"] if c["is_unseen_stake"]}
    assert fresh_gold == {"QUERY", "ABSTAIN", "ANSWER:A", "ANSWER:B"}  # All 4 actions represented

    baselines = evaluate_engineered_decision_baselines(panel["cases"])
    assert baselines["exact_bellman_oracle"]["fresh_unseen"]["joint_accuracy"] == 1.0
    assert baselines["exact_bellman_oracle"]["fresh_unseen"]["mean_regret_cents"] == 0.0
    assert baselines["always_answer_a"]["fresh_unseen"]["joint_accuracy"] == 0.0
    assert baselines["always_abstain"]["fresh_unseen"]["fresh_unseen" if False else "joint_accuracy"] == 0.0

    # Stratified unseen stakes in format_cases + strict separation of fresh_unseen vs seen_contrast
    assert {fc["reward_cents"] for fc in panel["format_cases"]} == set(panel["unseen_stakes_cents"])
    preds = [c["gold_action"] for c in panel["cases"]]
    # Flip ONLY the first format case, keep seen contrast noisy to verify separation
    noisy_seen_preds = [
        ("ABSTAIN" if (not c["is_unseen_stake"] and c["gold_action"] != "ABSTAIN") else p)
        for c, p in zip(panel["cases"], preds)
    ]
    fmt_preds = ["ABSTAIN" if i == 0 else fc["gold_action"] for i, fc in enumerate(panel["format_cases"])]
    scored = score_decision_predictions(
        panel["cases"],
        noisy_seen_preds,
        format_cases=panel["format_cases"],
        format_predictions=fmt_preds,
    )
    assert scored["headline_split"] == "fresh_unseen"
    assert scored["fresh_unseen"]["joint_accuracy"] == 1.0
    assert scored["seen_contrast"]["joint_accuracy"] < 1.0
    assert scored["format_flip_rate"] > 0.0

    comp = build_compositional_depth_ladder(depths=(1, 2, 3, 4, 6), cases_per_depth=5)
    assert len(comp.cases) == 100  # >= 96 cases with 4 counterfactual views
    assert {c.metadata.get("composition_mode") for c in comp.cases} == {"self_composed", "mixed_operators", "unseen_combo", "operator_reuse"}

    few = build_fewshot_adaptation_ladder(shots=(0, 1, 2, 4, 8), num_worlds=4)
    assert len(few.cases) == 100  # 4 worlds x 5 shots x 5 controls
    assert {c.metadata.get("control") for c in few.cases} == {
        "clean",
        "shuffled_demos",
        "corrupted_labels",
        "length_matched_irrelevant",
        "unseen_output_symbol",
    }
    assert any(c.gold_op == "ABSTAIN" for c in few.cases)


def test_statistical_science_bootstrap_holm_and_d23() -> None:
    # Identical weights inflate naive count; D23 reduces to 1.0 when rho=1.0
    assert compute_d23_effective_n(3, m_per_group=4.0, rho=1.0) == pytest.approx(3.0)
    assert compute_d23_effective_n(5, m_per_group=1.0, rho=0.5) == pytest.approx(5.0)

    # Seed CI withheld when n_seeds < 3
    boot_small = crossed_seed_parent_bootstrap([[0.2, 0.3], [0.1, 0.4]], n_resamples=50)
    assert boot_small["ci95"] is None
    assert boot_small["status"] == "SUPPRESSED_BELOW_MIN_SEEDS"

    boot_ok = crossed_seed_parent_bootstrap([[0.2, 0.3], [0.1, 0.4], [0.25, 0.35]], n_resamples=100)
    assert boot_ok["ci95"] is not None

    pc = paired_treatment_comparison([True, False, False, False], [True, True, True, False])
    assert pc["delta_rate"] == pytest.approx(0.5)
    adj = adjust_multiple_comparisons({"a": 0.01, "b": 0.04, "c": 0.20})
    assert adj["adjusted_p_values"]["a"] <= adj["adjusted_p_values"]["b"] <= adj["adjusted_p_values"]["c"]


def test_failures_localization_claim_ledger_and_atlas_regressions(tmp_path: Path) -> None:
    sigs = detect_failure_signatures(
        subject_id="broken",
        decision_metrics={
            "query_recall": 0.05,
            "abstain_recall": 0.10,
            "query_rate": 0.10,
            "gold_query_rate": 0.30,
            "abstain_rate": 0.05,
            "gold_abstain_rate": 0.25,
            "excessive_query_rate": 0.0,
            "majority_action_rate": 0.90,
            "invalid_syntax_rate": 0.05,
            "seen_vs_unseen_stake_drop": 0.30,
        },
        format_metrics={"format_flip_rate": 0.40},
    )
    sig_ids = {s["signature_id"] for s in sigs}
    assert {"UNDER_QUERYING", "NUMERICAL_FORMAT_SENSITIVITY", "FALLBACK_DEGRADATION", "OUTPUT_FREQUENCY_SHORTCUT"}.issubset(sig_ids)

    loc = localize_earliest_failure({"input_parsing": {"rate": 1.0}, "variable_binding": {"rate": 0.1, "min_rate": 0.5}})
    assert loc["earliest_failing_stage"] == "variable_binding"
    assert localize_earliest_failure({"input_parsing": {"rate": 1.0}})["earliest_failing_stage"] == "CAUSE_UNRESOLVED"

    ledger = ClaimLedger()
    entries = ledger.to_list()
    assert any(e["claim_id"] == "CLAIM-X9A-A13-EXECUTED-METACOG" and e["state"] == ClaimState.REVOKED.value for e in entries)

    # Regression detection never calls newly-measured without baseline NEWLY_ACQUIRED
    base_p = assemble_18_axis_profile(
        subject_id="old",
        generation="V9",
        parameter_sha256="p1",
        measurements={
            "evidence_incorporation": make_axis_measurement(
                "evidence_incorporation", status=MeasurementStatus.MEASURED, value=0.60, metric_definition="j", evaluation_version="v3"
            )
        },
    )
    cand_p = assemble_18_axis_profile(
        subject_id="new",
        generation="V9.1",
        parameter_sha256="p2",
        measurements={
            "evidence_incorporation": make_axis_measurement(
                "evidence_incorporation", status=MeasurementStatus.MEASURED, value=0.40, metric_definition="j", evaluation_version="v3"
            ),
            "calibration": make_axis_measurement(
                "calibration", status=MeasurementStatus.MEASURED, value=0.90, metric_definition="c", evaluation_version="v3"
            ),
        },
    )
    reg = detect_capability_regressions(base_p, cand_p)
    assert "evidence_incorporation" in reg["regressed_axes"]
    assert reg["axes"]["calibration"]["classification"] == "NEWLY_MEASURED_NO_PRIOR_BASELINE"
    assert reg["newly_acquired_axes"] == []

    # Incremental Research Atlas persistence
    atlas = ModelResearchAtlas(tmp_path / "atlas.json")
    inv = {
        "total_checkpoints": 1,
        "distinct_parameter_hashes": 1,
        "records": [{"checkpoint_id": "m1", "generation": "V9.1", "parameter_sha256": "abc"}],
    }
    atlas.update_from_campaign(
        campaign_id="c1",
        inventory=inv,
        evaluated_models=[{"checkpoint_id": "m1", "profile": cand_p}],
        findings_payload={"findings": [{"claim": "C1"}], "findings_count": 1},
        capability_registry={"entries": [{"capability_id": "CAP1"}]},
    )
    reloaded = ModelResearchAtlas(tmp_path / "atlas.json")
    assert "m1" in reloaded.state["checkpoints"]
    assert reloaded.state["campaigns"][0]["campaign_id"] == "c1"


def test_cross_branch_custody_dedup_native_suite_and_campaign_semantics(tmp_path: Path) -> None:
    # Verify canonical parameter hashing & duplicate detection + Kaggle notebook immutability contract everywhere
    sd1 = {"w": torch.tensor([1.0, 2.0])}
    sd2 = {"w": torch.tensor([1.0, 2.0])}
    h1, n1 = compute_canonical_parameter_sha256(sd1)
    h2, n2 = compute_canonical_parameter_sha256(sd2)
    assert h1 == h2 and n1 == n2 == 2

    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    torch.save({"model": sd1, "spec": {"scale": "tiny", "job": {"mode": "raw", "seed": 11}}}, ckpt_dir / "a.pt")
    torch.save({"model": sd2, "spec": {"scale": "tiny", "job": {"mode": "raw", "seed": 11}}}, ckpt_dir / "b.pt")
    inv = inspect_checkpoint_archive(ckpt_dir)
    assert inv["total_checkpoints"] == 2
    assert inv["distinct_parameter_hashes"] == 1
    assert inv["duplicate_weight_checkpoints"] == 1

    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "GAUNTLET_V3_KNOWLEDGE_EXTRACTION_KAGGLE.ipynb"
    nb_txt = nb_path.read_text(encoding="utf-8")
    assert "PINNED_COMMIT_SHA" in nb_txt
    assert "GAUNTLET_OWNER_AUTHORIZED" in nb_txt
    assert "CACHE_MANIFEST.json" in nb_txt

    # End-to-end hydration + semantic probes + native GAUNTLET suite + repaired profiles when on Elendril
    v91_model = pytest.importorskip("experiments.v91.model")
    x9_models = pytest.importorskip("experiments.x9.models")

    real_dir = tmp_path / "v91_and_x9a"
    real_dir.mkdir()
    for mode, seed in (("value", 223), ("numeric", 224)):
        base = x9_models.build_x9_model("X9-Metacog", scale="S9", seed=seed)
        m = v91_model.Utility(base, mode)
        torch.save(
            {
                "model": m.state_dict(),
                "spec": {"source": "unit_test", "scale": "S9", "job": {"block": "core", "mode": mode, "seed": seed, "updates": 1}},
            },
            real_dir / f"v91-core-{mode}-{seed}.pt",
        )
    # Add an X9A byte-LM checkpoint so native GAUNTLET suite + comp + fewshot ladders also execute
    x9_mod = x9_models.build_x9_model("X9-S9-Ref", scale="S9", seed=19)
    torch.save(
        {
            "job_id": "X9A_DISC_A01_S9_19",
            "architecture": "X9-S9-Ref",
            "scale": "S9",
            "updates": 1,
            "completed_updates": 1,
            "model_state_dict": x9_mod.state_dict(),
        },
        real_dir / "X9A_DISC_A01_S9_19.pt",
    )

    out_dir = tmp_path / "ext_out"
    cache_dir = tmp_path / "cache"
    res1 = run_knowledge_extraction_campaign(
        [real_dir],
        out_dir=out_dir,
        mode="full",
        max_eval_models=6,
        pairs_per_stake=4,
        cache_dir=cache_dir,
        resume=True,
        native_profile="smoke",
    )
    assert res1["final_status"]["evaluated_models_count"] == 3
    assert res1["final_status"]["training_launched"] is False
    assert (out_dir / "CACHE_MANIFEST.json").exists()
    for name in res1["final_status"]["deliverables"]:
        assert (out_dir / name).exists()

    # Zero hardcoded Rep1 slop in synthetic run findings
    claims = [f["claim"] for f in res1["findings"]["findings"]]
    assert not any("34.69%" in c for c in claims)

    # Check repaired capability semantics: 4-action V9.1 has internal_computation=UNSUPPORTED + separate mechanism_dependence_audit
    v91_eval = [m for m in res1["evaluated_models"] if m["generation"] == "V9.1"]
    assert all(m["profile"]["axes"]["internal_computation"]["status"] == "UNSUPPORTED" for m in v91_eval)
    assert all(m["profile"]["axes"]["internal_computation"]["value"] is None for m in v91_eval)
    assert all((m.get("mechanism_dependence_audit") or {}).get("status") == "MEASURED" for m in v91_eval)

    # Check X9A checkpoint executed native GAUNTLET suite + 100-case compositional + 100-case fewshot + semantic probes
    x9a_eval = [m for m in res1["evaluated_models"] if "X9A" in m["checkpoint_id"]][0]
    assert x9a_eval["comp_ladder_scores"]["total"] == 100
    assert x9a_eval["fewshot_scores"]["total"] == 100
    assert x9a_eval["fewshot_scores"]["constrained_accuracy"] is not None
    assert x9a_eval["native_gauntlet"]["verified"] is True

    # Check cache resume hits on second run
    res2 = run_knowledge_extraction_campaign(
        [real_dir],
        out_dir=tmp_path / "ext_out_2",
        mode="resume",
        max_eval_models=6,
        pairs_per_stake=4,
        cache_dir=cache_dir,
        resume=True,
        native_profile="smoke",
    )
    assert all(m["cache_hit"] is True for m in res2["evaluated_models"])
