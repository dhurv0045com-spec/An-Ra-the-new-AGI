"""Unit tests for VX9.5 registry, 264-fit map, and executable open selection function."""

import json
from pathlib import Path

import pytest

from experiments.vx95.registry import build_full_registry, build_old_to_new_map
from experiments.vx95.selection import (
    CandidateRecord,
    ConfirmationLeakageError,
    select_next_stage_candidates,
)


def _scores(val: float, seeds=(701, 727, 751, 773, 797)):
    return {s: val for s in seeds}


def test_old_to_new_map_reconciles_all_264_original_v95_fits():
    orig = json.loads(Path("research/v95/registry.json").read_text(encoding="utf-8"))
    orig_ids = {jid for jobs in orig.values() for jid in jobs}
    assert len(orig_ids) == 264

    mapping = build_old_to_new_map("research/v95/registry.json")
    assert mapping["original_total_fits"] == 264
    mapped_ids = {e["original_id"] for e in mapping["entries"]}
    assert mapped_ids == orig_ids
    for e in mapping["entries"]:
        assert e["status"] in {"retained", "combined_operationally", "revised", "gated", "superseded", "deferred"}
        assert len(e["replacement_ids"]) >= 1


def test_full_registry_builds_five_waves_without_legacy_billion_rerun():
    reg = build_full_registry(tiny=False)
    assert reg["legacy_s50_billion_retraining"] is False
    assert reg["open_scale_qualification"] is True
    assert len(reg["waves"]) == 5
    assert reg["total_jobs"] > 200


def test_selection_historical_winner_advances():
    hist = CandidateRecord(
        candidate_id="r0_pref_plus",
        origin="historical",
        split="dev",
        primary_scores_by_seed=_scores(0.88),
        baseline_scores_by_seed=_scores(0.75),
        regret_delta_cents_by_seed={701: 0.5, 727: 1.0, 751: 1.2},
        cost_seconds=120.0,
        parameter_count=9_000_000,
    )
    weak_new = CandidateRecord(
        candidate_id="r5_integrated_joint",
        origin="briareus",
        split="dev",
        primary_scores_by_seed=_scores(0.77),
        baseline_scores_by_seed=_scores(0.75),
        cost_seconds=300.0,
    )
    res = select_next_stage_candidates([weak_new, hist])
    assert res["status"] == "CANDIDATES_QUALIFIED"
    assert res["selected"][0]["candidate_id"] == "r0_pref_plus"
    assert res["selected"][0]["origin"] == "historical"


def test_selection_new_invention_winner_advances():
    hist = CandidateRecord(
        candidate_id="r0_pref_plus",
        origin="historical",
        split="dev",
        primary_scores_by_seed=_scores(0.78),
        baseline_scores_by_seed=_scores(0.75),
        cost_seconds=120.0,
    )
    dg = CandidateRecord(
        candidate_id="dg_gated",
        origin="invention",
        split="dev",
        primary_scores_by_seed=_scores(0.91),
        baseline_scores_by_seed=_scores(0.75),
        regret_delta_cents_by_seed={701: 0.4, 727: 0.8, 751: 1.5},
        cost_seconds=140.0,
        parameter_count=9_200_000,
    )
    res = select_next_stage_candidates([hist, dg])
    assert res["status"] == "CANDIDATES_QUALIFIED"
    assert res["selected"][0]["candidate_id"] == "dg_gated"
    assert res["selected"][0]["origin"] == "invention"


def test_selection_tie_resolved_by_cost():
    expensive = CandidateRecord(
        candidate_id="r5_heavy",
        origin="briareus",
        split="dev",
        primary_scores_by_seed=_scores(0.862),
        baseline_scores_by_seed=_scores(0.75),
        cost_seconds=900.0,
        parameter_count=20_000_000,
    )
    cheap = CandidateRecord(
        candidate_id="r3_pointer",
        origin="pointer",
        split="dev",
        primary_scores_by_seed=_scores(0.860),
        baseline_scores_by_seed=_scores(0.75),
        cost_seconds=250.0,
        parameter_count=9_000_000,
    )
    res = select_next_stage_candidates([expensive, cheap], tie_tolerance_pp=0.5)
    assert res["status"] == "CANDIDATES_QUALIFIED"
    assert res["selected"][0]["candidate_id"] == "r3_pointer"


def test_selection_nobody_passes_returns_diagnosis_and_next_test():
    regret_fail = CandidateRecord(
        candidate_id="r4_ab_none_primreplay",
        origin="briareus",
        split="dev",
        primary_scores_by_seed=_scores(0.95),
        baseline_scores_by_seed=_scores(0.75),
        # Historical 2c per-seed regret guard violated on seed 727 even though mean is low!
        regret_delta_cents_by_seed={701: -1.0, 727: 5.2, 751: -0.5},
    )
    res = select_next_stage_candidates([regret_fail])
    assert res["status"] == "NO_CANDIDATE_QUALIFIED"
    assert res["selected"] == []
    assert res["failed_mechanism"] == "decision_regret_spillover"
    assert "replay" in res["next_discriminating_experiment"].lower()


def test_selection_blocks_confirmation_data_leakage():
    leaked = CandidateRecord(
        candidate_id="r5_integrated_joint",
        origin="briareus",
        split="sealed_confirm",
        primary_scores_by_seed=_scores(0.99),
        baseline_scores_by_seed=_scores(0.50),
    )
    with pytest.raises(ConfirmationLeakageError):
        select_next_stage_candidates([leaked])
