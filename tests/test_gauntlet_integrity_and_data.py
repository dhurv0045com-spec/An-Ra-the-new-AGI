"""Qualification tests for Integrity (I01-I06) and Data (D01-D09) testers using planted defects."""

from __future__ import annotations

from pathlib import Path

import torch

from experiments.x7.models import build_x7_model

from gauntlet.adapters import (
    CheckpointArtifactAdapter,
    CorruptedOutputPolicy,
    DatasetAdapter,
    ExactOraclePolicy,
    save_x7_checkpoint_for_gauntlet,
)
from gauntlet.contracts import TestStatus
from gauntlet.fixtures import (
    build_ambiguous_induction_dataset_adapter,
    build_broken_counterfactual_dataset_adapter,
    build_broken_gold_dataset_adapter,
    build_duplicated_leaked_dataset_adapter,
    build_leaked_dataset_adapter,
    build_nondeterministic_policy_adapter,
    build_shortcut_only_dataset_adapter,
    tamper_run_scores,
)
from gauntlet.protocols import build_budget_spec, build_panel
from gauntlet.runner import execute_gauntlet_run
from gauntlet.scoring import verify_run


def test_integrity_catches_leaks_corruption_bad_gold_0xb5_nondeterminism_and_tamper(tmp_path: Path) -> None:
    b_t1 = build_budget_spec("standard", max_tier="T1")
    b_t2 = build_budget_spec("quick", max_tier="T2")

    # 1. Planted prompt leak -> I02 FAILS and blocks dependent cognition
    r_leak = execute_gauntlet_run(build_leaked_dataset_adapter(), budget=b_t1, out_dir=tmp_path / "leak", requested_tests=("I02", "D01"))
    assert {r.test_id: r.status for r in r_leak["results"]}["I02"] == TestStatus.FAIL

    # 2. Corrupted checkpoint & mismatched parent SHA -> I01 FAILS
    bad_ckpt = tmp_path / "corrupt.pt"
    bad_ckpt.write_bytes(b"NOT_A_VALID_TORCH_CHECKPOINT")
    r_bad_ckpt = execute_gauntlet_run(CheckpointArtifactAdapter(bad_ckpt), budget=b_t1, out_dir=tmp_path / "bad_ckpt", requested_tests=("I01",))
    assert r_bad_ckpt["results"][0].status == TestStatus.FAIL

    # Wrong parent SHA on valid checkpoint -> I01 FAILS
    good_ckpt = save_x7_checkpoint_for_gauntlet(
        build_x7_model("Base", "tiny", seed=7),
        tmp_path / "base_tiny.pt",
        architecture="Base",
        scale="tiny",
        metadata={"parent_sha256": "aaaa"},
    )
    r_bad_parent = execute_gauntlet_run(
        CheckpointArtifactAdapter(good_ckpt, expected_parent_sha256="bbbb"),
        budget=b_t1,
        out_dir=tmp_path / "bad_parent",
        requested_tests=("I01",),
    )
    assert r_bad_parent["results"][0].status == TestStatus.FAIL

    # 3. Broken gold -> I03 FAILS
    r_gold = execute_gauntlet_run(build_broken_gold_dataset_adapter(), budget=b_t1, out_dir=tmp_path / "bad_gold", requested_tests=("I02", "I03"))
    assert {r.test_id: r.status for r in r_gold["results"]}["I03"] == TestStatus.FAIL

    # 4. Corrupted 0xB5 / unterminated / malformed policy -> I04 catches all probes safely without crashing
    corrupt_pol = CorruptedOutputPolicy()
    r_0xb5 = execute_gauntlet_run(corrupt_pol, budget=b_t2, out_dir=tmp_path / "corrupt_0xb5", requested_tests=("I01", "I04", "I05", "C01"))
    by_id = {r.test_id: r for r in r_0xb5["results"]}
    assert by_id["I04"].status == TestStatus.PASS
    assert by_id["C01"].primary_value == 0.0

    # 5. Non-deterministic policy -> I05 FAILS
    r_nondet = execute_gauntlet_run(build_nondeterministic_policy_adapter(), budget=b_t2, out_dir=tmp_path / "nondet", requested_tests=("I01", "I05"))
    assert {r.test_id: r.status for r in r_nondet["results"]}["I05"] == TestStatus.FAIL

    # 6. Tampered SCORES.json & denominator -> I06 / verify_run FAILS
    oracle = ExactOraclePolicy()
    run_dir = tmp_path / "clean_oracle"
    execute_gauntlet_run(oracle, budget=b_t2, out_dir=run_dir, requested_tests=("I01", "I02", "I03", "I04", "I05", "C01"))
    assert verify_run(run_dir).verified is True
    tamper_run_scores(run_dir)
    receipt = verify_run(run_dir, write_receipt=False)
    assert receipt.verified is False
    assert receipt.score_mismatches or receipt.denominator_mismatches


def test_data_testers_catch_planted_flaws_and_pass_clean_anchor(tmp_path: Path) -> None:
    b_t1 = build_budget_spec("standard", max_tier="T1")

    # Clean public_anchor_v1 passes D01, D02, D05, D06, D07, D08 without any model training
    panel = build_panel("public_anchor_v1", parents_per_family=2)
    rows = [
        {
            "case_id": c.case_id,
            "parent_id": c.parent_id,
            "family": c.family,
            "renderer": c.renderer,
            "is_edited": c.is_edited,
            "edit_relevance": c.edit_relevance,
            "ladder_level": c.ladder_level,
            "prompt": c.public_prompt,
            "available_actions": list(c.available_actions),
            "value_kind": c.value_kind,
            "gold_op": c.gold_op,
            "gold_payload": c.gold_payload,
            "structural_key": c.structural_key,
        }
        for c in panel.cases
    ]
    clean_ds = DatasetAdapter(subject_id="clean-anchor", splits={"anchor": rows}, intended_recipe={"expected_unique_parents": panel.total_parents})
    res_clean = execute_gauntlet_run(clean_ds, budget=b_t1, out_dir=tmp_path / "clean_ds")
    clean_map = {r.test_id: r.status for r in res_clean["results"]}
    for tid in ("I01", "I02", "I03", "D01", "D02", "D04", "D05", "D06", "D07", "D08"):
        assert clean_map[tid] == TestStatus.PASS, f"{tid} failed on clean anchor: {res_clean['results']}"
    assert res_clean["resource_usage"]["updates_performed"] == 0

    # Duplicated & cross-split leaked -> D02 FAILS
    r_dup = execute_gauntlet_run(build_duplicated_leaked_dataset_adapter(), budget=b_t1, out_dir=tmp_path / "dup", requested_tests=("D01", "D02"))
    assert {r.test_id: r.status for r in r_dup["results"]}["D02"] == TestStatus.FAIL

    # Invalid counterfactual -> D05 FAILS
    r_cf = execute_gauntlet_run(build_broken_counterfactual_dataset_adapter(), budget=b_t1, out_dir=tmp_path / "cf", requested_tests=("D01", "D05"))
    assert {r.test_id: r.status for r in r_cf["results"]}["D05"] == TestStatus.FAIL

    # Shortcut-only dataset -> D06 FAILS
    r_sc = execute_gauntlet_run(build_shortcut_only_dataset_adapter(), budget=b_t1, out_dir=tmp_path / "sc", requested_tests=("D01", "D06"))
    assert {r.test_id: r.status for r in r_sc["results"]}["D06"] == TestStatus.FAIL

    # Ambiguous induction demos -> D07 FAILS
    r_amb = execute_gauntlet_run(build_ambiguous_induction_dataset_adapter(), budget=b_t1, out_dir=tmp_path / "amb", requested_tests=("D01", "D07"))
    assert {r.test_id: r.status for r in r_amb["results"]}["D07"] == TestStatus.FAIL
