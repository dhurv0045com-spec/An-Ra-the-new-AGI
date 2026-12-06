"""Qualification tests for Cognition (C01-C13), Anti-Fabrication Diagnostics, Comparison & CLI."""

from __future__ import annotations

from pathlib import Path

from experiments.x7.models import build_x7_model

from gauntlet.__main__ import main as cli_main
from gauntlet.adapters import (
    ExactOraclePolicy,
    FamilyShortcutPolicy,
    LastRowCopyPolicy,
    RandomBytePolicy,
    save_x7_checkpoint_for_gauntlet,
)
from gauntlet.contracts import EpistemicStatus, TestTier
from gauntlet.protocols import build_budget_spec
from gauntlet.runner import execute_gauntlet_run
from gauntlet.scoring import compare_runs, verify_run


def test_oracle_scores_100_and_shortcuts_fail_four_view_joint(tmp_path: Path) -> None:
    budget = build_budget_spec("standard", max_tier=TestTier.T2)

    # Exact public-only oracle scores 100% across C01..C12 including 4-view joint & challenge probes
    res_orac = execute_gauntlet_run(
        ExactOraclePolicy(),
        budget=budget,
        out_dir=tmp_path / "oracle_std",
        include_challenge_panel=True,
    )
    by_id = {r.test_id: r for r in res_orac["results"]}
    assert res_orac["scorecard"].integrity_gate_passed is True
    assert by_id["C12"].primary_value == 1.0
    assert by_id["C11"].submetrics["mean_bellman_regret"] == 0.0
    assert res_orac["scorecard"].published_overall_score == 100.0
    assert verify_run(tmp_path / "oracle_std").verified is True

    # Shortcut & random policies fail 4-view joint
    for name, pol in (
        ("shortcut", FamilyShortcutPolicy()),
        ("last_row", LastRowCopyPolicy()),
        ("random", RandomBytePolicy()),
    ):
        r_neg = execute_gauntlet_run(pol, budget=budget, out_dir=tmp_path / name)
        c12 = {r.test_id: r for r in r_neg["results"]}["C12"]
        assert c12.primary_value is not None and c12.primary_value < 0.25


def test_diagnostics_enforces_anti_fabrication_and_localizes_planted_faults(tmp_path: Path) -> None:
    # Low cognition score WITHOUT white-box lesions MUST emit OBSERVED_LIMITATION_CAUSE_UNKNOWN
    budget = build_budget_spec("quick", max_tier=TestTier.T2)
    r_rand = execute_gauntlet_run(
        RandomBytePolicy(),
        budget=budget,
        out_dir=tmp_path / "rand_diag",
        requested_tests=("I01", "I04", "I05", "C01", "C02", "C12"),
    )
    findings = r_rand["diagnostics"]["findings"]
    assert any(f["epistemic_status"] == EpistemicStatus.OBSERVED_LIMITATION_CAUSE_UNKNOWN.value for f in findings)
    unknown_f = [f for f in findings if f["epistemic_status"] == EpistemicStatus.OBSERVED_LIMITATION_CAUSE_UNKNOWN.value][0]
    assert len(unknown_f["competing_hypotheses"]) >= 2
    assert len(unknown_f["discriminating_next_tests"]) >= 1

    # Action-correct but payload-wrong pattern (FamilyShortcut on C06/C01) triggers bottleneck hint cleanly
    r_sc = execute_gauntlet_run(
        FamilyShortcutPolicy(),
        budget=budget,
        out_dir=tmp_path / "sc_diag",
        requested_tests=("I01", "I04", "I05", "C01", "C06", "C12"),
    )
    assert r_sc["diagnostics"]["finding_count"] >= 1


def test_comparability_gate_rejects_mismatched_profiles_and_pairs_compatible_runs(tmp_path: Path) -> None:
    b_std = build_budget_spec("standard", max_tier=TestTier.T2)
    b_quick = build_budget_spec("quick", max_tier=TestTier.T2)

    d_orac = tmp_path / "orac_std"
    d_rand = tmp_path / "rand_std"
    d_quick = tmp_path / "orac_quick"
    execute_gauntlet_run(ExactOraclePolicy(), budget=b_std, out_dir=d_orac)
    execute_gauntlet_run(RandomBytePolicy(), budget=b_std, out_dir=d_rand)
    execute_gauntlet_run(ExactOraclePolicy(), budget=b_quick, out_dir=d_quick)

    cmp_ok = compare_runs([d_rand, d_orac], require_compatible=True)
    assert cmp_ok.compatible is True
    paired = next(iter(cmp_ok.paired_tests.values()))
    assert paired["delta_rate"] > 0.7
    assert paired["mcnemar"]["p_value"] < 1e-6

    cmp_bad = compare_runs([d_orac, d_quick], require_compatible=True)
    assert cmp_bad.compatible is False
    assert cmp_bad.incompatibility_reasons


def test_end_to_end_cli_on_two_disposable_checkpoints(tmp_path: Path) -> None:
    ckpt_a = save_x7_checkpoint_for_gauntlet(
        build_x7_model("Base", "tiny", seed=7), tmp_path / "base.pt", architecture="Base", scale="tiny", is_fixture=True
    )
    ckpt_b = save_x7_checkpoint_for_gauntlet(
        build_x7_model("P-Ref+", "tiny", seed=7), tmp_path / "pref.pt", architecture="P-Ref+", scale="tiny", is_fixture=True
    )
    run_a = tmp_path / "run_base"
    run_b = tmp_path / "run_pref"
    cmp_dir = tmp_path / "cmp_out"

    assert cli_main(["discover"]) == 0
    assert cli_main(["list", "--category", "data"]) == 0
    assert cli_main(["run", "--subject", "checkpoint", "--checkpoint", str(ckpt_a), "--profile", "standard", "--max-tier", "T2", "--out", str(run_a)]) == 0
    assert cli_main(["run", "--subject", "checkpoint", "--checkpoint", str(ckpt_b), "--profile", "standard", "--max-tier", "T2", "--out", str(run_b)]) == 0
    assert cli_main(["diagnose", "--run", str(run_b)]) == 0
    assert cli_main(["compare", "--runs", str(run_a), str(run_b), "--require-compatible", "--out", str(cmp_dir), "--csv", str(cmp_dir / "table.csv")]) == 0
    assert cli_main(["verify", "--run", str(run_a), "--strict"]) == 0
    assert cli_main(["verify", "--run", str(run_b), "--strict"]) == 0
    assert (cmp_dir / "COMPARISON.json").is_file()
    assert (cmp_dir / "table.csv").is_file()
