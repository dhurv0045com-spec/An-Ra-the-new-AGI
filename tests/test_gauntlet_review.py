"""Adversarial tests of the benchmark itself. CPU and generated public fixtures only."""

import json
from dataclasses import replace

import pytest

from gauntlet.__main__ import main
from gauntlet.adapters import ExactOraclePolicy, RandomBytePolicy
from gauntlet.adapters.base import PredictionOutput, score_case_prediction
from gauntlet.contracts import canonical_sha256
from gauntlet.planner import build_execution_plan
from gauntlet.protocols import build_budget_spec, build_panel
from gauntlet.protocols.panels import (
    solve_closed_loop_bellman,
    solve_public_case,
    task_digest,
)
from gauntlet.registry import build_default_registry
from gauntlet.runner import execute_gauntlet_run
from gauntlet.scoring import compare_cohorts, compare_runs, verify_run
from gauntlet.scoring.decision import panel_health
from gauntlet.scoring.rescore import inventory
from gauntlet.scoring.stats import compute_ece_and_brier
from gauntlet.selfcheck import _stale_input


def run(root, adapter=None, tests=("I05", "C12"), **kw):
    return execute_gauntlet_run(
        adapter or ExactOraclePolicy(),
        out_dir=root,
        requested_tests=tests,
        budget=kw.pop("budget", build_budget_spec()),
        **kw,
    )


def read(root, file):
    return json.loads((root / file).read_bytes())


def reseal(root):
    files = inventory(root)
    (root / "BUNDLE.json").write_text(json.dumps({"files": files, "digest": canonical_sha256(files)}))


def test_forgery_even_after_local_rehash(tmp_path):
    result = run(tmp_path, tests=("I05", "C01", "C12", "C14"))
    assert result["verdict"].verified and not result["scorecard"].rankable
    assert verify_run(tmp_path, expected_digest=read(tmp_path, "BUNDLE.json")["digest"]).verified
    assert not verify_run(tmp_path, expected_digest="0" * 64).verified
    assert not read(tmp_path, "REVIEW.json")["eligible_for_review"]
    scores = read(tmp_path, "SCORES.json")
    by_id = {r["test_id"]: r for r in scores["results"]}
    assert by_id["C14"]["primary_value"] == 1
    shots = by_id["C01"]["submetrics"]["shot_probe_evidence"]
    assert shots[0]["expected_op"] == "ABSTAIN"
    assert shots[-1]["expected_op"] == "ANSWER"
    assert all(s["exact_correct"] for s in shots)
    path = tmp_path / "SCORES.json"
    raw = path.read_bytes()
    for d, k, v in [
        (shots[0], "exact_correct", False),
        (by_id["C12"], "denominator", 1),
        (scores["scorecard"]["rating_profiles"]["cognitive_capabilities"], "score_0_100", 12),
    ]:
        old = d[k]
        d[k] = v
        path.write_text(json.dumps(scores), encoding="utf8")
        reseal(tmp_path)
        assert not verify_run(tmp_path).verified
        d[k] = old
    path.write_bytes(raw)
    ev = tmp_path / "EVIDENCE.jsonl"
    lines = ev.read_bytes().splitlines(keepends=True)
    for altered in ([], lines[:-1], lines + lines[:1]):
        ev.write_bytes(b"".join(altered))
        reseal(tmp_path)
        assert not verify_run(tmp_path).verified
    ev.unlink()
    assert "EVIDENCE.jsonl" in verify_run(tmp_path).missing_artifacts


def test_public_panel_and_injected_staleness(tmp_path):
    panel = build_panel("transfer_v1")
    assert panel_health(panel)["unique_prompts"] == 256
    assert len({c.parent_id for c in panel.cases}) == 64
    assert task_digest(panel) != task_digest(build_panel("transfer_v1", seed=33))
    for seed in (7, 19, 41):
        for case in build_panel("transfer_v1", seed=seed).cases:
            assert solve_public_case({"prompt": case.public_prompt}) == (case.gold_op, case.gold_payload)
    result = run(tmp_path, _stale_input(panel), panel_id=panel.panel_id)
    assert result["verdict"].verified
    c12 = next(r for r in result["results"] if r.test_id == "C12")
    assert (c12.numerator, c12.denominator) == (32, 64)
    assert c12.submetrics["renderer_a_rate"] == c12.submetrics["renderer_b_rate"] == 0.75
    assert c12.submetrics["relevant_edit_joint_rate"] == 0
    assert c12.submetrics["irrelevant_edit_stability_rate"] == 1
    for row in read(tmp_path, "REVIEW.json")["family"].values():
        assert row["changes"]["relevant"]["unchanged_wrong_after_edit"] == 16
        assert row["changes"]["irrelevant"]["both_correct"] == 16
    altered = replace(panel, cases=(replace(panel.cases[0], gold_payload="wrong"), *panel.cases[1:]))
    assert not verify_run(tmp_path, external_panel=altered).verified
    assert panel_health(build_panel(parents_per_family=4))["duplicate_views"] > 0


def test_comparison_inference_blockers(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    run(a, RandomBytePolicy(), run_id="a")
    run(b, run_id="b")
    pair = compare_runs([a, b]).paired_tests["b"]
    assert (pair["parents_gained"], pair["parents_lost"], pair["parents"]) == (44, 0, 44)
    assert not compare_cohorts([a, a], [b])["compatible"]
    exp = dict(attempted_updates=10, successful_updates=10, effective_batch_size=4)
    assert not compare_cohorts([a], [b], exposure_by_run={"a": exp})["compatible"]
    assert not compare_cohorts(
        [a], [b], exposure_by_run={"a": dict(exp, seed=7), "b": dict(exp, seed=19)}
    )["compatible"]
    (a / "REVIEW.json").write_text("{}")
    forged = compare_runs([a, b], require_compatible=False)
    assert not forged.compatible and not forged.paired_tests
    assert not compare_cohorts([a], [b], require_compatible=False)["compatible"]
    assert main(["diagnose", "--run", str(a)]) == 2


def test_seed_order_does_not_define_pairing(tmp_path):
    roots = [tmp_path / str(i) for i in range(4)]
    table = {}
    for i, (d, seed) in enumerate(zip(roots, (7, 19, 19, 7), strict=True)):
        run(d, run_id=str(i))
        table[str(i)] = dict(
            attempted_updates=4, successful_updates=4, effective_batch_size=2, seed=seed
        )
    report = compare_cohorts(roots[:2], roots[2:], exposure_by_run=table)
    assert report["compatible"] and report["matched_seeds"] == [7, 19]


@pytest.mark.parametrize(
    "options",
    [{"max_wall_seconds": 0}, {"max_examples": 0}, {"max_examples": 5}, {"max_inference_tokens": 0}],
)
def test_no_partial_run_qualifies(tmp_path, options):
    result = run(tmp_path, budget=build_budget_spec(**options))
    assert result["verdict"].verdict == "INCOMPLETE"
    assert result["scorecard"].published_overall_score is None
    assert read(tmp_path, "REVIEW.json")["joint_parent_ci"] is None


def test_plan_and_cli(tmp_path, capsys):
    with pytest.raises(ValueError, match="Unknown test"):
        build_execution_plan(
            ExactOraclePolicy().manifest,
            build_budget_spec(),
            build_default_registry(),
            requested_tests=("C99",),
        )
    with pytest.raises(ValueError):
        build_budget_spec(max_examples=-1)
    args = ["--subject", "model", "--policy", "oracle", "--panel", "transfer_v1", "--tests", "C12"]
    assert main(["plan", *args]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert "I05" in plan["selected_tests"]
    assert main(["run", *args, "--strict", "--out", str(tmp_path)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["review"]["joint_parents_correct"] == 64
    assert main(["diagnose", "--run", str(tmp_path), "--out", str(tmp_path)]) == 0
    assert (tmp_path / "FOLLOWUP.json").is_file()
    assert plan["plan_digest"] == read(tmp_path, "RUN_MANIFEST.json")["plan"]["plan_digest"]
    assert (
        main(["verify", "--strict", "--run", str(tmp_path), "--digest", summary["bundle_sha256"]]) == 0
    )
    assert (
        main(["run", *args, "--budget-seconds", "0", "--strict", "--out", str(tmp_path / "blocked")])
        == 2
    )


def test_strict_math_and_output_contract():
    with pytest.raises(ValueError):
        solve_closed_loop_bellman(
            {
                "s": {
                    "actions": {"q": [{"reward": 0, "probability": -1}, {"reward": 1, "probability": 2}]}
                }
            }
        )
    for xs in ([0.7, 0.5], [float("nan")], [1.5]):
        with pytest.raises(ValueError):
            compute_ece_and_brier(xs, [True])
    case = build_panel("transfer_v1").cases[0]
    pred = PredictionOutput(f"{case.gold_op}:{case.gold_payload}")
    assert score_case_prediction(case, pred).exact_correct
    for invalid in (
        replace(pred, valid_utf8=False),
        replace(pred, terminated_by_eos=False),
        replace(pred, generated_bytes=999),
    ):
        assert not score_case_prediction(case, invalid).exact_correct


def test_interrupted_evaluation_restores_only_matching_evidence(tmp_path, monkeypatch):
    from gauntlet import runner

    original = runner._atomic_write_text

    def interrupt(path, text):
        original(path, text)
        if path.name == ".partial_results.json" and len(json.loads(text)["rows"]) == 2:
            raise KeyboardInterrupt()

    with monkeypatch.context() as m:
        m.setattr(runner, "_atomic_write_text", interrupt)
        with pytest.raises(KeyboardInterrupt):
            run(tmp_path)
    with pytest.raises(ValueError, match="incompatible partial"):
        run(tmp_path, resume=True, panel_id="transfer_v1")
    result = run(tmp_path, resume=True)
    assert result["verdict"].verified
    assert all(r.from_cache for r in result["results"])
    assert read(tmp_path, "REVIEW.json")["joint_parents_correct"] == 44
    assert not (tmp_path / ".partial_results.json").exists()


def test_declared_tier_scope_and_corrupt_cache(tmp_path):
    command = [
        "run",
        "--subject",
        "model",
        "--policy",
        "oracle",
        "--tests",
        "I01,C01",
        "--max-tier",
        "T1",
        "--strict",
        "--out",
        str(tmp_path),
    ]
    assert main(command) == 2
    assert read(tmp_path, "REVIEW.json")["unavailable_requests"]["C01"] == "NOT_RUN_TIER_CAP"
    cache = tmp_path / "cache"
    run(tmp_path / "one", cache_dir=cache)
    shard = next(cache.glob("*.json"))
    shard.write_text("{}")
    with pytest.raises(ValueError, match="Invalid cache shard"):
        run(tmp_path / "two", cache_dir=cache)
