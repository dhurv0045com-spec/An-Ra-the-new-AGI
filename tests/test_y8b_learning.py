import json

from experiments.avendi_y8b import learning


def test_inventory_has_unique_json_safe_jobs_for_each_package():
    rows = learning.jobs()
    assert len(rows) == len({row["id"] for row in rows})
    assert {row["package"] for row in rows} == {"D", "A", "P", "R"}
    assert all(json.loads(json.dumps(row)) == row for row in rows)
    assert all({"id", "package", "arm", "seed"} <= row.keys() for row in rows)


def test_program_benchmark_crosses_all_four_interventions_and_solvers_agree():
    rows = learning.program_cases(19, 12)
    assert len(rows) == 48
    for family in range(12):
        siblings = [row for row in rows if row["family"] == family]
        assert {(row["input_parity_changed"], row["answer_changed"]) for row in siblings} == {
            (False, False), (False, True), (True, False), (True, True)
        }
        assert all(learning._backward_solve(row["registers"], row["operations"], row["query"]) == row["expected"]
                   for row in siblings)
        assert len({row["expected"] for row in siblings}) == 2


def test_program_canary_executes_training_and_writes_predictions(tmp_path):
    job = next(row for row in learning.jobs() if row["package"] == "P" and row["arm"] == "reconstruct")
    result = learning.run({**job, "canary": True}, tmp_path, "cpu")
    assert result["status"] == "COMPLETE"
    assert result["updates"] == 2
    assert result["cases"] == 8
    assert result["complete_families"] <= result["families"]
    assert (tmp_path / "weights.pt").is_file()
    rows = json.loads((tmp_path / "predictions.json").read_text())["rows"]
    assert len(rows) == 8
    assert {row["variant"] for row in rows} == {0, 1, 2, 3}
    assert learning.rescore_program_rows(rows)["four_cell_coverage"] is True
    assert set(learning.rescore_program_rows(rows)["shortcut_accuracy"]) == {
        "majority_answer", "initial_queried_register", "input_parity", "register_majority",
        "last_instruction_operand", "first_instruction_operand", "instruction_count",
        "query_only", "program_only", "input_only"
    }


def test_data_arms_and_algorithm_arms_are_not_legacy_arm_aliases():
    # Data treatments and algorithm treatments have native implementations in
    # the worker; there is no remapping to the old more_unique/sham/overfit arms.
    source = open(learning.__file__, encoding="utf-8").read()
    assert '"replay":"more_unique"' not in source
    assert '"compositional":"link_sham"' not in source
    assert '"context_parser":"overfit"' not in source
    for arm in learning.DATA_ARMS:
        assert any(row["package"] == "D" and row["arm"] == arm for row in learning.jobs())


def test_historical_continuous_graph_worker_runs_on_small_cpu_canary(tmp_path):
    job = next(row for row in learning.jobs() if row["id"] == "Y8B-D-graph_fresh_small-7")
    result = learning.run({**job, "canary": True}, tmp_path, "cpu")
    assert result["status"] == "COMPLETE"
    assert result["architecture"] == "historical Y7 continuous executor"
    assert result["result"]["metrics"]["updates_completed"] == 2
    assert result["result"]["data"] == "fresh"
    assert result["result"]["metrics"]["families"] > 0


def test_reader_canary_reports_unfamiliar_syntax_and_no_fallback(tmp_path):
    job = next(row for row in learning.jobs() if row["id"] == "Y8B-R-demo_valid-7")
    result = learning.run({**job, "canary": True}, tmp_path, "cpu")
    assert result["status"] == "COMPLETE"
    assert any(key.startswith("demo_valid/") for key in result["component_scores"])
    assert result["independent_raw_rescore"]["demo_valid"]["cases"] > 0
    assert "11 must match independent graph answer" in result["oracle_contract"]
    rows = json.loads((tmp_path / "predictions.json").read_text())
    assert any(row["cell"] == "demo_valid" for row in rows)
    assert all(row["forks"]["00"]["answer"] is None or isinstance(row["forks"]["00"]["answer"], str)
               for row in rows)


def test_fractional_replay_and_combined_adaptation_are_registered():
    ids = {row["id"] for row in learning.jobs()}
    assert {f"Y8B-D-replay_{n}-7" for n in (0, 35, 50)} <= ids
    assert "Y8B-D-adaptive_combined-7" in ids
    assert "Y8B-R-rerender_fixed-7" in ids
    assert "Y8B-P-subroutines-7" in ids


def test_reusable_program_subroutine_worker_measures_instruction_lesion(tmp_path):
    job = next(row for row in learning.jobs() if row["id"] == "Y8B-P-subroutines-7")
    result = learning.run({**job, "canary": True}, tmp_path, "cpu")
    assert result["status"] == "COMPLETE"
    assert result["lesion_summary"]["cases"] == result["cases"]
    assert result["lesion_summary"]["oracle_answer_changed"] > 0
    raw = json.loads((tmp_path / "predictions.json").read_text())
    assert raw["lesion_summary"] == result["lesion_summary"]


def test_fixed_semantic_graphs_can_be_re_rendered_across_grammars(tmp_path):
    job = next(row for row in learning.jobs() if row["id"] == "Y8B-R-rerender_fixed-7")
    result = learning.run({**job, "canary": True}, tmp_path, "cpu")
    assert result["status"] == "COMPLETE"
    rows = json.loads((tmp_path / "predictions.json").read_text())
    assert {row["grammar"] for row in rows if row["cell"] == "train_memorization"} == {
        "G0_arrow", "G1_bracket", "G2_json", "G3_english", "G4_table",
        "G5_prose_rev", "G6_yaml", "G7_parenthetical", "G8_csv"
    }


def test_replay_all_seeds_and_fractions(tmp_path):
    for job in learning.jobs():
        if job["arm"].startswith("replay_"):
            result = learning.run({**job, "canary": True}, tmp_path / job["id"], "cpu")
            assert result["status"] == "COMPLETE"
            assert result["replayed"] == {"replay_0": 0, "replay_35": 11, "replay_50": 16}[job["arm"]]
            assert result["fresh_draws"] + result["replayed"] == 32


def test_strategy_dispatch(tmp_path):
    for job in learning.jobs():
        if job["arm"].startswith("strategy_") and job["seed"] == 7:
            result = learning.run({**job, "canary": True}, tmp_path / job["id"], "cpu")
            assert result["episodes"][0]["chosen"][job["arm"]]
