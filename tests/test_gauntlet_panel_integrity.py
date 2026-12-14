"""Coverage and paired evidence checks for the v3 decision scorer."""

import pytest

from gauntlet.v3.benchmarks import build_v3_fresh_decision_panel, score_decision_predictions


@pytest.fixture
def panel():
    return build_v3_fresh_decision_panel(pairs_per_stake=4)


def test_split_denominators_and_keyed_replay(panel):
    cases = panel["cases"]
    predictions = {c["case_id"]: "INVALID" if c["is_unseen_stake"] else c["gold_action"]
                   for c in reversed(cases)}
    scores = score_decision_predictions(cases, predictions)
    fresh, seen = (scores["by_split"][k] for k in ("fresh", "seen"))
    assert scores["joint_accuracy"] == 8 / 28
    assert seen["joint_parents"] == 8 and seen["joint_accuracy"] == 1
    assert fresh["joint_parents"] == 20 and fresh["joint_accuracy"] == 0
    assert fresh["mean_regret_cents"] > 0 and seen["mean_regret_cents"] == 0
    assert fresh["query_recall"] == 0 and seen["query_recall"] == 1
    assert scores["by_stake"]["80"]["joint_accuracy"] == 1
    assert scores["by_stake"]["380"]["joint_accuracy"] == 0
    assert scores["parent_joint_outcomes"] == (seen["parent_joint_outcomes"] | fresh["parent_joint_outcomes"])
    predictions["unregistered"] = predictions.pop(cases[0]["case_id"])
    with pytest.raises(ValueError):
        score_decision_predictions(cases, predictions)


def test_missing_or_duplicate_records_never_score(panel):
    cases = panel["cases"]
    preds = [c["gold_action"] for c in cases]
    for bad in ([], preds[:1], preds[:2], preds[:-1], preds + ["QUERY"]):
        with pytest.raises(ValueError):
            score_decision_predictions(cases, bad)
    with pytest.raises(ValueError):
        score_decision_predictions(cases[:-1], preds[:-1])
    for patch in ({"leg": "low_fee"}, {"case_id": cases[0]["case_id"]},
                  {"is_unseen_stake": False}, {"p_a": 0.01}, {"fee_cents": 1}):
        with pytest.raises(ValueError):
            score_decision_predictions([cases[0], {**cases[1], **patch}], preds[:2])


def test_format_roster_integrity(panel):
    cases, views = panel["cases"], panel["format_cases"]
    actions = [c["gold_action"] for c in cases]
    preds = [c["gold_action"] for c in views]

    def score(rows, outputs):
        return score_decision_predictions(cases, actions, format_cases=rows, format_predictions=outputs)

    result = score(views, preds)
    assert result["format_flip_rate"] == 0
    assert result["by_split"]["seen"]["format_flip_rate"] is None
    for bad_rows, bad_preds in ((views, preds[:-1]), (views[:-1], preds[:-1]), (views, None),
                                (views[1:] + views[1:2], preds),
                                ([{**views[0], "parent_case_id": "unknown"}] + views[1:], preds),
                                ([{**views[0], "gold_action": "wrong"}] + views[1:], preds)):
        with pytest.raises(ValueError):
            score(bad_rows, bad_preds)


def test_saved_seed223_replay_exposes_repeated_prompts(panel):
    from pathlib import Path
    import json

    result = Path(__file__).resolve().parents[1] / "Experiment Result/Gauntlet/V3_1_REPLAY/seed223.json"
    data = json.loads(result.read_text())
    assert data["panel_sha256"] == panel["digest"]
    for key, expected, hits in (("value", 5, 14), ("numeric", 0, 15)):
        receipt = data["subjects"][f"core-{key}-223"]
        scores = score_decision_predictions(panel["cases"], receipt["actions"],
            format_cases=panel["format_cases"], format_predictions=receipt["format_actions"])
        fresh = scores["by_split"]["fresh"]
        assert fresh["query_recall"] == hits / 20
        assert fresh["distinct_pairs"] == 17
        assert fresh["equal_pair_weight"] == {"joint_accuracy": expected / 17, "query_recall": 12 / 17}
        assert scores["by_split"]["seen"]["distinct_pairs"] == 5
