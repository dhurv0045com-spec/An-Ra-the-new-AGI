import copy

import pytest

from experiments.v92.decision import build
from experiments.v93.calibration import (
    FEE_MULTIPLIERS,
    _worlds,
    evaluate,
    replay,
)


@pytest.mark.parametrize("arm", ["split_value", "numeric", "value", "raw"])
def test_v93_tiny_calibration_is_replayable(arm):
    result = evaluate(build(arm, "tiny", 37), arm, 37, tiny=True)
    metrics = replay(result)
    assert result["schema"] == "v93-calibration-v1"
    assert set(result["calibration"]) == {"0.5", "1.0", "1.5", "2.0"}
    assert set(result["test"]) == set(result["calibration"])
    assert all(isinstance(value, float) for value in metrics.values())
    assert "test_1.0_calibrated_joint_accuracy" in metrics
    assert "test_1.0_default_purchase_regret_cents" in metrics
    assert result["calibration"]["1.0"]["prompts"] != result["test"]["1.0"]["prompts"]


def test_v93_replay_rejects_modified_labels():
    result = evaluate(build("split_value", "tiny", 41), "split_value", 41, tiny=True)
    broken = copy.deepcopy(result)
    broken["test"]["1.0"]["truth"][0] = (broken["test"]["1.0"]["truth"][0] + 1) % 4
    with pytest.raises(ValueError, match="replay mismatch"):
        replay(broken)


@pytest.mark.parametrize("seed", [601, 617, 643])
def test_v93_production_worlds_are_disjoint_and_fee_unambiguous(seed):
    calibration = _worlds(seed, 32, "calibration")
    test = _worlds(seed, 32, "test")
    assert len(calibration) == len(test) == 128
    cal_prizes = {row["world"][1] for world in calibration for row in world["cases"]}
    test_prizes = {row["world"][1] for world in test for row in world["cases"]}
    assert cal_prizes.isdisjoint(test_prizes)
    cal_prompts = {row["prompt"] for world in calibration for row in world["cases"]}
    test_prompts = {row["prompt"] for world in test for row in world["cases"]}
    assert cal_prompts.isdisjoint(test_prompts)
    for world in calibration + test:
        for row in world["cases"]:
            for multiplier in FEE_MULTIPLIERS:
                from experiments.v9.scoring import oracle
                from experiments.v93.calibration import _prompt_fee

                values = list(oracle(_prompt_fee(row["prompt"], multiplier)).values())
                assert values.count(max(values)) == 1
