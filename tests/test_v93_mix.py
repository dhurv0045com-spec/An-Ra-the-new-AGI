import copy

import pytest
import torch

from experiments.v93 import mix


def test_v93_arms_share_initialization_and_have_finite_gradients():
    for arm in mix.ARMS:
        model = mix.build(arm, "tiny", 29)
        value = mix.loss(model, arm, 29, 0, 4)
        assert value.ndim == 0 and torch.isfinite(value)
        value.backward()
        assert any(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in model.parameters()
        )


def test_v93_shared_sequence_stream_and_residue_treatment():
    standard = mix._comp(31, 7, balanced=False)
    combo = mix._comp(31, 7, balanced=True)
    assert [r["depth"] for r in standard] == [r["depth"] for r in combo]
    assert [r["prompt"].split("Ops=[", 1)[1].split("]", 1)[0] for r in standard] == [
        r["prompt"].split("Ops=[", 1)[1].split("]", 1)[0] for r in combo
    ]
    assert all(
        __import__(
            "experiments.x9.data", fromlist=["canonical_bucket"]
        ).canonical_bucket(r["canonical_key"])
        == "train"
        for r in combo
    )


def test_v93_tiny_evaluate_replay_and_gauntlet_public_bridge():
    arm = "value_combo"
    result = mix.evaluate(mix.build(arm, "tiny", 37), arm, 37)
    metrics = mix.replay(result)
    assert {"composition", "regret", "joint"} <= metrics.keys()
    assert all(0 <= metrics[key] <= 1 for key in ("composition", "joint", "accuracy"))
    changed = copy.deepcopy(result)
    changed["decision"]["actions"][0] = (changed["decision"]["actions"][0] + 1) % 4
    with pytest.raises(ValueError, match="actions do not match logits"):
        mix.replay(changed)


def test_production_panel_support():
    from collections import Counter

    for seed in (601, 617, 643):
        rows = mix._depth_panel(seed)
        assert Counter(r["depth"] for r in rows) == {
            1: 11,
            2: 45,
            3: 128,
            4: 128,
            5: 128,
        }
        assert len({r["canonical_key"] for r in rows}) == 440
        assert all(mix.canonical_bucket(r["canonical_key"]) != "train" for r in rows)
