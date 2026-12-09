import pytest
from pathlib import Path

from experiments.avendi_y8b import frozen


def _episode(rows, query, depth, family, world):
    return {"live_rows": rows, "query": query, "depth": depth,
            "family_id": family, "world_id": world}


def test_frozen_variants_run_free_and_oracle_trajectories():
    import torch
    model = frozen.model_factory("categorical", width=96, seed=7).eval()
    episode = _episode([("A0", "B0"), ("B0", "C0")], "A0", 2, "f0", "w0")
    native = frozen._trajectory(model, episode, "native")
    cosine = frozen._trajectory(model, episode, "cosine")
    repaired = frozen._oracle_trajectory(model, episode, "first_error_oracle")
    all_repaired = frozen._oracle_trajectory(model, episode, "all_error_oracle")
    assert len(native["trajectory"]) == len(cosine["trajectory"]) == 3
    assert repaired["trajectory"][0] == all_repaired["trajectory"][0] == "A0"
    assert repaired["gold_path"] == ["A0", "B0", "C0"]
    assert all_repaired["oracle_repairs"] >= repaired["oracle_repairs"]


def test_identity_transition_uses_exact_public_key():
    import torch
    model = frozen.model_factory("categorical", width=96, seed=7).eval()
    state = torch.nn.functional.one_hot(torch.tensor(0), num_classes=64).float()
    native, _ = frozen._transition(model, [("A0", "B0")], state, "native")
    identity, _ = frozen._transition(model, [("A0", "B0")], state, "identity")
    assert torch.equal(native, identity)


def test_paired_family_metric_rejects_unpaired_panels():
    a = [{"family_id": "f0", "correct": True}]
    b = [{"family_id": "f0", "correct": False}]
    assert frozen._paired_family(a, b) == {
        "families": 1, "both_correct": 0, "a_only": 1, "b_only": 0, "both_wrong": 0}
    with pytest.raises(ValueError, match="panels differ"):
        frozen._paired_family(a, [{"family_id": "other", "correct": False}])


def test_confirmation_is_not_a_supported_panel():
    with pytest.raises(ValueError, match="fresh_families"):
        frozen.run(Path("unused.zip"), Path("unused.json"), fresh_families=0)
