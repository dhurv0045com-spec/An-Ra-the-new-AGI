from experiments.v95.world import demonstration_world, execute, generate_case


def test_execution_and_intervention():
    case = generate_case(4, length=12)
    assert execute(case["initial"], case["program"], case["modulus"]) == case["trace"]
    assert (
        sum(a != b for a, b in zip(case["program"], case["intervention"]["program"]))
        == 1
    )
    assert case["final"] != case["intervention"]["final"]
    assert len(case["layouts"]) == 3


def test_identifiability():
    assert demonstration_world(2, 3, 7, 6)["identifiable"]
    assert not demonstration_world(2, 3, 7, 6, ambiguous=True)["identifiable"]


def test_episode_encodings_and_independent_enumeration():
    from experiments.v95.world import (
        make_episode,
        rule_partition,
        tensor_batch,
        verify_private,
    )

    train, test = rule_partition()["train"], rule_partition()["test"]
    assert not set(train) & set(test)
    for seed in range(10):
        e = make_episode(seed, length=5, split="test")
        assert all(tuple(op[2:]) in test for op in e["program"])
        result = verify_private(e)
        assert result["identifiable"] and result["possible_finals"] == [
            tuple(e["final"])
        ]
        assert all(n == 1 for n in result["hypothesis_counts"].values())
        ambiguous = make_episode(seed, length=5, ambiguous=True)
        assert all(
            n == 7 for n in verify_private(ambiguous)["hypothesis_counts"].values()
        )
        assert all(
            row[1] == row[3] and row[2] == row[4]
            for row in ambiguous["private"]["demonstrations"]
        )
        assert e["final"] != e["intervention"]["final"]
    inputs, targets = tensor_batch([1, 2], length=5)
    assert inputs["parsed"].shape == (2, 5, 4)
    assert inputs["private_program"].shape == (2, 5, 3)
    assert targets["trace"].shape == (2, 5, 4)


def test_layouts_are_semantically_identical():
    from experiments.v95.world import decode_raw, execute, make_episode

    for seed in range(20):
        c = make_episode(seed)
        for key, padded in (("raw", False), ("raw_padded", True)):
            p = decode_raw(c[key], len(c["initial"]), padded)
            assert p == c["program"]
            assert execute(c["initial"], p, 7) == c["trace"]


def test_frozen_panel_oracle():
    from experiments.v94.data_budget import solve
    from experiments.v95.frozen import LENGTHS, panel

    for length in LENGTHS:
        for i in range(4):
            p = panel(940019, i, length)
            assert all(len(solve(value)) == length for value in p.values())
            assert solve(p["base"])[0] == solve(p["suffix_replaced"])[0]
