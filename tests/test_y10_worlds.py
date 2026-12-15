import numpy as np
import torch

from experiments.avendi_y10.worlds import (
    audit, panel, register_oracle, swaps, train_batch,
)


def test_train_batches_are_cpu_flat_and_frozen_with_shuffled_schedule():
    for world in ("register", "graph"):
        a = train_batch(world, 19, 0, batch_size=3, updates=2)
        b = train_batch(world, 19, 0, batch_size=3, updates=2)
        assert all(v.device.type == "cpu" and v.dtype == torch.long for v in a.values())
        assert all(torch.equal(a[k], b[k]) for k in a)
        assert a["init"].shape == (3, 8 if world == "register" else 2)
        assert a["ops"].shape == (3, 2, 5)
        assert a["trace"].shape == (3, 2, 8 if world == "register" else 2)
        # A complete frozen batch appears at exactly one position in the
        # shuffled schedule, rather than being regenerated from step number.
        shuffled = [train_batch(world, 19, i, shuffled=True, batch_size=3, updates=2) for i in range(2)]
        assert sorted(tuple(x["ops"].flatten().tolist()) for x in shuffled) == sorted(
            tuple(train_batch(world, 19, i, batch_size=3, updates=2)["ops"].flatten().tolist()) for i in range(2)
        )


def test_panel_order_and_register_oracle_prefixes():
    p = panel("register", 7, "dev", 4, 5)
    assert p["ops"].shape == (30, 4, 5)
    for i in range(30):
        state, trace = register_oracle(p["init"][i].numpy(), p["ops"][i].numpy(), int(p["query"][i]))
        assert np.array_equal(trace[1:], p["trace"][i].numpy())
        assert int(state[int(p["query"][i])]) == int(p["y"][i])
    families = p["y"].reshape(5, 6)
    assert torch.equal(families[:, 0], families[:, 1])  # alpha rename
    assert torch.equal(families[:, 0], families[:, 2])  # independent reordering
    assert torch.equal(families[:, 0], families[:, 3])  # irrelevant edit
    assert torch.equal(families[:, 4], families[:, 5])  # renamed decisive edit


def test_graph_bounds_and_sibling_swap_truth():
    p = panel("graph", 41, "transfer", 24, 4)
    assert p["query"].eq(0).all()
    assert int(p["init"].max()) < 128 and int(p["tables"].max()) < 128
    assert int(p["y"].max()) < 128
    families = p["y"].reshape(4, 6)
    expected_renamed = []
    for i in range(4):
        pidx = torch.roll(torch.arange(128), shifts=(41 + i + 1) % 127 + 1)
        expected_renamed.append(pidx[families[i, 0]])
    assert torch.equal(families[:, 1], torch.stack(expected_renamed))
    assert torch.equal(families[:, 0], families[:, 2])
    assert torch.equal(families[:, 0], families[:, 3])
    assert torch.all(families[:, 0] != families[:, 4])
    left, right, cut, slot, unused, exp_l, exp_r = swaps("graph", 83, "dev", 4, 8)
    assert cut == 2 and slot == 1 and unused == -1
    assert torch.equal(left["tables"], right["tables"])
    assert torch.equal(left["tags"], right["tags"])
    assert torch.equal(left["trace"][:, :cut, 0], right["trace"][:, :cut, 0])
    assert torch.equal(exp_l[::2] != exp_r[::2], torch.ones(4, dtype=torch.bool))
    assert torch.equal(exp_l[1::2], exp_r[1::2])


def test_split_panel_isolation_and_controls_audit():
    a = panel("register", 101, "dev", 4, 16)
    b = panel("register", 101, "confirm", 12, 16)
    ak = {tuple(a["ops"][i].flatten().tolist()) for i in range(0, 96, 6)}
    bk = {tuple(b["ops"][i].flatten().tolist()) for i in range(0, 96, 6)}
    assert not (ak & bk)
    receipt = audit()
    assert receipt["status"] == "PASS"
    assert set(receipt["worlds"]) == {"register", "graph"}
