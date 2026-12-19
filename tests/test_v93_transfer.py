from types import SimpleNamespace

import torch
from torch import nn

from experiments.v93 import transfer


class TinyCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(width=8, context_length=128)
        self.emb = nn.Embedding(260, 8)

    def forward_hidden(self, ids, positions, mask):
        assert ids.ndim == 2 and mask.shape == (
            ids.shape[0],
            1,
            ids.shape[1],
            ids.shape[1],
        )
        return self.emb(ids)


class TinyBase(nn.Module):
    def __init__(self):
        super().__init__()
        self.core = TinyCore()


def test_wrap_uses_core_and_returns_16_class_logits():
    model = transfer.wrap(TinyBase(), 9)
    assert model.base is not None
    assert model.readout.out_features == 16
    assert model(["x=03;ops=G,T;answer="]).shape == (1, 16)


def test_b_examples_are_identical_across_arms_and_seed_relabeling_is_fresh():
    assert transfer._sample("catalyst", 4, 20, 5, 10) == transfer._sample(
        "direct", 4, 20, 5, 10
    )
    assert transfer._permutation(4) != transfer._permutation(5)


def test_microbatch_loss_backpropagates_and_replay_is_flat_numeric():
    model = transfer.wrap(TinyBase(), 11)
    value = transfer.loss(model, "catalyst", 11, 0, 3, 8)
    value.backward()
    assert torch.isfinite(value)
    assert model.readout.weight.grad is not None
    result = transfer.evaluate(model, "catalyst", 11)
    scores = transfer.replay(result)
    assert set(scores) == {
        "primitive",
        "b_fit",
        "g",
        "a_shared",
        "rival_distinct",
        "t_distinct",
        "catalyst",
        "u",
        "cross_task",
        "long",
        "overall",
    }
    assert all(isinstance(v, float) for v in scores.values())


def test_operator_catalyst_separates_v92_rival():
    assert tuple(transfer._apply(i, (1, 0)) for i in range(16)) != tuple(
        transfer._apply(i, (1, 0), (transfer.G, transfer.RIVAL, transfer.U))
        for i in range(16)
    )


def test_transfer_manipulates_only_fourth_a_word():
    from experiments.v92.operators import curriculum

    for arm, control in (
        ("direct", "direct"),
        ("hidden", "hidden"),
        ("catalyst", "catalyst"),
    ):
        assert transfer._curriculum(arm, False) == curriculum("bound_" + control, False)
        assert transfer._curriculum(arm, True) == transfer.PANELS["b_fit"]
