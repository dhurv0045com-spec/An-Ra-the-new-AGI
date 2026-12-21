import copy
import json

import pytest
import torch

from experiments.v95 import donors


def test_factorial_and_matched_epoch():
    assert len(donors.variants()) == 14
    a = [
        r["canonical_key"]
        for s in range(32)
        for r in donors._batch("x9_curator_n07_adamw", 7, s, True)
    ]
    b = [
        r["canonical_key"]
        for s in range(32)
        for r in donors._batch("x9_fresh_n07_adamw", 7, s, True)
    ]
    assert sorted(a) == sorted(b)


@pytest.mark.parametrize(
    "variant",
    ["x4_opbank", "x4_densectrl", "x4_opbank_pointer_mute", "x9_curator_n07_adamw"],
)
def test_tiny_train_eval_and_replay(variant):
    torch.set_num_threads(1)
    model, opt = donors.build(variant, 7, "cpu", True)
    value = donors.loss(model, variant, 7, 0, True)
    assert torch.isfinite(value)
    value.backward()
    if variant == "x4_opbank":
        assert model.op_U.grad is not None and model.op_U.grad.norm().item() > 0
        before = model.op_U.detach().clone()
    opt.step()
    if variant == "x4_opbank":
        assert not torch.equal(before, model.op_U)
    result = donors.evaluate(model, variant, 7, True)
    assert donors.replay(variant, 7, True, result) == result["metrics"]
    json.dumps(result)
    corrupt = copy.deepcopy(result)
    corrupt["metrics"]["dev_comp"]["correct"] = -1
    with pytest.raises(ValueError):
        donors.replay(variant, 7, True, corrupt)
    assert getattr(model, "_ablation_mode", "none") == "none"
