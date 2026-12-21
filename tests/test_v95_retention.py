import json

import torch

from experiments.v95 import retention


def test_variants_and_tiny_training():
    torch.set_num_threads(1)
    assert len(retention.variants()) == 18
    for variant in retention.variants():
        model, opt = retention.build(variant, 601, "cpu", True)
        for step in (0, 4):
            opt.zero_grad(set_to_none=True)
            loss = retention.loss(model, variant, 601, step, True)
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()


def test_off_has_no_action_gradient():
    torch.set_num_threads(1)
    model, _ = retention.build("ab_op0_decision0", 601, "cpu", True)
    retention.loss(model, "ab_op0_decision0", 601, 4, True).backward()
    assert model.base.actions.weight.grad is None


def test_restore_components_and_preserve_weights(monkeypatch):
    model, _ = retention.build(retention.variants()[0], 601, "cpu", True)
    boundary = {k: v.clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        model.base.actions.weight.add_(1)
        next(model.base.core.parameters()).add_(2)
        model.maps[0].add_(3)
        model.to_map.weight.add_(4)
    end = {k: v.clone() for k, v in model.state_dict().items()}

    def fake(base, tiny):
        return {
            "local": float(base.actions.weight.sum()),
            "shared": float(next(base.core.parameters()).sum()),
        }

    def op(model, *args):
        return {
            "maps": float(model.maps[0].sum()),
            "projection": float(model.to_map.weight.sum()),
        }

    monkeypatch.setattr(retention, "_reference", fake)
    monkeypatch.setattr(retention.operators, "evaluate", op)
    monkeypatch.setattr(retention, "_operator_readouts", lambda model, seed: {})
    model.train()
    report = retention.restore_probe(model, boundary, 601, True)
    json.dumps(report)
    assert report["local"]["decision"]["local"] == report["joint"]["decision"]["local"]
    assert (
        report["shared"]["decision"]["shared"] == report["joint"]["decision"]["shared"]
    )
    assert (
        report["endpoint"]["decision"]["local"] != report["local"]["decision"]["local"]
    )
    assert report["endpoint"]["operator"]["maps"] != report["maps"]["operator"]["maps"]
    assert (
        report["endpoint"]["operator"]["projection"]
        != report["projection"]["operator"]["projection"]
    )
    assert report["operator_joint"]["operator"] == {
        "maps": report["maps"]["operator"]["maps"],
        "projection": report["projection"]["operator"]["projection"],
    }
    assert model.training and all(
        torch.equal(v, model.state_dict()[k]) for k, v in end.items()
    )
