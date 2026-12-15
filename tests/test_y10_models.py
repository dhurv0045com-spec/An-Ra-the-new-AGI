"""Focused CPU engineering checks for the Y10 learned executors."""
import torch

from experiments.avendi_y10 import models


def register_batch(batch_size=6, steps=4):
    g = torch.Generator().manual_seed(23)
    init = torch.randint(0, 2, (batch_size, 8), generator=g)
    ops = torch.zeros(batch_size, steps, 5, dtype=torch.long)
    # Exercise copy, swap, conditional, not, xor, and, or.
    ops[:, :, 0] = torch.tensor([0, 1, 2, 3])[:steps]
    ops[:, :, 1:] = torch.randint(0, 8, (batch_size, steps, 4), generator=g)
    trace = torch.randint(0, 2, (batch_size, steps, 8), generator=g)
    return {"init": init, "ops": ops, "trace": trace,
            "query": torch.randint(0, 8, (batch_size,), generator=g),
            "y": torch.randint(0, 2, (batch_size,), generator=g)}


def graph_batch(batch_size=5, steps=3, entities=32, relations=4):
    g = torch.Generator().manual_seed(29)
    tables = torch.stack([torch.stack([torch.randperm(entities, generator=g) for _ in range(relations)])
                          for _ in range(batch_size)])
    ops = torch.randint(0, 4, (batch_size, steps, 5), generator=g)
    ops[..., 1] %= relations
    ops[..., 2] %= relations
    return {"init": torch.randint(0, entities, (batch_size, 2), generator=g),
            "ops": ops, "trace": torch.randint(0, entities, (batch_size, steps, 2), generator=g),
            "query": torch.zeros((batch_size,), dtype=torch.long),
            "y": torch.randint(0, entities, (batch_size,), generator=g),
            "tables": tables, "tags": torch.randint(0, 2, (batch_size, entities), generator=g)}


def test_register_arms_forward_loss_and_parameter_cap():
    batch = register_batch()
    shapes = {}
    for arm in ("endpoint", "final-vector", "dense", "sham", "dense-shuffled",
                "final-vector-shuffled", "bypass", "corrective", "clean"):
        model = models.build("register", arm, seed=7)
        out = model(batch)
        assert out["logits"].shape == (6, 2)
        assert out["states"].shape == (6, 4, 8, 2)
        assert out["slots"].shape == (6, 4, 8, 96)
        loss = models.loss(model, batch, arm, 17)
        loss.backward()
        assert torch.isfinite(loss)
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
        shapes[arm] = sum(p.numel() for p in model.parameters())
    assert max(shapes.values()) < 2_000_000


def test_gru_is_monolithic_and_diagnostic_gradients_are_real():
    batch = register_batch()
    model = models.build("register", "gru", 11)
    out = model(batch)
    assert out["logits"].shape == (6, 2)
    assert out["slots"].shape == (6, 4, 1, 96)
    receipt = models.diagnostics(models.build("register", "dense", 11), batch, "dense")
    assert {"endpoint_grad_norm", "dense_grad_norm", "endpoint_dense_grad_cosine",
            "sham_accidental_matches", "sham_label_count"} <= set(receipt)
    assert receipt["endpoint_grad_norm"] > 0 and receipt["dense_grad_norm"] > 0


def test_intervention_swaps_one_slot_and_continues_suffix():
    batch = register_batch(batch_size=3, steps=4)
    model = models.build("register", "dense", 3)
    donor = torch.randn(3, 96)
    out = model(batch, cut=2, slot=1, donor=donor)
    assert out["slots"].shape == (3, 4, 8, 96)
    torch.testing.assert_close(out["slots"][:, 1, 1], donor)


def test_graph_tables_are_consumed_with_entity_class_outputs():
    batch = graph_batch()
    model = models.build("graph", "dense", 13)
    out = model(batch)
    assert out["logits"].shape == (5, 128)
    assert out["states"].shape == (5, 3, 2, 128)
    loss = models.loss(model, batch, "dense", 4)
    loss.backward()
    assert torch.isfinite(loss)


def test_recovery_returns_policy_evidence_and_costs():
    batch = register_batch(batch_size=7, steps=2)
    batch.update({"fault_mask": torch.tensor([0, 0, 0, 1, 1, 1, 1], dtype=torch.bool),
                  "clean_mask": torch.tensor([1, 1, 1, 0, 0, 0, 0], dtype=torch.bool),
                  "fault_prev": torch.randn(7, 96), "fault_result": torch.randn(7, 96),
                  "fault_instruction": torch.randn(7, 8)})
    model = models.build("register", "corrective", 19)
    result = models.recovery(model, batch, 19)
    assert result["actions"].shape == (7, 4)
    assert result["reward"].shape == result["clean_cost"].shape == (7, 4)
    assert result["verifier_logits"].shape == (7,)
    assert torch.all(result["clean_cost"][1::2, 0] == 0)
    assert torch.all(result["clean_cost"][1::2, 1] == 1)
    assert result["utility"].shape == result["clean_accuracy"].shape == (7,)
    assert result["never"].shape == result["always"].shape == result["random"].shape == (7,)


def test_corrective_and_clean_verifier_losses_have_identical_checkpoint_shapes():
    batch = register_batch(batch_size=4, steps=3)
    dense = models.build("register", "dense", 31)
    corrective = models.build("register", "corrective", 31)
    clean = models.build("register", "clean", 31)
    assert dense.state_dict().keys() == corrective.state_dict().keys() == clean.state_dict().keys()
    opt = torch.optim.AdamW(corrective.parameters(), lr=3e-4)
    value = models.loss(corrective, batch, "corrective", 5)
    opt.zero_grad(); value.backward(); opt.step()
    assert torch.isfinite(value)
