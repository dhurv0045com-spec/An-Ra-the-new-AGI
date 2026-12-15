"""Focused CPU engineering checks for the upgraded Y10 learned executors."""
import torch

from anra_v5 import palantiri as p
from experiments.avendi_y10 import models, worlds


def register_batch(batch_size=6, steps=4):
    g = torch.Generator().manual_seed(23)
    init = torch.randint(0, 2, (batch_size, 8), generator=g)
    ops = torch.zeros(batch_size, steps, 5, dtype=torch.long)
    ops[:, :, 0] = torch.tensor([0, 1, 2, 3])[:steps]
    ops[:, :, 1:] = torch.randint(0, 8, (batch_size, steps, 4), generator=g)
    trace = torch.randint(0, 2, (batch_size, steps, 8), generator=g)
    return {
        "init": init,
        "ops": ops,
        "trace": trace,
        "query": torch.randint(0, 8, (batch_size,), generator=g),
        "y": torch.randint(0, 2, (batch_size,), generator=g),
    }


def graph_batch(batch_size=5, steps=3, entities=32, relations=4):
    g = torch.Generator().manual_seed(29)
    tables = torch.stack(
        [torch.stack([torch.randperm(entities, generator=g) for _ in range(relations)]) for _ in range(batch_size)]
    )
    ops = torch.randint(0, 4, (batch_size, steps, 5), generator=g)
    ops[..., 1] %= relations
    ops[..., 2] %= relations
    return {
        "init": torch.randint(0, entities, (batch_size, 2), generator=g),
        "ops": ops,
        "trace": torch.randint(0, entities, (batch_size, steps, 2), generator=g),
        "query": torch.zeros((batch_size,), dtype=torch.long),
        "y": torch.randint(0, entities, (batch_size,), generator=g),
        "tables": tables,
        "tags": torch.randint(0, 2, (batch_size, entities), generator=g),
    }


def test_zero_dead_params_fp16_autocast_and_gru_parity():
    reg_b = register_batch()
    gr_b = graph_batch()
    counts = {}
    for arm in (
        "endpoint",
        "final-vector",
        "dense",
        "sham",
        "dense-shuffled",
        "final-vector-shuffled",
        "bypass",
        "corrective",
        "clean",
        "transfer-adapt",
        "transfer-scratch",
        "transfer-random-core",
        "gru",
    ):
        model = models.build("register", arm, seed=7)
        b_use = worlds.apply_unfamiliar_syntax(reg_b) if "transfer" in arm else reg_b
        active = {n for n, param in model.named_parameters() if param.requires_grad}
        rep = p.validate_model_and_gradients(
            model,
            lambda m, _b=b_use, _a=arm: models.loss(m, _b, _a, 17),
            active_param_contract=active,
            check_fp16_autocast=True,
        )
        assert rep["passed"] is True, f"register/{arm} failed grad/amp check: {rep}"
        counts[arm] = sum(prm.numel() for prm in model.parameters())
    assert max(counts.values()) < 2_000_000
    assert abs(counts["gru"] - counts["dense"]) / counts["dense"] <= 0.05

    g_model = models.build("graph", "dense", seed=13)
    g_active = {n for n, param in g_model.named_parameters() if param.requires_grad}
    g_rep = p.validate_model_and_gradients(
        g_model,
        lambda m: models.loss(m, gr_b, "dense", 4),
        active_param_contract=g_active,
        check_fp16_autocast=True,
    )
    assert g_rep["passed"] is True, f"graph/dense failed grad/amp check: {g_rep}"


def test_swap_write_gate_and_ablate_mechanism():
    batch = register_batch(batch_size=3, steps=4)
    model = models.build("register", "dense", 3)
    donor = torch.randn(3, 96)
    out = model(batch, cut=2, slot=1, donor=donor)
    assert out["slots"].shape == (3, 4, 8, 96)
    torch.testing.assert_close(out["slots"][:, 1, 1], donor)

    with model.ablate_mechanism():
        out_ab = model(batch)
        assert out_ab["logits"].shape == (3, 2)


def test_transfer_adapt_freezes_core_and_preserves_parent_syntax():
    dense = models.build("register", "dense", 7)
    adapt = models.build("register", "transfer-adapt", 7)
    missing, unexpected = adapt.load_state_dict(dense.state_dict(), strict=False)
    assert not unexpected
    assert set(missing) == {"alt_op_embed.weight", "alt_bit_embed.weight"}
    adapt.configure_transfer_freeze()
    trainable = {n for n, prm in adapt.named_parameters() if prm.requires_grad}
    assert trainable == {"alt_op_embed.weight", "alt_bit_embed.weight"}

    orig_b = register_batch(batch_size=4, steps=4)
    alt_b = worlds.apply_unfamiliar_syntax(orig_b)
    adapt.eval()
    dense.eval()
    with torch.no_grad():
        torch.testing.assert_close(adapt(orig_b)["logits"], dense(orig_b)["logits"])

    opt = torch.optim.AdamW([prm for prm in adapt.parameters() if prm.requires_grad], lr=1e-2)
    for step in range(3):
        opt.zero_grad()
        l = models.loss(adapt, alt_b, "transfer-adapt", step)
        l.backward()
        opt.step()
    adapt.eval()
    with torch.no_grad():
        torch.testing.assert_close(adapt(orig_b)["logits"], dense(orig_b)["logits"])


def test_recovery_returns_policy_evidence_and_parent_subset_matches():
    batch = register_batch(batch_size=7, steps=2)
    model = models.build("register", "corrective", 19)
    result = models.recovery(model, batch, 19)
    assert result["actions"].shape == (7, 4)
    assert result["reward"].shape == result["clean_cost"].shape == (7, 4)
    assert result["verifier_logits"].shape == (7,)
    assert torch.all(result["clean_cost"][1::2, 0] == 0)
    assert torch.all(result["clean_cost"][1::2, 1] == 1)

    dense = models.build("register", "dense", 31)
    corrective = models.build("register", "corrective", 31)
    clean = models.build("register", "clean", 31)
    assert corrective.state_dict().keys() == clean.state_dict().keys()
    missing, unexpected = corrective.load_state_dict(dense.state_dict(), strict=False)
    assert not unexpected
    assert all(k.startswith("verifier.") for k in missing)
