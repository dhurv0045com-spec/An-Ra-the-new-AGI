"""Integration and regression tests for AN-RA HexCore production modules."""

from __future__ import annotations

import torch

from anra.core.hexcore_state import HexCoreStateBlock, health_check as state_health_check
from anra_brain import CausalTransformerV2
from engine import feature_flags
from runtime.system_registry import component_registry
from training.anra_optimizer import build_optimizer_with_report, candidate_report
from training.hexcore_curator import (
    audit_compositional_words,
    generate_curated_compositional_examples,
    health_check as curator_health_check,
)
from training.hexcore_muon import HexCoreMuon
from training.v2_config import V2_HEXCORE_MODEL, V2_MODEL
from training.v2_data_mix import build_v2_training_examples


def test_hexcore_state_block_forward_aux_and_pgc() -> None:
    blk = HexCoreStateBlock(n_embd=64, state_dim=16, num_ops=6)
    x = torch.randn(2, 10, 64)
    y = blk(x)
    assert y.shape == x.shape
    loss = blk.aux_loss()
    assert loss.shape == ()
    assert float(loss.item()) >= 0.0
    (y.pow(2).mean() + loss).backward()
    assert blk.op_bank.grad is not None and blk.op_bank.grad.abs().max().item() > 0.0
    assert blk.router.weight.grad is not None

    pgc = blk.canonicalize_pgc()
    assert pgc["num_ops"] == 6
    assert pgc["adjusted_ops"] == 6
    assert state_health_check()["status"] == "ok"


def test_causal_transformer_v2_hexcore_kv_cache_and_checkpointing() -> None:
    model = CausalTransformerV2(
        vocab_size=128,
        n_embd=64,
        n_head=4,
        n_kv_head=2,
        n_layer=3,
        block_size=32,
        use_hexcore=True,
        hexcore_layers=(1,),
        hexcore_state_dim=16,
        hexcore_num_ops=4,
    )
    model.eval()
    idx = torch.randint(1, 128, (1, 12))
    with torch.no_grad():
        logits_plain, _ = model(idx)

    model.enable_kv_cache()
    with torch.no_grad():
        logits_cached, _ = model(idx)
    model.disable_kv_cache()
    torch.testing.assert_close(logits_plain, logits_cached, atol=1e-4, rtol=1e-4)

    # Gradient checkpointing flow
    model.train()
    model.gradient_checkpointing_enable()
    tgt = torch.randint(1, 128, (1, 12))
    _, ce = model(idx, targets=tgt)
    total = ce + 0.05 * model.hexcore_aux_loss()
    total.backward()
    assert model.hexcore_blocks["1"].op_bank.grad is not None
    model.gradient_checkpointing_disable()
    model.zero_grad()

    cfg = model.model_config()
    assert cfg["use_hexcore"] is True
    assert cfg["hexcore_layers"] == (1,)
    pgc_res = model.canonicalize_hexcore_pgc()
    assert "1" in pgc_res


def test_hexcore_muon_native_activation_and_spectral_guard() -> None:
    model = CausalTransformerV2(
        vocab_size=128,
        n_embd=64,
        n_head=4,
        n_kv_head=2,
        n_layer=2,
        block_size=32,
        use_hexcore=True,
        hexcore_layers=(1,),
        hexcore_state_dim=16,
        hexcore_num_ops=4,
    )
    rep = candidate_report(model)
    muon_entry = next(c for c in rep["candidates"] if c["name"] == "muon")
    assert muon_entry["status"] == "available"

    opt, sel_rep = build_optimizer_with_report(model, optimizer_name="muon", lr=3e-3, weight_decay=0.01)
    assert isinstance(opt, HexCoreMuon)
    assert sel_rep["selected"]["actual"] == "muon"
    assert sel_rep["selected"]["status"] == "active"

    idx = torch.randint(1, 128, (2, 16))
    tgt = torch.randint(1, 128, (2, 16))
    _, loss_before = model(idx, targets=tgt)
    (loss_before + 0.05 * model.hexcore_aux_loss()).backward()
    opt.step()
    opt.zero_grad()
    with torch.no_grad():
        _, loss_after = model(idx, targets=tgt)
    assert loss_after.item() < loss_before.item()

    # State dict roundtrip + spectral ceiling check
    sd = opt.state_dict()
    opt.load_state_dict(sd)
    with torch.no_grad():
        for p in model.hexcore_blocks["1"].op_bank:
            sv = torch.linalg.svdvals(p)
            assert float(sv[0].item()) <= 1.55


def test_hexcore_curator_and_data_mix_integration(tmp_path) -> None:
    assert curator_health_check()["status"] == "ok"
    bad_audit = audit_compositional_words([("a", "b"), ("b", "a"), ("a", "a"), ("b", "b")], ("a", "b"))
    assert bad_audit["is_unimodular"] is False
    assert bad_audit["recommended_anchors"]

    examples, audit = generate_curated_compositional_examples(max_examples=32)
    assert len(examples) == 32
    assert audit["is_unimodular"] is True
    assert audit["nullity"] == 0

    ds_file = tmp_path / "anra_training.txt"
    ds_file.write_text(
        "\n".join(f"H: question {i}\nANRA: answer {i} for clarity." for i in range(25)),
        encoding="utf-8",
    )
    mixed, mix_report = build_v2_training_examples(
        dataset_path=ds_file,
        max_examples=64,
        include_hexcore_compositional=True,
    )
    assert len(mixed) == 64
    assert mix_report.compositional_audit.get("is_unimodular") is True


def test_hexcore_registered_and_default_configs_preserved() -> None:
    assert V2_MODEL.use_hexcore is False
    assert V2_HEXCORE_MODEL.use_hexcore is True
    names = {c.name for c in component_registry()}
    assert "hexcore" in names
    assert feature_flags.is_enabled("hexcore") is True
