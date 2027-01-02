"""DIA-104 unit & contract tests for integrated `JanusNovaThreeV3` (`CausalEntityStateBinder`)."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from gauntlet.ivil.diagnostics import audit_causal_future_mask, compute_gradient_conflict_matrix
from janus_nova_three.nova3_v3 import JanusNovaThreeV3, get_nova3_v3_spec
from janus_nova_two.gauntlet_wiring import _calibration_batch, prompt_null_loss, weight_digest
from janus_nova_two.specs import BYTE_PAD


def test_nova3_v3_causality_prefix_padding_and_ablations() -> None:
    torch.manual_seed(29)
    m = JanusNovaThreeV3(get_nova3_v3_spec("pilot")).eval()

    # 1. Strict zero future leak
    cm = audit_causal_future_mask(m, seq_len=24, vocab_size=128, device="cpu", seed=31)
    assert float(cm.get("max_future_leak", 1.0)) <= 1e-6, cm

    # 2. Prefix consistency (append 1 real token -> former final position unchanged!)
    prompt = torch.randint(32, 120, (1, 18))
    ext = torch.cat([prompt, torch.tensor([[65]])], dim=1)
    pad = torch.cat([prompt, torch.full((1, 6), BYTE_PAD, dtype=torch.long)], dim=1)
    with torch.inference_mode():
        ap = m.forward_with_aux(prompt)
        ae = m.forward_with_aux(ext)
        apad = m.forward_with_aux(pad)
    assert float((ap["logits"][:, -1, :] - ae["logits"][:, -2, :]).abs().max().item()) <= 1e-5
    assert abs(float(ap["dyn_loss"].item()) - float(apad["dyn_loss"].item())) <= 1e-5
    assert abs(float(ap["hyp_ent_loss"].item()) - float(apad["hyp_ent_loss"].item())) <= 1e-5

    # 3. Distinct mute vs sham + zero_entity_binder + exact weight/flag restoration
    d0 = weight_digest(m)
    inp = torch.randint(32, 120, (2, 20))
    with torch.inference_mode():
        y0 = m.forward(inp).float()
        m.set_ablation("zero_entity_binder")
        yb = m.forward(inp).float()
        m.set_ablation("mute")
        ym = m.forward(inp).float()
        m.set_ablation("sham")
        ys = m.forward(inp).float()
        m.set_ablation(None)
    assert float((y0 - yb).abs().max().item()) > 1e-5
    assert float((ym - ys).abs().max().item()) > 1e-4
    assert weight_digest(m) == d0
    for blk in m.blocks:
        if blk.entity_binder is not None:
            assert blk.entity_binder.ablate_zero is False and blk.entity_binder.sham_mode is False


def test_nova3_v3_alg07_under_100_and_s20_budget() -> None:
    torch.manual_seed(23)
    m = JanusNovaThreeV3(get_nova3_v3_spec("pilot"))
    ids, lengths, labels = _calibration_batch(9507, torch.device("cpu"))
    aux = m.forward_with_aux(ids[:, :-1])
    l_ce = F.cross_entropy(aux["logits"].float().flatten(0, 1), ids[:, 1:].reshape(-1), ignore_index=BYTE_PAD)
    l_null = prompt_null_loss(m, aux, lengths, labels)
    alg07 = compute_gradient_conflict_matrix(
        {"ce": l_ce, "null_cal_w": 0.05 * l_null, "latent_dyn_cos": aux["dyn_loss"]},
        list(m.parameters())[:16],
    )
    assert float(alg07["magnitude_ratio"]) < 100.0, alg07

    m20 = JanusNovaThreeV3(get_nova3_v3_spec("s20"))
    p = m20.parameter_count()
    assert 15_000_000 <= p <= 25_000_000, f"Unexpected Nova3V3 s20 params: {p}"
