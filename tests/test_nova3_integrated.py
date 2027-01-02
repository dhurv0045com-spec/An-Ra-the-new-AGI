"""DIA-95 / DIA-99 unit & contract tests for integrated `JanusNovaThree v2`."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from gauntlet.ivil.diagnostics import audit_causal_future_mask, compute_gradient_conflict_matrix
from janus_nova_three.nova3_model import JanusNovaThree, get_nova3_spec
from janus_nova_two.gauntlet_wiring import _calibration_batch, prompt_null_loss, weight_digest
from janus_nova_two.specs import BYTE_PAD


def test_nova3_causality_t_minus_1_fix_and_ablation_restore() -> None:
    torch.manual_seed(23)
    m = JanusNovaThree(get_nova3_spec("pilot")).eval()
    # 1. Strict zero future leakage
    res = audit_causal_future_mask(m, seq_len=24, vocab_size=128, device="cpu", seed=31)
    assert float(res.get("max_future_leak", 1.0)) <= 1e-6, res

    # 2. Pointwise adaptive depth MUST affect scored positions 0..T-2
    inp = torch.randint(32, 120, (2, 20))
    with torch.inference_mode():
        y0 = m.forward(inp).float()
        ob = m.workspace.halt_gate.bias.data.clone()
        m.workspace.halt_gate.bias.data.add_(10.0)
        y1 = m.forward(inp).float()
        m.workspace.halt_gate.bias.data.copy_(ob)
    assert float((y0[:, :-1, :] - y1[:, :-1, :]).abs().max().item()) > 1e-4

    # 3. Reversible ablations preserve exact weight digest (v2: no CausalRelationalMix)
    d0 = weight_digest(m)
    for mode in ("zero_attn", "zero_delta_memory", "zero_adaptive_depth", "mute"):
        m.set_ablation(mode)
        _ = m.forward(inp)
        m.set_ablation(None)
    assert weight_digest(m) == d0

    # 4. Sham matches exact parameter count
    sham = JanusNovaThree(get_nova3_spec("pilot"), sham_mode=True)
    assert sham.parameter_count() == m.parameter_count()


def test_nova3_v2_alg07_balanced_under_100() -> None:
    torch.manual_seed(23)
    m = JanusNovaThree(get_nova3_spec("pilot"))
    ids, lengths, labels = _calibration_batch(9507, torch.device("cpu"))
    aux = m.forward_with_aux(ids[:, :-1])
    l_ce = F.cross_entropy(aux["logits"].float().flatten(0, 1), ids[:, 1:].reshape(-1), ignore_index=BYTE_PAD)
    l_null = prompt_null_loss(m, aux, lengths, labels)
    alg07 = compute_gradient_conflict_matrix(
        {"ce": l_ce, "null_cal_w": 0.05 * l_null, "latent_dyn_cos": aux["dyn_loss"]},
        list(m.parameters())[:16],
    )
    assert float(alg07["magnitude_ratio"]) < 100.0, f"ALG07 ratio too high: {alg07}"


def test_nova3_s20_param_budget_and_choice_scoring() -> None:
    m20 = JanusNovaThree(get_nova3_spec("s20"))
    p = m20.parameter_count()
    assert 15_000_000 <= p <= 25_000_000, f"Unexpected s20 param count: {p}"

    mp = JanusNovaThree(get_nova3_spec("pilot")).eval()
    sc = mp.score_choices(["TASK:test\nFACTS:a=1\nQUERY:a?\nOUTPUT:"], [("0", "1", "2", "3")])
    assert len(sc) == 1 and set(sc[0].keys()) == {"0", "1", "2", "3"}
