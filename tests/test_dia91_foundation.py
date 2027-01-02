"""DIA-91 foundation regression tests: A03 real intervention & cosine dynamics scaling."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from janus_nova_three.nova3_model import JanusNovaThree, get_nova3_spec
from janus_nova_two import JanusNovaOneScaledLM, JanusNovaTwoModel, get_tier_spec
from janus_nova_two.gauntlet_wiring import build_v4_adapter, weight_digest


@pytest.mark.parametrize(
    "arch,builder",
    [
        ("nova1", lambda: JanusNovaOneScaledLM(get_tier_spec("pilot", "nova1"))),
        ("nova2", lambda: JanusNovaTwoModel(get_tier_spec("pilot", "nova2"))),
        ("nova3", lambda: JanusNovaThree(get_nova3_spec("pilot"))),
    ],
)
def test_a03_mute_and_sham_actually_intervene_and_restore(arch: str, builder) -> None:
    torch.manual_seed(11)
    model = builder().eval()
    adp = build_v4_adapter(model, model_id=f"test_{arch}")
    d0 = weight_digest(model)
    fake_renderer = SimpleNamespace(render=lambda c: c.prompt)
    cases = [
        SimpleNamespace(
            prompt="TASK:long_range_assoc_recall\nFACTS:log=k0@0=1;k0@1=2;k1@2=3\nQUERY:Latest?\nCANDIDATES:0 | 1 | 2 | 3\nOUTPUT:",
            candidates=("0", "1", "2", "3"),
        )
    ]
    base = model.score_choices([cases[0].prompt], [cases[0].candidates], batch_size=32)
    mute = adp.run_ablation("mute", cases, fake_renderer)
    mute_d = max(abs(base[0][k] - mute[0][k]) for k in base[0])
    assert mute_d > 1e-4, f"{arch} mute was a no-op: {mute_d}"

    if arch == "nova1":
        # Pure-attention Nova 1 has no auxiliary memory: must NOT alias 'sham' to 'zero_attn'!
        with pytest.raises(NotImplementedError):
            adp.run_ablation("sham", cases, fake_renderer)
    else:
        sham = adp.run_ablation("sham", cases, fake_renderer)
        sham_d = max(abs(base[0][k] - sham[0][k]) for k in base[0])
        assert sham_d > 1e-4, f"{arch} sham was a no-op: {sham_d}"
        # mute and sham MUST be genuinely distinct interventions!
        diff_ms = max(abs(mute[0][k] - sham[0][k]) for k in base[0])
        assert diff_ms > 1e-4, f"{arch} mute and sham produced identical outputs: {diff_ms}"

    assert weight_digest(model) == d0
    # Verify sham_mode / ablate flags restored cleanly on all memory blocks
    if arch == "nova2":
        for blk in model.blocks:
            if blk.ssm is not None:
                assert blk.ssm.sham_mode is False
            if blk.kv_mem is not None:
                assert blk.kv_mem.sham_mode is False
    elif arch == "nova3":
        for blk in model.blocks:
            if blk.delta_mem is not None:
                assert blk.delta_mem.sham_mode is False
                assert blk.delta_mem.ablate_mode is None
                assert blk.delta_mem.ablate_zero is False


def test_cosine_dynamics_loss_eliminates_dimension_collapse() -> None:
    """Prove MSE on L2-normalized vectors scales O(1/D) whereas (1 - cos) is dimension-invariant."""
    ratios = []
    for d in (64, 512, 1024):
        torch.manual_seed(7)
        p = torch.randn(4, 16, d, requires_grad=True)
        t = torch.randn(4, 16, d)
        l_mse = F.mse_loss(F.normalize(p, dim=-1), F.normalize(t, dim=-1))
        g_mse = torch.autograd.grad(l_mse, p, retain_graph=True)[0].norm().item()
        l_cos = (1.0 - (F.normalize(p, dim=-1) * F.normalize(t, dim=-1)).sum(dim=-1)).mean()
        g_cos = torch.autograd.grad(l_cos, p)[0].norm().item()
        ratios.append(g_cos / max(g_mse, 1e-12))
    # Exact analytical ratio is D / 2!
    for d, r in zip((64, 512, 1024), ratios, strict=True):
        assert abs(r - d / 2.0) / (d / 2.0) < 1e-3, f"d={d} ratio={r}"
