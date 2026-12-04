"""Test HexCoreMuonV2, repaired Procrustes SG-RBA (CE-24), MemorylessDSR-V2, and Verifier Stopping."""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from research.neon_hexcore_program.architectures.models import QIOSv2Model
from research.neon_hexcore_program.core.learning_algorithms import (
    build_hexcore_optimizer,
    repaired_continuous_sgrba,
)
from research.neon_hexcore_program.core.memory_dsr import LowRankSubspaceDSR, MemorylessDSRLayerV2


def test_hexcore_muon_v2_routes_readout_and_embeds_to_adamw() -> None:
    m = QIOSv2Model(scale="micro", num_ops=4)
    _, rep = build_hexcore_optimizer(m, kind="certified_v2", lr=1e-3, muon_lr=8e-3)
    assert rep["muon_params"] > 0
    assert rep["adamw_params"] > 0
    assert rep["recurrent_params"] > 0
    for name in rep["routed_names"]["muon_hidden"]:
        assert "head" not in name.lower()
        assert "embed" not in name.lower()
        assert "router" not in name.lower()


def test_repaired_continuous_sgrba_solves_commuting_so2xso2_with_anchors() -> None:
    gen = torch.Generator().manual_seed(3)
    q_true, _ = torch.linalg.qr(torch.randn(4, 4, generator=gen))
    a1 = torch.tensor([[math.cos(0.7), -math.sin(0.7), 0.0, 0.0], [math.sin(0.7), math.cos(0.7), 0.0, 0.0], [0.0, 0.0, math.cos(1.15), -math.sin(1.15)], [0.0, 0.0, math.sin(1.15), math.cos(1.15)]])
    a2 = torch.tensor([[math.cos(0.4), -math.sin(0.4), 0.0, 0.0], [math.sin(0.4), math.cos(0.4), 0.0, 0.0], [0.0, 0.0, math.cos(0.9), -math.sin(0.9)], [0.0, 0.0, math.sin(0.9), math.cos(0.9)]])
    b1 = torch.tensor([1.0, 0.2, -0.5, 0.4])
    b2 = torch.tensor([-0.3, 0.7, 0.2, -0.6])
    anc1 = torch.tensor([1.0, 0.0, 1.0, 0.0])
    anc2 = torch.tensor([0.0, 1.0, 0.5, -0.5])
    res = repaired_continuous_sgrba(
        [a1, a2],
        [b1, b2],
        [q_true @ a1 @ q_true.t(), q_true @ a2 @ q_true.t()],
        [q_true @ b1, q_true @ b2],
        anchors=[(anc1, q_true @ anc1), (anc2, q_true @ anc2)],
    )
    assert res["total_error"] < 1e-4


def test_memoryless_dsr_v2_preserves_orthogonal_task_without_replay() -> None:
    torch.manual_seed(7)
    dsr = MemorylessDSRLayerV2(16, 32, 4)
    opt = torch.optim.AdamW(dsr.parameters(), lr=3e-2, weight_decay=0.0)
    x0 = torch.cat([torch.randn(64, 8), torch.zeros(64, 8)], dim=1)
    y0 = (x0[:, 0] > 0).long()
    for _ in range(40):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(dsr(x0), y0)
        loss.backward()
        opt.step()
    # Capture final trained parent subspace rather than stale step-0 trajectory
    dsr.start_subspace_capture()
    _ = dsr(x0)
    dsr.consolidate_subspace()
    with torch.no_grad():
        old_before = dsr(x0).clone()

    x1 = torch.cat([torch.zeros(64, 8), torch.randn(64, 8)], dim=1)
    y1 = 2 + (x1[:, 8] > 0).long()
    for _ in range(30):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(dsr(x1), y1)
        loss.backward()
        opt.step()
        dsr.activity_gated_wd_step_(lr=3e-2, weight_decay=0.05)
        dsr.enforce_nullspace_invariance_()

    with torch.no_grad():
        drift = float((dsr(x0) - old_before).abs().max().item())
    assert drift < 1e-4

    # CSE expand preserving optimizer linkage
    dsr.expand_and_register_(8, optimizer=opt)
    assert dsr.hidden_dim == 40
    with torch.no_grad():
        drift_post_expand = float((dsr(x0) - old_before).abs().max().item())
    assert drift_post_expand < 1e-4


def test_low_rank_subspace_dsr_caps_q1_rank() -> None:
    dsr = LowRankSubspaceDSR(16, 32, 4, max_rank=4)
    x = torch.randn(128, 16)
    stats = dsr.consolidate_subspace(x)
    assert stats["rank_q1"] <= 4
    assert stats["rank_q2"] <= 4
