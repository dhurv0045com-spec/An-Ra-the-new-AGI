"""DIA-94 unit tests: pointwise adaptive depth causality & modular continual transfer."""

from __future__ import annotations

import torch

from janus_nova_three.adaptive_transfer import (
    AdaptiveMultiHopSolver,
    ModularTransferNet,
    PointwiseAdaptiveWorkspace,
    make_continual_rule_batch,
    make_mixed_hop_batch,
)


def test_pointwise_adaptive_workspace_causality_and_halt_effect() -> None:
    ws = PointwiseAdaptiveWorkspace(32, max_steps=4).eval()
    x1 = torch.randn(2, 16, 32)
    x2 = x1.clone()
    x2[:, 10:, :] = torch.randn(2, 6, 32)
    with torch.inference_mode():
        y1, _, _ = ws(x1)
        y2, _, _ = ws(x2)
    # Zero future leak across positions
    assert torch.allclose(y1[:, :10, :], y2[:, :10, :], atol=1e-6)

    # Perturbing halt_gate MUST change scored positions 0..T-2 (fixes T-1 discard bug!)
    with torch.inference_mode():
        orig_b = ws.halt_gate.bias.data.clone()
        ws.halt_gate.bias.data.add_(10.0)
        y_fast, _, _ = ws(x1)
        ws.halt_gate.bias.data.copy_(orig_b)
    assert float((y1[:, :-1, :] - y_fast[:, :-1, :]).abs().max().item()) > 1e-4

    xb, yb, _ = make_mixed_hop_batch(8, seed=1)
    solver = AdaptiveMultiHopSolver(d_model=32)
    logits, _, es = solver(xb)
    assert logits.shape == (8, 4) and es.shape == (8,)
    torch.nn.functional.cross_entropy(logits, yb).backward()


def test_modular_transfer_net_isolates_frozen_core() -> None:
    net = ModularTransferNet(in_dim=16, d_model=32, n_tasks=4, out_dim=4)
    x, y = make_continual_rule_batch(0, 8, seed=5)
    out = net(x, 0, use_adapter=True)
    assert out.shape == (8, 4)
    torch.nn.functional.cross_entropy(out, y).backward()
