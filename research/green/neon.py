"""Paired, exploratory Hexcore numerical and continual-learning probes.

These synthetic diagnostics do not establish architecture or benchmark performance.
"""
from __future__ import annotations


import torch
import torch.nn.functional as F
from research.neon_hexcore_program.core.parallel_scan import associative_affine_scan, sequential_affine_scan
from research.neon_hexcore_program.core.memory_dsr import LowRankSubspaceDSR


def run(seed: int, smoke: bool, device: str) -> dict:
    torch.manual_seed(seed)
    dev = torch.device(device)
    # Identical noisy affine sequences; a nonzero initial state tests prefix handling.
    n, t, d = (3, 9, 4) if smoke else (16, 65, 8)
    a = torch.randn(n, t, d, d, device=dev) * (0.25 / d**0.5)
    b = torch.randn(n, t, d, device=dev)
    h0 = torch.randn(n, d, device=dev)
    seq = sequential_affine_scan(a, b, h0)
    par = associative_affine_scan(a, b, h0)
    error = (seq - par).abs().max().item()

    # Match initial weights, samples, optimizer and steps. Projected gradients alone
    # do not guarantee invariance after Adam's coordinate-wise preconditioning.
    x = torch.randn(32, 6, device=dev)
    y = (x[:, 0] + x[:, 1] > 0).long()
    new_x = torch.randn(32, 6, device=dev)
    new_y = (new_x[:, 2] - new_x[:, 3] > 0).long()
    base = LowRankSubspaceDSR(6, 12, 2, max_rank=3).to(dev)
    opt = torch.optim.Adam(base.parameters(), lr=0.01)
    for _ in range(3 if smoke else 20):
        opt.zero_grad(); F.cross_entropy(base(x), y).backward(); opt.step()
    base.consolidate_subspace(x)
    initial = base(x).detach()
    arms = {}
    for name, enforce in (("gradient_only", False), ("anchor_enforced", True)):
        model = LowRankSubspaceDSR(6, 12, 2, max_rank=3).to(dev)
        # Load via deepcopy to preserve dynamically sized buffers and hook bindings.
        model.load_state_dict({k: v for k, v in base.state_dict().items() if k in ('w1', 'w2', 'hidden_act_ema')}, strict=False)
        model.q1 = base.q1.clone(); model.q2 = base.q2.clone()
        model.w1_q1_anchor = base.w1_q1_anchor.clone(); model.w2_q2_anchor = base.w2_q2_anchor.clone()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        for _ in range(5 if smoke else 60):
            optimizer.zero_grad(); F.cross_entropy(model(new_x), new_y).backward(); optimizer.step()
            if enforce: model.enforce_nullspace_invariance_()
        with torch.no_grad():
            arms[name] = {"old_logit_mse": float(F.mse_loss(model(x), initial)),
                          "old_accuracy": float((model(x).argmax(-1) == y).float().mean()),
                          "new_accuracy": float((model(new_x).argmax(-1) == new_y).float().mean()),
                          "anchor_drift": float((model.w1 @ model.q1.T - model.w1_q1_anchor).norm())}
    return {"seed": seed, "smoke": smoke, "device": str(dev),
            "tests": {"scan_finite": bool(torch.isfinite(par).all()), "scan_close": bool(error < 1e-5),
                      "initial_anchors_finite": bool(torch.isfinite(base.w1_q1_anchor).all())},
            "paired_outcomes": {"affine_scan": {"max_abs_error": error, "shape": [n,t,d]},
                                "adam_anchor": {"arms": arms, "delta_old_logit_mse": arms['anchor_enforced']['old_logit_mse'] - arms['gradient_only']['old_logit_mse']}},
            "limits": ["Synthetic diagnostic, not a GAUNTLET qualification or proof of generalization.",
                       "One seed is not independent replication; bounded-rank protection does not cover all old activations.",
                       "Optimizer states restart equally after consolidation; no training-time or speed claim."]}
