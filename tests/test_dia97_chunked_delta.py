"""DIA-97 unit tests: exactness & causality of ChunkedDeltaMemory and FactorizedCausalWorldModel."""

from __future__ import annotations

import torch

from janus_nova_three.memory import ChunkedDeltaMemory
from janus_nova_three.world_model import FactorizedCausalWorldModel


def test_chunked_delta_matches_sequential_and_strictly_causal() -> None:
    torch.manual_seed(97)
    m = ChunkedDeltaMemory(32, n_heads=2, d_key=16, d_val=16, chunk_size=16).eval()
    x1 = torch.randn(2, 40, 32)
    x2 = x1.clone()
    x2[:, 25:, :] = torch.randn(2, 15, 32)

    with torch.inference_mode():
        y1 = m(x1)
        y2 = m(x2)
    assert torch.allclose(y1[:, :25, :], y2[:, :25, :], atol=1e-5), "ChunkedDeltaMemory leaked future!"

    # Verify exact match against naive sequential recurrence S_t = a_t S_{t-1} + b_t (v_t - a_t S_{t-1} k_t) k_t^T
    with torch.inference_mode():
        kf = torch.nn.functional.normalize(m.k_proj(x1).float().view(2, 40, 2, 16), dim=-1).transpose(1, 2)
        qf = torch.nn.functional.normalize(m.q_proj(x1).float().view(2, 40, 2, 16), dim=-1).transpose(1, 2)
        vf = m.v_proj(x1).float().view(2, 40, 2, 16).transpose(1, 2)
        alpha = torch.sigmoid(m.alpha_gate(x1).float()).transpose(1, 2).clamp(min=1e-4, max=1.0 - 1e-5)
        beta = torch.sigmoid(m.beta_gate(x1).float()).transpose(1, 2)
        state = torch.zeros(4, 16, 16)
        outs = []
        for s in range(40):
            kt = kf[:, :, s, :].reshape(4, 16)
            qt = qf[:, :, s, :].reshape(4, 16)
            vt = vf[:, :, s, :].reshape(4, 16)
            at = alpha[:, :, s].reshape(4, 1, 1)
            bt = beta[:, :, s].reshape(4, 1, 1)
            s_dec = at * state
            vp = torch.bmm(s_dec, kt.unsqueeze(-1)).squeeze(-1)
            state = s_dec + bt * (vt - vp).unsqueeze(-1) * kt.unsqueeze(1)
            outs.append(torch.bmm(state, qt.unsqueeze(-1)).squeeze(-1))
        y_seq = torch.stack(outs, dim=1).view(2, 2, 40, 16).transpose(1, 2).reshape(2, 40, 32)
        y_ref = m.res_gamma * m.out_proj(y_seq)
    max_err = float((y1 - y_ref).abs().max().item())
    assert max_err < 1e-4, f"ChunkedDeltaMemory deviated from exact sequential: {max_err}"


def test_factorized_causal_world_model_forward_and_plan() -> None:
    fwm = FactorizedCausalWorldModel(d_hidden=16)
    o = torch.randn(8, 14)
    a = torch.randint(0, 6, (8,))
    no = torch.randn(8, 14)
    r = torch.randn(8)
    loss = fwm.forward_loss(o, a, no, r)
    assert torch.isfinite(loss)
    loss.backward()
    act = fwm.plan_action(o[0].numpy(), horizon=3, n_candidates=16, seed=1)
    assert 0 <= act < 6
