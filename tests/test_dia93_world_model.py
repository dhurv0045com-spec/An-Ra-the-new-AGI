"""DIA-93 unit tests: JanusWorld isolation, DeltaObjectMemory causality, MultiHypothesisWorldModel."""

from __future__ import annotations

import torch

from janus_nova_three.memory import AssociativeMemoryHarness, DeltaObjectMemory, make_memory_batch
from janus_nova_three.world import JanusWorld, WorldConfig
from janus_nova_three.world_model import LatentMPCPlanner, MultiHypothesisWorldModel


def test_janus_world_hides_rule_until_probe() -> None:
    env = JanusWorld(WorldConfig(family="causal_confound", hidden_confounder_prob=1.0), seed=5)
    obs0 = env.reset(seed=5)
    assert obs0[9] == 0.0 and obs0[10] == -1.0  # hidden rule MUST NOT leak!
    obs1, _r, _d, _i = env.step(5)  # PROBE
    assert obs1[9] == 1.0 and obs1[10] in (0.0, 1.0)


def test_delta_object_memory_strictly_causal_and_sham() -> None:
    mem = DeltaObjectMemory(32, d_key=16, d_val=16).eval()
    x1 = torch.randn(2, 20, 32)
    x2 = x1.clone()
    x2[:, 12:, :] = torch.randn(2, 8, 32)
    with torch.inference_mode():
        y1 = mem(x1)
        y2 = mem(x2)
    assert torch.allclose(y1[:, :12, :], y2[:, :12, :], atol=1e-6), "Delta memory leaked future!"

    x_b, y_b = make_memory_batch(8, seq_len=32, mode="delete", seed=7)
    h = AssociativeMemoryHarness("delta", d_model=32)
    logits = h(x_b)
    assert logits.shape == (8, 5)
    torch.nn.functional.cross_entropy(logits, y_b).backward()


def test_multi_hypothesis_world_model_and_mpc() -> None:
    wm = MultiHypothesisWorldModel(d_latent=24, n_hyp=4)
    obs = torch.randn(8, 14)
    act = torch.randint(0, 6, (8,))
    nxt = torch.randn(8, 14)
    rew = torch.randn(8)
    ls = wm.forward_loss(obs, act, nxt, rew)
    assert torch.isfinite(ls["total"])
    ls["total"].backward()

    wm.eval()
    bp = torch.full((4,), 0.25)
    eigs, ops = wm.score_probe_eig(obs[0], bp)
    assert len(eigs) == 6 and ops == 24
    mpc = LatentMPCPlanner(wm, horizon=3, n_candidates=16)
    plan = mpc.plan_action(obs[0].numpy(), bp, seed=1)
    assert 0 <= plan["action"] < 6 and plan["rollouts"] == 48
