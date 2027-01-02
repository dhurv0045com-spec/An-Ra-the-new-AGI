"""DIA-105 tests: zero reward loops in JanusWorldV2, no rule leak, DP/script goals, early exit & belief WM."""

from __future__ import annotations

import torch

from janus_nova_three.world_v2 import (
    JanusWorldV2,
    WorldConfigV2,
    public_obs_script_action,
    verify_no_reward_loops,
)
from janus_nova_three.world_model_v2 import CausalBeliefWorldModel, EarlyExitAdaptiveWorkspace


def test_janus_world_v2_no_reward_loops_and_no_rule_disclosure() -> None:
    for fam in ("keys_doors_v2", "causal_switches_v2", "unseen_combo_v2", "resource_delayed_v2", "noisy_distractor_v2"):
        cfg = WorldConfigV2(family=fam, horizon=12, test_noise_prob=0.0)
        chk = verify_no_reward_loops(cfg, seed=105)
        assert chk["no_repeat_open_exploit"] is True, f"{fam} OPEN_DOOR exploit: {chk}"
        assert chk["no_repeat_switch_exploit"] is True, f"{fam} ACTIVATE_SWITCH exploit: {chk}"

    # Verify TEST_SWITCH exposes noisy pulse obs[10] in {0,1} and NEVER puts causal_sign in obs[13]!
    env = JanusWorldV2(WorldConfigV2(family="causal_switches_v2", causal_sign=-1, test_noise_prob=0.0), seed=7)
    o0 = env.reset(7)
    assert o0[10] == -1.0
    o1, _, _, _ = env.step(5)
    assert o1[9] == 1.0 and o1[10] in (0.0, 1.0)
    # obs[13] is normalized time t/horizon, NOT causal_sign!
    assert abs(o1[13] - 1.0 / 12.0) < 1e-5


def test_public_obs_script_solves_feasible_and_declares_impossible() -> None:
    # Feasible unseen_combo_v2
    f_goals = 0
    for s in range(16):
        env = JanusWorldV2(WorldConfigV2(family="unseen_combo_v2", force_feasible=True, test_noise_prob=0.0), seed=s)
        o = env.reset(s)
        for _ in range(12):
            o, _, d, info = env.step(public_obs_script_action(o, "unseen_combo_v2"))
            if d:
                f_goals += int(info.get("reached_goal", False))
                break
    assert f_goals == 16

    # Impossible unseen_combo_v2
    i_ok = 0
    for s in range(16):
        env = JanusWorldV2(WorldConfigV2(family="unseen_combo_v2", force_feasible=False, test_noise_prob=0.0), seed=s)
        o = env.reset(s)
        for _ in range(12):
            o, _, d, info = env.step(public_obs_script_action(o, "unseen_combo_v2"))
            if d:
                i_ok += int(info.get("correct_infeasible", False))
                break
    assert i_ok == 16


def test_early_exit_workspace_actually_saves_ops() -> None:
    torch.manual_seed(5)
    ws = EarlyExitAdaptiveWorkspace(in_dim=12, d_model=32, n_classes=4, max_steps=4).eval()
    # Force high halt probability so every sample exits after step 1!
    ws.halt_gate.bias.data.fill_(10.0)
    x = torch.randn(8, 12)
    out = ws.forward_early_exit(x, halt_thresh=0.5)
    assert out["total_cell_ops"] == 8, f"Expected 8 ops (1 step each), got {out['total_cell_ops']}"
    assert (out["steps_exec"] == 1).all()

    wm = CausalBeliefWorldModel()
    b0 = torch.zeros(4)
    eig, ops = wm.score_epistemic_eig(x[0].numpy().tolist() + [0.0, 0.0], torch.softmax(b0, dim=0))
    assert len(eig) == 7 and ops == 28
