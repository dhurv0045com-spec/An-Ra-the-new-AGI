"""Unit tests for DIA-86 `experiments/nova/temporal_world_model.py`."""

from __future__ import annotations

from experiments.nova.temporal_world_model import (
    TEMP_ARMS,
    AliasedPOMDP,
    eval_delayed_control,
    eval_key_door_planning,
    eval_pomdp_agent,
    eval_switching_dynamics,
)


def test_aliased_pomdp_has_symbol_aliasing() -> None:
    env = AliasedPOMDP(986001)
    env.state = 2
    o1 = env.obs()
    env.state = 6
    o2 = env.obs()
    assert o1 == o2


def test_all_temporal_envs_and_planner_smoke() -> None:
    for arm in TEMP_ARMS:
        assert 0.0 <= eval_pomdp_agent(arm, 986001)["success_pct"] <= 100.0
        assert 0.0 <= eval_delayed_control(arm, 986002)["return_pct"] <= 100.0
        sw = eval_switching_dynamics(arm, 986003)
        assert sw["mse_1step"] >= 0.0 and sw["mse_4step"] >= 0.0
        assert 0.0 <= eval_key_door_planning(arm, 986004)["success_pct"] <= 100.0

    # Key-door planner solves cleanly
    assert eval_key_door_planning("latent_world_model_planner", 986004)["success_pct"] == 100.0
    # Surprise-RLS adapts rapidly on switching dynamics
    assert eval_switching_dynamics("latent_world_model_planner", 986003)["mse_1step"] < 0.20
