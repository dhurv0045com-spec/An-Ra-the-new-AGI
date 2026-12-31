"""Comprehensive unit & integration tests for JANUS NOVA ONE (DIA-92)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from janus_nova_one import JanusConfig, JanusNovaOne
from janus_nova_one.demo_app import handle_api, run_cli_demo
from janus_nova_one.training import train_janus_nova_one


def test_full_d_gf2_solves_d24_parity4() -> None:
    """Verifies the DIA-89/90 MI16-truncation bug is fixed in `JanusNovaOne`!"""
    rng = np.random.default_rng(9201)
    d, n = 24, 48
    x_tr = rng.integers(0, 2, size=(n, d))
    x_q = rng.integers(0, 2, size=(64, d))
    wires = (2, 7, 15, 22)
    y_tr = x_tr[:, wires[0]] ^ x_tr[:, wires[1]] ^ x_tr[:, wires[2]] ^ x_tr[:, wires[3]]
    y_q = x_q[:, wires[0]] ^ x_q[:, wires[1]] ^ x_q[:, wires[2]] ^ x_q[:, wires[3]]

    m = JanusNovaOne()
    res = m.reason(x_tr, y_tr, x_q, seed=9201)
    acc = float(np.mean((np.asarray(res["p"]) >= 0.5).astype(int) == y_q)) * 100.0
    assert acc >= 95.0, f"Expected full-D GF(2) to crack D=24 parity4, got {acc}%"
    assert res["source"] == "full_d_ransac_gf2"


def test_all_public_apis_and_adversarial_inputs() -> None:
    m = JanusNovaOne()
    rng = np.random.default_rng(9202)

    # 1. observe + predict
    x = rng.integers(0, 2, size=(32, 16))
    y = x[:, 1] ^ x[:, 5]
    m.observe(x, y)
    pr = m.predict(x[:4])
    assert len(pr["p"]) == 4

    # 2. learn + recall + verify
    x_big = rng.integers(0, 2, size=(48, 24))
    y_big = x_big[:, 3] ^ x_big[:, 10] ^ x_big[:, 18]
    lr = m.learn(x_big, y_big, task_name="par3_test", verify_split=True, seed=9202)
    assert lr["admitted"] is True
    vr = m.verify((3, 10, 18), x_big, y_big)
    assert vr["verified"] is True
    rc = m.recall(x_big[:24], y_big[:24], x_big[24:30])
    assert rc["found"] is True

    # 3. Noise rejection in memory
    y_noise = rng.integers(0, 2, size=48)
    ln = m.learn(x_big, y_noise, task_name="noise_test", verify_split=True, seed=9203)
    assert ln["admitted"] is False
    eu = m.evaluate_uncertainty(x_big, y_noise)
    assert isinstance(eu["abstain"], bool)

    # 4. NaN/Inf resilience
    x_bad = x_big.astype(float).copy()
    x_bad[0, 0] = np.nan
    x_bad[1, 2] = np.inf
    rb = m.reason(x_bad, y_big, x_big[:4])
    assert np.all(np.isfinite(rb["p"]))

    # 5. Modular non-binary + continuous
    xm = rng.integers(0, 5, size=(64, 4)).astype(float)
    ym = (((2 * xm[:, 1] + 3 * xm[:, 3] + 1) % 5) >= 2).astype(float)
    rm = m.reason(xm[:48], ym[:48], xm[48:])
    assert float(np.mean((np.asarray(rm["p"]) >= 0.5) == ym[48:])) >= 0.90

    xc = rng.normal(0.0, 1.0, size=(64, 4))
    yc = 1.5 * xc[:, 0] - 0.8 * xc[:, 1] * xc[:, 2]
    rc_out = m.reason(xc[:48], yc[:48], xc[48:])
    assert len(rc_out["p"]) == 16 and np.all(np.isfinite(rc_out["p"]))

    # 6. propose_experiment
    pe = m.propose_experiment(xc[48:], xc[:16], yc[:16], costs=np.linspace(0.5, 2.0, 16))
    assert 0 <= pe["best_index"] < 16

    # 7. plan (VI) + surprise-RLS
    pl = m.plan(n_states=4, n_actions=2, start_state=0, transitions=[(0, 0, 1, 0.0), (1, 1, 2, 0.0), (2, 0, 3, 1.0)])
    assert pl["best_action"] == 0
    obs = np.cumsum(rng.normal(0, 0.1, size=(30, 2)), axis=0)
    act = rng.normal(0, 0.2, size=(30, 1))
    rls = m.world_model.fit_predict_surprise_rls(obs, act, eval_start=10)
    assert np.isfinite(rls["mse"])


def test_save_load_cold_parity_and_demo(tmp_path: Path) -> None:
    ckpt = tmp_path / "jno_test.pt"
    m, meta = train_janus_nova_one(
        config=JanusConfig(version="v0.1-test"),
        n_episodes=20,
        epochs=2,
        device="cpu",
        save_path=ckpt,
    )
    assert ckpt.exists()
    assert meta["total_steps"] == 40
    m.remember((1, 4, 9), inv=0, log_bf=7.0, w_null=0.02, tag="saved_skill")
    m.save(ckpt)

    cold = JanusNovaOne.load(ckpt, device="cpu")
    assert len(cold.memory.slots) == 1
    assert cold.memory.slots[0].tag == "saved_skill"
    assert cold.router.parameter_count() == m.router.parameter_count()

    # Verify demo CLI and API endpoints run on cold-loaded weights
    cli = run_cli_demo(cold)
    assert cli["parity4_d24_acc_pct"] >= 90.0
    assert cli["plan_best_action"] == 0
    info = handle_api(cold, "/api/info", {})
    assert info["memory_slots"] == 1
    assert json.dumps(info)
    rng = np.random.default_rng(9209)
    xd = rng.integers(0, 2, size=(16, 4))
    yd = xd[:, 0] ^ xd[:, 2]
    pred_resp = handle_api(cold, "/api/predict", {"x_tr": xd.tolist(), "y_tr": yd.tolist(), "x_q": xd[:2].tolist()})
    assert json.dumps(pred_resp)
    assert isinstance(pred_resp["neural"]["wire_probs"], list)
    unc_resp = handle_api(cold, "/api/uncertainty", {"x_tr": xd.tolist(), "y_tr": yd.tolist(), "x_q": xd[:2].tolist()})
    assert json.dumps(unc_resp)
    prop_resp = handle_api(cold, "/api/propose", {"candidates": xd[:4].astype(float).tolist(), "x_obs": xd[4:12].astype(float).tolist(), "y_obs": yd[4:12].astype(float).tolist()})
    assert json.dumps(prop_resp)
    plan_resp = handle_api(cold, "/api/plan", {"n_states": 4, "n_actions": 2, "start_state": 0, "transitions": [[0, 0, 1, 0.0], [1, 1, 2, 0.0], [2, 0, 3, 1.0]]})
    assert json.dumps(plan_resp) and plan_resp["best_action"] == 0
