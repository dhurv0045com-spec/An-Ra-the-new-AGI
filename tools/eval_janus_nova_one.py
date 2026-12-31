"""DIA-95 / DIA-96: Independent cold-checkpoint adversarial evaluator for JANUS NOVA ONE."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from anra_v5.palantiri import GauntletBridge
from experiments.nova.cross_domain import make_domain_world
from experiments.nova.temporal_world_model import (
    eval_key_door_planning,
    eval_switching_dynamics,
)
from janus_nova_one import JanusNovaOne


def evaluate_checkpoint(ckpt_path: Path, out_json: Path, *, seed_base: int = 950000000) -> dict[str, Any]:
    """Load ONLY the saved `.pt` checkpoint cold and run full multi-domain & adversarial eval."""
    t0 = time.perf_counter()
    model = JanusNovaOne.load(ckpt_path, device="cpu")

    # 1. Wide binary D=24 & D=32 (parity3/4, xor_and, cascade, 8% noise!)
    bin_accs: list[float] = []
    bin_d32_accs: list[float] = []
    bin_outcomes: dict[str, bool] = {}
    for k in range(24):
        d = 24 if k < 16 else 32
        rng = np.random.default_rng(seed_base + k)
        n_tr = 56 if d == 32 else 48
        x_tr = rng.integers(0, 2, size=(n_tr, d))
        x_q = rng.integers(0, 2, size=(48, d))
        ws = tuple(int(z) for z in rng.choice(d, size=4, replace=False))
        inv = int(rng.integers(0, 2))
        kind = ("par3", "par4", "xor_and", "par4")[k % 4]

        def _f(x: np.ndarray, kind: str = kind, ws: tuple[int, ...] = ws, inv: int = inv) -> np.ndarray:
            if kind == "par3":
                return x[:, ws[0]] ^ x[:, ws[1]] ^ x[:, ws[2]] ^ inv
            if kind == "par4":
                return x[:, ws[0]] ^ x[:, ws[1]] ^ x[:, ws[2]] ^ x[:, ws[3]] ^ inv
            return ((x[:, ws[0]] ^ x[:, ws[1]]) & x[:, ws[2]]) ^ inv

        y_tr = _f(x_tr) ^ (rng.random(n_tr) < 0.08).astype(int)
        y_q = _f(x_q)
        res = model.reason(x_tr, y_tr, x_q, seed=seed_base + k)
        acc = float(np.mean((np.asarray(res["p"]) >= 0.5).astype(int) == y_q)) * 100.0
        bin_accs.append(acc)
        if d == 32:
            bin_d32_accs.append(acc)
        bin_outcomes[f"bin_d{d}_{k}"] = bool(acc >= 75.0)

    # 2. Adversarial null abstention (D=24 & D=32 fair Bernoulli(0.5))
    null_abst = 0
    null_admit = 0
    n_null = 24
    for k in range(n_null):
        d = 24 if k < 12 else 32
        rng = np.random.default_rng(seed_base + 10000 + k)
        x = rng.integers(0, 2, size=(48, d))
        y = rng.integers(0, 2, size=48)
        eu = model.evaluate_uncertainty(x, y, x[:8])
        if eu["abstain"]:
            null_abst += 1
        # Test memory noise rejection!
        lr = model.learn(x, y, task_name=f"adv_noise_{k}", verify_split=True, seed=seed_base + 10000 + k)
        if lr["admitted"]:
            null_admit += 1

    # 3. Continual learning / skill reuse & zero-forgetting check
    rng_cl = np.random.default_rng(seed_base + 20000)
    cl_model = JanusNovaOne.load(ckpt_path, device="cpu")
    x_s1 = rng_cl.integers(0, 2, size=(60, 24))
    y_s1 = x_s1[:, 2] ^ x_s1[:, 9] ^ x_s1[:, 17]
    ad1 = cl_model.learn(x_s1, y_s1, task_name="skill_a", verify_split=True, seed=seed_base + 20001)
    # Interleave 6 unrelated noisy skills
    for j in range(6):
        xj = rng_cl.integers(0, 2, size=(48, 24))
        yj = rng_cl.integers(0, 2, size=48)
        cl_model.learn(xj, yj, task_name=f"distractor_{j}", verify_split=True, seed=seed_base + 20100 + j)
    # Recall skill_a with only 16 noisy observations!
    x_rec = rng_cl.integers(0, 2, size=(16, 24))
    y_rec = x_rec[:, 2] ^ x_rec[:, 9] ^ x_rec[:, 17] ^ (rng_cl.random(16) < 0.06).astype(int)
    xq_rec = rng_cl.integers(0, 2, size=(48, 24))
    yq_rec = xq_rec[:, 2] ^ xq_rec[:, 9] ^ xq_rec[:, 17]
    rec_out = cl_model.recall(x_rec, y_rec, xq_rec)
    cl_acc = (
        float(np.mean((np.asarray(rec_out["p"]) >= 0.5).astype(int) == yq_rec)) * 100.0
        if rec_out["found"] and rec_out["p"] is not None
        else 50.0
    )

    # 4. Non-binary domains (continuous_poly, physics_1d, mod_arithmetic, seq_extrapolation)
    nonbin: dict[str, float] = {}
    for dom in ("continuous_poly", "physics_1d", "mod_arithmetic", "seq_extrapolation"):
        scs: list[float] = []
        for k in range(12):
            w = make_domain_world(dom, seed_base + 30000 + hash_free_dom(dom) * 1000 + k)
            r = model.reason(w["x_tr"], w["y_tr"], w["x_q"], seed=seed_base + 30000 + k)
            p = np.asarray(r["p"], dtype=np.float64)
            yq = np.asarray(w["y_q"], dtype=np.float64)
            if w["task_type"] == "cls":
                scs.append(float(np.mean((p >= 0.5) == yq)) * 100.0)
            else:
                rmse = float(np.sqrt(np.mean((p - yq) ** 2)))
                scs.append(float(max(0.0, 1.0 - rmse / max(float(np.std(yq)), 1e-4)) * 100.0))
        nonbin[dom] = round(float(np.mean(scs)), 2)

    # 5. Neural router classification accuracy on unseen episodes
    reg_hits = 0
    reg_tot = 0
    for k in range(12):
        rng_r = np.random.default_rng(seed_base + 40000 + k)
        # linear
        xl = rng_r.integers(0, 2, size=(48, 24)).astype(float)
        yl = xl[:, int(rng_r.integers(0, 24))]
        reg_hits += int(model._route_neural(xl, yl)["regime"] == "binary_fast")
        # modular
        wm = make_domain_world("mod_arithmetic", seed_base + 41000 + k)
        reg_hits += int(model._route_neural(wm["x_tr"], wm["y_tr"])["regime"] == "modular")
        # continuous
        wc = make_domain_world("continuous_poly", seed_base + 42000 + k)
        reg_hits += int(model._route_neural(wc["x_tr"], wc["y_tr"])["regime"] == "nonbinary_cont")
        reg_tot += 3

    # 6. Temporal planning & switching dynamics (using world_model directly)
    kd_scs = [eval_key_door_planning("latent_world_model_planner", seed_base + 50000 + k)["success_pct"] for k in range(12)]
    sw_mses = [eval_switching_dynamics("latent_world_model_planner", seed_base + 60000 + k)["mse_1step"] for k in range(12)]

    # 7. GAUNTLET Stage 2 check (single-model honest report vs trivial random baseline)
    stage2_dir = Path(tempfile.mkdtemp(prefix="jno_stage2_"))
    reports = [
        {
            "model_id": f"janus_nova_one_{model.config.version}",
            "device": "cpu",
            "case_outcomes": bin_outcomes,
            "training_metadata": {"seed": 95, "n_seeds": 1, "effective_batch_size": 1, "attempted_updates": len(bin_outcomes), "successful_updates": len(bin_outcomes)},
        },
        {
            "model_id": "chance_floor",
            "device": "cpu",
            "case_outcomes": {k: False for k in bin_outcomes},
            "training_metadata": {"seed": 95, "n_seeds": 1, "effective_batch_size": 1, "attempted_updates": len(bin_outcomes), "successful_updates": len(bin_outcomes)},
        },
    ]
    s2 = GauntletBridge.run_v4_stage2_campaign(reports, out_dir=stage2_dir)
    assert not s2["has_adapter_error"], "GAUNTLET Stage 2 ADAPTER_ERROR!"

    # Cold replay check on world 0
    rng0 = np.random.default_rng(seed_base)
    x0 = rng0.integers(0, 2, size=(48, 24))
    xq0 = rng0.integers(0, 2, size=(48, 24))
    ws0 = tuple(int(z) for z in rng0.choice(24, size=4, replace=False))
    inv0 = int(rng0.integers(0, 2))
    y0 = (x0[:, ws0[0]] ^ x0[:, ws0[1]] ^ x0[:, ws0[2]] ^ inv0) ^ (rng0.random(48) < 0.08).astype(int)
    cold2 = JanusNovaOne.load(ckpt_path, device="cpu")
    r0_a = model.reason(x0, y0, xq0, seed=seed_base)
    r0_b = cold2.reason(x0, y0, xq0, seed=seed_base)
    replay_diff = float(np.max(np.abs(np.asarray(r0_a["p"]) - np.asarray(r0_b["p"]))))
    assert replay_diff < 1e-6, f"Cold replay diff: {replay_diff}"

    res = {
        "schema": "janus-nova-one-eval-v1",
        "version": model.config.version,
        "checkpoint": ckpt_path.name,
        "param_count": model.router.parameter_count(),
        "training_meta": {k: v for k, v in model.training_meta.items() if k != "loss_history"},
        "metrics": {
            "binary_wide_d24_d32_acc_pct": round(float(np.mean(bin_accs)), 2),
            "binary_d32_acc_pct": round(float(np.mean(bin_d32_accs)), 2),
            "null_abstention_d24_d32_pct": round(100.0 * null_abst / n_null, 2),
            "null_memory_poison_rate_pct": round(100.0 * null_admit / n_null, 2),
            "continual_skill_admitted": bool(ad1["admitted"]),
            "continual_recall_after_6_distractors_pct": round(cl_acc, 2),
            "nonbinary": nonbin,
            "neural_router_unseen_regime_acc_pct": round(100.0 * reg_hits / max(reg_tot, 1), 2),
            "key_door_planning_pct": round(float(np.mean(kd_scs)), 2),
            "switching_dynamics_mse_1step": round(float(np.mean(sw_mses)), 5),
        },
        "cold_replay_max_diff": round(replay_diff, 9),
        "stage2_counts": s2["counts"],
        "stage2_has_adapter_error": bool(s2["has_adapter_error"]),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return res


def hash_free_dom(dom: str) -> int:
    return {"continuous_poly": 1, "physics_1d": 2, "mod_arithmetic": 3, "seq_extrapolation": 4}[dom]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    r = evaluate_checkpoint(args.checkpoint, args.out)
    print(json.dumps(r["metrics"], indent=2))
    print(f"Replay diff: {r['cold_replay_max_diff']}  |  Stage 2: {r['stage2_counts']}")


if __name__ == "__main__":
    main()
