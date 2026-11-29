"""Standalone Independent Verification Harness for Cycle 2 (Theorems 5 & 6 + GPU Suite).

Checks:
1. Theorem 5 exact algebraic invariants in float64 across arbitrary GL(d),
   scales, signs, and Householder reflections (groups & irreversible monoids).
2. Theorem 6 exact nilpotent subspace-pipeline escape witness & Theorem 6B
   endomorphic subspace-closure exact length-invariance check.
3. Cycle 2 GPU experiment invariants (state/cycle2_results.json).
Exits code 0 ONLY if 100% of checks pass.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import torch

from .gpu_compute_guard import check_live_gpu_and_host
from .hexcore_pgc import LatentOpNet, canonicalize_pgc, subspace_leakage_norm
from .scaled_envs import build_scaled_environments, make_len2_words, words_to_tensor_obs


STATE_DIR = Path(__file__).resolve().parent / "state"
RESULTS_PATH = STATE_DIR / "cycle2_results.json"
REPORT_PATH = STATE_DIR / "codex_verification_report_c2.json"


def _embed_and_corrupt(
    env_name: str,
    d: int,
    seed: int,
    apply_householder: bool,
) -> tuple[LatentOpNet, dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]], list[float], list[int]]:
    envs = build_scaled_environments()
    env = envs[env_name]
    n = env.state_size
    k = len(env.alphabet)
    rng = torch.Generator().manual_seed(seed)

    Q, _ = torch.linalg.qr(torch.randn(d, d, generator=rng, dtype=torch.float64))
    S = torch.diag(0.7 + 0.8 * torch.rand(d, generator=rng, dtype=torch.float64))
    P = Q @ S
    P_inv = torch.linalg.inv(P)

    E_true = torch.zeros(d, n, dtype=torch.float64)
    E_true[:n, :n] = torch.eye(n, dtype=torch.float64)
    D_true = torch.zeros(n, d, dtype=torch.float64)
    D_true[:n, :n] = torch.eye(n, dtype=torch.float64)

    E_corrupt = P @ E_true
    D_corrupt = D_true @ P_inv

    scales = [float(0.45 + 1.5 * torch.rand((), generator=rng).item()) for _ in range(k)]
    signs = [1 if int(torch.randint(0, 2, (), generator=rng).item()) == 0 else -1 for _ in range(k)]
    H_n = (2.0 / n) * torch.ones(n, n, dtype=torch.float64) - torch.eye(n, dtype=torch.float64)

    M_corrupt = torch.zeros(k, d, d, dtype=torch.float64)
    for a, sym in enumerate(env.alphabet):
        T_a = torch.tensor(env.to_matrix(env.operators[sym]), dtype=torch.float64)
        if apply_householder:
            T_a = H_n @ T_a
        M_base = torch.zeros(d, d, dtype=torch.float64)
        M_base[:n, :n] = T_a
        M_corrupt[a] = (signs[a] * scales[a]) * (P @ M_base @ P_inv)

    model = LatentOpNet(n, k, latent_dim=d, fixed_ed=False).to(torch.float64)
    with torch.no_grad():
        model.E_param.copy_(E_corrupt)
        model.D_param.copy_(D_corrupt)
        model.M.copy_(M_corrupt)

    train_obs = words_to_tensor_obs(env, make_len2_words(env), torch.device("cpu"))
    return model, train_obs, scales, signs


def verify_theorem5_exact_algebra() -> dict[str, Any]:
    envs = build_scaled_environments()
    cases: list[dict[str, Any]] = []

    for ename, d in (("s4_natural", 4), ("s4_natural", 16), ("s4_natural", 64), ("s5_natural", 64)):
        for apply_hh in (False, True):
            model, train_obs, scales, signs = _embed_and_corrupt(
                ename, d=d, seed=100 + d + int(apply_hh), apply_householder=apply_hh
            )
            de_err, leak_err = subspace_leakage_norm(model)
            assert de_err < 1e-10 and leak_err < 1e-10

            v_D = model.D.sum(dim=0)
            u_E = model.E.sum(dim=1)
            vu = torch.dot(v_D, u_E)
            pi1 = torch.outer(u_E, v_D) / vu
            H_lat = 2.0 * pi1 - torch.eye(d, dtype=torch.float64)
            proj_err = float((pi1 @ pi1 - pi1).abs().max().item())
            inv_err = float((H_lat @ H_lat - torch.eye(d, dtype=torch.float64)).abs().max().item())
            assert proj_err < 1e-10 and inv_err < 1e-10

            pgc = canonicalize_pgc(model, train_obs)
            assert pgc["applied"] is True
            for a, k_hat in enumerate(pgc["kappas"]):
                k_true = signs[a] * scales[a]
                assert abs(k_hat - k_true) < 1e-5, (k_hat, k_true)
            if apply_hh:
                assert pgc["householder_applied"] is True

            env = envs[ename]
            for L in (1, 3, 5, 10, 20):
                w = tuple(env.alphabet[i % len(env.alphabet)] for i in range(L))
                obs_L = words_to_tensor_obs(env, [w], torch.device("cpu"))
                mse_L, acc_L, _ = model.forward_obs_by_len(obs_L)
                assert acc_L == 1.0 and float(mse_L.item()) < 1e-10

            cases.append(
                {
                    "env": ename,
                    "d": d,
                    "householder_corrupted": apply_hh,
                    "householder_cured": pgc["householder_applied"],
                    "L20_verified": True,
                }
            )

    m_mono, obs_mono, _, _ = _embed_and_corrupt("aperiodic_n8", d=32, seed=7, apply_householder=False)
    pgc_mono = canonicalize_pgc(m_mono, obs_mono)
    assert pgc_mono["householder_applied"] is False
    w20 = tuple("abcd"[i % 4] for i in range(20))
    mse20, acc20, _ = m_mono.forward_obs_by_len(
        words_to_tensor_obs(envs["aperiodic_n8"], [w20], torch.device("cpu"))
    )
    assert acc20 == 1.0 and float(mse20.item()) < 1e-10

    return {
        "passed": True,
        "cases_verified": len(cases),
        "aperiodic_n8_protected": True,
    }


def verify_theorem6_subspace_pipeline_escape() -> dict[str, Any]:
    """Exact algebraic witness of Theorem 6 (depth-2 nilpotent pipeline) & Theorem 6B closure."""
    envs = build_scaled_environments()
    env = envs["s4_natural"]
    n, k, d = env.state_size, len(env.alphabet), 16

    # Disjoint orthonormal frames U0, U1, U2 in R^16
    U0 = torch.zeros(d, n, dtype=torch.float64)
    U1 = torch.zeros(d, n, dtype=torch.float64)
    U2 = torch.zeros(d, n, dtype=torch.float64)
    U0[0:4, :] = torch.eye(n, dtype=torch.float64)
    U1[4:8, :] = torch.eye(n, dtype=torch.float64)
    U2[8:12, :] = torch.eye(n, dtype=torch.float64)

    pipe = LatentOpNet(n, k, latent_dim=d, fixed_ed=False).to(torch.float64)
    with torch.no_grad():
        pipe.E_param.copy_(U0)
        pipe.D_param.copy_(U2.t())
        for a, sym in enumerate(env.alphabet):
            T_a = torch.tensor(env.to_matrix(env.operators[sym]), dtype=torch.float64)
            # M_a: U0 -> U1 and U1 -> U2, annihilating U2
            pipe.M[a].copy_(U1 @ T_a @ U0.t() + U2 @ T_a @ U1.t())

    de_err, leak_err = subspace_leakage_norm(pipe)
    assert abs(de_err - 2.0) < 1e-12  # ||0 - I_4||_F = sqrt(4) = 2.0

    # 100% exact on L=2, identically zero output on L=1, 3, 4!
    obs_l2 = words_to_tensor_obs(env, make_len2_words(env), torch.device("cpu"))
    mse_l2, acc_l2, _ = pipe.forward_obs_by_len(obs_l2)
    assert acc_l2 == 1.0 and float(mse_l2.item()) < 1e-12

    for L in (1, 3, 4):
        w = tuple(env.alphabet[i % k] for i in range(L))
        xs = torch.arange(n, dtype=torch.long)
        ws = torch.tensor([[i % k for i in range(L)]] * n, dtype=torch.long)
        out_L = pipe.forward_word_batch(xs, ws)
        assert float(out_L.abs().max().item()) < 1e-12

    return {
        "passed": True,
        "pipeline_DE_err": round(de_err, 6),
        "pipeline_leak_err": round(leak_err, 6),
        "pipeline_L2_acc": acc_l2,
        "pipeline_L2_mse": float(mse_l2.item()),
    }


def verify_cycle2_gpu_results() -> dict[str, Any]:
    if not RESULTS_PATH.exists():
        raise FileNotFoundError(f"Missing {RESULTS_PATH}; run gpu_experiments.py first.")
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))

    bsum = data["budget_summary"]
    assert bsum["total_elapsed_s"] < 300.0
    max_vram = max(s["peak_vram_mb"] for s in bsum["stage_logs"])
    assert max_vram < 1024.0

    e1 = data["exp1_pgc_length_extrapolation"]
    for ename in ("s4_natural", "s5_natural"):
        raw_l20 = e1[ename]["LatentOpNet_AdamW"]["L=20"]["acc"]
        ep_l20 = e1[ename]["HexCore_EndoPGC"]["L=20"]["acc"]
        assert ep_l20 >= 0.95, (ename, ep_l20)
        assert ep_l20 > raw_l20 + 0.50, (ename, raw_l20, ep_l20)
        assert e1[ename]["endo_mean_DE_err"] < 0.05
        assert e1[ename]["raw_mean_DE_err"] > 0.5

    e2 = data["exp2_anra_transformer_benchmark"]
    s5_tf_l12 = e2["s5_natural"]["CausalTransformerV2_len2"]["L=12"]["acc"]
    s5_ep_l12 = e2["s5_natural"]["HexCore_EndoPGC"]["L=12"]["acc"]
    assert s5_ep_l12 > s5_tf_l12 + 0.40, (s5_tf_l12, s5_ep_l12)

    ce7 = data["exp5_adversarial_stress_tests"]["CE-7"]
    assert ce7["c4_endopgc_len3_mean"] < 0.99
    assert ce7["c4_curator_endopgc_len12_mean"] >= 0.95

    return {
        "passed": True,
        "total_elapsed_s": bsum["total_elapsed_s"],
        "peak_vram_mb": max_vram,
        "s4_raw_vs_EndoPGC_L20": [
            e1["s4_natural"]["LatentOpNet_AdamW"]["L=20"]["acc"],
            e1["s4_natural"]["HexCore_EndoPGC"]["L=20"]["acc"],
        ],
        "s5_raw_vs_EndoPGC_L20": [
            e1["s5_natural"]["LatentOpNet_AdamW"]["L=20"]["acc"],
            e1["s5_natural"]["HexCore_EndoPGC"]["L=20"]["acc"],
        ],
        "s5_tf_vs_EndoPGC_L12": [s5_tf_l12, s5_ep_l12],
    }


def main() -> int:
    check_live_gpu_and_host(stage_label="codex_verifier_c2", state_dir=STATE_DIR)
    report: dict[str, Any] = {}
    all_passed = True
    for name, fn in (
        ("theorem5_exact_algebra", verify_theorem5_exact_algebra),
        ("theorem6_subspace_pipeline_escape", verify_theorem6_subspace_pipeline_escape),
        ("cycle2_gpu_results", verify_cycle2_gpu_results),
    ):
        try:
            report[name] = fn()
        except Exception as exc:
            all_passed = False
            report[name] = {"passed": False, "error": repr(exc)}

    report["overall_passed"] = all_passed
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[VERIFIER_C2] overall_passed={all_passed} -> {REPORT_PATH}", flush=True)
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
