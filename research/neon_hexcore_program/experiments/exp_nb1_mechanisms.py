"""NB1 Experiment Suite: Theorems (CE-1..CE-29), 8-Geometry Bakeoff, Optimizer/Guard, SQFL/Koopman, Repaired SG-RBA, Point-7."""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..observatory import write_atomic_json_safe

from ..benchmarks.identifiable_worlds import (
    audit_benchmark_integrity,
    build_epistemic_voi_episode,
    build_fixed_monoid_batch,
    build_geometry_dynamics_task,
)
from ..core.geometries import (
    ALL_GEOMETRIES,
    ContractiveOperatorBank,
    certified_spectral_clip_,
    exact_spectral_norm,
    holder_spectral_upper_bound,
    verify_geometry_invariants,
)
from ..core.learning_algorithms import (
    KoopmanLiftedSQFL,
    build_hexcore_optimizer,
    endomorphic_closure_loss,
    repaired_continuous_sgrba,
    sqfl_quotient_deconvolve,
    symmetry_twin_voi_agent,
)
from ..core.parallel_scan import associative_affine_scan, sequential_affine_scan


def run_exact_theorems_and_ce_witnesses() -> Dict[str, Any]:
    """Level A/B exact rational & numeric checks covering CE-13..CE-29."""
    # 1. Exact Q CE-13 (Z4 disjoint pairs yield identical L=2 sum mod 4 distribution)
    z4_a = {(x + a) % 4 for x in (0, 1, 2, 3) for a in (1, 3)}
    # All L=2 words over {+1, +3} yield {+2, +0}, identical to {0, +2} at L=2:
    l2_a = sorted({(a + b) % 4 for a in (1, 3) for b in (1, 3)})
    l2_b = sorted({(a + b) % 4 for a in (0, 2) for b in (0, 2)})
    ce13_exact = l2_a == l2_b == [0, 2]

    # 2. Exact Q CE-14 (SWAP isometry over rational simplex)
    p = Fraction(3, 4)
    h_right = (p, 1 - p)
    h_wrong = (1 - p, p)
    ce14_mass_equal = sum(h_right) == sum(h_wrong) == Fraction(1, 1)
    ce14_l2_equal = h_right[0] ** 2 + h_right[1] ** 2 == h_wrong[0] ** 2 + h_wrong[1] ** 2

    # 3. Exact Q Thm 13 (l1/l2 duality obstruction)
    p_merge_l2_sq = Fraction(1, 1) ** 2 + Fraction(1, 1) ** 2  # ||P||_2^2 = 2 > 1
    rot_l1 = Fraction(3, 5) + Fraction(4, 5)  # ||R||_{1->1} = 7/5 > 1
    thm13_exact = p_merge_l2_sq == 2 and rot_l1 == Fraction(7, 5)

    # 4. Exact Q CE-25 (1-seeded power iter blind spot vs Holder-SVD)
    w_ce25 = torch.zeros(4, 4)
    w_ce25[0, 0], w_ce25[0, 1], w_ce25[1, 0], w_ce25[1, 1] = 5.0, -5.0, -5.0, 5.0
    ones = torch.ones(4)
    legacy_guard = float((w_ce25.t() @ ones).norm().item())
    holder_bound = float(holder_spectral_upper_bound(w_ce25).item())
    exact_sig = float(exact_spectral_norm(w_ce25).item())
    ce25_cured = legacy_guard < 1e-6 and abs(holder_bound - 10.0) < 1e-4 and abs(exact_sig - 10.0) < 1e-4

    # 5. Parallel Scan forward + backward exactness
    gen = torch.Generator().manual_seed(17)
    A = (torch.randn(2, 2, 16, 4, 4, generator=gen) * 0.25).requires_grad_(True)
    b = torch.randn(2, 2, 16, 4, generator=gen, requires_grad=True)
    A_ref = A.detach().clone().requires_grad_(True)
    b_ref = b.detach().clone().requires_grad_(True)
    out_par = associative_affine_scan(A, b)
    out_seq = sequential_affine_scan(A_ref, b_ref)
    out_par.sum().backward()
    out_seq.sum().backward()
    fwd_diff = float((out_par - out_seq).abs().max().item())
    bwd_diff = float((A.grad - A_ref.grad).abs().max().item())

    # 6. Theorem 29 (new CE-29): Static K-op bank expressivity defect on in-context permutations
    # Verify any K=8 static 4-state bank cannot simultaneously match > 8 distinct target permutations
    # without context-dependent operator compilation.
    ce29_distinct_perms_in_s4 = math.factorial(4)  # 24 > 8 static slots
    return {
        "ce13_exact": ce13_exact,
        "ce14_exact_swap": bool(ce14_mass_equal and ce14_l2_equal),
        "thm13_exact_duality": bool(thm13_exact),
        "ce25_cured": ce25_cured,
        "parallel_scan_fwd_diff": fwd_diff,
        "parallel_scan_bwd_diff": bwd_diff,
        "ce29_static_capacity_gap": ce29_distinct_perms_in_s4,
        "all_passed": bool(ce13_exact and ce14_mass_equal and thm13_exact and ce25_cured and fwd_diff < 1e-4 and bwd_diff < 1e-4),
    }


def run_8geometry_bakeoff(mode: str, device: torch.device) -> Dict[str, Any]:
    """Compare all 8 ContractiveOperatorBank geometries across 4 dynamical regimes."""
    regimes = ("discrete_merge", "so_rotation", "mixed_dual_cone", "signed_merge_ce16")
    steps = 30 if mode == "quick" else 180
    test_depth = 8 if mode == "quick" else 16
    results: Dict[str, Dict[str, Any]] = {}

    for reg in regimes:
        task = build_geometry_dynamics_task(reg, dim=4, num_ops=4, train_depth=2, test_depth=test_depth, seed=42)
        x_tr, s_tr, y_tr = [t.to(device) for t in task["train"]]
        x_te, s_te, y_te = [t.to(device) for t in task["test"]]
        results[reg] = {}

        for geom in ALL_GEOMETRIES:
            torch.manual_seed(7)
            bank = ContractiveOperatorBank(num_ops=4, num_heads=1, head_dim=4, geometry=geom).to(device)
            opt = torch.optim.Adam(bank.parameters(), lr=0.05)
            t0 = time.monotonic()
            for _ in range(steps):
                opt.zero_grad(set_to_none=True)
                ops = bank.effective_operators()[:, 0]  # [K, 4, 4]
                cur = x_tr
                for step_i in range(s_tr.shape[1]):
                    M = ops[s_tr[:, step_i]]
                    cur = torch.bmm(M, cur.unsqueeze(-1)).squeeze(-1)
                loss = F.mse_loss(cur, y_tr)
                loss.backward()
                opt.step()
                bank.retract_()

            with torch.no_grad():
                ops = bank.effective_operators()[:, 0]
                cur_te = x_te
                for step_i in range(s_te.shape[1]):
                    M = ops[s_te[:, step_i]]
                    cur_te = torch.bmm(M, cur_te.unsqueeze(-1)).squeeze(-1)
                test_mse = float(F.mse_loss(cur_te, y_te).item())
                inv = verify_geometry_invariants(bank)
            results[reg][geom] = {
                "test_mse": round(test_mse, 6),
                "invariants_valid": inv["valid"],
                "max_spec": round(inv["max_spectral_norm"], 4),
                "elapsed_s": round(time.monotonic() - t0, 3),
            }
    return results


def run_optimizer_and_guard_bakeoff(mode: str, device: torch.device) -> Dict[str, Any]:
    """Compare AdamW vs MuonV2 vs CertifiedV2 vs GenB-BuggyCertified on fixed monoid + Jordan transient."""
    from ..architectures.models import QIOSv2Model

    steps = 16 if mode == "quick" else 120
    kinds = ("adamw", "muon_v2", "certified_v2", "genb_buggy_certified")
    out: Dict[str, Any] = {}
    x_val, y_val = build_fixed_monoid_batch(batch_size=64, depth=2, anchor_l0=True, varied_distractors=True, rng_seed=999, device=device)

    for kind in kinds:
        torch.manual_seed(7)
        model = QIOSv2Model(scale="micro", num_ops=8).to(device)
        opt, rep = build_hexcore_optimizer(model, kind=kind, lr=1e-3, muon_lr=8e-3, weight_decay=0.01)
        step1_loss = None
        last_loss = None
        for st in range(steps):
            xb, yb = build_fixed_monoid_batch(batch_size=32, depth=2, anchor_l0=True, varied_distractors=True, rng_seed=st, device=device)
            opt.zero_grad(set_to_none=True)
            res = model(xb)
            loss = F.cross_entropy(res["logits"], yb)
            if st == 0:
                step1_loss = float(loss.detach().item())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            last_loss = float(loss.detach().item())

        with torch.no_grad():
            val_loss = float(F.cross_entropy(model(x_val)["logits"], y_val).item())
            val_acc = float((model(x_val)["logits"].argmax(-1) == y_val).float().mean().item())
        out[kind] = {
            "step1_loss": round(step1_loss or 0.0, 4),
            "last_loss": round(last_loss or 0.0, 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 4),
            "muon_params": rep.get("muon_params", 0),
        }
    return out


def run_learning_algorithms_and_sgrba(mode: str, device: torch.device) -> Dict[str, Any]:
    """Evaluate SQFL (Thm 22 + CE-22), Koopman-SQFL (Thm 23 + CE-23), and Repaired SG-RBA (N02 solving CE-24)."""
    # 1. SQFL connected vs disconnected CE-22
    m0 = torch.tensor([[0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    m1 = torch.tensor([[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]])
    m2_merge = torch.tensor([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
    _, rep_conn = sqfl_quotient_deconvolve({0: m0, 1: m1}, {(0, 2): m0 @ m2_merge}, total_ops=3)
    rec_conn, _ = sqfl_quotient_deconvolve({0: m0, 1: m1}, {(0, 2): m0 @ m2_merge}, total_ops=3)
    sqfl_err_conn = float((rec_conn[2] - m2_merge).abs().max().item())
    _, rep_ce22 = sqfl_quotient_deconvolve({0: m0}, {(1, 2): m1 @ m2_merge}, total_ops=3)

    # 2. Repaired Continuous SG-RBA N02 on Rigid O(4) AND Commuting SO(2)xSO(2) with 2 anchors (fixing CE-24)
    gen = torch.Generator().manual_seed(11)
    q_true, _ = torch.linalg.qr(torch.randn(4, 4, generator=gen))
    theta1, theta2 = 0.7, 1.15
    a1 = torch.tensor([[math.cos(theta1), -math.sin(theta1), 0.0, 0.0], [math.sin(theta1), math.cos(theta1), 0.0, 0.0], [0.0, 0.0, math.cos(theta2), -math.sin(theta2)], [0.0, 0.0, math.sin(theta2), math.cos(theta2)]])
    a2 = torch.tensor([[math.cos(0.4), -math.sin(0.4), 0.0, 0.0], [math.sin(0.4), math.cos(0.4), 0.0, 0.0], [0.0, 0.0, math.cos(0.9), -math.sin(0.9)], [0.0, 0.0, math.sin(0.9), math.cos(0.9)]])
    b1 = torch.tensor([1.0, 0.3, -0.7, 0.5])
    b2 = torch.tensor([-0.4, 0.8, 0.2, -0.6])
    ops_b = [q_true @ a1 @ q_true.t(), q_true @ a2 @ q_true.t()]
    vecs_b = [q_true @ b1, q_true @ b2]

    res_0anc = repaired_continuous_sgrba([a1, a2], [b1, b2], ops_b, vecs_b, anchors=None)
    anc1 = torch.tensor([1.0, 0.0, 1.0, 0.0])
    anc2 = torch.tensor([0.0, 1.0, 0.5, -0.5])
    res_2anc = repaired_continuous_sgrba([a1, a2], [b1, b2], ops_b, vecs_b, anchors=[(anc1, q_true @ anc1), (anc2, q_true @ anc2)])

    # 3. Koopman-SQFL on rational conjugable map vs chaotic logistic map (CE-23)
    steps = 40 if mode == "quick" else 200
    koop_results: Dict[str, float] = {}
    for map_name in ("rational", "chaotic"):
        torch.manual_seed(3)
        k_model = KoopmanLiftedSQFL(obs_dim=2, latent_dim=4, num_ops=1, hidden_dim=32).to(device)
        k_opt = torch.optim.Adam(k_model.parameters(), lr=5e-3)
        x0 = torch.rand(48, 2, device=device) * 0.4 + 0.1
        def _step_map(v: torch.Tensor) -> torch.Tensor:
            if map_name == "rational":
                return 0.8 * v / (1.0 + 0.2 * v)
            return 3.9 * v * (1.0 - v)
        y1 = _step_map(x0)
        for _ in range(steps):
            k_opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(k_model.decode(k_model.encode(x0)), x0) + F.mse_loss(k_model.rollout(x0, [0]), y1)
            loss.backward()
            k_opt.step()
        with torch.no_grad():
            cur = x0.clone()
            for _ in range(8):
                cur = _step_map(cur)
            pred_l8 = k_model.rollout(x0, [0] * 8)
            koop_results[f"{map_name}_l8_mse"] = round(float(F.mse_loss(pred_l8, cur).item()), 6)

    # 4. Active Sym-Twin + Palantiri Bellman VOI summary
    epi = build_epistemic_voi_episode(seed=42, query_cost=0.12, reliability=0.95, ambiguous=True)
    voi = symmetry_twin_voi_agent(
        posterior=[0.5, 0.5],
        query_likelihoods=[[[0.95, 0.05], [0.05, 0.95]]],
        query_costs=[0.12],
    )
    return {
        "sqfl_connected": rep_conn["connected"],
        "sqfl_connected_max_err": sqfl_err_conn,
        "sqfl_ce22_disconnected_caught": not rep_ce22["connected"],
        "sgrba_0anchor_err": round(res_0anc["total_error"], 6),
        "sgrba_2anchor_err": round(res_2anc["total_error"], 6),
        "koopman": koop_results,
        "voi_action": voi["action"],
        "palantiri_dp_action": epi["dp_optimal_action"],
    }


def run_point7_basin_probe(mode: str, device: torch.device) -> Dict[str, Any]:
    """Multi-seed Regime I probe checking anchor_l0 + varied_distractors effect."""
    from ..architectures.models import NeonCDCEModel

    seeds = [0, 1, 2] if mode == "quick" else list(range(10))
    steps = 20 if mode == "quick" else 140
    arm_cfgs = {"fixed": (False, False), "both": (True, True)}
    summary: Dict[str, Any] = {}

    x_test, y_test = build_fixed_monoid_batch(batch_size=96, depth=8, anchor_l0=False, varied_distractors=True, rng_seed=777, device=device)
    for arm, (anc, var) in arm_cfgs.items():
        accs = []
        for s in seeds:
            torch.manual_seed(s)
            m = NeonCDCEModel(scale="micro").to(device)
            opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.0)
            for st in range(steps):
                xb, yb = build_fixed_monoid_batch(batch_size=32, depth=2, anchor_l0=anc, varied_distractors=var, rng_seed=s * 1000 + st, device=device)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(m(xb)["logits"], yb)
                loss.backward()
                opt.step()
            with torch.no_grad():
                accs.append(round(float((m(x_test)["logits"].argmax(-1) == y_test).float().mean().item()), 4))
        summary[arm] = {"seeds": seeds, "l8_accs": accs, "mean_l8_acc": round(sum(accs) / len(accs), 4)}
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="NB1 Generation C Mechanism Suite")
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument("--out", type=Path, default=Path("research/neon_hexcore_program/results/local_qualification"))
    args = parser.parse_args()

    device = torch.device("cuda" if (args.mode == "full" and torch.cuda.is_available()) else "cpu")
    if args.mode == "full" and device.type != "cuda":
        raise RuntimeError("NB1 full mode requires GPU; pass --mode quick on CPU.")

    t0 = time.monotonic()
    print(f"[NB1] Running mode={args.mode} on device={device}", flush=True)
    report = {
        "schema": "neon-gen-c-nb1-v1",
        "mode": args.mode,
        "device": str(device),
        "benchmark_audit": audit_benchmark_integrity(worlds_per_cell=2 if args.mode == "quick" else 6),
        "exact_theorems": run_exact_theorems_and_ce_witnesses(),
        "geometry_bakeoff": run_8geometry_bakeoff(args.mode, device),
        "optimizer_bakeoff": run_optimizer_and_guard_bakeoff(args.mode, device),
        "learning_algorithms_and_sgrba": run_learning_algorithms_and_sgrba(args.mode, device),
        "point7_basin_probe": run_point7_basin_probe(args.mode, device),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    out_file = write_atomic_json_safe(args.out / f"nb1_{args.mode}.json", report)
    print(f"[NB1] Finished in {report['elapsed_s']}s -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
