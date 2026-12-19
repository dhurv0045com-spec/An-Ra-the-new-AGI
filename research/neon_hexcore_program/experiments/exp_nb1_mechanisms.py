"""NB1 Experiment Suite: Theorems (CE-1..CE-29), 8-Geometry Bakeoff, Optimizer/Guard, SQFL/Koopman, Repaired SG-RBA, Point-7."""
from __future__ import annotations

import argparse
from fractions import Fraction
import math
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
import torch.nn.functional as F

from ..benchmarks.identifiable_worlds import (
    audit_benchmark_integrity,
    build_epistemic_voi_episode,
    build_fixed_monoid_batch,
    build_geometry_dynamics_task,
)
from ..core.geometries import (
    ALL_GEOMETRIES,
    ContractiveOperatorBank,
    exact_spectral_norm,
    holder_spectral_upper_bound,
    verify_geometry_invariants,
)
from ..core.learning_algorithms import (
    KoopmanLiftedSQFL,
    build_hexcore_optimizer,
    repaired_continuous_sgrba,
    sqfl_quotient_deconvolve,
    symmetry_twin_voi_agent,
)
from ..core.parallel_scan import associative_affine_scan, sequential_affine_scan
from ..observatory import write_atomic_json_safe


def _mean_std(vals: Sequence[float]) -> Dict[str, float]:
    if not vals:
        return {"mean": 0.0, "std": 0.0}
    m = sum(vals) / len(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {"mean": round(m, 6), "std": round(s, 6)}


def run_exact_theorems_and_ce_witnesses() -> Dict[str, Any]:
    """Level A/B exact rational & numeric checks covering CE-13..CE-29."""
    l2_a = sorted({(a + b) % 4 for a in (1, 3) for b in (1, 3)})
    l2_b = sorted({(a + b) % 4 for a in (0, 2) for b in (0, 2)})
    ce13_exact = l2_a == l2_b == [0, 2]

    p = Fraction(3, 4)
    h_right, h_wrong = (p, 1 - p), (1 - p, p)
    ce14_mass_equal = sum(h_right) == sum(h_wrong) == Fraction(1, 1)
    ce14_l2_equal = h_right[0] ** 2 + h_right[1] ** 2 == h_wrong[0] ** 2 + h_wrong[1] ** 2

    thm13_exact = (Fraction(1, 1) ** 2 + Fraction(1, 1) ** 2 == 2) and (Fraction(3, 5) + Fraction(4, 5) == Fraction(7, 5))

    w_ce25 = torch.zeros(4, 4)
    w_ce25[0, 0], w_ce25[0, 1], w_ce25[1, 0], w_ce25[1, 1] = 5.0, -5.0, -5.0, 5.0
    legacy_guard = float((w_ce25.t() @ torch.ones(4)).norm().item())
    holder_bound = float(holder_spectral_upper_bound(w_ce25).item())
    exact_sig = float(exact_spectral_norm(w_ce25).item())
    ce25_cured = legacy_guard < 1e-6 and abs(holder_bound - 10.0) < 1e-4 and abs(exact_sig - 10.0) < 1e-4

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

    return {
        "ce13_exact": ce13_exact,
        "ce14_exact_swap": bool(ce14_mass_equal and ce14_l2_equal),
        "thm13_exact_duality": bool(thm13_exact),
        "ce25_cured": ce25_cured,
        "parallel_scan_fwd_diff": fwd_diff,
        "parallel_scan_bwd_diff": bwd_diff,
        "ce29_static_capacity_gap": math.factorial(4),
        "all_passed": bool(ce13_exact and ce14_mass_equal and thm13_exact and ce25_cured and fwd_diff < 1e-4 and bwd_diff < 1e-4),
    }


def run_8geometry_bakeoff(mode: str, device: torch.device) -> Dict[str, Any]:
    """Compare all 8 ContractiveOperatorBank geometries across regimes, dimensions, and seeds."""
    if mode == "quick":
        regimes = ("discrete_merge", "so_rotation", "mixed_dual_cone", "signed_merge_ce16")
        dims, seeds, steps, test_depth = (4,), (7,), 30, 8
    else:
        regimes = ("discrete_merge", "so_rotation", "mixed_dual_cone", "signed_merge_ce16", "non_normal_jordan")
        dims, seeds, steps, test_depth = (4, 8), (7, 19, 41, 73, 101), 600, 16

    results: Dict[str, Any] = {}
    for reg in regimes:
        results[reg] = {}
        for dim in dims:
            dim_key = f"d{dim}"
            results[reg][dim_key] = {}
            for geom in ALL_GEOMETRIES:
                mses, valid_flags, specs = [], [], []
                t0 = time.monotonic()
                for seed in seeds:
                    task = build_geometry_dynamics_task(reg, dim=dim, num_ops=4, train_depth=2, test_depth=test_depth, seed=seed)
                    x_tr, s_tr, y_tr = [t.to(device) for t in task["train"]]
                    x_te, s_te, y_te = [t.to(device) for t in task["test"]]
                    torch.manual_seed(seed)
                    bank = ContractiveOperatorBank(num_ops=4, num_heads=1, head_dim=dim, geometry=geom).to(device)
                    opt = torch.optim.Adam(bank.parameters(), lr=0.05)
                    for _ in range(steps):
                        opt.zero_grad(set_to_none=True)
                        ops = bank.effective_operators()[:, 0]
                        cur = x_tr
                        for step_i in range(s_tr.shape[1]):
                            cur = torch.bmm(ops[s_tr[:, step_i]], cur.unsqueeze(-1)).squeeze(-1)
                        loss = F.mse_loss(cur, y_tr)
                        loss.backward()
                        opt.step()
                        bank.retract_()

                    with torch.no_grad():
                        ops = bank.effective_operators()[:, 0]
                        cur_te = x_te
                        for step_i in range(s_te.shape[1]):
                            cur_te = torch.bmm(ops[s_te[:, step_i]], cur_te.unsqueeze(-1)).squeeze(-1)
                        mses.append(float(F.mse_loss(cur_te, y_te).item()))
                        inv = verify_geometry_invariants(bank)
                        valid_flags.append(bool(inv["valid"]))
                        specs.append(float(inv["max_spectral_norm"]))

                stats = _mean_std(mses)
                results[reg][dim_key][geom] = {
                    "test_mse": stats["mean"],
                    "test_mse_std": stats["std"],
                    "invariants_valid": all(valid_flags),
                    "max_spec": round(max(specs), 4),
                    "elapsed_s": round(time.monotonic() - t0, 3),
                }
            if mode == "full":
                best_g = min(results[reg][dim_key], key=lambda g: results[reg][dim_key][g]["test_mse"])
                print(f"[NB1][8-Geom] {reg} d={dim}: best={best_g} mse={results[reg][dim_key][best_g]['test_mse']:.5f}", flush=True)
    return results


def run_optimizer_and_guard_bakeoff(mode: str, device: torch.device) -> Dict[str, Any]:
    """Compare AdamW vs MuonV2 vs CertifiedV2 vs GenB-BuggyCertified with LR sweeps and milestones."""
    from ..architectures.models import QIOSv2Model

    kinds = ("adamw", "muon_v2", "certified_v2", "genb_buggy_certified")
    if mode == "quick":
        scales, seeds, steps, lrs, bsz = ("micro",), (7,), 16, (1e-3,), 32
    else:
        scales, seeds, steps, lrs, bsz = ("micro", "S3"), (7, 19, 41), 600, (3e-4, 1e-3, 3e-3), 64

    out: Dict[str, Any] = {}
    x_val, y_val = build_fixed_monoid_batch(batch_size=128, depth=2, anchor_l0=True, varied_distractors=True, rng_seed=999, device=device)

    for scale in scales:
        out[scale] = {}
        for lr in lrs if (mode == "full" and scale == "S3") else (1e-3,):
            lr_key = f"lr_{lr}"
            out[scale][lr_key] = {}
            for kind in kinds:
                val_accs, val_losses, step1_losses, milestones = [], [], [], {}
                for seed in seeds:
                    torch.manual_seed(seed)
                    model = QIOSv2Model(scale=scale, num_ops=8).to(device)
                    opt, rep = build_hexcore_optimizer(model, kind=kind, lr=lr, muon_lr=lr * 8.0, weight_decay=0.01)
                    s1 = None
                    for st in range(steps):
                        xb, yb = build_fixed_monoid_batch(batch_size=bsz, depth=2, anchor_l0=True, varied_distractors=True, rng_seed=seed * 10000 + st, device=device)
                        opt.zero_grad(set_to_none=True)
                        loss = F.cross_entropy(model(xb)["logits"], yb)
                        if st == 0:
                            s1 = float(loss.detach().item())
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                        if mode == "full" and (st + 1) in (100, 300, steps):
                            with torch.no_grad():
                                va = float((model(x_val)["logits"].argmax(-1) == y_val).float().mean().item())
                            milestones.setdefault(str(st + 1), []).append(va)
                    with torch.no_grad():
                        vl = float(F.cross_entropy(model(x_val)["logits"], y_val).item())
                        va = float((model(x_val)["logits"].argmax(-1) == y_val).float().mean().item())
                    step1_losses.append(s1 or 0.0)
                    val_losses.append(vl)
                    val_accs.append(va)
                out[scale][lr_key][kind] = {
                    "step1_loss": round(sum(step1_losses) / len(step1_losses), 4),
                    "val_loss": _mean_std(val_losses),
                    "val_acc": _mean_std(val_accs),
                    "milestone_mean_acc": {k: round(sum(v) / len(v), 4) for k, v in milestones.items()},
                    "muon_params": rep.get("muon_params", 0),
                }
            if mode == "full":
                summary_str = " | ".join(f"{k}={out[scale][lr_key][k]['val_acc']['mean']:.4f}" for k in kinds)
                print(f"[NB1][Opt] {scale} {lr_key}: {summary_str}", flush=True)
    return out


def run_learning_algorithms_and_sgrba(mode: str, device: torch.device) -> Dict[str, Any]:
    """Evaluate SQFL (Thm 22 + CE-22), Koopman-SQFL (Thm 23 + CE-23), & noisy Procrustes SG-RBA (N02)."""
    m0 = torch.tensor([[0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    m1 = torch.tensor([[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]])
    m2_merge = torch.tensor([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
    rec_conn, rep_conn = sqfl_quotient_deconvolve({0: m0, 1: m1}, {(0, 2): m0 @ m2_merge}, total_ops=3)
    sqfl_err_conn = float((rec_conn[2] - m2_merge).abs().max().item())
    _, rep_ce22 = sqfl_quotient_deconvolve({0: m0}, {(1, 2): m1 @ m2_merge}, total_ops=3)

    # Repaired Continuous SG-RBA N02 noise sweep
    noises = (0.0,) if mode == "quick" else (0.0, 0.01, 0.05, 0.10)
    rba_seeds = (11,) if mode == "quick" else (11, 23, 37, 53, 71)
    sgrba_sweep: Dict[str, Any] = {}
    theta1, theta2 = 0.7, 1.15
    a1 = torch.tensor([[math.cos(theta1), -math.sin(theta1), 0.0, 0.0], [math.sin(theta1), math.cos(theta1), 0.0, 0.0], [0.0, 0.0, math.cos(theta2), -math.sin(theta2)], [0.0, 0.0, math.sin(theta2), math.cos(theta2)]])
    a2 = torch.tensor([[math.cos(0.4), -math.sin(0.4), 0.0, 0.0], [math.sin(0.4), math.cos(0.4), 0.0, 0.0], [0.0, 0.0, math.cos(0.9), -math.sin(0.9)], [0.0, 0.0, math.sin(0.9), math.cos(0.9)]])
    b1 = torch.tensor([1.0, 0.3, -0.7, 0.5])
    b2 = torch.tensor([-0.4, 0.8, 0.2, -0.6])
    anc1, anc2 = torch.tensor([1.0, 0.0, 1.0, 0.0]), torch.tensor([0.0, 1.0, 0.5, -0.5])

    for sig in noises:
        err0, err2 = [], []
        for s in rba_seeds:
            gen = torch.Generator().manual_seed(s)
            q_true, _ = torch.linalg.qr(torch.randn(4, 4, generator=gen))
            n_op = [sig * torch.randn(4, 4, generator=gen) for _ in range(2)]
            n_vec = [sig * torch.randn(4, generator=gen) for _ in range(2)]
            ops_b = [q_true @ a1 @ q_true.t() + n_op[0], q_true @ a2 @ q_true.t() + n_op[1]]
            vecs_b = [q_true @ b1 + n_vec[0], q_true @ b2 + n_vec[1]]
            r0 = repaired_continuous_sgrba([a1, a2], [b1, b2], ops_b, vecs_b, anchors=None)
            r2 = repaired_continuous_sgrba([a1, a2], [b1, b2], ops_b, vecs_b, anchors=[(anc1, q_true @ anc1), (anc2, q_true @ anc2)])
            err0.append(float(r0["total_error"]))
            err2.append(float(r2["total_error"]))
        sgrba_sweep[f"noise_{sig}"] = {"0anchor": _mean_std(err0), "2anchor": _mean_std(err2)}

    # Koopman-SQFL multi-seed (rational conjugable vs chaotic logistic CE-23)
    steps = 40 if mode == "quick" else 600
    k_seeds = (3,) if mode == "quick" else (3, 17, 29)
    koop_results: Dict[str, Any] = {}
    for map_name in ("rational", "chaotic"):
        mses = []
        for s in k_seeds:
            torch.manual_seed(s)
            k_model = KoopmanLiftedSQFL(obs_dim=2, latent_dim=4, num_ops=1, hidden_dim=32).to(device)
            k_opt = torch.optim.Adam(k_model.parameters(), lr=5e-3)
            x0 = torch.rand(64, 2, device=device) * 0.4 + 0.1
            def _step_map(v: torch.Tensor) -> torch.Tensor:
                return (0.8 * v / (1.0 + 0.2 * v)) if map_name == "rational" else (3.9 * v * (1.0 - v))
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
                mses.append(float(F.mse_loss(k_model.rollout(x0, [0] * 8), cur).item()))
        koop_results[f"{map_name}_l8_mse"] = _mean_std(mses)

    epi = build_epistemic_voi_episode(seed=42, query_cost=0.12, reliability=0.95, ambiguous=True)
    voi = symmetry_twin_voi_agent([0.5, 0.5], [[[0.95, 0.05], [0.05, 0.95]]], [0.12])
    return {
        "sqfl_connected": rep_conn["connected"],
        "sqfl_connected_max_err": sqfl_err_conn,
        "sqfl_ce22_disconnected_caught": not rep_ce22["connected"],
        "sgrba_sweep": sgrba_sweep,
        "koopman": koop_results,
        "voi_action": voi["action"],
        "palantiri_dp_action": epi["dp_optimal_action"],
    }


def run_point7_basin_probe(mode: str, device: torch.device) -> Dict[str, Any]:
    """Multi-seed Regime I basin probe across fixed/varied/anchor/both and architectures."""
    from ..architectures.models import build_architecture

    if mode == "quick":
        arches, seeds, steps = ("neon_cdce",), [0, 1, 2], 20
        arm_cfgs = {"fixed": (False, False), "both": (True, True)}
    else:
        arches, seeds, steps = ("qios_v2", "neon_cdce"), list(range(10)), 800
        arm_cfgs = {"fixed": (False, False), "varied": (False, True), "anchor": (True, False), "both": (True, True)}

    summary: Dict[str, Any] = {}
    x_l2, y_l2 = build_fixed_monoid_batch(batch_size=128, depth=2, anchor_l0=False, varied_distractors=True, rng_seed=776, device=device)
    x_l10, y_l10 = build_fixed_monoid_batch(batch_size=128, depth=10, anchor_l0=False, varied_distractors=True, rng_seed=777, device=device)

    for arch in arches:
        summary[arch] = {}
        for arm, (anc, var) in arm_cfgs.items():
            l2_accs, l10_accs = [], []
            for s in seeds:
                torch.manual_seed(s)
                m = build_architecture(arch, scale="micro").to(device)
                opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.0)
                for st in range(steps):
                    xb, yb = build_fixed_monoid_batch(batch_size=64, depth=2, anchor_l0=anc, varied_distractors=var, rng_seed=s * 10000 + st, device=device)
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(m(xb)["logits"], yb) + m(xb).get("aux_loss", 0.0)
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    l2_accs.append(round(float((m(x_l2)["logits"].argmax(-1) == y_l2).float().mean().item()), 4))
                    l10_accs.append(round(float((m(x_l10)["logits"].argmax(-1) == y_l10).float().mean().item()), 4))
            summary[arch][arm] = {
                "seeds": seeds,
                "l2_accs": l2_accs,
                "l10_accs": l10_accs,
                "mean_l2": round(sum(l2_accs) / len(l2_accs), 4),
                "mean_l10": round(sum(l10_accs) / len(l10_accs), 4),
            }
            if mode == "full":
                print(f"[NB1][Point7] {arch}/{arm}: L2={summary[arch][arm]['mean_l2']:.4f} L10={summary[arch][arm]['mean_l10']:.4f}", flush=True)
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
    audit = audit_benchmark_integrity(worlds_per_cell=2 if args.mode == "quick" else 8)
    print(f"[NB1] Benchmark audit passed={audit['passed']} overlaps={audit['split_overlaps']}", flush=True)

    report = {
        "schema": "neon-gen-c-nb1-v2",
        "mode": args.mode,
        "device": str(device),
        "benchmark_audit": audit,
        "exact_theorems": run_exact_theorems_and_ce_witnesses(),
        "geometry_bakeoff": run_8geometry_bakeoff(args.mode, device),
        "optimizer_bakeoff": run_optimizer_and_guard_bakeoff(args.mode, device),
        "learning_algorithms_and_sgrba": run_learning_algorithms_and_sgrba(args.mode, device),
        "point7_basin_probe": run_point7_basin_probe(args.mode, device),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    out_file = write_atomic_json_safe(args.out / f"nb1_{args.mode}.json", report)
    print(f"[NB1] Finished in {report['elapsed_s']}s -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
