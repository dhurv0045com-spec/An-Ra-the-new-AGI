"""NB2 Experiment Suite: Dual/Triple Interactions, Competent-Parent Continual DSR, and Grounded Metacognition."""
from __future__ import annotations

import argparse
import random
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..benchmarks.identifiable_worlds import (
    build_continual_retention_tasks,
    collate_execution_batch,
    sample_execution_dataset,
    stream_execution_batch,
)
from ..core.contextual_compiler import ContextualDualConeExecutor, NonDilutedCognitiveRouter
from ..core.geometries import project_col_delta_plus
from ..core.learning_algorithms import build_hexcore_optimizer, sqfl_quotient_deconvolve
from ..core.memory_dsr import (
    EWCHelper,
    LoRAAdapterHead,
    LowRankSubspaceDSR,
    MemorylessDSRLayerV2,
    ReplayBuffer,
)
from ..core.metacognition import (
    ACTION_ABSTAIN,
    ACTION_ANSWER,
    ACTION_QUERY,
    PartialStructuralVerifier,
    PureInternalStoppingController,
    VerifierResidualStoppingController,
    counterfactual_bisection_localize,
)
from ..observatory import write_atomic_json_safe


def _mean_std(vals: Sequence[float]) -> Dict[str, float]:
    if not vals:
        return {"mean": 0.0, "std": 0.0}
    m = sum(vals) / len(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {"mean": round(m, 4), "std": round(s, 4)}


def run_continual_retention_suite(mode: str, device: torch.device) -> Dict[str, Any]:
    """Test MemorylessDSR-V2 & LowRankSubspaceDSR across 3 regimes and up to 4 sequential tasks."""
    if mode == "quick":
        regimes = ("orthogonal_low_rank", "correlated_high_rank")
        seeds, num_tasks, init_steps, adapt_steps = (7,), 2, 80, 60
        arms = ("dsr_v2", "low_rank_dsr_16", "finetune_wd", "ewc", "replay_64", "lora")
    else:
        regimes = ("orthogonal_low_rank", "moderate_overlap", "correlated_high_rank")
        seeds, num_tasks, init_steps, adapt_steps = (7, 19, 41), 4, 400, 200
        arms = ("dsr_v2", "low_rank_dsr_8", "low_rank_dsr_16", "finetune_wd", "ewc", "replay_16", "replay_64", "lora")

    out: Dict[str, Any] = {}
    for reg in regimes:
        out[reg] = {}
        for arm in arms:
            parent_accs, old_afters, forgettings, new_accs, ranks_q1, gated_count = [], [], [], [], [], 0
            for seed in seeds:
                tasks = build_continual_retention_tasks(regime=reg, in_dim=32, num_tasks=num_tasks, classes_per_task=4, n_samples=192, seed=seed)
                x0, y0 = tasks[0]["x"].to(device), tasks[0]["y"].to(device)
                num_classes = tasks[0]["num_classes"]

                torch.manual_seed(seed)
                if arm == "dsr_v2":
                    model: nn.Module = MemorylessDSRLayerV2(32, 64, num_classes).to(device)
                elif arm == "low_rank_dsr_8":
                    model = LowRankSubspaceDSR(32, 64, num_classes, max_rank=8).to(device)
                elif arm == "low_rank_dsr_16":
                    model = LowRankSubspaceDSR(32, 64, num_classes, max_rank=16).to(device)
                elif arm == "lora":
                    model = LoRAAdapterHead(32, num_classes, rank=8).to(device)
                else:
                    model = nn.Sequential(nn.Linear(32, 64), nn.LeakyReLU(0.1), nn.Linear(64, num_classes)).to(device)

                opt = torch.optim.AdamW(model.parameters(), lr=2e-2, weight_decay=0.05 if arm == "finetune_wd" else 0.0)
                for _ in range(init_steps):
                    opt.zero_grad(set_to_none=True)
                    F.cross_entropy(model(x0), y0).backward()
                    opt.step()

                with torch.no_grad():
                    p_acc = float((model(x0).argmax(-1) == y0).float().mean().item())
                if p_acc < 0.85:
                    gated_count += 1
                    continue

                ewc = EWCHelper(model, strength=40.0) if arm == "ewc" else None
                rep_cap = 16 if arm == "replay_16" else (64 if arm == "replay_64" else 0)
                replay = ReplayBuffer(max_per_task=rep_cap) if rep_cap > 0 else None

                # Sequentially train tasks 1 .. num_tasks - 1
                if hasattr(model, "consolidate_subspace"):
                    stats_sub = model.consolidate_subspace(x0)  # type: ignore[operator]
                    if arm == "dsr_v2" and stats_sub.get("nullity_q2", 1) < 16 and hasattr(model, "expand_and_register_"):
                        model.expand_and_register_(32, optimizer=opt)  # type: ignore[operator]
                if ewc is not None:
                    ewc.consolidate(model, x0, y0)
                if replay is not None:
                    replay.add(x0, y0)

                for t_idx in range(1, num_tasks):
                    xt, yt = tasks[t_idx]["x"].to(device), tasks[t_idx]["y"].to(device)
                    for _ in range(adapt_steps):
                        opt.zero_grad(set_to_none=True)
                        loss = F.cross_entropy(model(xt), yt)
                        if ewc is not None:
                            loss = loss + ewc.penalty(model)
                        if replay is not None:
                            rx, ry = replay.sample(64, device)
                            loss = loss + F.cross_entropy(model(rx), ry)
                        loss.backward()
                        opt.step()
                        if hasattr(model, "activity_gated_wd_step_"):
                            model.activity_gated_wd_step_(lr=2e-2, weight_decay=0.02)  # type: ignore[operator]
                        if hasattr(model, "enforce_nullspace_invariance_"):
                            model.enforce_nullspace_invariance_()  # type: ignore[operator]

                    if t_idx + 1 < num_tasks:
                        if hasattr(model, "consolidate_subspace"):
                            model.consolidate_subspace(xt)  # type: ignore[operator]
                        if ewc is not None:
                            ewc.consolidate(model, xt, yt)
                        if replay is not None:
                            replay.add(xt, yt)

                with torch.no_grad():
                    old_after = float((model(x0).argmax(-1) == y0).float().mean().item())
                    x_last, y_last = tasks[-1]["x"].to(device), tasks[-1]["y"].to(device)
                    new_acc = float((model(x_last).argmax(-1) == y_last).float().mean().item())
                parent_accs.append(p_acc)
                old_afters.append(old_after)
                forgettings.append(p_acc - old_after)
                new_accs.append(new_acc)
                if hasattr(model, "q1"):
                    ranks_q1.append(int(model.q1.shape[0]))

            out[reg][arm] = {
                "status": "COMPLETE" if parent_accs else "GATED_PARENT_COMPETENCE",
                "gated_seeds": gated_count,
                "parent_acc": _mean_std(parent_accs),
                "old_after": _mean_std(old_afters),
                "forgetting": _mean_std(forgettings),
                "new_acc": _mean_std(new_accs),
                "mean_rank_q1": round(sum(ranks_q1) / len(ranks_q1), 2) if ranks_q1 else None,
            }
        if mode == "full":
            print(f"[NB2][DSR] {reg}: dsr_v2 old={out[reg]['dsr_v2']['old_after']['mean']:.3f} new={out[reg]['dsr_v2']['new_acc']['mean']:.3f} | lr16 old={out[reg]['low_rank_dsr_16']['old_after']['mean']:.3f} new={out[reg]['low_rank_dsr_16']['new_acc']['mean']:.3f}", flush=True)
    return out


def run_metacognition_and_stopping_suite(mode: str, device: torch.device) -> Dict[str, Any]:
    """Compare N04 VerifierResidualStoppingController vs PureInternal (CE-14) across noise regimes & bisection."""
    verifier = PartialStructuralVerifier(range(8))
    seeds = (7,) if mode == "quick" else (7, 19, 41, 73, 101)
    steps = 60 if mode == "quick" else 600
    regimes = ("clean",) if mode == "quick" else ("clean", "noisy_logits", "ce18_adversarial")

    regime_out: Dict[str, Any] = {}
    for reg in regimes:
        ver_accs, int_accs = [], []
        for s in seeds:
            rng = random.Random(s * 97 + 3)
            torch.manual_seed(s)
            feats_ver, feats_int, labels = [], [], []
            n_total = 180 if mode == "quick" else 540
            for idx in range(n_total):
                kind = idx % 3
                logits = torch.zeros(8, device=device)
                if kind == 0:
                    true_s = idx % 8
                    logits[true_s] = 4.5 if reg != "noisy_logits" else rng.uniform(1.5, 4.5)
                    feasible, conflict, lbl = [true_s], False, ACTION_ANSWER
                elif kind == 1:
                    s_a, s_b = idx % 8, (idx + 3) % 8
                    logits[s_b] = 4.5  # Deceptively high confidence (SWAP)
                    feasible, conflict, lbl = [s_a, s_b], False, ACTION_QUERY
                else:
                    logits[idx % 8] = 4.5
                    feasible, conflict, lbl = [], True, ACTION_ABSTAIN

                amb = 0.0 if reg == "ce18_adversarial" else (0.5 if len(feasible) > 1 else 0.0)
                f8 = verifier.verifier_features(logits, feasible, conflict=conflict, gauge_ambiguity=amb)
                f4 = f8[[5, 6, 7, 4]]
                feats_ver.append(f8)
                feats_int.append(f4)
                labels.append(lbl)

            X_v = torch.stack(feats_ver)
            X_i = torch.stack(feats_int)
            Y = torch.tensor(labels, dtype=torch.long, device=device)
            split = (2 * n_total) // 3

            ctrl_ver = VerifierResidualStoppingController(32).to(device)
            ctrl_int = PureInternalStoppingController(32).to(device)
            opt_v = torch.optim.Adam(ctrl_ver.parameters(), lr=1e-2)
            opt_i = torch.optim.Adam(ctrl_int.parameters(), lr=1e-2)
            for _ in range(steps):
                opt_v.zero_grad(set_to_none=True)
                F.cross_entropy(ctrl_ver(X_v[:split]), Y[:split]).backward()
                opt_v.step()
                opt_i.zero_grad(set_to_none=True)
                F.cross_entropy(ctrl_int(X_i[:split]), Y[:split]).backward()
                opt_i.step()

            with torch.no_grad():
                ver_accs.append(float((ctrl_ver(X_v[split:]).argmax(-1) == Y[split:]).float().mean().item()))
                int_accs.append(float((ctrl_int(X_i[split:]).argmax(-1) == Y[split:]).float().mean().item()))

        v_st, i_st = _mean_std(ver_accs), _mean_std(int_accs)
        regime_out[reg] = {
            "verifier_stopping": v_st,
            "pure_internal_stopping": i_st,
            "verifier_gain": round(v_st["mean"] - i_st["mean"], 4),
        }

    bisection = {
        f"L{L}": counterfactual_bisection_localize(list(range(L)), [0, 1] + [99] * (L - 2))
        for L in ((8,) if mode == "quick" else (8, 16, 32, 64))
    }
    masked = counterfactual_bisection_localize([0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 9, 9, 9, 9, 9, 7])
    return {"regimes": regime_out, "ce19_bisection": bisection, "ce19_erasure_masked": masked}


def run_pair_and_triple_synergies(mode: str, device: torch.device) -> Dict[str, Any]:
    """Evaluate Arch x Optimizer AND 2^3 CDCE factorial (use_cosine x polar_fiber x non_diluted_router)."""
    from ..architectures.models import NeonCDCEModel, build_architecture

    eval_fams = sample_execution_dataset(
        "dev",
        families=("automata", "pointer_graph"),
        depths=(3,) if mode == "quick" else (4, 8),
        worlds_per_cell=2 if mode == "quick" else 6,
        start_world_id=5_000_000,
    )
    ev_rows = [v for f in eval_fams for v in f["views"]]
    x_ev, y_ev, l_ev = collate_execution_batch(ev_rows, device)

    scale = "micro" if mode == "quick" else "S3"
    seeds = (7,) if mode == "quick" else (7, 19, 41)
    steps = 12 if mode == "quick" else 800
    bsz = 16 if mode == "quick" else 32

    arch_opt_matrix: Dict[str, Any] = {}
    for arch in ("baseline_rope", "qios_v2", "neon_cdce"):
        for opt_kind in ("adamw", "muon_v2", "certified_v2") if mode == "full" else ("adamw", "muon_v2"):
            accs = []
            for seed in seeds:
                rng = random.Random(seed * 701 + 5)
                torch.manual_seed(seed)
                m = build_architecture(arch, scale=scale).to(device)
                opt, _ = build_hexcore_optimizer(m, kind=opt_kind, lr=1.5e-3 if scale == "micro" else 6e-4, muon_lr=6e-3 if scale == "micro" else 2.5e-3)
                for _ in range(steps):
                    xb, yb, lb = stream_execution_batch("train", bsz, families=("automata", "pointer_graph"), depths=(1, 2), rng=rng, device=device)
                    opt.zero_grad(set_to_none=True)
                    out = m(xb, lengths=lb)
                    loss = F.cross_entropy(out["logits"], yb) + out["aux_loss"]
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step()
                with torch.no_grad():
                    accs.append(float((m(x_ev, lengths=l_ev)["logits"].argmax(-1) == y_ev).float().mean().item()))
            arch_opt_matrix[f"{arch}+{opt_kind}"] = _mean_std(accs)
            if mode == "full":
                print(f"[NB2][Pair] {arch}+{opt_kind}: eval_acc={arch_opt_matrix[f'{arch}+{opt_kind}']['mean']:.4f}", flush=True)

    # 2^3 CDCE factorial (cosine x polar_dim>0 x non_diluted_router) in full mode
    factorial_out: Dict[str, Any] = {}
    if mode == "full":
        for use_cos in (False, True):
            for use_polar in (False, True):
                for non_dil in (False, True):
                    tag = f"cos{int(use_cos)}_pol{int(use_polar)}_nd{int(non_dil)}"
                    accs = []
                    for seed in seeds:
                        rng = random.Random(seed * 887 + 13)
                        torch.manual_seed(seed)
                        m = NeonCDCEModel(scale="S3").to(device)
                        m.cdce.use_cosine_addressing = use_cos
                        if not use_polar:
                            m.cdce.disable_polar_fiber = True
                        if not non_dil:
                            m.router.disable_state = True  # collapses back to S_lang-only bypass control
                        opt, _ = build_hexcore_optimizer(m, kind="muon_v2", lr=6e-4, muon_lr=2.5e-3)
                        for _ in range(steps):
                            xb, yb, lb = stream_execution_batch("train", bsz, families=("automata", "pointer_graph"), depths=(1, 2), rng=rng, device=device)
                            opt.zero_grad(set_to_none=True)
                            out = m(xb, lengths=lb)
                            loss = F.cross_entropy(out["logits"], yb) + out["aux_loss"]
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                            opt.step()
                        with torch.no_grad():
                            accs.append(float((m(x_ev, lengths=l_ev)["logits"].argmax(-1) == y_ev).float().mean().item()))
                    factorial_out[tag] = _mean_std(accs)
                    print(f"[NB2][Factorial] {tag}: eval_acc={factorial_out[tag]['mean']:.4f}", flush=True)

    m0 = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    m1 = torch.tensor([[1.0, 1.0], [0.0, 0.0]])
    rec_raw, _ = sqfl_quotient_deconvolve({0: m0}, {(0, 1): m0 @ m1}, total_ops=2, project_delta_plus=False)
    rec_proj, _ = sqfl_quotient_deconvolve({0: m0}, {(0, 1): m0 @ m1}, total_ops=2, project_delta_plus=True)
    return {
        "arch_x_opt_eval_acc": arch_opt_matrix,
        "cdce_2x2x2_factorial": factorial_out,
        "sqfl_raw_err": float((rec_raw[1] - m1).abs().max().item()),
        "sqfl_deltaplus_err": float((project_col_delta_plus(rec_proj[1]) - m1).abs().max().item()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="NB2 Interaction, Retention & Metacognition Suite")
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument("--out", type=Path, default=Path("research/neon_hexcore_program/results/local_qualification"))
    args = parser.parse_args()

    device = torch.device("cuda" if (args.mode == "full" and torch.cuda.is_available()) else "cpu")
    if args.mode == "full" and device.type != "cuda":
        raise RuntimeError("NB2 full mode requires GPU; pass --mode quick on CPU.")

    t0 = time.monotonic()
    print(f"[NB2] Running mode={args.mode} on device={device}", flush=True)
    report = {
        "schema": "neon-gen-c-nb2-v2",
        "mode": args.mode,
        "device": str(device),
        "continual_retention": run_continual_retention_suite(args.mode, device),
        "metacognition_stopping": run_metacognition_and_stopping_suite(args.mode, device),
        "pair_and_triple_synergies": run_pair_and_triple_synergies(args.mode, device),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    out_file = write_atomic_json_safe(args.out / f"nb2_{args.mode}.json", report)
    print(f"[NB2] Finished in {report['elapsed_s']}s -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
