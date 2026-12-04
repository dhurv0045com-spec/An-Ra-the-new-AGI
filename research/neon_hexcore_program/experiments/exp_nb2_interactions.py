"""NB2 Experiment Suite: Dual/Triple Interactions, Competent-Parent Continual DSR, and Grounded Metacognition."""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..observatory import write_atomic_json_safe

from ..benchmarks.identifiable_worlds import build_continual_retention_tasks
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
    ACTION_ANSWER,
    ACTION_QUERY,
    ACTION_ABSTAIN,
    PartialStructuralVerifier,
    PureInternalStoppingController,
    VerifierResidualStoppingController,
    counterfactual_bisection_localize,
)


def run_continual_retention_suite(mode: str, device: torch.device) -> Dict[str, Any]:
    """Test MemorylessDSR-V2 & LowRankSubspaceDSR on >=95%-competent parents across 2 feature regimes."""
    regimes = ("orthogonal_low_rank", "correlated_high_rank")
    init_steps = 80 if mode == "quick" else 240
    adapt_steps = 60 if mode == "quick" else 180
    out: Dict[str, Any] = {}

    for reg in regimes:
        tasks = build_continual_retention_tasks(regime=reg, in_dim=32, num_tasks=2, classes_per_task=4, n_samples=192, seed=11)
        x0, y0 = tasks[0]["x"].to(device), tasks[0]["y"].to(device)
        x1, y1 = tasks[1]["x"].to(device), tasks[1]["y"].to(device)
        num_classes = tasks[0]["num_classes"]

        arms = ("dsr_v2", "low_rank_dsr", "finetune_wd", "ewc", "replay", "lora")
        out[reg] = {}

        for arm in arms:
            torch.manual_seed(7)
            if arm == "dsr_v2":
                model: nn.Module = MemorylessDSRLayerV2(32, 64, num_classes).to(device)
            elif arm == "low_rank_dsr":
                model = LowRankSubspaceDSR(32, 64, num_classes, max_rank=16).to(device)
            elif arm == "lora":
                model = LoRAAdapterHead(32, num_classes, rank=8).to(device)
            else:
                model = nn.Sequential(nn.Linear(32, 64), nn.LeakyReLU(0.1), nn.Linear(64, num_classes)).to(device)

            opt = torch.optim.AdamW(model.parameters(), lr=2e-2, weight_decay=0.05 if arm == "finetune_wd" else 0.0)
            for _ in range(init_steps):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(x0), y0)
                loss.backward()
                opt.step()

            with torch.no_grad():
                parent_acc = float((model(x0).argmax(-1) == y0).float().mean().item())

            if parent_acc < 0.85:
                out[reg][arm] = {"status": "GATED_PARENT_COMPETENCE", "parent_acc": round(parent_acc, 4)}
                continue

            # Consolidate / prepare adaptation
            ewc = EWCHelper(model, strength=40.0) if arm == "ewc" else None
            replay = ReplayBuffer(max_per_task=64) if arm == "replay" else None
            if hasattr(model, "consolidate_subspace"):
                stats_sub = model.consolidate_subspace(x0)  # type: ignore[operator]
                if arm == "dsr_v2" and stats_sub.get("nullity_q2", 1) < 16 and hasattr(model, "expand_and_register_"):
                    model.expand_and_register_(32, optimizer=opt)  # type: ignore[operator]
            if ewc is not None:
                ewc.consolidate(model, x0, y0)
            if replay is not None:
                replay.add(x0, y0)

            for _ in range(adapt_steps):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(x1), y1)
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

            with torch.no_grad():
                old_after = float((model(x0).argmax(-1) == y0).float().mean().item())
                new_acc = float((model(x1).argmax(-1) == y1).float().mean().item())
            out[reg][arm] = {
                "status": "COMPLETE",
                "parent_acc": round(parent_acc, 4),
                "old_after": round(old_after, 4),
                "forgetting": round(parent_acc - old_after, 4),
                "new_acc": round(new_acc, 4),
                "rank_q1": int(model.q1.shape[0]) if hasattr(model, "q1") else None,
            }
    return out


def run_metacognition_and_stopping_suite(mode: str, device: torch.device) -> Dict[str, Any]:
    """Compare N04 VerifierResidualStoppingController vs PureInternalStoppingController (CE-14) + CE-19 bisection."""
    verifier = PartialStructuralVerifier(range(8))
    # Construct epistemic stopping dataset mixing singleton, ambiguous high-conf (SWAP), and conflict cases
    feats_ver, feats_int, labels = [], [], []
    for idx in range(180):
        kind = idx % 3
        logits = torch.zeros(8, device=device)
        if kind == 0:  # Identifiable singleton matching top logit -> ANSWER
            true_s = idx % 8
            logits[true_s] = 4.5
            feasible = [true_s]
            conflict = False
            lbl = ACTION_ANSWER
        elif kind == 1:  # Ambiguous feasible set with deceptively sharp wrong logit (SWAP!) -> QUERY
            s_a, s_b = idx % 8, (idx + 3) % 8
            logits[s_b] = 4.5
            feasible = [s_a, s_b]
            conflict = False
            lbl = ACTION_QUERY
        else:  # Conflicting evidence -> ABSTAIN
            logits[idx % 8] = 4.5
            feasible = []
            conflict = True
            lbl = ACTION_ABSTAIN

        f8 = verifier.verifier_features(logits, feasible, conflict=conflict, gauge_ambiguity=0.5 if len(feasible) > 1 else 0.0)
        f4 = f8[[5, 6, 7, 4]]  # purely internal subset lacking feasibility/residual
        feats_ver.append(f8)
        feats_int.append(f4)
        labels.append(lbl)

    X_v = torch.stack(feats_ver)
    X_i = torch.stack(feats_int)
    Y = torch.tensor(labels, dtype=torch.long, device=device)
    split = 120

    torch.manual_seed(7)
    ctrl_ver = VerifierResidualStoppingController(32).to(device)
    ctrl_int = PureInternalStoppingController(32).to(device)
    opt_v = torch.optim.Adam(ctrl_ver.parameters(), lr=1e-2)
    opt_i = torch.optim.Adam(ctrl_int.parameters(), lr=1e-2)
    steps = 60 if mode == "quick" else 200
    for _ in range(steps):
        opt_v.zero_grad(set_to_none=True)
        F.cross_entropy(ctrl_ver(X_v[:split]), Y[:split]).backward()
        opt_v.step()
        opt_i.zero_grad(set_to_none=True)
        F.cross_entropy(ctrl_int(X_i[:split]), Y[:split]).backward()
        opt_i.step()

    with torch.no_grad():
        ver_acc = float((ctrl_ver(X_v[split:]).argmax(-1) == Y[split:]).float().mean().item())
        int_acc = float((ctrl_int(X_i[split:]).argmax(-1) == Y[split:]).float().mean().item())

    # CE-19 counterfactual bisection check (detected vs erasure-masked)
    b_det = counterfactual_bisection_localize([0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 9, 9, 9, 9, 9, 9])
    b_masked = counterfactual_bisection_localize([0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 9, 9, 9, 9, 9, 7])
    return {
        "verifier_stopping_test_acc": round(ver_acc, 4),
        "pure_internal_stopping_test_acc": round(int_acc, 4),
        "verifier_gain": round(ver_acc - int_acc, 4),
        "ce19_bisection_detected": b_det,
        "ce19_bisection_erasure_masked": b_masked,
    }


def run_pair_and_triple_synergies(mode: str, device: torch.device) -> Dict[str, Any]:
    """Evaluate representative Dual & Triple mechanism interaction synergies (A only, B only, A+B, synergy)."""
    from ..architectures.models import build_architecture
    from ..benchmarks.identifiable_worlds import collate_execution_batch, sample_execution_dataset

    train_fams = sample_execution_dataset("train", families=("automata",), depths=(1, 2), worlds_per_cell=2 if mode == "quick" else 8)
    eval_fams = sample_execution_dataset("dev", families=("automata",), depths=(3 if mode == "quick" else 6,), worlds_per_cell=2 if mode == "quick" else 6, start_world_id=5000)
    tr_rows = [v for f in train_fams for v in f["views"]]
    ev_rows = [v for f in eval_fams for v in f["views"]]
    x_tr, y_tr, l_tr = collate_execution_batch(tr_rows, device)
    x_ev, y_ev, l_ev = collate_execution_batch(ev_rows, device)

    steps = 12 if mode == "quick" else 80
    # Pair 1: Static Ops (qios_v2) vs Contextual Compiler (neon_cdce) & Optimizer (adamw vs muon_v2)
    matrix: Dict[str, float] = {}
    for arch in ("baseline_rope", "qios_v2", "neon_cdce"):
        for opt_kind in ("adamw", "muon_v2"):
            torch.manual_seed(7)
            m = build_architecture(arch, scale="micro").to(device)
            opt, _ = build_hexcore_optimizer(m, kind=opt_kind, lr=2e-3, muon_lr=8e-3)
            for _ in range(steps):
                opt.zero_grad(set_to_none=True)
                out = m(x_tr, lengths=l_tr)
                loss = F.cross_entropy(out["logits"], y_tr) + out["aux_loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            with torch.no_grad():
                acc = float((m(x_ev, lengths=l_ev)["logits"].argmax(-1) == y_ev).float().mean().item())
            matrix[f"{arch}+{opt_kind}"] = round(acc, 4)

    # SQFL + Delta+ projection pair check
    m0 = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    m1 = torch.tensor([[1.0, 1.0], [0.0, 0.0]])
    rec_raw, _ = sqfl_quotient_deconvolve({0: m0}, {(0, 1): m0 @ m1}, total_ops=2, project_delta_plus=False)
    rec_proj, _ = sqfl_quotient_deconvolve({0: m0}, {(0, 1): m0 @ m1}, total_ops=2, project_delta_plus=True)
    return {
        "arch_x_opt_eval_acc": matrix,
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
        "schema": "neon-gen-c-nb2-v1",
        "mode": args.mode,
        "device": str(device),
        "continual_retention": run_continual_retention_suite(args.mode, device),
        "metacognition_stopping": run_metacognition_and_stopping_suite(args.mode, device),
        "pair_and_triple_synergies": run_pair_and_triple_synergies(args.mode, device),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    out_file = write_atomic_json_safe(args.out / f"nb2_{args.mode}.json", report)
    print(f"[NB2] Finished in {report['elapsed_s']}s -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
