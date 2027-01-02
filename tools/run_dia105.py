"""DIA-105 Runner: Repaired `JanusWorld v2`, Causal Belief World Model, EIG Planner,
Fair Matched-Exposure Continual Transfer & Genuine Early-Exit Adaptive Compute.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from janus_nova_three.adaptive_transfer import make_continual_rule_batch, make_mixed_hop_batch
from janus_nova_three.world_v2 import (
    JanusWorldV2,
    N_ACTIONS_V2,
    WorldConfigV2,
    collect_v2_transitions,
    public_obs_script_action,
    verify_no_reward_loops,
)
from janus_nova_three.world_model_v2 import (
    CausalBeliefWorldModel,
    EIGBeliefPlanner,
    EarlyExitAdaptiveWorkspace,
    SharedHeadContinualNet,
)

EXTERNAL_DIR = REPO_ROOT.parent / "JanusNova3-Work"


def _gpu_temp_c() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], text=True
        ).strip().splitlines()[0]
        return float(out)
    except Exception:
        return None


def _train_belief_wm(dev: torch.device) -> tuple[CausalBeliefWorldModel, dict[str, Any]]:
    torch.manual_seed(105)
    # Train on keys_doors_v2 + causal_switches_v2 + noisy_distractor_v2 (NOT unseen_combo_v2!)
    data_parts = [
        collect_v2_transitions(WorldConfigV2(family="keys_doors_v2", horizon=12), n_episodes=160, seed=1051),
        collect_v2_transitions(WorldConfigV2(family="causal_switches_v2", horizon=12, confounder_flip_prob=0.9, causal_sign=1), n_episodes=200, seed=1052),
        collect_v2_transitions(WorldConfigV2(family="causal_switches_v2", horizon=12, confounder_flip_prob=0.1, causal_sign=-1), n_episodes=200, seed=1053),
        collect_v2_transitions(WorldConfigV2(family="noisy_distractor_v2", horizon=12), n_episodes=120, seed=1054),
    ]
    obs = torch.tensor(np.concatenate([d["obs"] for d in data_parts]), device=dev)
    act = torch.tensor(np.concatenate([d["action"] for d in data_parts]), device=dev)
    nxt = torch.tensor(np.concatenate([d["next_obs"] for d in data_parts]), device=dev)
    rew = torch.tensor(np.concatenate([d["reward"] for d in data_parts]), device=dev)
    fea = torch.tensor(np.concatenate([d["feasible"] for d in data_parts]), device=dev)

    wm = CausalBeliefWorldModel(n_hyp=4, d_latent=64).to(dev)
    opt = torch.optim.AdamW(wm.parameters(), lr=3e-3, weight_decay=1e-4)
    t0 = time.perf_counter()
    n = obs.shape[0]
    for st in range(360):
        idx = torch.randint(0, n, (128,), device=dev)
        out = wm.forward_loss(obs[idx], act[idx], nxt[idx], rew[idx], fea[idx])
        opt.zero_grad(set_to_none=True)
        out["total"].backward()
        opt.step()
    info = {
        "n_transitions": int(n),
        "train_s": round(time.perf_counter() - t0, 2),
        "final_dyn_loss": round(float(out["dyn_loss"].item()), 5),
        "final_feas_loss": round(float(out["feas_loss"].item()), 5),
        "final_hyp_disagreement": round(float(out["hyp_disagreement"].item()), 6),
    }
    return wm, info


def _eval_world_policies(wm: CausalBeliefWorldModel, dev: torch.device) -> dict[str, Any]:
    results: dict[str, Any] = {}
    planner_std = EIGBeliefPlanner(wm, horizon=4, n_candidates=128, lambda_eig=0.0, risk_beta=0.05)
    planner_eig = EIGBeliefPlanner(wm, horizon=4, n_candidates=128, lambda_eig=0.20, risk_beta=0.0)
    planner_adap = EIGBeliefPlanner(wm, horizon=5, n_candidates=128, lambda_eig=0.15, adaptive_stop_unc=0.08)

    configs = {
        "keys_doors_v2": WorldConfigV2(family="keys_doors_v2", horizon=12),
        "unseen_combo_feasible": WorldConfigV2(family="unseen_combo_v2", horizon=12, confounder_flip_prob=0.1, causal_sign=1, force_feasible=True),
        "unseen_combo_impossible": WorldConfigV2(family="unseen_combo_v2", horizon=12, confounder_flip_prob=0.1, causal_sign=1, force_feasible=False),
        "noisy_distractor_v2": WorldConfigV2(family="noisy_distractor_v2", horizon=12),
    }

    for cname, cfg in configs.items():
        per_pol: dict[str, Any] = {}
        for pol in ("random", "repeat_open_exploit", "public_obs_script", "wm_mpc_h4", "wm_eig_h4", "wm_adaptive_h5"):
            rets, goals, inf_ok, horizons = [], 0, 0, []
            n_ep = 24
            for ep in range(n_ep):
                rng = random.Random(105900 + ep)
                env = JanusWorldV2(cfg, seed=105900 + ep)
                o = env.reset(105900 + ep)
                b_logits = torch.zeros(wm.n_hyp, device=dev)
                tot_r = 0.0
                for step_i in range(cfg.horizon):
                    bp = torch.softmax(b_logits, dim=0)
                    if pol == "random":
                        a = rng.randrange(N_ACTIONS_V2)
                    elif pol == "repeat_open_exploit":
                        a = 3  # OPEN_DOOR repeatedly
                    elif pol == "public_obs_script":
                        a = public_obs_script_action(o, cfg.family)
                    elif pol == "wm_mpc_h4":
                        pr = planner_std.plan_action(o, bp, seed=ep * 100 + step_i)
                        a = pr["action"]
                        horizons.append(pr["horizon_executed"])
                    elif pol == "wm_eig_h4":
                        pr = planner_eig.plan_action(o, bp, seed=ep * 100 + step_i)
                        a = pr["action"]
                        horizons.append(pr["horizon_executed"])
                    else:
                        pr = planner_adap.plan_action(o, bp, seed=ep * 100 + step_i)
                        a = pr["action"]
                        horizons.append(pr["horizon_executed"])
                    o_next, r, d, info = env.step(a)
                    tot_r += r
                    if pol.startswith("wm_"):
                        b_logits = wm.update_belief(b_logits, o, a, o_next)
                    o = o_next
                    if d:
                        goals += int(info.get("reached_goal", False))
                        inf_ok += int(info.get("correct_infeasible", False))
                        break
                rets.append(tot_r)
            per_pol[pol] = {
                "mean_return": round(float(np.mean(rets)), 4),
                "goal_rate": round(goals / n_ep, 4),
                "infeasible_correct_rate": round(inf_ok / n_ep, 4),
                "mean_horizon": round(float(np.mean(horizons)), 2) if horizons else 0.0,
            }
        results[cname] = per_pol
    return results


def _run_fair_continual_transfer(dev: torch.device) -> dict[str, Any]:
    """Task-ID-FREE, shared-head, EXACT matched-exposure continual transfer (`World A -> B -> C -> D`)."""
    out: dict[str, Any] = {}
    eval_sets = {t: make_continual_rule_batch(t, 256, seed=7000 + t, device=dev) for t in range(4)}

    def _acc(m: nn.Module, t_id: int) -> float:
        m.eval()
        with torch.inference_mode():
            x, y = eval_sets[t_id]
            return float((m(x).argmax(-1) == y).float().mean().item())

    total_budget = 640  # Exact matched gradient examples-batches per arm!
    for method in ("from_scratch", "naive_finetune", "joint_oracle", "matched_episodic_replay", "ewc_regularized"):
        seeds_res = []
        for sd in (7, 19, 31):
            torch.manual_seed(sd)
            m = SharedHeadContinualNet(16, 64, 4).to(dev)
            opt = torch.optim.AdamW(m.parameters(), lr=4e-3)
            # Save Fisher snapshot for EWC after each stage
            ewc_anchors: list[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]] = []
            replay_buf: list[tuple[torch.Tensor, torch.Tensor]] = []
            stage_steps = total_budget // 4  # 160 steps per stage A, B, C, D

            if method == "joint_oracle":
                for st in range(total_budget):
                    t_id = st % 4
                    x, y = make_continual_rule_batch(t_id, 32, seed=sd * 10000 + st, device=dev)
                    opt.zero_grad(set_to_none=True)
                    F.cross_entropy(m(x), y).backward()
                    opt.step()
            else:
                for t_id in range(4):
                    if method == "from_scratch" and t_id == 3:
                        # Re-init cleanly only to measure D-only scratch baseline (labelled separately!)
                        torch.manual_seed(sd + 999)
                        m = SharedHeadContinualNet(16, 64, 4).to(dev)
                        opt = torch.optim.AdamW(m.parameters(), lr=4e-3)
                    for st in range(stage_steps):
                        cur_x, cur_y = make_continual_rule_batch(t_id, 32, seed=sd * 10000 + t_id * 500 + st, device=dev)
                        if method == "matched_episodic_replay" and replay_buf:
                            # Matched EXACT batch size 32 (half current task, half replay — zero extra exposure!)
                            rx, ry = replay_buf[st % len(replay_buf)]
                            x = torch.cat([cur_x[:16], rx[:16]], dim=0)
                            y = torch.cat([cur_y[:16], ry[:16]], dim=0)
                        else:
                            x, y = cur_x, cur_y
                        loss = F.cross_entropy(m(x), y)
                        if method == "ewc_regularized" and ewc_anchors:
                            ewc_pen = torch.zeros((), device=dev)
                            for p_star, fisher in ewc_anchors:
                                for nm, p in m.named_parameters():
                                    ewc_pen = ewc_pen + (fisher[nm] * (p - p_star[nm]).pow(2)).sum()
                            loss = loss + 40.0 * ewc_pen
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                        if st % 20 == 0 and t_id < 3:
                            replay_buf.append((cur_x.detach(), cur_y.detach()))
                    if method == "ewc_regularized" and t_id < 3:
                        fx, fy = make_continual_rule_batch(t_id, 128, seed=sd * 500 + t_id, device=dev)
                        m.zero_grad(set_to_none=True)
                        F.cross_entropy(m(fx), fy).backward()
                        p_star = {nm: p.detach().clone() for nm, p in m.named_parameters()}
                        fisher = {nm: (p.grad.detach().pow(2) if p.grad is not None else torch.zeros_like(p)) for nm, p in m.named_parameters()}
                        ewc_anchors.append((p_star, fisher))

            accs = [_acc(m, t) for t in range(4)]
            seeds_res.append({"seed": sd, "acc_ABC_mean": round(float(np.mean(accs[:3])), 4), "acc_D": round(accs[3], 4), "per_task": [round(a, 4) for a in accs]})
        out[method] = {
            "ABC_retention_mean": round(float(np.mean([r["acc_ABC_mean"] for r in seeds_res])), 4),
            "D_final_mean": round(float(np.mean([r["acc_D"] for r in seeds_res])), 4),
            "seeds": seeds_res,
        }
    return out


def _run_early_exit_bench(dev: torch.device) -> dict[str, Any]:
    """Measure genuine per-sample early-exit ops & latency on mixed 1-hop vs 3-hop task."""
    torch.manual_seed(105)
    in_dim = 8 * 12 + 8
    ws = EarlyExitAdaptiveWorkspace(in_dim=in_dim, d_model=64, n_classes=4, max_steps=4).to(dev)
    opt = torch.optim.AdamW(ws.parameters(), lr=3e-3)
    for st in range(280):
        x, y, hops = make_mixed_hop_batch(64, seed=10500 + st, device=dev)
        logits, exp_s, _ = ws.forward_train(x)
        # Small compute penalty encourages early halt on easy 1-hop inputs!
        loss = F.cross_entropy(logits, y) + 0.04 * exp_s.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    ws.eval()
    xe, ye, he = make_mixed_hop_batch(256, seed=99999, device=dev)
    full = ws.forward_early_exit(xe, halt_thresh=1.01)  # force all 4 steps
    ee = ws.forward_early_exit(xe, halt_thresh=0.55)
    easy = he == 1
    hard = he == 3
    return {
        "full_acc": round(float((full["logits"].argmax(-1) == ye).float().mean().item()), 4),
        "full_cell_ops": int(full["total_cell_ops"]),
        "full_latency_ms": full["latency_ms"],
        "early_exit_acc": round(float((ee["logits"].argmax(-1) == ye).float().mean().item()), 4),
        "early_exit_cell_ops": int(ee["total_cell_ops"]),
        "early_exit_latency_ms": ee["latency_ms"],
        "ops_saved_pct": round((1.0 - ee["total_cell_ops"] / max(1, full["total_cell_ops"])) * 100.0, 1),
        "easy_mean_steps": round(float(ee["steps_exec"][easy].float().mean().item()), 3),
        "hard_mean_steps": round(float(ee["steps_exec"][hard].float().mean().item()), 3),
    }


def main() -> None:
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0 = _gpu_temp_c()
    if t0 is not None and t0 > 82.0:
        raise RuntimeError(f"GPU too hot: {t0}C")

    res: dict[str, Any] = {
        "schema": "dia105-janusworld-v2-belief-wm-v1",
        "device": str(dev),
        "gpu_temp_start_c": t0,
    }
    res["reward_loop_checks"] = {
        fam: verify_no_reward_loops(WorldConfigV2(family=fam, horizon=12, test_noise_prob=0.0))
        for fam in ("keys_doors_v2", "causal_switches_v2", "unseen_combo_v2", "resource_delayed_v2", "noisy_distractor_v2")
    }
    wm, wm_info = _train_belief_wm(dev)
    res["world_model_training"] = wm_info
    res["world_policy_eval"] = _eval_world_policies(wm, dev)
    res["fair_continual_transfer"] = _run_fair_continual_transfer(dev)
    res["early_exit_compute"] = _run_early_exit_bench(dev)

    # Save trained CausalBeliefWorldModel outside Git for interactive demo!
    EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
    ck_p = EXTERNAL_DIR / "causal_belief_wm_v2.pt"
    torch.save({"n_hyp": wm.n_hyp, "d_latent": wm.d_latent, "state_dict": wm.cpu().state_dict()}, str(ck_p))
    res["wm_checkpoint"] = str(ck_p)
    res["gpu_temp_end_c"] = _gpu_temp_c()

    out_p = REPO_ROOT / "Experiment Result" / "Gauntlet" / "DIA105" / "summary.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print("WM:", wm_info)
    print("UNSEEN_COMBO_FEASIBLE:", res["world_policy_eval"]["unseen_combo_feasible"])
    print("UNSEEN_COMBO_IMPOSSIBLE:", res["world_policy_eval"]["unseen_combo_impossible"])
    print("TRANSFER:", {k: (v["ABC_retention_mean"], v["D_final_mean"]) for k, v in res["fair_continual_transfer"].items()})
    print("EARLY_EXIT:", res["early_exit_compute"])
    print("SAVED:", out_p)


if __name__ == "__main__":
    main()
