"""DIA-93 Experiment Runner: DeltaObjectMemory, Causal Confounder World Model, Uncertainty & Latent MPC.

Runs all 4 controlled experiments on RTX 4050:
  1. Memory Benchmark (Research 06): `delta` vs `scalar_kv` (Nova 2) vs `gru` vs `attn` vs `sham`
     across long-range `overwrite` (`T=48, 96`) and explicit `delete` (`T=48`).
  2. Causal Confounder Shift (Research 08 & 09): observational predictor vs probe-aware predictor
     when `confounder_flip_prob` shifts from `0.95` (train) to `0.05` (test) — plus balanced
     abstention utility (neither always-answer nor always-abstain can win!).
  3. Multi-Hypothesis World Model & Active Investigation (Research 07 & 10):
     `MultiHypothesisWorldModel` (`H=4`, DIA-91 cosine loss) vs `SingleHypothesis` (`H=1`) on
     `JanusWorld`, measuring dynamics error, active-probe error reduction (with compute accounted),
     and variance anti-collapse.
  4. Imagination Planning (Research 11): `LatentMPCPlanner` (zero simulator access!) vs
     `RandomPolicy`, `ReactiveGreedy`, and `TrueSimulatorOracle` on `keys_doors` and `unseen_combo`.
"""

from __future__ import annotations

import json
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

from janus_nova_three.memory import AssociativeMemoryHarness, make_memory_batch
from janus_nova_three.world import (
    N_ACTIONS,
    JanusWorld,
    WorldConfig,
    collect_world_transitions,
    make_causal_intervention_dataset,
)
from janus_nova_three.world_model import (
    LatentMPCPlanner,
    MultiHypothesisWorldModel,
    balanced_abstain_utility,
    compute_ece_brier,
)


def _gpu_temp_c() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
            text=True,
        ).strip().splitlines()[0]
        return float(out)
    except Exception:
        return None


def _run_memory_benchmark(dev: torch.device) -> dict[str, Any]:
    results: dict[str, Any] = {}
    tasks = [
        ("overwrite_T48", "overwrite", 48, 220),
        ("overwrite_T96", "overwrite", 96, 260),
        ("delete_T48", "delete", 48, 220),
    ]
    for kind in ("delta", "scalar_kv", "gru", "attn", "sham"):
        entry: dict[str, Any] = {}
        for tname, mode, sl, steps in tasks:
            torch.manual_seed(9301)
            m = AssociativeMemoryHarness(kind, n_keys=16, n_vals=4, d_model=64).to(dev)
            opt = torch.optim.AdamW(m.parameters(), lr=4e-3, weight_decay=1e-4)
            t0 = time.perf_counter()
            for st in range(steps):
                x, y = make_memory_batch(64, seq_len=sl, mode=mode, seed=1000 + st, device=dev)
                loss = F.cross_entropy(m(x), y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            # Cold held-out evaluation (disjoint seeds)
            m.eval()
            with torch.inference_mode():
                hits, total = 0, 0
                for ev_i in range(8):
                    xe, ye = make_memory_batch(64, seq_len=sl, mode=mode, seed=90000 + ev_i, device=dev)
                    hits += int((m(xe).argmax(dim=-1) == ye).sum().item())
                    total += int(ye.numel())
            entry[tname] = {"acc": round(hits / total, 4), "train_s": round(time.perf_counter() - t0, 2)}
        results[kind] = entry
        print(
            f"MEM {kind:10s} | ov48={entry['overwrite_T48']['acc']*100:5.1f}% | "
            f"ov96={entry['overwrite_T96']['acc']*100:5.1f}% | del48={entry['delete_T48']['acc']*100:5.1f}%",
            flush=True,
        )
    return results


def _run_causal_and_uncertainty(dev: torch.device) -> dict[str, Any]:
    """Compare obs-only vs probe-aware predictor under confounder inversion (0.95 -> 0.05)."""
    tr = make_causal_intervention_dataset(2000, seed=9311, confounder_flip_prob=0.95, causal_sign=1)
    te_id = make_causal_intervention_dataset(800, seed=9312, confounder_flip_prob=0.95, causal_sign=1)
    te_shift = make_causal_intervention_dataset(800, seed=9313, confounder_flip_prob=0.05, causal_sign=1)

    def _fit_and_eval(drop_probe_feat: bool) -> dict[str, Any]:
        torch.manual_seed(9314)
        x_tr = torch.tensor(tr["obs"], device=dev)
        y_tr = torch.tensor(tr["outcome"], device=dev)
        if drop_probe_feat:
            x_tr = x_tr[:, :1]  # spurious_marker only (shortcut baseline!)
        net = nn.Sequential(nn.Linear(x_tr.shape[1], 32), nn.SiLU(), nn.Linear(32, 2)).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
        for _ in range(250):
            loss = F.cross_entropy(net(x_tr), y_tr)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        out = {}
        for split_name, ds in (("in_dist", te_id), ("confounder_shift", te_shift)):
            xs = torch.tensor(ds["obs"][:, :1] if drop_probe_feat else ds["obs"], device=dev)
            ys = ds["outcome"]
            ident = ds["identifiable"]
            with torch.inference_mode():
                probs = F.softmax(net(xs), dim=-1).cpu().numpy()
            preds = probs.argmax(axis=-1)
            confs = probs.max(axis=-1)
            corr = (preds == ys).astype(np.float64)
            cal = compute_ece_brier(confs, corr)
            ab = balanced_abstain_utility(preds, ys, confs, thresh=0.75)
            out[split_name] = {
                "overall_acc": round(float(corr.mean()), 4),
                "probed_acc": round(float(corr[ident == 1].mean()), 4),
                "unprobed_acc": round(float(corr[ident == 0].mean()), 4),
                **cal,
                **ab,
            }
        return out

    obs_only = _fit_and_eval(drop_probe_feat=True)
    probe_aware = _fit_and_eval(drop_probe_feat=False)
    # Baselines for balanced utility check
    n = len(te_shift["outcome"])
    always_abstain_u = 0.0
    always_answer_probe_u = balanced_abstain_utility(
        np.ones(n), te_shift["outcome"], np.ones(n), thresh=0.5
    )["utility"]
    print(
        f"CAUSAL shift | obs_only={obs_only['confounder_shift']['overall_acc']*100:5.1f}% "
        f"(u={obs_only['confounder_shift']['utility']:+.3f}) | "
        f"probe_aware={probe_aware['confounder_shift']['overall_acc']*100:5.1f}% "
        f"(probed={probe_aware['confounder_shift']['probed_acc']*100:5.1f}%, u={probe_aware['confounder_shift']['utility']:+.3f})",
        flush=True,
    )
    return {
        "obs_only_shortcut": obs_only,
        "probe_aware_model": probe_aware,
        "always_abstain_utility": always_abstain_u,
        "always_answer_constant_utility": always_answer_probe_u,
    }


def _eval_planner(
    cfg: WorldConfig,
    planner_kind: str,
    wm: MultiHypothesisWorldModel | None,
    dev: torch.device,
    n_episodes: int = 32,
) -> dict[str, Any]:
    total_rew = 0.0
    goals = 0
    total_ops = 0
    mpc = LatentMPCPlanner(wm, horizon=4, n_candidates=48, risk_beta=0.05) if wm is not None else None
    for ep in range(n_episodes):
        env = JanusWorld(cfg, seed=94000 + ep)
        obs = env.reset(seed=94000 + ep)
        belief = torch.zeros(wm.n_hyp, device=dev) if wm is not None else None
        ep_rew = 0.0
        for st in range(cfg.horizon):
            if planner_kind == "random":
                act = (ep * 31 + st * 7) % N_ACTIONS
            elif planner_kind == "oracle":
                # True optimal policy with privileged state knowledge (upper-bound ceiling ONLY!)
                if cfg.family == "unseen_combo":
                    eff_good = (env.hidden_rule == 0 and cfg.causal_sign > 0) or (env.hidden_rule == 1 and cfg.causal_sign < 0)
                    if env.pos == 0:
                        act = 1
                    elif env.pos == 1 and not env.has_key:
                        act = 2
                    elif env.has_key and not env.door_open:
                        act = 3
                    elif not env.switch_active and eff_good:
                        act = 4
                    elif env.pos < 3:
                        act = 1
                    else:
                        act = 0
                else:
                    if env.pos == 0:
                        act = 1
                    elif env.pos == 1 and not env.has_key:
                        act = 2
                    elif env.has_key and not env.door_open:
                        act = 3
                    else:
                        act = 1
            elif planner_kind == "reactive_greedy":
                # Simple non-planning heuristic using public obs only
                if obs[0] < 0.30:
                    act = 1
                elif obs[0] < 0.50 and obs[4] < 0.5:
                    act = 2
                elif obs[4] > 0.5 and obs[5] < 0.5:
                    act = 3
                else:
                    act = 1
            elif planner_kind in ("latent_mpc", "active_mpc"):
                assert mpc is not None and belief is not None and wm is not None
                bp = belief.exp()
                if planner_kind == "active_mpc" and st == 0 and obs[9] < 0.5:
                    # Score active probe EIG vs MPC
                    eigs, ops = wm.score_probe_eig(torch.tensor(obs, dtype=torch.float32, device=dev), bp)
                    total_ops += ops
                    # Probe if disagreement is high enough to justify probe_cost
                    if max(eigs) > 0.01:
                        act = 5
                    else:
                        plan = mpc.plan_action(obs, bp, seed=ep * 100 + st, device=dev)
                        act = plan["action"]
                        total_ops += plan["rollouts"]
                else:
                    plan = mpc.plan_action(obs, bp, seed=ep * 100 + st, device=dev)
                    act = plan["action"]
                    total_ops += plan["rollouts"]
            else:
                raise ValueError(planner_kind)

            nxt, rew, done, info = env.step(act)
            ep_rew += rew
            if wm is not None and belief is not None:
                belief = wm.update_belief(
                    belief,
                    torch.tensor(obs, dtype=torch.float32, device=dev),
                    act,
                    torch.tensor(nxt, dtype=torch.float32, device=dev),
                )
            obs = nxt
            if done:
                if info.get("reached_goal"):
                    goals += 1
                break
        total_rew += ep_rew
    return {
        "mean_return": round(total_rew / n_episodes, 4),
        "goal_rate": round(goals / n_episodes, 4),
        "mean_compute_ops": round(total_ops / n_episodes, 1),
    }


def _run_world_model_and_planning(dev: torch.device) -> dict[str, Any]:
    cfg_train = WorldConfig(family="keys_doors", horizon=10, hidden_confounder_prob=0.1, delay_steps=0)
    cfg_combo = WorldConfig(family="unseen_combo", horizon=12, hidden_confounder_prob=0.8, delay_steps=0)
    ds = collect_world_transitions(cfg_train, n_episodes=160, seed=9331)
    # Also include a small mix of switch/probe experience (causal_confound) without unseen_combo!
    ds_c = collect_world_transitions(
        WorldConfig(family="causal_confound", horizon=8, hidden_confounder_prob=0.5), n_episodes=80, seed=9332
    )
    obs_t = torch.tensor(np.concatenate([ds["obs"], ds_c["obs"]]), device=dev)
    act_t = torch.tensor(np.concatenate([ds["action"], ds_c["action"]]), device=dev)
    nxt_t = torch.tensor(np.concatenate([ds["next_obs"], ds_c["next_obs"]]), device=dev)
    rew_t = torch.tensor(np.concatenate([ds["reward"], ds_c["reward"]]), device=dev)

    wm_out: dict[str, Any] = {}
    trained_wms: dict[str, MultiHypothesisWorldModel] = {}
    for name, n_hyp in (("single_hyp_H1", 1), ("multi_hyp_H4", 4)):
        torch.manual_seed(9333)
        wm = MultiHypothesisWorldModel(d_latent=48, n_hyp=n_hyp).to(dev)
        opt = torch.optim.AdamW(wm.parameters(), lr=3e-3, weight_decay=1e-4)
        n = obs_t.shape[0]
        last_stats = {}
        for st in range(300):
            idx = torch.randint(0, n, (128,), device=dev)
            ls = wm.forward_loss(obs_t[idx], act_t[idx], nxt_t[idx], rew_t[idx])
            opt.zero_grad(set_to_none=True)
            ls["total"].backward()
            torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
            opt.step()
            if st == 299:
                last_stats = {k: round(float(v.item()), 5) for k, v in ls.items()}
        trained_wms[name] = wm.eval()
        wm_out[name] = last_stats
        print(f"WM {name:14s} | total={last_stats['total']:.4f} dyn_cos={last_stats['dyn_cos']:.4f} var={last_stats['var_loss']:.4f} dis={last_stats['hyp_disagreement']:.5f}", flush=True)

    # Compare planners on BOTH `keys_doors` and `unseen_combo`!
    planning: dict[str, Any] = {}
    for env_name, cfg in (("keys_doors", cfg_train), ("unseen_combo", cfg_combo)):
        p_res = {
            "random": _eval_planner(cfg, "random", None, dev),
            "reactive_greedy": _eval_planner(cfg, "reactive_greedy", None, dev),
            "latent_mpc_H1": _eval_planner(cfg, "latent_mpc", trained_wms["single_hyp_H1"], dev),
            "latent_mpc_H4": _eval_planner(cfg, "latent_mpc", trained_wms["multi_hyp_H4"], dev),
            "active_mpc_H4": _eval_planner(cfg, "active_mpc", trained_wms["multi_hyp_H4"], dev),
            "oracle_ceiling": _eval_planner(cfg, "oracle", None, dev),
        }
        planning[env_name] = p_res
        print(
            f"PLAN {env_name:12s} | rand={p_res['random']['mean_return']:+.2f} | "
            f"greedy={p_res['reactive_greedy']['mean_return']:+.2f} | "
            f"mpcH1={p_res['latent_mpc_H1']['mean_return']:+.2f} | "
            f"mpcH4={p_res['latent_mpc_H4']['mean_return']:+.2f} | "
            f"actMPC={p_res['active_mpc_H4']['mean_return']:+.2f} | "
            f"oracle={p_res['oracle_ceiling']['mean_return']:+.2f}",
            flush=True,
        )
    return {"world_models": wm_out, "planning": planning}


def main() -> None:
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0_temp = _gpu_temp_c()
    if t0_temp is not None and t0_temp > 82.0:
        raise RuntimeError(f"GPU too hot: {t0_temp}C")

    res = {
        "schema": "dia93-memory-world-model-v1",
        "device": str(dev),
        "gpu_temp_start_c": t0_temp,
        "memory_benchmark": _run_memory_benchmark(dev),
        "causal_and_uncertainty": _run_causal_and_uncertainty(dev),
        "world_model_and_planning": _run_world_model_and_planning(dev),
        "gpu_temp_end_c": _gpu_temp_c(),
    }
    out_p = REPO_ROOT / "Experiment Result" / "Gauntlet" / "DIA93" / "summary.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print("SAVED:", out_p)


if __name__ == "__main__":
    main()
