"""Standalone interactive closed-loop demo for `CausalBeliefWorldModel` in `JanusWorldV2`.

Displays ONLY genuine measured internal state (zero fabricated explanations):
  observation, posterior belief `b_t`, per-action epistemic EIG, selected action,
  actual reward & outcome, prediction error, and belief delta.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from janus_nova_three.world_v2 import ACTION_NAMES_V2, JanusWorldV2, WorldConfigV2
from janus_nova_three.world_model_v2 import CausalBeliefWorldModel, EIGBeliefPlanner


def run_demo_episode(ckpt_path: Path, family: str = "unseen_combo_v2", seed: int = 105999, feasible: bool = True) -> dict:
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    wm = CausalBeliefWorldModel(n_hyp=int(ck["n_hyp"]), d_latent=int(ck["d_latent"])).eval()
    wm.load_state_dict(ck["state_dict"], strict=True)
    planner = EIGBeliefPlanner(wm, horizon=4, n_candidates=128, lambda_eig=0.15)
    env = JanusWorldV2(WorldConfigV2(family=family, horizon=12, force_feasible=feasible), seed=seed)
    obs = env.reset(seed)
    b_logits = torch.zeros(wm.n_hyp)
    trace = []
    tot_r = 0.0
    for step in range(12):
        bp = torch.softmax(b_logits, dim=0)
        eig, _ = wm.score_epistemic_eig(obs, bp)
        plan = planner.plan_action(obs, bp, seed=seed + step)
        act = plan["action"]
        with torch.inference_mode():
            preds, _ = wm.predict_all(torch.tensor(obs).unsqueeze(0), torch.tensor([act]))
            pred_obs = (bp.view(1, -1, 1) * preds).sum(dim=1)[0].numpy()
        next_obs, rew, done, info = env.step(act)
        pred_err = float(np.mean((pred_obs[:12] - next_obs[:12]) ** 2))
        b_next_logits = wm.update_belief(b_logits, obs, act, next_obs)
        bp_next = torch.softmax(b_next_logits, dim=0)
        trace.append({
            "step": step,
            "belief_before": [round(float(x), 3) for x in bp.tolist()],
            "action": ACTION_NAMES_V2[act],
            "pred_return": plan["predicted_return"],
            "pred_eig": plan["predicted_eig"],
            "action_eig_max": round(float(max(eig)), 4),
            "reward": round(float(rew), 4),
            "pred_obs_mse_det": round(pred_err, 5),
            "belief_delta_l1": round(float((bp_next - bp).abs().sum().item()), 4),
            "done": bool(done),
            "reached_goal": bool(info.get("reached_goal", False)),
            "correct_infeasible": bool(info.get("correct_infeasible", False)),
        })
        obs = next_obs
        b_logits = b_next_logits
        tot_r += rew
        if done:
            break
    return {"family": family, "feasible": feasible, "total_return": round(tot_r, 4), "steps": len(trace), "trace": trace}


def main() -> None:
    ap = argparse.ArgumentParser(description="Interactive closed-loop JanusWorldV2 belief-WM demo")
    ap.add_argument("--ckpt", type=Path, default=REPO_ROOT.parent / "JanusNova3-Work" / "causal_belief_wm_v2.pt")
    ap.add_argument("--family", default="unseen_combo_v2")
    ap.add_argument("--seed", type=int, default=105999)
    ap.add_argument("--impossible", action="store_true")
    args = ap.parse_args()
    print(json.dumps(run_demo_episode(args.ckpt, args.family, args.seed, not args.impossible), indent=2))


if __name__ == "__main__":
    main()
