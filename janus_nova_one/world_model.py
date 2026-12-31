"""LatentWorldModel: online discrete Bellman VI planner + continuous Surprise-RLS (DIA-86)."""

from __future__ import annotations

from typing import Any

import numpy as np


class LatentWorldModel:
    """Combines:
      1. Discrete online empirical MDP + Bellman Value Iteration (`gamma=0.90`).
      2. Continuous online Recursive Least-Squares with epistemic surprise forgetting
         (`gamma` drops from `0.98 -> 0.68` when innovation error > `3 * median`).
    """

    def __init__(
        self,
        *,
        vi_gamma: float = 0.90,
        vi_iters: int = 40,
        rls_gamma_normal: float = 0.98,
        rls_gamma_surprise: float = 0.68,
        rls_surprise_ratio: float = 3.0,
    ) -> None:
        self.vi_gamma = float(vi_gamma)
        self.vi_iters = int(vi_iters)
        self.rls_gamma_normal = float(rls_gamma_normal)
        self.rls_gamma_surprise = float(rls_gamma_surprise)
        self.rls_surprise_ratio = float(rls_surprise_ratio)
        self.transition_counts: dict[str, float] = {}
        self.reward_sums: dict[str, float] = {}
        self.reward_counts: dict[str, int] = {}

    def observe_transition(self, state: int, action: int, next_state: int, reward: float) -> None:
        tk = f"{int(state)}|{int(action)}|{int(next_state)}"
        self.transition_counts[tk] = self.transition_counts.get(tk, 0.0) + 1.0
        self.reward_sums[tk] = self.reward_sums.get(tk, 0.0) + float(reward)
        self.reward_counts[tk] = self.reward_counts.get(tk, 0) + 1

    def plan_vi(
        self,
        *,
        n_states: int,
        n_actions: int,
        start_state: int,
        transitions: list[tuple[int, int, int, float]] | None = None,
        horizon: int = 12,
    ) -> dict[str, Any]:
        """Learn empirical transition & reward tables from observed transitions ONLY and run Bellman VI."""
        t_cnt = np.full((n_states, n_actions, n_states), 1e-3, dtype=np.float64)
        r_sum = np.zeros((n_states, n_actions, n_states), dtype=np.float64)
        r_cnt = np.zeros((n_states, n_actions, n_states), dtype=np.float64)

        if transitions is not None:
            for s, a, ns, r in transitions:
                if 0 <= s < n_states and 0 <= a < n_actions and 0 <= ns < n_states:
                    t_cnt[int(s), int(a), int(ns)] += 1.0
                    r_sum[int(s), int(a), int(ns)] += float(r)
                    r_cnt[int(s), int(a), int(ns)] += 1.0
        else:
            for tk, c in self.transition_counts.items():
                s, a, ns = (int(z) for z in tk.split("|"))
                if 0 <= s < n_states and 0 <= a < n_actions and 0 <= ns < n_states:
                    t_cnt[s, a, ns] += c
                    r_sum[s, a, ns] += self.reward_sums.get(tk, 0.0)
                    r_cnt[s, a, ns] += float(self.reward_counts.get(tk, 0))

        probs = t_cnt / t_cnt.sum(axis=2, keepdims=True)
        rewards = np.where(r_cnt > 0, r_sum / np.maximum(r_cnt, 1.0), 0.0)

        v = np.zeros(n_states, dtype=np.float64)
        q = np.zeros((n_states, n_actions), dtype=np.float64)
        for _ in range(self.vi_iters):
            q = np.sum(probs * (rewards + self.vi_gamma * v[None, None, :]), axis=2)
            v = q.max(axis=1)
        policy = np.argmax(q, axis=1).astype(int)

        # Roll out imagined trajectory under the learned model from start_state
        traj: list[dict[str, Any]] = []
        cur = int(start_state)
        for step in range(int(horizon)):
            act = int(policy[cur])
            ns = int(np.argmax(probs[cur, act]))
            exp_r = float(rewards[cur, act, ns])
            traj.append({"step": step, "state": cur, "action": act, "pred_next_state": ns, "pred_reward": round(exp_r, 4)})
            cur = ns
        return {
            "start_state": int(start_state),
            "best_action": int(policy[int(start_state)]),
            "start_value": round(float(v[int(start_state)]), 4),
            "policy": policy.tolist(),
            "values": [round(float(x), 4) for x in v],
            "imagined_trajectory": traj,
        }

    def fit_predict_surprise_rls(
        self,
        obs_seq: np.ndarray,
        act_seq: np.ndarray,
        *,
        eval_start: int = 0,
    ) -> dict[str, Any]:
        """Online Surprise-RLS predicting `obs[t+1]` from `[obs[t], act[t], 1]`."""
        o = np.asarray(obs_seq, dtype=np.float64)
        a = np.asarray(act_seq, dtype=np.float64)
        if o.ndim == 1:
            o = o[:, None]
        if a.ndim == 1:
            a = a[:, None]
        t_len, d_o = o.shape
        d_phi = d_o + a.shape[1] + 1
        w = np.zeros((d_phi, d_o), dtype=np.float64)
        p_mat = np.eye(d_phi, dtype=np.float64) * 10.0

        errs: list[float] = []
        preds = np.zeros((max(t_len - 1, 0), d_o), dtype=np.float64)
        surprises: list[int] = []

        for t in range(t_len - 1):
            phi = np.concatenate([o[t], a[t], [1.0]])
            pred = phi @ w
            preds[t] = pred
            err_vec = o[t + 1] - pred
            err = float(np.linalg.norm(err_vec))

            if len(errs) >= 6:
                med = max(float(np.median(errs[-16:])), 1e-4)
                is_surp = err > self.rls_surprise_ratio * med
            else:
                is_surp = False
            gamma = self.rls_gamma_surprise if is_surp else self.rls_gamma_normal
            if is_surp:
                surprises.append(t)
                p_mat = p_mat + np.eye(d_phi) * 2.0

            denom = gamma + float(phi @ p_mat @ phi)
            gain = (p_mat @ phi) / max(denom, 1e-8)
            w = w + np.outer(gain, err_vec)
            p_mat = (p_mat - np.outer(gain, phi @ p_mat)) / max(gamma, 1e-4)
            errs.append(err)

        mse = float(np.mean((preds[eval_start:] - o[eval_start + 1 :]) ** 2)) if len(preds) > eval_start else 0.0
        return {"preds": preds, "mse": round(mse, 6), "surprise_steps": surprises, "n_surprises": len(surprises)}

    def state_dict(self) -> dict[str, Any]:
        return {
            "vi_gamma": self.vi_gamma,
            "vi_iters": self.vi_iters,
            "transition_counts": dict(self.transition_counts),
            "reward_sums": dict(self.reward_sums),
            "reward_counts": dict(self.reward_counts),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.vi_gamma = float(state.get("vi_gamma", self.vi_gamma))
        self.vi_iters = int(state.get("vi_iters", self.vi_iters))
        self.transition_counts = {str(k): float(v) for k, v in state.get("transition_counts", {}).items()}
        self.reward_sums = {str(k): float(v) for k, v in state.get("reward_sums", {}).items()}
        self.reward_counts = {str(k): int(v) for k, v in state.get("reward_counts", {}).items()}
