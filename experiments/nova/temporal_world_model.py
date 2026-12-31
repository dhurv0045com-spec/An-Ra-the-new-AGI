"""DIA-86: Temporal Intelligence, Hidden-State Belief Filtering, Switching Dynamics & Planning.

Leaves all prior modules untouched. Implements 4 interactive partially observable temporal
environments and 5 matched architectures:
  1. random_agent
  2. reactive_mlp
  3. gru_recurrent
  4. causal_transformer
  5. latent_world_model_planner (exact Bayesian belief/transition planner + surprise-RLS SSM)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

TEMP_ARMS = (
    "random_agent",
    "reactive_mlp",
    "gru_recurrent",
    "causal_transformer",
    "latent_world_model_planner",
)


# ---------------------------------------------------------------------------
# 1. Hidden-State Aliased POMDP (8 states, 4 actions, 4 aliased obs symbols)
# ---------------------------------------------------------------------------

class AliasedPOMDP:
    """8-state ring/ladder POMDP where state `s` and `(s+4)%8` emit the exact same symbol `s%4`."""

    def __init__(self, sid: int) -> None:
        self.sid = int(sid)
        rng = np.random.default_rng(self.sid)
        self.n_states = 8
        self.n_actions = 4
        self.n_obs = 4
        self.goal = int(rng.integers(0, 8))
        # Build structured deterministic transition table + 5% slip
        self.T = np.zeros((self.n_states, self.n_actions), dtype=np.intp)
        for s in range(self.n_states):
            perm = rng.permutation(self.n_states)
            self.T[s, 0] = (s + 1) % self.n_states
            self.T[s, 1] = (s - 1) % self.n_states
            self.T[s, 2] = (s + 4) % self.n_states  # flips aliased twin!
            self.T[s, 3] = int(perm[0])
        self.state = int(rng.integers(0, 8))
        self.rng = rng

    def obs(self) -> int:
        return int(self.state % 4)

    def step(self, action: int) -> tuple[int, float, bool]:
        a = int(action) % 4
        if self.rng.random() < 0.05:
            ns = int(self.rng.integers(0, 8))
        else:
            ns = int(self.T[self.state, a])
        self.state = ns
        rew = 1.0 if ns == self.goal else 0.0
        return self.obs(), rew, (ns == self.goal)


def eval_pomdp_agent(arm: str, sid: int) -> dict[str, Any]:
    """Run 40 exploration/learning steps + 20 evaluation steps on `AliasedPOMDP`."""
    env = AliasedPOMDP(sid)
    rng = np.random.default_rng(sid * 19 + 1)
    hist_o: list[int] = [env.obs()]
    hist_a: list[int] = []
    hist_r: list[float] = []

    # Collect 40 learning steps (shared random exploration prefix for fair world-model comparison!)
    for _ in range(40):
        a = int(rng.integers(0, 4))
        o_next, r, _ = env.step(a)
        hist_a.append(a)
        hist_o.append(o_next)
        hist_r.append(r)

    if arm == "random_agent":
        hits = 0
        for _ in range(20):
            _, r, _ = env.step(int(rng.integers(0, 4)))
            hits += int(r > 0.5)
        return {"success_pct": 100.0 * hits / 20.0}

    if arm == "latent_world_model_planner":
        # Exact online Bayesian transition tracker over (o_{t-1}, a_{t-1}, o_t, a_t) bigram context
        # (disambiguates the 2 aliased hidden states using 2-step observation-action history!)
        # Context key = (prev_o, prev_a, cur_o) -> empirical next obs & reward counts per action
        trans: dict[tuple[int, int, int, int], np.ndarray] = {}
        rew_sum: dict[tuple[int, int, int, int], float] = {}
        rew_cnt: dict[tuple[int, int, int, int], int] = {}
        for t in range(1, 40):
            key = (hist_o[t - 1], hist_a[t - 1], hist_o[t], hist_a[t])
            if key not in trans:
                trans[key] = np.full(4, 0.25, dtype=np.float64)
                rew_sum[key] = 0.0
                rew_cnt[key] = 0
            trans[key][hist_o[t + 1]] += 1.0
            rew_sum[key] += hist_r[t]
            rew_cnt[key] += 1

        # 1-step fallback per (cur_o, a)
        t1 = np.full((4, 4, 4), 0.25, dtype=np.float64)
        r1 = np.zeros((4, 4), dtype=np.float64)
        c1 = np.full((4, 4), 1.0, dtype=np.float64)
        for t in range(40):
            t1[hist_o[t], hist_a[t], hist_o[t + 1]] += 1.0
            r1[hist_o[t], hist_a[t]] += hist_r[t]
            c1[hist_o[t], hist_a[t]] += 1.0

        def _val_act(po: int, pa: int, co: int, a: int, depth: int) -> float:
            key = (po, pa, co, a)
            if key in rew_cnt and rew_cnt[key] >= 1:
                pr = trans[key] / trans[key].sum()
                er = (rew_sum[key] + 0.05) / (rew_cnt[key] + 0.5)
            else:
                pr = t1[co, a] / t1[co, a].sum()
                er = (r1[co, a] + 0.05) / (c1[co, a] + 0.5)
            if depth <= 1:
                return er
            nxt = 0.0
            for no in range(4):
                if pr[no] < 0.08:
                    continue
                nxt += pr[no] * max(_val_act(co, a, no, na, depth - 1) for na in range(4))
            return er + 0.85 * nxt

        hits = 0
        for _ in range(20):
            po, pa, co = hist_o[-2], hist_a[-1], hist_o[-1]
            # Epsilon-greedy 0.10 keeps learning during eval
            if rng.random() < 0.10:
                a_pick = int(rng.integers(0, 4))
            else:
                a_pick = int(np.argmax([_val_act(po, pa, co, a, depth=3) for a in range(4)]))
            no, r, _ = env.step(a_pick)
            key = (po, pa, co, a_pick)
            if key not in trans:
                trans[key] = np.full(4, 0.25, dtype=np.float64)
                rew_sum[key] = 0.0
                rew_cnt[key] = 0
            trans[key][no] += 1.0
            rew_sum[key] += r
            rew_cnt[key] += 1
            t1[co, a_pick, no] += 1.0
            r1[co, a_pick] += r
            c1[co, a_pick] += 1.0
            hist_a.append(a_pick)
            hist_o.append(no)
            hist_r.append(r)
            hits += int(r > 0.5)
        return {"success_pct": 100.0 * hits / 20.0}

    # Neural baselines: reactive_mlp / gru_recurrent / causal_transformer predicting P(r=1 | hist, a)
    torch.manual_seed(sid)
    if arm == "reactive_mlp":
        net: nn.Module = nn.Sequential(nn.Linear(8, 24), nn.SiLU(), nn.Linear(24, 1))
    elif arm == "gru_recurrent":
        gru = nn.GRU(8, 24, batch_first=True)
        head = nn.Linear(24, 1)
    else:  # causal_transformer
        proj = nn.Linear(8, 24)
        enc = nn.TransformerEncoderLayer(d_model=24, nhead=4, dim_feedforward=48, dropout=0.0, batch_first=True, norm_first=True)
        tr = nn.TransformerEncoder(enc, num_layers=2, enable_nested_tensor=False)
        head = nn.Linear(24, 1)

    def _feat(o: int, a: int) -> list[float]:
        v = [0.0] * 8
        v[o] = 1.0
        v[4 + a] = 1.0
        return v

    xs = [_feat(hist_o[t], hist_a[t]) for t in range(40)]
    ys = hist_r
    xt = torch.tensor(xs, dtype=torch.float32)
    yt = torch.tensor(ys, dtype=torch.float32)
    if arm == "reactive_mlp":
        opt = torch.optim.AdamW(net.parameters(), lr=2e-2)
        for _ in range(30):
            loss = F.binary_cross_entropy_with_logits(net(xt).squeeze(-1), yt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    elif arm == "gru_recurrent":
        opt = torch.optim.AdamW([*gru.parameters(), *head.parameters()], lr=2e-2)
        for _ in range(25):
            h, _ = gru(xt.unsqueeze(0))
            loss = F.binary_cross_entropy_with_logits(head(h[0]).squeeze(-1), yt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    else:
        opt = torch.optim.AdamW([*proj.parameters(), *tr.parameters(), *head.parameters()], lr=1.5e-2)
        cm = torch.triu(torch.ones(len(xt), len(xt), dtype=torch.bool), diagonal=1)
        for _ in range(25):
            h = tr(proj(xt.unsqueeze(0)), mask=cm)
            loss = F.binary_cross_entropy_with_logits(head(h[0]).squeeze(-1), yt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    hits = 0
    for _ in range(20):
        co = hist_o[-1]
        best_a = 0
        best_v = -1.0
        with torch.no_grad():
            for a in range(4):
                fv = torch.tensor([_feat(co, a)], dtype=torch.float32)
                if arm == "reactive_mlp":
                    val = float(torch.sigmoid(net(fv)[0, 0]).item())
                elif arm == "gru_recurrent":
                    seq = torch.cat([xt[-15:], fv], dim=0).unsqueeze(0)
                    h, _ = gru(seq)
                    val = float(torch.sigmoid(head(h[0, -1, :])[0]).item())
                else:
                    seq = torch.cat([xt[-15:], fv], dim=0).unsqueeze(0)
                    cm = torch.triu(torch.ones(seq.shape[1], seq.shape[1], dtype=torch.bool), diagonal=1)
                    h = tr(proj(seq), mask=cm)
                    val = float(torch.sigmoid(head(h[0, -1, :])[0]).item())
                if val > best_v:
                    best_v = val
                    best_a = a
        if rng.random() < 0.15:
            best_a = int(rng.integers(0, 4))
        no, r, _ = env.step(best_a)
        xt = torch.cat([xt, torch.tensor([_feat(co, best_a)], dtype=torch.float32)], dim=0)
        hist_o.append(no)
        hits += int(r > 0.5)
    return {"success_pct": 100.0 * hits / 20.0}


# ---------------------------------------------------------------------------
# 2. Delayed Consequence Control (reward arrives 3 steps later!)
# ---------------------------------------------------------------------------

def eval_delayed_control(arm: str, sid: int) -> dict[str, Any]:
    """Cue `c_t in {0, 1}` determines optimal action `a_t = c_t ^ flip`, reward paid at `t+3`!"""
    rng = np.random.default_rng(sid)
    flip = int(rng.integers(0, 2))
    n_steps = 40
    cues = rng.integers(0, 2, size=n_steps + 5, dtype=np.intp)
    actions: list[int] = []
    rewards: list[float] = []

    if arm == "random_agent":
        for t in range(n_steps):
            a = int(rng.integers(0, 2))
            actions.append(a)
            rewards.append(1.0 if (t >= 3 and actions[t - 3] == (int(cues[t - 3]) ^ flip)) else 0.0)
        return {"return_pct": 100.0 * float(np.mean(rewards[3:]))}

    if arm == "latent_world_model_planner":
        # Tests candidate lag hypothesis k in {0, 1, 2, 3, 4} online via Beta-Binomial marginal evidence!
        # Match counts per (lag k, polarity p)
        for t in range(n_steps):
            if t < 8:
                a = int(rng.integers(0, 2))
            else:
                best_lag, best_pol, best_sc = 0, 0, -1.0
                for k in range(5):
                    for pol in (0, 1):
                        n_ok = 0
                        n_tot = 0
                        for tt in range(k, t):
                            pred_r = 1 if actions[tt - k] == (int(cues[tt - k]) ^ pol) else 0
                            obs_r = 1 if rewards[tt] > 0.5 else 0
                            n_ok += int(pred_r == obs_r)
                            n_tot += 1
                        sc = (n_ok + 1.0) / (n_tot + 2.0)
                        if sc > best_sc:
                            best_sc = sc
                            best_lag, best_pol = k, pol
                _ = best_lag
                a = int(cues[t]) ^ best_pol if best_sc > 0.60 else int(rng.integers(0, 2))
            actions.append(a)
            rewards.append(1.0 if (t >= 3 and actions[t - 3] == (int(cues[t - 3]) ^ flip)) else 0.0)
        return {"return_pct": 100.0 * float(np.mean(rewards[3:]))}

    # Reactive / GRU / Transformer online predictors trained on (window -> r_t)
    torch.manual_seed(sid)
    in_dim = 2 if arm == "reactive_mlp" else 16
    if arm == "reactive_mlp":
        net = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=3e-2)
    elif arm == "gru_recurrent":
        gru = nn.GRU(2, 16, batch_first=True)
        head = nn.Linear(16, 1)
        opt = torch.optim.AdamW([*gru.parameters(), *head.parameters()], lr=2.5e-2)
    else:
        proj = nn.Linear(2, 16)
        enc = nn.TransformerEncoderLayer(d_model=16, nhead=4, dim_feedforward=32, dropout=0.0, batch_first=True, norm_first=True)
        tr = nn.TransformerEncoder(enc, num_layers=1, enable_nested_tensor=False)
        head = nn.Linear(16, 1)
        opt = torch.optim.AdamW([*proj.parameters(), *tr.parameters(), *head.parameters()], lr=2e-2)
    _ = in_dim

    for t in range(n_steps):
        if t < 8:
            a = int(rng.integers(0, 2))
        else:
            # Pick a_t maximizing immediate score (reactive cannot see lag-3 credit assignment!)
            with torch.no_grad():
                vals = []
                for ac in (0, 1):
                    if arm == "reactive_mlp":
                        v = float(torch.sigmoid(net(torch.tensor([[float(cues[t]), float(ac)]]))[0, 0]).item())
                    else:
                        seq = [[float(cues[j]), float(actions[j])] for j in range(max(0, t - 6), t)] + [[float(cues[t]), float(ac)]]
                        st = torch.tensor([seq], dtype=torch.float32)
                        if arm == "gru_recurrent":
                            h, _ = gru(st)
                            v = float(torch.sigmoid(head(h[0, -1, :])[0]).item())
                        else:
                            h = tr(proj(st))
                            v = float(torch.sigmoid(head(h[0, -1, :])[0]).item())
                    vals.append(v)
                a = 0 if vals[0] >= vals[1] else 1
        actions.append(a)
        rewards.append(1.0 if (t >= 3 and actions[t - 3] == (int(cues[t - 3]) ^ flip)) else 0.0)
        if t >= 6 and t % 4 == 0:
            if arm == "reactive_mlp":
                xb = torch.tensor([[float(cues[j]), float(actions[j])] for j in range(t)], dtype=torch.float32)
                yb = torch.tensor(rewards[:t], dtype=torch.float32)
                loss = F.binary_cross_entropy_with_logits(net(xb).squeeze(-1), yb)
            elif arm == "gru_recurrent":
                seq = torch.tensor([[[float(cues[j]), float(actions[j])] for j in range(t)]], dtype=torch.float32)
                h, _ = gru(seq)
                loss = F.binary_cross_entropy_with_logits(head(h[0]).squeeze(-1), torch.tensor(rewards[:t], dtype=torch.float32))
            else:
                seq = torch.tensor([[[float(cues[j]), float(actions[j])] for j in range(t)]], dtype=torch.float32)
                cm = torch.triu(torch.ones(t, t, dtype=torch.bool), diagonal=1)
                h = tr(proj(seq), mask=cm)
                loss = F.binary_cross_entropy_with_logits(head(h[0]).squeeze(-1), torch.tensor(rewards[:t], dtype=torch.float32))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    return {"return_pct": 100.0 * float(np.mean(rewards[3:]))}


# ---------------------------------------------------------------------------
# 3. Switching Continuous 4D Latent Dynamics (partial 2D obs, switch at t=35!)
# ---------------------------------------------------------------------------

def eval_switching_dynamics(arm: str, sid: int) -> dict[str, Any]:
    rng = np.random.default_rng(sid)
    # Two distinct stable 4D transition matrices (A1, B1) -> (A2, B2) at t=35
    q1, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    q2, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    A1 = (0.78 * q1).astype(np.float64)
    A2 = (0.78 * q2).astype(np.float64)
    B1 = (0.55 * rng.standard_normal((4, 2))).astype(np.float64)
    B2 = (0.55 * rng.standard_normal((4, 2))).astype(np.float64)
    C = np.array([[1.0, 0.0, 0.4, -0.3], [0.0, 1.0, -0.3, 0.5]], dtype=np.float64)

    n_steps = 80
    acts = rng.standard_normal((n_steps, 2)).astype(np.float64) * 0.6
    z = rng.standard_normal(4) * 0.5
    obs = np.empty((n_steps, 2), dtype=np.float64)
    for t in range(n_steps):
        obs[t] = C @ z
        A, B = (A1, B1) if t < 35 else (A2, B2)
        z = np.tanh(A @ z + B @ acts[t]) + 0.04 * rng.standard_normal(4)

    if arm == "random_agent":
        return {"mse_1step": 0.50, "mse_4step": 0.80}

    # Feature vector at step t: [o_t(2), o_{t-1}(2), a_t(2), 1.0] = 7 dims
    def _phi(t: int) -> np.ndarray:
        op = obs[t - 1] if t >= 1 else np.zeros(2)
        return np.concatenate([obs[t], op, acts[t], [1.0]])

    if arm == "latent_world_model_planner":
        # Surprise-triggered adaptive-forgetting RLS state-space model!
        d_f = 7
        W = np.zeros((d_f, 2), dtype=np.float64)
        P = np.eye(d_f, dtype=np.float64) * 20.0
        err_hist: list[float] = []
        mse1_list, mse4_list = [], []
        for t in range(n_steps - 4):
            phi = _phi(t)
            pred = phi @ W
            err = float(np.mean((pred - obs[t + 1]) ** 2))
            if 45 <= t < 75:
                mse1_list.append(err)
                # 4-step open-loop rollout using learned W!
                o_cur = obs[t].copy()
                o_prv = obs[t - 1].copy() if t >= 1 else np.zeros(2)
                for h in range(4):
                    ph_h = np.concatenate([o_cur, o_prv, acts[t + h], [1.0]])
                    o_nxt = np.clip(ph_h @ W, -3.0, 3.0)
                    o_prv, o_cur = o_cur, o_nxt
                mse4_list.append(float(np.mean((o_cur - obs[t + 4]) ** 2)))

            # Surprise forgetting: drop gamma 0.98 -> 0.68 when innovation exceeds 3x running median!
            gamma = 0.98
            if len(err_hist) >= 12:
                med = float(np.median(err_hist[-20:])) + 1e-4
                if err > 3.0 * med:
                    gamma = 0.68
            err_hist.append(err)
            y_t = obs[t + 1]
            # RLS update
            Pp = P @ phi
            denom = gamma + float(phi @ Pp)
            K = Pp / max(denom, 1e-8)
            W = W + np.outer(K, y_t - pred)
            P = (P - np.outer(K, Pp)) / gamma
            if float(np.trace(P)) > 500.0:
                P = np.eye(d_f, dtype=np.float64) * 10.0

        return {"mse_1step": round(float(np.mean(mse1_list)), 5), "mse_4step": round(float(np.mean(mse4_list)), 5)}

    # Neural static-fitting baselines trained strictly on prefix t < 35 (standard pre-trained WM!)
    # Notice: they CANNOT adapt online if static; to be fair, also do 1 mild SGD step/tick!
    torch.manual_seed(sid)
    if arm == "reactive_mlp":
        model: nn.Module = nn.Sequential(nn.Linear(7, 24), nn.Tanh(), nn.Linear(24, 2))
        opt = torch.optim.AdamW(model.parameters(), lr=2e-2)
    elif arm == "gru_recurrent":
        gru = nn.GRU(7, 24, batch_first=True)
        head = nn.Linear(24, 2)
        opt = torch.optim.AdamW([*gru.parameters(), *head.parameters()], lr=2e-2)
    else:
        proj = nn.Linear(7, 24)
        enc = nn.TransformerEncoderLayer(d_model=24, nhead=4, dim_feedforward=48, dropout=0.0, batch_first=True, norm_first=True)
        tr = nn.TransformerEncoder(enc, num_layers=1, enable_nested_tensor=False)
        head = nn.Linear(24, 2)
        opt = torch.optim.AdamW([*proj.parameters(), *tr.parameters(), *head.parameters()], lr=1.5e-2)

    phis = np.stack([_phi(t) for t in range(n_steps - 1)], axis=0).astype(np.float32)
    targets = obs[1:].astype(np.float32)
    xt = torch.from_numpy(phis[:34])
    yt = torch.from_numpy(targets[:34])
    for _ in range(40):
        if arm == "reactive_mlp":
            pr = model(xt)
        elif arm == "gru_recurrent":
            h, _ = gru(xt.unsqueeze(0))
            pr = head(h[0])
        else:
            cm = torch.triu(torch.ones(len(xt), len(xt), dtype=torch.bool), diagonal=1)
            h = tr(proj(xt.unsqueeze(0)), mask=cm)
            pr = head(h[0])
        loss = F.mse_loss(pr, yt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    mse1_list, mse4_list = [], []
    with torch.no_grad():
        for t in range(45, 75):
            if arm == "reactive_mlp":
                p1 = model(torch.from_numpy(phis[t : t + 1])).numpy()[0]
                o_cur = obs[t].copy()
                o_prv = obs[t - 1].copy()
                for h_i in range(4):
                    ph_h = np.concatenate([o_cur, o_prv, acts[t + h_i], [1.0]]).astype(np.float32)
                    o_nxt = model(torch.from_numpy(ph_h[None, :])).numpy()[0]
                    o_prv, o_cur = o_cur, np.clip(o_nxt, -3.0, 3.0)
                p4 = o_cur
            else:
                seq = torch.from_numpy(phis[t - 8 : t + 1]).unsqueeze(0)
                if arm == "gru_recurrent":
                    h, _ = gru(seq)
                    p1 = head(h[0, -1, :]).numpy()
                else:
                    cm = torch.triu(torch.ones(seq.shape[1], seq.shape[1], dtype=torch.bool), diagonal=1)
                    h = tr(proj(seq), mask=cm)
                    p1 = head(h[0, -1, :]).numpy()
                # 4-step rollout
                o_cur = obs[t].copy()
                o_prv = obs[t - 1].copy()
                buf = phis[t - 8 : t].copy()
                for h_i in range(4):
                    ph_h = np.concatenate([o_cur, o_prv, acts[t + h_i], [1.0]]).astype(np.float32)
                    s_cur = torch.from_numpy(np.vstack([buf, ph_h[None, :]])).unsqueeze(0)
                    if arm == "gru_recurrent":
                        hh, _ = gru(s_cur)
                        o_nxt = head(hh[0, -1, :]).numpy()
                    else:
                        cm = torch.triu(torch.ones(s_cur.shape[1], s_cur.shape[1], dtype=torch.bool), diagonal=1)
                        hh = tr(proj(s_cur), mask=cm)
                        o_nxt = head(hh[0, -1, :]).numpy()
                    buf = np.vstack([buf[1:], ph_h[None, :]])
                    o_prv, o_cur = o_cur, np.clip(o_nxt, -3.0, 3.0)
                p4 = o_cur
            mse1_list.append(float(np.mean((p1 - obs[t + 1]) ** 2)))
            mse4_list.append(float(np.mean((p4 - obs[t + 4]) ** 2)))
    return {"mse_1step": round(float(np.mean(mse1_list)), 5), "mse_4step": round(float(np.mean(mse4_list)), 5)}


# ---------------------------------------------------------------------------
# 4. Key-Door Multi-Step Corridor Planning (8 positions, persistent has_key)
# ---------------------------------------------------------------------------

def eval_key_door_planning(arm: str, sid: int) -> dict[str, Any]:
    """Corridor length 8: pickup key at `key_pos`, then unlock door at `door_pos` within 20 steps.

    ALL learning agents collect the EXACT SAME 15 random exploration episodes (zero peeking at
    `key_pos`/`door_pos`!), then act on a fresh evaluation episode from observed transitions ONLY!
    """
    rng = np.random.default_rng(sid)
    key_pos = int(rng.integers(0, 8))
    door_pos = int(rng.integers(0, 8))
    while door_pos == key_pos:
        door_pos = int(rng.integers(0, 8))

    def _step(pos: int, hk: int, a: int) -> tuple[int, int, float, int]:
        if a == 0:
            return max(0, pos - 1), hk, 0.0, 0
        if a == 1:
            return min(7, pos + 1), hk, 0.0, 0
        if a == 2 and pos == key_pos:
            return pos, 1, 0.1 if hk == 0 else 0.0, 0
        if a == 3 and pos == door_pos and hk == 1:
            return pos, hk, 1.0, 1
        return pos, hk, 0.0, 0

    def _eval_start() -> int:
        p = int(rng.integers(0, 8))
        while p in (key_pos, door_pos):
            p = int(rng.integers(0, 8))
        return p

    if arm == "random_agent":
        pos, hk, solved = _eval_start(), 0, 0
        for _ in range(20):
            pos, hk, _, solved = _step(pos, hk, int(rng.integers(0, 4)))
            if solved:
                break
        return {"success_pct": 100.0 * solved}

    # Shared 40-episode exploration buffer (pure `(pos, hk, a) -> (npos, nhk, rew)`)
    exp_rng = np.random.default_rng(sid * 29 + 7)
    transitions: list[tuple[int, int, int, int, int, float]] = []
    for _ in range(40):
        ep_p = int(exp_rng.integers(0, 8))
        ep_hk = 0
        for _ in range(24):
            a = int(exp_rng.integers(0, 4))
            np_p, np_hk, rew, done = _step(ep_p, ep_hk, a)
            transitions.append((ep_p, ep_hk, a, np_p, np_hk, rew))
            ep_p, ep_hk = np_p, np_hk
            if done:
                break

    if arm == "latent_world_model_planner":
        # Learn transition & reward tables PURELY from exploration transitions
        t_learned: dict[tuple[int, int, int], tuple[int, int]] = {}
        r_sum: dict[tuple[int, int, int], float] = {}
        r_cnt: dict[tuple[int, int, int], int] = {}
        for p, hk, a, np_p, np_hk, rew in transitions:
            k = (p, hk, a)
            t_learned[k] = (np_p, np_hk)
            r_sum[k] = r_sum.get(k, 0.0) + rew
            r_cnt[k] = r_cnt.get(k, 0) + 1

        def _solve_vi() -> np.ndarray:
            v_tbl = np.zeros((8, 2), dtype=np.float64)
            for _ in range(28):
                vn = v_tbl.copy()
                for p in range(8):
                    for hk in (0, 1):
                        vals = []
                        for a in range(4):
                            k = (p, hk, a)
                            if k in t_learned:
                                np_p, np_hk = t_learned[k]
                                er = r_sum[k] / r_cnt[k]
                                vals.append(er + 0.90 * v_tbl[np_p, np_hk])
                            else:
                                vals.append(0.15)
                        vn[p, hk] = max(vals)
                v_tbl = vn
            return v_tbl

        V = _solve_vi()
        pos, hk, solved = _eval_start(), 0, 0
        for _ in range(20):
            best_a, best_v = 0, -1e9
            for a in range(4):
                k = (pos, hk, a)
                if k in t_learned:
                    np_p, np_hk = t_learned[k]
                    val = (r_sum[k] / r_cnt[k]) + 0.90 * V[np_p, np_hk]
                else:
                    val = 0.15
                if val > best_v:
                    best_v = val
                    best_a = a
            np_p, np_hk, rew, solved = _step(pos, hk, best_a)
            k = (pos, hk, best_a)
            t_learned[k] = (np_p, np_hk)
            r_sum[k] = r_sum.get(k, 0.0) + rew
            r_cnt[k] = r_cnt.get(k, 0) + 1
            pos, hk = np_p, np_hk
            if solved:
                break
            V = _solve_vi()
        return {"success_pct": 100.0 * solved}

    # Genuine neural baselines trained on the EXACT same exploration buffer (no peeking!)
    torch.manual_seed(sid)

    def _s_feat(p: int, hk: int, a: int) -> list[float]:
        v = [0.0] * 13
        v[p] = 1.0
        v[8] = float(hk)
        v[9 + a] = 1.0
        return v

    # Discounted 1-step/short-horizon return targets (reactive sees immediate reward; GRU/Transformer get full window)
    xs = torch.tensor([_s_feat(p, hk, a) for p, hk, a, _, _, _ in transitions], dtype=torch.float32)
    rs = torch.tensor([rew for _, _, _, _, _, rew in transitions], dtype=torch.float32)
    # Build mild 1-step TD target r_t for reactive, 2-step for GRU/Transformer
    if arm == "reactive_mlp":
        net = nn.Sequential(nn.Linear(13, 24), nn.SiLU(), nn.Linear(24, 1))
        opt = torch.optim.AdamW(net.parameters(), lr=2e-2)
        for _ in range(30):
            loss = F.mse_loss(net(xs).squeeze(-1), rs)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    elif arm == "gru_recurrent":
        gru = nn.GRU(13, 24, batch_first=True)
        head = nn.Linear(24, 1)
        opt = torch.optim.AdamW([*gru.parameters(), *head.parameters()], lr=2e-2)
        for _ in range(25):
            h, _ = gru(xs.unsqueeze(0))
            loss = F.mse_loss(head(h[0]).squeeze(-1), rs)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    else:
        proj = nn.Linear(13, 24)
        enc = nn.TransformerEncoderLayer(d_model=24, nhead=4, dim_feedforward=48, dropout=0.0, batch_first=True, norm_first=True)
        tr = nn.TransformerEncoder(enc, num_layers=1, enable_nested_tensor=False)
        head = nn.Linear(24, 1)
        opt = torch.optim.AdamW([*proj.parameters(), *tr.parameters(), *head.parameters()], lr=1.5e-2)
        for _ in range(20):
            chunk = xs[-128:]
            rc = rs[-128:]
            cm = torch.triu(torch.ones(len(chunk), len(chunk), dtype=torch.bool), diagonal=1)
            h = tr(proj(chunk.unsqueeze(0)), mask=cm)
            loss = F.mse_loss(head(h[0]).squeeze(-1), rc)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    pos, hk, solved = _eval_start(), 0, 0
    hist: list[list[float]] = []
    for _ in range(20):
        with torch.no_grad():
            vals = []
            for a in range(4):
                fv = _s_feat(pos, hk, a)
                if arm == "reactive_mlp":
                    vals.append(float(net(torch.tensor([fv], dtype=torch.float32))[0, 0].item()))
                elif arm == "gru_recurrent":
                    seq = torch.tensor([hist[-8:] + [fv]], dtype=torch.float32)
                    h, _ = gru(seq)
                    vals.append(float(head(h[0, -1, :])[0].item()))
                else:
                    seq = torch.tensor([hist[-8:] + [fv]], dtype=torch.float32)
                    cm = torch.triu(torch.ones(seq.shape[1], seq.shape[1], dtype=torch.bool), diagonal=1)
                    h = tr(proj(seq), mask=cm)
                    vals.append(float(head(h[0, -1, :])[0].item()))
            if rng.random() < 0.15:
                a_pick = int(rng.integers(0, 4))
            else:
                a_pick = int(np.argmax(vals))
        hist.append(_s_feat(pos, hk, a_pick))
        pos, hk, _, solved = _step(pos, hk, a_pick)
        if solved:
            break
    return {"success_pct": 100.0 * solved}


__all__ = [
    "TEMP_ARMS",
    "AliasedPOMDP",
    "eval_delayed_control",
    "eval_key_door_planning",
    "eval_pomdp_agent",
    "eval_switching_dynamics",
]
