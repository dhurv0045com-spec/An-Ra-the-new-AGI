#!/usr/bin/env python3
"""
Problem 1: Scaling Failure in a Structured Reasoning Executor (Y8 Audit + Proof + Interventions)

Part A: Independent verification of pinned Y8 (72288106) and Y8B (41de50d) owner records.
        Explicitly documents blocker for direct .pt replay (torch absent, AVENDI_Y8_FULL.zip external).
Part B: Analytical + empirical proof of Theorem 1 (Bilinear AdamW d^(3/2) Logit Shock) and
        Theorem 2 (Positive-Scaling Argmax Invariance & Soft-State Transport Isolation).
Part C: Exact pure-Python mathematical replica of AvendiY7Executor (categorical bilinear q@k^T/sqrt(d)
        + soft-state transport p_{t+1} = attn @ V) comparing:
          - small_native (d=16, standard AdamW)
          - wide_native  (d=96, standard AdamW -> reproduces scaling collapse)
          - wide_mup_fixed (d=96, Theorem-1 scale-invariant AdamW lr_W ~ d^(-3/2), lr_E ~ d^(-1/2))
        Plus ALL 5 frozen interventions on the same weights & confirmation families:
          1. native
          2. cosine (tau=1.0 and tau=8.0)
          3. temperature-only positive scaling (alpha in {0.25, 0.5, 2.0, 4.0, 8.0})
          4. first-edge gold oracle + unassisted rollout
          5. every-step oracle ceiling
"""

from __future__ import annotations

import json
import math
import operator
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

OUT_DIR = Path("/app/applet/research/avendi_five_problems/p1_y8_scaling_failure")
OUT_DIR.mkdir(parents=True, exist_ok=True)

Y8_DIR = Path("/tmp/chk_hitchhiker/Experiment Result/Avendi-V8-Y8/owner-run")
Y8B_DIR = Path("/tmp/chk_hitchhiker/Experiment Result/Avendi-V8-Y8B")


# ---------------------------------------------------------------------------
# Fast pure-Python linear algebra helpers (C-loop map(mul) acceleration)
# ---------------------------------------------------------------------------
def dot(a: list[float], b: list[float]) -> float:
    return sum(map(operator.mul, a, b))


def vec_norm(a: list[float]) -> float:
    return math.sqrt(sum(map(operator.mul, a, a)))


def matvec(W: list[list[float]], x: list[float]) -> list[float]:
    return [sum(map(operator.mul, row, x)) for row in W]


def matTvec(W: list[list[float]], y: list[float]) -> list[float]:
    d = len(W[0])
    out = [0.0] * d
    for row, yi in zip(W, y):
        if yi != 0.0:
            for j in range(d):
                out[j] += row[j] * yi
    return out


def softmax(xs: list[float]) -> list[float]:
    m = max(xs)
    exps = [math.exp(max(-50.0, min(50.0, x - m))) for x in xs]
    s = sum(exps)
    return [e / s for e in exps]


def argmax(xs: list[float]) -> int:
    best_i = 0
    best_v = xs[0]
    for i in range(1, len(xs)):
        if xs[i] > best_v:
            best_v = xs[i]
            best_i = i
    return best_i


# ---------------------------------------------------------------------------
# Part A: Audit pinned Y8 & Y8B owner artifacts
# ---------------------------------------------------------------------------
def audit_y8_owner_artifacts() -> dict:
    followup = json.loads((Y8_DIR / "FOLLOWUP.json").read_text())
    metrics = json.loads((Y8_DIR / "METRICS.json").read_text())
    y8b_mem = json.loads((Y8B_DIR / "FROZEN_MEMORY.json").read_text())

    # Paired confirmation cells: [small_only, large_only, both, neither] over 64 families/seed
    paired_totals = defaultdict(lambda: [0, 0, 0, 0])
    small_hops_tot = 0
    small_nat_tot = 0
    small_cos_tot = 0
    large_hops_tot = 0
    large_nat_tot = 0
    large_cos_tot = 0
    large_rep_tot = 0
    large_brk_tot = 0
    per_seed = {}

    for seed in ("7", "19", "41"):
        s = followup[seed]
        for arm, cells in s["paired_confirmation"].items():
            for i in range(4):
                paired_totals[arm][i] += cells[i]
        sm = s["small"]
        lg = s["large"]
        small_hops_tot += sm["hops"]
        small_nat_tot += sm["native_correct"]
        small_cos_tot += sm["cosine_correct"]
        large_hops_tot += lg["hops"]
        large_nat_tot += lg["native_correct"]
        large_cos_tot += lg["cosine_correct"]
        large_rep_tot += lg["cosine_repairs"]
        large_brk_tot += lg["cosine_breaks"]
        per_seed[seed] = {
            "equal_exposure_digest": s["equal_exposure_digest"],
            "categorical_paired_cells": s["paired_confirmation"]["categorical"],
            "small_families_solved": s["paired_confirmation"]["categorical"][0] + s["paired_confirmation"]["categorical"][2],
            "large_families_solved": s["paired_confirmation"]["categorical"][1] + s["paired_confirmation"]["categorical"][2],
            "large_single_hop_native_acc": round(lg["native_correct"] / lg["hops"], 6),
            "large_single_hop_cosine_acc": round(lg["cosine_correct"] / lg["hops"], 6),
            "large_cosine_repairs": lg["cosine_repairs"],
            "large_cosine_breaks": lg["cosine_breaks"],
            "large_cosine_net_gain_hops": lg["cosine_repairs"] - lg["cosine_breaks"],
        }

    # Verify arithmetic consistency in FOLLOWUP.json: native + repairs - breaks == cosine
    for seed in ("7", "19", "41"):
        lg = followup[seed]["large"]
        assert lg["native_correct"] + lg["cosine_repairs"] - lg["cosine_breaks"] == lg["cosine_correct"]

    cat_cells = paired_totals["categorical"]
    small_cat_solved = cat_cells[0] + cat_cells[2]
    large_cat_solved = cat_cells[1] + cat_cells[2]
    assert small_cat_solved == 192 and large_cat_solved == 6, (small_cat_solved, large_cat_solved)

    # Compute expected 24-hop family survival probability if single-hop errors were independent
    p_nat = large_nat_tot / large_hops_tot
    p_cos = large_cos_tot / large_hops_tot

    return {
        "pinned_y8_commit": "722881066bf1dac582985f8b9951bdb23edbc92d",
        "pinned_y8b_commit": "41de50d218a7dfe771e2c6bf8af0f07eb792a5ec",
        "checkpoint_replay_status": "BLOCKED_BINARY_AND_ARCHIVE",
        "checkpoint_replay_blocker_reason": (
            "torch is not installed in environment and actual .pt checkpoints reside in external "
            "Kaggle archive AVENDI_Y8_FULL.zip (SHA 49a33ecb6c50d69a7d6599dcd98cb0de8914636eebad80e6217d6cd4953dabdc), "
            "not committed in git."
        ),
        "reproduced_y8_counts": {
            "categorical_small_families": f"{small_cat_solved}/192",
            "categorical_large_families": f"{large_cat_solved}/192",
            "all_arms_paired_cells_smallOnly_largeOnly_both_neither": dict(paired_totals),
            "small_single_hop_native": f"{small_nat_tot}/{small_hops_tot}",
            "small_single_hop_cosine": f"{small_cos_tot}/{small_hops_tot}",
            "large_single_hop_native": f"{large_nat_tot}/{large_hops_tot}",
            "large_single_hop_native_pct": round(100.0 * p_nat, 3),
            "large_single_hop_cosine": f"{large_cos_tot}/{large_hops_tot}",
            "large_single_hop_cosine_pct": round(100.0 * p_cos, 3),
            "large_cosine_repairs": large_rep_tot,
            "large_cosine_breaks": large_brk_tot,
            "large_cosine_net_hops": large_rep_tot - large_brk_tot,
            "large_remaining_hop_errors_after_cosine": large_hops_tot - large_cos_tot,
            "implied_24hop_family_survival_native_indep": round(p_nat ** 24, 5),
            "implied_24hop_family_survival_cosine_indep": round(p_cos ** 24, 5),
            "per_seed": per_seed,
        },
        "y8b_status": {
            "gpu_scale_runs_completed": False,
            "frozen_memory_summary": {
                k: v for k, v in y8b_mem.items() if isinstance(v, (int, float, str, dict))
            } if isinstance(y8b_mem, dict) else str(y8b_mem)[:300],
        },
        "metrics_keys_verified": sorted(list(metrics.keys()))[:12],
    }


# ---------------------------------------------------------------------------
# Part B: Empirical verification of Theorem 1 (d^(3/2) AdamW Logit Shock)
# ---------------------------------------------------------------------------
def verify_theorem1_logit_shock() -> dict:
    """
    Directly measures the exact first-step AdamW logit perturbation |Delta s|
    for AvendiY7Executor's bilinear scorer s(i,j) = (W_Q e_i)^T (W_K e_j) / sqrt(d)
    as width d scales across {16, 32, 64, 128, 256} under:
      (a) Standard AdamW (constant eta=1e-3) -> predicts slope ~ 1.50 (d^(3/2))
      (b) Theorem-1 Scale-Invariant AdamW (eta_W = eta0 * (16/d)^(3/2), eta_E = eta0 * (16/d)^(1/2)) -> predicts slope ~ 0.00 (O(1))
    """
    eta0 = 1e-3
    d0 = 16
    widths = [16, 32, 64, 128, 256]
    std_deltas = []
    mup_deltas = []

    for d in widths:
        rng = random.Random(1000 + d)
        # PyTorch exact init: E ~ N(0, 1), W_Q, W_K ~ U(-1/sqrt(d), 1/sqrt(d))
        e0 = [rng.gauss(0.0, 1.0) for _ in range(d)]
        e1 = [rng.gauss(0.0, 1.0) for _ in range(d)]
        lim = 1.0 / math.sqrt(d)
        Wq = [[rng.uniform(-lim, lim) for _ in range(d)] for _ in range(d)]
        Wk = [[rng.uniform(-lim, lim) for _ in range(d)] for _ in range(d)]

        q = matvec(Wq, e0)
        k = matvec(Wk, e1)
        inv_sqrt_d = 1.0 / math.sqrt(d)
        s_init = dot(q, k) * inv_sqrt_d

        # Loss L = -s(e0, e1) => dL/ds = -1
        # dL/dW_Q = -(1/sqrt(d)) k e0^T, dL/dW_K = -(1/sqrt(d)) q e1^T
        # dL/de0  = -(1/sqrt(d)) W_Q^T k, dL/de1 = -(1/sqrt(d)) W_K^T q
        # In step 1 of AdamW (m=g, v=g^2), update is EXACTLY -eta * sign(g) = +eta * sign(-g)!
        sign_k = [1.0 if x >= 0 else -1.0 for x in k]
        sign_q = [1.0 if x >= 0 else -1.0 for x in q]
        sign_e0 = [1.0 if x >= 0 else -1.0 for x in e0]
        sign_e1 = [1.0 if x >= 0 else -1.0 for x in e1]

        g_e0_neg = matTvec(Wq, k)
        g_e1_neg = matTvec(Wk, q)
        sign_ge0 = [1.0 if x >= 0 else -1.0 for x in g_e0_neg]
        sign_ge1 = [1.0 if x >= 0 else -1.0 for x in g_e1_neg]

        # Standard AdamW step (eta_W = eta0, eta_E = eta0)
        e0_std = [a + eta0 * s for a, s in zip(e0, sign_ge0)]
        e1_std = [a + eta0 * s for a, s in zip(e1, sign_ge1)]
        # (Wq + eta0 * sign_k @ sign_e0^T) @ e0_std = Wq @ e0_std + eta0 * dot(sign_e0, e0_std) * sign_k
        c0_std = dot(sign_e0, e0_std)
        c1_std = dot(sign_e1, e1_std)
        q_std = [a + eta0 * c0_std * sk for a, sk in zip(matvec(Wq, e0_std), sign_k)]
        k_std = [a + eta0 * c1_std * sq for a, sq in zip(matvec(Wk, e1_std), sign_q)]
        ds_std = abs(dot(q_std, k_std) * inv_sqrt_d - s_init)
        std_deltas.append((d, ds_std))

        # Theorem-1 Scale-Invariant AdamW step: eta_W = eta0 * (d0/d)^1.5, eta_E = eta0 * (d0/d)^0.5
        eta_w = eta0 * ((d0 / d) ** 1.5)
        eta_e = eta0 * ((d0 / d) ** 0.5)
        e0_mup = [a + eta_e * s for a, s in zip(e0, sign_ge0)]
        e1_mup = [a + eta_e * s for a, s in zip(e1, sign_ge1)]
        c0_mup = dot(sign_e0, e0_mup)
        c1_mup = dot(sign_e1, e1_mup)
        q_mup = [a + eta_w * c0_mup * sk for a, sk in zip(matvec(Wq, e0_mup), sign_k)]
        k_mup = [a + eta_w * c1_mup * sq for a, sq in zip(matvec(Wk, e1_mup), sign_q)]
        ds_mup = abs(dot(q_mup, k_mup) * inv_sqrt_d - s_init)
        mup_deltas.append((d, ds_mup))

    def log_log_slope(pts: list[tuple[int, float]]) -> float:
        xs = [math.log(p[0]) for p in pts]
        ys = [math.log(max(1e-12, p[1])) for p in pts]
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        den = sum((x - mx) ** 2 for x in xs)
        return num / den

    slope_std = log_log_slope(std_deltas)
    slope_mup = log_log_slope(mup_deltas)

    # Extrapolation to Y8 exact widths: d=96 vs d=3091
    y8_ratio = (3091 / 96) ** 1.5
    return {
        "theorem": "Bilinear AdamW First-Order Logit Shock: Delta_s = (eta / sqrt(d)) * ||W_Q e_i||_1 * ||e_j||_1 = Theta(eta * d^(3/2))",
        "standard_adamw_deltas": {str(d): round(v, 5) for d, v in std_deltas},
        "mup_fixed_adamw_deltas": {str(d): round(v, 5) for d, v in mup_deltas},
        "empirical_log_log_slope_standard": round(slope_std, 4),
        "theoretical_slope_standard": 1.5,
        "empirical_log_log_slope_mup_fixed": round(slope_mup, 4),
        "theoretical_slope_mup_fixed": 0.0,
        "y8_width_3091_vs_96_shock_multiplier": round(y8_ratio, 2),
    }


# ---------------------------------------------------------------------------
# Part C: Exact AvendiY7Executor Pure-Python Replica + Controlled Interventions
# ---------------------------------------------------------------------------
VOCAB_SIZE = 20


def build_dataset(seed: int, n_train: int = 160, n_confirm_families: int = 32):
    """
    Builds structured multi-hop graph-traversal episodes matching Y8's categorical executor:
    - Each episode has a query entity q0, a gold chain q0 -> q1 -> ... -> qH (depth H in {2, 3, 4}),
      plus distractor edges (u -> v) with distinct keys u != gold keys along the path.
    - Each confirmation family has 4 cases (depths 2, 3, 4, 3) sharing an entity permutation;
      all-or-nothing family accuracy requires all 4 cases correct (matching Y8's strict family metric).
    """
    rng = random.Random(seed * 9973 + 17)

    def make_episode(depth: int, fam_id: str, case_id: str) -> dict:
        # Sample chain of depth+1 distinct entities + 4 distractor edges
        nodes = rng.sample(range(VOCAB_SIZE), depth + 1)
        chain_edges = [(nodes[t], nodes[t + 1]) for t in range(depth)]
        used_keys = set(nodes[:-1])
        avail_keys = [e for e in range(VOCAB_SIZE) if e not in used_keys]
        distractor_keys = rng.sample(avail_keys, 4)
        distractors = []
        for dk in distractor_keys:
            dv = rng.choice([e for e in range(VOCAB_SIZE) if e != dk])
            distractors.append((dk, dv))
        edges = chain_edges + distractors
        rng.shuffle(edges)
        gold_edge_indices = []
        for u, v in chain_edges:
            gold_edge_indices.append(edges.index((u, v)))
        return {
            "family_id": fam_id,
            "case_id": case_id,
            "query": nodes[0],
            "depth": depth,
            "chain": nodes,
            "gold": nodes[-1],
            "edges": edges,
            "gold_edge_indices": gold_edge_indices,
        }

    train_eps = [make_episode(rng.choice([2, 3, 4]), f"tr_{i}", f"tr_{i}") for i in range(n_train)]
    confirm_eps = []
    for fi in range(n_confirm_families):
        fam_id = f"fam_{fi:03d}"
        for ci, depth in enumerate((2, 3, 4, 3)):
            confirm_eps.append(make_episode(depth, fam_id, f"{fam_id}_c{ci}"))
    return train_eps, confirm_eps


class PurePythonY7Executor:
    """Exact mathematical replica of AvendiY7Executor (categorical arch)."""

    def __init__(self, vocab_size: int, width: int, seed: int):
        self.V = vocab_size
        self.d = width
        rng = random.Random(seed * 131 + width)
        # Exact PyTorch nn.Embedding + nn.Linear Kaiming Uniform init
        self.E = [[rng.gauss(0.0, 1.0) for _ in range(width)] for _ in range(vocab_size)]
        lim = 1.0 / math.sqrt(width)
        self.Wq = [[rng.uniform(-lim, lim) for _ in range(width)] for _ in range(width)]
        self.Wk = [[rng.uniform(-lim, lim) for _ in range(width)] for _ in range(width)]

        # AdamW state
        self.mE = [[0.0] * width for _ in range(vocab_size)]
        self.vE = [[0.0] * width for _ in range(vocab_size)]
        self.mWq = [[0.0] * width for _ in range(width)]
        self.vWq = [[0.0] * width for _ in range(width)]
        self.mWk = [[0.0] * width for _ in range(width)]
        self.vWk = [[0.0] * width for _ in range(width)]
        self.step_count = 0

    def _state_emb(self, cur_dist: list[float]) -> list[float]:
        d = self.d
        out = [0.0] * d
        for idx, prob in enumerate(cur_dist):
            if prob > 1e-12:
                row = self.E[idx]
                for j in range(d):
                    out[j] += prob * row[j]
        return out

    def forward_step(
        self,
        cur_dist: list[float],
        edges: list[tuple[int, int]],
        mode: str = "native",
        alpha: float = 1.0,
        k_cache: list[list[float]] | None = None,
    ):
        cur_e = self._state_emb(cur_dist)
        q = matvec(self.Wq, cur_e)
        if k_cache is None:
            k_list = [matvec(self.Wk, self.E[u]) for u, _ in edges]
        else:
            k_list = k_cache

        inv_sqrt_d = 1.0 / math.sqrt(self.d)
        raw_scores = [dot(q, kv) * inv_sqrt_d for kv in k_list]

        if mode == "native":
            scores = raw_scores
        elif mode == "temp_only":
            scores = [alpha * s for s in raw_scores]
        elif mode == "cosine":
            qn = max(1e-9, vec_norm(q))
            scores = [alpha * (dot(q, kv) / (qn * max(1e-9, vec_norm(kv)))) for kv in k_list]
        else:
            raise ValueError(mode)

        attn = softmax(scores)
        nxt = [0.0] * self.V
        for a, (_, v) in zip(attn, edges):
            nxt[v] += a
        return cur_e, q, k_list, raw_scores, scores, attn, nxt

    def train_batch(
        self,
        batch: list[dict],
        lr_w: float,
        lr_e: float,
        weight_decay: float = 0.01,
    ) -> float:
        """Exact BPTT through multi-hop categorical soft-state rollout with endpoint NLL loss."""
        d = self.d
        V = self.V
        inv_sqrt_d = 1.0 / math.sqrt(d)

        gE = [[0.0] * d for _ in range(V)]
        gWq = [[0.0] * d for _ in range(d)]
        gWk = [[0.0] * d for _ in range(d)]
        total_loss = 0.0
        bsz = len(batch)

        # Precompute K_all = Wk @ E[u] for all entities once per batch (massive speedup!)
        K_all = [matvec(self.Wk, self.E[u]) for u in range(V)]

        for ep in batch:
            edges = ep["edges"]
            depth = ep["depth"]
            gold = ep["gold"]
            k_list = [K_all[u] for u, _ in edges]

            cur = [0.0] * V
            cur[ep["query"]] = 1.0
            trace = []
            for _ in range(depth):
                cur_e, q, _, _, scores, attn, nxt = self.forward_step(cur, edges, mode="native", k_cache=k_list)
                trace.append((cur, cur_e, q, attn, nxt))
                cur = nxt

            p_gold = max(1e-7, cur[gold])
            total_loss += -math.log(p_gold)

            # Backward pass: dL/dcur_final (only entry `gold` is nonzero: -1 / (bsz * p_gold))
            d_nxt = [0.0] * V
            d_nxt[gold] = -1.0 / (bsz * p_gold)

            for t in range(depth - 1, -1, -1):
                cur_t, cur_e_t, q_t, attn_t, _ = trace[t]
                # nxt[v] = sum_{m: dst_m=v} attn[m] => dL/dattn[m] = d_nxt[dst_m]
                d_attn = [d_nxt[v] for _, v in edges]
                # Softmax Jacobian: d_s[m] = attn[m] * (d_attn[m] - sum_j attn[j]*d_attn[j])
                dot_aa = dot(attn_t, d_attn)
                d_scores = [a * (da - dot_aa) for a, da in zip(attn_t, d_attn)]

                # scores[m] = dot(q_t, k_list[m]) * inv_sqrt_d
                d_q = [0.0] * d
                for m, (u, _) in enumerate(edges):
                    ds = d_scores[m] * inv_sqrt_d
                    if ds == 0.0:
                        continue
                    kv = k_list[m]
                    eu = self.E[u]
                    for i in range(d):
                        d_q[i] += ds * kv[i]
                        # dL/dk_m[i] = ds * q_t[i] => gWk[i][j] += (ds * q_t[i]) * E[u][j]
                        dq_i = ds * q_t[i]
                        row_gwk = gWk[i]
                        for j in range(d):
                            row_gwk[j] += dq_i * eu[j]
                    # dL/dE[u] += Wk^T @ (ds * q_t)
                    d_eu = matTvec(self.Wk, [ds * qi for qi in q_t])
                    row_geu = gE[u]
                    for j in range(d):
                        row_geu[j] += d_eu[j]

                # q_t = Wq @ cur_e_t => gWq += d_q @ cur_e_t^T, d_cur_e = Wq^T @ d_q
                for i in range(d):
                    dqi = d_q[i]
                    if dqi != 0.0:
                        row_gwq = gWq[i]
                        for j in range(d):
                            row_gwq[j] += dqi * cur_e_t[j]
                d_cur_e = matTvec(self.Wq, d_q)

                # cur_e_t = sum_idx cur_t[idx] * E[idx]
                d_cur = [0.0] * V
                for idx, prob in enumerate(cur_t):
                    if prob > 1e-12:
                        row_ge = gE[idx]
                        for j in range(d):
                            row_ge[j] += prob * d_cur_e[j]
                    if t > 0:
                        d_cur[idx] = dot(self.E[idx], d_cur_e)
                d_nxt = d_cur

        # Exact AdamW parameter update
        self.step_count += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - (b1 ** self.step_count)
        bc2 = 1.0 - (b2 ** self.step_count)

        def adamw_update(P, G, M, Vm, lr):
            for i in range(len(P)):
                pi, gi, mi, vi = P[i], G[i], M[i], Vm[i]
                for j in range(len(pi)):
                    g = gi[j]
                    m_new = b1 * mi[j] + (1.0 - b1) * g
                    v_new = b2 * vi[j] + (1.0 - b2) * g * g
                    mi[j] = m_new
                    vi[j] = v_new
                    m_hat = m_new / bc1
                    v_hat = v_new / bc2
                    pi[j] = pi[j] * (1.0 - lr * weight_decay) - lr * m_hat / (math.sqrt(v_hat) + eps)

        adamw_update(self.E, gE, self.mE, self.vE, lr_e)
        adamw_update(self.Wq, gWq, self.mWq, self.vWq, lr_w)
        adamw_update(self.Wk, gWk, self.mWk, self.vWk, lr_w)
        return total_loss / bsz

    def evaluate_episode(self, ep: dict, intervention: str) -> dict:
        edges = ep["edges"]
        depth = ep["depth"]
        gold_edges = ep["gold_edge_indices"]
        k_list = [matvec(self.Wk, self.E[u]) for u, _ in edges]

        cur = [0.0] * self.V
        cur[ep["query"]] = 1.0

        first_wrong_transition = -1
        hop0_rank = -1
        hop0_margin = 0.0
        min_margin = 1e9
        argmax_changed_vs_native = 0
        soft_transport_leak_step0 = 0.0

        for t in range(depth):
            gold_e_idx = gold_edges[t]
            if intervention == "native":
                _, _, _, raw_scores, scores, attn, nxt = self.forward_step(cur, edges, "native", 1.0, k_list)
            elif intervention.startswith("temp_"):
                alpha = float(intervention.split("_")[1])
                _, _, _, raw_scores, scores, attn, nxt = self.forward_step(cur, edges, "temp_only", alpha, k_list)
            elif intervention.startswith("cosine_"):
                tau = float(intervention.split("_")[1])
                _, _, _, raw_scores, scores, attn, nxt = self.forward_step(cur, edges, "cosine", tau, k_list)
            elif intervention == "first_edge_gold_oracle":
                _, _, _, raw_scores, scores, attn, nxt = self.forward_step(cur, edges, "native", 1.0, k_list)
                if t == 0:
                    # Replace ONLY step 0 with gold edge; hops 1..H-1 are completely unassisted!
                    attn = [1.0 if m == gold_e_idx else 0.0 for m in range(len(edges))]
                    nxt = [0.0] * self.V
                    nxt[edges[gold_e_idx][1]] = 1.0
            elif intervention == "every_step_oracle":
                _, _, _, raw_scores, scores, attn, nxt = self.forward_step(cur, edges, "native", 1.0, k_list)
                attn = [1.0 if m == gold_e_idx else 0.0 for m in range(len(edges))]
                nxt = [0.0] * self.V
                nxt[edges[gold_e_idx][1]] = 1.0
            else:
                raise ValueError(intervention)

            # Check argmax invariance on current step's scores vs raw_scores
            pred_edge = argmax(scores) if intervention not in ("first_edge_gold_oracle", "every_step_oracle") else (
                gold_e_idx if (intervention == "every_step_oracle" or t == 0) else argmax(scores)
            )
            if intervention.startswith("temp_"):
                if argmax(scores) != argmax(raw_scores):
                    argmax_changed_vs_native += 1

            # Rank (1 = best) and margin of gold edge under active scores
            gold_sc = scores[gold_e_idx]
            rank = 1 + sum(1 for m, sc in enumerate(scores) if m != gold_e_idx and sc > gold_sc)
            best_other = max(sc for m, sc in enumerate(scores) if m != gold_e_idx)
            margin = gold_sc - best_other
            if t == 0:
                hop0_rank = rank
                hop0_margin = margin
                soft_transport_leak_step0 = 1.0 - attn[gold_e_idx]
            if margin < min_margin:
                min_margin = margin

            if pred_edge != gold_e_idx and first_wrong_transition == -1:
                first_wrong_transition = t

            cur = nxt

        pred_final = argmax(cur)
        return {
            "family_id": ep["family_id"],
            "case_id": ep["case_id"],
            "depth": depth,
            "gold": ep["gold"],
            "pred": pred_final,
            "final_correct": pred_final == ep["gold"],
            "first_wrong_transition": first_wrong_transition,
            "hop0_correct_edge_rank": hop0_rank,
            "hop0_correct_edge_margin": round(hop0_margin, 5),
            "min_hop_margin": round(min_margin, 5),
            "soft_transport_leak_step0": round(soft_transport_leak_step0, 5),
            "argmax_changed_vs_native_same_state": argmax_changed_vs_native,
        }


def run_controlled_scaling_experiment() -> tuple[dict, list[dict]]:
    seeds = [7, 19, 41]
    d_small = 16
    d_wide = 96  # 6x width -> 6^1.5 = 14.7x AdamW logit shock, ~20,352 vs 832 params (24.5x params)
    base_lr = 4e-3
    n_updates = 140
    batch_size = 4

    interventions_full = [
        "native",
        "cosine_1.0",
        "cosine_8.0",
        "temp_0.25",
        "temp_0.5",
        "temp_2.0",
        "temp_4.0",
        "temp_8.0",
        "first_edge_gold_oracle",
        "every_step_oracle",
    ]

    all_rows: list[dict] = []
    arm_summaries = {}

    for model_arm in ("small_native", "wide_native", "wide_mup_fixed"):
        width = d_small if model_arm == "small_native" else d_wide
        if model_arm == "wide_mup_fixed":
            lr_w = base_lr * ((d_small / d_wide) ** 1.5)
            lr_e = base_lr * ((d_small / d_wide) ** 0.5)
        else:
            lr_w = base_lr
            lr_e = base_lr

        interv_list = interventions_full if model_arm in ("small_native", "wide_native") else ["native", "cosine_8.0", "temp_4.0"]
        train_losses_by_seed = {}

        for seed in seeds:
            train_eps, confirm_eps = build_dataset(seed=seed, n_train=160, n_confirm_families=32)
            model = PurePythonY7Executor(VOCAB_SIZE, width, seed=seed)
            rng_batch = random.Random(seed * 777 + 13)
            losses = []
            for upd in range(n_updates):
                batch = [train_eps[rng_batch.randrange(len(train_eps))] for _ in range(batch_size)]
                loss = model.train_batch(batch, lr_w=lr_w, lr_e=lr_e, weight_decay=0.01)
                if upd in (0, 34, 69, 104, n_updates - 1):
                    losses.append(round(loss, 4))
            train_losses_by_seed[str(seed)] = losses

            for interv in interv_list:
                for ep in confirm_eps:
                    res = model.evaluate_episode(ep, interv)
                    res["seed"] = seed
                    res["model_arm"] = model_arm
                    res["width"] = width
                    res["intervention"] = interv
                    all_rows.append(res)

        arm_summaries[model_arm] = {
            "width": width,
            "param_count": VOCAB_SIZE * width + 2 * width * width,
            "lr_w": round(lr_w, 7),
            "lr_e": round(lr_e, 7),
            "train_loss_checkpoints": train_losses_by_seed,
        }

    # Aggregate metrics & paired rescues/regressions vs native
    grouped = defaultdict(list)
    for r in all_rows:
        grouped[(r["model_arm"], r["intervention"])].append(r)

    eval_summary = {}
    for (arm, interv), rows in sorted(grouped.items()):
        # Family all-or-nothing accuracy (32 families/seed * 3 seeds = 96 families)
        fam_ok = defaultdict(lambda: True)
        for r in rows:
            fam_ok[(r["seed"], r["family_id"])] &= bool(r["final_correct"])
        n_fam = len(fam_ok)
        fam_solved = sum(1 for v in fam_ok.values() if v)
        case_solved = sum(1 for r in rows if r["final_correct"])
        first_wrong_dist = Counter(r["first_wrong_transition"] for r in rows)
        hop0_ok = sum(1 for r in rows if r["hop0_correct_edge_rank"] == 1)
        mean_hop0_rank = sum(r["hop0_correct_edge_rank"] for r in rows) / len(rows)
        mean_hop0_margin = sum(r["hop0_correct_edge_margin"] for r in rows) / len(rows)
        mean_leak0 = sum(r["soft_transport_leak_step0"] for r in rows) / len(rows)
        argmax_changes = sum(r["argmax_changed_vs_native_same_state"] for r in rows)

        # Paired rescues / regressions vs native of the same model_arm
        native_map = {(r["seed"], r["case_id"]): r["final_correct"] for r in grouped[(arm, "native")]}
        rescues = sum(1 for r in rows if (not native_map[(r["seed"], r["case_id"])]) and r["final_correct"])
        regressions = sum(1 for r in rows if native_map[(r["seed"], r["case_id"])] and (not r["final_correct"]))

        # Family-level paired rescues / regressions
        nat_fam = defaultdict(lambda: True)
        for r in grouped[(arm, "native")]:
            nat_fam[(r["seed"], r["family_id"])] &= bool(r["final_correct"])
        fam_rescues = sum(1 for k, v in fam_ok.items() if (not nat_fam[k]) and v)
        fam_regressions = sum(1 for k, v in fam_ok.items() if nat_fam[k] and (not v))

        eval_summary[f"{arm}__{interv}"] = {
            "families_solved": fam_solved,
            "families_total": n_fam,
            "family_acc_pct": round(100.0 * fam_solved / n_fam, 2),
            "cases_solved": case_solved,
            "cases_total": len(rows),
            "case_acc_pct": round(100.0 * case_solved / len(rows), 2),
            "hop0_top1_acc_pct": round(100.0 * hop0_ok / len(rows), 2),
            "mean_hop0_rank": round(mean_hop0_rank, 3),
            "mean_hop0_margin": round(mean_hop0_margin, 3),
            "mean_soft_transport_leak_step0": round(mean_leak0, 4),
            "first_wrong_transition_counts": {str(k): int(v) for k, v in sorted(first_wrong_dist.items())},
            "case_rescues_vs_native": rescues,
            "case_regressions_vs_native": regressions,
            "family_rescues_vs_native": fam_rescues,
            "family_regressions_vs_native": fam_regressions,
            "temp_same_state_argmax_changes": argmax_changes,
        }

    return {"arms": arm_summaries, "evaluations": eval_summary}, all_rows


def main():
    t0 = time.time()
    print("[P1] Auditing pinned Y8 & Y8B owner records...")
    y8_audit = audit_y8_owner_artifacts()

    print("[P1] Proving & empirically verifying Theorem 1 (Bilinear AdamW d^(3/2) Logit Shock)...")
    thm1 = verify_theorem1_logit_shock()

    print("[P1] Running exact pure-Python AvendiY7Executor replica + all 5 interventions + muP fix...")
    replica_summary, all_rows = run_controlled_scaling_experiment()

    per_case_path = OUT_DIR / "p1_per_case.jsonl"
    with per_case_path.open("w") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")

    summary = {
        "problem": "P1_Y8_SCALING_FAILURE",
        "elapsed_seconds": round(time.time() - t0, 2),
        "y8_owner_audit": y8_audit,
        "theorem1_bilinear_adamw_logit_shock": thm1,
        "replica_experiment": replica_summary,
        "per_case_jsonl_rows": len(all_rows),
    }
    (OUT_DIR / "p1_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n[P1 DONE in {summary['elapsed_seconds']}s] Saved {len(all_rows)} rows to {per_case_path}")
    print("\n--- Y8 Owner Audit ---")
    print(json.dumps(y8_audit["reproduced_y8_counts"], indent=2))
    print("\n--- Theorem 1 Logit Shock ---")
    print(json.dumps(thm1, indent=2))
    print("\n--- Replica Experiment Key Evaluations ---")
    for k, v in replica_summary["evaluations"].items():
        print(
            f"  {k:38s} | fam={v['families_solved']:2d}/{v['families_total']} ({v['family_acc_pct']:5.1f}%) "
            f"| case={v['cases_solved']:3d}/{v['cases_total']} ({v['case_acc_pct']:5.1f}%) "
            f"| hop0_top1={v['hop0_top1_acc_pct']:5.1f}% | leak0={v['mean_soft_transport_leak_step0']:.3f} "
            f"| rescue/reg={v['case_rescues_vs_native']:3d}/{v['case_regressions_vs_native']:2d} "
            f"| argmax_chg={v['temp_same_state_argmax_changes']}"
        )


if __name__ == "__main__":
    main()
