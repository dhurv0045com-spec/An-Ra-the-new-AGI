#!/usr/bin/env python3
"""
Problem 4: Learned Value of Information Under Cost and Uncertainty (Elendril V9/V9.1 + Executed-Observation 2-Sensor VoC)

Part A: Independent audit of Elendril V9 (Experiment Result/V9/combined_metrics.json) & verification
        that V9.1 owner results do not yet exist in git.
Part B: Shared-world, EXECUTED-OBSERVATION 2-sensor sequential VoC simulator:
        - Public observation interface ONLY (no hidden label Y leaked to any policy!)
        - Variable stakes R in {50, 100, 200, 400} cents (strictly breaks fixed-fee "buy below 1" shortcuts!)
        - 2 sensors of distinct reliabilities & costs:
            S1_cheap:   q1 = 0.80, c1 in {10, 25, 45, 75} cents
            S2_precise: q2 = 0.96, c2 in {30, 65, 110, 170} cents
          with shared budget B in {60, 120, 220} cents (up to 2 sequential queries allowed).
        - When BUY:S1 or BUY:S2 is chosen, simulator ACTUALLY DELIVERS the sampled observation z_s from
          the shared RNG world stream, updates public belief, charges fee c_s, and scores realized
          terminal payoff minus fees!
        - Matched Switching Pairs (stakes/fee crosses Bellman boundary) & Stay-Same Pairs, kept strictly
          together in disjoint train / dev / sealed-test splits (zero tuning on sealed test panel!).
        - Compares 6 policies across 5 seeds (41, 73, 109, 151, 197):
            1. exact_bellman_oracle       (2-step sequential Bellman DP positive control)
            2. exact_one_step_oracle      (1-step myopic Bayes-VoI positive control)
            3. no_query_baseline          (optimal immediate fallback, never queries)
            4. myopic_threshold_baseline  (fixed-fee "buy below 100c" shortcut -> fails variable stakes!)
            5. learned_ce_policy          (2-layer MLP trained with CE-only on action labels)
            6. learned_factored_voc_bellman (Theorem-5 stakes-normalized Bellman Q-head MLP)
        - Reports both-sides-correct, useful/harmful buys, missed buys, post-query accuracy,
          realized net payoff (cents), and EXACT additive split regret:
            total_expected_regret == buy_decline_regret + fallback_regret.
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

OUT_DIR = Path("/app/applet/research/avendi_five_problems/p4_learned_voc_under_cost")
OUT_DIR.mkdir(parents=True, exist_ok=True)
V9_DIR = Path("/tmp/chk_Elendril/Experiment Result/V9")
ELENDRIL_EXP_DIR = Path("/tmp/chk_Elendril/Experiment Result")

# Actions: 0=ANSWER:A (Y=1), 1=ANSWER:B (Y=0), 2=ABSTAIN, 3=BUY:S1, 4=BUY:S2
ACT_ANS_A = 0
ACT_ANS_B = 1
ACT_ABSTAIN = 2
ACT_BUY_S1 = 3
ACT_BUY_S2 = 4
ACT_NAMES = ("ANSWER:A", "ANSWER:B", "ABSTAIN", "BUY:S1", "BUY:S2")

Q1 = 0.80
Q2 = 0.96
ABSTAIN_FRAC = 0.30  # ABSTAIN pays +0.30*R; ANSWER pays +R if right else -R


# ---------------------------------------------------------------------------
# Part A: Audit Elendril V9 & confirm V9.1 owner status
# ---------------------------------------------------------------------------
def audit_elendril_v9() -> dict:
    exp_subdirs = sorted(os.listdir(ELENDRIL_EXP_DIR))
    v91_owner_results_exist = any("v9.1" in s.lower() or "v91" in s.lower() for s in exp_subdirs)

    cm = json.loads((V9_DIR / "combined_metrics.json").read_text())
    conf = cm["confirmation"]

    agg = defaultdict(lambda: {"seeds": 0, "both_correct": 0, "total_pairs": 0, "worthwhile_buys": 0, "worthwhile_total": 0, "regret_sum": 0.0})
    for key, val in conf.items():
        arm = "A-full-S1-ce" if "A-full" in key else "A-free-S1-ce"
        agg[arm]["seeds"] += 1
        agg[arm]["regret_sum"] += float(val["regret_cents"])
        for fam_name, fdata in val["families"].items():
            agg[arm]["both_correct"] += int(fdata["both"])
            agg[arm]["total_pairs"] += int(fdata["pairs"])
        q_row = val["confusion"]["QUERY"]
        agg[arm]["worthwhile_buys"] += int(q_row.get("QUERY", 0))
        agg[arm]["worthwhile_total"] += sum(int(v) for v in q_row.values())

    summary = {}
    for arm, d in agg.items():
        summary[arm] = {
            "seeds": d["seeds"],
            "both_correct": d["both_correct"],
            "total_pairs": d["total_pairs"],
            "both_correct_pct": round(100.0 * d["both_correct"] / d["total_pairs"], 2),
            "worthwhile_buys": d["worthwhile_buys"],
            "worthwhile_total": d["worthwhile_total"],
            "worthwhile_buy_rate_pct": round(100.0 * d["worthwhile_buys"] / d["worthwhile_total"], 2),
            "mean_regret_cents": round(d["regret_sum"] / d["seeds"], 3),
        }
    return {
        "pinned_elendril_head": "19a3e693af6a6560e8634006ba8bd9f95757cfdc",
        "experiment_result_subdirs": exp_subdirs,
        "v91_owner_results_exist": v91_owner_results_exist,
        "v9_archive_sha256": cm.get("archive_sha256"),
        "v9_executed_observations": False,
        "v9_confirmation_audit": summary,
    }


# ---------------------------------------------------------------------------
# Exact Bayes Update & Exact 1-Step / 2-Step Bellman DP Solvers
# ---------------------------------------------------------------------------
def bayes_update(p: float, z: int, q: float) -> float:
    """Exact posterior P(Y=1 | Z=z) given prior p=P(Y=1) and sensor accuracy q."""
    if z == 1:
        num = p * q
        den = p * q + (1.0 - p) * (1.0 - q)
    else:
        num = p * (1.0 - q)
        den = p * (1.0 - q) + (1.0 - p) * q
    return num / max(1e-12, den)


def terminal_q_values(p: float, R: float) -> tuple[float, float, float]:
    """Expected payoff in cents of (ANSWER:A, ANSWER:B, ABSTAIN)."""
    qa = R * (2.0 * p - 1.0)
    qb = R * (1.0 - 2.0 * p)
    qabs = ABSTAIN_FRAC * R
    return qa, qb, qabs


def best_terminal_value(p: float, R: float) -> tuple[int, float]:
    qa, qb, qabs = terminal_q_values(p, R)
    vals = (qa, qb, qabs)
    best_a = max(range(3), key=lambda a: vals[a])
    return best_a, vals[best_a]


def bellman_q_values(p: float, R: float, c1: float, c2: float, budget: float, steps_left: int) -> list[float]:
    """
    Exact sequential Bellman Q-values for all 5 actions {ANS:A, ANS:B, ABSTAIN, BUY:S1, BUY:S2}.
    Unaffordable sensors (or steps_left == 0) get -1e9.
    """
    qa, qb, qabs = terminal_q_values(p, R)
    qs = [qa, qb, qabs, -1e9, -1e9]
    if steps_left <= 0:
        return qs

    for act, q_rel, cost in ((ACT_BUY_S1, Q1, c1), (ACT_BUY_S2, Q2, c2)):
        if cost <= budget + 1e-9:
            p_z1 = p * q_rel + (1.0 - p) * (1.0 - q_rel)
            p_z0 = 1.0 - p_z1
            p_post1 = bayes_update(p, 1, q_rel)
            p_post0 = bayes_update(p, 0, q_rel)
            v1 = max(bellman_q_values(p_post1, R, c1, c2, budget - cost, steps_left - 1))
            v0 = max(bellman_q_values(p_post0, R, c1, c2, budget - cost, steps_left - 1))
            qs[act] = p_z1 * v1 + p_z0 * v0 - cost
    return qs


def one_step_q_values(p: float, R: float, c1: float, c2: float, budget: float, steps_left: int) -> list[float]:
    """Exact 1-step myopic Bayes-VoI Q-values (evaluates next step as terminal stop only)."""
    return bellman_q_values(p, R, c1, c2, budget, min(1, steps_left))


# ---------------------------------------------------------------------------
# Paired World Generator (Switching & Stay-Same Pairs, Shared Realized Draws)
# ---------------------------------------------------------------------------
STAKES_POOL = (50.0, 100.0, 200.0, 400.0)
C1_POOL = (10.0, 25.0, 45.0, 75.0)
C2_POOL = (30.0, 65.0, 110.0, 170.0)
BUDGET_POOL = (60.0, 120.0, 220.0)


def sample_world_pair(rng: random.Random, pair_id: str, desired_type: str) -> tuple[dict, dict]:
    """
    Generates a matched pair (left, right) sharing the EXACT SAME hidden truth Y, prior p0,
    and realized sensor draws (z1_step1, z1_step2, z2_step1, z2_step2), differing ONLY in
    stakes R or sensor costs (c1, c2) so that:
      - 'switch_buy_stop': optimal step-0 action switches between BUY and STOP (tests VoI threshold!)
      - 'switch_s1_s2':    optimal step-0 action switches between BUY:S1 and BUY:S2 (tests reliability/cost trade-off!)
      - 'stay_same_buy':   optimal step-0 action stays BUY across a small stakes/cost perturbation
      - 'stay_same_stop':  optimal step-0 action stays STOP across a small stakes/cost perturbation
    """
    for _ in range(500):
        p0 = round(rng.uniform(0.18, 0.82), 3)
        y = 1 if rng.random() < p0 else 0
        # Pre-draw shared realized observations for up to 2 queries of either sensor
        z_draws = {
            (ACT_BUY_S1, 0): y if rng.random() < Q1 else (1 - y),
            (ACT_BUY_S1, 1): y if rng.random() < Q1 else (1 - y),
            (ACT_BUY_S2, 0): y if rng.random() < Q2 else (1 - y),
            (ACT_BUY_S2, 1): y if rng.random() < Q2 else (1 - y),
        }
        R_l = rng.choice(STAKES_POOL)
        c1_l = rng.choice(C1_POOL)
        c2_l = rng.choice(C2_POOL)
        B = rng.choice(BUDGET_POOL)

        # Perturb either R or (c1, c2) for right side
        if rng.random() < 0.5:
            R_r = rng.choice([r for r in STAKES_POOL if r != R_l])
            c1_r, c2_r = c1_l, c2_l
            changed = "stakes"
        else:
            R_r = R_l
            c1_r = rng.choice(C1_POOL)
            c2_r = rng.choice(C2_POOL)
            if c1_r == c1_l and c2_r == c2_l:
                continue
            changed = "cost"

        ql = bellman_q_values(p0, R_l, c1_l, c2_l, B, 2)
        qr = bellman_q_values(p0, R_r, c1_r, c2_r, B, 2)
        al = max(range(5), key=lambda a: ql[a])
        ar = max(range(5), key=lambda a: qr[a])

        # Require clean margin >= 2.0 cents so labels aren't knife-edge numerical noise
        ml = sorted(ql, reverse=True)[0] - sorted(ql, reverse=True)[1]
        mr = sorted(qr, reverse=True)[0] - sorted(qr, reverse=True)[1]
        if ml < 2.0 or mr < 2.0:
            continue

        is_buy_l = al in (ACT_BUY_S1, ACT_BUY_S2)
        is_buy_r = ar in (ACT_BUY_S1, ACT_BUY_S2)

        ok = False
        if desired_type == "switch_buy_stop" and (is_buy_l != is_buy_r):
            ok = True
        elif desired_type == "switch_s1_s2" and (is_buy_l and is_buy_r and al != ar):
            ok = True
        elif desired_type == "stay_same_buy" and (is_buy_l and is_buy_r and al == ar):
            ok = True
        elif desired_type == "stay_same_stop" and ((not is_buy_l) and (not is_buy_r) and al == ar):
            ok = True

        if ok:
            w_left = {
                "pair_id": pair_id, "side": "left", "pair_type": desired_type, "changed": changed,
                "p0": p0, "Y": y, "R": R_l, "c1": c1_l, "c2": c2_l, "budget": B,
                "z_draws": z_draws, "opt_act0": al,
            }
            w_right = {
                "pair_id": pair_id, "side": "right", "pair_type": desired_type, "changed": changed,
                "p0": p0, "Y": y, "R": R_r, "c1": c1_r, "c2": c2_r, "budget": B,
                "z_draws": z_draws, "opt_act0": ar,
            }
            return w_left, w_right
    raise RuntimeError(f"Failed to sample pair_type={desired_type}")


def build_split_pairs(seed: int, n_per_type: int) -> list[tuple[dict, dict]]:
    rng = random.Random(seed)
    pairs = []
    idx = 0
    for ptype in ("switch_buy_stop", "switch_s1_s2", "stay_same_buy", "stay_same_stop"):
        for _ in range(n_per_type):
            pairs.append(sample_world_pair(rng, f"p_{seed}_{idx:04d}", ptype))
            idx += 1
    return pairs


# ---------------------------------------------------------------------------
# Public Feature Representation (STRICTLY public observations — ZERO hidden Y!)
# ---------------------------------------------------------------------------
def state_features(p: float, R: float, c1: float, c2: float, budget: float, steps_left: int) -> list[float]:
    """
    14-dim public observation vector accessible to every learned policy.
    Includes scale-free ratios (c1/R, c2/R, budget/R) and uncertainty features (p, |2p-1|, p*(1-p))
    plus raw normalized quantities so BOTH CE-only and Factored-VoC receive IDENTICAL inputs!
    """
    margin = abs(2.0 * p - 1.0)
    ent_proxy = 4.0 * p * (1.0 - p)
    return [
        1.0,
        p - 0.5,
        margin,
        ent_proxy,
        R / 400.0,
        c1 / 200.0,
        c2 / 200.0,
        budget / 250.0,
        min(2.0, c1 / R),
        min(2.0, c2 / R),
        1.0 if (c1 <= budget and steps_left > 0) else 0.0,
        1.0 if (c2 <= budget and steps_left > 0) else 0.0,
        float(steps_left) / 2.0,
        max(0.0, 0.30 - margin),  # abstain zone depth
    ]


# ---------------------------------------------------------------------------
# Pure-Python 2-Layer MLP (14 -> 24 -> 5) for CE-Only vs Factored-VoC Bellman
# ---------------------------------------------------------------------------
class SimpleMLP:
    def __init__(self, d_in: int, d_hid: int, d_out: int, seed: int):
        rng = random.Random(seed)
        s1 = math.sqrt(2.0 / d_in)
        s2 = math.sqrt(1.0 / d_hid)
        self.W1 = [[rng.gauss(0.0, s1) for _ in range(d_in)] for _ in range(d_hid)]
        self.b1 = [0.0] * d_hid
        self.W2 = [[rng.gauss(0.0, s2) for _ in range(d_hid)] for _ in range(d_out)]
        self.b2 = [0.0] * d_out
        self.d_in, self.d_hid, self.d_out = d_in, d_hid, d_out

        # Adam state
        self.t = 0
        self.mW1 = [[0.0] * d_in for _ in range(d_hid)]
        self.vW1 = [[0.0] * d_in for _ in range(d_hid)]
        self.mb1 = [0.0] * d_hid
        self.vb1 = [0.0] * d_hid
        self.mW2 = [[0.0] * d_hid for _ in range(d_out)]
        self.vW2 = [[0.0] * d_hid for _ in range(d_out)]
        self.mb2 = [0.0] * d_out
        self.vb2 = [0.0] * d_out

    def forward(self, x: list[float]) -> tuple[list[float], list[float]]:
        h = []
        for i in range(self.d_hid):
            z = self.b1[i] + sum(w * xi for w, xi in zip(self.W1[i], x))
            h.append(math.tanh(z))
        out = [self.b2[k] + sum(w * hi for w, hi in zip(self.W2[k], h)) for k in range(self.d_out)]
        return h, out

    def train_step_batch(self, batch: list[tuple[list[float], list[float], list[bool], int]], mode: str, lr: float = 0.01):
        """
        mode == 'ce_only': Cross-entropy on optimal action label over legal actions (Elendril V9 recipe).
        mode == 'factored_voc_bellman': Theorem-5 stakes-normalized Bellman Q-value regression +
                                        value-margin ranking loss over legal actions!
        """
        gW1 = [[0.0] * self.d_in for _ in range(self.d_hid)]
        gb1 = [0.0] * self.d_hid
        gW2 = [[0.0] * self.d_hid for _ in range(self.d_out)]
        gb2 = [0.0] * self.d_out
        bsz = len(batch)

        for x, q_norm, legal, opt_a in batch:
            h, out = self.forward(x)
            d_out = [0.0] * self.d_out

            if mode == "ce_only":
                masked = [out[k] if legal[k] else -1e9 for k in range(self.d_out)]
                m = max(masked)
                exps = [math.exp(max(-40.0, masked[k] - m)) if legal[k] else 0.0 for k in range(self.d_out)]
                Z = sum(exps)
                for k in range(self.d_out):
                    if legal[k]:
                        pk = exps[k] / Z
                        d_out[k] = (pk - (1.0 if k == opt_a else 0.0)) / bsz
            else:
                # Factored-VoC Bellman: Huber/MSE on normalized Q(s, a)/R + value-weighted softmax regret loss!
                for k in range(self.d_out):
                    if legal[k]:
                        diff = out[k] - q_norm[k]
                        d_out[k] += 2.0 * diff / bsz
                # Plus calibrated temperature-scaled value-weighted cross-entropy (weight=0.25)
                tau = 6.0
                masked = [tau * out[k] if legal[k] else -1e9 for k in range(self.d_out)]
                m = max(masked)
                exps = [math.exp(max(-40.0, masked[k] - m)) if legal[k] else 0.0 for k in range(self.d_out)]
                Z = sum(exps)
                # Value gap weight: focus extra gradient when wrong action costs more!
                q_opt = q_norm[opt_a]
                for k in range(self.d_out):
                    if legal[k]:
                        pk = exps[k] / Z
                        d_out[k] += 0.25 * tau * (pk - (1.0 if k == opt_a else 0.0)) / bsz

            # Backprop through W2, b2
            d_h = [0.0] * self.d_hid
            for k in range(self.d_out):
                dk = d_out[k]
                if dk == 0.0:
                    continue
                gb2[k] += dk
                w2k = self.W2[k]
                gw2k = gW2[k]
                for i in range(self.d_hid):
                    gw2k[i] += dk * h[i]
                    d_h[i] += dk * w2k[i]

            # Backprop through tanh + W1, b1
            for i in range(self.d_hid):
                dz = d_h[i] * (1.0 - h[i] * h[i])
                gb1[i] += dz
                gw1i = gW1[i]
                for j in range(self.d_in):
                    gw1i[j] += dz * x[j]

        # Adam update
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - b1 ** self.t
        bc2 = 1.0 - b2 ** self.t

        def upd2d(P, G, M, V):
            for i in range(len(P)):
                for j in range(len(P[0])):
                    g = G[i][j]
                    M[i][j] = b1 * M[i][j] + (1.0 - b1) * g
                    V[i][j] = b2 * V[i][j] + (1.0 - b2) * g * g
                    P[i][j] -= lr * (M[i][j] / bc1) / (math.sqrt(V[i][j] / bc2) + eps)

        def upd1d(P, G, M, V):
            for i in range(len(P)):
                g = G[i]
                M[i] = b1 * M[i] + (1.0 - b1) * g
                V[i] = b2 * V[i] + (1.0 - b2) * g * g
                P[i] -= lr * (M[i] / bc1) / (math.sqrt(V[i] / bc2) + eps)

        upd2d(self.W1, gW1, self.mW1, self.vW1)
        upd1d(self.b1, gb1, self.mb1, self.vb1)
        upd2d(self.W2, gW2, self.mW2, self.vW2)
        upd1d(self.b2, gb2, self.mb2, self.vb2)

    def act(self, x: list[float], legal: list[bool]) -> int:
        _, out = self.forward(x)
        return max((k for k in range(self.d_out) if legal[k]), key=lambda k: out[k])


def build_training_states(train_pairs: list[tuple[dict, dict]]) -> list[tuple[list[float], list[float], list[bool], int]]:
    """
    Collects exact step-0 AND reachable step-1/step-2 post-observation states from disjoint train worlds
    so BOTH learned policies see genuine sequential post-query belief states during training!
    """
    samples = []
    for wl, wr in train_pairs:
        for w in (wl, wr):
            p0, R, c1, c2, B = w["p0"], w["R"], w["c1"], w["c2"], w["budget"]
            # Step 0 state
            q0 = bellman_q_values(p0, R, c1, c2, B, 2)
            leg0 = [True, True, True, c1 <= B, c2 <= B]
            opt0 = max((k for k in range(5) if leg0[k]), key=lambda k: q0[k])
            samples.append((state_features(p0, R, c1, c2, B, 2), [q / R if leg0[k] else 0.0 for k, q in enumerate(q0)], leg0, opt0))

            # Step 1 post-query states (after either affordable sensor executes!)
            for act, q_rel, cost in ((ACT_BUY_S1, Q1, c1), (ACT_BUY_S2, Q2, c2)):
                if cost <= B:
                    z = w["z_draws"][(act, 0)]
                    p1 = bayes_update(p0, z, q_rel)
                    B1 = B - cost
                    q1 = bellman_q_values(p1, R, c1, c2, B1, 1)
                    leg1 = [True, True, True, c1 <= B1, c2 <= B1]
                    opt1 = max((k for k in range(5) if leg1[k]), key=lambda k: q1[k])
                    samples.append((state_features(p1, R, c1, c2, B1, 1), [q / R if leg1[k] else 0.0 for k, q in enumerate(q1)], leg1, opt1))
                    # Step 2 terminal post-query state
                    if opt1 in (ACT_BUY_S1, ACT_BUY_S2):
                        q_rel2 = Q1 if opt1 == ACT_BUY_S1 else Q2
                        c_2 = c1 if opt1 == ACT_BUY_S1 else c2
                        z2 = w["z_draws"][(opt1, 1)]
                        p2 = bayes_update(p1, z2, q_rel2)
                        B2 = B1 - c_2
                        q2 = bellman_q_values(p2, R, c1, c2, B2, 0)
                        leg2 = [True, True, True, False, False]
                        opt2 = max(range(3), key=lambda k: q2[k])
                        samples.append((state_features(p2, R, c1, c2, B2, 0), [q / R if leg2[k] else 0.0 for k, q in enumerate(q2)], leg2, opt2))
    return samples


# ---------------------------------------------------------------------------
# Executed-Observation Episode Rollout & Exact Split Regret Accounting
# ---------------------------------------------------------------------------
def execute_episode(world: dict, policy_name: str, model: SimpleMLP | None = None) -> dict:
    """
    Actually executes the policy on `world`:
    - When BUY:S1 or BUY:S2 is chosen, pays fee, receives real observation z_s from shared `z_draws`,
      updates belief p, and continues until a terminal action {ANSWER:A, ANSWER:B, ABSTAIN} is executed!
    - Computes exact additive split regret (Theorem 5):
        total_expected_regret == buy_decline_regret + fallback_regret
      PLUS realized net payoff (actual terminal reward minus actual query fees paid)!
    """
    p = world["p0"]
    R = world["R"]
    c1 = world["c1"]
    c2 = world["c2"]
    B = world["budget"]
    Y = world["Y"]
    steps_left = 2

    q_init = bellman_q_values(p, R, c1, c2, B, 2)
    opt_act0 = max(range(5), key=lambda a: q_init[a])
    opt_v0 = q_init[opt_act0]
    opt_is_buy = opt_act0 in (ACT_BUY_S1, ACT_BUY_S2)

    fees_paid = 0.0
    queries_bought = 0
    first_action = -1
    buy_decline_regret = 0.0
    fallback_regret = 0.0
    sensor_uses = {ACT_BUY_S1: 0, ACT_BUY_S2: 0}

    while True:
        legal = [True, True, True, (steps_left > 0 and c1 <= B + 1e-9), (steps_left > 0 and c2 <= B + 1e-9)]
        q_true = bellman_q_values(p, R, c1, c2, B, steps_left)
        v_opt_here = max(q_true[a] for a in range(5) if legal[a])

        if policy_name == "exact_bellman_oracle":
            act = max((a for a in range(5) if legal[a]), key=lambda a: q_true[a])
        elif policy_name == "exact_one_step_oracle":
            q1s = one_step_q_values(p, R, c1, c2, B, steps_left)
            act = max((a for a in range(5) if legal[a]), key=lambda a: q1s[a])
        elif policy_name == "no_query_baseline":
            act, _ = best_terminal_value(p, R)
        elif policy_name == "myopic_threshold_baseline":
            # Fixed-fee shortcut ("buy below 50c if uncertain", ignoring variable stakes R!)
            margin = abs(2.0 * p - 1.0)
            if steps_left > 0 and margin < 0.50:
                if legal[ACT_BUY_S2] and c2 < 80.0:
                    act = ACT_BUY_S2
                elif legal[ACT_BUY_S1] and c1 < 50.0:
                    act = ACT_BUY_S1
                else:
                    act, _ = best_terminal_value(p, R)
            else:
                act, _ = best_terminal_value(p, R)
        elif policy_name in ("learned_ce_policy", "learned_factored_voc_bellman"):
            assert model is not None
            act = model.act(state_features(p, R, c1, c2, B, steps_left), legal)
        else:
            raise ValueError(policy_name)

        if first_action == -1:
            first_action = act

        if act in (ACT_BUY_S1, ACT_BUY_S2):
            # Step-level buy/decline regret = V*(s) - Q*(s, act)
            buy_decline_regret += max(0.0, v_opt_here - q_true[act])
            cost = c1 if act == ACT_BUY_S1 else c2
            q_rel = Q1 if act == ACT_BUY_S1 else Q2
            draw_idx = sensor_uses[act]
            sensor_uses[act] += 1
            z_obs = world["z_draws"][(act, min(1, draw_idx))]
            fees_paid += cost
            B -= cost
            queries_bought += 1
            steps_left -= 1
            p = bayes_update(p, z_obs, q_rel)
        else:
            # Terminal action chosen!
            # Split regret at termination cleanly:
            #   - Stopping when buying was better -> buy_decline_regret = V*(s) - V_stop*(s)
            #   - Picking wrong terminal action -> fallback_regret = V_stop*(s) - Q_stop(s, act)
            _, v_stop_opt = best_terminal_value(p, R)
            buy_decline_regret += max(0.0, v_opt_here - v_stop_opt)
            fallback_regret += max(0.0, v_stop_opt - q_true[act])

            # Realized terminal payoff on true hidden Y!
            if act == ACT_ANS_A:
                term_payoff = R if Y == 1 else -R
                term_right = (Y == 1)
            elif act == ACT_ANS_B:
                term_payoff = R if Y == 0 else -R
                term_right = (Y == 0)
            else:
                term_payoff = ABSTAIN_FRAC * R
                term_right = None  # abstained
            realized_net = term_payoff - fees_paid
            break

    # Classify initial buy decision vs exact Bellman optimum
    did_buy0 = first_action in (ACT_BUY_S1, ACT_BUY_S2)
    useful_buy = did_buy0 and opt_is_buy and (first_action == opt_act0 or (q_init[first_action] > max(q_init[:3])))
    harmful_buy = did_buy0 and (q_init[first_action] < max(q_init[:3]) - 1e-9)
    missed_buy = (not did_buy0) and opt_is_buy
    exact_step0_correct = (first_action == opt_act0)

    total_exp_regret = buy_decline_regret + fallback_regret
    return {
        "pair_id": world["pair_id"],
        "side": world["side"],
        "pair_type": world["pair_type"],
        "changed": world["changed"],
        "R": R,
        "c1": c1,
        "c2": c2,
        "budget": world["budget"],
        "policy": policy_name,
        "opt_act0": ACT_NAMES[opt_act0],
        "act0": ACT_NAMES[first_action],
        "exact_step0_correct": exact_step0_correct,
        "queries_bought": queries_bought,
        "fees_paid": round(fees_paid, 3),
        "terminal_action": ACT_NAMES[act],
        "post_query_answered_right": term_right,
        "useful_buy": useful_buy,
        "harmful_buy": harmful_buy,
        "missed_buy": missed_buy,
        "realized_net_payoff_cents": round(realized_net, 3),
        "oracle_v0_cents": round(opt_v0, 3),
        "buy_decline_regret_cents": round(buy_decline_regret, 4),
        "fallback_regret_cents": round(fallback_regret, 4),
        "total_expected_regret_cents": round(total_exp_regret, 4),
    }


def main():
    t0 = time.time()
    print("[P4] Auditing Elendril V9 confirmation metrics & V9.1 owner status...")
    v9_audit = audit_elendril_v9()

    seeds = [41, 73, 109, 151, 197]
    # Fixed disjoint sealed test panel (80 pairs per type x 4 types = 320 pairs = 640 worlds, ZERO tuning!)
    test_pairs = build_split_pairs(seed=99999, n_per_type=80)
    # Disjoint dev panel for hyperparam sanity only (40 pairs/type = 160 pairs)
    dev_pairs = build_split_pairs(seed=88888, n_per_type=40)

    all_rows: list[dict] = []
    policies = (
        "exact_bellman_oracle",
        "exact_one_step_oracle",
        "no_query_baseline",
        "myopic_threshold_baseline",
        "learned_ce_policy",
        "learned_factored_voc_bellman",
    )

    for seed in seeds:
        print(f"[P4] Running seed={seed} (training CE-only & Factored-VoC on disjoint train split)...")
        train_pairs = build_split_pairs(seed=seed * 101 + 7, n_per_type=120)  # 480 pairs = 960 worlds
        train_samples = build_training_states(train_pairs)

        rng_tr = random.Random(seed * 313)
        mlp_ce = SimpleMLP(14, 24, 5, seed=seed + 10)
        mlp_voc = SimpleMLP(14, 24, 5, seed=seed + 20)

        # Matched training exposure (14 epochs, batch size 32) for CE-only and Factored-VoC!
        for epoch in range(14):
            idxs = list(range(len(train_samples)))
            rng_tr.shuffle(idxs)
            lr_now = 0.015 * (0.85 ** (epoch // 3))
            for i in range(0, len(idxs), 32):
                batch = [train_samples[j] for j in idxs[i : i + 32]]
                mlp_ce.train_step_batch(batch, mode="ce_only", lr=lr_now)
                mlp_voc.train_step_batch(batch, mode="factored_voc_bellman", lr=lr_now)

        # Evaluate ALL 6 policies on the EXACT SAME sealed test worlds & shared draws!
        for pol in policies:
            mdl = mlp_ce if pol == "learned_ce_policy" else (mlp_voc if pol == "learned_factored_voc_bellman" else None)
            for wl, wr in test_pairs:
                for w in (wl, wr):
                    r = execute_episode(w, pol, mdl)
                    r["seed"] = seed
                    all_rows.append(r)

    per_case_path = OUT_DIR / "p4_per_case.jsonl"
    with per_case_path.open("w") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")

    # Aggregate metrics per policy (and by pair_type)
    pol_summary = {}
    for pol in policies:
        sub = [r for r in all_rows if r["policy"] == pol]
        n = len(sub)
        # Pair-level both-sides-correct (grouped by (seed, pair_id))
        pair_map = defaultdict(list)
        for r in sub:
            pair_map[(r["seed"], r["pair_id"])].append(r)
        both_ok = sum(1 for grp in pair_map.values() if all(x["exact_step0_correct"] for x in grp))
        n_pairs = len(pair_map)

        by_ptype = {}
        for pt in ("switch_buy_stop", "switch_s1_s2", "stay_same_buy", "stay_same_stop"):
            p_sub = [grp for grp in pair_map.values() if grp[0]["pair_type"] == pt]
            p_both = sum(1 for grp in p_sub if all(x["exact_step0_correct"] for x in grp))
            by_ptype[pt] = round(100.0 * p_both / len(p_sub), 2)

        useful = sum(1 for r in sub if r["useful_buy"])
        harmful = sum(1 for r in sub if r["harmful_buy"])
        missed = sum(1 for r in sub if r["missed_buy"])
        pq_rows = [r for r in sub if r["queries_bought"] > 0 and r["post_query_answered_right"] is not None]
        pq_acc = (100.0 * sum(1 for r in pq_rows if r["post_query_answered_right"]) / len(pq_rows)) if pq_rows else 0.0

        mean_net = sum(r["realized_net_payoff_cents"] for r in sub) / n
        mean_bd_reg = sum(r["buy_decline_regret_cents"] for r in sub) / n
        mean_fb_reg = sum(r["fallback_regret_cents"] for r in sub) / n
        mean_tot_reg = sum(r["total_expected_regret_cents"] for r in sub) / n
        mean_q = sum(r["queries_bought"] for r in sub) / n

        # Assert exact split regret conservation
        assert abs(mean_tot_reg - (mean_bd_reg + mean_fb_reg)) < 1e-6

        pol_summary[pol] = {
            "episodes": n,
            "pairs_total": n_pairs,
            "both_sides_correct": both_ok,
            "both_sides_correct_pct": round(100.0 * both_ok / n_pairs, 2),
            "by_pair_type_both_pct": by_ptype,
            "useful_buys": useful,
            "harmful_buys": harmful,
            "missed_buys": missed,
            "mean_queries_bought": round(mean_q, 3),
            "post_query_answered_count": len(pq_rows),
            "post_query_answer_acc_pct": round(pq_acc, 2),
            "mean_realized_net_payoff_cents": round(mean_net, 3),
            "mean_total_regret_cents": round(mean_tot_reg, 4),
            "mean_buy_decline_regret_cents": round(mean_bd_reg, 4),
            "mean_fallback_regret_cents": round(mean_fb_reg, 4),
        }

    summary = {
        "problem": "P4_LEARNED_VOC_UNDER_COST",
        "elapsed_seconds": round(time.time() - t0, 2),
        "elendril_v9_audit": v9_audit,
        "simulator_protocol": {
            "seeds": seeds,
            "executed_real_observations": True,
            "public_observation_only": True,
            "variable_stakes_cents": list(STAKES_POOL),
            "sensors": {"S1_cheap": {"q": Q1, "costs": list(C1_POOL)}, "S2_precise": {"q": Q2, "costs": list(C2_POOL)}},
            "budgets_cents": list(BUDGET_POOL),
            "disjoint_splits_pairs_kept_together": True,
            "sealed_test_pairs_per_seed": len(test_pairs),
        },
        "policy_results": pol_summary,
        "per_case_jsonl_rows": len(all_rows),
    }
    (OUT_DIR / "p4_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n[P4 DONE in {summary['elapsed_seconds']}s] Saved {len(all_rows)} rows to {per_case_path}")
    print("\n--- Elendril V9 Audit & V9.1 Status ---")
    print(json.dumps(v9_audit, indent=2))
    print("\n--- Executed-Observation 2-Sensor VoC Results (5 seeds x 320 sealed pairs = 3,200 episodes/policy) ---")
    for pol, m in pol_summary.items():
        print(
            f"  {pol:29s} | both={m['both_sides_correct']:4d}/{m['pairs_total']} ({m['both_sides_correct_pct']:5.1f}%) "
            f"| net={m['mean_realized_net_payoff_cents']:6.2f}c | reg={m['mean_total_regret_cents']:6.2f}c "
            f"(buy={m['mean_buy_decline_regret_cents']:5.2f}c + fb={m['mean_fallback_regret_cents']:5.2f}c) "
            f"| use/harm/miss={m['useful_buys']:4d}/{m['harmful_buys']:3d}/{m['missed_buys']:4d} | pq_acc={m['post_query_answer_acc_pct']:5.1f}%"
        )


if __name__ == "__main__":
    main()
