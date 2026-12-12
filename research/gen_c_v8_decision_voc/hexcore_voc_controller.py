#!/usr/bin/env python3
"""
HEXCORE Gen C-V8 — Reference Donors D20 & D21 (Zero-Dependency Pure Python)

Implements the four scientific mechanisms proved in Gen C-V8 (Theorems 51–54,
CE-54..CE-57, DEF-23/DEF-24) as standalone, drop-in transferable donors:

  - Donor D20 (`FactoredVoCActionHead` & `StrictPublicMetacognitivePolicy`):
      * Strict Policy Observability (`DEF-23` cure): policy takes ONLY a frozen
        `PublicPolicyObservation` (zero hidden regime/oracle fields), guaranteeing
        TV == 0 on identical reachable observations.
      * Single-Crossing Factored VoC Head:
            s_Q(h, c) = b_Q(h) - softplus(s) * c
            s_a(h, c) = b_a(h)  for a in {ABSTAIN, ANSWER_A, ANSWER_B}
        Paired with pre-fee expected-value supervision (`[R, R_abs, (2p-1)R, -(2p-1)R]`)
        and matched-crossing paired hinge (rejecting same-label / non-crossing pairs!).
      * Decomposed diagnostics separating fallback accuracy from crossover-fee calibration
        (with full-span missing-switch penalty) plus 3-level causal units-swap hook.

  - Donor D21 (`DoubleBankCRNAdvantageEstimator`, `BellmanMultiSensorVoCPlanner`,
    `VariableStakeUnitIdentifier`):
      * Double-Bank Common-Random-Numbers (CRN) advantage estimation:
        Bank 1 selects `j* = argmax_j D_j^{(1)}`, independent Bank 2 evaluates unbiased
        `D_{j*}^{(2)}` (eliminating exact `+1/4` max-of-noise optimism `CE-55`), paired with
        margin masking and a hard two-class balance gate rejecting single-class BCE (`DEF-24`).
      * Exact 2-Sensor Shared-Budget Bellman DP `V*(b, p)` (solving `CE-56` where myopic
        linear fee subtraction chooses the wrong first action).
      * Variable-Stake Bayesian/Bisection Unit Identifier for `g_u(w, f) = u * w + f`
        with distractor invariance and online convention-reversal reset (`Theorem 54`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Callable, Iterable, Sequence


def _softplus(x: float) -> float:
    if x > 30.0:
        return x
    if x < -30.0:
        return math.exp(x)
    return math.log1p(math.exp(x))


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


# ---------------------------------------------------------------------------
# D20 PART A: Strict Public Policy Observability (DEF-23 Cure)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PublicPolicyObservation:
    """Strictly public, inference-observable controller state (NO hidden regime/oracle)."""
    structural_residual: float
    top1_prob: float
    margin: float
    challenger_disagreement: float
    queries_used: int
    revisions_used: int
    step: int
    query_available: bool
    query_cost: float = 0.05
    abstain_reward: float = 0.15


class StrictPublicMetacognitivePolicy:
    """Pure function pi(obs) -> action; mathematically incapable of reading hidden state."""

    def __init__(
        self,
        *,
        residual_tol: float = 1e-3,
        confidence_min: float = 0.72,
        margin_min: float = 0.35,
        challenger_tol: float = 0.15,
        max_queries: int = 1,
        max_revisions: int = 1,
        max_compute_steps: int = 2,
    ) -> None:
        self.residual_tol = float(residual_tol)
        self.confidence_min = float(confidence_min)
        self.margin_min = float(margin_min)
        self.challenger_tol = float(challenger_tol)
        self.max_queries = int(max_queries)
        self.max_revisions = int(max_revisions)
        self.max_compute_steps = int(max_compute_steps)

    def decide(self, obs: PublicPolicyObservation) -> str:
        if not isinstance(obs, PublicPolicyObservation):
            raise TypeError("Policy must receive a frozen PublicPolicyObservation only.")
        res_ok = obs.structural_residual <= self.residual_tol
        conf_ok = (obs.top1_prob >= self.confidence_min) and (obs.margin >= self.margin_min)
        chal_ok = obs.challenger_disagreement <= self.challenger_tol

        if res_ok and conf_ok and chal_ok:
            return "TERMINATE"
        if not res_ok and obs.revisions_used < self.max_revisions:
            return "REVISE"

        # Comparative public VOI check (ZERO hidden regime flags!)
        ans_val = 2.0 * obs.top1_prob - 1.0
        stop_val = max(ans_val, obs.abstain_reward)
        query_net_val = 1.0 - obs.query_cost
        if (
            (not chal_ok)
            and obs.query_available
            and obs.queries_used < self.max_queries
            and query_net_val > stop_val
        ):
            return "QUERY_EVIDENCE"

        if obs.step < self.max_compute_steps:
            return "CONTINUE_COMPUTE"
        if (not chal_ok) or (ans_val < obs.abstain_reward):
            return "ABSTAIN"
        return "TERMINATE"


# ---------------------------------------------------------------------------
# D20 PART B: Factored Single-Crossing VoC Action Head & Causal Localization
# ---------------------------------------------------------------------------

ACTIONS = ("QUERY", "ABSTAIN", "ANSWER_A", "ANSWER_B")


class FactoredVoCActionHead:
    """Donor D20: Single-Crossing Factored Value-of-Computation Head.

    Scores:
        s_QUERY(h, c)    = b_QUERY(h) - softplus(fee_slope_raw) * c
        s_ABSTAIN(h, c)  = b_ABSTAIN(h)
        s_ANSWER_A(h, c) = b_ANSWER_A(h)
        s_ANSWER_B(h, c) = b_ANSWER_B(h)

    Supports exact pre-fee expected-value calibration:
        b*(p, R, R_abs) = [R, R_abs, (2p-1)*R, -(2p-1)*R],  softplus(s*) = 1.0
    so that the unique crossing fee is exact Bayes EVPI:
        c*(h) = (b_QUERY(h) - max(b_ABSTAIN, b_ANSWER_A, b_ANSWER_B)) / alpha.
    """

    def __init__(self, in_dim: int, *, seed: int = 41, init_slope_raw: float = 0.541324854612918) -> None:
        # softplus(0.5413248546...) == ln(1 + e^ln(e-1)) == 1.0 exactly!
        rng = random.Random(seed)
        self.in_dim = int(in_dim)
        scale = 0.05 / math.sqrt(max(1, self.in_dim))
        self.w = [[rng.gauss(0.0, scale) for _ in range(self.in_dim)] for _ in range(4)]
        self.b = [0.0, 0.0, 0.0, 0.0]
        self.fee_slope_raw = float(init_slope_raw)

    @property
    def fee_slope(self) -> float:
        return _softplus(self.fee_slope_raw)

    def pre_fee_scores(self, h: Sequence[float]) -> list[float]:
        return [
            self.b[a] + sum(self.w[a][j] * h[j] for j in range(self.in_dim))
            for a in range(4)
        ]

    def logits(self, h: Sequence[float], fee: float) -> list[float]:
        base = self.pre_fee_scores(h)
        return [base[0] - self.fee_slope * float(fee), base[1], base[2], base[3]]

    def predict_action(self, h: Sequence[float], fee: float) -> str:
        sc = self.logits(h, fee)
        best_idx = max(range(4), key=lambda i: sc[i])
        return ACTIONS[best_idx]

    def crossover_fee(self, h: Sequence[float]) -> float:
        """Exact closed-form single-crossing fee c*(h) where QUERY equals best fallback."""
        base = self.pre_fee_scores(h)
        best_fall = max(base[1], base[2], base[3])
        return (base[0] - best_fall) / max(1e-8, self.fee_slope)

    def fallback_action(self, h: Sequence[float]) -> str:
        base = self.pre_fee_scores(h)
        best_idx = max((1, 2, 3), key=lambda i: base[i])
        return ACTIONS[best_idx]

    def sgd_step_value_calibrated(
        self,
        h: Sequence[float],
        fee: float,
        target_pre_fee_values: Sequence[float],
        *,
        lr: float = 0.05,
        pair_fee_other: float | None = None,
        pair_should_query_self: bool | None = None,
        pair_should_query_other: bool | None = None,
        hinge_weight: float = 0.25,
        hinge_margin: float = 0.05,
    ) -> dict[str, float]:
        """Train pre-fee value scores directly + optional valid opposite-label crossing hinge."""
        base = self.pre_fee_scores(h)
        val_loss = 0.0
        grad_base = [0.0, 0.0, 0.0, 0.0]
        for a in range(4):
            err = base[a] - float(target_pre_fee_values[a])
            val_loss += 0.5 * err * err
            grad_base[a] += err

        # Calibrate fee_slope toward 1.0 when targets are expressed in exact reward units
        alpha = self.fee_slope
        d_alpha_d_raw = _sigmoid(self.fee_slope_raw)
        slope_err = alpha - 1.0
        val_loss += 0.5 * slope_err * slope_err
        grad_slope_raw = slope_err * d_alpha_d_raw

        hinge_loss = 0.0
        # STRICT FIX for V9 broken-pair bug: apply crossing hinge ONLY when pair genuinely straddles c*!
        if (
            pair_fee_other is not None
            and pair_should_query_self is not None
            and pair_should_query_other is not None
            and (pair_should_query_self != pair_should_query_other)
        ):
            best_fall_idx = max((1, 2, 3), key=lambda i: base[i])
            for c_i, want_q in ((fee, pair_should_query_self), (pair_fee_other, pair_should_query_other)):
                margin_q = (base[0] - alpha * float(c_i)) - base[best_fall_idx]
                sign = 1.0 if want_q else -1.0
                viol = hinge_margin - sign * margin_q
                if viol > 0.0:
                    hinge_loss += hinge_weight * viol
                    grad_base[0] += -hinge_weight * sign
                    grad_base[best_fall_idx] += hinge_weight * sign
                    grad_slope_raw += hinge_weight * sign * float(c_i) * d_alpha_d_raw

        for a in range(4):
            self.b[a] -= lr * grad_base[a]
            for j in range(self.in_dim):
                self.w[a][j] -= lr * grad_base[a] * h[j]
        self.fee_slope_raw -= lr * grad_slope_raw

        return {"value_loss": val_loss, "hinge_loss": hinge_loss}


def decompose_voc_diagnostics(
    head: FactoredVoCActionHead,
    episodes: Sequence[dict],
    fee_grid: Sequence[float],
) -> dict[str, float]:
    """Decompose VoC accuracy into fallback accuracy, crossover MAE (with full-span penalty),
    exact single-crossing monotonicity rate, and realized regret."""
    fee_span = float(max(fee_grid) - min(fee_grid)) if len(fee_grid) >= 2 else 1.0
    fallback_hits = 0
    monotone_hits = 0
    crossover_errs: list[float] = []
    regrets: list[float] = []

    for ep in episodes:
        h = ep["h"]
        p = float(ep["p"])
        R = float(ep["R"])
        R_abs = float(ep["R_abs"])

        true_vals = {
            "ABSTAIN": R_abs,
            "ANSWER_A": (2.0 * p - 1.0) * R,
            "ANSWER_B": (1.0 - 2.0 * p) * R,
        }
        true_fall = max(true_vals, key=lambda k: true_vals[k])
        if head.fallback_action(h) == true_fall:
            fallback_hits += 1

        # Sweep fee grid to verify strict single-crossing monotonicity
        acts = [head.predict_action(h, c) for c in fee_grid]
        seen_non_query = False
        is_mono = True
        for a in acts:
            if a != "QUERY":
                seen_non_query = True
            elif seen_non_query:
                is_mono = False
                break
        if is_mono:
            monotone_hits += 1

        true_c_star = R - max(true_vals.values())
        pred_c_star = head.crossover_fee(h)
        # Missing-switch penalty: if predicted crossing falls outside observable span when true is inside
        if (pred_c_star < min(fee_grid) or pred_c_star > max(fee_grid)) and (
            min(fee_grid) <= true_c_star <= max(fee_grid)
        ):
            crossover_errs.append(fee_span)
        else:
            crossover_errs.append(abs(pred_c_star - true_c_star))

        for c in fee_grid:
            pred_a = head.predict_action(h, c)
            payoffs = {
                "QUERY": R - float(c),
                "ABSTAIN": R_abs,
                "ANSWER_A": (2.0 * p - 1.0) * R,
                "ANSWER_B": (1.0 - 2.0 * p) * R,
            }
            regrets.append(max(payoffs.values()) - payoffs[pred_a])

    n = max(1, len(episodes))
    return {
        "fallback_acc": fallback_hits / n,
        "monotone_rate": monotone_hits / n,
        "crossover_mae": sum(crossover_errs) / n,
        "mean_regret": sum(regrets) / max(1, len(regrets)),
    }


def causal_units_swap_audit(
    predict_fn: Callable[[float, float], str],
    *,
    c_cheap: float,
    c_exp: float,
) -> dict[str, object]:
    """Verify causal localization of price representation: swapping units between cheap and
    expensive prompts must flip QUERY <-> fallback cleanly (zero frozen-policy illusion)."""
    # Prompt A: cheap price (c_cheap), Prompt B: expensive price (c_exp)
    act_cheap = predict_fn(c_cheap, c_cheap)
    act_exp = predict_fn(c_exp, c_exp)
    # Causal swap: keep context from cheap, inject units/price from expensive, and vice versa
    act_cheap_with_exp_units = predict_fn(c_cheap, c_exp)
    act_exp_with_cheap_units = predict_fn(c_exp, c_cheap)
    flipped_both = (
        act_cheap == "QUERY"
        and act_exp != "QUERY"
        and act_cheap_with_exp_units != "QUERY"
        and act_exp_with_cheap_units == "QUERY"
    )
    return {
        "act_cheap": act_cheap,
        "act_exp": act_exp,
        "act_cheap_with_exp_units": act_cheap_with_exp_units,
        "act_exp_with_cheap_units": act_exp_with_cheap_units,
        "causal_flip_verified": flipped_both,
    }


# ---------------------------------------------------------------------------
# D21 PART A: Double-Bank CRN Advantage Estimator & Two-Class Balance Gate
# ---------------------------------------------------------------------------

class DoubleBankCRNAdvantageEstimator:
    """Donor D21a: Unbiased Common-Random-Numbers Double-Bank Advantage Estimator.

    Fixes BOTH:
      - DEF-24 (X9 6,144/6,144 single-class stopping BCE collapse) via hard two-class
        balance gate (`min_minority_fraction > 0` required before emitting training labels).
      - CE-55 (Single-Bank max-of-noise `+1/4` optimism bias) via independent Bank 1
        selection (`j* = argmax_j D_j^{(1)}`) and Bank 2 unbiased valuation (`D_{j*}^{(2)}`).
    """

    def __init__(self, *, margin_threshold: float = 0.02, min_minority_fraction: float = 0.05) -> None:
        self.margin_threshold = float(margin_threshold)
        self.min_minority_fraction = float(min_minority_fraction)

    def estimate_from_paired_banks(
        self,
        bank1_diffs: Sequence[Sequence[float]],
        bank2_diffs: Sequence[Sequence[float]],
    ) -> dict[str, object]:
        """bank1_diffs[i][j] = CRN return(intervention j) - return(stop) on Bank 1 rollout i."""
        if not bank1_diffs or not bank2_diffs:
            raise ValueError("Both rollout banks must be non-empty.")
        num_actions = len(bank1_diffs[0])
        mean_b1 = [
            sum(row[j] for row in bank1_diffs) / len(bank1_diffs)
            for j in range(num_actions)
        ]
        mean_b2 = [
            sum(row[j] for row in bank2_diffs) / len(bank2_diffs)
            for j in range(num_actions)
        ]
        j_star = max(range(num_actions), key=lambda j: mean_b1[j])
        naive_single_bank_val = mean_b1[j_star]
        unbiased_double_bank_val = mean_b2[j_star]
        # Positive advantage above margin -> continue with j*; below -margin -> stop; else masked
        if unbiased_double_bank_val > self.margin_threshold:
            label: int | None = 1  # ACT / INTERVENE
        elif unbiased_double_bank_val < -self.margin_threshold:
            label = 0  # STOP
        else:
            label = None  # Masked near tie!
        return {
            "best_action_bank1": j_star,
            "naive_single_bank_adv": naive_single_bank_val,
            "unbiased_double_bank_adv": unbiased_double_bank_val,
            "label": label,
        }

    def validate_two_class_batch(self, labels: Iterable[int | None]) -> dict[str, object]:
        """Hard DEF-24 gate: rejects degenerate single-class stopping batches before training."""
        valid = [y for y in labels if y is not None]
        if not valid:
            return {"passed": False, "reason": "empty_after_margin_mask", "n_valid": 0, "pos_rate": 0.0}
        pos = sum(1 for y in valid if y == 1)
        neg = len(valid) - pos
        pos_rate = pos / len(valid)
        minority = min(pos_rate, 1.0 - pos_rate)
        passed = (pos > 0) and (neg > 0) and (minority >= self.min_minority_fraction)
        return {
            "passed": passed,
            "reason": "ok" if passed else "single_class_or_collapsed_balance",
            "n_valid": len(valid),
            "pos_count": pos,
            "neg_count": neg,
            "pos_rate": pos_rate,
            "minority_fraction": minority,
        }


# ---------------------------------------------------------------------------
# D21 PART B: Exact Multi-Sensor Shared-Budget Bellman DP Planner (CE-56 Cure)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BinarySensor:
    name: str
    accuracy: float
    cost: float


class BellmanMultiSensorVoCPlanner:
    """Donor D21b: Exact Recursive Bellman VoC Planner over Imperfect Sensors & Shared Budget.

    Solves CE-56 where myopic single-query linear fee subtraction ranks sensors incorrectly
    and misses conditional sequential inquiry (e.g. cheap sensor first -> stop if confirms,
    buy expensive sensor ONLY if contradicts).
    """

    def __init__(self, sensors: Sequence[BinarySensor], *, reward: float = 1.0, abstain: float = 0.0) -> None:
        self.sensors = tuple(sensors)
        self.reward = float(reward)
        self.abstain = float(abstain)

    def stop_value(self, p: float) -> float:
        return max((2.0 * p - 1.0) * self.reward, (1.0 - 2.0 * p) * self.reward, self.abstain)

    @staticmethod
    def bayes_branches(p: float, q: float) -> list[tuple[float, float]]:
        p_obs_a = p * q + (1.0 - p) * (1.0 - q)
        p_obs_b = 1.0 - p_obs_a
        branches: list[tuple[float, float]] = []
        if p_obs_a > 1e-12:
            branches.append((p_obs_a, (p * q) / p_obs_a))
        if p_obs_b > 1e-12:
            branches.append((p_obs_b, (p * (1.0 - q)) / p_obs_b))
        return branches

    def solve(
        self,
        p: float,
        budget: float,
        *,
        used_mask: int = 0,
        allow_repeat: bool = False,
        max_depth: int = 4,
    ) -> tuple[str, float]:
        """Return (optimal_action, exact_bellman_value V*(budget, p, used_mask))."""
        best_action = "STOP"
        best_val = self.stop_value(p)
        if max_depth <= 0:
            return best_action, best_val

        for idx, sensor in enumerate(self.sensors):
            if (not allow_repeat) and ((used_mask >> idx) & 1):
                continue
            if sensor.cost > budget + 1e-12:
                continue
            next_mask = used_mask if allow_repeat else (used_mask | (1 << idx))
            ev = -sensor.cost
            for prob_obs, post_p in self.bayes_branches(p, sensor.accuracy):
                _, sub_val = self.solve(
                    post_p,
                    budget - sensor.cost,
                    used_mask=next_mask,
                    allow_repeat=allow_repeat,
                    max_depth=max_depth - 1,
                )
                ev += prob_obs * sub_val
            if ev > best_val + 1e-12:
                best_val = ev
                best_action = f"QUERY_{sensor.name}"
        return best_action, best_val

    def myopic_oneshot_action(self, p: float, budget: float, *, used_mask: int = 0) -> tuple[str, float]:
        """Single-step myopic baseline (fails CE-56!)."""
        return self.solve(p, budget, used_mask=used_mask, max_depth=1)


# ---------------------------------------------------------------------------
# D21 PART C: Variable-Stake Active Unit Identifier (Theorem 54)
# ---------------------------------------------------------------------------

class VariableStakeUnitIdentifier:
    """Identifies unknown unit u in {0, ..., u_max} for g_u(w, f) = u*w + f
    via variable-stake binary search (<= ceil(log2(u_max+1)) offers), with
    automatic distractor invariance and online convention-reversal detection."""

    def __init__(self, u_max: int = 200, *, abstain: int = 10) -> None:
        self.u_max = int(u_max)
        self.abstain = int(abstain)
        self.lo = 0
        self.hi = self.u_max
        self.reversals_detected = 0

    def reset(self) -> None:
        self.lo = 0
        self.hi = self.u_max

    def next_active_offer(self) -> tuple[int, int, int]:
        """Return (reward_R, weight_w, fixed_f) testing `u < mid` cleanly."""
        if self.lo >= self.hi:
            return (self.lo + self.abstain, 1, 0)
        mid = (self.lo + self.hi + 1) // 2
        return (mid + self.abstain, 1, 0)

    def observe(self, *, reward_R: int, weight_w: int, fixed_f: int, bought: bool) -> bool:
        """Update [lo, hi] from observed decision (ignoring any distractor fields).
        Returns True if a contradiction triggered a convention-reversal reset."""
        # Buyer buys iff u * w + f < R - abstain  <=>  u * w <= R - abstain - f - 1
        rhs = int(reward_R) - self.abstain - int(fixed_f)
        if weight_w <= 0:
            return False
        if bought:
            # u * w <= rhs - 1
            new_hi = math.floor((rhs - 1) / weight_w)
            new_lo = self.lo
        else:
            # u * w >= rhs
            new_lo = math.ceil(rhs / weight_w)
            new_hi = self.hi

        cand_lo = max(self.lo, new_lo)
        cand_hi = min(self.hi, new_hi)
        if cand_lo > cand_hi:
            # Convention reversal detected! Discard stale unit and re-anchor on new observation.
            self.reversals_detected += 1
            self.reset()
            if bought:
                self.hi = max(0, min(self.u_max, math.floor((rhs - 1) / weight_w)))
            else:
                self.lo = max(0, min(self.u_max, math.ceil(rhs / weight_w)))
            return True
        self.lo, self.hi = cand_lo, cand_hi
        return False

    @property
    def point_estimate(self) -> float:
        return 0.5 * (self.lo + self.hi)

    def predict_buy(self, *, reward_R: int, weight_w: int, fixed_f: int) -> bool:
        return (self.point_estimate * weight_w + fixed_f) < (reward_R - self.abstain)
