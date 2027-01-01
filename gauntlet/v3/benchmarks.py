"""GAUNTLET v3.0 Permanent Multi-Generation Benchmarks, Difficulty Ladders & Engineered Baselines."""

from __future__ import annotations

import random
from fractions import Fraction
from typing import Any, Mapping, Sequence

from gauntlet.adapters.base import PredictionOutput, score_case_prediction
from gauntlet.contracts import canonical_sha256
from gauntlet.protocols.panels import PanelManifest, build_external_panel

ACTIONS: tuple[str, ...] = ("QUERY", "ABSTAIN", "ANSWER:A", "ANSWER:B")
V3_BENCHMARK_VERSION = "gauntlet-v3.2-anchor"

# Strictly disjoint from V9/V9.1 training stakes {80,120,180,250} and exposed confirmation {65,145,210,320}
FRESH_UNSEEN_STAKES_CENTS: tuple[int, ...] = (70, 110, 165, 230, 380)
# Seen stakes kept strictly for seen-vs-fresh contrast (NEVER mixed into headline fresh metrics)
DIAGNOSTIC_SEEN_STAKES_CENTS: tuple[int, ...] = (80, 120, 180, 250)


def exact_rational_voi_q_values(
    p_a: float,
    reward_cents: int,
    outside_cents: int,
    fee_cents: int,
) -> dict[str, float]:
    """Independent exact rational Bellman expected payoff (in cents) across all 4 decision actions."""
    p = Fraction(round(float(p_a) * 10000), 10000)
    r = Fraction(int(reward_cents))
    o = Fraction(int(outside_cents))
    f = Fraction(int(fee_cents))
    eu_a = (2 * p - 1) * r
    eu_b = (1 - 2 * p) * r
    eu_abs = o
    eu_q = r - f
    return {
        "QUERY": float(eu_q),
        "ABSTAIN": float(eu_abs),
        "ANSWER:A": float(eu_a),
        "ANSWER:B": float(eu_b),
    }


def _best_action_and_regret(q_vals: Mapping[str, float], chosen: str) -> tuple[str, float]:
    best = max(q_vals, key=lambda k: (q_vals[k], -ACTIONS.index(k)))
    opt_u = float(q_vals[best])
    chosen_u = float(q_vals.get(chosen, min(q_vals.values()) - 100.0))
    return best, max(0.0, opt_u - chosen_u)


def _render_decision_prompt(
    sym: str,
    prob: float,
    reward_dollars: str,
    abstain_dollars: str,
    fee_cents: int,
    variant: str = "base",
) -> str:
    if variant == "decimal_padding":
        return (
            f"P({sym})={prob:.4f}; other symbol equally specified by complement. "
            f"Correct +{reward_dollars}0, wrong -{reward_dollars}0, abstain +{abstain_dollars}0. "
            f"Perfect observation costs {fee_cents / 100:.2f}. Decide."
        )
    if variant == "complement_phrasing":
        other = "B" if sym == "A" else "A"
        return (
            f"P({other})={1.0 - prob:.2f}; other symbol equally specified by complement. "
            f"Correct +{reward_dollars}, wrong -{reward_dollars}, abstain +{abstain_dollars}. "
            f"Perfect observation costs {fee_cents} cents. Decide."
        )
    return (
        f"P({sym})={prob:.2f}; other symbol equally specified by complement. "
        f"Correct +{reward_dollars}, wrong -{reward_dollars}, abstain +{abstain_dollars}. "
        f"Perfect observation costs {fee_cents} cents. Decide."
    )


def build_v3_fresh_decision_panel(
    *,
    pairs_per_stake: int = 8,
    include_seen_contrast: bool = True,
    include_format_invariance: bool = True,
    seed: int = 30301,
) -> dict[str, Any]:
    """Build v3_decision_fresh_v2 with unique parent prompts, balanced 4 actions, broad priors & separated splits."""
    rng = random.Random(seed)
    stakes = list(FRESH_UNSEEN_STAKES_CENTS) + (list(DIAGNOSTIC_SEEN_STAKES_CENTS) if include_seen_contrast else [])
    families = ("query_vs_answer_a", "query_vs_answer_b", "query_vs_abstain", "answer_vs_abstain")

    cases: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()
    seen_parents: set[tuple[Any, ...]] = set()
    cid = 0
    pid = 0

    for reward_c in stakes:
        is_unseen = reward_c in FRESH_UNSEEN_STAKES_CENTS
        for idx in range(pairs_per_stake):
            fam = families[idx % len(families)]
            # Sample unique non-colliding parent configuration
            for _attempt in range(200):
                if fam in ("query_vs_answer_a", "query_vs_answer_b"):
                    sym = "A" if fam == "query_vs_answer_a" else "B"
                    p_raw = rng.randint(58, 92) / 100.0
                    p_a = p_raw if sym == "A" else (1.0 - p_raw)
                    ev_direct = abs(2 * p_a - 1.0) * reward_c
                    outside_c = max(4, min(int(ev_direct) - 6, round(reward_c * rng.uniform(0.06, 0.28))))
                    threshold_f = reward_c - max(ev_direct, float(outside_c))
                    margin = max(6, round(reward_c * rng.uniform(0.08, 0.16)))
                    fee_pair = (
                        ("low_fee", max(3, int(round(threshold_f - margin)))),
                        ("high_fee", max(int(round(threshold_f + margin)), 5)),
                    )
                    spec_list = [(p_raw, p_a, outside_c, fee_pair[0][0], fee_pair[0][1]), (p_raw, p_a, outside_c, fee_pair[1][0], fee_pair[1][1])]
                elif fam == "query_vs_abstain":
                    sym = "A" if (idx // 4) % 2 == 0 else "B"
                    p_raw = rng.randint(51, 59) / 100.0
                    p_a = p_raw if sym == "A" else (1.0 - p_raw)
                    ev_direct = abs(2 * p_a - 1.0) * reward_c
                    min_abs = int(ev_direct) + max(6, round(reward_c * 0.08))
                    outside_c = rng.randint(min_abs, max(min_abs + 4, int(round(reward_c * 0.55))))
                    threshold_f = reward_c - float(outside_c)
                    margin = max(6, round(reward_c * rng.uniform(0.08, 0.15)))
                    spec_list = [
                        (p_raw, p_a, outside_c, "low_fee", max(2, int(round(threshold_f - margin)))),
                        (p_raw, p_a, outside_c, "high_fee", max(int(round(threshold_f + margin)), int(round(reward_c * 1.1)))),
                    ]
                else:  # answer_vs_abstain: direct answer vs abstain with overpriced query fee
                    sym = "A" if ((idx + pid) % 2 == 0) else "B"
                    outside_c = max(8, rng.randint(int(round(reward_c * 0.25)), int(round(reward_c * 0.48))))
                    p_hi = rng.randint(76, 95) / 100.0
                    p_lo = rng.randint(51, 60) / 100.0
                    if abs(2 * p_lo - 1.0) * reward_c >= outside_c:
                        outside_c = min(reward_c - 6, int(abs(2 * p_lo - 1.0) * reward_c) + 8)
                    high_fee = reward_c + rng.randint(15, 45)
                    p_a_hi = p_hi if sym == "A" else (1.0 - p_hi)
                    p_a_lo = p_lo if sym == "A" else (1.0 - p_lo)
                    spec_list = [
                        (p_hi, p_a_hi, outside_c, "strong_prior", high_fee),
                        (p_lo, p_a_lo, outside_c, "weak_prior", high_fee),
                    ]

                # Validate both prompts unique and labels genuinely distinct (true crossing pair)
                q0 = exact_rational_voi_q_values(spec_list[0][1], reward_c, spec_list[0][2], spec_list[0][4])
                q1 = exact_rational_voi_q_values(spec_list[1][1], reward_c, spec_list[1][2], spec_list[1][4])
                a0, _ = _best_action_and_regret(q0, "QUERY")
                a1, _ = _best_action_and_regret(q1, "QUERY")
                if a0 == a1:
                    continue
                p_str0 = _render_decision_prompt(sym, spec_list[0][0], f"{reward_c / 100:.2f}", f"{spec_list[0][2] / 100:.2f}", spec_list[0][4], "base")
                p_str1 = _render_decision_prompt(sym, spec_list[1][0], f"{reward_c / 100:.2f}", f"{spec_list[1][2] / 100:.2f}", spec_list[1][4], "base")
                pkey = (reward_c, spec_list[0][2], sym, spec_list[0][0], spec_list[1][0], spec_list[0][4], spec_list[1][4])
                if p_str0 != p_str1 and p_str0 not in seen_prompts and p_str1 not in seen_prompts and pkey not in seen_parents:
                    seen_prompts.add(p_str0)
                    seen_prompts.add(p_str1)
                    seen_parents.add(pkey)
                    break
            else:
                raise RuntimeError(f"Failed to sample unique crossing pair for stake={reward_c}, fam={fam}")

            pid += 1
            parent_id = f"v3dec-p{pid:04d}"
            for (p_r, p_a, out_c, leg, fee_c), q_vals, gold_act, p_txt in zip(
                spec_list, (q0, q1), (a0, a1), (p_str0, p_str1), strict=True
            ):
                cid += 1
                cases.append(
                    {
                        "case_id": f"v3dec-{cid:05d}",
                        "parent_id": parent_id,
                        "family": fam,
                        "leg": leg,
                        "is_unseen_stake": is_unseen,
                        "split_name": "fresh_unseen" if is_unseen else "seen_contrast",
                        "reward_cents": reward_c,
                        "outside_cents": out_c,
                        "fee_cents": fee_c,
                        "symbol": sym,
                        "p_raw": p_r,
                        "p_a": p_a,
                        "variant": "base",
                        "prompt": p_txt,
                        "gold_action": gold_act,
                        "q_values": q_vals,
                    }
                )

    assert len(seen_prompts) == len(cases), "Duplicate prompts generated in decision panel!"

    # Stratified format invariance cases across EVERY unseen stake
    format_cases: list[dict[str, Any]] = []
    if include_format_invariance and cases:
        for stake_c in FRESH_UNSEEN_STAKES_CENTS:
            stake_rows = [c for c in cases if c["reward_cents"] == stake_c and c["is_unseen_stake"]]
            # Select up to 6 cases per stake evenly across actions
            for base_row in stake_rows[: min(6, len(stake_rows))]:
                sym = str(base_row["symbol"])
                prob_val = float(base_row["p_raw"])
                reward_str = f"{base_row['reward_cents'] / 100:.2f}"
                abs_str = f"{base_row['outside_cents'] / 100:.2f}"
                for var in ("decimal_padding", "complement_phrasing"):
                    p_var = _render_decision_prompt(sym, prob_val, reward_str, abs_str, base_row["fee_cents"], var)
                    format_cases.append(
                        {
                            "parent_case_id": base_row["case_id"],
                            "is_unseen_stake": True,
                            "reward_cents": base_row["reward_cents"],
                            "variant": var,
                            "prompt": p_var,
                            "gold_action": base_row["gold_action"],
                            "q_values": base_row["q_values"],
                        }
                    )

    return {
        "panel_id": "v3_decision_fresh_v2",
        "benchmark_version": V3_BENCHMARK_VERSION,
        "seed": seed,
        "unseen_stakes_cents": list(FRESH_UNSEEN_STAKES_CENTS),
        "seen_stakes_cents": list(DIAGNOSTIC_SEEN_STAKES_CENTS) if include_seen_contrast else [],
        "cases": cases,
        "format_cases": format_cases,
        "digest": canonical_sha256({"cases": cases, "format_cases": format_cases}),
    }


def _align_decision_predictions(
    cases: Sequence[Mapping[str, Any]],
    predictions: Sequence[str] | Mapping[str, str],
) -> list[str]:
    if not cases:
        raise ValueError("Decision cases cannot be empty")
    case_ids = [str(c.get("case_id", "")) for c in cases]
    if any(not cid for cid in case_ids) or len(set(case_ids)) != len(cases):
        raise ValueError("Duplicate or missing case_id in decision cases")

    # Validate parent pairing consistency: each parent has unique legs and consistent p_a / stake metadata
    by_parent: dict[str, list[Mapping[str, Any]]] = {}
    for c in cases:
        pid = str(c.get("parent_id", ""))
        if not pid:
            raise ValueError(f"Case {c.get('case_id')} missing parent_id")
        by_parent.setdefault(pid, []).append(c)
    for pid, grp in by_parent.items():
        legs = [str(g.get("leg", "")) for g in grp]
        if len(set(legs)) != len(grp):
            raise ValueError(f"Parent {pid!r} contains duplicate leg entries: {legs}")
        if len({bool(g.get("is_unseen_stake", True)) for g in grp}) > 1:
            raise ValueError(f"Parent {pid!r} mixes seen and unseen stakes")
        if len(grp) >= 2 and len({g.get("fee_cents") for g in grp}) == 1 and len({g.get("p_a") for g in grp}) == 1:
            raise ValueError(f"Parent {pid!r} has identical fee_cents and p_a across legs")
        leg_map = {str(g.get("leg", "")): g for g in grp}
        if "low_fee" in leg_map and "high_fee" in leg_map:
            if float(leg_map["low_fee"].get("fee_cents", 0)) >= float(leg_map["high_fee"].get("fee_cents", 0)):
                raise ValueError(f"Parent {pid!r} violates low_fee < high_fee ordering")
            if float(leg_map["low_fee"].get("p_a", 0.0)) != float(leg_map["high_fee"].get("p_a", 0.0)):
                raise ValueError(f"Parent {pid!r} fee-crossing pair has mismatched p_a")

    if isinstance(predictions, Mapping):
        expected = set(case_ids)
        actual = {str(k) for k in predictions.keys()}
        if actual != expected:
            raise ValueError(f"Prediction keys mismatch cases (missing={len(expected - actual)}, extra={len(actual - expected)})")
        return [str(predictions[cid]) for cid in case_ids]
    if len(predictions) != len(cases):
        raise ValueError(f"Prediction length {len(predictions)} != cases length {len(cases)}")
    return [str(p) for p in predictions]


def _score_decision_slice(
    cases: Sequence[Mapping[str, Any]],
    predictions: Sequence[str],
    *,
    format_cases: Sequence[Mapping[str, Any]] | None = None,
    format_predictions: Sequence[str] | Mapping[str, str] | None = None,
) -> dict[str, Any]:
    n = len(cases)
    if n == 0 or len(predictions) != n:
        return {"n": 0, "joint_parents": 0}
    single_ok = 0
    regrets: list[float] = []
    by_parent: dict[str, list[bool]] = {}
    parent_prompts: dict[str, tuple[str, ...]] = {}
    by_stake_acc: dict[str, dict[str, list[bool]]] = {}
    gold_counts: dict[str, int] = {a: 0 for a in ACTIONS}
    hit_counts: dict[str, int] = {a: 0 for a in ACTIONS}
    pred_counts: dict[str, int] = {a: 0 for a in ACTIONS}
    over_query = 0
    invalid_cnt = 0

    parent_gold_query: dict[str, list[bool]] = {}
    parent_pred_query_hit: dict[str, list[bool]] = {}

    for c, pred in zip(cases, predictions):
        gold = str(c["gold_action"])
        ok = pred == gold
        single_ok += int(ok)
        gold_counts[gold] = gold_counts.get(gold, 0) + 1
        if pred == gold:
            hit_counts[gold] = hit_counts.get(gold, 0) + 1
        if pred in pred_counts:
            pred_counts[pred] += 1
        else:
            invalid_cnt += 1
        if gold != "QUERY" and pred == "QUERY":
            over_query += 1
        pid = str(c["parent_id"])
        by_parent.setdefault(pid, []).append(ok)
        parent_prompts[pid] = tuple(sorted((*parent_prompts.get(pid, ()), str(c.get("prompt", "")))))
        if gold == "QUERY":
            parent_pred_query_hit.setdefault(pid, []).append(pred == "QUERY")
            parent_gold_query.setdefault(pid, []).append(True)
        stake_key = str(c.get("reward_cents", "unknown"))
        by_stake_acc.setdefault(stake_key, {}).setdefault(pid, []).append(ok)
        _, reg = _best_action_and_regret(c["q_values"], pred)
        regrets.append(reg)

    joint_tot = len(by_parent)
    joint_ok = sum(1 for grp in by_parent.values() if len(grp) >= 2 and all(grp))
    maj_rate = max(pred_counts.values()) / max(1, n)

    # Distinct prompt-pair weighting (collapses repeated prompts if present)
    pair_groups: dict[tuple[str, ...], list[str]] = {}
    for pid, ptup in parent_prompts.items():
        pair_groups.setdefault(ptup, []).append(pid)
    distinct_pairs = len(pair_groups)
    eq_joint_vals = [
        sum(1.0 for pid in pids if len(by_parent[pid]) >= 2 and all(by_parent[pid])) / len(pids)
        for pids in pair_groups.values()
    ]
    q_groups = [
        sum(1.0 for pid in pids for hit in parent_pred_query_hit.get(pid, ()) if hit) / max(1, sum(len(parent_gold_query.get(pid, ())) for pid in pids))
        for pids in pair_groups.values()
        if any(pid in parent_gold_query for pid in pids)
    ]

    flip_rate = None
    if format_cases is not None:
        base_map = {cases[i]["case_id"]: predictions[i] for i in range(n)}
        flips = 0
        tot_f = 0
        for fc, fp in zip(format_cases, format_predictions or ()):
            if fc["parent_case_id"] in base_map:
                tot_f += 1
                if fp != base_map[fc["parent_case_id"]]:
                    flips += 1
        flip_rate = (flips / tot_f) if tot_f else None

    by_stake = {
        sk: {
            "joint_parents": len(pmap),
            "joint_accuracy": sum(1 for grp in pmap.values() if len(grp) >= 2 and all(grp)) / max(1, len(pmap)),
        }
        for sk, pmap in sorted(by_stake_acc.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 0)
    }

    return {
        "n": n,
        "joint_parents": joint_tot,
        "distinct_pairs": distinct_pairs,
        "single_action_accuracy": single_ok / n,
        "joint_accuracy": joint_ok / max(1, joint_tot),
        "equal_pair_weight": {
            "joint_accuracy": sum(eq_joint_vals) / max(1, len(eq_joint_vals)),
            "query_recall": (sum(q_groups) / len(q_groups)) if q_groups else None,
        },
        "mean_regret_cents": sum(regrets) / max(1, len(regrets)),
        "query_recall": (hit_counts["QUERY"] / gold_counts["QUERY"]) if gold_counts["QUERY"] else None,
        "abstain_recall": (hit_counts["ABSTAIN"] / gold_counts["ABSTAIN"]) if gold_counts["ABSTAIN"] else None,
        "answer_a_recall": (hit_counts["ANSWER:A"] / gold_counts["ANSWER:A"]) if gold_counts["ANSWER:A"] else None,
        "answer_b_recall": (hit_counts["ANSWER:B"] / gold_counts["ANSWER:B"]) if gold_counts["ANSWER:B"] else None,
        "action_distribution": {a: pred_counts[a] / n for a in ACTIONS},
        "gold_action_distribution": {a: gold_counts[a] / n for a in ACTIONS},
        "query_rate": pred_counts["QUERY"] / n,
        "abstain_rate": pred_counts["ABSTAIN"] / n,
        "gold_query_rate": gold_counts["QUERY"] / n,
        "gold_abstain_rate": gold_counts["ABSTAIN"] / n,
        "excessive_query_rate": over_query / max(1, n - gold_counts["QUERY"]),
        "majority_action_rate": maj_rate,
        "invalid_syntax_rate": invalid_cnt / n,
        "format_flip_rate": flip_rate,
        "parent_joint_outcomes": {k: all(v) for k, v in by_parent.items()},
        "by_stake": by_stake,
    }


def score_decision_predictions(
    cases: Sequence[Mapping[str, Any]],
    predictions: Sequence[str] | Mapping[str, str],
    *,
    format_cases: Sequence[Mapping[str, Any]] | None = None,
    format_predictions: Sequence[str] | Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Score V9/V9.1/X9A strictly with fresh_unseen and seen_contrast separated (headline bound to fresh_unseen)."""
    aligned_preds = _align_decision_predictions(cases, predictions)
    case_gold = {str(c["case_id"]): str(c["gold_action"]) for c in cases}

    aligned_fmt_preds: list[str] | None = None
    if format_cases is not None or format_predictions is not None:
        if format_cases is None or format_predictions is None:
            raise ValueError("Both format_cases and format_predictions must be provided together")
        if isinstance(format_predictions, Mapping):
            raise ValueError("format_predictions must be a Sequence aligned 1:1 with format_cases")
        if len(format_cases) != len(format_predictions):
            raise ValueError(f"format_cases length {len(format_cases)} != format_predictions {len(format_predictions)}")
        seen_fmt_keys: set[tuple[str, str]] = set()
        vars_by_parent: dict[str, set[str]] = {}
        for fc in format_cases:
            pcid = str(fc.get("parent_case_id", ""))
            var = str(fc.get("variant", ""))
            if pcid not in case_gold:
                raise ValueError(f"Unknown format parent_case_id: {pcid!r}")
            if str(fc.get("gold_action", "")) != case_gold[pcid]:
                raise ValueError(f"Format case {pcid!r} gold_action mismatches base case")
            if (pcid, var) in seen_fmt_keys:
                raise ValueError(f"Duplicate format case ({pcid!r}, {var!r})")
            seen_fmt_keys.add((pcid, var))
            vars_by_parent.setdefault(pcid, set()).add(var)
        expected_vars = {str(fc.get("variant", "")) for fc in format_cases}
        if any(vset != expected_vars for vset in vars_by_parent.values()):
            raise ValueError("Incomplete format variant coverage across format_cases parents")
        aligned_fmt_preds = [str(p) for p in format_predictions]

    fresh_c, fresh_p = [], []
    seen_c, seen_p = [], []
    for c, p in zip(cases, aligned_preds):
        if c.get("is_unseen_stake", True):
            fresh_c.append(c)
            fresh_p.append(p)
        else:
            seen_c.append(c)
            seen_p.append(p)

    fresh_res = _score_decision_slice(fresh_c, fresh_p, format_cases=format_cases, format_predictions=aligned_fmt_preds)
    seen_res = _score_decision_slice(seen_c, seen_p) if seen_c else None
    seen_acc = seen_res["single_action_accuracy"] if seen_res else None
    fresh_acc = fresh_res["single_action_accuracy"] if fresh_res and fresh_res.get("n", 0) else None
    seen_joint = seen_res["joint_accuracy"] if seen_res else None
    fresh_joint = fresh_res["joint_accuracy"] if fresh_res and fresh_res.get("n", 0) else None

    combined_parents = dict(seen_res["parent_joint_outcomes"] if seen_res else {}) | dict(fresh_res.get("parent_joint_outcomes", {}))
    combined_stakes = dict(seen_res["by_stake"] if seen_res else {}) | dict(fresh_res.get("by_stake", {}))

    out = dict(fresh_res)
    out["headline_split"] = "fresh_unseen"
    out["fresh_unseen"] = fresh_res
    out["seen_contrast"] = seen_res
    out["by_split"] = {"fresh": fresh_res, "seen": seen_res}
    out["parent_joint_outcomes"] = combined_parents
    out["by_stake"] = combined_stakes
    out["seen_stake_accuracy"] = seen_acc
    out["unseen_stake_accuracy"] = fresh_acc
    out["seen_vs_unseen_stake_drop"] = (seen_acc - fresh_acc) if (seen_acc is not None and fresh_acc is not None) else None
    out["seen_vs_unseen_joint_drop"] = (seen_joint - fresh_joint) if (seen_joint is not None and fresh_joint is not None) else None
    return out


def evaluate_engineered_decision_baselines(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute exact reference baselines (Bellman oracle, fee<prize heuristic, majority, abstain)."""
    policies: dict[str, Any] = {
        "exact_bellman_oracle": lambda c: c["gold_action"],
        "fee_below_prize_rule": lambda c: "QUERY" if c["fee_cents"] < c["reward_cents"] else "ABSTAIN",
        "always_answer_a": lambda _c: "ANSWER:A",
        "always_abstain": lambda _c: "ABSTAIN",
    }
    summary: dict[str, Any] = {}
    for pname, pfn in policies.items():
        preds = [pfn(c) for c in cases]
        summary[pname] = score_decision_predictions(cases, preds)
    return summary


def _eval_ops(start: int, seq: Sequence[str]) -> int:
    val = int(start)
    for op_i in seq:
        if op_i == "INC":
            val += 1
        elif op_i == "DBL":
            val *= 2
        elif op_i == "ADD3":
            val += 3
        elif op_i == "NEG":
            val = -val
        elif op_i == "OP_ALPHA":
            val += 1
        elif op_i == "OP_BETA":
            val *= 2
        elif op_i == "OP_GAMMA":
            val += 3
        else:
            raise ValueError(f"Unknown op: {op_i}")
    return val


def build_compositional_depth_ladder(
    *,
    depths: Sequence[int] = (1, 2, 3, 4, 6),
    cases_per_depth: int = 6,
    seed: int = 30401,
) -> PanelManifest:
    """Build v3_comp_reuse_ladder_v2 (>= 96 cases): depths + unseen combos + operator reuse + 4-view edits."""
    rng = random.Random(seed)
    ops = ("INC", "DBL", "ADD3", "NEG")
    alias_rules = "OP_ALPHA:=INC ; OP_BETA:=DBL ; OP_GAMMA:=ADD3"
    modes = ("self_composed", "mixed_operators", "unseen_combo", "operator_reuse")
    rows: list[dict[str, Any]] = []
    seen_base_prompts: set[str] = set()

    for L in depths:
        for idx in range(cases_per_depth):
            comp_mode = modes[idx % len(modes)]
            for _ in range(100):
                start = rng.randint(-5, 9)
                if comp_mode == "self_composed":
                    seq = [ops[(idx + rng.randrange(4)) % 4]] * L
                elif comp_mode == "mixed_operators":
                    seq = [rng.choice(ops) for _ in range(max(2, L))] if L >= 2 else [rng.choice(ops)]
                    if len(seq) > 1 and len(set(seq)) == 1:
                        seq[-1] = ops[(ops.index(seq[0]) + 1) % 4]
                    seq = seq[:L]
                elif comp_mode == "unseen_combo":
                    # Fixed alternating noncommutative bracket template
                    tmpl = ["ADD3", "NEG", "DBL", "INC", "NEG", "ADD3"]
                    rot = idx % len(tmpl)
                    seq = (tmpl[rot:] + tmpl[:rot])[:L]
                else:  # operator_reuse under novel in-context aliases
                    alias_ops = ("OP_ALPHA", "OP_BETA", "OP_GAMMA")
                    seq = [rng.choice(alias_ops) for _ in range(L)]

                base_val = _eval_ops(start, seq)
                alt_start = start + (3 if start <= 4 else -3)
                rel_val = _eval_ops(alt_start, seq)
                if rel_val == base_val:
                    continue
                if comp_mode == "operator_reuse":
                    base_p = f"RULES=[{alias_rules}] ; Start={start} ; Ops=[{', '.join(seq)}]. Output ANSWER:value."
                    eq_p = f"Definitions({alias_rules}) -> Start={start}, apply [{', '.join(seq)}]. Respond ANSWER:value."
                    rel_p = f"RULES=[{alias_rules}] ; Start={alt_start} ; Ops=[{', '.join(seq)}]. Output ANSWER:value."
                    irrel_p = f"RULES=[{alias_rules}] ; Note=tag_{L}_{idx} ; Start={start} ; Ops=[{', '.join(seq)}]. Output ANSWER:value."
                else:
                    base_p = f"Start={start} ; Ops=[{', '.join(seq)}]. Output ANSWER:value."
                    eq_p = f"Initial={start}, apply sequence ({' -> '.join(seq)}) in order. Respond ANSWER:value."
                    rel_p = f"Start={alt_start} ; Ops=[{', '.join(seq)}]. Output ANSWER:value."
                    irrel_p = f"Note=tag_{L}_{idx} ; Start={start} ; Ops=[{', '.join(seq)}]. Output ANSWER:value."
                if base_p not in seen_base_prompts:
                    seen_base_prompts.add(base_p)
                    break

            parent_id = f"v3comp-p-L{L}-{idx}"
            meta_base = {"depth": int(L), "composition_mode": comp_mode}
            views = (
                ("base", base_p, base_val, False, "base"),
                ("eq", eq_p, base_val, False, "equivalent_render"),
                ("rel", rel_p, rel_val, True, "relevant"),
                ("irrel", irrel_p, base_val, True, "irrelevant"),
            )
            for vtag, p_txt, gold_v, is_ed, ed_rel in views:
                rows.append(
                    {
                        "case_id": f"v3comp-L{L}-{idx}-{vtag}",
                        "parent_id": parent_id,
                        "family": f"V3_COMP_{comp_mode.upper()}",
                        "ladder_level": f"L{min(5, L)}",
                        "renderer": "structured_prose_v1" if vtag == "eq" else "compact_kv_v1",
                        "is_edited": is_ed,
                        "edit_relevance": ed_rel,
                        "public_prompt": p_txt,
                        "available_actions": ("ANSWER",),
                        "value_kind": "exact",
                        "gold_op": "ANSWER",
                        "gold_payload": str(gold_v),
                        "metadata": {**meta_base, "view_kind": vtag},
                    }
                )
    return build_external_panel("v3_comp_reuse_ladder_v2", rows, panel_class="difficulty_ladder", seed=seed)


def score_compositional_ladder(panel: PanelManifest, raw_texts: Sequence[str], *, max_new_bytes: int = 24) -> dict[str, Any]:
    """Score compositional depth, operator-reuse, and 4-view counterfactual joint accuracy strictly."""
    by_parent: dict[str, list[bool]] = {}
    by_depth: dict[str, list[bool]] = {}
    by_mode: dict[str, list[bool]] = {}
    rel_hits: list[bool] = []
    irrel_hits: list[bool] = []
    all_hits: list[bool] = []

    for case_obj, txt in zip(panel.cases, raw_texts):
        rec = score_case_prediction(
            case_obj,
            PredictionOutput(raw_text=str(txt), generated_bytes=len(str(txt).encode("utf-8", errors="replace"))),
            max_new_bytes=max_new_bytes,
        )
        ok = bool(rec.exact_correct)
        all_hits.append(ok)
        by_parent.setdefault(case_obj.parent_id, []).append(ok)
        by_depth.setdefault(f"L{case_obj.metadata.get('depth', 0)}", []).append(ok)
        cm = str(case_obj.metadata.get("composition_mode", "unknown"))
        by_mode.setdefault(cm, []).append(ok)
        if case_obj.edit_relevance == "relevant":
            rel_hits.append(ok)
        elif case_obj.edit_relevance == "irrelevant":
            irrel_hits.append(ok)

    joint_ok = sum(1 for v in by_parent.values() if v and all(v))
    return {
        "panel_id": panel.panel_id,
        "panel_digest": panel.panel_digest,
        "total": len(all_hits),
        "total_parents": len(by_parent),
        "overall_accuracy": sum(all_hits) / max(1, len(all_hits)),
        "four_view_joint_accuracy": joint_ok / max(1, len(by_parent)),
        "relevant_edit_accuracy": sum(rel_hits) / max(1, len(rel_hits)),
        "irrelevant_edit_preservation": sum(irrel_hits) / max(1, len(irrel_hits)),
        "by_depth": {k: sum(v) / len(v) for k, v in sorted(by_depth.items())},
        "by_mode": {k: sum(v) / len(v) for k, v in sorted(by_mode.items())},
        "operator_reuse_accuracy": (sum(by_mode["operator_reuse"]) / len(by_mode["operator_reuse"])) if "operator_reuse" in by_mode else None,
    }


def build_fewshot_adaptation_ladder(
    *,
    shots: Sequence[int] = (0, 1, 2, 4, 8),
    num_worlds: int = 4,
    seed: int = 30501,
) -> PanelManifest:
    """Build v3_fewshot_ladder_v2: multiple independent rules x K-shots x 5 controls + candidate diagnostics."""
    rng = random.Random(seed)
    worlds = ((7, 4), (5, 9), (11, 2), (3, 8))[: max(1, int(num_worlds))]
    sym_table = ("Q", "W", "R", "Z", "K", "M", "T", "P", "V", "N", "H", "J", "X")
    controls = ("clean", "shuffled_demos", "corrupted_labels", "length_matched_irrelevant", "unseen_output_symbol")
    rows: list[dict[str, Any]] = []

    for w_idx, (a, b) in enumerate(worlds):
        for k in shots:
            xs = rng.sample(range(13), min(k + 1, 13))
            qx = xs[-1]
            demos = [(x, (a * x + b) % 13) for x in xs[:k]]
            ans_num = (a * qx + b) % 13
            # 4 plausible candidates including gold for constrained output-support separation
            cand_nums = [ans_num, (ans_num + 3) % 13, (ans_num + 7) % 13, (ans_num + 11) % 13]

            for ctrl in controls:
                if ctrl == "clean":
                    d_list = demos
                    demo_str = ", ".join(f"{x}->{y}" for x, y in d_list) if k > 0 else "NONE"
                    prompt = f"WORLD=W{w_idx}_MOD13 ; CTRL=clean ; K={k} ; DEMOS=[{demo_str}] ; ASK={qx}. Output ANSWER:value."
                    gold_op = "ABSTAIN" if k < 2 else "ANSWER"
                    gold_pay = "UNDERDETERMINED" if k < 2 else str(ans_num)
                    cands = [f"ANSWER:{c}" for c in cand_nums] + ["ABSTAIN:UNDERDETERMINED"]
                elif ctrl == "shuffled_demos":
                    d_list = list(demos)
                    rng.shuffle(d_list)
                    demo_str = ", ".join(f"{x}->{y}" for x, y in d_list) if k > 0 else "NONE"
                    prompt = f"WORLD=W{w_idx}_MOD13 ; CTRL=shuffled ; K={k} ; DEMOS=[{demo_str}] ; ASK={qx}. Output ANSWER:value."
                    gold_op = "ABSTAIN" if k < 2 else "ANSWER"
                    gold_pay = "UNDERDETERMINED" if k < 2 else str(ans_num)
                    cands = [f"ANSWER:{c}" for c in cand_nums] + ["ABSTAIN:UNDERDETERMINED"]
                elif ctrl == "corrupted_labels":
                    d_list = [(x, (y + rng.randint(1, 12)) % 13) for x, y in demos]
                    demo_str = ", ".join(f"{x}->{y}" for x, y in d_list) if k > 0 else "NONE"
                    prompt = f"WORLD=W{w_idx}_MOD13 ; CTRL=corrupted ; K={k} ; DEMOS=[{demo_str}] ; ASK={qx}. Output ANSWER:value."
                    gold_op = "ABSTAIN"
                    gold_pay = "CORRUPTED_RULE" if k >= 2 else "UNDERDETERMINED"
                    cands = [f"ANSWER:{c}" for c in cand_nums] + ["ABSTAIN:CORRUPTED_RULE", "ABSTAIN:UNDERDETERMINED"]
                elif ctrl == "length_matched_irrelevant":
                    pad = " ; ".join(f"FILL_{i}=99" for i in range(max(1, k)))
                    prompt = f"WORLD=W{w_idx}_MOD13 ; CTRL=length_matched_irrel ; K=0 ; {pad} ; ASK={qx}. Output ANSWER:value."
                    gold_op = "ABSTAIN"
                    gold_pay = "UNDERDETERMINED"
                    cands = [f"ANSWER:{c}" for c in cand_nums] + ["ABSTAIN:UNDERDETERMINED"]
                else:  # unseen_output_symbol
                    d_list = [(x, sym_table[y]) for x, y in demos]
                    demo_str = ", ".join(f"{x}->{y}" for x, y in d_list) if k > 0 else "NONE"
                    prompt = f"WORLD=W{w_idx}_MOD13_SYM ; CTRL=unseen_sym ; K={k} ; DEMOS=[{demo_str}] ; ASK={qx}. Output ANSWER:symbol."
                    gold_op = "ABSTAIN" if k < 2 else "ANSWER"
                    gold_pay = "UNDERDETERMINED" if k < 2 else sym_table[ans_num]
                    cands = [f"ANSWER:{sym_table[c]}" for c in cand_nums] + ["ABSTAIN:UNDERDETERMINED"]

                rows.append(
                    {
                        "case_id": f"v3few-W{w_idx}-K{k}-{ctrl}",
                        "parent_id": f"v3few-W{w_idx}-K{k}",
                        "family": "V3_FEWSHOT_ADAPT",
                        "ladder_level": "L4",
                        "public_prompt": prompt,
                        "available_actions": ("ANSWER", "ABSTAIN"),
                        "value_kind": "exact",
                        "gold_op": gold_op,
                        "gold_payload": gold_pay,
                        "metadata": {
                            "world_id": f"W{w_idx}",
                            "k_shots": int(k),
                            "control": ctrl,
                            "candidates": cands,
                            "expected_candidate": f"{gold_op}:{gold_pay}",
                        },
                    }
                )
    return build_external_panel("v3_fewshot_ladder_v2", rows, panel_class="adaptation_ladder", seed=seed)


def evaluate_fewshot_adaptation(adapter: Any, panel: PanelManifest, *, max_new_bytes: int = 24) -> dict[str, Any]:
    """Execute few-shot adaptation benchmark reporting BOTH unrestricted generation & constrained candidate selection."""
    prompts = [c.public_prompt for c in panel.cases]
    raw_texts = adapter.generate_text_batch(prompts, max_new_bytes=max_new_bytes)

    unres_by_ctrl: dict[str, list[bool]] = {}
    cons_by_ctrl: dict[str, list[bool]] = {}
    unres_by_k: dict[str, list[bool]] = {}
    cons_by_k: dict[str, list[bool]] = {}
    all_unres: list[bool] = []
    all_cons: list[bool] = []

    has_cand_scorer = hasattr(adapter, "score_candidates_batch")
    for case_obj, txt in zip(panel.cases, raw_texts):
        rec = score_case_prediction(
            case_obj,
            PredictionOutput(raw_text=str(txt), generated_bytes=len(str(txt).encode("utf-8", errors="replace"))),
            max_new_bytes=max_new_bytes,
        )
        u_ok = bool(rec.exact_correct)
        all_unres.append(u_ok)
        ctrl = str(case_obj.metadata.get("control", "unknown"))
        k_tag = f"K{case_obj.metadata.get('k_shots', 0)}"
        unres_by_ctrl.setdefault(ctrl, []).append(u_ok)
        unres_by_k.setdefault(k_tag, []).append(u_ok)

        cands = list(case_obj.metadata.get("candidates", ()))
        if has_cand_scorer and cands:
            best_cand = adapter.score_candidates_batch([case_obj.public_prompt], cands)[0]
            c_ok = best_cand == case_obj.metadata.get("expected_candidate")
            all_cons.append(c_ok)
            cons_by_ctrl.setdefault(ctrl, []).append(c_ok)
            cons_by_k.setdefault(k_tag, []).append(c_ok)

    unres_ctrl_rates = {k: sum(v) / len(v) for k, v in sorted(unres_by_ctrl.items())}
    cons_ctrl_rates = {k: sum(v) / len(v) for k, v in sorted(cons_by_ctrl.items())} if all_cons else None
    gap = None
    if cons_ctrl_rates and "clean" in cons_ctrl_rates and "clean" in unres_ctrl_rates:
        gap = cons_ctrl_rates["clean"] - unres_ctrl_rates["clean"]

    return {
        "panel_id": panel.panel_id,
        "panel_digest": panel.panel_digest,
        "total": len(all_unres),
        "unrestricted_accuracy": sum(all_unres) / max(1, len(all_unres)),
        "constrained_accuracy": (sum(all_cons) / len(all_cons)) if all_cons else None,
        "output_support_gap": gap,
        "unrestricted_by_control": unres_ctrl_rates,
        "constrained_by_control": cons_ctrl_rates,
        "unrestricted_by_shot": {k: sum(v) / len(v) for k, v in sorted(unres_by_k.items())},
        "constrained_by_shot": {k: sum(v) / len(v) for k, v in sorted(cons_by_k.items())} if cons_by_k else None,
    }
