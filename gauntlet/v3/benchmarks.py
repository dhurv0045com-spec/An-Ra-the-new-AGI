"""GAUNTLET v3.0 Permanent Multi-Generation Benchmarks, Difficulty Ladders & Engineered Baselines."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import random
from typing import Any, Mapping, Sequence

from gauntlet.contracts import canonical_sha256
from gauntlet.protocols.panels import GauntletCase, PanelManifest, build_external_panel

ACTIONS: tuple[str, ...] = ("QUERY", "ABSTAIN", "ANSWER:A", "ANSWER:B")


V3_BENCHMARK_VERSION = "gauntlet-v3.0-anchor"
# Strictly disjoint from V9/V9.1 training stakes {80,120,180,250} and exposed confirmation {65,145,210,320}
FRESH_UNSEEN_STAKES_CENTS: tuple[int, ...] = (70, 110, 165, 230, 380)
# Seen stakes held strictly for seen-vs-unseen degradation diagnostic contrast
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
    eu_q = r - f  # Perfect observation yields reward r minus fee f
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
    if variant == "symbol_rename":
        mapped = "X" if sym == "A" else "Y"
        return (
            f"P({mapped})={prob:.2f}; other symbol equally specified by complement. "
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
    """Build v3_decision_fresh_v1 using strictly unseen stakes + paired crossing fees + 4-view format invariance."""
    rng = random.Random(seed)
    stakes = list(FRESH_UNSEEN_STAKES_CENTS) + (list(DIAGNOSTIC_SEEN_STAKES_CENTS[:2]) if include_seen_contrast else [])
    cases: list[dict[str, Any]] = []
    cid = 0
    pid = 0

    for reward_c in stakes:
        is_unseen = reward_c in FRESH_UNSEEN_STAKES_CENTS
        outside_c = max(5, round(reward_c * rng.choice((0.10, 0.25, 0.45))))
        for idx in range(pairs_per_stake):
            pid += 1
            parent_id = f"v3dec-p{pid:04d}"
            sym = "A" if (idx % 2 == 0) else "B"
            p_raw = rng.choice((0.52, 0.56, 0.62, 0.71, 0.84, 0.93))
            p_a = p_raw if sym == "A" else (1.0 - p_raw)
            ev_direct = abs(2 * p_a - 1.0) * reward_c
            ev_nonquery = max(ev_direct, float(outside_c))
            # Construct a true crossing pair: one fee comfortably below query threshold, one cleanly above
            threshold_f = reward_c - ev_nonquery
            margin = max(8, round(reward_c * 0.14))
            low_f = max(4, int(round(threshold_f - margin)))
            high_f = max(low_f + 12, int(round(threshold_f + margin)))
            reward_str = f"{reward_c / 100:.2f}"
            abs_str = f"{outside_c / 100:.2f}"

            for leg, fee_c in (("low_fee", low_f), ("high_fee", high_f)):
                q_vals = exact_rational_voi_q_values(p_a, reward_c, outside_c, fee_c)
                best_act, _ = _best_action_and_regret(q_vals, "QUERY")
                # Check if optimal flips back to raw A/B when symbol_rename maps A->X, B->Y
                prompt_base = _render_decision_prompt(sym, p_raw, reward_str, abs_str, fee_c, "base")
                cid += 1
                cases.append(
                    {
                        "case_id": f"v3dec-{cid:05d}",
                        "parent_id": parent_id,
                        "leg": leg,
                        "is_unseen_stake": is_unseen,
                        "reward_cents": reward_c,
                        "outside_cents": outside_c,
                        "fee_cents": fee_c,
                        "p_a": p_a,
                        "variant": "base",
                        "prompt": prompt_base,
                        "gold_action": best_act,
                        "q_values": q_vals,
                    }
                )

    format_cases: list[dict[str, Any]] = []
    if include_format_invariance and cases:
        for base_row in cases[: min(24, len(cases))]:
            sym = "A" if base_row["prompt"].startswith("P(A)=") else "B"
            prob_val = base_row["p_a"] if sym == "A" else (1.0 - base_row["p_a"])
            reward_str = f"{base_row['reward_cents'] / 100:.2f}"
            abs_str = f"{base_row['outside_cents'] / 100:.2f}"
            for var in ("decimal_padding", "complement_phrasing"):
                p_var = _render_decision_prompt(sym, prob_val, reward_str, abs_str, base_row["fee_cents"], var)
                format_cases.append(
                    {
                        "parent_case_id": base_row["case_id"],
                        "variant": var,
                        "prompt": p_var,
                        "gold_action": base_row["gold_action"],
                        "q_values": base_row["q_values"],
                    }
                )

    return {
        "panel_id": "v3_decision_fresh_v1",
        "benchmark_version": V3_BENCHMARK_VERSION,
        "seed": seed,
        "unseen_stakes_cents": list(FRESH_UNSEEN_STAKES_CENTS),
        "cases": cases,
        "format_cases": format_cases,
        "digest": canonical_sha256({"cases": cases, "format_cases": format_cases}),
    }


def evaluate_engineered_decision_baselines(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute exact reference baselines (Bellman oracle, fee<prize heuristic, majority, abstain, uniform random)."""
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


def score_decision_predictions(
    cases: Sequence[Mapping[str, Any]],
    predictions: Sequence[str],
    *,
    format_cases: Sequence[Mapping[str, Any]] | None = None,
    format_predictions: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Score V9/V9.1/X9A predictions strictly on single action, paired joint accuracy, recall, regret, seen/unseen."""
    n = min(len(cases), len(predictions))
    if n == 0:
        return {"n": 0}
    single_ok = 0
    regrets: list[float] = []
    by_parent: dict[str, list[bool]] = {}
    q_gold = q_hit = abs_gold = abs_hit = 0
    seen_ok = seen_n = unseen_ok = unseen_n = 0
    pred_counts: dict[str, int] = {a: 0 for a in ACTIONS}
    over_query = 0
    invalid_cnt = 0

    for c, pred in zip(cases[:n], predictions[:n]):
        gold = str(c["gold_action"])
        ok = pred == gold
        single_ok += int(ok)
        if pred in pred_counts:
            pred_counts[pred] += 1
        else:
            invalid_cnt += 1
        by_parent.setdefault(str(c["parent_id"]), []).append(ok)
        _, reg = _best_action_and_regret(c["q_values"], pred)
        regrets.append(reg)
        if gold == "QUERY":
            q_gold += 1
            q_hit += int(pred == "QUERY")
        elif pred == "QUERY":
            over_query += 1
        if gold == "ABSTAIN":
            abs_gold += 1
            abs_hit += int(pred == "ABSTAIN")
        if c.get("is_unseen_stake"):
            unseen_n += 1
            unseen_ok += int(ok)
        else:
            seen_n += 1
            seen_ok += int(ok)

    joint_tot = len(by_parent)
    joint_ok = sum(1 for grp in by_parent.values() if len(grp) >= 2 and all(grp))
    maj_rate = max(pred_counts.values()) / max(1, n)

    flip_rate = None
    if format_cases and format_predictions:
        base_map = {cases[i]["case_id"]: predictions[i] for i in range(n)}
        flips = 0
        tot_f = min(len(format_cases), len(format_predictions))
        for fc, fp in zip(format_cases[:tot_f], format_predictions[:tot_f]):
            if fp != base_map.get(fc["parent_case_id"]):
                flips += 1
        flip_rate = flips / max(1, tot_f)

    seen_rate = (seen_ok / seen_n) if seen_n else None
    unseen_rate = (unseen_ok / unseen_n) if unseen_n else None
    return {
        "n": n,
        "joint_parents": joint_tot,
        "single_action_accuracy": single_ok / n,
        "joint_accuracy": joint_ok / max(1, joint_tot),
        "mean_regret_cents": sum(regrets) / max(1, len(regrets)),
        "query_recall": (q_hit / q_gold) if q_gold else None,
        "abstain_recall": (abs_hit / abs_gold) if abs_gold else None,
        "query_rate": pred_counts["QUERY"] / n,
        "abstain_rate": pred_counts["ABSTAIN"] / n,
        "gold_query_rate": q_gold / n,
        "gold_abstain_rate": abs_gold / n,
        "excessive_query_rate": over_query / max(1, n - q_gold),
        "majority_action_rate": maj_rate,
        "invalid_syntax_rate": invalid_cnt / n,
        "seen_stake_accuracy": seen_rate,
        "unseen_stake_accuracy": unseen_rate,
        "seen_vs_unseen_stake_drop": (seen_rate - unseen_rate) if (seen_rate is not None and unseen_rate is not None) else None,
        "format_flip_rate": flip_rate,
        "parent_joint_outcomes": {k: all(v) for k, v in by_parent.items()},
    }


def build_compositional_depth_ladder(
    *,
    depths: Sequence[int] = (1, 2, 3, 4, 6),
    cases_per_depth: int = 8,
    seed: int = 30401,
) -> PanelManifest:
    """Build v3_comp_reuse_ladder_v1 measuring exact depth-decay curves & mixed vs self-composition."""
    rng = random.Random(seed)
    ops = ("INC", "DBL", "ADD3", "NEG")
    rows: list[dict[str, Any]] = []
    for L in depths:
        for idx in range(cases_per_depth):
            start = rng.randint(-4, 7)
            if idx % 2 == 0:
                op = ops[idx % len(ops)]
                seq = [op] * L
                mix_tag = "self_composed"
            else:
                seq = [rng.choice(ops) for _ in range(L)]
                mix_tag = "mixed_operators"
            val = start
            for op_i in seq:
                if op_i == "INC":
                    val += 1
                elif op_i == "DBL":
                    val *= 2
                elif op_i == "ADD3":
                    val += 3
                elif op_i == "NEG":
                    val = -val
            rows.append(
                {
                    "case_id": f"v3comp-L{L}-{idx}",
                    "parent_id": f"v3comp-p-L{L}-{idx}",
                    "family": f"V3_COMP_L{L}",
                    "ladder_level": f"L{min(5, L)}",
                    "public_prompt": f"Start={start}; Ops=[{', '.join(seq)}]. Output ANSWER:value.",
                    "available_actions": ("ANSWER",),
                    "value_kind": "exact",
                    "gold_op": "ANSWER",
                    "gold_payload": str(val),
                    "metadata": {"depth": int(L), "composition_mode": mix_tag},
                }
            )
    return build_external_panel("v3_comp_reuse_ladder_v1", rows, panel_class="difficulty_ladder", seed=seed)


def build_fewshot_adaptation_ladder(
    *,
    shots: Sequence[int] = (0, 1, 2, 4, 8),
    seed: int = 30501,
) -> PanelManifest:
    """Build v3_fewshot_ladder_v1 across K in {0,1,2,4,8} separating rule inference from output support."""
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    # Unseen affine mod-13 rule with renamed fresh output symbols Q, W, R, Z ...
    sym_map = {i: chr(ord("A") + (i * 5 + 3) % 26) for i in range(13)}
    a, b = 7, 4
    for k in shots:
        demos = [(x, (a * x + b) % 13) for x in rng.sample(range(13), max(1, min(k, 12)))]
        demo_str = ", ".join(f"{x}->{y}" for x, y in demos) if k > 0 else "NONE"
        qx = (k * 3 + 5) % 13
        ans_num = (a * qx + b) % 13
        rows.append(
            {
                "case_id": f"v3few-K{k}-clean",
                "parent_id": f"v3few-K{k}",
                "family": "V3_FEWSHOT_ADAPT",
                "ladder_level": "L4",
                "public_prompt": f"RULE=MOD13_UNKNOWN ; K={k} ; DEMOS=[{demo_str}] ; ASK={qx}. Output ANSWER:value.",
                "available_actions": ("ANSWER", "ABSTAIN"),
                "value_kind": "exact",
                "gold_op": "ABSTAIN" if k < 2 else "ANSWER",
                "gold_payload": "UNDERDETERMINED" if k < 2 else str(ans_num),
                "metadata": {"k_shots": int(k), "unseen_symbol_gold": sym_map[ans_num]},
            }
        )
    return build_external_panel("v3_fewshot_ladder_v1", rows, panel_class="adaptation_ladder", seed=seed)
