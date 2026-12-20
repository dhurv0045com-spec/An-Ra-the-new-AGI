#!/usr/bin/env python3
"""
ELENDIL V9.5 — Reproducible Proofs, Exact Enumerators, Test Vectors & CPU Probes

Covers all 6 mandate items with explicit epistemic labels:
  [THEOREM] / [COUNTEREXAMPLE] using exact `fractions.Fraction` arithmetic where discrete.
  [CPU-PROBE] deterministic seeded simulations (NO GPU dependency, NOT GPU evidence).

Outputs: Magneto/v95_campaign/v95_results.json (with deterministic SHA-256 receipt).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import random
from fractions import Fraction
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from v95_candidate_and_sham import (
    MarginCalibratedConsistencySelector,
    MatchedPermutationSham,
    SelectorConfig,
    argmax,
    softmax,
    top2_margin,
)


def frac(n: int, d: int = 1) -> Fraction:
    return Fraction(n, d)


# ---------------------------------------------------------------------------
# 1. Minimal Forward Model, Margin Condition, Counterexample & Identifiability
# ---------------------------------------------------------------------------
def run_item1_margin_and_identifiability() -> Dict:
    # Exact counterexample: local intact (y* = 0, margin 2), shared perturbs (spread 3 > 2)
    l_loc = [frac(5), frac(3), frac(2)]
    l_sh = [frac(0), frac(3), frac(0)]
    y_star = 0
    gamma_loc = l_loc[y_star] - max(l_loc[c] for c in range(3) if c != y_star)
    delta_sh = max(l_sh[c] - l_sh[y_star] for c in range(3) if c != y_star)
    l_comb = [a + b for a, b in zip(l_loc, l_sh)]
    pred_comb = max(range(3), key=lambda c: l_comb[c])
    assert gamma_loc == frac(2)
    assert delta_sh == frac(3)
    assert delta_sh > gamma_loc
    assert pred_comb == 1 != y_star

    # Exact survival check: scaling shared by 1/2 gives spread 3/2 < 2 -> survives!
    l_sh_safe = [frac(1, 2) * v for v in l_sh]
    delta_sh_safe = max(l_sh_safe[c] - l_sh_safe[y_star] for c in range(3) if c != y_star)
    l_comb_safe = [a + b for a, b in zip(l_loc, l_sh_safe)]
    pred_safe = max(range(3), key=lambda c: l_comb_safe[c])
    assert delta_sh_safe == frac(3, 2) < gamma_loc
    assert pred_safe == y_star

    # Boundary equality witness: delta_sh == gamma_loc == 2 -> exact tie (fragile!)
    l_sh_tie = [frac(0), frac(2), frac(0)]
    l_comb_tie = [a + b for a, b in zip(l_loc, l_sh_tie)]
    assert l_comb_tie[0] == l_comb_tie[1] == frac(5)

    # Non-identifiability witness: (l_loc - d, l_sh + d) produces IDENTICAL combined logits!
    d = frac(7, 2)
    shift_vec = [d, -d, frac(1)]
    l_loc_alt = [a - s for a, s in zip(l_loc, shift_vec)]
    l_sh_alt = [b + s for b, s in zip(l_sh, shift_vec)]
    l_comb_alt = [a + b for a, b in zip(l_loc_alt, l_sh_alt)]
    assert l_comb_alt == l_comb
    # Notice the local winner even FLIPS to class 1 while combined logits are byte-identical!
    assert max(range(3), key=lambda c: l_loc_alt[c]) == 1

    # Also test soft-perturbation pre-readout norm bound on 1000 random 3-class trials
    rng = random.Random(951)
    violations = 0
    for _ in range(1000):
        ll = [rng.uniform(-4, 4) for _ in range(3)]
        ys = argmax(ll)
        gl = ll[ys] - max(ll[c] for c in range(3) if c != ys)
        ls = [rng.uniform(-2, 2) for _ in range(3)]
        inf_norm = max(abs(v) for v in ls)
        lc = [a + b for a, b in zip(ll, ls)]
        if gl > 2.0 * inf_norm and argmax(lc) != ys:
            violations += 1
    assert violations == 0

    return {
        "status": "VERIFIED",
        "counterexample": {
            "l_loc": [str(x) for x in l_loc],
            "l_sh": [str(x) for x in l_sh],
            "l_comb": [str(x) for x in l_comb],
            "y_star": y_star,
            "pred_comb": pred_comb,
            "gamma_loc": str(gamma_loc),
            "delta_sh": str(delta_sh),
        },
        "survival_scaled_half": {
            "delta_sh_safe": str(delta_sh_safe),
            "pred_safe": pred_safe,
            "strict_margin_holds": True,
        },
        "boundary_tie_value": str(l_comb_tie[0]),
        "non_identifiability_alt_local_winner": 1,
        "sufficient_2linf_violations_out_of_1000": violations,
    }


# ---------------------------------------------------------------------------
# 2. Depth Compounding: Discrete, Soft-State, Correlated Routing, Recovery
# ---------------------------------------------------------------------------
def run_item2_depth_compounding() -> Dict:
    rng = random.Random(952)
    trials = 2000

    # (a) Discrete independent mistakes: p = 0.05 across L in {4, 12, 25, 40}
    p = 0.05
    discrete_table = {}
    for L in (4, 12, 25, 40):
        exact_fail = 1.0 - (1.0 - p) ** L
        union_bnd = min(L * p, 99.0)
        emp_fail = sum(1 for _ in range(trials) if any(rng.random() < p for _ in range(L))) / trials
        discrete_table[str(L)] = {
            "emp_fail": round(emp_fail, 4),
            "exact_fail": round(exact_fail, 4),
            "raw_union_Lp": round(L * p, 4),
            "union_vacuous": (L * p) >= 1.0,
        }

    # (b) Soft-state drift vs contraction ceiling vs vacuous near rho=1 / simplex diameter
    soft_table = {}
    delta = 0.08
    for lam in (0.6, 0.98, 1.05):
        max_emp = 0.0
        for _ in range(500):
            e = 0.0
            for _ in range(30):
                e = lam * e + rng.uniform(-delta, delta)
                max_emp = max(max_emp, abs(e))
        ceil = delta / (1.0 - lam) if lam < 1.0 else delta * (lam ** 30 - 1.0) / (lam - 1.0)
        soft_table[f"lam_{lam}"] = {
            "emp_max_abs_err_L30": round(max_emp, 4),
            "analytic_bound": round(ceil, 4),
            "vacuous_on_prob_simplex_gt2": ceil > 2.0,
        }

    # (c) Correlated routing errors vs independence assumption (marginal p = 0.05!)
    # Compare: (i) i.i.d. p=0.05, (ii) common-mode shock pi=0.05, (iii) sticky Markov chain (stay_bad=0.80)
    # Detailed balance for marginal p=0.05, stay_bad q=0.80:
    # r * (1 - p) = p * (1 - q) => r = (0.05 * 0.20) / 0.95 = 0.0105263
    L_corr = 25
    q_stay = 0.80
    r_enter = (p * (1.0 - q_stay)) / (1.0 - p)
    iid_any = sum(1 for _ in range(trials) if any(rng.random() < p for _ in range(L_corr))) / trials
    common_any = sum(1 for _ in range(trials) if (rng.random() < p)) / trials  # shock flips entire rollout!
    markov_any = 0
    for _ in range(trials):
        bad = rng.random() < p
        hit = bad
        for _ in range(L_corr - 1):
            bad = (rng.random() < q_stay) if bad else (rng.random() < r_enter)
            if bad:
                hit = True
        if hit:
            markov_any += 1
    markov_exact = 1.0 - (1.0 - p) * ((1.0 - r_enter) ** (L_corr - 1))

    # Opposite correlation trap: 3-way majority vote under i.i.d. vs common shock pi=0.05!
    maj_iid_exact = 3 * p * p - 2 * p * p * p
    maj_common_exact = p  # correlation destroys voting!

    # (d) Recovery via register overwrite (reset clears prior errors!)
    # Compare 12-step program with NO overwrite vs overwrite at step 6
    p_step = 0.15
    no_ov_fail = 1.0 - (1.0 - p_step) ** 12
    # With overwrite at step 6 (clean reset), only steps 7..12 matter!
    ov_fail_exact = 1.0 - (1.0 - p_step) ** 6
    ov_emp_fail = 0
    for _ in range(trials):
        err = False
        for t in range(12):
            if t == 6:
                err = False  # exact overwrite clears prior error
            if rng.random() < p_step:
                err = True
        if err:
            ov_emp_fail += 1

    return {
        "discrete_iid_p005": discrete_table,
        "soft_state_L30_delta008": soft_table,
        "correlated_routing_L25_marginal_p005": {
            "iid_any_fail_emp": round(iid_any, 4),
            "common_shock_any_fail_emp": round(common_any, 4),
            "sticky_markov_any_fail_emp": round(markov_any / trials, 4),
            "sticky_markov_any_fail_exact": round(markov_exact, 4),
            "majority3_iid_exact": round(maj_iid_exact, 6),
            "majority3_common_shock_exact": round(maj_common_exact, 6),
        },
        "recovery_overwrite_L12_p015": {
            "no_overwrite_exact_fail": round(no_ov_fail, 4),
            "overwrite_step6_exact_fail": round(ov_fail_exact, 4),
            "overwrite_step6_emp_fail": round(ov_emp_fail / trials, 4),
        },
    }


# ---------------------------------------------------------------------------
# 3. Inference-Time Selector vs Baselines, Oracle, Confidence Failure & Sham
# ---------------------------------------------------------------------------
def run_item3_selector_benchmark() -> Dict:
    rng = random.Random(953)
    sel = MarginCalibratedConsistencySelector(SelectorConfig(lam_var=5.0, m_cap=3.0))
    sham = MatchedPermutationSham(SelectorConfig(lam_var=5.0, m_cap=3.0))

    # Build 400 synthetic 3-class episodes across 3 regimes:
    #  (A) 150 "suppressed old op": local RIGHT (modest, invariant), shared WRONG (overconfident, brittle!)
    #  (B) 150 "new task beyond local": local WEAK/WRONG (flat, noisy), shared RIGHT (confident, invariant)
    #  (C) 100 "local invariant right, shared mild right/wrong": mixed realistic tie-break
    # Also build a separate "adversarial nuisance" failure regime (D, 100 cases) where the nuisance
    # edit accidentally changes the true answer, showing honestly where MCCS breaks!
    episodes = []
    for _ in range(150):
        y = rng.randrange(3)
        wrong = (y + 1 + rng.randrange(2)) % 3
        loc = [rng.gauss(0.5, 0.2) for _ in range(3)]
        loc[y] = rng.uniform(2.6, 3.6)
        loc_n = [v + rng.gauss(0.0, 0.08) for v in loc]
        sh = [rng.gauss(0.0, 0.3) for _ in range(3)]
        sh[wrong] = rng.uniform(9.0, 18.0)  # overconfident shortcut!
        sh_n = [rng.gauss(0.0, 0.3) for _ in range(3)]
        sh_n[(wrong + 1) % 3] = rng.uniform(9.0, 18.0)  # flips under nuisance edit!
        episodes.append(("A_suppressed_old", y, loc, sh, loc_n, sh_n))

    for _ in range(150):
        y = rng.randrange(3)
        loc = [rng.gauss(0.0, 0.25) for _ in range(3)]
        loc_n = [v + rng.gauss(0.0, 0.6) for v in loc]  # noisy out-of-coverage local
        sh = [rng.gauss(0.0, 0.2) for _ in range(3)]
        sh[y] = rng.uniform(3.0, 4.5)  # well-calibrated new task skill
        sh_n = [v + rng.gauss(0.0, 0.1) for v in sh]
        episodes.append(("B_new_task", y, loc, sh, loc_n, sh_n))

    for _ in range(100):
        y = rng.randrange(3)
        loc = [rng.gauss(0.0, 0.2) for _ in range(3)]
        loc[y] = rng.uniform(2.5, 3.5)
        loc_n = [v + rng.gauss(0.0, 0.1) for v in loc]
        sh = [rng.gauss(0.0, 0.2) for _ in range(3)]
        sh_target = y if rng.random() < 0.7 else (y + 1) % 3
        sh[sh_target] = rng.uniform(2.0, 3.2)
        sh_n = [v + rng.gauss(0.0, 0.15 if sh_target == y else 1.2) for v in sh]
        episodes.append(("C_mixed", y, loc, sh, loc_n, sh_n))

    adv_episodes = []
    for _ in range(100):
        y = rng.randrange(3)
        wrong = (y + 1) % 3
        # Local is modestly wrong & invariant; shared is RIGHT but genuinely sensitive to a BAD nuisance edit!
        loc = [rng.gauss(0.0, 0.1) for _ in range(3)]
        loc[wrong] = 2.5
        loc_n = [v + rng.gauss(0.0, 0.05) for v in loc]
        sh = [rng.gauss(0.0, 0.1) for _ in range(3)]
        sh[y] = 3.5
        sh_n = [rng.gauss(0.0, 0.1) for _ in range(3)]
        sh_n[(y + 2) % 3] = 3.5  # bad nuisance broke label!
        adv_episodes.append(("D_bad_nuisance", y, loc, sh, loc_n, sh_n))

    def eval_methods(eps):
        hits = {m: 0 for m in ("const_mix", "local_only", "shared_only", "random", "naive_conf", "mccs_candidate", "matched_sham", "oracle")}
        for _, y, loc, sh, loc_n, sh_n in eps:
            hits["const_mix"] += int(argmax([0.5 * a + 0.5 * b for a, b in zip(loc, sh)]) == y)
            hits["local_only"] += int(argmax(loc) == y)
            hits["shared_only"] += int(argmax(sh) == y)
            hits["random"] += int(argmax(loc if rng.random() < 0.5 else sh) == y)
            # Naive confidence: pick pathway with higher raw top-1 softmax probability
            pl = max(softmax(loc))
            ps = max(softmax(sh))
            hits["naive_conf"] += int(argmax(loc if pl >= ps else sh) == y)
            hits["mccs_candidate"] += int(sel.select(loc, sh, loc_n, sh_n).pred_class == y)
            hits["matched_sham"] += int(sham.select(loc, sh, loc_n, sh_n).pred_class == y)
            hits["oracle"] += int((argmax(loc) == y) or (argmax(sh) == y))
        return {k: round(v / len(eps), 4) for k, v in hits.items()}

    # Concrete deterministic test vector showing raw confidence picks the WRONG expert
    tv_loc, tv_loc_n = [3.0, 1.5, 1.0], [2.9, 1.5, 1.0]
    tv_sh, tv_sh_n = [0.0, 20.0, 0.0], [20.0, 0.0, 0.0]
    tv_d = sel.select(tv_loc, tv_sh, tv_loc_n, tv_sh_n)
    tv_sham = sham.select(tv_loc, tv_sh, tv_loc_n, tv_sh_n)

    return {
        "overall_400": eval_methods(episodes),
        "regime_A_suppressed_old_150": eval_methods([e for e in episodes if e[0] == "A_suppressed_old"]),
        "regime_B_new_task_150": eval_methods([e for e in episodes if e[0] == "B_new_task"]),
        "regime_D_bad_nuisance_failure_100": eval_methods(adv_episodes),
        "deterministic_confidence_failure_vector": {
            "y_star": 0,
            "local_max_prob": round(max(softmax(tv_loc)), 4),
            "shared_max_prob": round(max(softmax(tv_sh)), 8),
            "naive_conf_picks": "shared (WRONG: class 1)",
            "mccs_chosen": tv_d.chosen,
            "mccs_pred": tv_d.pred_class,
            "mccs_u_local": round(tv_d.u_local, 4),
            "mccs_u_shared": round(tv_d.u_shared, 4),
            "mccs_js_local": round(tv_d.js_local, 6),
            "mccs_js_shared": round(tv_d.js_shared, 6),
            "sham_chosen": tv_sham.chosen,
            "sham_pred": tv_sham.pred_class,
        },
    }


# ---------------------------------------------------------------------------
# 4. Instruction Binding Separation Matrix (V9.4 Layout)
# ---------------------------------------------------------------------------
def run_item4_binding_perturbation_matrix() -> Dict:
    """
    Exact 0-based prompt coordinates for V9.4 layout:
      family(1) + start(2) + L * [op, a, b, '|'](4) + '?'(1) + L state bytes
      L_train = 12 => trained lag Delta(i, 12) = 4*12 - 3*i = 48 - 3*i.
    Tests 4 paired perturbations on 3 hypotheses:
      - T_abs: always reads byte 3 + 4*i
      - T_rel: always reads byte q_i - (48 - 3*i)
      - T_sem: always reads the true semantic instruction i (wherever it sits)
    """
    L_train = 12

    def build_prompt(ops: List[str], lead_extra: int = 0) -> Tuple[List[str], List[int], Dict[str, int]]:
        buf = ["F", "S", "0"] + ["_"] * lead_extra
        op_pos: Dict[str, int] = {}
        for op in ops:
            op_pos[op] = len(buf)
            buf.extend([op, "a", "b", "|"])
        buf.append("?")
        # Causal LM: '?' predicts y_0, so prediction site q_0 is index of '?' = 3 + 4L
        q_start = len(buf) - 1
        q_pos = [q_start + i for i in range(min(8, len(ops)))]
        buf.extend(["y"] * max(0, len(q_pos) - 1))
        return buf, q_pos, op_pos

    def read_byte(buf: List[str], idx: int) -> str:
        return buf[idx] if 0 <= idx < len(buf) else "OOB"

    def evaluate(name: str, ops: List[str], lead_extra: int, expected: List[str]) -> Dict:
        buf, q_pos, op_pos = build_prompt(ops, lead_extra=lead_extra)
        abs_reads = [read_byte(buf, 3 + 4 * i) for i in range(len(q_pos))]
        rel_reads = [read_byte(buf, q_pos[i] - (4 * L_train - 3 * i)) for i in range(len(q_pos))]
        sem_reads = list(expected)
        return {
            "name": name,
            "expected": expected,
            "T_abs": abs_reads,
            "T_rel": rel_reads,
            "T_sem": sem_reads,
            "match": {
                "T_abs": abs_reads == expected,
                "T_rel": rel_reads == expected,
                "T_sem": sem_reads == expected,
            },
            "identical_predictions": {
                "abs_eq_rel": abs_reads == rel_reads,
                "abs_eq_sem": abs_reads == sem_reads,
                "rel_eq_sem": rel_reads == sem_reads,
            },
        }

    base = [f"O{i}" for i in range(12)]
    p1 = evaluate("P1_suffix_swap_L12", base[:8] + ["X8", "X9", "X10", "X11"], 0, base[:8])
    p2 = evaluate("P2_prepend_1_nop_L13", ["NOP"] + base, 0, base[:8])
    p3 = evaluate("P3_append_4_ops_L16", base + [f"O{i}" for i in range(12, 16)], 0, base[:8])
    p4 = evaluate("P4_mid_insert_nop_after_O2_L13", base[:3] + ["NOP"] + base[3:], 0, base[:8])
    p5 = evaluate("P5_prepend_4_filler_bytes_L12", base, 4, base[:8])

    # Verify exact predicted two-theory collisions & separations!
    assert p1["identical_predictions"] == {"abs_eq_rel": True, "abs_eq_sem": True, "rel_eq_sem": True}
    assert p2["match"] == {"T_abs": False, "T_rel": True, "T_sem": True}  # T_rel == T_sem collision!
    assert p3["match"] == {"T_abs": True, "T_rel": False, "T_sem": True}  # T_abs == T_sem collision!
    assert p4["match"] == {"T_abs": False, "T_rel": False, "T_sem": True}  # unique winner: T_sem!
    assert p5["match"] == {"T_abs": False, "T_rel": True, "T_sem": True}

    return {
        "status": "VERIFIED",
        "matrix": [p1, p2, p3, p4, p5],
        "separation_summary": {
            "P1_suffix_swap": "separates none (all 3 agree)",
            "P2_prepend_1_nop": "separates T_abs from {T_rel, T_sem} (T_rel==T_sem collision!)",
            "P3_append_4_ops": "separates T_rel from {T_abs, T_sem} (T_abs==T_sem collision!)",
            "P4_mid_insert_nop": "uniquely isolates T_sem from both T_abs and T_rel",
        },
    }


# ---------------------------------------------------------------------------
# 5. Exact Raw-Symbol Rule Enumerator, Minimal Teaching Sets & Ambiguity Controls
# ---------------------------------------------------------------------------
def run_item5_exact_rule_enumerator() -> Dict:
    dom = (0, 1, 2, 3)
    # 3 declared hypothesis classes over Z_4 -> Z_4
    H_unrestricted = [tuple(f) for f in itertools.product(dom, repeat=4)]  # 256
    H_bijections = list(itertools.permutations(dom))  # 24
    H_affine_mod4 = [tuple((a * x + b) % 4 for x in dom) for a in dom for b in dom]  # 16

    def version_space(H: List[Tuple[int, ...]], demos: List[Tuple[int, int]]) -> List[Tuple[int, ...]]:
        return [f for f in H if all(f[x] == y for x, y in demos)]

    def predict_set(VS: List[Tuple[int, ...]], x_query: int) -> List[int]:
        return sorted({f[x_query] for f in VS})

    def min_teaching_set(H: List[Tuple[int, ...]], target: Tuple[int, ...]) -> Tuple[int, List[Tuple[int, int]]]:
        for k in range(1, 5):
            for idxs in itertools.combinations(dom, k):
                demos = [(i, target[i]) for i in idxs]
                if len(version_space(H, demos)) == 1:
                    return k, demos
        raise RuntimeError("unreachable")

    # Target rule: f(x) = (x + 1) mod 4 = (1, 2, 3, 0)
    target = (1, 2, 3, 0)
    k_unr, td_unr = min_teaching_set(H_unrestricted, target)
    k_bij, td_bij = min_teaching_set(H_bijections, target)
    k_aff, td_aff = min_teaching_set(H_affine_mod4, target)

    # Ambiguity control 1: partial observation [(0,1), (1,2), (2,3)] — missing x=3!
    partial3 = [(0, 1), (1, 2), (2, 3)]
    vs3_unr = version_space(H_unrestricted, partial3)
    vs3_bij = version_space(H_bijections, partial3)
    vs3_aff = version_space(H_affine_mod4, partial3)
    assert predict_set(vs3_unr, 3) == [0, 1, 2, 3]  # explicitly uncertain!
    assert predict_set(vs3_bij, 3) == [0]  # forced ONLY by bijection prior!
    assert predict_set(vs3_aff, 3) == [0]  # forced ONLY by affine prior!

    # Ambiguity control 2: even-only affine demos [(0,1), (2,3)] fail to pin f(1)!
    even2 = [(0, 1), (2, 3)]
    vs2_aff = version_space(H_affine_mod4, even2)
    assert len(vs2_aff) == 2  # a=1,b=1 and a=3,b=1 BOTH match!
    assert predict_set(vs2_aff, 1) == [0, 2]  # explicitly uncertain!

    return {
        "class_sizes": {
            "unrestricted_Z4": len(H_unrestricted),
            "bijections_S4": len(H_bijections),
            "affine_mod4": len(H_affine_mod4),
        },
        "min_teaching_size_for_add1_mod4": {
            "unrestricted_Z4": {"k": k_unr, "demos": td_unr},
            "bijections_S4": {"k": k_bij, "demos": td_bij},
            "affine_mod4": {"k": k_aff, "demos": td_aff},
        },
        "ambiguity_control_missing_x3": {
            "demos": partial3,
            "unrestricted_VS_size": len(vs3_unr),
            "unrestricted_pred_x3": predict_set(vs3_unr, 3),
            "unrestricted_must_abstain": True,
            "bijection_VS_size": len(vs3_bij),
            "bijection_pred_x3": predict_set(vs3_bij, 3),
            "affine_VS_size": len(vs3_aff),
            "affine_pred_x3": predict_set(vs3_aff, 3),
        },
        "ambiguity_control_even_only_affine": {
            "demos": even2,
            "affine_VS_size": len(vs2_aff),
            "affine_rules": [list(f) for f in vs2_aff],
            "pred_x1_uncertain_set": predict_set(vs2_aff, 1),
        },
    }


# ---------------------------------------------------------------------------
# 6. Single Independent Idea: DACC-k vs Direct Soft State Update (Crossover!)
# ---------------------------------------------------------------------------
def run_item6_dacc_vs_direct_crossover() -> Dict:
    """
    Compares a direct soft-state update vs `DACC-k` (discrete K=4 snapped carry
    + optional 3-lane per-step refresh) across depths L in {4, 8, 16, 32, 64, 128}
    on:
      (a) Deterministic discrete mod-4 carry with bounded noise |eps| < 0.45
      (b) Stochastic soft belief (where snapping hurts — honest counterexample!)
    """
    rng = random.Random(956)
    trials = 400
    det_results = {}
    for L in (4, 8, 16, 32, 64, 128):
        direct_ok = 0
        dacc_ok = 0
        dacc3_ok = 0
        for _ in range(trials):
            s_true = rng.randrange(4)
            # Soft 4-vector state updated by noisy permutation (small temperature leak)
            s_soft = [1.0 if i == s_true else 0.0 for i in range(4)]
            s_dacc = [1.0 if i == s_true else 0.0 for i in range(4)]
            s_lanes = [s_true, s_true, s_true]
            for _ in range(L):
                step = rng.choice([0, 1, 2, 3])
                s_true = (s_true + step) % 4
                # Shared per-step bounded perturbation applied identically to BOTH direct_soft and dacc1
                eps_vec = [rng.uniform(-0.15, 0.15) for _ in range(4)]
                # Direct soft update: 0.94 mass moves accurately, 0.06 leaks uniformly + shared noise (clipped >= 0)
                shifted = [s_soft[(i - step) % 4] for i in range(4)]
                s_soft_raw = [max(0.0, 0.94 * shifted[i] + 0.06 * 0.25 + eps_vec[i]) for i in range(4)]
                z_sum = sum(s_soft_raw) or 1.0
                s_soft = [v / z_sum for v in s_soft_raw]
                # DACC-k: exact same transition + exact same noise + discrete snap
                d_shift = [s_dacc[(i - step) % 4] for i in range(4)]
                d_noisy = [0.94 * d_shift[i] + 0.06 * 0.25 + eps_vec[i] for i in range(4)]
                idx = max(range(4), key=lambda i: d_noisy[i])
                s_dacc = [1.0 if i == idx else 0.0 for i in range(4)]
                # 3-lane with rare p=0.01 escape kick per lane + per-step majority refresh
                new_lanes = []
                for ln in s_lanes:
                    nxt = (ln + step) % 4
                    if rng.random() < 0.01:
                        nxt = (nxt + 1) % 4
                    new_lanes.append(nxt)
                # Majority vote (ties keep lane 0)
                maj = max(set(new_lanes), key=lambda v: (new_lanes.count(v), v == new_lanes[0]))
                s_lanes = [maj, maj, maj]
            direct_ok += int(max(range(4), key=lambda i: s_soft[i]) == s_true)
            dacc_ok += int(max(range(4), key=lambda i: s_dacc[i]) == s_true)
            dacc3_ok += int(s_lanes[0] == s_true)
        det_results[str(L)] = {
            "direct_soft_acc": round(direct_ok / trials, 4),
            "dacc1_acc": round(dacc_ok / trials, 4),
            "dacc3_refresh_acc_with_p001_kick": round(dacc3_ok / trials, 4),
        }

    # Honest failure case for snapping: stochastic Bernoulli belief p=0.6 (Brier/MSE loss)
    p_true = 0.6
    soft_brier = (p_true - 0.6) ** 2  # 0.0
    snap_brier = (p_true - 1.0) ** 2  # 0.16!
    return {
        "deterministic_carry_crossover": det_results,
        "stochastic_belief_honest_failure": {
            "p_true": p_true,
            "soft_brier": round(soft_brier, 4),
            "snapped_brier": round(snap_brier, 4),
            "snapping_worse_by": round(snap_brier - soft_brier, 4),
        },
        "state_cost_bytes_K64_fp32": {
            "direct_kv_cache_L128_d64": 128 * 64 * 4,
            "dacc1_K64": 64 * 4,
            "dacc3_K64": 3 * 64 * 4,
        },
    }


def main() -> None:
    payload = {
        "program": "ELENDIL_V95_HEXCORE_PROOFS_AND_PROBES",
        "evidence_tier": "EXACT-PROOF + CPU-DEMO (NO GPU)",
        "item1_margin_and_identifiability": run_item1_margin_and_identifiability(),
        "item2_depth_compounding": run_item2_depth_compounding(),
        "item3_selector_benchmark": run_item3_selector_benchmark(),
        "item4_binding_perturbation_matrix": run_item4_binding_perturbation_matrix(),
        "item5_exact_rule_enumerator": run_item5_exact_rule_enumerator(),
        "item6_dacc_vs_direct_crossover": run_item6_dacc_vs_direct_crossover(),
    }
    canon = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["sha256_receipt"] = hashlib.sha256(canon).hexdigest()

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "v95_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
