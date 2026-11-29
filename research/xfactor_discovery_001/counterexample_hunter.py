"""Automated Counterexample Hunter (CE-1 through CE-6).

Constructs reproducible, mathematically auditable counterexamples exposing
exact failure modes of architectures, learning algorithms, and even our own
constructive homotopy mechanism (A4).
"""

from __future__ import annotations

import math
from typing import Any

from .algebra_analyzer import (
    analyze_ambient_centralizer,
    analyze_parikh_gauge,
    solve_exact_version_space,
)
from .environments import get_environment, make_perm_env, make_split
from .learners import (
    evaluate_model,
    frob_norm_sq,
    singular_values_jacobi,
    train_a2_linear_modular,
    train_a3_simplex_modular,
    train_a4_homotopy_modular,
    train_a5_csp_symbolic,
)


def hunt_ce1_sign_parity() -> dict[str, Any]:
    """CE-1: Sign parity gauge M_a -> -T_a fits 100% of length-2 data, 0% length-3."""
    env = get_environment("s4_natural")
    split_len2 = make_split(env, "fixed_length2")
    split_anch = make_split(env, "unimodular_anchored")

    parikh_len2 = analyze_parikh_gauge(split_len2.train_words, env.alphabet, learned_ed=False)
    parikh_anch = analyze_parikh_gauge(split_anch.train_words, env.alphabet, learned_ed=False)

    # Witness 1: forced negative sign orbit
    m_neg = train_a2_linear_modular(
        env, split_len2, algorithm="L1_adam", seed=0, fixed_ed=True, force_sign_flip_init=True
    )
    ev_neg = evaluate_model(m_neg, env, split_len2)

    # Natural random seeds on fixed_length2 vs unimodular_anchored
    nat_len2 = [
        evaluate_model(
            train_a2_linear_modular(env, split_len2, algorithm="L1_adam", seed=s, fixed_ed=True),
            env,
            split_len2,
        )
        for s in range(6)
    ]
    nat_anch = [
        evaluate_model(
            train_a2_linear_modular(env, split_anch, algorithm="L1_adam", seed=s, fixed_ed=True),
            env,
            split_anch,
        )
        for s in range(6)
    ]
    sign_flip_failures = sum(1 for e in nat_len2 if e["train_acc"] == 1.0 and e["len3_acc"] == 0.0)
    anch_converged = [e for e in nat_anch if e["converged_train"]]
    anch_successes = sum(1 for e in anch_converged if e["len3_acc"] == 1.0)

    return {
        "id": "CE-1",
        "title": "SNF Torsion-2 Sign Parity Obstruction",
        "parikh_fixed_len2_snf": parikh_len2["snf_invariant_factors"],
        "parikh_anchored_snf": parikh_anch["snf_invariant_factors"],
        "witness_neg_orbit": ev_neg,
        "natural_len2_sign_flip_failures": sign_flip_failures,
        "natural_len2_total_seeds": len(nat_len2),
        "anchored_converged_seeds": len(anch_converged),
        "anchored_len3_perfect_given_converged": anch_successes,
        "anchored_total_seeds": len(nat_anch),
        "verified": (
            ev_neg["train_acc"] == 1.0
            and ev_neg["len3_acc"] == 0.0
            and abs(ev_neg["len3_mse"] - 2.0) < 0.05
            and sign_flip_failures > 0
            and len(anch_converged) >= 4
            and anch_successes == len(anch_converged)
        ),
    }


def hunt_ce2_weight_decay_shrinkage() -> dict[str, Any]:
    """CE-2: Verify exact analytic shrinkage law gamma* = (L/k)^{1/(L+2)}."""
    L = 2
    rows: list[dict[str, Any]] = []
    for k in (2, 3, 4, 6):
        env = make_perm_env(k=k, state_size=4)
        split = make_split(env, "fixed_length2")
        gamma_star = (L / k) ** (1.0 / (L + 2))
        beta_star = gamma_star ** (-L / 2.0)

        seeds_to_try = (0, 1, 2) if k >= 6 else (0,)
        candidates = []
        for s in seeds_to_try:
            cand_m = train_a2_linear_modular(
                env,
                split,
                algorithm="L2_adam_wd",
                seed=s,
                fixed_ed=False,
                steps=3000 if k >= 6 else 2200,
                lr=0.04 if k >= 6 else 0.03,
                weight_decay=0.002 if k >= 6 else 0.004,
                init_scale=0.5,
            )
            cand_ev = evaluate_model(cand_m, env, split)
            candidates.append((cand_ev["train_mse"], s, cand_m, cand_ev))

        candidates.sort(key=lambda t: t[0])
        _, best_seed, m, ev = candidates[0]
        assert m.E is not None and m.D is not None and m.operators is not None
        n = env.state_size
        ed_frob_rms = math.sqrt((frob_norm_sq(m.E) + frob_norm_sq(m.D)) / (2.0 * n))
        gamma_hat = ev["op_frob_rms"]
        rel_err = abs(gamma_hat - gamma_star) / gamma_star

        # Measure output vector amplitude collapse on lengths 2, 3, 4, 5
        amp_by_len: dict[str, float] = {}
        for Lp in (2, 3, 4, 5):
            w = (env.alphabet[0],) * Lp
            norms = []
            for x in range(n):
                out = m.predict_probs(w, x)
                norms.append(math.sqrt(sum(v * v for v in out)))
            amp_by_len[f"L={Lp}"] = round(sum(norms) / len(norms), 4)

        rows.append(
            {
                "k": k,
                "L": L,
                "selected_seed": best_seed,
                "seeds_tried": list(seeds_to_try),
                "converged_seeds_in_trial": sum(1 for _, _, _, cev in candidates if cev["converged_train"]),
                "gamma_star": round(gamma_star, 6),
                "gamma_hat": gamma_hat,
                "rel_error": round(rel_err, 5),
                "beta_star": round(beta_star, 6),
                "ed_frob_rms": round(ed_frob_rms, 6),
                "train_acc": ev["train_acc"],
                "train_mse": ev["train_mse"],
                "len3_mse": ev["len3_mse"],
                "len4_mse": ev["len4_mse"],
                "mean_output_norm": amp_by_len,
            }
        )

    max_rel_err = max(r["rel_error"] for r in rows)
    return {
        "id": "CE-2",
        "title": "Exact Weight-Decay Length-Shrinkage Law",
        "formula": "gamma* = (L / k)^(1 / (L + 2))",
        "sweep": rows,
        "max_relative_error": round(max_rel_err, 5),
        "verified": max_rel_err < 0.03 and rows[-1]["mean_output_norm"]["L=5"] < 0.6,
    }


def hunt_ce3_rank_collapse_sabotage() -> dict[str, Any]:
    """CE-3: Nuclear-norm / L2 weight decay crushes invertible M_a in ker(M_b)."""
    env = get_environment("mixed_group_proj")
    split = make_split(env, "sabotage_mixed")

    def _inspect_method(name: str, model: Any) -> dict[str, Any]:
        ev = evaluate_model(model, env, split)
        assert model.operators is not None
        Ma = model.operators["a"]
        sv_a = [round(v, 5) for v in singular_values_jacobi(Ma)]
        # Accuracy specifically on unseen (a, c) and (a,)
        n = env.state_size
        ac_hits = sum(
            1
            for x in range(n)
            if max(range(n), key=lambda r: model.predict_probs(("a", "c"), x)[r])
            == env.apply_word(("a", "c"), x)
        )
        a_hits = sum(
            1
            for x in range(n)
            if max(range(n), key=lambda r: model.predict_probs(("a",), x)[r])
            == env.apply_word(("a",), x)
        )
        return {
            "method": name,
            "train_acc": ev["train_acc"],
            "sv_Ma": sv_a,
            "sigma_min_Ma": sv_a[-1],
            "unseen_ac_acc": round(ac_hits / n, 4),
            "unseen_a_acc": round(a_hits / n, 4),
        }

    res_l1 = _inspect_method(
        "A2_L1_adam",
        train_a2_linear_modular(env, split, "L1_adam", seed=0, fixed_ed=True, steps=1500),
    )
    res_l2 = _inspect_method(
        "A2_L2_adam_wd",
        train_a2_linear_modular(
            env, split, "L2_adam_wd", seed=0, fixed_ed=True, steps=1800, weight_decay=0.01
        ),
    )
    res_l3 = _inspect_method(
        "A2_L3_gauge_balanced",
        train_a2_linear_modular(
            env, split, "L3_gauge_balanced", seed=0, fixed_ed=True, steps=1500
        ),
    )
    res_a5 = _inspect_method("A5_csp_symbolic", train_a5_csp_symbolic(env, split, seed=0))

    return {
        "id": "CE-3",
        "title": "Nuclear-Norm / Weight-Decay Rank-Collapse Sabotage",
        "methods": [res_l1, res_l2, res_l3, res_a5],
        "verified": (
            res_l2["train_acc"] == 1.0
            and res_l2["sigma_min_Ma"] < 0.05
            and res_l2["unseen_ac_acc"] < 1.0
        ),
    }


def hunt_ce4_ambient_centralizer() -> dict[str, Any]:
    """CE-4: Representation-dependent ambient centralizer obstruction (Theorem 4)."""
    envs_to_check = ["c4_cycle", "s4_natural", "s3_natural", "s3_regular"]
    records: list[dict[str, Any]] = []
    for ename in envs_to_check:
        env = get_environment(ename)
        split = make_split(env, "fixed_length2")
        cent = analyze_ambient_centralizer(env, {2})
        vs = solve_exact_version_space(env, split.train_obs, max_solutions=64)

        # Evaluate every discrete hypothesis in the version space on length-3 words
        n = env.state_size
        sol_len3_accs: list[float] = []
        for sol in vs["solutions"]:
            hits = 0
            tot = 0
            for w in split.test_len3:
                for x in range(n):
                    cur = x
                    for s in w:
                        cur = sol[s][cur]
                    if cur == env.apply_word(w, x):
                        hits += 1
                    tot += 1
            sol_len3_accs.append(round(hits / max(1, tot), 4))

        records.append(
            {
                "env": ename,
                "abstract_group": env.abstract_group,
                "state_size": n,
                "centralizer_size": cent["centralizer_size"],
                "g2_torsion_count": cent["g_torsion_count"],
                "version_space_size": vs["num_solutions"],
                "len3_accs_across_version_space": sol_len3_accs,
            }
        )

    by_name = {r["env"]: r for r in records}
    return {
        "id": "CE-4",
        "title": "Ambient Centralizer & Cayley Regular-Representation Obstruction",
        "records": records,
        "verified": (
            by_name["c4_cycle"]["version_space_size"] == 2
            and min(by_name["c4_cycle"]["len3_accs_across_version_space"]) == 0.0
            and by_name["s4_natural"]["version_space_size"] == 1
            and by_name["s3_natural"]["version_space_size"] == 1
            and by_name["s3_regular"]["version_space_size"] == 4
            and min(by_name["s3_regular"]["len3_accs_across_version_space"]) == 0.0
        ),
    }


def hunt_ce5_optimization_collapse() -> dict[str, Any]:
    """CE-5: Tightening architecture A2 -> A3 collapses optimization reachability R_opt."""
    results: dict[str, Any] = {}
    seeds = list(range(6))
    for ename in ("s4_natural", "aperiodic_monoid"):
        env = get_environment(ename)
        split = make_split(env, "fixed_length2")
        a2_conv = 0
        a3_conv = 0
        for s in seeds:
            e2 = evaluate_model(
                train_a2_linear_modular(env, split, "L1_adam", seed=s, fixed_ed=True),
                env,
                split,
            )
            e3 = evaluate_model(train_a3_simplex_modular(env, split, seed=s), env, split)
            a2_conv += int(e2["converged_train"])
            a3_conv += int(e3["converged_train"])
        results[ename] = {
            "seeds": len(seeds),
            "A2_R_opt": round(a2_conv / len(seeds), 4),
            "A3_R_opt": round(a3_conv / len(seeds), 4),
            "R_opt_drop": round((a2_conv - a3_conv) / len(seeds), 4),
        }

    return {
        "id": "CE-5",
        "title": "Architecture-Tightening Optimization Collapse (A2 -> A3)",
        "environments": results,
        "verified": (
            results["s4_natural"]["A2_R_opt"] > results["s4_natural"]["A3_R_opt"]
        ),
    }


def hunt_ce6_a4_homotopy_limits() -> dict[str, Any]:
    """CE-6: Stress-test A4 Smooth-to-Simplex Homotopy to expose where it STILL fails."""
    # Failure mode 1: Negative-basin capture on s4_natural (random seeds + explicit neg bias)
    s4 = get_environment("s4_natural")
    s4_sp = make_split(s4, "fixed_length2")
    s4_rand = [
        evaluate_model(train_a4_homotopy_modular(s4, s4_sp, seed=s), s4, s4_sp)
        for s in range(6)
    ]
    s4_neg = evaluate_model(
        train_a4_homotopy_modular(s4, s4_sp, seed=0, init_mode="negative_bias"), s4, s4_sp
    )

    # Failure mode 2: C_4 centralizer ambiguity even when homotopy reaches simplex
    c4 = get_environment("c4_cycle")
    c4_sp = make_split(c4, "fixed_length2")
    c4_runs = [
        evaluate_model(train_a4_homotopy_modular(c4, c4_sp, seed=s), c4, c4_sp)
        for s in range(6)
    ]
    c4_converged_wrong_len3 = sum(
        1 for e in c4_runs if e["converged_train"] and e["len3_acc"] < 1.0
    )

    # Failure mode 3: mixed_group_proj sabotage_mixed (unobservable ker(b) split)
    mg = get_environment("mixed_group_proj")
    mg_sp = make_split(mg, "sabotage_mixed")
    mg_runs = [
        evaluate_model(train_a4_homotopy_modular(mg, mg_sp, seed=s), mg, mg_sp)
        for s in range(4)
    ]

    return {
        "id": "CE-6",
        "title": "Falsification Boundaries of A4 Homotopy Continuation",
        "failure_1_s4_negative_basin_capture": {
            "random_converged": sum(1 for e in s4_rand if e["converged_train"]),
            "random_total": len(s4_rand),
            "neg_bias_train_acc": s4_neg["train_acc"],
            "neg_bias_converged": s4_neg["converged_train"],
        },
        "failure_2_c4_centralizer_ambiguity": {
            "converged_total": sum(1 for e in c4_runs if e["converged_train"]),
            "converged_but_len3_wrong": c4_converged_wrong_len3,
            "len3_accs": [e["len3_acc"] for e in c4_runs],
        },
        "failure_3_kernel_sabotage": {
            "converged_total": sum(1 for e in mg_runs if e["converged_train"]),
            "unseen_len2_accs": [e["unseen_len2_acc"] for e in mg_runs],
        },
        "verified": (
            not s4_neg["converged_train"]
            or c4_converged_wrong_len3 > 0
            or any((e["unseen_len2_acc"] or 0.0) < 1.0 for e in mg_runs)
        ),
    }


def run_all_counterexamples() -> dict[str, Any]:
    return {
        "CE-1": hunt_ce1_sign_parity(),
        "CE-2": hunt_ce2_weight_decay_shrinkage(),
        "CE-3": hunt_ce3_rank_collapse_sabotage(),
        "CE-4": hunt_ce4_ambient_centralizer(),
        "CE-5": hunt_ce5_optimization_collapse(),
        "CE-6": hunt_ce6_a4_homotopy_limits(),
    }
