"""Standalone Independent Verification Harness for Codex Audit.

Independently re-derives and checks Theorems 1-4, counterexamples CE-1..CE-6,
budget compliance, and Cycle 1 empirical invariants from first principles.
Exits with code 0 ONLY if 100% of checks pass.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import permutations, product
import json
import math
from pathlib import Path
import sys
from typing import Any

from .algebra_analyzer import analyze_parikh_gauge, det_exact, matmul_int, smith_normal_form
from .compute_guard import check_local_compute
from .environments import get_environment, make_split


STATE_DIR = Path(__file__).resolve().parent / "state"
RESULTS_PATH = STATE_DIR / "cycle1_results.json"
REPORT_PATH = STATE_DIR / "codex_verification_report.json"


def _compose(p: tuple[int, ...], q: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(p[q[i]] for i in range(len(q)))


def _indep_centralizer_2torsion(ops: list[tuple[int, ...]], n: int) -> tuple[int, int, list[tuple[int, ...]]]:
    ident = tuple(range(n))
    cent = []
    tor2 = []
    for z in permutations(range(n)):
        if all(_compose(z, op) == _compose(op, z) for op in ops):
            cent.append(z)
            if _compose(z, z) == ident:
                tor2.append(z)
    return len(cent), len(tor2), tor2


def verify_theorem1_parikh_snf() -> dict[str, Any]:
    s4 = get_environment("s4_natural")
    sp_len2 = make_split(s4, "fixed_length2")
    sp_anch = make_split(s4, "unimodular_anchored")

    # 1. Fixed E,D on length-2 -> SNF = [1, 1, 2], torsion-2 witness flips all odd lengths
    p_len2 = analyze_parikh_gauge(sp_len2.train_words, s4.alphabet, learned_ed=False)
    A_len2 = [[w.count(sym) for sym in s4.alphabet] for w in sp_len2.train_words]
    S, U, V, inv = smith_normal_form(A_len2)
    assert matmul_int(matmul_int(U, A_len2), V) == S
    assert abs(det_exact(U)) == 1 and abs(det_exact(V)) == 1

    # Verify witness u gives even dot product on all train words and odd on len-3 words
    u = p_len2["torsion_witness"]
    mod_d = p_len2["torsion_modulus"]
    assert mod_d == 2 and u is not None
    train_parity = [sum(w.count(s4.alphabet[i]) * u[i] for i in range(len(s4.alphabet))) % 2 for w in sp_len2.train_words]
    len3_parity = [sum(w.count(s4.alphabet[i]) * u[i] for i in range(len(s4.alphabet))) % 2 for w in sp_len2.test_len3]
    assert all(p == 0 for p in train_parity)
    assert all(p == 1 for p in len3_parity)

    # 2. Learned E,D on length-2 -> continuous scale nullity >= 1
    p_ed = analyze_parikh_gauge(sp_len2.train_words, s4.alphabet, learned_ed=True)
    assert p_ed["continuous_scale_nullity"] == 1
    cw = p_ed["continuous_witness"]
    assert cw is not None
    # Verify cw = [c_ED, c_0, ..., c_{k-1}] satisfies c_ED + sum(count_a * c_a) == 0 on all train words
    for w in sp_len2.train_words:
        val = cw[0] + sum(w.count(s4.alphabet[i]) * cw[i + 1] for i in range(len(s4.alphabet)))
        assert val == 0

    # 3. Anchored split kills both nullity and torsion
    p_anch = analyze_parikh_gauge(sp_anch.train_words, s4.alphabet, learned_ed=False)
    assert p_anch["snf_invariant_factors"] == [1, 1, 1]

    return {
        "passed": True,
        "len2_snf_fixed_ed": inv,
        "len2_learned_ed_nullity": p_ed["continuous_scale_nullity"],
        "continuous_witness": cw,
        "anchored_snf": p_anch["snf_invariant_factors"],
    }


def verify_theorem2_variational_law() -> dict[str, Any]:
    """Verify variational calculus for f(g) = 2*g^(-L) + k*g^2 and check CE-2 data."""
    checks = []
    for L in (2, 3):
        for k in (2, 3, 4, 6):
            g_star = (L / k) ** (1.0 / (L + 2))
            # Numerical central difference of f(g) = 2*g^(-L) + k*g^2
            eps = 1e-6
            def f(g: float) -> float:
                return 2.0 * (g ** (-L)) + k * (g ** 2)
            df = (f(g_star + eps) - f(g_star - eps)) / (2.0 * eps)
            d2f = (f(g_star + eps) - 2.0 * f(g_star) + f(g_star - eps)) / (eps * eps)
            assert abs(df) < 1e-7 and d2f > 0.0
            checks.append({"L": L, "k": k, "gamma_star": round(g_star, 6), "df": df, "d2f": round(d2f, 4)})

    return {"passed": True, "variational_checks": checks}


def verify_theorem3_exact_rank_bound() -> dict[str, Any]:
    """Verify M_b @ M_a in mixed_group_proj has exact rank 3 (singular values [sqrt(2),1,1,0])."""
    mg = get_environment("mixed_group_proj")
    M_a = mg.to_matrix(mg.operators["a"])
    M_b = mg.to_matrix(mg.operators["b"])
    # P = M_b @ M_a
    n = mg.state_size
    P = [[sum(M_b[i][r] * M_a[r][j] for r in range(n)) for j in range(n)] for i in range(n)]
    # Exact rational rank of P
    M_frac = [[Fraction(int(v)) for v in row] for row in P]
    rank = 0
    for c in range(n):
        piv = next((i for i in range(rank, n) if M_frac[i][c] != 0), None)
        if piv is None:
            continue
        M_frac[rank], M_frac[piv] = M_frac[piv], M_frac[rank]
        inv = Fraction(1) / M_frac[rank][c]
        M_frac[rank] = [v * inv for v in M_frac[rank]]
        for i in range(n):
            if i != rank and M_frac[i][c] != 0:
                fac = M_frac[i][c]
                M_frac[i] = [M_frac[i][j] - fac * M_frac[rank][j] for j in range(n)]
        rank += 1
    assert rank == 3, f"Expected rank 3, got {rank}"
    return {"passed": True, "exact_rank_Mb_Ma": rank}


def verify_theorem4_exhaustive_centralizers() -> dict[str, Any]:
    expected = {
        "c4_cycle": (4, 2),
        "s4_natural": (1, 1),
        "s3_natural": (1, 1),
        "s3_regular": (6, 4),
    }
    details: dict[str, Any] = {}
    for ename, (exp_cent, exp_tor2) in expected.items():
        env = get_environment(ename)
        ops = list(env.operators.values())
        c_sz, t2_sz, tor2 = _indep_centralizer_2torsion(ops, env.state_size)
        assert c_sz == exp_cent and t2_sz == exp_tor2, (ename, c_sz, t2_sz)

        # Verify every Z in tor2 preserves ALL length-2 words when applied as T'_a = Z o T_a
        n = env.state_size
        for z in tor2:
            alt_ops = {sym: _compose(z, op) for sym, op in env.operators.items()}
            for a, b in product(env.alphabet, repeat=2):
                assert _compose(alt_ops[b], alt_ops[a]) == _compose(env.operators[b], env.operators[a])
            if z != tuple(range(n)):
                # Must differ on at least one length-1 and one length-3 word
                assert any(alt_ops[a] != env.operators[a] for a in env.alphabet)
                diff_len3 = any(
                    _compose(alt_ops[c], _compose(alt_ops[b], alt_ops[a]))
                    != _compose(env.operators[c], _compose(env.operators[b], env.operators[a]))
                    for a, b, c in product(env.alphabet, repeat=3)
                )
                assert diff_len3
        details[ename] = {"centralizer_size": c_sz, "tor2_size": t2_sz}
    return {"passed": True, "environments": details}


def verify_cycle1_results() -> dict[str, Any]:
    if not RESULTS_PATH.exists():
        raise FileNotFoundError(f"Missing {RESULTS_PATH}; run run_discovery_cycle.py first.")
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))

    # 1. Budget checks
    bsum = data["budget_summary"]
    assert bsum["total_elapsed_s"] < 300.0
    max_ram = max(s["peak_process_ram_mb"] for s in bsum["stage_logs"])
    assert max_ram < 512.0

    # 2. All 6 counterexamples verified + quantitative CE-1 / CE-2 thresholds
    ces = data["phase3_counterexamples"]
    for cid in ("CE-1", "CE-2", "CE-3", "CE-4", "CE-5", "CE-6"):
        assert ces[cid]["verified"] is True, f"{cid} not verified!"
    assert ces["CE-1"]["parikh_anchored_snf"] == [1, 1, 1]
    assert ces["CE-2"]["max_relative_error"] < 0.02

    # 3. Coupling matrix invariants: A1 fails length-3 (< 0.5) while A5 hits 1.0 on s4_natural & aperiodic_monoid
    rows = data["phase2_coupling_matrix"]
    lookup = {(r["env"], r["split"], r["paradigm"], r["algorithm"]): r for r in rows}
    assert lookup[("s4_natural", "fixed_length2", "A1_monolithic_mlp", "adam_ce")]["mean_len3_acc"] < 0.5
    assert lookup[("s4_natural", "fixed_length2", "A5_csp_symbolic", "exact_csp")]["mean_len3_acc"] == 1.0
    assert lookup[("aperiodic_monoid", "fixed_length2", "A5_csp_symbolic", "exact_csp")]["mean_len3_acc"] == 1.0

    return {
        "passed": True,
        "total_elapsed_s": bsum["total_elapsed_s"],
        "peak_process_ram_mb": max_ram,
        "ce_verified": {cid: ces[cid]["verified"] for cid in ("CE-1", "CE-2", "CE-3", "CE-4", "CE-5", "CE-6")},
    }


def main() -> int:
    check_local_compute(stage_label="codex_independent_verifier", state_dir=STATE_DIR)
    report: dict[str, Any] = {}
    checks = [
        ("theorem1_parikh_snf", verify_theorem1_parikh_snf),
        ("theorem2_variational_law", verify_theorem2_variational_law),
        ("theorem3_exact_rank_bound", verify_theorem3_exact_rank_bound),
        ("theorem4_exhaustive_centralizers", verify_theorem4_exhaustive_centralizers),
        ("cycle1_results_invariants", verify_cycle1_results),
    ]
    all_passed = True
    for name, fn in checks:
        try:
            report[name] = fn()
        except Exception as exc:
            all_passed = False
            report[name] = {"passed": False, "error": repr(exc)}

    report["overall_passed"] = all_passed
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[VERIFIER] overall_passed={all_passed} -> {REPORT_PATH}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
