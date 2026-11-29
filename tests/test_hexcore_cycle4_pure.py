"""Pure-Python (zero external dependency) regression tests for HEXCORE Cycle 4."""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import py_compile
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.hexcore_curator import (
    audit_compositional_words,
    health_check as curator_health_check,
    oblique_perron_reflection,
    wedderburn_block_pgc,
    zero_privilege_symmetry_twin_query,
)


def _mm(A, B):
    n = len(A)
    return [[sum(A[i][k] * B[k][j] for k in range(n)) for j in range(n)] for i in range(n)]


def test_oblique_perron_reflection_exact() -> None:
    # Irreversible 4-state sink monoid sharing stationary state pi = e_0
    pi = [Fraction(1), Fraction(0), Fraction(0), Fraction(0)]
    H = oblique_perron_reflection(pi)
    n = 4
    I = [[Fraction(1 if i == j else 0) for j in range(n)] for i in range(n)]
    assert _mm(H, H) == I, "H_pi must be an exact involution"
    assert [sum(H[i][j] for i in range(n)) for j in range(n)] == [Fraction(1)] * n
    # Verify exact commutation with non-doubly-stochastic shift toward sink 0: (0, 0, 1, 2)
    T = [[Fraction(1 if [0, 0, 1, 2][j] == i else 0) for j in range(n)] for i in range(n)]
    assert _mm(H, T) == _mm(T, H), "H_pi must commute exactly with sink monoid operator"


def test_wedderburn_block_pgc_recovers_split_mode_reflection() -> None:
    # split_block_n6: Block 1 = S_3 ({0,1,2}), Block 2 = irreversible aperiodic ({3,4,5})
    ops = [[1, 2, 0, 4, 5, 5], [1, 0, 2, 3, 3, 4]]
    Ts = [[[Fraction(1 if mp[j] == i else 0) for j in range(6)] for i in range(6)] for mp in ops]
    P1 = [[Fraction(1, 3) if (i < 3 and j < 3) else Fraction(0) for j in range(6)] for i in range(6)]
    P2 = [
        [(Fraction(1 if i == j else 0) - Fraction(1, 3)) if (i < 3 and j < 3) else Fraction(0) for j in range(6)]
        for i in range(6)
    ]
    P3 = [[Fraction(1) if (i == j and i >= 3) else Fraction(0) for j in range(6)] for i in range(6)]
    # Corrupt with mass-conserving split-mode partial reflection J = P1 - P2 + P3
    J = [[P1[i][j] - P2[i][j] + P3[i][j] for j in range(6)] for i in range(6)]
    T_hat = [_mm(J, T) for T in Ts]
    res = wedderburn_block_pgc(T_hat, [P1, P2, P3])
    assert res["signs"] == [1, -1, 1]
    assert res["negative_entry_energy"] < 1e-12
    for cand, truth in zip(res["canonical_mats"], Ts):
        for i in range(6):
            for j in range(6):
                assert abs(cand[i][j] - float(truth[i][j])) < 1e-12


def test_zero_privilege_symmetry_twin_cures_ce12_and_sabotage() -> None:
    # 1. c4_cycle trapped in wrong centralizer coset (CE-12: single model, zero ensemble disagreement!)
    c4_wrong = {"a": (3, 0, 1, 2), "b": (1, 2, 3, 0)}
    c4_train = [("a", "a"), ("a", "b"), ("b", "a"), ("b", "b")]
    q1 = zero_privilege_symmetry_twin_query(c4_wrong, c4_train)
    assert q1["twin_found"] is True
    assert q1["chosen_query"] == ["a"]
    q2 = zero_privilege_symmetry_twin_query(c4_wrong, c4_train + [("a",)])
    assert q2["twin_found"] is False

    # 2. mixed_n8 sabotage split: a hidden behind rank-6 merge b
    mixed_wrong = {
        "a": (0, 2, 3, 4, 5, 6, 7, 1),
        "b": (0, 0, 2, 3, 4, 4, 6, 7),
        "c": (1, 0, 3, 2, 5, 4, 7, 6),
        "d": (0, 2, 1, 4, 3, 6, 5, 7),
    }
    mixed_train = [("a", "b"), ("b",), ("c",), ("d",)] + [
        (x, y) for x in ("b", "c", "d") for y in ("b", "c", "d")
    ]
    qm1 = zero_privilege_symmetry_twin_query(mixed_wrong, mixed_train)
    assert qm1["twin_found"] is True
    assert qm1["chosen_query"] == ["a"]
    qm2 = zero_privilege_symmetry_twin_query(mixed_wrong, mixed_train + [("a",)])
    assert qm2["twin_found"] is False


def test_existing_curator_snf_and_syntax_compile() -> None:
    assert curator_health_check()["status"] == "ok"
    audit = audit_compositional_words([("a", "b"), ("b", "a"), ("a", "a"), ("b", "b")], ("a", "b"))
    assert audit["is_unimodular"] is False
    for rel in (
        "anra/core/hexcore_state.py",
        "training/hexcore_muon.py",
        "training/hexcore_curator.py",
        "tests/test_hexcore_integration.py",
    ):
        py_compile.compile(str(ROOT / rel), doraise=True)


if __name__ == "__main__":
    test_oblique_perron_reflection_exact()
    test_wedderburn_block_pgc_recovers_split_mode_reflection()
    test_zero_privilege_symmetry_twin_cures_ce12_and_sabotage()
    test_existing_curator_snf_and_syntax_compile()
    print("ALL CYCLE 4 PURE-PYTHON TESTS PASSED")
