"""HEXCORE-Curator: Algebraic Compositional Data Auditor & Curriculum Generator.

Pure-Python standard library implementation of exact integer Smith Normal Form
(Parikh-SNF) auditing and curated multi-step compositional TrainingExample
generation for AN-RA's v2_data_mix pipeline.
"""

from __future__ import annotations

from fractions import Fraction
import random
from typing import Any, Sequence


def _egcd(a: int, b: int) -> tuple[int, int, int]:
    if b == 0:
        return (abs(a), 1 if a >= 0 else -1, 0)
    g, x1, y1 = _egcd(b, a % b)
    return (g, y1, x1 - (a // b) * y1)


def exact_snf_invariant_factors(matrix: Sequence[Sequence[int]]) -> list[int]:
    """Compute exact integer Smith Normal Form invariant factors over Z."""
    if not matrix or not matrix[0]:
        return []
    m, n = len(matrix), len(matrix[0])
    A = [[int(v) for v in row] for row in matrix]

    t = 0
    while t < min(m, n):
        best: tuple[int, int, int] | None = None
        for i in range(t, m):
            for j in range(t, n):
                val = abs(A[i][j])
                if val > 0 and (best is None or val < best[0]):
                    best = (val, i, j)
        if best is None:
            break
        _, bi, bj = best
        if bi != t:
            A[t], A[bi] = A[bi], A[t]
        if bj != t:
            for r in range(m):
                A[r][t], A[r][bj] = A[r][bj], A[r][t]
        if A[t][t] < 0:
            A[t] = [-v for v in A[t]]

        changed = True
        while changed:
            changed = False
            for i in range(t + 1, m):
                if A[i][t] != 0:
                    if A[i][t] % A[t][t] == 0:
                        q = -(A[i][t] // A[t][t])
                        for c in range(n):
                            A[i][c] += q * A[t][c]
                    else:
                        g, x, y = _egcd(A[t][t], A[i][t])
                        a0, b0 = A[t][t], A[i][t]
                        c1, d1 = -(b0 // g), a0 // g
                        for col in range(n):
                            vi, vj = A[t][col], A[i][col]
                            A[t][col] = x * vi + y * vj
                            A[i][col] = c1 * vi + d1 * vj
                        changed = True
            for j in range(t + 1, n):
                if A[t][j] != 0:
                    if A[t][j] % A[t][t] == 0:
                        q = -(A[t][j] // A[t][t])
                        for r in range(m):
                            A[r][j] += q * A[r][t]
                    else:
                        g, x, y = _egcd(A[t][t], A[t][j])
                        a0, b0 = A[t][t], A[t][j]
                        c1, d1 = -(b0 // g), a0 // g
                        for r in range(m):
                            vi, vj = A[r][t], A[r][j]
                            A[r][t] = x * vi + y * vj
                            A[r][j] = c1 * vi + d1 * vj
                        changed = True
            if A[t][t] < 0:
                A[t] = [-v for v in A[t]]
            piv = A[t][t]
            bad = None
            for i in range(t + 1, m):
                for j in range(t + 1, n):
                    if A[i][j] % piv != 0:
                        bad = i
                        break
                if bad is not None:
                    break
            if bad is not None:
                for c in range(n):
                    A[t][c] += A[bad][c]
                changed = True
        if A[t][t] < 0:
            A[t] = [-v for v in A[t]]
        t += 1

    return [A[i][i] for i in range(min(m, n)) if A[i][i] != 0]


def _rational_rank(matrix: Sequence[Sequence[int]]) -> int:
    if not matrix or not matrix[0]:
        return 0
    rows, cols = len(matrix), len(matrix[0])
    M = [[Fraction(v) for v in row] for row in matrix]
    r = 0
    for c in range(cols):
        piv = next((i for i in range(r, rows) if M[i][c] != 0), None)
        if piv is None:
            continue
        M[r], M[piv] = M[piv], M[r]
        inv = Fraction(1) / M[r][c]
        M[r] = [v * inv for v in M[r]]
        for i in range(rows):
            if i != r and M[i][c] != 0:
                fac = M[i][c]
                M[i] = [M[i][j] - fac * M[r][j] for j in range(cols)]
        r += 1
        if r == rows:
            break
    return r


def audit_compositional_words(
    words: Sequence[Sequence[str]],
    alphabet: Sequence[str],
    *,
    include_ed_col: bool = True,
) -> dict[str, Any]:
    """Audit Parikh rank, nullity, SNF torsion, and length GCD for a word set."""
    import math

    idx = {s: i for i, s in enumerate(alphabet)}
    k = len(alphabet)
    rows: list[list[int]] = []
    lengths: list[int] = []
    for w in words:
        counts = [0] * k
        for sym in w:
            if sym in idx:
                counts[idx[sym]] += 1
        rows.append(([1] + counts) if include_ed_col else counts)
        lengths.append(len(w))

    cols = k + (1 if include_ed_col else 0)
    rank = _rational_rank(rows)
    inv = exact_snf_invariant_factors(rows)
    torsion = [d for d in inv if d > 1]
    length_gcd = math.gcd(*lengths) if lengths else 0
    is_unimodular = (rank == cols) and (not torsion)

    recommended: list[tuple[str, ...]] = []
    if not is_unimodular or length_gcd > 1:
        word_set = {tuple(w) for w in words}
        for sym in alphabet:
            if (sym,) not in word_set:
                recommended.append((sym,))
                if len(recommended) >= 2:
                    break

    return {
        "cols": cols,
        "rank": rank,
        "nullity": cols - rank,
        "snf_invariant_factors": inv,
        "torsion_factors": torsion,
        "length_gcd": length_gcd,
        "is_unimodular": is_unimodular,
        "recommended_anchors": [list(w) for w in recommended],
    }


def generate_curated_compositional_examples(
    max_examples: int = 96,
    seed: int = 1337,
) -> tuple[list[Any], dict[str, Any]]:
    """Generate verified multi-step symbolic transition TrainingExamples (SNF = [1,...,1])."""
    from training.v2_data_mix import TrainingExample

    rng = random.Random(seed)
    ops: dict[str, tuple[int, ...]] = {
        "ROT": (1, 2, 3, 0),    # cyclic shift +1 mod 4
        "SWAP": (1, 0, 3, 2),   # pair swap involution
        "CLAMP": (0, 0, 2, 3),  # irreversible merge {0,1}->0
    }
    alphabet = tuple(ops.keys())

    # Anchor words guarantee unimodular SNF [1,1,1,1] + full kernel-image separation
    words: list[tuple[str, ...]] = [(s,) for s in alphabet]
    for s1 in alphabet:
        for s2 in alphabet:
            words.append((s1, s2))
    # Add mixed-length compositional rollouts (L=3, 4) for length invariance
    for _ in range(max(12, max_examples // 4)):
        L = rng.choice((3, 4))
        words.append(tuple(rng.choice(alphabet) for _ in range(L)))

    audit = audit_compositional_words(words, alphabet, include_ed_col=True)

    examples: list[TrainingExample] = []
    for w in words:
        for x in range(4):
            cur = x
            trace = [f"s0={x}"]
            for step_i, sym in enumerate(w, start=1):
                cur = ops[sym][cur]
                trace.append(f"{sym}->s{step_i}={cur}")
            prompt = f"Compose operations {' -> '.join(w)} starting from state {x}."
            answer = (
                f"<state> {' ; '.join(trace)} </state> "
                f"<verify> final_state={cur} </verify>"
            )
            examples.append(
                TrainingExample(
                    bucket="symbolic",
                    prompt=prompt,
                    answer=answer,
                    source="hexcore_curator",
                    weight=1.25,
                    metadata={"length": len(w), "unimodular": audit["is_unimodular"]},
                )
            )
            if len(examples) >= max_examples:
                return examples, audit

    return examples, audit


def health_check() -> dict[str, Any]:
    audit = audit_compositional_words([("a",), ("a", "b"), ("b", "b")], ("a", "b"))
    return {
        "status": "ok" if audit["is_unimodular"] else "error",
        "snf_check": audit["snf_invariant_factors"],
    }
