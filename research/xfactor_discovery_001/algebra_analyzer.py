"""HEXCORE-CCGA Exact Algebraic Analyzer.

Implements exact integer/rational algebraic diagnostics for Hidden-Intermediate
Compositional Operator Identification (HICOI):
1. Exact integer Smith Normal Form (U * A * V = S, |det U| = |det V| = 1).
2. Augmented Parikh-SNF Scale-and-Sign Gauge analysis (Theorem 1).
3. Ambient Permutation Centralizer & g-torsion analysis (Theorem 4).
4. Kernel-Image coverage & suffix-kernel meet analysis.
5. Exact Discrete Version Space solver (CSP with constraint propagation) and
   minimal distinguishing composition finder.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import permutations, product
import math
from typing import Any

from .environments import DataSplit, TransformationSystem


# ---------------------------------------------------------------------------
# Exact Integer & Rational Linear Algebra Helpers
# ---------------------------------------------------------------------------

def matmul_int(A: list[list[int]], B: list[list[int]]) -> list[list[int]]:
    r, m, c = len(A), len(A[0]) if A else 0, len(B[0]) if B else 0
    out = [[0] * c for _ in range(r)]
    for i in range(r):
        for k in range(m):
            aik = A[i][k]
            if aik == 0:
                continue
            for j in range(c):
                out[i][j] += aik * B[k][j]
    return out


def eye_int(n: int) -> list[list[int]]:
    return [[1 if i == j else 0 for j in range(n)] for i in range(n)]


def det_exact(A: list[list[int]]) -> int:
    """Exact determinant via Bareiss integer-preserving elimination."""
    n = len(A)
    if n == 0:
        return 1
    M = [[int(v) for v in row] for row in A]
    sign = 1
    prev = 1
    for k in range(n - 1):
        if M[k][k] == 0:
            swap_r = next((i for i in range(k + 1, n) if M[i][k] != 0), None)
            if swap_r is None:
                return 0
            M[k], M[swap_r] = M[swap_r], M[k]
            sign = -sign
        piv = M[k][k]
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                M[i][j] = (M[i][j] * piv - M[i][k] * M[k][j]) // prev
            M[i][k] = 0
        prev = piv
    return sign * M[n - 1][n - 1]


def exact_rational_rank(matrix: list[list[int]]) -> int:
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
                f = M[i][c]
                M[i] = [M[i][j] - f * M[r][j] for j in range(cols)]
        r += 1
        if r == rows:
            break
    return r


def exact_rational_nullspace(matrix: list[list[int]]) -> list[list[Fraction]]:
    """Return basis vectors of {v in Q^cols : matrix @ v = 0}."""
    if not matrix or not matrix[0]:
        return []
    rows, cols = len(matrix), len(matrix[0])
    M = [[Fraction(v) for v in row] for row in matrix]
    piv_cols: list[int] = []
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
                f = M[i][c]
                M[i] = [M[i][j] - f * M[r][j] for j in range(cols)]
        piv_cols.append(c)
        r += 1
        if r == rows:
            break
    free_cols = [c for c in range(cols) if c not in piv_cols]
    basis: list[list[Fraction]] = []
    for fc in free_cols:
        vec = [Fraction(0)] * cols
        vec[fc] = Fraction(1)
        for row_idx, pc in enumerate(piv_cols):
            vec[pc] = -M[row_idx][fc]
        basis.append(vec)
    return basis


def _egcd(a: int, b: int) -> tuple[int, int, int]:
    if b == 0:
        return (abs(a), 1 if a >= 0 else -1, 0)
    g, x1, y1 = _egcd(b, a % b)
    return (g, y1, x1 - (a // b) * y1)


def smith_normal_form(
    matrix: list[list[int]],
) -> tuple[list[list[int]], list[list[int]], list[list[int]], list[int]]:
    """Compute exact Smith Normal Form S = U * A * V over Z with U, V unimodular."""
    if not matrix or not matrix[0]:
        r = len(matrix)
        c = len(matrix[0]) if matrix else 0
        return [[0] * c for _ in range(r)], eye_int(r), eye_int(c), []

    m, n = len(matrix), len(matrix[0])
    A = [[int(v) for v in row] for row in matrix]
    U = eye_int(m)
    V = eye_int(n)

    def swap_rows(i: int, j: int) -> None:
        if i != j:
            A[i], A[j] = A[j], A[i]
            U[i], U[j] = U[j], U[i]

    def swap_cols(i: int, j: int) -> None:
        if i != j:
            for r in range(m):
                A[r][i], A[r][j] = A[r][j], A[r][i]
            for r in range(n):
                V[r][i], V[r][j] = V[r][j], V[r][i]

    def add_row(dst: int, src: int, q: int) -> None:
        if q == 0:
            return
        for c in range(n):
            A[dst][c] += q * A[src][c]
        for c in range(m):
            U[dst][c] += q * U[src][c]

    def add_col(dst: int, src: int, q: int) -> None:
        if q == 0:
            return
        for r in range(m):
            A[r][dst] += q * A[r][src]
        for r in range(n):
            V[r][dst] += q * V[r][src]

    def combine_rows(i: int, j: int, a: int, b: int, c: int, d: int) -> None:
        # [row_i; row_j] <- [[a, b], [c, d]] @ [row_i; row_j]
        for col in range(n):
            vi, vj = A[i][col], A[j][col]
            A[i][col] = a * vi + b * vj
            A[j][col] = c * vi + d * vj
        for col in range(m):
            ui, uj = U[i][col], U[j][col]
            U[i][col] = a * ui + b * uj
            U[j][col] = c * ui + d * uj

    def combine_cols(i: int, j: int, a: int, b: int, c: int, d: int) -> None:
        # [col_i, col_j] <- [col_i, col_j] @ [[a, c], [b, d]]
        for r in range(m):
            vi, vj = A[r][i], A[r][j]
            A[r][i] = a * vi + b * vj
            A[r][j] = c * vi + d * vj
        for r in range(n):
            vi, vj = V[r][i], V[r][j]
            V[r][i] = a * vi + b * vj
            V[r][j] = c * vi + d * vj

    def neg_row(i: int) -> None:
        for c in range(n):
            A[i][c] = -A[i][c]
        for c in range(m):
            U[i][c] = -U[i][c]

    t = 0
    while t < min(m, n):
        # Find smallest nonzero absolute entry in submatrix [t:, t:]
        best: tuple[int, int, int] | None = None
        for i in range(t, m):
            for j in range(t, n):
                val = abs(A[i][j])
                if val > 0 and (best is None or val < best[0]):
                    best = (val, i, j)
        if best is None:
            break
        _, bi, bj = best
        swap_rows(t, bi)
        swap_cols(t, bj)
        if A[t][t] < 0:
            neg_row(t)

        changed = True
        while changed:
            changed = False
            # Eliminate column t
            for i in range(t + 1, m):
                if A[i][t] != 0:
                    if A[i][t] % A[t][t] == 0:
                        add_row(i, t, -(A[i][t] // A[t][t]))
                    else:
                        g, x, y = _egcd(A[t][t], A[i][t])
                        # Bezout: x*a + y*b = g; [[x, y], [-b/g, a/g]] has det = (x*a + y*b)/g = 1
                        a0, b0 = A[t][t], A[i][t]
                        combine_rows(t, i, x, y, -(b0 // g), a0 // g)
                        changed = True
            # Eliminate row t
            for j in range(t + 1, n):
                if A[t][j] != 0:
                    if A[t][j] % A[t][t] == 0:
                        add_col(j, t, -(A[t][j] // A[t][t]))
                    else:
                        g, x, y = _egcd(A[t][t], A[t][j])
                        a0, b0 = A[t][t], A[t][j]
                        combine_cols(t, j, x, y, -(b0 // g), a0 // g)
                        changed = True
            # Check divisibility of lower-right submatrix by A[t][t]
            if A[t][t] < 0:
                neg_row(t)
            piv = A[t][t]
            bad = None
            for i in range(t + 1, m):
                for j in range(t + 1, n):
                    if A[i][j] % piv != 0:
                        bad = (i, j)
                        break
                if bad is not None:
                    break
            if bad is not None:
                add_row(t, bad[0], 1)
                changed = True
        if A[t][t] < 0:
            neg_row(t)
        t += 1

    inv_factors = [A[i][i] for i in range(min(m, n)) if A[i][i] != 0]
    # Rigorous self-check
    assert matmul_int(matmul_int(U, matrix), V) == A, "SNF identity UAV=S violated"
    assert abs(det_exact(U)) == 1 and abs(det_exact(V)) == 1, "SNF unimodularity violated"
    return A, U, V, inv_factors


# ---------------------------------------------------------------------------
# Parikh-SNF Scale-and-Sign Gauge Analysis (Theorem 1)
# ---------------------------------------------------------------------------

def build_parikh_matrix(
    words: list[tuple[str, ...]], alphabet: tuple[str, ...], include_ed_col: bool
) -> list[list[int]]:
    rows: list[list[int]] = []
    idx = {sym: i for i, sym in enumerate(alphabet)}
    k = len(alphabet)
    for w in words:
        counts = [0] * k
        for sym in w:
            counts[idx[sym]] += 1
        rows.append(([1] + counts) if include_ed_col else counts)
    return rows


def analyze_parikh_gauge(
    words: list[tuple[str, ...]], alphabet: tuple[str, ...], learned_ed: bool = True
) -> dict[str, Any]:
    """Exact Parikh-SNF gauge diagnostics for linear modular architectures."""
    A = build_parikh_matrix(words, alphabet, include_ed_col=learned_ed)
    cols = len(alphabet) + (1 if learned_ed else 0)
    rank = exact_rational_rank(A)
    nullity = cols - rank
    S, U, V, inv_factors = smith_normal_form(A)
    torsion_factors = [d for d in inv_factors if d > 1]
    torsion_order = 1
    for d in inv_factors:
        torsion_order *= d

    # Continuous witness vector from exact rational nullspace
    null_basis = exact_rational_nullspace(A)
    continuous_witness = None
    if null_basis:
        v = null_basis[0]
        lcm_den = 1
        for frac in v:
            lcm_den = math.lcm(lcm_den, frac.denominator)
        continuous_witness = [int(frac * lcm_den) for frac in v]

    # Discrete sign/root-of-unity witness from SNF column where d_i > 1
    sign_witness = None
    torsion_modulus = None
    for idx_d, d in enumerate(inv_factors):
        if d > 1:
            col_v = [V[r][idx_d] for r in range(cols)]
            sign_witness = col_v
            torsion_modulus = d
            break

    return {
        "learned_ed": learned_ed,
        "num_words": len(words),
        "cols": cols,
        "rank": rank,
        "continuous_scale_nullity": nullity,
        "snf_invariant_factors": inv_factors,
        "torsion_factors": torsion_factors,
        "discrete_torsion_order": torsion_order,
        "continuous_witness": continuous_witness,
        "torsion_witness": sign_witness,
        "torsion_modulus": torsion_modulus,
        "has_sign_gauge": any(d % 2 == 0 for d in inv_factors) or nullity > 0,
    }


# ---------------------------------------------------------------------------
# Ambient Centralizer & Kernel-Image Diagnostics (Theorem 4)
# ---------------------------------------------------------------------------

def _compose(p: tuple[int, ...], q: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(p[q[i]] for i in range(len(q)))


def _pow_perm(p: tuple[int, ...], exp: int) -> tuple[int, ...]:
    n = len(p)
    cur = tuple(range(n))
    for _ in range(exp):
        cur = _compose(p, cur)
    return cur


def analyze_ambient_centralizer(
    env: TransformationSystem, word_lengths_in_train: set[int]
) -> dict[str, Any]:
    """Compute exact permutation centralizer C_{S_n}(M) and g-torsion ambiguity."""
    n = env.state_size
    if n > 7:
        return {"skipped": True, "reason": "n > 7"}
    ident = tuple(range(n))
    ops = list(env.operators.values())
    centralizer: list[tuple[int, ...]] = []
    for z in permutations(range(n)):
        if all(_compose(z, op) == _compose(op, z) for op in ops):
            centralizer.append(z)
    g = math.gcd(*word_lengths_in_train) if word_lengths_in_train else 0
    g_torsion = []
    if g > 0:
        for z in centralizer:
            if _pow_perm(z, g) == ident:
                g_torsion.append(list(z))
    return {
        "state_size": n,
        "centralizer_size": len(centralizer),
        "gcd_train_lengths": g,
        "g_torsion_count": len(g_torsion),
        "g_torsion_elements": g_torsion,
        "has_centralizer_obstruction": len(g_torsion) > 1,
    }


def analyze_kernel_image(env: TransformationSystem, split: DataSplit) -> dict[str, Any]:
    """Check per-primitive input image coverage and suffix kernel separation."""
    n = env.state_size
    input_cov: dict[str, set[int]] = {sym: set() for sym in env.alphabet}
    suffix_maps: dict[str, dict[int, set[tuple[int, ...]]]] = {
        sym: {s: set() for s in range(n)} for sym in env.alphabet
    }

    for x, w, _y in split.train_obs:
        cur = x
        for pos, sym in enumerate(w):
            input_cov[sym].add(cur)
            suffix = w[pos + 1 :]
            suf_map = env.compose_word_map(suffix) if suffix else tuple(range(n))
            # Record which outputs suf_map produces on all states (to detect collisions)
            suffix_maps[sym][cur].add(suf_map)
            cur = env.operators[sym][cur]

    uncovered = {
        sym: sorted(set(range(n)) - cov) for sym, cov in input_cov.items() if len(cov) < n
    }

    # For each primitive sym and covered state s, check whether suffix maps separate
    # the true output y_true = T_sym(s) from all other states y_alt != y_true
    unseparated_outputs: dict[str, dict[int, list[int]]] = {}
    for sym in env.alphabet:
        sym_unsep: dict[int, list[int]] = {}
        for s in sorted(input_cov[sym]):
            smaps = suffix_maps[sym][s]
            y_true = env.operators[sym][s]
            indistinguishable = [
                y_alt
                for y_alt in range(n)
                if y_alt != y_true and all(sm[y_alt] == sm[y_true] for sm in smaps)
            ]
            if indistinguishable:
                sym_unsep[s] = indistinguishable
        if sym_unsep:
            unseparated_outputs[sym] = sym_unsep

    return {
        "uncovered_inputs": uncovered,
        "unseparated_outputs": unseparated_outputs,
        "kernel_image_identifiable": (not uncovered and not unseparated_outputs),
    }


# ---------------------------------------------------------------------------
# Exact Discrete Version Space CSP Solver
# ---------------------------------------------------------------------------

def solve_exact_version_space(
    env: TransformationSystem,
    train_obs: list[tuple[int, tuple[str, ...], int]],
    bijection_only: bool | None = None,
    max_solutions: int = 256,
) -> dict[str, Any]:
    """Find all discrete operator assignments {sym: tuple[int,...]} matching train_obs.

    Uses exact arc-consistency/forward-checking propagation over word equations.
    """
    n = env.state_size
    alpha = env.alphabet
    k = len(alpha)
    use_bij = env.is_group if bijection_only is None else bijection_only

    # Group observations by word -> dict[x, y]
    word_constraints: dict[tuple[str, ...], list[tuple[int, int]]] = {}
    for x, w, y in train_obs:
        word_constraints.setdefault(w, []).append((x, y))

    # Fast specialized solver when bijection_only=True (covers n <= 6 in milliseconds!)
    if use_bij:
        all_perms = list(permutations(range(n)))
        # Order symbols by how early they appear in length-1 or short words
        sym_order = sorted(
            alpha,
            key=lambda s: (
                min((len(w) for w in word_constraints if s in w), default=99),
                -sum(1 for w in word_constraints if s in w),
            ),
        )
        # Pre-index words by which prefix of sym_order covers them
        word_items = list(word_constraints.items())
        solutions: list[dict[str, tuple[int, ...]]] = []

        def _check_partial(assigned: dict[str, tuple[int, ...]]) -> bool:
            for w, pairs in word_items:
                if all(sym in assigned for sym in w):
                    for x, y in pairs:
                        cur = x
                        for sym in w:
                            cur = assigned[sym][cur]
                        if cur != y:
                            return False
            return True

        # Additional algebraic deduction for length-2 words:
        # If (a, b) is in word_items with full coverage and a is assigned while b is not,
        # then b is uniquely forced if a is a bijection!
        full_len2 = {
            w: dict(pairs)
            for w, pairs in word_items
            if len(w) == 2 and len(pairs) == n
        }

        def _search_bij(idx_s: int, assigned: dict[str, tuple[int, ...]]) -> None:
            if len(solutions) >= max_solutions:
                return
            if idx_s == k:
                if _check_partial(assigned):
                    solutions.append(dict(assigned))
                return
            sym = sym_order[idx_s]
            # Check if sym is already uniquely forced by some length-2 word (a, sym) or (sym, b)
            forced: tuple[int, ...] | None = None
            for (w0, w1), mp in full_len2.items():
                if w0 in assigned and w1 == sym:
                    op0 = assigned[w0]
                    cand = [0] * n
                    for x in range(n):
                        cand[op0[x]] = mp[x]
                    if len(set(cand)) != n:
                        return
                    forced = tuple(cand)
                    break
                if w1 in assigned and w0 == sym:
                    op1 = assigned[w1]
                    inv1 = [0] * n
                    for i, v in enumerate(op1):
                        inv1[v] = i
                    cand = [inv1[mp[x]] for x in range(n)]
                    if len(set(cand)) != n:
                        return
                    forced = tuple(cand)
                    break

            cands = [forced] if forced is not None else all_perms
            for perm in cands:
                assigned[sym] = perm
                if _check_partial(assigned):
                    _search_bij(idx_s + 1, assigned)
                del assigned[sym]
                if len(solutions) >= max_solutions:
                    return

        _search_bij(0, {})
    else:
        # General transformation monoid X^X (n <= 4): domain per (sym, state)
        # Initial domains from length-1 observations + suffix constraints
        domains: dict[tuple[str, int], set[int]] = {
            (sym, x): set(range(n)) for sym in alpha for x in range(n)
        }
        for w, pairs in word_constraints.items():
            if len(w) == 1:
                sym = w[0]
                for x, y in pairs:
                    domains[(sym, x)] &= {y}

        # Propagate domains for length-2 constraints (a, b): b[a[x]] == y
        len2_items = [(w, pairs) for w, pairs in word_constraints.items() if len(w) == 2]
        changed = True
        while changed:
            changed = False
            for (s0, s1), pairs in len2_items:
                for x, y in pairs:
                    allowed_mid = {m for m in domains[(s0, x)] if y in domains[(s1, m)]}
                    if len(allowed_mid) < len(domains[(s0, x)]):
                        domains[(s0, x)] = allowed_mid
                        changed = True
                    if len(allowed_mid) == 1:
                        m = next(iter(allowed_mid))
                        if domains[(s1, m)] != {y}:
                            if y not in domains[(s1, m)]:
                                return {
                                    "search_space": "X^X",
                                    "num_solutions": 0,
                                    "truncated": False,
                                    "solutions": [],
                                }
                            domains[(s1, m)] = {y}
                            changed = True

        # Generate valid operator candidates per symbol from domains
        op_cands: dict[str, list[tuple[int, ...]]] = {}
        for sym in alpha:
            lists = [sorted(domains[(sym, x)]) for x in range(n)]
            if any(len(lst) == 0 for lst in lists):
                return {
                    "search_space": "X^X",
                    "num_solutions": 0,
                    "truncated": False,
                    "solutions": [],
                }
            op_cands[sym] = list(product(*lists))

        sym_order = sorted(alpha, key=lambda s: len(op_cands[s]))
        word_items = list(word_constraints.items())
        solutions = []

        def _check_partial_gen(assigned: dict[str, tuple[int, ...]]) -> bool:
            for w, pairs in word_items:
                if all(s in assigned for s in w):
                    for x, y in pairs:
                        cur = x
                        for s in w:
                            cur = assigned[s][cur]
                        if cur != y:
                            return False
            return True

        def _search_gen(idx_s: int, assigned: dict[str, tuple[int, ...]]) -> None:
            if len(solutions) >= max_solutions:
                return
            if idx_s == k:
                if _check_partial_gen(assigned):
                    solutions.append(dict(assigned))
                return
            sym = sym_order[idx_s]
            for op in op_cands[sym]:
                assigned[sym] = op
                if _check_partial_gen(assigned):
                    _search_gen(idx_s + 1, assigned)
                del assigned[sym]
                if len(solutions) >= max_solutions:
                    return

        _search_gen(0, {})

    true_ops = env.operators
    contains_true = any(sol == true_ops for sol in solutions)
    return {
        "search_space": "Sym(X)" if use_bij else "X^X",
        "num_solutions": len(solutions),
        "truncated": len(solutions) >= max_solutions,
        "contains_true": contains_true,
        "uniquely_identifiable": len(solutions) == 1 and contains_true,
        "solutions": [
            {sym: list(op) for sym, op in sol.items()} for sol in solutions
        ],
    }


def find_minimal_distinguishing_word(
    solutions: list[dict[str, list[int]]],
    alphabet: tuple[str, ...],
    train_words: set[tuple[str, ...]],
    state_size: int,
    max_len: int = 4,
) -> dict[str, Any] | None:
    """Find shortest unseen word maximizing hypothesis separation across version space."""
    if len(solutions) <= 1:
        return None
    best: tuple[int, int, tuple[str, ...], int] | None = None
    for length in range(1, max_len + 1):
        for w in product(alphabet, repeat=length):
            if w in train_words:
                continue
            # Full-word signature per solution
            sigs = []
            for sol in solutions:
                mp = []
                for x in range(state_size):
                    cur = x
                    for s in w:
                        cur = sol[s][cur]
                    mp.append(cur)
                sigs.append(tuple(mp))
            n_buckets = len(set(sigs))
            if n_buckets > 1:
                # Also find single best input state x*
                best_x = 0
                best_x_buckets = 1
                for x in range(state_size):
                    xsigs = {sigs[i][x] for i in range(len(solutions))}
                    if len(xsigs) > best_x_buckets:
                        best_x_buckets = len(xsigs)
                        best_x = x
                cand = (length, -n_buckets, w, best_x)
                if best is None or cand < best:
                    best = cand
        if best is not None:
            break
    if best is None:
        return None
    return {
        "word": list(best[2]),
        "length": best[0],
        "num_distinct_hypotheses_separated": -best[1],
        "total_hypotheses": len(solutions),
        "best_single_state": best[3],
    }


def audit_environment_split(env: TransformationSystem, split: DataSplit) -> dict[str, Any]:
    """Run full HEXCORE-CCGA algebraic audit on an (environment, split) pair."""
    parikh_learned_ed = analyze_parikh_gauge(split.train_words, env.alphabet, learned_ed=True)
    parikh_fixed_ed = analyze_parikh_gauge(split.train_words, env.alphabet, learned_ed=False)
    train_lens = {len(w) for w in split.train_words}
    cent = analyze_ambient_centralizer(env, train_lens)
    ki = analyze_kernel_image(env, split)
    vs = solve_exact_version_space(env, split.train_obs, max_solutions=128)
    dist = find_minimal_distinguishing_word(
        vs["solutions"],
        env.alphabet,
        set(split.train_words),
        env.state_size,
        max_len=3,
    )
    return {
        "env": env.name,
        "split": split.name,
        "state_size": env.state_size,
        "alphabet_size": len(env.alphabet),
        "is_group": env.is_group,
        "parikh_learned_ed": parikh_learned_ed,
        "parikh_fixed_ed": parikh_fixed_ed,
        "ambient_centralizer": cent,
        "kernel_image": ki,
        "discrete_version_space_size": vs["num_solutions"],
        "discrete_version_space_truncated": vs["truncated"],
        "discrete_uniquely_identifiable": vs["uniquely_identifiable"],
        "minimal_distinguishing_word": dist,
    }
