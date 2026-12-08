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


# ==============================================================================
# Cycle 4 Extensions: Generalized Oblique/Wedderburn PGC & Zero-Privilege Curator
# ==============================================================================

def oblique_perron_reflection(pi: Sequence[float | Fraction]) -> list[list[Fraction]]:
    """Exact Oblique Perron-Biorthogonal Reflection H_pi = 2 pi 1^T - I_n (Q2).

    Generalizes Cycle 2's symmetric Householder reflection to non-doubly-stochastic
    irreversible monoids sharing a stationary distribution pi (sum(pi) = 1).
    Satisfies H_pi^2 = I, 1^T H_pi = 1^T, and H_pi T = T H_pi for all column-stochastic T fixing pi.
    """
    n = len(pi)
    vec = [Fraction(v).limit_denominator(10**9) for v in pi]
    return [
        [2 * vec[i] - (Fraction(1) if i == j else Fraction(0)) for j in range(n)]
        for i in range(n)
    ]


def wedderburn_block_pgc(
    learned_mats: Sequence[Sequence[Sequence[float | Fraction]]],
    idempotents: Sequence[Sequence[Sequence[float | Fraction]]],
) -> dict[str, Any]:
    """Wedderburn-Malcev Block-Idempotent PGC H(s) = sum_r s_r P_r (Q2, zero extra data).

    Recovers exact sign bits s in {+1, -1}^m minimizing negative-entry violation
    across all candidate operators H(s) @ M_a, curing split-mode partial reflections
    where Cycle 2's global rank-1 PGC fails.
    """
    from itertools import product

    m = len(idempotents)
    n = len(idempotents[0])

    def _mm(A, B):
        return [[sum(A[i][k] * B[k][j] for k in range(n)) for j in range(n)] for i in range(n)]

    best_signs: list[int] | None = None
    best_neg_energy: float | None = None
    best_mats = None

    for signs in product((1, -1), repeat=m):
        H = [[0.0] * n for _ in range(n)]
        for s, P in zip(signs, idempotents):
            for i in range(n):
                for j in range(n):
                    H[i][j] += float(s) * float(P[i][j])
        cands = [_mm(H, [[float(v) for v in row] for row in M]) for M in learned_mats]
        neg_energy = sum(min(0.0, v) ** 2 for C in cands for row in C for v in row)
        if best_neg_energy is None or neg_energy < best_neg_energy:
            best_neg_energy = neg_energy
            best_signs = list(signs)
            best_mats = cands

    return {
        "signs": best_signs,
        "negative_entry_energy": best_neg_energy,
        "canonical_mats": best_mats,
    }


def _compose_map(p: tuple[int, ...], q: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(p[q[x]] for x in range(len(q)))


def _eval_word_map(ops: dict[str, tuple[int, ...]], word: Sequence[str]) -> tuple[int, ...]:
    n = len(next(iter(ops.values())))
    cur = tuple(range(n))
    for sym in word:
        cur = _compose_map(ops[sym], cur)
    return cur


def zero_privilege_symmetry_twin_query(
    learned_ops: dict[str, Sequence[int]],
    train_words: Sequence[Sequence[str]],
) -> dict[str, Any]:
    """Zero-Privilege Symmetry-Twin Curator (Q5/Q6, immune to CE-12 basin collapse).

    Uses ONLY the learned operator maps `learned_ops` and observed `train_words`
    (ZERO access to ground-truth environment algebra!). Synthesizes a non-trivial
    training-loss-preserving gauge twin (global centralizer or kernel-fiber swap)
    and returns the shortest word separating the model from its twin.
    """
    from itertools import permutations

    ops = {k: tuple(int(v) for v in mp) for k, mp in learned_ops.items()}
    alpha = sorted(ops.keys())
    n = len(ops[alpha[0]])
    w_tuples = [tuple(w) for w in train_words]
    train_targets = {w: _eval_word_map(ops, w) for w in w_tuples}

    # 1. Global left-gauge twin (for small state spaces n <= 6)
    if n <= 6:
        ident = tuple(range(n))
        for perm in permutations(range(n)):
            if perm == ident:
                continue
            cand = {a: _compose_map(perm, ops[a]) for a in alpha}
            if all(_eval_word_map(cand, w) == train_targets[w] for w in w_tuples):
                for a in alpha:
                    if cand[a] != ops[a]:
                        return {
                            "twin_found": True,
                            "twin_kind": "global_gauge_twin",
                            "twin_witness": list(perm),
                            "chosen_query": [a],
                        }

    # 2. Per-operator kernel-fiber twin (scalable O(|A|^2 * n^2))
    fiber_swaps: set[tuple[int, int]] = set()
    for b in alpha:
        mp = ops[b]
        for u in range(n):
            for v in range(u + 1, n):
                if mp[u] == mp[v]:
                    fiber_swaps.add((u, v))
    for a in alpha:
        for u, v in sorted(fiber_swaps):
            swap = list(range(n))
            swap[u], swap[v] = v, u
            cand = dict(ops)
            cand[a] = _compose_map(tuple(swap), ops[a])
            if cand[a] != ops[a] and all(_eval_word_map(cand, w) == train_targets[w] for w in w_tuples):
                return {
                    "twin_found": True,
                    "twin_kind": "kernel_fiber_twin",
                    "twin_witness": [a, u, v],
                    "chosen_query": [a],
                }

    return {"twin_found": False, "twin_kind": None, "twin_witness": None, "chosen_query": None}


# ==============================================================================
# Cycle 5 Extensions: Exact Rational Hankel Rank, Cost-Aware VOI & 5-Way Diagnosis
# ==============================================================================

def exact_hankel_rank_q(matrix: Sequence[Sequence[int | float | Fraction]]) -> int:
    """Exact rank over Q of a Hankel / Markov transition matrix (Theorem 11).

    Determines the minimal identifiable latent state dimension observable through
    a given observation readout map without floating-point rank threshold ambiguity.
    """
    if not matrix or not matrix[0]:
        return 0
    rows, cols = len(matrix), len(matrix[0])
    M = [
        [
            v if isinstance(v, Fraction) else Fraction(v).limit_denominator(10**9)
            for v in row
        ]
        for row in matrix
    ]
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


def cost_aware_voi_select(
    hypothesis_predictions: dict[str, Sequence[Any]],
    query_costs: dict[str, float],
    prior: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Select the query maximizing cost-normalized information gain I(H; Y_q) / cost(q).

    Args:
        hypothesis_predictions: mapping query_id -> sequence of predicted outcomes across H.
        query_costs: mapping query_id -> strictly positive query cost.
        prior: optional probability weights over hypotheses (defaults to uniform).
    """
    import math

    if not hypothesis_predictions:
        return {"chosen_query": None, "info_gain_bits": 0.0, "voi_per_cost": 0.0, "scores": {}}

    first_preds = next(iter(hypothesis_predictions.values()))
    n_hyp = len(first_preds)
    if n_hyp <= 1:
        return {"chosen_query": None, "info_gain_bits": 0.0, "voi_per_cost": 0.0, "scores": {}}

    if prior is None:
        probs = [1.0 / n_hyp] * n_hyp
    else:
        total_p = sum(float(p) for p in prior)
        probs = [float(p) / total_p for p in prior] if total_p > 0 else [1.0 / n_hyp] * n_hyp

    best_q: str | None = None
    best_voi = -1.0
    best_ig = 0.0
    scores: dict[str, dict[str, float]] = {}

    for q, preds in hypothesis_predictions.items():
        cost = max(1e-9, float(query_costs.get(q, 1.0)))
        buckets: dict[Any, float] = {}
        for p, out in zip(probs, preds):
            buckets[out] = buckets.get(out, 0.0) + p
        ig_bits = -sum(pb * math.log2(pb) for pb in buckets.values() if pb > 1e-15)
        voi = ig_bits / cost
        scores[q] = {
            "info_gain_bits": round(ig_bits, 6),
            "cost": round(cost, 6),
            "voi_per_cost": round(voi, 6),
        }
        if voi > best_voi + 1e-12:
            best_voi = voi
            best_ig = ig_bits
            best_q = q

    return {
        "chosen_query": best_q,
        "info_gain_bits": round(best_ig, 6),
        "voi_per_cost": round(max(0.0, best_voi), 6),
        "scores": scores,
    }


def five_way_continual_diagnosis(
    *,
    best_existing_bank_loss: float,
    routed_loss: float,
    old_task_drift: float,
    challenger_ambiguity: float,
    optimization_grad_norm: float,
    loss_tol: float = 0.05,
    drift_tol: float = 0.02,
    ambiguity_tol: float = 0.05,
    grad_tol: float = 1e-3,
) -> dict[str, str]:
    """Cycle 5 Problem E 5-way continual-learning failure diagnosis.

    Separates:
      1. AMBIGUOUS_DATA: unresolved gauge/equivalence class -> query active challenger
      2. REPRESENTATION_INTERFERENCE: shared encoder/subspace drift -> subspace-project updates
      3. ROUTING_CONFLICT: an existing bank op solves the batch, router picked wrong slot -> update router only
      4. NEW_PRIMITIVE_NEEDED: no existing op fits even with oracle routing -> allocate modular slot
      5. OPTIMIZATION_FAILURE: existing bank fits and router is near-optimal, yet gradient stalled -> restart/LR adapt
    """
    if challenger_ambiguity > ambiguity_tol:
        return {
            "diagnosis": "AMBIGUOUS_DATA",
            "action": "query_gauge_challenger_before_parameter_update",
        }
    if old_task_drift > drift_tol:
        return {
            "diagnosis": "REPRESENTATION_INTERFERENCE",
            "action": "orthogonal_subspace_projection_on_shared_encoder",
        }
    if best_existing_bank_loss <= loss_tol and (routed_loss - best_existing_bank_loss) > loss_tol:
        return {
            "diagnosis": "ROUTING_CONFLICT",
            "action": "freeze_operator_bank_and_update_router_with_replay",
        }
    if best_existing_bank_loss > loss_tol:
        return {
            "diagnosis": "NEW_PRIMITIVE_NEEDED",
            "action": "allocate_modular_operator_slot_with_replay_protected_router",
        }
    if routed_loss > loss_tol and optimization_grad_norm > grad_tol:
        return {
            "diagnosis": "OPTIMIZATION_FAILURE",
            "action": "reseed_or_switch_optimizer_rule_with_rollback_guard",
        }
    return {
        "diagnosis": "CONVERGED",
        "action": "preserve_parameters",
    }


# ==============================================================================
# Cycle 6 Extensions: Relational Bisimulation Alignment & Counterfactual Bisection
# ==============================================================================

def operator_relational_fingerprint(op_map: Sequence[int]) -> dict[str, Any]:
    """Compute basis- and label-invariant structural fingerprint of a discrete operator (Theorem 17).

    Invariant under arbitrary state relabelings phi in S_n (conjugacy M -> phi M phi^{-1}):
      - image_size: |Im(M)|
      - fixed_points: |{s : M(s) = s}|
      - indegree_profile: sorted multiset of preimage fiber sizes |M^{-1}(y)|
      - cycle_lengths: sorted multiset of directed cycle lengths in the functional graph
    """
    n = len(op_map)
    mp = [int(v) for v in op_map]
    indeg = [0] * n
    fixed = 0
    for s, ns in enumerate(mp):
        indeg[ns] += 1
        if ns == s:
            fixed += 1

    # Functional-graph cycle decomposition
    state_mark = [0] * n  # 0=unvisited, 1=visiting, 2=done
    cycles: list[int] = []
    for start in range(n):
        if state_mark[start] != 0:
            continue
        path_idx: dict[int, int] = {}
        cur = start
        step = 0
        while state_mark[cur] == 0:
            state_mark[cur] = 1
            path_idx[cur] = step
            cur = mp[cur]
            step += 1
        if state_mark[cur] == 1:
            cycles.append(step - path_idx[cur])
        for node in path_idx:
            state_mark[node] = 2

    return {
        "n_states": n,
        "image_size": sum(1 for c in indeg if c > 0),
        "fixed_points": fixed,
        "indegree_profile": tuple(sorted(indeg)),
        "cycle_lengths": tuple(sorted(cycles)),
    }


def find_relational_bisimulations(
    source_ops: Sequence[Sequence[int]],
    target_ops: Sequence[Sequence[int]],
    *,
    anchors: dict[int, int] | None = None,
    max_solutions: int = 32,
) -> dict[str, Any]:
    """Discover exact state bijections phi conjugating source_ops to target_ops (Theorem 17).

    Finds bijections phi: {0..n-1} -> {0..n-1} such that for every operator k and state s:
        phi(source_ops[k][s]) == target_ops[k][phi(s)].
    When |Aut(S)| = 1 (rigid algebra), 0 anchors suffice for unique exact alignment.
    When |Aut(S)| > 1 (symmetric algebra, CE-17), returns the full automorphism orbit
    (up to max_solutions) and allows minimal anchor disambiguation via `anchors`.
    """
    if not source_ops or len(source_ops) != len(target_ops):
        return {"aligned": False, "num_bisimulations": 0, "solutions": [], "unique": False}

    n = len(source_ops[0])
    k_ops = len(source_ops)
    src = [[int(v) for v in op] for op in source_ops]
    tgt = [[int(v) for v in op] for op in target_ops]

    # Per-state structural signature (indegree & self-loop flags across all ops) prunes search
    def _state_sig(ops: list[list[int]], s: int) -> tuple[int, ...]:
        sig: list[int] = []
        for op in ops:
            sig.append(1 if op[s] == s else 0)
            sig.append(sum(1 for u in range(n) if op[u] == s))
            sig.append(1 if op[op[s]] == s else 0)
        return tuple(sig)

    src_sigs = [_state_sig(src, s) for s in range(n)]
    tgt_sigs = [_state_sig(tgt, t) for t in range(n)]

    fixed_map: dict[int, int] = {int(k): int(v) for k, v in (anchors or {}).items()}
    used_tgt: set[int] = set(fixed_map.values())
    if len(used_tgt) != len(fixed_map):
        return {"aligned": False, "num_bisimulations": 0, "solutions": [], "unique": False}

    # Build candidate target lists ordered by most-constrained source state first
    candidates: dict[int, list[int]] = {}
    for s in range(n):
        if s in fixed_map:
            t = fixed_map[s]
            if not (0 <= t < n) or src_sigs[s] != tgt_sigs[t]:
                return {"aligned": False, "num_bisimulations": 0, "solutions": [], "unique": False}
            candidates[s] = [t]
        else:
            candidates[s] = [t for t in range(n) if t not in used_tgt and tgt_sigs[t] == src_sigs[s]]
            if not candidates[s]:
                return {"aligned": False, "num_bisimulations": 0, "solutions": [], "unique": False}

    order = sorted(range(n), key=lambda s: (0 if s in fixed_map else 1, len(candidates[s]), s))
    mapping = [-1] * n
    used = [False] * n
    solutions: list[list[int]] = []

    def _consistent(s: int, t: int) -> bool:
        for k in range(k_ops):
            ns = src[k][s]
            nt = tgt[k][t]
            if ns == s:
                if nt != t:
                    return False
            elif mapping[ns] != -1 and mapping[ns] != nt:
                return False
            # Also check already-mapped predecessors pointing into s
            for u in range(n):
                if mapping[u] != -1:
                    if src[k][u] == s and tgt[k][mapping[u]] != t:
                        return False
        return True

    def _backtrack(pos: int) -> None:
        if len(solutions) >= max_solutions:
            return
        if pos == n:
            solutions.append(list(mapping))
            return
        s = order[pos]
        for t in candidates[s]:
            if used[t]:
                continue
            if not _consistent(s, t):
                continue
            mapping[s] = t
            used[t] = True
            _backtrack(pos + 1)
            mapping[s] = -1
            used[t] = False

    _backtrack(0)
    return {
        "aligned": len(solutions) > 0,
        "num_bisimulations": len(solutions),
        "unique": len(solutions) == 1,
        "solutions": solutions,
    }


def localize_fault_bisection(
    trace_states: Sequence[Any],
    oracle_check_fn: Any,
) -> dict[str, Any]:
    """O(log L) counterfactual binary-bisection fault localizer (Problem 4).

    Given a reasoning trajectory `trace_states` of length L+1 (s_0, s_1, ..., s_L)
    and a step-validity predicate `oracle_check_fn(step_idx, state) -> bool`:
      - If the final state passes (`oracle_check_fn(L, s_L) == True`), returns
        `fault_detected=False` (note CE-19: irreversible erasure can mask an earlier
        corrupted state from an end-state-only check!).
      - Otherwise performs binary search over [1..L] in at most ceil(log2(L)) queries
        to pinpoint the earliest divergent reasoning step `t*`.
    """
    if len(trace_states) < 2:
        return {"fault_detected": False, "localized_step": None, "queries_used": 0}

    L = len(trace_states) - 1
    queries = 1
    if bool(oracle_check_fn(L, trace_states[L])):
        return {"fault_detected": False, "localized_step": None, "queries_used": queries}

    lo, hi = 1, L
    while lo < hi:
        mid = (lo + hi) // 2
        queries += 1
        if bool(oracle_check_fn(mid, trace_states[mid])):
            lo = mid + 1
        else:
            hi = mid

    return {
        "fault_detected": True,
        "localized_step": lo,
        "queries_used": queries,
    }


# ==============================================================================
# Cycle 7 Extensions: Algebraic Quotient Deconvolution & Continuous SG-RBA
# ==============================================================================

def _project_col_delta_plus_py(M: list[list[float]]) -> list[list[float]]:
    n = len(M)
    m = len(M[0]) if n else 0
    out = [[max(0.0, float(M[i][j])) for j in range(m)] for i in range(n)]
    for j in range(m):
        col = [out[i][j] for i in range(n)]
        if sum(col) <= 1.0:
            continue
        u = sorted(col, reverse=True)
        cssv = 0.0
        rho = 0
        for i, val in enumerate(u):
            cssv += val
            if val - (cssv - 1.0) / (i + 1) > 0.0:
                rho = i
        theta = (sum(u[: rho + 1]) - 1.0) / (rho + 1)
        for i in range(n):
            out[i][j] = max(0.0, col[i] - theta)
    return out


def algebraic_quotient_deconvolve(
    observed_l1: dict[int, Sequence[Sequence[float]]],
    observed_l2: dict[tuple[int, int], Sequence[Sequence[float]]],
    num_ops: int,
    *,
    steps: int = 120,
) -> dict[str, Any]:
    """Theorem 22 convex algebraic quotient deconvolution for un-witnessed L=2 operators on Delta_+.

    Given witnessed single-step transition matrices `observed_l1[k]` and observed L=2 pair
    compositions `observed_l2[(a, b)]` (applying `a` first then `b`, i.e., M_b @ M_a), resolves
    every un-witnessed operator connected to the witnessed set by solving the strictly convex
    projected quadratic least-squares problem over Delta_+.

    Transparently reports `unresolved_ops` for any disconnected component (CE-22 gauge barrier).
    """
    if not observed_l1:
        return {"resolved_ops": {}, "unresolved_ops": list(range(num_ops))}
    first_mat = next(iter(observed_l1.values()))
    n = len(first_mat)

    def _mm(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
        return [[sum(A[i][p] * B[p][j] for p in range(n)) for j in range(n)] for i in range(n)]

    def _mt(A: list[list[float]]) -> list[list[float]]:
        return [[A[r][c] for r in range(n)] for c in range(n)]

    resolved: dict[int, list[list[float]]] = {
        int(k): _project_col_delta_plus_py([[float(v) for v in row] for row in mat])
        for k, mat in observed_l1.items()
    }
    l2_proj: dict[tuple[int, int], list[list[float]]] = {
        (int(a), int(b)): _project_col_delta_plus_py([[float(v) for v in row] for row in mat])
        for (a, b), mat in observed_l2.items()
    }

    for _ in range(num_ops):
        progressed = False
        for u in range(num_ops):
            if u in resolved:
                continue
            left_c = [(resolved[k], l2_proj[(u, k)]) for k in resolved if (u, k) in l2_proj]
            right_c = [(resolved[k], l2_proj[(k, u)]) for k in resolved if (k, u) in l2_proj]
            if not left_c and not right_c:
                continue
            Mu = [[(1.0 / n if i == j else 0.0) for j in range(n)] for i in range(n)]
            lr = 0.28 / (len(left_c) + len(right_c))
            for _step in range(steps):
                G = [[0.0] * n for _ in range(n)]
                for Mk, P in left_c:
                    prod = _mm(Mk, Mu)
                    R = [[prod[i][j] - P[i][j] for j in range(n)] for i in range(n)]
                    g = _mm(_mt(Mk), R)
                    for i in range(n):
                        for j in range(n):
                            G[i][j] += g[i][j]
                for Mk, P in right_c:
                    prod = _mm(Mu, Mk)
                    R = [[prod[i][j] - P[i][j] for j in range(n)] for i in range(n)]
                    g = _mm(R, _mt(Mk))
                    for i in range(n):
                        for j in range(n):
                            G[i][j] += g[i][j]
                Mu = _project_col_delta_plus_py(
                    [[Mu[i][j] - lr * G[i][j] for j in range(n)] for i in range(n)]
                )
            resolved[u] = Mu
            progressed = True
        if not progressed:
            break

    unresolved = [u for u in range(num_ops) if u not in resolved]
    return {"resolved_ops": resolved, "unresolved_ops": unresolved}


def continuous_sgrba_align(
    ops_a: Sequence[tuple[Sequence[Sequence[float]], Sequence[float]]],
    ops_b: Sequence[tuple[Sequence[Sequence[float]], Sequence[float]]],
    *,
    anchors: Sequence[tuple[Sequence[float], Sequence[float]]] = (),
) -> dict[str, Any]:
    """Theorem 24 Continuous Spectral-Gram Relational Bisimulation Alignment (SG-RBA).

    Recovers BOTH the unknown operator permutation `pi` and the unknown orthogonal basis
    transformation `Q in O(d)` conjugating `(A_k, b_k)` in Modality A to `(B_{pi(k)}, d_{pi(k)})`
    in Modality B up to the exact orthogonal centralizer C_{O(d)}(G):
        B_{pi(k)} ~= Q A_k Q^T,   d_{pi(k)} ~= Q b_k.

    Uses zero external dependencies (pure-Python Jacobi symmetric eigensolver + 2^d sign-flip
    Frobenius search + Krylov-orbit Orthogonal Procrustes when continuous anchors are supplied).
    """
    import itertools
    import math

    k_ops = len(ops_a)
    if k_ops == 0 or k_ops != len(ops_b):
        return {"aligned": False, "pi": [], "Q": [], "op_conjugacy_loss": float("inf")}
    d = len(ops_a[0][0])

    A_list = [([[float(v) for v in row] for row in A], [float(v) for v in b]) for A, b in ops_a]
    B_list = [([[float(v) for v in row] for row in A], [float(v) for v in b]) for A, b in ops_b]
    anc_list = [([float(v) for v in x], [float(v) for v in y]) for x, y in anchors]

    def _mm(X: list[list[float]], Y: list[list[float]]) -> list[list[float]]:
        return [[sum(X[i][p] * Y[p][j] for p in range(d)) for j in range(d)] for i in range(d)]

    def _mv(X: list[list[float]], v: list[float]) -> list[float]:
        return [sum(X[i][j] * v[j] for j in range(d)) for i in range(d)]

    def _mt(X: list[list[float]]) -> list[list[float]]:
        return [[X[r][c] for r in range(d)] for c in range(d)]

    def _tr(X: list[list[float]]) -> float:
        return sum(X[i][i] for i in range(d))

    def _frob_sq(X: list[list[float]], Y: list[list[float]]) -> float:
        return sum((X[i][j] - Y[i][j]) ** 2 for i in range(d) for j in range(d))

    def _fp(op: tuple[list[list[float]], list[float]]) -> list[float]:
        A, b = op
        A2 = _mm(A, A)
        A3 = _mm(A2, A)
        AtA = _mm(_mt(A), A)
        Ab = _mv(A, b)
        return [_tr(A), _tr(A2), _tr(A3), _tr(AtA), sum(v * v for v in b), sum(b[i] * Ab[i] for i in range(d))]

    def _equiv_sym(ops: list[tuple[list[list[float]], list[float]]]) -> list[list[float]]:
        wts = [1.0, 0.73, 0.41, 0.29, 0.53, 0.37]
        H = [[0.0] * d for _ in range(d)]
        for k, (A, b) in enumerate(ops):
            At = _mt(A)
            AtA = _mm(At, A)
            w0, w1, w2 = wts[k % len(wts)], 0.61 * wts[(k + 1) % len(wts)], 1.13 * wts[(k + 2) % len(wts)]
            for i in range(d):
                for j in range(d):
                    H[i][j] += w0 * 0.5 * (A[i][j] + At[i][j]) + w1 * AtA[i][j] + w2 * b[i] * b[j]
        if len(ops) >= 2:
            P01 = _mm(ops[0][0], ops[1][0])
            P10 = _mm(ops[1][0], ops[0][0])
            comm = [[P01[i][j] - P10[i][j] for j in range(d)] for i in range(d)]
            cTc = _mm(_mt(comm), comm)
            for i in range(d):
                for j in range(d):
                    H[i][j] += 0.89 * 0.5 * (P01[i][j] + P01[j][i]) + 0.47 * cTc[i][j]
        return H

    def _jacobi_eig(S: list[list[float]]) -> list[list[float]]:
        M = [row[:] for row in S]
        V = [[1.0 if i == j else 0.0 for j in range(d)] for i in range(d)]
        for _ in range(120):
            p, q, mx = 0, 1 if d > 1 else 0, 0.0
            for i in range(d):
                for j in range(i + 1, d):
                    if abs(M[i][j]) > mx:
                        mx, p, q = abs(M[i][j]), i, j
            if mx < 1e-12:
                break
            theta = 0.5 * math.atan2(2.0 * M[p][q], M[q][q] - M[p][p])
            c, s = math.cos(theta), math.sin(theta)
            for i in range(d):
                if i == p or i == q:
                    continue
                mip, miq = M[i][p], M[i][q]
                M[i][p] = M[p][i] = c * mip - s * miq
                M[i][q] = M[q][i] = s * mip + c * miq
            mpp, mqq, mpq = M[p][p], M[q][q], M[p][q]
            M[p][p] = c * c * mpp - 2.0 * s * c * mpq + s * s * mqq
            M[q][q] = s * s * mpp + 2.0 * s * c * mpq + c * c * mqq
            M[p][q] = M[q][p] = 0.0
            for i in range(d):
                vip, viq = V[i][p], V[i][q]
                V[i][p] = c * vip - s * viq
                V[i][q] = s * vip + c * viq
        order = sorted(range(d), key=lambda i: M[i][i], reverse=True)
        return [[V[r][c] for c in order] for r in range(d)]

    def _polar_ortho(M: list[list[float]], iters: int = 16) -> list[list[float]]:
        nrm = math.sqrt(sum(v * v for row in M for v in row)) or 1.0
        X = [[v / nrm for v in row] for row in M]
        for _ in range(iters):
            X3 = _mm(X, _mm(_mt(X), X))
            X = [[1.5 * X[i][j] - 0.5 * X3[i][j] for j in range(d)] for i in range(d)]
        return X

    fp_a = [_fp(op) for op in A_list]
    fp_b = [_fp(op) for op in B_list]
    perms = sorted(
        itertools.permutations(range(k_ops)),
        key=lambda p: sum((fp_a[k][f] - fp_b[p[k]][f]) ** 2 for k in range(k_ops) for f in range(len(fp_a[k]))),
    )

    best_total = float("inf")
    best_op = float("inf")
    best_pi: list[int] = list(perms[0])
    best_Q = [[1.0 if i == j else 0.0 for j in range(d)] for i in range(d)]

    def _score(p: tuple[int, ...], Q: list[list[float]]) -> tuple[float, float]:
        Qt = _mt(Q)
        op_loss = 0.0
        for k in range(k_ops):
            Ak, bk = A_list[k]
            Bk, dk = B_list[p[k]]
            op_loss += _frob_sq(_mm(_mm(Q, Ak), Qt), Bk)
            qb = _mv(Q, bk)
            op_loss += sum((qb[i] - dk[i]) ** 2 for i in range(d))
        anc_loss = sum(sum((_mv(Q, x)[i] - y[i]) ** 2 for i in range(d)) for x, y in anc_list)
        return op_loss + 5.0 * anc_loss, op_loss

    u_a = _jacobi_eig(_equiv_sym(A_list))
    u_a_t = _mt(u_a)

    for p in perms[: min(6, len(perms))]:
        ord_b = [B_list[idx] for idx in p]
        u_b = _jacobi_eig(_equiv_sym(ord_b))
        for mask in range(1 << d):
            ub_d = [[(-u_b[r][c] if ((mask >> c) & 1) else u_b[r][c]) for c in range(d)] for r in range(d)]
            Q = _mm(ub_d, u_a_t)
            tot, opl = _score(p, Q)
            if tot < best_total:
                best_total, best_op, best_pi, best_Q = tot, opl, list(p), Q

        if anc_list:
            pairs = list(anc_list)
            for x, y in anc_list:
                for k in range(k_ops):
                    x1 = [_mv(A_list[k][0], x)[i] + A_list[k][1][i] for i in range(d)]
                    y1 = [_mv(ord_b[k][0], y)[i] + ord_b[k][1][i] for i in range(d)]
                    pairs.append((x1, y1))
                    for j in range(k_ops):
                        x2 = [_mv(A_list[j][0], x1)[i] + A_list[j][1][i] for i in range(d)]
                        y2 = [_mv(ord_b[j][0], y1)[i] + ord_b[j][1][i] for i in range(d)]
                        pairs.append((x2, y2))
            M = [[sum(y[i] * x[j] for x, y in pairs) for j in range(d)] for i in range(d)]
            Q_proc = _polar_ortho(M)
            tot, opl = _score(p, Q_proc)
            if tot < best_total:
                best_total, best_op, best_pi, best_Q = tot, opl, list(p), Q_proc

    return {
        "aligned": best_op < 1e-1,
        "pi": best_pi,
        "Q": best_Q,
        "op_conjugacy_loss": round(best_op, 6),
        "total_loss": round(best_total, 6),
    }


# ==============================================================================
# Gen C-V5 Curator v2: Zero-Leakage Custody, Non-Degenerate Counterfactuals,
# and Online Hypothesis-Eliminating Adaptive Epistemic Selection (Theorem 38)
# ==============================================================================

class CanonicalSplitCustody:
    """Fail-closed split custody & exposure ledger (fixes X8's split-leaky training generator).

    Assigns every canonical problem key deterministically to 'train', 'dev', 'confirm', or 'transfer'
    via SHA-256 without ever exposing held-out answers, rejects non-'train' training emissions, and
    maintains a cryptographic exposure audit digest.
    """

    def __init__(
        self,
        *,
        salt: str = "anra-hexcore-v5-custody",
        train_ratio: float = 0.70,
        dev_ratio: float = 0.15,
        confirm_ratio: float = 0.15,
        transfer_min_depth: int = 4,
    ) -> None:
        if abs((train_ratio + dev_ratio + confirm_ratio) - 1.0) > 1e-6:
            raise ValueError("train_ratio + dev_ratio + confirm_ratio must equal 1.0")
        self.salt = str(salt)
        self.train_ratio = float(train_ratio)
        self.dev_ratio = float(dev_ratio)
        self.confirm_ratio = float(confirm_ratio)
        self.transfer_min_depth = int(transfer_min_depth)
        self._exposed_train_keys: list[str] = []
        self._exposed_set: set[str] = set()
        self.rejected_leaks: int = 0

    def assign_bucket(self, canonical_key: str, *, depth: int = 1) -> str:
        import hashlib

        if int(depth) >= self.transfer_min_depth:
            return "transfer"
        digest = hashlib.sha256(f"{self.salt}|{canonical_key}".encode("utf-8")).digest()
        val = int.from_bytes(digest[:8], "big") / float(1 << 64)
        if val < self.train_ratio:
            return "train"
        if val < self.train_ratio + self.dev_ratio:
            return "dev"
        return "confirm"

    def admit_train_example(self, canonical_key: str, *, depth: int = 1) -> bool:
        bucket = self.assign_bucket(canonical_key, depth=depth)
        if bucket != "train":
            self.rejected_leaks += 1
            return False
        if canonical_key not in self._exposed_set:
            self._exposed_set.add(canonical_key)
        self._exposed_train_keys.append(canonical_key)
        return True

    def verify_disjoint(self, eval_keys_by_split: dict[str, Sequence[str]]) -> dict[str, Any]:
        overlaps: dict[str, int] = {}
        for split_name, keys in eval_keys_by_split.items():
            if split_name == "train":
                continue
            ov = len(self._exposed_set.intersection(keys))
            overlaps[split_name] = ov
        return {
            "disjoint": all(v == 0 for v in overlaps.values()),
            "overlaps": overlaps,
            "unique_train_exposed": len(self._exposed_set),
            "total_train_emissions": len(self._exposed_train_keys),
            "rejected_leaks": self.rejected_leaks,
        }

    def exposure_digest(self) -> str:
        import hashlib

        h = hashlib.sha256()
        for k in self._exposed_train_keys:
            h.update(k.encode("utf-8"))
            h.update(b"\n")
        return h.hexdigest()


class AdaptiveEpistemicCurator:
    """Gen C-V5 Reconstructed Curator (Theorem 38 / CE-41 cure, ZERO access to held-out answers).

    Fixes all three X8 Curator weaknesses:
      1. Enforces fail-closed `CanonicalSplitCustody` on EVERY emitted training example.
      2. Eliminates degenerate counterfactual pairs (CE-41: verifies `y_a != y_b` strictly before emission!).
      3. Connects exact algebra/hypothesis uncertainty directly to per-example selection:
         maintains an explicit posterior/version-space over candidate operator hypotheses and selects
         minimal distinguishing examples maximizing Expected Information Gain (EIG) + coverage +
         online learning progress without ever inspecting held-out evaluation splits!
    """

    def __init__(
        self,
        alphabet: Sequence[str],
        hypothesis_bank: Sequence[dict[str, Sequence[int]]],
        *,
        custody: CanonicalSplitCustody | None = None,
        seed: int = 1337,
    ) -> None:
        if not hypothesis_bank:
            raise ValueError("hypothesis_bank must contain at least one candidate hypothesis")
        self.alphabet = tuple(str(a) for a in alphabet)
        self.hypotheses: list[dict[str, tuple[int, ...]]] = [
            {str(k): tuple(int(v) for v in mp) for k, mp in hyp.items()} for hyp in hypothesis_bank
        ]
        self.n_states = len(next(iter(self.hypotheses[0].values())))
        self.posterior: list[float] = [1.0 / len(self.hypotheses)] * len(self.hypotheses)
        self.custody = custody if custody is not None else CanonicalSplitCustody()
        self.rng = random.Random(seed)
        self.seen_words: list[tuple[str, ...]] = []
        self.family_loss_ema: dict[str, float] = {}
        self.family_prev_ema: dict[str, float] = {}

    @staticmethod
    def eval_hypothesis(hyp: dict[str, tuple[int, ...]], start: int, word: Sequence[str]) -> int:
        cur = int(start)
        for sym in word:
            cur = hyp[sym][cur]
        return cur

    def candidate_eig_bits(self, start: int, word: Sequence[str]) -> float:
        """Exact Expected Information Gain I(H; Y_{start, word}) in bits over current posterior."""
        import math

        buckets: dict[int, float] = {}
        for p, hyp in zip(self.posterior, self.hypotheses):
            if p <= 1e-15:
                continue
            y = self.eval_hypothesis(hyp, start, word)
            buckets[y] = buckets.get(y, 0.0) + p
        return -sum(pb * math.log2(pb) for pb in buckets.values() if pb > 1e-15)

    def observe_outcome(
        self,
        start: int,
        word: Sequence[str],
        observed_final: int,
        *,
        noise_eps: float = 0.02,
        family: str | None = None,
        model_loss: float | None = None,
    ) -> dict[str, Any]:
        """Bayesian posterior update from training observation ONLY (never uses held-out eval!)."""
        import math

        unnorm: list[float] = []
        consistent = 0
        for p, hyp in zip(self.posterior, self.hypotheses):
            pred = self.eval_hypothesis(hyp, start, word)
            like = (1.0 - noise_eps) if pred == int(observed_final) else (noise_eps / max(1, self.n_states - 1))
            if pred == int(observed_final):
                consistent += 1
            unnorm.append(p * like)
        total = sum(unnorm)
        if total > 0.0:
            self.posterior = [u / total for u in unnorm]
        self.seen_words.append(tuple(word))
        if family is not None and model_loss is not None:
            prev = self.family_loss_ema.get(family, float(model_loss))
            self.family_prev_ema[family] = prev
            self.family_loss_ema[family] = 0.8 * prev + 0.2 * float(model_loss)
        ent = -sum(p * math.log2(p) for p in self.posterior if p > 1e-15)
        return {"posterior_entropy_bits": round(ent, 6), "consistent_hypotheses": consistent}

    def learning_progress(self, family: str) -> float:
        if family not in self.family_loss_ema:
            return 0.5
        return max(0.0, self.family_prev_ema.get(family, self.family_loss_ema[family]) - self.family_loss_ema[family])

    def select_next_train_examples(
        self,
        candidate_pool: Sequence[tuple[int, tuple[str, ...]]],
        *,
        k: int = 4,
        cost_per_step: float = 0.25,
    ) -> list[dict[str, Any]]:
        """Select top-k strictly train-admitted examples maximizing EIG / cost + SNF novelty."""
        scored: list[tuple[float, float, int, tuple[str, ...], str]] = []
        seen_set = set(self.seen_words)
        for start, word in candidate_pool:
            canon = f"comp|{int(start)}|{'-'.join(word)}"
            if self.custody.assign_bucket(canon, depth=len(word)) != "train":
                continue
            eig = self.candidate_eig_bits(start, word)
            cost = 1.0 + cost_per_step * max(0, len(word) - 1)
            novelty_bonus = 0.15 if tuple(word) not in seen_set else 0.0
            score = (eig / cost) + novelty_bonus
            scored.append((score, eig, int(start), tuple(word), canon))

        scored.sort(key=lambda t: (-t[0], len(t[3]), t[4]))
        selected: list[dict[str, Any]] = []
        used_keys: set[str] = set()
        for score, eig, start, word, canon in scored:
            if canon in used_keys:
                continue
            if not self.custody.admit_train_example(canon, depth=len(word)):
                continue
            used_keys.add(canon)
            selected.append(
                {
                    "canonical_key": canon,
                    "start": start,
                    "word": list(word),
                    "depth": len(word),
                    "eig_bits": round(eig, 6),
                    "score": round(score, 6),
                }
            )
            if len(selected) >= k:
                break
        return selected

    def generate_non_degenerate_counterfactual_pair(
        self,
        true_ops: dict[str, Sequence[int]],
        *,
        depth: int = 2,
        max_attempts: int = 128,
    ) -> list[dict[str, Any]] | None:
        """Emit a strictly train-custody-admitted counterfactual pair with GUARANTEED y_a != y_b (CE-41 cure)."""
        ops = {str(k): tuple(int(v) for v in mp) for k, mp in true_ops.items()}
        alpha = list(ops.keys())
        n = len(ops[alpha[0]])
        for _ in range(max_attempts):
            start = self.rng.randrange(n)
            prefix = tuple(self.rng.choice(alpha) for _ in range(max(0, int(depth) - 1)))
            op_a, op_b = self.rng.sample(alpha, 2)
            w_a = (*prefix, op_a)
            w_b = (*prefix, op_b)
            c_a = f"comp|{start}|{'-'.join(w_a)}"
            c_b = f"comp|{start}|{'-'.join(w_b)}"
            if (
                self.custody.assign_bucket(c_a, depth=len(w_a)) != "train"
                or self.custody.assign_bucket(c_b, depth=len(w_b)) != "train"
            ):
                continue
            y_a = self.eval_hypothesis(ops, start, w_a)
            y_b = self.eval_hypothesis(ops, start, w_b)
            if y_a == y_b:
                # Reject CE-41 degenerate pair with identical terminal answer!
                continue
            self.custody.admit_train_example(c_a, depth=len(w_a))
            self.custody.admit_train_example(c_b, depth=len(w_b))
            return [
                {"canonical_key": c_a, "start": start, "word": list(w_a), "target": y_a},
                {"canonical_key": c_b, "start": start, "word": list(w_b), "target": y_b},
            ]
        return None




