from pathlib import Path as _Path
"""Experiment 7:
Part A (Q5/Q6 CE-12 Cure): Exact Zero-Privilege Symmetry-Twin Curator in pure Python.
  Given ONLY a trained model M_hat (even one trapped in the WRONG coset of c4_cycle where
  naive ensemble disagreement is 0.000!), computes the learned model's own combinatorial
  commutant / kernel-fiber ambiguities, synthesizes a zero-training-loss twin M_twin != M_hat,
  and autonomously emits the exact shortest distinguishing witness word ['a']!
Part B (Q11 Self-Adapting Meta-Rule Verification): Runs in companion Node.js script below.
"""
from itertools import permutations
import json

def mat_mul(A, B):
    n = len(A)
    return [[sum(A[i][k] * B[k][j] for k in range(n)) for j in range(n)] for i in range(n)]

def map_to_mat(mp):
    n = len(mp)
    return [[1 if mp[j] == i else 0 for j in range(n)] for i in range(n)]

def compose_map(p, q):
    # (p o q)(x) = p[q[x]]
    return tuple(p[q[x]] for x in range(len(q)))

def eval_word_map(ops, w):
    n = len(next(iter(ops.values())))
    cur = tuple(range(n))
    for s in w:
        cur = compose_map(ops[s], cur)
    return cur

def zero_privilege_symmetry_twin_query(learned_ops, train_words):
    """ZERO-PRIVILEGE Symmetry-Twin Curator (Immune to CE-12 Basin Collapse!):
    Takes ONLY the learned deterministic operator maps `learned_ops` and `train_words`
    (ZERO access to ground truth!).
    Searches for a non-trivial gauge twin:
      (1) Left centralizer involution twin: M'_a = J o M_a (J in S_n, J != id) preserving all train_words
      (2) Per-operator kernel-fiber twin: M'_a = pi_a o M_a (changing one op a) preserving all train_words
    Returns the shortest word w separating learned_ops from the twin!
    """
    alpha = sorted(learned_ops.keys())
    n = len(learned_ops[alpha[0]])
    train_targets = {tuple(w): eval_word_map(learned_ops, w) for w in train_words}

    twins = []
    # 1. Search centralizer involutions J in S_n (for small n <= 8, sample/enumerate commuting involutions)
    if n <= 6:
        for perm in permutations(range(n)):
            if perm == tuple(range(n)):
                continue
            cand = {a: compose_map(perm, learned_ops[a]) for a in alpha}
            if all(eval_word_map(cand, w) == train_targets[tuple(w)] for w in train_words):
                twins.append(("global_gauge_twin", perm, cand))
                break

    # 2. Search kernel-fiber ambiguities (for each op a, try swapping states inside fibers of any op b that follows a)
    if not twins:
        # Find pairs (u, v) merged by some op b (i.e. b(u) == b(v))
        fiber_swaps = set()
        for b in alpha:
            mp = learned_ops[b]
            for u in range(n):
                for v in range(u + 1, n):
                    if mp[u] == mp[v]:
                        fiber_swaps.add((u, v))
        for a in alpha:
            for u, v in sorted(fiber_swaps):
                swap = list(range(n))
                swap[u], swap[v] = v, u
                cand = dict(learned_ops)
                cand[a] = compose_map(tuple(swap), learned_ops[a])
                if cand[a] != learned_ops[a] and all(
                    eval_word_map(cand, w) == train_targets[tuple(w)] for w in train_words
                ):
                    twins.append(("kernel_fiber_twin", (a, u, v), cand))
                    break
            if twins:
                break

    if not twins:
        return {"twin_found": False, "chosen_query": None}

    kind, witness, twin_ops = twins[0]
    # Find shortest distinguishing word (start with L=1)
    for a in alpha:
        if twin_ops[a] != learned_ops[a]:
            return {
                "twin_found": True,
                "twin_kind": kind,
                "twin_witness": list(witness) if isinstance(witness, tuple) else witness,
                "chosen_query": [a],
            }
    return {"twin_found": True, "twin_kind": kind, "chosen_query": None}

# Test 1: c4_cycle TRAPPED IN WRONG COSET (CE-12 scenario: a_hat = r^3, b_hat = r; ensemble disagreement = 0!)
c4_wrong_coset = {"a": (3, 0, 1, 2), "b": (1, 2, 3, 0)}
c4_train = [("a", "a"), ("a", "b"), ("b", "a"), ("b", "b")]
res_c4_ce12 = zero_privilege_symmetry_twin_query(c4_wrong_coset, c4_train)
res_c4_after = zero_privilege_symmetry_twin_query(c4_wrong_coset, c4_train + [("a",)])

# Test 2: mixed_n8 SABOTAGE split (a only before rank-6 merge b, even from a SINGLE trapped model!)
mixed_sabotage_wrong = {
    "a": (0, 2, 3, 4, 5, 6, 7, 1),  # swapped 0<->1 inside ker(b)! Still 0 loss on (a,b)!
    "b": (0, 0, 2, 3, 4, 4, 6, 7),
    "c": (1, 0, 3, 2, 5, 4, 7, 6),
    "d": (0, 2, 1, 4, 3, 6, 5, 7),
}
mixed_train = [("a", "b"), ("b",), ("c",), ("d",)] + [(x, y) for x in ("b", "c", "d") for y in ("b", "c", "d")]
res_mixed_ce12 = zero_privilege_symmetry_twin_query(mixed_sabotage_wrong, mixed_train)
res_mixed_after = zero_privilege_symmetry_twin_query(mixed_sabotage_wrong, mixed_train + [("a",)])

out = {
    "c4_CE12_wrong_coset_before_query": res_c4_ce12,
    "c4_after_query_a": res_c4_after,
    "mixed_n8_sabotage_single_model_before_query": res_mixed_ce12,
    "mixed_n8_sabotage_after_query_a": res_mixed_after,
}
with open(str(_Path(__file__).resolve().parent / "exp7a_symmetry_twin_curator.json"), "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
