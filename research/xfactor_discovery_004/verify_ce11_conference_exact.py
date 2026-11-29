from pathlib import Path as _Path
"""Exact algebraic proof & verification of Counterexample CE-11:
Projective Quantum Coherence Gauge Escape on S_4 via the 4x4 Skew-Conference Matrix C_4.
Verifies across ALL 24 elements of S_4 and ALL 24x24 = 576 length-2 compositions!
"""
from itertools import permutations, product
import json

# M = sqrt(3) * C_4  (orthogonal skew-symmetric conference matrix: M^T M = 3 I_4, M^2 = -3 I_4)
M = [
    [0,  1,  1,  1],
    [-1, 0,  1, -1],
    [-1, -1, 0,  1],
    [-1, 1, -1,  0],
]

def matmul(A, B):
    n = len(A)
    return [[sum(A[i][k] * B[k][j] for k in range(n)) for j in range(n)] for i in range(n)]

def transpose(A):
    n = len(A)
    return [[A[j][i] for j in range(n)] for i in range(n)]

def perm_mat(mp):
    n = len(mp)
    return [[1 if mp[j] == i else 0 for j in range(n)] for i in range(n)]

def diag_mat(s):
    n = len(s)
    return [[s[i] if i == j else 0 for j in range(n)] for i in range(n)]

all_signs = list(product([1, -1], repeat=4))
s4_elems = list(permutations(range(4)))

# 1. Verify for EVERY sigma in S_4, there exists D_sigma in {+-1}^4 and eps in {+-1}
#    such that P_sigma^T M P_sigma = eps * D_sigma M D_sigma  <=>  (P_sigma D_sigma) M = eps * M (P_sigma D_sigma).
lifts = {}
for mp in s4_elems:
    P = perm_mat(mp)
    C = matmul(matmul(transpose(P), M), P)
    found = None
    for eps in (1, -1):
        for d in all_signs:
            cand = [[eps * d[i] * M[i][j] * d[j] for j in range(4)] for i in range(4)]
            if cand == C:
                found = (eps, list(d))
                break
        if found:
            break
    assert found is not None, f"No projective lift for {mp}"
    lifts[mp] = found

# 2. Construct K_sigma = C_4 * P_sigma * D_sigma  (stored scaled by sqrt(3) as K_scaled = M P_sigma D_sigma)
#    Verify:
#      (a) K_sigma^T K_sigma = I_4 (exact rank-1 unitary CPTP channel!)
#      (b) For ALL 576 pairs (a, b) in S_4 x S_4 and ALL x in {0,1,2,3}:
#            E_b(E_a(e_x e_x^T)) == e_{b(a(x))} e_{b(a(x))}^T   EXACTLY (0 error!)
#      (c) For ALL 24 sigma in S_4 and ALL x in {0,1,2,3}:
#            diag(E_sigma(e_x e_x^T))[sigma(x)] == 0  (and 1/3 on all other 3 states -> L1=L3=0.000!)
K_scaled = {}
for mp in s4_elems:
    eps, d = lifts[mp]
    K = matmul(matmul(M, perm_mat(mp)), diag_mat(d))
    # Verify orthogonality K^T K = 3 I_4
    KtK = matmul(transpose(K), K)
    assert KtK == [[3 if i == j else 0 for j in range(4)] for i in range(4)]
    K_scaled[mp] = K

l2_exact_pairs = 0
for a in s4_elems:
    for b in s4_elems:
        KbKa = matmul(K_scaled[b], K_scaled[a])  # scaled by 3
        for x in range(4):
            y = b[a[x]]
            for i in range(4):
                v = KbKa[i][x]
                if i == y:
                    assert abs(v) == 3
                else:
                    assert v == 0
        l2_exact_pairs += 1

l1_zero_true_prob = True
for a in s4_elems:
    Ka = K_scaled[a]
    for x in range(4):
        y = a[x]
        # diag(E_a(e_x e_x^T))_i = (Ka[i][x])^2 / 3
        for i in range(4):
            sq = Ka[i][x] ** 2
            if i == y and sq != 0:
                l1_zero_true_prob = False
            if i != y and sq != 1:
                l1_zero_true_prob = False

# Record generator lifts explicitly for s4_natural = {a:(1,2,3,0), b:(1,0,2,3), c:(0,2,1,3)}
gens = {"a": (1, 2, 3, 0), "b": (1, 0, 2, 3), "c": (0, 2, 1, 3)}
out = {
    "conference_matrix_sqrt3_C4": M,
    "s4_total_elements_lifted": len(lifts),
    "s4_all_576_L2_pairs_exact_zero_loss": l2_exact_pairs == 576,
    "s4_all_L1_true_state_prob_exact_zero": l1_zero_true_prob,
    "s4_natural_generator_lifts": {k: {"perm": list(v), "eps": lifts[v][0], "D_sigma": lifts[v][1]} for k, v in gens.items()},
}
with open(str(_Path(__file__).resolve().parent / "ce11_conference_exact.json"), "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
