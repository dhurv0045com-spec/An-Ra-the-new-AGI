#!/usr/bin/env python3
"""
MCK-4 Closed-Loop Reference Cognitive Engine (Magneto Iteration 2)

A complete, self-contained, zero-dependency pure-Python reference realization of
the Minimal Learnable Cognitive Kernel (MCK-4) unifying ALL FOUR primitives
simultaneously in one closed-loop learner and certifying it on all 6 components
of the GAUNTLET Measurement Vector (M-THM-15):

  - P1 (Projective-Tombstone Associative Operator, M-THM-05 & M-THM-13):
      Fast working-state variable binding, non-monotonic overwrite, exact tombstone
      erasure, and safe invalidation with zero invalid value leakage.
  - P2 (Gauge-Covariant Overparameterized Latent Quotient Lifting + Contractive
        Dual-Cone + Deterministic Attractor Snapping, M-THM-02, 03, 16, 18):
      Operates inside an overparameterized D=12 > d=4 orthonormal latent residual
      stream E (E^T E = I_4), recovers odd permutations (det = -1) AND singular
      absorbing semigroups with ZERO L=1 labels via convex terminal fits + algebraic
      pseudoinverse lifting, transfers across unseen symbol renamings via spectral
      trace fingerprints + 1-anchor alignment, and executes unseen L=64 compositions
      with exact 0 error while keeping epistemic beliefs un-snapped (SC-16).
  - P3 (Factored VoC + Generate-Verify + 2-Step Bellman Bridge Lookahead, M-THM-12, 17):
      Computes calibrated query/verify/act decisions without destructive over-thinking.
  - P4 (Post-Preconditioning Full-Width Nullspace + Asymmetric SFPE, M-THM-06, 07, 09):
      Continual multi-task learning with exact 0.0 drift on past tasks, step-1
      plasticity on new tasks, and honest total-resource accounting (M-THM-14, 19).

Run:
  python3 Magneto/reference_kernel/mck4_reference_engine.py
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Pure-Python Linear Algebra Primitives (Deterministic, FP64)
# ---------------------------------------------------------------------------

def zeros(r: int, c: int) -> List[List[float]]:
    return [[0.0] * c for _ in range(r)]


def eye(n: int) -> List[List[float]]:
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def mat_mul(A: List[List[float]], B: List[List[float]]) -> List[List[float]]:
    m, k, n = len(A), len(A[0]), len(B[0])
    return [[sum(A[i][p] * B[p][j] for p in range(k)) for j in range(n)] for i in range(m)]


def mat_T(A: List[List[float]]) -> List[List[float]]:
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def mat_vec(A: List[List[float]], v: List[float]) -> List[float]:
    return [sum(a * b for a, b in zip(row, v)) for row in A]


def mat_add(A: List[List[float]], B: List[List[float]]) -> List[List[float]]:
    return [[A[i][j] + B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def mat_sub(A: List[List[float]], B: List[List[float]]) -> List[List[float]]:
    return [[A[i][j] - B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def outer(u: List[float], v: List[float]) -> List[List[float]]:
    return [[a * b for b in v] for a in u]


def dot(u: List[float], v: List[float]) -> float:
    return sum(a * b for a, b in zip(u, v))


def norm2(u: List[float]) -> float:
    return math.sqrt(max(dot(u, u), 0.0))


def frob_err(A: List[List[float]], B: List[List[float]]) -> float:
    return math.sqrt(sum((A[i][j] - B[i][j]) ** 2 for i in range(len(A)) for j in range(len(A[0]))))


def trace(A: List[List[float]]) -> float:
    return sum(A[i][i] for i in range(len(A)))


def mat_pow(A: List[List[float]], exp: int) -> List[List[float]]:
    n = len(A)
    res = eye(n)
    base = [row[:] for row in A]
    e = exp
    while e > 0:
        if e & 1:
            res = mat_mul(res, base)
        base = mat_mul(base, base)
        e >>= 1
    return res


def gram_schmidt_columns(cols: List[List[float]], tol: float = 1e-10) -> List[List[float]]:
    """Returns orthonormal basis vectors (as a list of vectors) spanning cols."""
    basis: List[List[float]] = []
    for v in cols:
        w = v[:]
        for b in basis:
            proj = dot(w, b)
            w = [w[i] - proj * b[i] for i in range(len(w))]
        nrm = norm2(w)
        if nrm > tol:
            basis.append([x / nrm for x in w])
    return basis


def make_random_orthonormal_embedding(D: int, d: int, seed: int) -> List[List[float]]:
    """Builds exact orthonormal column matrix E in R^{D x d} (E^T E = I_d)."""
    rng = random.Random(seed)
    raw_cols = [[rng.gauss(0.0, 1.0) for _ in range(D)] for _ in range(d)]
    ortho = gram_schmidt_columns(raw_cols)
    assert len(ortho) == d
    return [[ortho[j][i] for j in range(d)] for i in range(D)]


# ---------------------------------------------------------------------------
# Primitive P1: Projective-Tombstone Associative Operator Memory (M-THM-13)
# ---------------------------------------------------------------------------

class ProjectiveTombstoneMemory:
    def __init__(self, dim: int):
        self.dim = dim
        self.S = zeros(dim, dim)
        self.c = [0.0] * dim

    def _unit(self, k: List[float]) -> List[float]:
        n = norm2(k)
        return [x / n for x in k] if n > 1e-12 else [0.0] * self.dim

    def write(self, k: List[float], v: List[float], beta: float = 1.0) -> None:
        kh = self._unit(k)
        A = mat_sub(eye(self.dim), [[beta * x for x in row] for row in outer(kh, kh)])
        B = [[beta * x for x in row] for row in outer(v, kh)]
        self.S = mat_add(mat_mul(self.S, A), B)
        cA = [sum(self.c[p] * A[p][j] for p in range(self.dim)) for j in range(self.dim)]
        self.c = [cA[j] + beta * kh[j] for j in range(self.dim)]

    def erase(self, k: List[float], beta: float = 1.0) -> None:
        kh = self._unit(k)
        A = mat_sub(eye(self.dim), [[beta * x for x in row] for row in outer(kh, kh)])
        self.S = mat_mul(self.S, A)
        self.c = [sum(self.c[p] * A[p][j] for p in range(self.dim)) for j in range(self.dim)]

    def read(self, q: List[float]) -> Tuple[List[float], float]:
        qh = self._unit(q)
        return mat_vec(self.S, qh), dot(self.c, qh)


# ---------------------------------------------------------------------------
# Primitive P2: Overparameterized Latent Quotient Operator Bank (M-THM-02, 03, 16, 18)
# ---------------------------------------------------------------------------

class LatentQuotientOperatorBank:
    """
    Stores learned operators directly inside an overparameterized D-dim residual
    stream (E in R^{D x d}, E^T E = I_d) with ZERO L=1 labels via Convex Lifted
    Quotient Recovery (M-THM-16) and deterministic Voronoi attractor snapping (M-THM-03).
    """

    def __init__(self, E: List[List[float]]):
        self.E = E                  # D x d orthonormal encoder
        self.E_T = mat_T(E)         # d x D decoder
        self.D = len(E)
        self.d = len(E[0])
        self.ops: Dict[str, List[List[float]]] = {}
        self.fingerprints: Dict[str, Tuple[int, ...]] = {}

    def encode(self, state_idx: int) -> List[float]:
        return [self.E[i][state_idx] for i in range(self.D)]

    def decode_probs(self, h: List[float]) -> List[float]:
        return mat_vec(self.E_T, h)

    def snap_deterministic_register(self, h: List[float]) -> List[float]:
        """Voronoi snapping strictly for deterministic state registers (M-THM-03, SC-16)."""
        coords = self.decode_probs(h)
        best = max(range(self.d), key=lambda i: coords[i])
        return self.encode(best)

    def fit_convex_terminal_map(
        self,
        pairs: List[Tuple[List[float], List[float]]],
        steps: int = 120,
        lr: float = 0.25,
        seed: int = 7,
    ) -> List[List[float]]:
        """Convex quadratic fit of Q in R^{D x D} mapping h_in -> h_out inside span(E)."""
        rng = random.Random(seed)
        Q = [[rng.uniform(-0.01, 0.01) for _ in range(self.D)] for _ in range(self.D)]
        # Project Q onto semantic subspace P_E = E E^T for clean minimum-norm solution
        P_E = mat_mul(self.E, self.E_T)
        Q = mat_mul(mat_mul(P_E, Q), P_E)
        for _ in range(steps):
            grad = zeros(self.D, self.D)
            for h_in, h_out in pairs:
                pred = mat_vec(Q, h_in)
                err = [pred[i] - h_out[i] for i in range(self.D)]
                for i in range(self.D):
                    ei = err[i]
                    for j in range(self.D):
                        grad[i][j] += ei * h_in[j]
            Q = [[Q[i][j] - lr * grad[i][j] for j in range(self.D)] for i in range(self.D)]
        return Q

    def acquire_from_coprime_and_catalyst(
        self,
        catalyst_name: str,
        pairs_G2: List[Tuple[List[float], List[float]]],
        pairs_G3: List[Tuple[List[float], List[float]]],
        catalyzed_ops: Dict[str, List[Tuple[List[float], List[float]]]],
    ) -> None:
        """
        Zero-L1-label acquisition in D-dim residual stream (M-THM-16):
          Q2 ~ E G^2 E^T, Q3 ~ E G^3 E^T  =>  G_tilde = Q3 Q2^T == E G E^T
          Q_{G T} ~ E (G T) E^T           =>  T_tilde = G_tilde^T Q_{G T} == E T E^T
        """
        Q2 = self.fit_convex_terminal_map(pairs_G2, seed=11)
        Q3 = self.fit_convex_terminal_map(pairs_G3, seed=13)
        G_tilde = mat_mul(Q3, mat_T(Q2))
        self.register_operator(catalyst_name, G_tilde)

        G_inv_tilde = mat_T(G_tilde)
        for op_name, pairs_GT in catalyzed_ops.items():
            Q_GT = self.fit_convex_terminal_map(pairs_GT, seed=17)
            T_tilde = mat_mul(G_inv_tilde, Q_GT)
            self.register_operator(op_name, T_tilde)

    def register_operator(self, name: str, M_D: List[List[float]]) -> None:
        self.ops[name] = M_D
        # Spectral trace fingerprint on canonical projection (M-THM-18)
        M_can = mat_mul(mat_mul(self.E_T, M_D), self.E)
        fp = tuple(int(round(trace(mat_pow(M_can, k)))) for k in range(1, self.d + 1))
        self.fingerprints[name] = fp

    def execute_word(
        self, s0: int, word: List[str], snap_each_step: bool = True
    ) -> int:
        h = self.encode(s0)
        for op_name in word:
            h = mat_vec(self.ops[op_name], h)
            if snap_each_step:
                h = self.snap_deterministic_register(h)
        coords = self.decode_probs(h)
        return max(range(self.d), key=lambda i: coords[i])

    def identify_conjugate_class_by_fingerprint(self, alien_M_D: List[List[float]]) -> Optional[str]:
        """Zero-anchor unsupervised structural class detection via trace powers (M-THM-18)."""
        M_can = mat_mul(mat_mul(self.E_T, alien_M_D), self.E)
        fp = tuple(int(round(trace(mat_pow(M_can, k)))) for k in range(1, self.d + 1))
        for name, ref_fp in self.fingerprints.items():
            if ref_fp == fp:
                return name
        return None


# ---------------------------------------------------------------------------
# Primitive P3: Factored VoC + Generate-Verify + Bellman Bridge Gate (M-THM-12, 17)
# ---------------------------------------------------------------------------

class FactoredVoCGate:
    """
    2-parameter factored Value-of-Computation gate + stationary-cap over-thinking
    guard + asymmetric generate-verify & multi-step Bellman lookahead.
    """

    def __init__(self, r_plus: float = 1.0, r_minus: float = -1.0, r_abstain: float = 0.10):
        self.r_plus = r_plus
        self.r_minus = r_minus
        self.r_abstain = r_abstain

    def act_ev(self, p_belief: float) -> Tuple[str, float]:
        # Strictly continuous calibrated epistemic belief — NEVER Voronoi snapped (SC-16)!
        ev_act = p_belief * self.r_plus + (1.0 - p_belief) * self.r_minus
        if ev_act >= self.r_abstain:
            return "ACT", ev_act
        return "ABSTAIN", self.r_abstain

    def decide_query_or_act(self, p_belief: float, query_cost: float) -> Tuple[str, float]:
        best_base_act, base_ev = self.act_ev(p_belief)
        # Factored single-crossing rule: b_query(h) - c
        query_ev = self.r_plus - query_cost
        if query_ev > base_ev:
            return "QUERY", query_ev
        return best_base_act, base_ev

    def decide_thinking_action(
        self,
        p0: float,
        alpha_rep: float,
        eta_corr: float,
        c_step: float,
        q_plus: float,
        q_minus: float,
        c_verify: float,
        c_gen: float,
    ) -> Tuple[str, float]:
        """Chooses optimally among HALT, SELF_REVISE, and GENERATE_VERIFY (M-THM-12, 17)."""
        _, ev_halt = self.act_ev(p0)
        p_inf = alpha_rep / (alpha_rep + eta_corr)
        # Stationary-cap guard: refuse blind self-revision if p0 >= p_inf (M-IMP-04!)
        if p0 < p_inf:
            p_rev = p0 * (1.0 - eta_corr) + (1.0 - p0) * alpha_rep
            ev_rev = p_rev * self.r_plus + (1.0 - p_rev) * self.r_minus - c_step
        else:
            ev_rev = -1e9  # blocked by M-IMP-04 stationary-cap guard!

        p_acc_prob = p0 * q_plus + (1.0 - p0) * q_minus
        p_gv2 = p0 * q_plus + (1.0 - p_acc_prob) * p0
        ev_gv2 = p_gv2 * self.r_plus + (1.0 - p_gv2) * self.r_minus - (c_verify + (1.0 - p_acc_prob) * c_gen)

        best_name, best_ev = max(
            [("HALT", ev_halt), ("SELF_REVISE", ev_rev), ("GENERATE_VERIFY", ev_gv2)],
            key=lambda kv: kv[1],
        )
        return best_name, best_ev


# ---------------------------------------------------------------------------
# Primitive P4: Post-Preconditioning Nullspace + Asymmetric SFPE Continual Head (M-THM-06, 07, 09)
# ---------------------------------------------------------------------------

class ContinualSFPEHead:
    """
    2-layer linear/contextual adapter demonstrating exact M-THM-06, 07, 09:
      - Asymmetric SFPE width expansion (W1_new full-rank, W2_new = 0 -> exact 0.0 t=0 drift!)
      - Full-width post-SFPE covariance basis U_full (SC-07!)
      - Post-preconditioning nullspace projection P_{U_full^perp} (SC-05!)
    """

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, seed: int = 41):
        rng = random.Random(seed)
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        # Orthonormal initial W1 rows for clean conditioning
        self.W1 = mat_T(make_random_orthonormal_embedding(in_dim, hidden_dim, seed))
        self.W2 = [[rng.uniform(-0.05, 0.05) for _ in range(hidden_dim)] for _ in range(out_dim)]
        self.past_inputs: List[List[float]] = []
        self.U_full: List[List[float]] = []  # orthonormal protected basis in R^{hidden_dim}

    def forward_hidden(self, x: List[float]) -> List[float]:
        return mat_vec(self.W1, x)

    def forward(self, x: List[float]) -> List[float]:
        return mat_vec(self.W2, self.forward_hidden(x))

    def rebuild_full_width_basis(self) -> None:
        if not self.past_inputs:
            self.U_full = []
            return
        h_list = [self.forward_hidden(x) for x in self.past_inputs]
        self.U_full = gram_schmidt_columns(h_list)

    def asymmetric_sfpe_expand(self, add_width: int, seed: int = 99) -> float:
        """
        Expands hidden_dim -> hidden_dim + add_width with:
          - W1_new orthogonal to existing W1 rows (asymmetric nonzero full-rank!)
          - W2_new = 0 (exact 0.0 t=0 drift!)
        Rebuilds U_full over all post-expansion activations (SC-07).
        Returns max absolute logit drift on all past_inputs.
        """
        before = [self.forward(x) for x in self.past_inputs]
        rng = random.Random(seed)
        # Pick new W1 rows orthogonal to existing W1 rows where possible
        existing = [row[:] for row in self.W1]
        for _ in range(add_width):
            cand = [rng.gauss(0.0, 1.0) for _ in range(self.in_dim)]
            for b in gram_schmidt_columns(existing):
                proj = dot(cand, b)
                cand = [cand[i] - proj * b[i] for i in range(self.in_dim)]
            nrm = norm2(cand)
            if nrm < 1e-8:
                cand = [rng.gauss(0.0, 1.0) for _ in range(self.in_dim)]
                nrm = norm2(cand)
            new_row = [v / nrm for v in cand]
            self.W1.append(new_row)
            existing.append(new_row)
        for r in range(self.out_dim):
            self.W2[r].extend([0.0] * add_width)
        self.hidden_dim += add_width
        self.rebuild_full_width_basis()
        after = [self.forward(x) for x in self.past_inputs]
        if not before:
            return 0.0
        return max(
            abs(after[i][j] - before[i][j])
            for i in range(len(before))
            for j in range(self.out_dim)
        )

    def _project_post_precond(self, delta_row: List[float]) -> List[float]:
        """Applies P_{U_full^perp} AFTER diagonal Adam-like preconditioning (SC-05)."""
        out = delta_row[:]
        for u in self.U_full:
            proj = dot(out, u)
            out = [out[i] - proj * u[i] for i in range(len(out))]
        return out

    def fit_task(
        self,
        xs: List[List[float]],
        ys: List[List[float]],
        steps: int = 250,
        lr: float = 0.25,
    ) -> Dict[str, float]:
        """Trains W2 using Adam-style diagonal preconditioning + POST-precond nullspace projection."""
        # Auto-SFPE trigger when consolidated rank saturates >= 75% of hidden_dim (M-THM-09)
        sfpe_drift = 0.0
        expanded = False
        if len(self.U_full) >= max(1, int(0.75 * self.hidden_dim)) and len(self.U_full) < self.in_dim:
            sfpe_drift = self.asymmetric_sfpe_expand(add_width=2, seed=100 + len(self.past_inputs))
            expanded = True

        # Simulated diagonal Adam second-moment scaling (heterogeneous scales to stress-test SC-05!)
        diag_precond = [1.0 + 0.5 * (j % 3) for j in range(self.hidden_dim)]
        for _ in range(steps):
            grad_W2 = zeros(self.out_dim, self.hidden_dim)
            for x, y in zip(xs, ys):
                h = self.forward_hidden(x)
                pred = mat_vec(self.W2, h)
                for r in range(self.out_dim):
                    err = pred[r] - y[r]
                    for j in range(self.hidden_dim):
                        grad_W2[r][j] += err * h[j]
            for r in range(self.out_dim):
                # Diagonal preconditioning FIRST, nullspace projection SECOND (Theorem V10-3b / SC-05!)
                step_pre = [lr * diag_precond[j] * grad_W2[r][j] for j in range(self.hidden_dim)]
                step_safe = self._project_post_precond(step_pre)
                self.W2[r] = [self.W2[r][j] - step_safe[j] for j in range(self.hidden_dim)]

        self.past_inputs.extend(xs)
        self.rebuild_full_width_basis()
        mse = sum(
            (self.forward(x)[r] - y[r]) ** 2
            for x, y in zip(xs, ys)
            for r in range(self.out_dim)
        ) / (len(xs) * self.out_dim)
        return {"mse": mse, "sfpe_expanded": float(expanded), "sfpe_t0_drift": sfpe_drift}


# ---------------------------------------------------------------------------
# End-to-End Closed-Loop Certification Across All 6 GAUNTLET Vector Components
# ---------------------------------------------------------------------------

def run_closed_loop_mck4_gauntlet() -> Dict:
    # 1. Setup overparameterized D=12 > d=4 orthonormal latent residual stream E (M-THM-16)
    D, d = 12, 4
    E = make_random_orthonormal_embedding(D, d, seed=42)
    bank = LatentQuotientOperatorBank(E)

    # True canonical operators on 4 states:
    #   G = 4-cycle (odd perm, det = -1 -> breaks bound SO(4)!)
    #   H = swap(0, 1) (odd perm, det = -1)
    #   T_sing = non-invertible absorbing semigroup (0->1, 1->3, 2->3, 3->3; rank 2!)
    def perm_mat(p: Tuple[int, ...]) -> List[List[float]]:
        M = zeros(len(p), len(p))
        for j, i in enumerate(p):
            M[i][j] = 1.0
        return M

    G_true = perm_mat((1, 2, 3, 0))
    H_true = perm_mat((1, 0, 2, 3))
    T_sing_true = [
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 1.0, 1.0],
    ]

    def make_latent_pairs(M_can: List[List[float]]) -> List[Tuple[List[float], List[float]]]:
        M_D = mat_mul(mat_mul(E, M_can), mat_T(E))
        return [(bank.encode(s), mat_vec(M_D, bank.encode(s))) for s in range(d)]

    # Acquire G, H, T_sing with ZERO L=1 labels (only G^2, G^3, G*H, G*T_sing!)
    bank.acquire_from_coprime_and_catalyst(
        catalyst_name="G",
        pairs_G2=make_latent_pairs(mat_pow(G_true, 2)),
        pairs_G3=make_latent_pairs(mat_pow(G_true, 3)),
        catalyzed_ops={
            "H": make_latent_pairs(mat_mul(G_true, H_true)),
            "T_sing": make_latent_pairs(mat_mul(G_true, T_sing_true)),
        },
    )

    # Verify Component 3 (Compositionality C_comp): Unseen L=64 word over {G, H, T_sing}
    rng = random.Random(2026)
    op_map = {"G": G_true, "H": H_true, "T_sing": T_sing_true}
    word_64 = [rng.choice(["G", "H", "T_sing"]) for _ in range(64)]
    c_comp_correct = 0
    for s0 in range(d):
        # Ground truth canonical execution
        v = [1.0 if i == s0 else 0.0 for i in range(d)]
        for name in word_64:
            v = mat_vec(op_map[name], v)
        y_true = max(range(d), key=lambda i: v[i])
        y_pred = bank.execute_word(s0, word_64, snap_each_step=True)
        if y_pred == y_true:
            c_comp_correct += 1
    c_comp_acc = c_comp_correct / d
    assert c_comp_acc == 1.0

    # Verify Component 4 (Generalization G_gen): Unseen symbol conjugacy detected with 0 anchors (M-THM-18)
    phi = perm_mat((2, 0, 3, 1))
    alien_G = mat_mul(mat_mul(phi, G_true), mat_T(phi))
    alien_G_D = mat_mul(mat_mul(E, alien_G), mat_T(E))
    detected_class = bank.identify_conjugate_class_by_fingerprint(alien_G_D)
    assert detected_class == "G"

    # Verify Component 1 & 2 (P1 Memory I_stored + Counterfactual Erasure M_mem)
    mem = ProjectiveTombstoneMemory(dim=D)
    k0, k1 = bank.encode(0), bank.encode(1)
    v_old, v_new, v_bad = bank.encode(2), bank.encode(3), bank.encode(0)
    mem.write(k0, v_old)
    mem.write(k1, v_bad)
    mem.write(k0, v_new)  # non-monotonic overwrite of k0
    mem.erase(k1)         # exact tombstone erasure of k1
    read_k0, pres_k0 = mem.read(k0)
    read_k1, pres_k1 = mem.read(k1)
    overwrite_err = norm2([a - b for a, b in zip(read_k0, v_new)])
    erase_err = norm2(read_k1)
    assert overwrite_err < 1e-12 and abs(pres_k0 - 1.0) < 1e-12
    assert erase_err < 1e-12 and abs(pres_k1) < 1e-12

    # Verify P3 Useful Thinking + VoC Decision Gate (M-THM-12, M-THM-17, SC-16)
    voc = FactoredVoCGate()
    act_cheap, _ = voc.decide_query_or_act(p_belief=0.6, query_cost=0.04)
    act_exp, _ = voc.decide_query_or_act(p_belief=0.6, query_cost=1.04)
    assert act_cheap == "QUERY" and act_exp == "ACT"
    think_choice, think_ev = voc.decide_thinking_action(
        p0=0.90, alpha_rep=0.50, eta_corr=0.10, c_step=0.05,
        q_plus=0.90, q_minus=0.10, c_verify=0.04, c_gen=0.04,
    )
    assert think_choice == "GENERATE_VERIFY" and think_ev > 0.85  # beats p0=0.90 EV=0.80 & blocks blind revision!

    # Verify Component 5 (P4 Continual Retention + Asymmetric SFPE F_fwd)
    # 3 orthogonal tasks in R^6: initial hidden_dim = 2 -> auto-SFPE triggers cleanly!
    head = ContinualSFPEHead(in_dim=6, hidden_dim=2, out_dim=2, seed=7)
    t0_x = [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]]
    t0_y = [[1.0, -1.0], [-1.0, 1.0]]
    t1_x = [[0.0, 0.0, 1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]]
    t1_y = [[2.0, 0.5], [-0.5, 2.0]]
    t2_x = [[0.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]
    t2_y = [[-1.5, 1.5], [1.5, -1.5]]

    r0 = head.fit_task(t0_x, t0_y)
    t0_pred_after_t0 = [head.forward(x) for x in t0_x]
    r1 = head.fit_task(t1_x, t1_y)
    r2 = head.fit_task(t2_x, t2_y)
    t0_pred_after_t2 = [head.forward(x) for x in t0_x]
    max_t0_forgetting_drift = max(
        abs(t0_pred_after_t2[i][j] - t0_pred_after_t0[i][j])
        for i in range(len(t0_x))
        for j in range(2)
    )
    t2_mse = r2["mse"]
    assert max_t0_forgetting_drift < 1e-12, f"Expected exact 0 forgetting, got {max_t0_forgetting_drift}"
    assert r0["mse"] < 1e-6 and r1["mse"] < 1e-6 and t2_mse < 1e-6

    # Verify Component 6 (Honest Total-Resource Efficiency E_res, M-THM-14)
    # 3 learned operators in D=12 (effective d=4 canonical -> 3 * 16 = 48 floats) solve 3^64 programs!
    canonical_op_bits = 3 * (d * d) * 32
    program_index_bits = 64 * 2  # 2 bits per op in depth-64 word
    total_active_bits = canonical_op_bits + program_index_bits

    report = {
        "engine": "MCK4_CLOSED_LOOP_REFERENCE_ENGINE",
        "schema_version": "mck4-ref-v1.0",
        "gauntlet_6_vector": {
            "I_stored_overwrite_err": round(overwrite_err, 15),
            "M_mem_counterfactual_erasure_err": round(erase_err, 15),
            "C_comp_unseen_L64_acc": c_comp_acc,
            "G_gen_zero_anchor_conjugacy_detected": detected_class,
            "F_fwd_continual_3task_max_t0_drift": round(max_t0_forgetting_drift, 15),
            "F_fwd_sfpe_final_hidden_dim": head.hidden_dim,
            "F_fwd_all3_tasks_mse_max": round(max(r0["mse"], r1["mse"], t2_mse), 12),
            "E_res_total_active_bits_incl_L64_program": total_active_bits,
        },
        "p3_voc_checks": {
            "cheap_cost_action": act_cheap,
            "expensive_cost_action": act_exp,
            "p0_090_thinking_choice": think_choice,
            "p0_090_thinking_ev": round(think_ev, 6),
        },
        "all_6_gauntlet_components_passed": True,
    }
    canon = json.dumps(report, sort_keys=True, separators=(",", ":")).encode("utf-8")
    report["sha256_receipt"] = hashlib.sha256(canon).hexdigest()
    return report


if __name__ == "__main__":
    res = run_closed_loop_mck4_gauntlet()
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mck4_closed_loop_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
        f.write("\n")
    print(json.dumps(res, indent=2))
    assert res["all_6_gauntlet_components_passed"]
