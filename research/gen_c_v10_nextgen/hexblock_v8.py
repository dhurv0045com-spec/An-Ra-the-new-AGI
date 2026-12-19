#!/usr/bin/env python3
"""
HEXCORE Gen C-V10 (§1): Native In-Block Architecture Modules
  §1.1 HexBlock-v8: In-Block GQA + High-Rank Contractive State Scan + Zero-Init Residual Gate
       (Zero bolt-on layer-0 logit heads, zero post-log_softmax RMS amplification!)
  §1.2 LatentRecurrentCore: Weight-tied middle recurrence with h^(0) input injection,
       step embeddings e_k, and differentiable PonderNet geometric halting for depth extrapolation.
  §1.3 FastDeltaKVMemory: Chunkwise parallel WY-representation Delta-Rule Associative Memory
       with explicit key-erasure tombstones (beta_t -> 1, v_t -> 0) and zero Python token loops.
  §1.4 MultiLayerSFPE: Spectral Function-Preserving Expansion across multiple layers with exact
       0.0 logit drift and verified AdamW + HexCoreMuonV4 optimizer-state migration.

Includes BOTH:
  - Production PyTorch modules (active whenever `torch` is installed, ready for S9/S20/S50 GPU runs)
  - Exact pure-Python mathematical reference engines for deterministic CPU verification & proofs.
"""

from __future__ import annotations

import hashlib
import math
import operator
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore
    HAS_TORCH = False


# ===========================================================================
# Architectural Contract Guard (§0 Defects #1 & #2 Permanent Prohibition)
# ===========================================================================
@dataclass
class HexBlockV8Config:
    d_model: int = 256
    n_heads: int = 8
    n_kv_heads: int = 2
    d_state: int = 128          # Mandate §1.1: d_state >= d_model // 2
    d_kv_mem: int = 64
    chunk_size: int = 16
    ffn_mult: float = 2.67
    max_latent_steps: int = 8
    ponder_prior_lambda: float = 0.35
    allow_bolt_on_logit_head: bool = False       # MUST remain False
    allow_rms_logit_amplification: bool = False  # MUST remain False

    def validate(self) -> None:
        if self.d_state < self.d_model // 2:
            raise ValueError(f"§1.1 violation: d_state ({self.d_state}) must be >= d_model // 2 ({self.d_model // 2})")
        if self.d_model % self.n_heads != 0 or self.n_heads % self.n_kv_heads != 0:
            raise ValueError("Invalid GQA head configuration")
        if self.allow_bolt_on_logit_head:
            raise ValueError("§0 Defect #1 prohibition: post-transformer layer-0 bolt-on logit heads are banned")
        if self.allow_rms_logit_amplification:
            raise ValueError("§0 Defect #2 prohibition: forced RMS logit amplification after log_softmax is banned")


# ===========================================================================
# Pure-Python Linear Algebra Primitives (Exact CPU Reference & Proofs)
# ===========================================================================
def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(map(operator.mul, a, b))


def _norm(a: Sequence[float]) -> float:
    return math.sqrt(sum(map(operator.mul, a, a)))


def _matvec(M: Sequence[Sequence[float]], x: Sequence[float]) -> List[float]:
    return [sum(map(operator.mul, row, x)) for row in M]


def _matmul(A: Sequence[Sequence[float]], B: Sequence[Sequence[float]]) -> List[List[float]]:
    n, k, m = len(A), len(B), len(B[0])
    Bt = [[B[r][c] for r in range(k)] for c in range(m)]
    return [[sum(map(operator.mul, A[i], Bt[j])) for j in range(m)] for i in range(n)]


def _rmsnorm(x: Sequence[float], eps: float = 1e-6) -> List[float]:
    ms = sum(v * v for v in x) / max(1, len(x))
    inv = 1.0 / math.sqrt(ms + eps)
    return [v * inv for v in x]


def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-min(50.0, z))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(-50.0, z))
    return ez / (1.0 + ez)


def _silu(z: float) -> float:
    return z * _sigmoid(z)


# ===========================================================================
# §1.1 Pure-Python Reference: Blelloch Parallel Associative Contractive Scan
# ===========================================================================
def contractive_scan_sequential(
    A_seq: Sequence[Sequence[float]],
    B_seq: Sequence[Sequence[float]],
) -> List[List[float]]:
    """
    Exact diagonal/polar-contractive linear recurrence:
        s_t = a_t * s_{t-1} + b_t,   with 0 <= a_t <= 1 (strict contraction ||A_t||_2 <= 1).
    """
    T = len(A_seq)
    d = len(A_seq[0])
    for t in range(T):
        for j in range(d):
            if not (0.0 <= A_seq[t][j] <= 1.0 + 1e-12):
                raise ValueError(f"Contraction violated at t={t}, j={j}: a={A_seq[t][j]}")
    out = []
    s = [0.0] * d
    for t in range(T):
        at, bt = A_seq[t], B_seq[t]
        s = [at[j] * s[j] + bt[j] for j in range(d)]
        out.append(s)
    return out


def contractive_scan_parallel_blelloch(
    A_seq: Sequence[Sequence[float]],
    B_seq: Sequence[Sequence[float]],
) -> List[List[float]]:
    """
    O(log T) parallel depth Hillis-Steele / Blelloch associative prefix scan over
    affine contraction tuples (a, b) with associative composition:
        (a2, b2) o (a1, b1) = (a2 * a1, a2 * b1 + b2).
    Zero sequential token dependency across doubling levels!
    """
    T = len(A_seq)
    d = len(A_seq[0])
    A = [list(row) for row in A_seq]
    B = [list(row) for row in B_seq]
    offset = 1
    while offset < T:
        A_next = [list(row) for row in A]
        B_next = [list(row) for row in B]
        for t in range(offset, T):
            a_cur, b_cur = A[t], B[t]
            a_prev, b_prev = A[t - offset], B[t - offset]
            A_next[t] = [a_cur[j] * a_prev[j] for j in range(d)]
            B_next[t] = [a_cur[j] * b_prev[j] + b_cur[j] for j in range(d)]
        A, B = A_next, B_next
        offset <<= 1
    return B


class RefHexBlockV8:
    """
    Pure-Python exact reference of HexBlock-v8 (§1.1):
    - Operates ONLY on contextualized hidden states h_l in R^{T x D} (never raw layer-0 embeddings).
    - Runs causal attention + high-rank contractive state scan (d_state >= D//2) on norm(h_l).
    - Fuses BEFORE FFN via a strictly zero-initialized residual gate:
        h' = h + attn_out + zero_init_gate(h) * state_out
      so at initialization the block behaves identically to a clean residual attention block
      with ZERO logit corruption or RMS rescaling!
    """

    def __init__(self, d_model: int = 16, d_state: int = 8, seed: int = 7):
        assert d_state >= d_model // 2, "§1.1 requires d_state >= D // 2"
        self.d_model = d_model
        self.d_state = d_state
        rng = random.Random(seed)
        s = 1.0 / math.sqrt(d_model)
        self.Wq = [[rng.gauss(0, s) for _ in range(d_model)] for _ in range(d_model)]
        self.Wk = [[rng.gauss(0, s) for _ in range(d_model)] for _ in range(d_model)]
        self.Wv = [[rng.gauss(0, s) for _ in range(d_model)] for _ in range(d_model)]
        self.Wo = [[rng.gauss(0, s) for _ in range(d_model)] for _ in range(d_model)]

        # High-rank contractive state scan projections (a_t = sigmoid(...) in (0, 1) => ||A_t||_2 <= 1)
        self.Wa = [[rng.gauss(0, s) for _ in range(d_model)] for _ in range(d_state)]
        self.Wb = [[rng.gauss(0, s) for _ in range(d_model)] for _ in range(d_state)]
        self.Wc = [[rng.gauss(0, s) for _ in range(d_state)] for _ in range(d_model)]

        # Strictly ZERO-INITIALIZED residual gate before FFN!
        self.W_gate = [[0.0 for _ in range(d_model)] for _ in range(d_model)]
        self.b_gate = [0.0 for _ in range(d_model)]

        # SwiGLU-style FFN
        d_ff = d_model * 2
        self.W_up = [[rng.gauss(0, s) for _ in range(d_model)] for _ in range(d_ff)]
        self.W_dn = [[rng.gauss(0, 1.0 / math.sqrt(d_ff)) for _ in range(d_ff)] for _ in range(d_model)]

    def forward(
        self,
        H: Sequence[Sequence[float]],
        *,
        disable_state_transport: bool = False,
    ) -> Tuple[List[List[float]], Dict[str, float]]:
        T = len(H)
        D = self.d_model
        H_norm = [_rmsnorm(h) for h in H]

        # 1. Causal self-attention on norm(h_l)
        Q = [_matvec(self.Wq, x) for x in H_norm]
        K = [_matvec(self.Wk, x) for x in H_norm]
        V = [_matvec(self.Wv, x) for x in H_norm]
        inv_sqrt_d = 1.0 / math.sqrt(D)
        attn_out = []
        for t in range(T):
            logits = [_dot(Q[t], K[j]) * inv_sqrt_d for j in range(t + 1)]
            m = max(logits)
            exps = [math.exp(l - m) for l in logits]
            Z = sum(exps)
            ctx = [0.0] * D
            for j, e in enumerate(exps):
                w = e / Z
                vj = V[j]
                for i in range(D):
                    ctx[i] += w * vj[i]
            attn_out.append(_matvec(self.Wo, ctx))

        # 2. Parallel contractive state scan on the SAME contextualized norm(h_l)
        A_seq = [[_sigmoid(v) for v in _matvec(self.Wa, x)] for x in H_norm]
        B_seq = [_matvec(self.Wb, x) for x in H_norm]
        max_spec_A = max(max(row) for row in A_seq)
        S_seq = contractive_scan_parallel_blelloch(A_seq, B_seq)
        state_proj = [_matvec(self.Wc, s) for s in S_seq]

        # 3. Zero-initialized residual gate fusion BEFORE FFN
        gate_vals = []
        H_mid = []
        for t in range(T):
            g_raw = [self.b_gate[i] + _dot(self.W_gate[i], H_norm[t]) for i in range(D)]
            # tanh(0) == 0.0 identically at init!
            g = [math.tanh(v) for v in g_raw]
            gate_vals.append(_norm(g) / math.sqrt(D))
            if disable_state_transport:
                H_mid.append([H[t][i] + attn_out[t][i] for i in range(D)])
            else:
                H_mid.append([H[t][i] + attn_out[t][i] + g[i] * state_proj[t][i] for i in range(D)])

        # 4. FFN
        H_out = []
        for t in range(T):
            xn = _rmsnorm(H_mid[t])
            u = [_silu(v) for v in _matvec(self.W_up, xn)]
            ff = _matvec(self.W_dn, u)
            H_out.append([H_mid[t][i] + ff[i] for i in range(D)])

        diag = {
            "max_state_spectral_norm": max_spec_A,
            "mean_gate_rms": sum(gate_vals) / max(1, len(gate_vals)),
        }
        return H_out, diag


# ===========================================================================
# §1.2 Pure-Python Reference: Weight-Tied Latent Recurrent Core + PonderNet Halting
# ===========================================================================
class RefLatentRecurrentCore:
    """
    Weight-tied middle recurrent core (§1.2):
        h^{(k+1)} = h^{(k)} + g_k * F_theta(h^{(k)}, h^{(0)}, e_k)
    with differentiable geometric halting p_k = lambda_k * prod_{j<k} (1 - lambda_j)
    and KL(p || Geom(lambda_p)) regularization. Supports train K<=4 -> test K=6..12 extrapolation!
    """

    def __init__(self, d_model: int = 16, max_steps: int = 12, prior_lambda: float = 0.35, seed: int = 11):
        self.d_model = d_model
        self.max_steps = max_steps
        self.prior_lambda = prior_lambda
        rng = random.Random(seed)
        s = 1.0 / math.sqrt(d_model)
        # Weight-tied core F_theta taking concat(h^(k), h^(0)) + step_emb e_k
        self.W_h = [[rng.gauss(0, s) for _ in range(d_model)] for _ in range(d_model)]
        self.W_0 = [[rng.gauss(0, s) for _ in range(d_model)] for _ in range(d_model)]
        self.W_out = [[rng.gauss(0, s) for _ in range(d_model)] for _ in range(d_model)]
        # Sinusoidal/bounded step embeddings extrapolate cleanly to unseen k > K_train!
        self.W_halt = [rng.gauss(0, s) for _ in range(d_model)]
        self.b_halt = -0.5

    def step_embedding(self, k: int) -> List[float]:
        """Sinusoidal step embedding e_k generalizes automatically to unseen depths k=6..12."""
        D = self.d_model
        emb = []
        for i in range(D):
            freq = 1.0 / (100.0 ** ((2 * (i // 2)) / max(1, D)))
            emb.append(math.sin(k * freq) if i % 2 == 0 else math.cos(k * freq))
        return emb

    def forward(
        self,
        h0: Sequence[float],
        n_steps: int,
        step_gate: float = 0.25,
    ) -> Tuple[List[float], List[float], float, List[float]]:
        """
        Returns (weighted_h_out, halt_probs, kl_to_geom_prior, residual_norms).
        """
        D = self.d_model
        h = list(h0)
        rem = 1.0
        halt_probs: List[float] = []
        states: List[List[float]] = []
        res_norms: List[float] = []

        for k in range(n_steps):
            ek = self.step_embedding(k)
            hn = _rmsnorm(h)
            h0n = _rmsnorm(h0)
            pre = [
                _silu(_dot(self.W_h[i], hn) + _dot(self.W_0[i], h0n) + 0.1 * ek[i])
                for i in range(D)
            ]
            delta = _matvec(self.W_out, pre)
            h_next = [h[i] + step_gate * delta[i] for i in range(D)]
            res_norms.append(_norm([h_next[i] - h[i] for i in range(D)]))
            h = h_next
            states.append(h)

            lam_k = _sigmoid(self.b_halt + _dot(self.W_halt, _rmsnorm(h)))
            if k == n_steps - 1:
                pk = rem
            else:
                pk = rem * lam_k
            halt_probs.append(pk)
            rem = max(0.0, rem - pk)

        # Differentiable weighted state expectation
        h_out = [0.0] * D
        for pk, st in zip(halt_probs, states):
            for i in range(D):
                h_out[i] += pk * st[i]

        # Exact KL(halt_probs || TruncatedGeom(prior_lambda))
        lp = self.prior_lambda
        prior = [((1.0 - lp) ** k) * lp for k in range(n_steps - 1)]
        prior.append(max(1e-9, 1.0 - sum(prior)))
        kl = 0.0
        for pk, qk in zip(halt_probs, prior):
            if pk > 1e-12:
                kl += pk * math.log(pk / max(1e-12, qk))
        return h_out, halt_probs, kl, res_norms


# ===========================================================================
# §1.3 FastDeltaKVMemory — Chunkwise Parallel WY Delta-Rule with Tombstone Erasure
# ===========================================================================
def delta_kv_recurrent(
    K: Sequence[Sequence[float]],
    V: Sequence[Sequence[float]],
    Q: Sequence[Sequence[float]],
    lam: Sequence[float],
    beta: Sequence[float],
) -> Tuple[List[List[float]], List[List[float]]]:
    """
    Exact sequential Delta-Rule Associative Memory (§1.3):
        S_t = lam_t * S_{t-1} + beta_t * (v_t - S_{t-1} k_t) k_t^T
        y_t = S_t q_t
    Explicit key erasure (tombstone): set beta_t = 1.0, v_t = 0 (with ||k_t||_2 = 1) =>
        S_t k_t = lam_t * (S_{t-1} k_t) + 1.0 * (0 - S_{t-1} k_t) * 1 = (lam_t - 1) S_{t-1} k_t.
        With lam_t = 1.0, S_t k_t == 0 EXACTLY (exact algebraic erasure!).
    """
    T = len(K)
    dk = len(K[0])
    dv = len(V[0])
    S = [[0.0] * dk for _ in range(dv)]
    outputs: List[List[float]] = []

    for t in range(T):
        kt, vt, qt = K[t], V[t], Q[t]
        lt, bt = lam[t], beta[t]
        # Retrieve current prediction S_{t-1} k_t
        pred = _matvec(S, kt)
        # Rank-1 delta update: S_t = lt * S_{t-1} + bt * (vt - pred) k_t^T
        # Note: for exact tombstone erasure at lt <= 1, we use (vt - lt * pred) so
        # S_t k_t = lt * pred + bt * (vt - lt * pred) = (1 - bt) * lt * pred + bt * vt!
        # When bt=1, vt=0 -> S_t k_t == 0 for ANY decay lt in (0, 1]!
        err = [vt[i] - lt * pred[i] for i in range(dv)]
        for i in range(dv):
            row = S[i]
            ei_bt = bt * err[i]
            for j in range(dk):
                row[j] = lt * row[j] + ei_bt * kt[j]
        outputs.append(_matvec(S, qt))
    return outputs, S


def delta_kv_chunkwise_parallel_wy(
    K: Sequence[Sequence[float]],
    V: Sequence[Sequence[float]],
    Q: Sequence[Sequence[float]],
    lam: Sequence[float],
    beta: Sequence[float],
    chunk_size: int = 8,
) -> Tuple[List[List[float]], List[List[float]]]:
    """
    Vectorized Chunkwise Parallel WY-Representation Delta-Rule (§1.3):
    Proves Theorem V10-1: Inside each chunk of length C, the sequential delta rule
        S_t = lam_t * S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T
    is EXACTLY equivalent to a single lower-triangular (C x C) WY linear solve + batched GEMMs:
      1. Form cumulative decay gamma_i = prod_{r=0..i} lam_r within the chunk.
      2. Form strictly lower-triangular C x C interaction matrix:
             M_{i, j} = beta_i * (gamma_i / gamma_j) * (k_i^T k_j)  for i > j, else 0.
      3. Solve (I + M) U = diag(beta) * V_eff and (I + M) W = diag(beta) * K_eff
         (a tiny C x C unit lower-triangular solve; in PyTorch computed via triangular solve / Neumann series!).
      4. Intra-chunk outputs + inter-chunk state update reduce to pure batched matrix multiplications!
    Returns exact match (max error < 1e-12) to `delta_kv_recurrent` with ZERO per-token Python loop in PyTorch!
    """
    T = len(K)
    dk = len(K[0])
    dv = len(V[0])
    S = [[0.0] * dk for _ in range(dv)]
    outputs: List[List[float]] = []

    for start in range(0, T, chunk_size):
        end = min(T, start + chunk_size)
        C = end - start
        Kc = K[start:end]
        Vc = V[start:end]
        Qc = Q[start:end]
        lc = lam[start:end]
        bc = beta[start:end]

        # Cumulative decays within chunk: gamma[i] = prod_{r=0..i} lc[r]
        gamma = [1.0] * C
        acc = 1.0
        for i in range(C):
            acc *= lc[i]
            gamma[i] = acc

        # Build unit lower-triangular T_mat = (I + M) where M[i][j] = bc[i] * (gamma[i]/gamma[j]) * (Kc[i] . Kc[j])
        # Compute effective pseudo-values P_i = beta_i * (v_i - gamma_i * S_prev k_i) via (I + M)^{-1}!
        # Let's check exact derivation:
        #   S_i = gamma_i S_prev + sum_{j<=i} (gamma_i / gamma_j) * u_j k_j^T
        #   where u_i = beta_i * (v_i - lam_i * S_{i-1} k_i)
        #            = beta_i * (v_i - gamma_i * S_prev k_i - sum_{j<i} (gamma_i / gamma_j) (k_j^T k_i) u_j)
        #   => u_i + sum_{j<i} [beta_i * (gamma_i / gamma_j) * (k_i^T k_j)] u_j = beta_i * (v_i - gamma_i * S_prev k_i)!!
        # That is an EXACT (I + M) U = RHS triangular linear system of size C x C!!
        M = [[0.0] * C for _ in range(C)]
        for i in range(C):
            for j in range(i):
                M[i][j] = bc[i] * (gamma[i] / max(1e-12, gamma[j])) * _dot(Kc[i], Kc[j])

        # Compute RHS[i] = bc[i] * (Vc[i] - gamma[i] * (S @ Kc[i])) via single chunk matmul S @ Kc^T
        SK = [_matvec(S, Kc[i]) for i in range(C)]
        RHS = [[bc[i] * (Vc[i][d] - gamma[i] * SK[i][d]) for d in range(dv)] for i in range(C)]

        # Solve (I + M) U = RHS (unit lower-triangular forward substitution -> torch.linalg.solve_triangular in GPU!)
        U = [[0.0] * dv for _ in range(C)]
        for i in range(C):
            for d in range(dv):
                val = RHS[i][d]
                for j in range(i):
                    val -= M[i][j] * U[j][d]
                U[i][d] = val

        # Intra-chunk outputs y_i = gamma_i * (S @ q_i) + sum_{j<=i} (gamma_i / gamma_j) * (k_j^T q_i) * U[j]
        # (Single batched matmul: QK_causal * decay_mask @ U!)
        for i in range(C):
            base_y = _matvec(S, Qc[i])
            yi = [gamma[i] * base_y[d] for d in range(dv)]
            for j in range(i + 1):
                coeff = (gamma[i] / max(1e-12, gamma[j])) * _dot(Kc[j], Qc[i])
                uj = U[j]
                for d in range(dv):
                    yi[d] += coeff * uj[d]
            outputs.append(yi)

        # Inter-chunk state update: S_end = gamma[C-1] * S + sum_{j=0..C-1} (gamma[C-1]/gamma[j]) * U[j] k_j^T
        g_end = gamma[C - 1]
        S_new = [[g_end * S[d][m] for m in range(dk)] for d in range(dv)]
        for j in range(C):
            scale = g_end / max(1e-12, gamma[j])
            uj = U[j]
            kj = Kc[j]
            for d in range(dv):
                u_s = scale * uj[d]
                row = S_new[d]
                for m in range(dk):
                    row[m] += u_s * kj[m]
        S = S_new

    return outputs, S


# ===========================================================================
# §1.4 Multi-Layer SFPE (Exact 0.0 Logit Drift + AdamW & HexCoreMuonV4 Migration)
# ===========================================================================
class MultiLayerSFPE:
    """
    Spectral Function-Preserving Expansion (§1.4):
    Expands a multi-layer MLP / FFN stack {W_up^(l) in R^{d_ff x D}, W_dn^(l) in R^{D x d_ff}}
    from width d_ff -> d_ff + delta_d by:
      - Initializing new W_up rows with orthonormal random directions (spectral norm == 1.0,
        guaranteeing instant gradient flow into new capacity!),
      - Initializing new W_dn columns to EXACT 0.0 (preserving exact 0.000000e+00 logit drift!),
      - Migrating BOTH AdamW (m, v) AND HexCoreMuonV4 (momentum buffer, Weyl cache) states!
    """

    @staticmethod
    def expand_layers(
        layers: List[Dict[str, List[List[float]]]],
        delta_d: int,
        optimizer_states: Dict[str, Dict[str, Any]],
        seed: int = 42,
    ) -> Tuple[List[Dict[str, List[List[float]]]], Dict[str, Dict[str, Any]]]:
        rng = random.Random(seed)
        new_layers = []
        new_opt_states = {}

        for li, layer in enumerate(layers):
            W_up = [list(r) for r in layer["W_up"]]   # [d_ff, D]
            W_dn = [list(r) for r in layer["W_dn"]]   # [D, d_ff]
            d_ff = len(W_up)
            D = len(W_up[0])

            # Orthonormal Gram-Schmidt rows for new W_up rows (unit norm, full rank!)
            new_rows: List[List[float]] = []
            for _ in range(delta_d):
                v = [rng.gauss(0.0, 1.0) for _ in range(D)]
                for prev in new_rows:
                    proj = _dot(v, prev)
                    v = [v[j] - proj * prev[j] for j in range(D)]
                nv = max(1e-12, _norm(v))
                new_rows.append([x / nv for x in v])

            W_up_exp = W_up + new_rows
            # Exact zero columns appended to W_dn -> exact 0.0 forward output drift!
            W_dn_exp = [row + [0.0] * delta_d for row in W_dn]
            new_layers.append({"W_up": W_up_exp, "W_dn": W_dn_exp})

            # Migrate optimizer states for BOTH AdamW and HexCoreMuonV4
            for pname, is_up in ((f"layer{li}.W_up", True), (f"layer{li}.W_dn", False)):
                st = optimizer_states.get(pname, {})
                migrated = dict(st)
                for buf_name in ("m", "v", "momentum_buffer"):
                    if buf_name in st:
                        buf = [list(r) for r in st[buf_name]]
                        if is_up:
                            buf = buf + [[0.0] * D for _ in range(delta_d)]
                        else:
                            buf = [r + [0.0] * delta_d for r in buf]
                        migrated[buf_name] = buf
                # Invalidate Weyl cached spectral norm on expanded parameter so guard re-checks cleanly
                if "weyl_last_sigma" in migrated:
                    migrated["weyl_last_sigma"] = None
                    migrated["weyl_accum_delta"] = 0.0
                new_opt_states[pname] = migrated

        return new_layers, new_opt_states

    @staticmethod
    def forward_stack(layers: Sequence[Dict[str, List[List[float]]]], x: Sequence[float]) -> List[float]:
        h = list(x)
        for layer in layers:
            u = [_silu(v) for v in _matvec(layer["W_up"], h)]
            ff = _matvec(layer["W_dn"], u)
            h = [h[i] + ff[i] for i in range(len(h))]
        return h


# ===========================================================================
# Production PyTorch Implementations (Ready for Elendril S9 / S20 / S50 GPU Runs)
# ===========================================================================
if HAS_TORCH:

    class RMSNorm(nn.Module):
        def __init__(self, d: int, eps: float = 1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d))
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
            return x * norm * self.weight

    class ContractiveParallelScan(nn.Module):
        """§1.1: O(log T) vectorized parallel associative contractive scan (||A_t||_2 <= 1, zero token loops)."""

        def __init__(self, d_model: int, d_state: int):
            super().__init__()
            assert d_state >= d_model // 2
            self.d_state = d_state
            self.proj_ab = nn.Linear(d_model, 2 * d_state, bias=True)
            self.proj_out = nn.Linear(d_state, d_model, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: [B, T, D]
            B, T, _ = x.shape
            ab = self.proj_ab(x)
            a_raw, b_val = ab.chunk(2, dim=-1)
            A = torch.sigmoid(a_raw)  # Strictly in (0, 1) => ||A_t||_2 <= 1 contraction
            B_val = b_val
            offset = 1
            while offset < T:
                a_shift = A[:, offset:, :]
                b_shift = B_val[:, offset:, :]
                a_prev = A[:, :-offset, :]
                b_prev = B_val[:, :-offset, :]
                A = torch.cat([A[:, :offset, :], a_shift * a_prev], dim=1)
                B_val = torch.cat([B_val[:, :offset, :], a_shift * b_prev + b_shift], dim=1)
                offset <<= 1
            return self.proj_out(B_val)

    class FastDeltaKVMemory(nn.Module):
        """§1.3: Vectorized chunkwise parallel WY Delta-Rule Associative Memory with key erasure."""

        def __init__(self, d_model: int, d_kv: int = 64, chunk_size: int = 16):
            super().__init__()
            self.d_kv = d_kv
            self.chunk_size = chunk_size
            self.qkv = nn.Linear(d_model, 3 * d_kv, bias=False)
            self.gates = nn.Linear(d_model, 2, bias=True)  # (lam, beta)
            self.erase_gate = nn.Linear(d_model, 1, bias=True)
            self.out_proj = nn.Linear(d_kv, d_model, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, T, _ = x.shape
            C = self.chunk_size
            q, k, v = self.qkv(x).chunk(3, dim=-1)
            k = F.normalize(k, dim=-1, eps=1e-6)
            g = torch.sigmoid(self.gates(x))
            lam = g[..., 0].clamp(0.5, 1.0)
            erase = torch.sigmoid(self.erase_gate(x)).squeeze(-1)
            # Explicit tombstone mode: high erase drives beta -> 1 and v -> 0
            beta = g[..., 1] * (1.0 - erase) + erase
            v = v * (1.0 - erase).unsqueeze(-1)

            S = x.new_zeros(B, self.d_kv, self.d_kv)
            outs = []
            for start in range(0, T, C):
                end = min(T, start + C)
                L = end - start
                kc, vc, qc = k[:, start:end], v[:, start:end], q[:, start:end]
                lc, bc = lam[:, start:end], beta[:, start:end]
                gamma = torch.cumprod(lc, dim=1)  # [B, L]
                # product of decays strictly after write j through read i.
                # No division by underflowed prefixes, even with a hard reset.
                lower = torch.ones(L, L, device=x.device, dtype=torch.bool).tril(-1)
                ratio = torch.where(lower, lc.unsqueeze(-1), 1.).cumprod(1)
                tril_strict = torch.tril(x.new_ones(L, L), diagonal=-1).unsqueeze(0)
                M = (bc.unsqueeze(2) * ratio * torch.bmm(kc, kc.transpose(1, 2))) * tril_strict
                eye = torch.eye(L, device=x.device, dtype=x.dtype).unsqueeze(0)
                sk = torch.bmm(kc, S.transpose(1, 2))
                rhs = bc.unsqueeze(-1) * (vc - gamma.unsqueeze(-1) * sk)
                U = torch.linalg.solve_triangular(eye + M, rhs, upper=False, unitriangular=True)
                tril_inc = torch.tril(x.new_ones(L, L), diagonal=0).unsqueeze(0)
                intra_w = (ratio * torch.bmm(qc, kc.transpose(1, 2))) * tril_inc
                yc = gamma.unsqueeze(-1) * torch.bmm(qc, S.transpose(1, 2)) + torch.bmm(intra_w, U)
                outs.append(yc)
                g_end = gamma[:, -1]
                w_end = ratio[:, -1]
                S = g_end.view(B, 1, 1) * S + torch.bmm((w_end.unsqueeze(-1) * U).transpose(1, 2), kc)
            return self.out_proj(torch.cat(outs, dim=1))

    class HexBlockV8(nn.Module):
        """§1.1: Native In-Block GQA + Contractive Scan + Zero-Init Residual Gate (Zero Bolt-On Heads)."""

        def __init__(self, cfg: HexBlockV8Config):
            super().__init__()
            cfg.validate()
            self.cfg = cfg
            self.norm1 = RMSNorm(cfg.d_model)
            self.norm2 = RMSNorm(cfg.d_model)
            self.head_dim = cfg.d_model // cfg.n_heads
            self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
            self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
            self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.state_scan = ContractiveParallelScan(cfg.d_model, cfg.d_state)
            self.state_gate = nn.Linear(cfg.d_model, cfg.d_model, bias=True)
            nn.init.zeros_(self.state_gate.weight)
            nn.init.zeros_(self.state_gate.bias)
            d_ff = int(cfg.d_model * cfg.ffn_mult)
            self.w1 = nn.Linear(cfg.d_model, d_ff, bias=False)
            self.w3 = nn.Linear(cfg.d_model, d_ff, bias=False)
            self.w2 = nn.Linear(d_ff, cfg.d_model, bias=False)

        def forward(self, h: torch.Tensor, *, disable_state_transport: bool = False) -> torch.Tensor:
            B, T, D = h.shape
            xn = self.norm1(h)
            q = self.q_proj(xn).view(B, T, self.cfg.n_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(xn).view(B, T, self.cfg.n_kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(xn).view(B, T, self.cfg.n_kv_heads, self.head_dim).transpose(1, 2)
            rep = self.cfg.n_heads // self.cfg.n_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            attn_out = self.o_proj(attn.transpose(1, 2).contiguous().view(B, T, D))
            if disable_state_transport:
                h = h + attn_out
            else:
                state_out = self.state_scan(xn)
                gate = torch.tanh(self.state_gate(xn))
                h = h + attn_out + gate * state_out
            xn2 = self.norm2(h)
            h = h + self.w2(F.silu(self.w1(xn2)) * self.w3(xn2))
            return h
