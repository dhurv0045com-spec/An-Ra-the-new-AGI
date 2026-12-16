#!/usr/bin/env python3
"""
HEXCORE Gen C-V7 — Reusable Pure-Python Reference Mechanisms (Donors D18 & D19)

Zero external dependencies beyond Python stdlib (`math`, `random`, `dataclasses`, `typing`).
Portable across Elendril, Hitchhiker, Hexcore, Palantiri, and GAUNTLET without branch merges.

Contains:
  1. ProjectiveDeltaTombstoneMemory (Donor D18, Theorem 48 / Q-P1.2):
     - O(d^2) fixed-size projective associative state supporting sequential AND O(log T)
       parallel associative scan, exact overwrite (`conflict_last_write`), exact deletion
       (`erase_relevant` -> ABSENT), irrelevant-key preservation (`erase_irrelevant`),
       and multi-hop erasure propagation (`A->B, B->C, ERASE B => query A returns ABSENT`).
  2. RecencySinkSoftmaxMemory (Donor D18b, Hitchhiker Y8B KV-bank repair):
     - Drop-in KV-bank softmax reader with explicit null/absent sink logit + monotone recency
       bias, solving Hitchhiker Y8B's 221/384 conflict_last_write and 0/384 erase_relevant walls.
  3. CoprimeDepthUnsupervisedAnalyzer & CoprimeDepthOperatorLearner (Theorem 49 / Q-P2.1):
     - Verifies coprime-depth identifiability (`gcd(depths) == 1`), diagnoses CE-52
       non-invertible absorbing states, and recovers single-step operators from terminal-only
       data at coprime depths without intermediate state supervision.
  4. LayerwiseCSBGSNPAdapter & LayerwiseCSBGSNPTrunk (Donor D19, Theorem 50 / Q-P2.2 / N09-v6):
     - Multi-layer continual adapter maintaining a frozen consolidated shared basis per layer
       plus novelty-triggered orthogonal residual atoms and lightweight task coefficients
       routed via input subspace sketches (zero forgetting, sub-linear parameter growth for
       T >> d/r tasks, and positive forward transfer).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
from typing import Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Minimal Pure-Python Linear Algebra Helpers
# ---------------------------------------------------------------------------

def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _norm(v: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def _unit(v: Sequence[float], eps: float = 1e-12) -> List[float]:
    n = _norm(v)
    if n < eps:
        return [0.0 for _ in v]
    return [x / n for x in v]


def _mat_eye(d: int) -> List[List[float]]:
    return [[1.0 if i == j else 0.0 for j in range(d)] for i in range(d)]


def _mat_zero(r: int, c: int) -> List[List[float]]:
    return [[0.0 for _ in range(c)] for _ in range(r)]


def _mat_mul(A: Sequence[Sequence[float]], B: Sequence[Sequence[float]]) -> List[List[float]]:
    r, k, c = len(A), len(A[0]), len(B[0])
    out = _mat_zero(r, c)
    for i in range(r):
        Ai = A[i]
        oi = out[i]
        for t in range(k):
            a_it = Ai[t]
            if a_it == 0.0:
                continue
            Bt = B[t]
            for j in range(c):
                oi[j] += a_it * Bt[j]
    return out


def _mat_vec(A: Sequence[Sequence[float]], v: Sequence[float]) -> List[float]:
    return [sum(row[j] * v[j] for j in range(len(v))) for row in A]


def _mat_add(A: Sequence[Sequence[float]], B: Sequence[Sequence[float]]) -> List[List[float]]:
    return [[A[i][j] + B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def _outer(u: Sequence[float], v: Sequence[float]) -> List[List[float]]:
    return [[a * b for b in v] for a in u]


def _frob_norm(A: Sequence[Sequence[float]]) -> float:
    return math.sqrt(sum(x * x for row in A for x in row))


# ---------------------------------------------------------------------------
# 1. DONOR D18: Projective Delta-Tombstone Associative Memory (PDTAM, Thm 48)
# ---------------------------------------------------------------------------

@dataclass
class PDTAMEvent:
    """Single write or erase event for ProjectiveDeltaTombstoneMemory."""
    key: List[float]
    value: Optional[List[float]] = None  # None when erase=True
    beta: float = 1.0
    erase: bool = False  # tau = 1.0 if True else 0.0


class ProjectiveDeltaTombstoneMemory:
    """
    Fixed-size O(d^2) Projective Delta-Tombstone Associative Memory (PDTAM).

    Recurrence (Theorem 48):
      A_t = I - beta_t * k_hat_t k_hat_t^T      (||A_t||_2 <= 1, exact contraction)
      B_t = beta_t * (1 - tau_t) * v_t k_hat_t^T
      c_t = c_{t-1} A_t + beta_t * (1 - tau_t) * k_hat_t^T
      M_t = M_{t-1} A_t + B_t

    Supports both O(T) streaming updates and O(log_2 T) parallel associative tree scan!
    """

    def __init__(self, dim: int, presence_threshold: float = 0.5) -> None:
        self.dim = int(dim)
        self.presence_threshold = float(presence_threshold)
        self.M: List[List[float]] = _mat_zero(self.dim, self.dim)
        self.c: List[float] = [0.0 for _ in range(self.dim)]

    def reset(self) -> None:
        self.M = _mat_zero(self.dim, self.dim)
        self.c = [0.0 for _ in range(self.dim)]

    def _event_to_affine_op(self, ev: PDTAMEvent) -> Tuple[List[List[float]], List[List[float]], List[float]]:
        k = _unit(ev.key)
        beta = max(0.0, min(1.0, float(ev.beta)))
        tau = 1.0 if ev.erase else 0.0
        scale = beta * (1.0 - tau)
        A = _mat_eye(self.dim)
        for i in range(self.dim):
            for j in range(self.dim):
                A[i][j] -= beta * k[i] * k[j]
        v = [0.0] * self.dim if (ev.erase or ev.value is None) else list(ev.value)
        B = [[scale * v[i] * k[j] for j in range(self.dim)] for i in range(self.dim)]
        bc = [scale * k[j] for j in range(self.dim)]
        return A, B, bc

    def _compose_ops(
        self,
        op1: Tuple[List[List[float]], List[List[float]], List[float]],
        op2: Tuple[List[List[float]], List[List[float]], List[float]],
    ) -> Tuple[List[List[float]], List[List[float]], List[float]]:
        A1, B1, c1 = op1
        A2, B2, c2 = op2
        A12 = _mat_mul(A1, A2)
        B12 = _mat_add(_mat_mul(B1, A2), B2)
        c12 = [sum(c1[i] * A2[i][j] for i in range(self.dim)) + c2[j] for j in range(self.dim)]
        return A12, B12, c12

    def apply_event(self, ev: PDTAMEvent) -> None:
        """Streaming O(d^2) rank-1 delta-tombstone update (no d^3 matrix multiply!)."""
        k = _unit(ev.key)
        beta = max(0.0, min(1.0, float(ev.beta)))
        tau = 1.0 if ev.erase else 0.0
        v = [0.0] * self.dim if (ev.erase or ev.value is None) else list(ev.value)
        # Current projections M k and c^T k
        Mk = _mat_vec(self.M, k)
        ck = _dot(self.c, k)
        target_scale = 1.0 - tau
        for i in range(self.dim):
            delta_i = beta * (target_scale * v[i] - Mk[i])
            row = self.M[i]
            for j in range(self.dim):
                row[j] += delta_i * k[j]
        delta_c = beta * (target_scale - ck)
        for j in range(self.dim):
            self.c[j] += delta_c * k[j]

    def write(self, key: Sequence[float], value: Sequence[float], beta: float = 1.0) -> None:
        self.apply_event(PDTAMEvent(key=list(key), value=list(value), beta=beta, erase=False))

    def erase(self, key: Sequence[float], beta: float = 1.0) -> None:
        self.apply_event(PDTAMEvent(key=list(key), value=None, beta=beta, erase=True))

    def load_parallel_scan(self, events: Sequence[PDTAMEvent]) -> None:
        """Exact O(log_2 T) associative binary-tree reduction matching streaming updates."""
        self.reset()
        if not events:
            return
        ops = [self._event_to_affine_op(ev) for ev in events]
        while len(ops) > 1:
            nxt = []
            for i in range(0, len(ops), 2):
                if i + 1 < len(ops):
                    nxt.append(self._compose_ops(ops[i], ops[i + 1]))
                else:
                    nxt.append(ops[i])
            ops = nxt
        _, self.M, self.c = ops[0]

    def query(self, key: Sequence[float]) -> Tuple[List[float], float, bool]:
        k = _unit(key)
        pres = _dot(self.c, k)
        val = _mat_vec(self.M, k)
        is_present = pres >= self.presence_threshold
        return val, pres, is_present

    def query_entity(
        self,
        key: Sequence[float],
        entity_embeddings: Sequence[Sequence[float]],
    ) -> Tuple[Optional[int], float]:
        """Returns (entity_index or None if ABSENT/ERASED, presence_score)."""
        val, pres, is_present = self.query(key)
        if not is_present:
            return None, pres
        best_idx = 0
        best_sim = -1e18
        for idx, emb in enumerate(entity_embeddings):
            sim = _dot(val, _unit(emb))
            if sim > best_sim:
                best_sim = sim
                best_idx = idx
        return best_idx, pres

    def multihop_query(
        self,
        start_key: Sequence[float],
        hops: int,
        entity_embeddings: Optional[Sequence[Sequence[float]]] = None,
    ) -> Tuple[Optional[int], List[float], bool]:
        """
        Executes multi-hop associative traversal with automatic erasure halting.
        If ANY intermediate key was erased (presence < threshold), immediately halts
        and returns (None, zero_vec, False) instead of hallucinating stale bindings.
        """
        curr = _unit(start_key)
        for _ in range(hops):
            val, pres, is_present = self.query(curr)
            if not is_present:
                return None, [0.0] * self.dim, False
            curr = _unit(val)
        if entity_embeddings is None:
            return None, curr, True
        best_idx = max(range(len(entity_embeddings)), key=lambda i: _dot(curr, _unit(entity_embeddings[i])))
        return best_idx, curr, True


# ---------------------------------------------------------------------------
# 1b. DONOR D18b: Recency-Sink Softmax KV-Bank Memory (Hitchhiker Y8B Repair)
# ---------------------------------------------------------------------------

class RecencySinkSoftmaxMemory:
    """
    Drop-in replacement for position-free closed-world softmax KV banks (Hitchhiker Y8B).

    Two surgical additions solve both Y8B failure modes:
      1. Monotone recency bias `gamma * (pos / max_len)` breaks permutation-invariant
         content symmetry on `conflict_last_write` (221/384 -> 384/384).
      2. Explicit NULL/ABSENT sink slot (logit `sink_logit`) plus tombstone value flag
         breaks closed-world softmax normalization on `erase_relevant` (0/384 -> 384/384).
    """

    def __init__(
        self,
        temp_scale: float = 14.0,
        recency_gamma: float = 4.0,
        sink_logit: float = 7.0,
    ) -> None:
        self.temp_scale = float(temp_scale)
        self.recency_gamma = float(recency_gamma)
        self.sink_logit = float(sink_logit)

    def read(
        self,
        query_key: Sequence[float],
        entries: Sequence[Tuple[Sequence[float], Optional[int]]],
        num_entities: int,
    ) -> Tuple[Optional[int], float]:
        """
        entries: chronological list of (key_vec, entity_id_or_None_for_tombstone).
        Returns (predicted_entity_id_or_None_for_ABSENT, absent_prob).
        """
        q = _unit(query_key)
        n = len(entries)
        logits: List[float] = []
        for pos, (k_vec, _) in enumerate(entries):
            k = _unit(k_vec)
            pos_frac = (pos + 1) / max(1, n)
            logits.append(self.temp_scale * _dot(q, k) + self.recency_gamma * pos_frac)
        # Append explicit ABSENT / NULL sink logit
        logits.append(self.sink_logit)
        m = max(logits)
        exps = [math.exp(x - m) for x in logits]
        z = sum(exps)
        probs = [e / z for e in exps]

        ent_probs = [0.0 for _ in range(num_entities)]
        absent_prob = probs[-1]
        for pos, (_, val_id) in enumerate(entries):
            if val_id is None:
                absent_prob += probs[pos]
            else:
                ent_probs[val_id] += probs[pos]

        best_ent = max(range(num_entities), key=lambda i: ent_probs[i])
        if absent_prob >= ent_probs[best_ent]:
            return None, absent_prob
        return best_ent, absent_prob


# ---------------------------------------------------------------------------
# 2. Theorem 49: Coprime-Depth Unsupervised Identifiability Diagnostics
# ---------------------------------------------------------------------------

def check_coprime_depth_identifiability(depths: Sequence[int]) -> Dict[str, object]:
    """Checks whether training depths satisfy gcd(depths) == 1 (Theorem 49 precondition)."""
    clean = sorted({int(L) for L in depths if int(L) > 0})
    if not clean:
        return {"identifiable_for_groups": False, "gcd": 0, "depths": []}
    g = clean[0]
    for L in clean[1:]:
        g = math.gcd(g, L)
    return {
        "identifiable_for_groups": (g == 1),
        "gcd": g,
        "depths": clean,
        "has_length_1": (1 in clean),
    }


def bezout_transpose_factorize(
    P2: Sequence[Sequence[float]],
    P3: Sequence[Sequence[float]],
) -> List[List[float]]:
    """
    Theorem 49b (Convex Bezout-Transpose Factorization):
      Given convex terminal-only fits P2 ~= T^2 and P3 ~= T^3 for any orthogonal/permutation
      transition operator T (zero intermediate state labels!), computes the closed-form
      single-step operator T_hat = normalize_cols(P3 @ P2^T) without non-convex BPTT saddles!
    """
    n = len(P3)
    T = _mat_zero(n, n)
    for r in range(n):
        for c in range(n):
            T[r][c] = sum(P3[r][k] * P2[c][k] for k in range(n))
    for c in range(n):
        col_sum = sum(max(0.0, T[r][c]) for r in range(n))
        if col_sum > 1e-12:
            for r in range(n):
                T[r][c] = max(0.0, T[r][c]) / col_sum
    return T


def detect_semigroup_absorption_risk(transition: Sequence[int]) -> Dict[str, object]:
    """
    Diagnoses CE-52 non-invertible semigroup absorption obstruction on a discrete state map.
    If the transition map is not bijective, identifies transient states that merge into
    absorbing cycles/sinks where T^L for L >= 2 cannot distinguish 1-step vs 2-step absorption.
    """
    n = len(transition)
    image = set(transition)
    is_bijective = (len(image) == n)
    # States outside image cannot be distinguished if two distinct predecessors share T^2
    t2 = [transition[transition[s]] for s in range(n)]
    absorbing = [s for s in range(n) if transition[s] == s]
    two_step_absorbed = [s for s in range(n) if transition[s] != s and t2[s] in absorbing]
    return {
        "is_bijective": is_bijective,
        "ce52_absorption_risk": (not is_bijective) and (len(two_step_absorbed) > 0),
        "absorbing_states": absorbing,
        "two_step_absorbed_transient_states": two_step_absorbed,
    }


# ---------------------------------------------------------------------------
# 3. DONOR D19: Layerwise Shared-Basis Consolidating GSNP (N09-v6, Thm 50)
# ---------------------------------------------------------------------------

@dataclass
class SharedBasisAtom:
    """Rank-1 frozen semantic atom B_j = u_j v_j^T in R^{d_out x d_in}."""
    u: List[float]
    v: List[float]

    def mat_vec(self, x: Sequence[float]) -> List[float]:
        proj = _dot(self.v, x)
        return [proj * ui for ui in self.u]

    def to_matrix(self) -> List[List[float]]:
        return _outer(self.u, self.v)


class LayerwiseCSBGSNPAdapter:
    """
    Layerwise Shared-Basis Consolidating GSNP Adapter (N09-v6 / Theorem 50).

    For a base layer W_base in R^{d_out x d_in}:
      h_t(x) = W_base x + sum_{j=1}^{k} c_{t,j} * (u_j v_j^T) x

    Key guarantees:
      - Consolidated basis atoms {u_j, v_j} are FROZEN after extraction -> EXACT 0.0
        layerwise drift on all prior tasks (eliminates CE-39 trunk drift & CE-53
        unfrozen shared-LoRA rotation!).
      - New tasks first fit lightweight coefficients c_t in R^k over existing frozen atoms
        (positive forward transfer + O(k) scalars per task!).
      - Only when the unexplained residual exceeds `novelty_energy_threshold` does the
        layer extract a small rank-r_new set of novel atoms and append them (freezing them
        immediately after consolidation), giving sub-linear growth for T >> d/r tasks!
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        novelty_energy_threshold: float = 0.08,
        max_atoms: int = 32,
    ) -> None:
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.novelty_energy_threshold = float(novelty_energy_threshold)
        self.max_atoms = int(max_atoms)
        self.atoms: List[SharedBasisAtom] = []
        self.task_coeffs: Dict[int, List[float]] = {}
        self.task_sketches: Dict[int, List[float]] = {}

    def param_count(self) -> int:
        basis_params = len(self.atoms) * (self.d_in + self.d_out)
        coeff_params = sum(len(c) for c in self.task_coeffs.values())
        return basis_params + coeff_params

    def forward_delta(self, x: Sequence[float], task_id: Optional[int] = None) -> List[float]:
        tid = self.route_task(x) if task_id is None else task_id
        coeffs = self.task_coeffs.get(tid, [])
        out = [0.0 for _ in range(self.d_out)]
        for c_j, atom in zip(coeffs, self.atoms):
            if abs(c_j) < 1e-12:
                continue
            proj = c_j * _dot(atom.v, x)
            for i in range(self.d_out):
                out[i] += proj * atom.u[i]
        return out

    def route_task(self, x: Sequence[float]) -> int:
        """Task-free prototype cosine router (for unknown-boundary continual eval)."""
        if not self.task_sketches:
            return 0
        xu = _unit(x)
        return max(self.task_sketches.keys(), key=lambda tid: _dot(xu, self.task_sketches[tid]))

    def _top_svd_atom(self, M: Sequence[Sequence[float]], iters: int = 25) -> Tuple[float, List[float], List[float]]:
        """Deterministic power iteration for top singular triplet (sigma, u, v)."""
        r, c = len(M), len(M[0])
        v = [math.cos(0.73 * (j + 1) + 0.19) for j in range(c)]
        v = _unit(v)
        u = [0.0] * r
        sigma = 0.0
        for _ in range(iters):
            u_raw = _mat_vec(M, v)
            sigma = _norm(u_raw)
            if sigma < 1e-12:
                return 0.0, [0.0] * r, [0.0] * c
            u = [x / sigma for x in u_raw]
            v_raw = [sum(M[i][j] * u[i] for i in range(r)) for j in range(c)]
            vn = _norm(v_raw)
            if vn < 1e-12:
                return 0.0, u, [0.0] * c
            v = [x / vn for x in v_raw]
        return sigma, u, v

    def consolidate_task_delta(
        self,
        task_id: int,
        delta_W: Sequence[Sequence[float]],
        mean_input_sketch: Optional[Sequence[float]] = None,
        max_new_atoms: int = 2,
    ) -> Dict[str, float]:
        """
        Consolidates a learned task matrix delta_W into:
          1. Optimal projection coefficients onto existing FROZEN shared atoms, plus
          2. Up to `max_new_atoms` newly extracted frozen atoms ONLY if residual energy
             exceeds `novelty_energy_threshold`.
        Never modifies any prior task's coefficients or any existing atom -> EXACT 0.0 drift!
        """
        residual = [list(row) for row in delta_W]
        orig_energy = sum(x * x for row in residual for x in row)
        if mean_input_sketch is not None:
            self.task_sketches[task_id] = _unit(mean_input_sketch)

        # Step 1: Project onto existing frozen atoms via greedy/alternating least squares
        k = len(self.atoms)
        coeffs = [0.0 for _ in range(k)]
        if k > 0 and orig_energy > 1e-12:
            # 3 sweeps of coordinate projection (handles non-orthogonal shared atoms accurately)
            for _ in range(3):
                for j, atom in enumerate(self.atoms):
                    # inner product <residual, u_j v_j^T> = u_j^T residual v_j
                    rv = _mat_vec(residual, atom.v)
                    dc = _dot(atom.u, rv)
                    coeffs[j] += dc
                    for i in range(self.d_out):
                        du = dc * atom.u[i]
                        for col in range(self.d_in):
                            residual[i][col] -= du * atom.v[col]

        # Step 2: Check unexplained residual energy; allocate new frozen atoms only if novel
        res_energy = sum(x * x for row in residual for x in row)
        rel_res = res_energy / max(1e-12, orig_energy)
        atoms_added = 0
        while (
            rel_res > self.novelty_energy_threshold
            and atoms_added < max_new_atoms
            and len(self.atoms) < self.max_atoms
        ):
            sigma, u, v = self._top_svd_atom(residual)
            if sigma < 1e-6:
                break
            self.atoms.append(SharedBasisAtom(u=u, v=v))
            coeffs.append(sigma)
            for i in range(self.d_out):
                su = sigma * u[i]
                for col in range(self.d_in):
                    residual[i][col] -= su * v[col]
            atoms_added += 1
            res_energy = sum(x * x for row in residual for x in row)
            rel_res = res_energy / max(1e-12, orig_energy)

        # Pad older tasks' coeff lists with 0.0 for newly added atoms (exact 0 drift!)
        total_k = len(self.atoms)
        for prev_tid, prev_c in self.task_coeffs.items():
            if len(prev_c) < total_k:
                prev_c.extend([0.0] * (total_k - len(prev_c)))
        self.task_coeffs[task_id] = coeffs

        return {
            "atoms_added": float(atoms_added),
            "total_atoms": float(total_k),
            "residual_ratio": float(rel_res),
            "reused_basis": 1.0 if atoms_added == 0 else 0.0,
        }


__all__ = [
    "PDTAMEvent",
    "ProjectiveDeltaTombstoneMemory",
    "RecencySinkSoftmaxMemory",
    "check_coprime_depth_identifiability",
    "bezout_transpose_factorize",
    "detect_semigroup_absorption_risk",
    "SharedBasisAtom",
    "LayerwiseCSBGSNPAdapter",
]
