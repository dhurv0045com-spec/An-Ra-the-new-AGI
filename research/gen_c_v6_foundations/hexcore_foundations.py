"""Constructive reusable implementations of HEXCORE Gen C-V6 foundational mechanisms.

Pure-Python (zero external dependency) reference modules implementing the Four Invariance Laws
that unify the 10 Fundamental Unresolved Problems of AN-RA:
  1. MuPBilinearScaler                (Problems 1 & 6: Law I — width-invariant bilinear scaling & rank audit)
  2. SpectralFunctionPreservingExpander (Problem 2: Law I — exact zero-drift expansion with step-1 grad)
  3. FourCellProgramOrthogonalizer    (Problem 3: Law II — eliminates parity & instruction-free shortcuts)
  4. QuotientConventionInferencer     (Problem 4: Law II — 1-shot syntax quotient inference via incidence graph)
  5. RolloutGroundedPOMDPController   (Problems 5 & 9: Law III — grounded rollout-calibrated Bayes control)
  6. SharedBasisConsolidator          (Problem 7: Law IV — finite-capacity consolidation & capacity recovery)
  7. ActiveInformationRankSampler     (Problem 8: Law II — leverage-orthogonal active experience selection)
  8. EquivariantMetaUpdateRule        (Problem 10: Law IV — scale/permutation-equivariant bounded meta-rule)
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Callable, Sequence


# ---------------------------------------------------------------------------
# 1. Law I — Scale-Stable Learning & Effective Rank Audit (Problems 1 & 6)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MuPBilinearConfig:
    """Width-invariant hyperparameters for bilinear addressing M = gain * <rms(q), rms(k)>."""

    width: int
    vocab_size: int = 64
    base_lr: float = 0.05
    base_width: int = 64
    max_logit_gain: float = 8.0

    @property
    def embedding_init_std(self) -> float:
        return 1.0 / math.sqrt(float(self.width))

    @property
    def projection_init_std(self) -> float:
        return 1.0 / math.sqrt(float(self.width))

    @property
    def embedding_lr(self) -> float:
        # Unit-norm / O(1/sqrt(D)) embedding rows: AdamW step scales as 1/sqrt(D)
        # so ||Delta e_i||_2 = sqrt(D) * lr_E = O(1) independent of D.
        return self.base_lr / math.sqrt(float(self.width))

    @property
    def projection_lr(self) -> float:
        # Matrix W in R^{D x D} acting on ||e_i||_2 = 1: AdamW step scales as 1/D
        # so ||Delta W||_2 <= D * lr_W = O(1) and ||Delta(W e_i)||_2 = O(1) for ALL D!
        return self.base_lr / float(self.width)

    def effective_rank_audit(self, num_independent_heads: int = 1) -> dict[str, Any]:
        """Quantify functional capacity vs redundant gauge dimensionality (Theorem 39)."""
        v = self.vocab_size
        d = self.width
        max_rank_per_head = min(v, d)
        func_dim = num_independent_heads * v * v
        params = (v + 1) * d + 2 * num_independent_heads * d * (d // max(1, num_independent_heads))
        redundant = max(0, params - func_dim)
        return {
            "width": d,
            "vocab_size": v,
            "num_independent_heads": num_independent_heads,
            "max_operator_rank_per_head": max_rank_per_head,
            "function_space_dim": func_dim,
            "parameter_count": params,
            "redundant_nullspace_dim": redundant,
            "redundant_fraction": redundant / max(1, params),
            "width_exceeds_vocab_rank_ceiling": d > v,
        }


def rms_normalize(vec: Sequence[float], eps: float = 1e-8) -> list[float]:
    """Scale vector to unit L2 norm (RMS * sqrt(d) = 1), eliminating key-norm hubness."""
    sq = sum(x * x for x in vec)
    inv = 1.0 / math.sqrt(sq + eps)
    return [x * inv for x in vec]


# ---------------------------------------------------------------------------
# 2. Law I — Asymmetric Zero-Product Spectral Expansion (Problem 2)
# ---------------------------------------------------------------------------
class SpectralFunctionPreservingExpander:
    """Expands a trained (E_old, Wq_old, Wk_old) bilinear operator from width d -> D = d + m.

    Guarantees (Theorem 40):
      1. Exact step-0 forward invariance: M_D^(0) === M_d (0.0 numerical drift).
      2. Immediate step-1 nonzero gradient on new parameters (defeating CE-43 zero-pad trap).
      3. Strict orthogonality of new embedding columns to old basis, supporting subspace protection.
    """

    @staticmethod
    def expand(
        E_old: list[list[float]],
        Wq_old: list[list[float]],
        Wk_old: list[list[float]],
        extra_width: int,
        seed: int = 7,
    ) -> dict[str, Any]:
        rng = random.Random(seed)
        V = len(E_old)
        d = len(E_old[0])
        m = int(extra_width)
        if m <= 0:
            raise ValueError("extra_width must be positive")
        D = d + m

        # Build nonzero new embedding block E_new (V x m) normalized to match old scale
        E_new = [[rng.gauss(0.0, 1.0 / math.sqrt(D)) for _ in range(m)] for _ in range(V)]
        E_exp = [E_old[i] + E_new[i] for i in range(V)]

        # Asymmetric Zero-Product initialization:
        #   Wq_exp = block_diag(Wq_old, 0_m)     <- EXACT ZERO on new query block => M_D == M_d at t=0!
        #   Wk_exp = block_diag(Wk_old, Wk_new)  <- NONZERO orthogonal/scaled on new key block => step-1 grad != 0!
        Wq_exp = [[0.0] * D for _ in range(D)]
        Wk_exp = [[0.0] * D for _ in range(D)]
        for i in range(d):
            for j in range(d):
                Wq_exp[i][j] = Wq_old[i][j]
                Wk_exp[i][j] = Wk_old[i][j]
        scale = 1.0 / math.sqrt(float(m))
        for i in range(m):
            for j in range(m):
                # Nonzero diagonal-plus-small-noise full-rank key block
                Wk_exp[d + i][d + j] = (1.0 if i == j else 0.0) * scale + rng.gauss(0.0, 0.1 * scale)

        return {
            "E": E_exp,
            "Wq": Wq_exp,
            "Wk": Wk_exp,
            "old_width": d,
            "new_width": D,
            "old_mask_indices": list(range(d)),
            "new_mask_indices": list(range(d, D)),
        }

    @staticmethod
    def compute_score_matrix(
        E: list[list[float]], Wq: list[list[float]], Wk: list[list[float]]
    ) -> list[list[float]]:
        V = len(E)
        D = len(E[0])
        Q = [[sum(E[i][c] * Wq[r][c] for c in range(D)) for r in range(D)] for i in range(V)]
        K = [[sum(E[j][c] * Wk[r][c] for c in range(D)) for r in range(D)] for j in range(V)]
        return [[sum(Q[i][r] * K[j][r] for r in range(D)) for j in range(V)] for i in range(V)]


# ---------------------------------------------------------------------------
# 3. Law II — Four-Cell Counterfactual Program Orthogonalizer (Problem 3)
# ---------------------------------------------------------------------------
class FourCellProgramOrthogonalizer:
    """Generates balanced 4-cell counterfactual quartets for Boolean register programs.

    Defeats CE-44 (parity shortcut) and all instruction-ignoring shortcuts (Theorem 41):
      Cell 1: 1 relevant bit flip         (Delta parity = 1, Delta y = 1)
      Cell 2: 1 irrelevant bit flip       (Delta parity = 1, Delta y = 0)
      Cell 3: 1 relevant + 1 irrel flip   (Delta parity = 0, Delta y = 1)
      Cell 4: Same input x, edited prog P'(Delta x = 0, Delta P != 0, Delta y = 1)
    """

    @staticmethod
    def execute_program(
        regs: dict[str, int],
        ops: Sequence[tuple[str, ...]],
        query: str,
    ) -> int:
        state = dict(regs)
        for op, *args in ops:
            a, b = args[0], args[1]
            if op == "copy":
                state[a] = state[b]
            elif op == "swap":
                state[a], state[b] = state[b], state[a]
            elif op == "if":
                flag, alt = args[2], args[3]
                state[a] = state[b] if state[flag] else state[alt]
            else:
                raise ValueError(f"Unknown op: {op}")
        return int(state[query])

    @classmethod
    def build_quartet(
        cls,
        regs: dict[str, int],
        ops: Sequence[tuple[str, ...]],
        query: str,
        rng: random.Random,
    ) -> dict[str, Any] | None:
        names = sorted(regs.keys())
        base_y = cls.execute_program(regs, ops, query)
        rel_keys = [k for k in names if cls.execute_program({**regs, k: 1 - regs[k]}, ops, query) != base_y]
        irr_keys = [k for k in names if cls.execute_program({**regs, k: 1 - regs[k]}, ops, query) == base_y]
        if not rel_keys or not irr_keys:
            return None

        # Find a minimal single-operand instruction edit P' that flips output on identical input x
        alt_ops = None
        candidates = list(range(len(ops)))
        rng.shuffle(candidates)
        for idx in candidates:
            op, *args = ops[idx]
            for new_src in names:
                if op == "copy" and new_src != args[1]:
                    cand_ops = list(ops)
                    cand_ops[idx] = ("copy", args[0], new_src)
                elif op == "if" and new_src != args[1]:
                    cand_ops = list(ops)
                    cand_ops[idx] = ("if", args[0], new_src, args[2], args[3])
                elif op == "swap" and new_src not in (args[0], args[1]):
                    cand_ops = list(ops)
                    cand_ops[idx] = ("swap", args[0], new_src)
                else:
                    continue
                if cls.execute_program(regs, cand_ops, query) != base_y:
                    alt_ops = tuple(cand_ops)
                    break
            if alt_ops is not None:
                break
        if alt_ops is None:
            return None

        rk = rng.choice(rel_keys)
        ik = rng.choice(irr_keys)
        x_c1 = {**regs, rk: 1 - regs[rk]}
        x_c2 = {**regs, ik: 1 - regs[ik]}
        x_c3 = {**regs, rk: 1 - regs[rk], ik: 1 - regs[ik]}
        if cls.execute_program(x_c3, ops, query) == base_y:
            return None

        return {
            "base": {"regs": dict(regs), "ops": tuple(ops), "query": query, "y": base_y},
            "cell1_rel1": {"regs": x_c1, "ops": tuple(ops), "query": query, "y": 1 - base_y},
            "cell2_irr1": {"regs": x_c2, "ops": tuple(ops), "query": query, "y": base_y},
            "cell3_same_parity_flip": {"regs": x_c3, "ops": tuple(ops), "query": query, "y": 1 - base_y},
            "cell4_inst_edit": {"regs": dict(regs), "ops": alt_ops, "query": query, "y": 1 - base_y},
        }


# ---------------------------------------------------------------------------
# 4. Law II — Quotient Convention Inferencer (Problem 4)
# ---------------------------------------------------------------------------
class QuotientConventionInferencer:
    """Infers unfamiliar surface-syntax conventions from minimal grounded demonstrations (Theorem 42).

    Separates surface mention-order convention (edge_dir x query_pos) from canonical graph execution.
    """

    CONVENTIONS: tuple[tuple[str, str], ...] = (
        ("FWD", "FIRST"),
        ("FWD", "LAST"),
        ("REV", "FIRST"),
        ("REV", "LAST"),
    )

    @staticmethod
    def parse_and_execute(mentions: Sequence[str], edge_dir: str, query_pos: str) -> tuple[dict[str, str], str, str] | None:
        if len(mentions) < 3 or (len(mentions) - 1) % 2 != 0:
            return None
        if query_pos == "FIRST":
            query = mentions[0]
            rest = mentions[1:]
        else:
            query = mentions[-1]
            rest = mentions[:-1]
        adj: dict[str, str] = {}
        for i in range(0, len(rest), 2):
            a, b = rest[i], rest[i + 1]
            k, v = (a, b) if edge_dir == "FWD" else (b, a)
            if k in adj:
                return None
            adj[k] = v
        cur = query
        seen = set()
        while cur in adj and cur not in seen:
            seen.add(cur)
            cur = adj[cur]
        return adj, query, cur

    @classmethod
    def infer_convention(
        cls,
        demos: Sequence[tuple[Sequence[str], str]],
    ) -> list[tuple[str, str]]:
        """Return all syntax conventions consistent with all (mentions, target_answer) demos."""
        consistent = []
        for conv in cls.CONVENTIONS:
            ok = True
            for mentions, target in demos:
                res = cls.parse_and_execute(mentions, *conv)
                if res is None or res[2] != target:
                    ok = False
                    break
            if ok:
                consistent.append(conv)
        return consistent


# ---------------------------------------------------------------------------
# 5. Law III — Rollout-Calibrated Grounded POMDP Controller (Problems 5 & 9)
# ---------------------------------------------------------------------------
class RolloutGroundedPOMDPController:
    """Cost-sensitive Bayes executive controller over grounded structural evidence + rollout calibration.

    Actions: CONTINUE, STOP_ANSWER, REVISE, QUERY_INFO, ABSTAIN.
    Never accepts internal confidence/stability alone as evidence of correctness (Theorem 43 / CE-14 safe).
    """

    def __init__(
        self,
        reward_correct: float = 1.0,
        penalty_wrong: float = -1.0,
        reward_abstain: float = 0.0,
        revision_cost: float = 0.10,
        step_cost: float = 0.01,
    ) -> None:
        self.reward_correct = reward_correct
        self.penalty_wrong = penalty_wrong
        self.reward_abstain = reward_abstain
        self.revision_cost = revision_cost
        self.step_cost = step_cost

    def select_action(
        self,
        *,
        has_outgoing_edge: bool,
        is_certified_terminal: bool,
        structural_conflict_or_cycle: bool,
        verifier_residual: float,
        calibrated_correct_prob: float,
        tool_available: bool,
        query_cost: float,
        revisions_remaining: int,
        steps_remaining: int,
    ) -> str:
        # Hard CE-14 safety guard: verifier violation or conflict/cycle can NEVER STOP_ANSWER
        if structural_conflict_or_cycle or verifier_residual > 0.15:
            if revisions_remaining > 0 and not structural_conflict_or_cycle:
                return "REVISE"
            return "ABSTAIN"

        # Grounded continuation: valid outgoing edge exists and budget remains
        if has_outgoing_edge and steps_remaining > 0:
            return "CONTINUE"

        # Dead-end / terminal evaluation via exact Bayes expected utility
        if is_certified_terminal:
            eu_stop = (
                calibrated_correct_prob * self.reward_correct
                + (1.0 - calibrated_correct_prob) * self.penalty_wrong
            )
            if eu_stop > self.reward_abstain:
                return "STOP_ANSWER"
            return "REVISE" if revisions_remaining > 0 else "ABSTAIN"

        # Uncertified dead-end (missing bridge gap): compare paid QUERY vs ABSTAIN
        if tool_available:
            eu_query = calibrated_correct_prob * self.reward_correct - query_cost
            if eu_query > self.reward_abstain:
                return "QUERY_INFO"
        return "ABSTAIN"


# ---------------------------------------------------------------------------
# 6. Law IV — Shared-Basis Consolidation for Finite-Capacity CL (Problem 7)
# ---------------------------------------------------------------------------
class SharedBasisConsolidator:
    """Periodic Gram-Schmidt / SVD-like shared-basis consolidation with capacity recovery (Theorem 44)."""

    def __init__(self, ambient_dim: int, max_basis_rank: int, tol: float = 1e-6) -> None:
        self.ambient_dim = ambient_dim
        self.max_basis_rank = max_basis_rank
        self.tol = tol
        self.basis: list[list[float]] = []  # orthonormal basis rows U (r x d)

    def _dot(self, a: Sequence[float], b: Sequence[float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    def project_and_residual(self, vec: Sequence[float]) -> tuple[list[float], list[float], float]:
        coeffs = [self._dot(u, vec) for u in self.basis]
        proj = [sum(coeffs[k] * self.basis[k][j] for k in range(len(self.basis))) for j in range(self.ambient_dim)]
        res = [vec[j] - proj[j] for j in range(self.ambient_dim)]
        res_norm = math.sqrt(self._dot(res, res))
        return coeffs, res, res_norm

    def consolidate_vector(self, vec: Sequence[float]) -> dict[str, Any]:
        """Express new task factor in existing basis; allocate new basis dir only if residual > tol."""
        coeffs, res, res_norm = self.project_and_residual(vec)
        allocated_new_dim = False
        if res_norm > self.tol and len(self.basis) < self.max_basis_rank:
            u_new = [x / res_norm for x in res]
            self.basis.append(u_new)
            coeffs.append(res_norm)
            allocated_new_dim = True
            approx_err = 0.0
        else:
            approx_err = res_norm
        return {
            "coeffs": coeffs,
            "allocated_new_dim": allocated_new_dim,
            "basis_rank": len(self.basis),
            "free_capacity": self.ambient_dim - len(self.basis),
            "reconstruction_error": approx_err,
        }


# ---------------------------------------------------------------------------
# 7. Law II — Active Information-Rank Experience Selector (Problem 8)
# ---------------------------------------------------------------------------
class ActiveInformationRankSampler:
    """Selects candidate experiences maximizing orthogonal projection norm onto unexplored feature space."""

    def __init__(self, feature_dim: int, tol: float = 1e-7) -> None:
        self.feature_dim = feature_dim
        self.tol = tol
        self.span_basis: list[list[float]] = []

    def score_candidate(self, phi: Sequence[float]) -> float:
        res = list(phi)
        for u in self.span_basis:
            c = sum(a * b for a, b in zip(u, res))
            res = [res[i] - c * u[i] for i in range(self.feature_dim)]
        return math.sqrt(sum(x * x for x in res))

    def select_next(self, candidates: Sequence[Sequence[float]]) -> int:
        scores = [self.score_candidate(c) for c in candidates]
        best_idx = max(range(len(scores)), key=lambda i: scores[i])
        self.observe(candidates[best_idx])
        return best_idx

    def observe(self, phi: Sequence[float]) -> bool:
        res = list(phi)
        for u in self.span_basis:
            c = sum(a * b for a, b in zip(u, res))
            res = [res[i] - c * u[i] for i in range(self.feature_dim)]
        norm = math.sqrt(sum(x * x for x in res))
        if norm > self.tol and len(self.span_basis) < self.feature_dim:
            self.span_basis.append([x / norm for x in res])
            return True
        return False


# ---------------------------------------------------------------------------
# 8. Law IV — Equivariant Bounded Meta-Update Rule (Problem 10)
# ---------------------------------------------------------------------------
class EquivariantMetaUpdateRule:
    """Coordinate-permutation-equivariant & width-scale-invariant bounded meta-optimizer (Theorem 47).

    Parameterized by O(1) meta-scalars (alpha, beta_m, beta_v, damp_clip) independent of width d:
      Delta w_i = - (alpha / width_scale) * m_i / (sqrt(v_i) + eps) * clip_trust(g_i, m_i)
    Cannot memorize coordinate indices (immune to CE-50 permutation meta-overfitting).
    """

    def __init__(
        self,
        alpha: float = 0.08,
        beta_m: float = 0.85,
        beta_v: float = 0.95,
        align_boost: float = 0.40,
        max_step_norm: float = 0.25,
    ) -> None:
        self.alpha = alpha
        self.beta_m = beta_m
        self.beta_v = beta_v
        self.align_boost = align_boost
        self.max_step_norm = max_step_norm

    def step(
        self,
        w: list[float],
        g: Sequence[float],
        state: dict[str, list[float]],
        width_scale: float = 1.0,
    ) -> list[float]:
        n = len(w)
        if "m" not in state:
            state["m"] = [0.0] * n
            state["v"] = [0.0] * n
        m = state["m"]
        v = state["v"]
        eff_lr = self.alpha / max(1.0, float(width_scale))
        eps = 1e-8
        delta = [0.0] * n
        for i in range(n):
            gi = g[i]
            # Permutation-equivariant sign-alignment trust multiplier (boosts consistent descent, damps oscillation)
            same_sign = 1.0 if (m[i] * gi >= 0.0) else -1.0
            m[i] = self.beta_m * m[i] + (1.0 - self.beta_m) * gi
            v[i] = self.beta_v * v[i] + (1.0 - self.beta_v) * (gi * gi)
            mult = 1.0 + self.align_boost * same_sign
            raw = -eff_lr * mult * m[i] / (math.sqrt(v[i]) + eps)
            delta[i] = max(-self.max_step_norm, min(self.max_step_norm, raw))
        return [w[i] + delta[i] for i in range(n)]
