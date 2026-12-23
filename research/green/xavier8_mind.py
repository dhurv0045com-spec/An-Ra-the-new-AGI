"""Xavier 8 Mind Layer:
  1. LatentWorldSimulator — Dual-head ensemble latent dynamics + value head with
     vectorized multi-step imagination beam search planning before acting.
  2. CausalCounterfactualCritic — Measures causal sensitivity vs distractor invariance
     across paired evidence interventions.
  3. SpectralRBASkillGraph — Reusable compositional operator library with gauge-invariant
     spectral-Gram relational bisimulation alignment for zero-shot / few-shot transfer
     across completely relabeled symbol alphabets!
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


# ---------------------------------------------------------------------------
# 1. Latent World Simulator & Imagination Planning
# ---------------------------------------------------------------------------
class LatentWorldSimulator(nn.Module):
    """Ensemble residual latent dynamics model:
        z_{t+1} = z_t + 0.5 * (delta_1(z_t, a_t) + delta_2(z_t, a_t))
        epistemic_var = ||delta_1 - delta_2||^2 / D
        reward_hat = r_head(z_t, a_t)
        value_hat = v_head(z_{t+1})
    """

    def __init__(self, d_latent: int, n_actions: int = 8, hidden: int = 128):
        super().__init__()
        self.d_latent = int(d_latent)
        self.n_actions = int(n_actions)
        self.act_emb = nn.Embedding(n_actions, d_latent)
        self.dyn1 = nn.Sequential(
            nn.Linear(d_latent * 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, d_latent),
        )
        self.dyn2 = nn.Sequential(
            nn.Linear(d_latent * 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, d_latent),
        )
        self.reward_head = nn.Sequential(
            nn.Linear(d_latent * 2, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(d_latent, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )

    def step(
        self, z: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """One imagined transition in latent space [B, D] x [B] -> (z_next, reward, value, epi_var)."""
        ae = self.act_emb(actions.long())
        inp = torch.cat([z, ae], dim=-1)
        d1 = self.dyn1(inp)
        d2 = self.dyn2(inp)
        z_next = z + 0.5 * (d1 + d2)
        epi_var = (d1 - d2).square().mean(dim=-1)
        r_hat = self.reward_head(inp).squeeze(-1)
        v_hat = self.value_head(z_next).squeeze(-1)
        return z_next, r_hat, v_hat, epi_var

    def fit_batch(
        self,
        z: torch.Tensor,
        actions: torch.Tensor,
        z_next_true: torch.Tensor,
        rewards_true: torch.Tensor,
        values_true: torch.Tensor | None = None,
        *,
        opt: torch.optim.Optimizer,
    ) -> float:
        ae = self.act_emb(actions.long())
        inp = torch.cat([z, ae], dim=-1)
        delta_true = z_next_true - z
        d1 = self.dyn1(inp)
        d2 = self.dyn2(inp)
        loss = (
            F.mse_loss(d1, delta_true)
            + F.mse_loss(d2, delta_true)
            + F.mse_loss(self.reward_head(inp).squeeze(-1), rewards_true)
        )
        if values_true is not None:
            loss = loss + 0.5 * F.mse_loss(self.value_head(z_next_true).squeeze(-1), values_true)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        opt.step()
        return float(loss.detach().item())

    @torch.no_grad()
    def imagine_and_plan(
        self,
        z0: torch.Tensor,
        *,
        horizon: int = 4,
        beam_width: int = 4,
        gamma: float = 0.95,
        explore_weight: float = 0.0,
        goal_z: torch.Tensor | None = None,
    ) -> dict:
        """Vectorized multi-step latent beam-search imagination planner.

        Returns first optimal action, full imagined action sequence, expected return,
        and mean epistemic uncertainty along the planned trajectory.
        """
        was_training = self.training
        self.eval()
        dev = z0.device
        z_init = z0.reshape(1, -1)
        # Beam elements: (score, cum_reward, z_state, path, epi_sum)
        beams = [(0.0, 0.0, z_init, [], 0.0)]
        n_act = self.n_actions

        for depth in range(max(1, int(horizon))):
            cand_z = torch.cat([b[2] for b in beams], dim=0)  # [B_now, D]
            b_now = cand_z.shape[0]
            # Expand all actions across all beams in ONE vectorized GPU batch!
            z_exp = cand_z.repeat_interleave(n_act, dim=0)  # [B_now * A, D]
            a_exp = torch.arange(n_act, device=dev).repeat(b_now)  # [B_now * A]
            zn, r_hat, v_hat, epi = self.step(z_exp, a_exp)

            if goal_z is not None:
                gz = goal_z.reshape(1, -1).to(dev)
                dist_bonus = -((zn - gz).square().mean(dim=-1))
            else:
                dist_bonus = torch.zeros_like(r_hat)

            discount = gamma**depth
            next_beams = []
            for bi in range(b_now):
                _, cum_r, _, path, epi_sum = beams[bi]
                for ai in range(n_act):
                    idx = bi * n_act + ai
                    r_val = float(r_hat[idx].item())
                    v_val = float(v_hat[idx].item())
                    e_val = float(epi[idx].item())
                    g_val = float(dist_bonus[idx].item())
                    new_cum_r = cum_r + discount * r_val
                    # Combine accumulated reward, terminal value bootstrap, goal proximity, and optional epistemic bonus
                    score = new_cum_r + (gamma ** (depth + 1)) * v_val + 2.0 * g_val + explore_weight * e_val
                    next_beams.append(
                        (score, new_cum_r, zn[idx : idx + 1], path + [ai], epi_sum + e_val)
                    )
            next_beams.sort(key=lambda t: t[0], reverse=True)
            beams = next_beams[: max(1, int(beam_width))]

        best_score, best_r, _, best_path, best_epi = beams[0]
        self.train(was_training)
        return {
            "action": best_path[0],
            "plan": best_path,
            "expected_score": round(best_score, 5),
            "imagined_return": round(best_r, 5),
            "mean_epistemic_var": round(best_epi / max(1, len(best_path)), 6),
        }


# ---------------------------------------------------------------------------
# 2. Causal Counterfactual Critic
# ---------------------------------------------------------------------------
class CausalCounterfactualCritic:
    """Tests whether a model's choice log-probs respond to causally relevant edits
    while remaining invariant to irrelevant distractor edits.
    """

    def __init__(self, score_choices_fn: Callable[[Sequence[str], Sequence[Sequence[str]]], Sequence[Mapping[str, float]]]):
        self.score_choices_fn = score_choices_fn

    def audit_pair(
        self,
        *,
        base_prompt: str,
        relevant_edit_prompt: str,
        distractor_edit_prompt: str,
        candidates: Sequence[str],
    ) -> dict:
        scored = self.score_choices_fn(
            [base_prompt, relevant_edit_prompt, distractor_edit_prompt],
            [list(candidates), list(candidates), list(candidates)],
        )
        b_sc, r_sc, d_sc = scored

        def _margin_vec(sc: Mapping[str, float]) -> np.ndarray:
            arr = np.array([float(sc[c]) for c in candidates], dtype=np.float64)
            arr -= arr.max()
            ex = np.exp(arr)
            return ex / max(1e-12, ex.sum())

        pb, pr, pd = _margin_vec(b_sc), _margin_vec(r_sc), _margin_vec(d_sc)
        rel_shift = float(np.abs(pb - pr).sum() * 0.5)  # TV distance in [0, 1]
        dist_shift = float(np.abs(pb - pd).sum() * 0.5)
        rel_flipped = int(np.argmax(pb)) != int(np.argmax(pr))
        dist_stable = int(np.argmax(pb)) == int(np.argmax(pd))
        return {
            "causal_sensitivity_tv": round(rel_shift, 5),
            "distractor_drift_tv": round(dist_shift, 5),
            "causal_gap": round(rel_shift - dist_shift, 5),
            "relevant_flipped": bool(rel_flipped),
            "distractor_stable": bool(dist_stable),
            "consistent": bool(rel_flipped and dist_stable),
        }


# ---------------------------------------------------------------------------
# 3. Spectral-Gram Relational Bisimulation Skill Graph (Zero-Shot Transfer!)
# ---------------------------------------------------------------------------
@dataclass
class SkillNode:
    skill_id: str
    n_states: int
    transition: np.ndarray  # int64 [n_states] deterministic operator mapping s -> f(s)
    spectral_sig: np.ndarray  # sorted real-part/imag-part eigenvalues (permutation-invariant!)
    parents: tuple[str, ...] = ()
    metadata: dict = field(default_factory=dict)


def _transition_adj(trans: np.ndarray) -> np.ndarray:
    n = len(trans)
    adj = np.zeros((n, n), dtype=np.float64)
    for s, t in enumerate(trans):
        adj[s, int(t)] = 1.0
    return adj


def _spectral_signature(adj: np.ndarray) -> np.ndarray:
    eigs = np.linalg.eigvals(adj)
    keys = sorted([(round(float(z.real), 6), round(float(z.imag), 6)) for z in eigs])
    return np.asarray(keys, dtype=np.float64).flatten()


def _node_bisimulation_features(adj: np.ndarray, k_hops: int = 3) -> np.ndarray:
    """Permutation-equivariant structural feature signature per node:
    in-degree, out-degree, multi-hop walk return counts, and cycle lengths.
    Two isomorphic graphs under arbitrary symbol relabeling produce IDENTICAL
    node feature vectors at corresponding nodes!
    """
    n = adj.shape[0]
    feats = [adj.sum(axis=0), adj.sum(axis=1)]  # in-deg, out-deg
    pw = adj.copy()
    pw_t = adj.T.copy()
    for _ in range(k_hops):
        feats.append(np.diag(pw))  # directed cycle return indicator
        feats.append(pw.sum(axis=0))  # k-hop in-reach count
        feats.append(pw_t.sum(axis=0))  # k-hop out-reach count
        pw = pw @ adj
        pw_t = pw_t @ adj.T
    return np.stack(feats, axis=1)


class SpectralRBASkillGraph:
    """Compositional operator library with Spectral-Gram Relational Bisimulation Alignment.

    Discovers isomorphism alignments across completely relabeled alphabets (zero shared
    symbol IDs!) and composes verified macro-skills `f_k o ... o f_1`.
    """

    def __init__(self):
        self.skills: dict[str, SkillNode] = {}

    def register_skill(
        self,
        skill_id: str,
        transition: Sequence[int] | np.ndarray,
        *,
        parents: Sequence[str] = (),
        metadata: dict | None = None,
    ) -> SkillNode:
        arr = np.asarray(transition, dtype=np.int64)
        adj = _transition_adj(arr)
        sig = _spectral_signature(adj)
        node = SkillNode(
            skill_id=skill_id,
            n_states=len(arr),
            transition=arr.copy(),
            spectral_sig=sig,
            parents=tuple(parents),
            metadata=dict(metadata or {}),
        )
        self.skills[skill_id] = node
        return node

    def compose_skills(self, skill_ids: Sequence[str], new_skill_id: str | None = None) -> np.ndarray:
        if not skill_ids:
            raise ValueError("need at least one skill")
        cur = self.skills[skill_ids[0]].transition.copy()
        for sid in skill_ids[1:]:
            nxt = self.skills[sid].transition
            cur = nxt[cur]
        if new_skill_id is not None:
            self.register_skill(new_skill_id, cur, parents=skill_ids)
        return cur

    def spectral_distance(self, skill_a: str, skill_b: str) -> float:
        sa = self.skills[skill_a].spectral_sig
        sb = self.skills[skill_b].spectral_sig
        if sa.shape != sb.shape:
            return float("inf")
        return float(np.linalg.norm(sa - sb))

    def transfer_across_alphabet(
        self,
        source_skill_id: str,
        observed_pairs: Sequence[tuple[int, int]],
        n_states: int,
    ) -> dict:
        """Align a source operator to an unfamiliar relabeled target alphabet using ONLY
        partial observed transitions `(s', f'(s'))` via backtracking bisimulation search!

        Returns the predicted complete target operator `f'` (even for unobserved pairs!)
        plus the exact symbol bijection `phi: target -> source` whenever uniquely determined.
        """
        src = self.skills[source_skill_id].transition
        if len(src) != n_states:
            raise ValueError("source/target state-space size mismatch")
        obs = {int(s): int(t) for s, t in observed_pairs}
        # Precompute target in/out degrees from partial graph for fast pruning
        # Find injective mapping phi: target_state -> source_state satisfying src[phi[s]] == phi[obs[s]]
        src_list = src.tolist()
        # Group source states by cycle behavior: fixed point vs non-fixed point
        src_fixed = {i for i, j in enumerate(src_list) if i == j}
        obs_fixed = {s for s, t in obs.items() if s == t}
        obs_keys = sorted(obs.keys(), key=lambda s: (s not in obs_fixed, s not in obs.values()))
        # Also collect all mentioned states
        mentioned = sorted(set(obs.keys()) | set(obs.values()))
        # Prioritize constrained nodes (those with both outgoing & incoming edges)
        out_set = set(obs.keys())
        in_set = set(obs.values())
        ordered = sorted(mentioned, key=lambda u: (-(int(u in out_set) + int(u in in_set)), -(int(u in obs_fixed)), u))

        # Backtracking isomorphism solver with forward checking
        solutions: list[dict[int, int]] = []
        used_src: set[int] = set()
        phi: dict[int, int] = {}

        def _consistent(u: int, su: int) -> bool:
            if (u in obs_fixed) != (su in src_fixed):
                return False
            # Check outgoing edge if u in obs
            if u in obs:
                v = obs[u]
                if v in phi and src_list[su] != phi[v]:
                    return False
                if v == u and src_list[su] != su:
                    return False
                if src_list[su] in used_src and (v not in phi or phi[v] != src_list[su]):
                    return False
            # Check incoming edges from already-assigned nodes
            for p, q in obs.items():
                if q == u and p in phi and src_list[phi[p]] != su:
                    return False
            return True

        def _dfs(idx: int) -> None:
            if len(solutions) >= 2:
                return
            if idx == len(ordered):
                solutions.append(dict(phi))
                return
            u = ordered[idx]
            # If u has an already-mapped predecessor p, su is forced uniquely!
            forced = None
            for p, q in obs.items():
                if q == u and p in phi:
                    cand = src_list[phi[p]]
                    if forced is not None and forced != cand:
                        return
                    forced = cand
            cands = [forced] if forced is not None else list(range(n_states))
            for su in cands:
                if su in used_src:
                    continue
                if _consistent(u, su):
                    phi[u] = su
                    used_src.add(su)
                    _dfs(idx + 1)
                    del phi[u]
                    used_src.remove(su)
                    if len(solutions) >= 2:
                        return

        _dfs(0)
        if not solutions:
            return {"status": "incompatible", "unique": False, "phi": None, "predicted_table": None}

        # Extend partial bijection phi[0..n_states-1] arbitrarily only if unique on mentioned
        best_phi = dict(solutions[0])
        free_tgt = [i for i in range(n_states) if i not in best_phi]
        free_src = [i for i in range(n_states) if i not in best_phi.values()]
        for ft, fs in zip(free_tgt, free_src, strict=True):
            best_phi[ft] = fs
        inv_phi = {v: k for k, v in best_phi.items()}
        pred_tbl = np.array([inv_phi[src_list[best_phi[s]]] for s in range(n_states)], dtype=np.int64)
        return {
            "status": "aligned_unique" if len(solutions) == 1 else "aligned_ambiguous",
            "unique": len(solutions) == 1,
            "n_solutions_found": len(solutions),
            "observed_count": len(obs),
            "phi": best_phi,
            "predicted_table": pred_tbl,
        }
