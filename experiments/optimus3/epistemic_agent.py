"""Faculty 2 of ANRQ · Optimus-3 (`PrometheusMind`): Epistemic Active Learning.

Unifies three zero-oracle, device-agnostic PyTorch + symbolic epistemic solvers:
  1. `JointEpistemicEstimator` + `EpistemicActiveLearner` (Suite E1):
     - Unsupervised 64-slot EM hypothesis bank (zero hardcoded rules!).
     - Exact joint Bayesian posterior over `(hypothesis, unknown_noise_eps)` preserving
       true independent multiset evidence `(x, y)` (fixes Optimus-2's deduplication bug
       and uncalibrated temperature bug).
     - Exact Value-of-Information (VOI) + Expected Information Gain (EIG) with 2-step
       Bellman lookahead over ALL `x in 0..M-1` INCLUDING confirmatory re-queries!
  2. `RegeneratingBoolSynthesizer` (Suite E2 — DIA-34B):
     - Forward beam + reverse 1-hole context propagation + general GF(2) linear-algebraic
       XOR subspace & residual-peeling probe over `{AND, OR, XOR}` (up to 5 distinct bits).
     - Adaptive disagreement querying with mid-budget rival hypothesis pool regeneration
       after purchases 4 and 8, compared against matched-compute controls
       (`random_with_regen`, `planned_with_regen`, `adaptive_no_regen`).
  3. `OnlineRegimeFilter` + `EpistemicMetacogPolicy` (Suite E3 — Janus Echo):
     - Strictly causal multi-horizon discounted Bayesian filter combining exact 2D-grid
       changepoint HMM marginal likelihood AND lag-1/lag-2 empirical autocorrelation
       moments to infer `(h_hat, e_hat)` online (zero oracle!).
     - Coupled trainable PyTorch `EpistemicMetacogPolicy` trained directly on counterfactual
       utility regret to choose `HOLD_AND_CONFIRM` vs `REVISE_BELIEF` upon contradictions.
"""

from __future__ import annotations

import math
import random
import time
from itertools import combinations
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.optimus2.optimus2_model import NoisyActiveBayesLearner
from experiments.optimus3 import OP3_PROTOCOL_ID
from experiments.optimus3.contracts import FacultyEvalSummary
from experiments.optimus3.world_epistemic import (
    ACTION_HOLD_AND_CONFIRM,
    ACTION_REVISE_BELIEF,
    ACTIVE_MODULUS,
    BOOL_FULL,
    BOOL_LEAVES,
    BOOL_OPS,
    BOOL_PANELS,
    NOISY_ACTIVE_RULES,
    UNKNOWN_NOISE_LEVELS,
    BoolCircuitEpisode,
    NoisyActiveTeacherEpisode,
    bits_mask,
    compute_contradiction_utilities,
    join_bool_nodes,
    make_counterfactual_contradiction_batch,
    make_dia34b_cohort,
    make_noisy_active_episodes,
    make_unknown_noise_episodes,
    oracle_hmm_filter,
    sample_regime_stream,
    sample_unlabeled_active_episodes,
)

DEFAULT_EPS_GRID: tuple[float, ...] = (0.00, 0.08, 0.15, 0.25, 0.35)
_BOOL_PAIRS: tuple[tuple[str, int, int], ...] = tuple(
    join_bool_nodes(a, b, op) for a, b in combinations(BOOL_LEAVES, 2) for op in BOOL_OPS
)


# ---------------------------------------------------------------------------
# Suite E1: Joint Unknown-Noise Epistemic Estimator & Active Learner
# ---------------------------------------------------------------------------
class JointEpistemicEstimator(nn.Module):
    """Exact multiset Bayesian posterior over `(hypothesis, unknown_noise_rate)`.

    Unlike Optimus-2's `NoisyActiveBayesLearner`, this estimator:
      - NEVER deduplicates repeated `(x, y)` observations: each teacher query is an
        independent draw from the noisy channel, so 2 agreeing observations of `(x, y)`
        strictly strengthen confidence under `eps > 0` while preserving exact order
        invariance via multiset counts.
      - Marginalizes over a discrete grid of unknown teacher noise rates
        `eps in {0.00, 0.08, 0.15, 0.25, 0.35}` using exact likelihood (`tau = 1.0`).
    """

    def __init__(
        self,
        num_values: int = ACTIVE_MODULUS,
        eps_grid: tuple[float, ...] = DEFAULT_EPS_GRID,
    ) -> None:
        super().__init__()
        self.num_values = int(num_values)
        grid_t = torch.tensor(eps_grid, dtype=torch.float32)
        if grid_t.ndim != 1 or grid_t.numel() == 0:
            raise ValueError("eps_grid must be a non-empty 1D sequence of noise rates")
        self.register_buffer("eps_grid", grid_t)
        self.register_buffer(
            "log_eps_prior",
            torch.full((grid_t.numel(),), -math.log(float(grid_t.numel())), dtype=torch.float32),
        )

    def build_observation_channel(self, p_clean: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute symmetric noisy teacher channel `[G, H, M, M]` and its log-probabilities."""
        m = self.num_values
        eps = self.eps_grid.to(device=p_clean.device, dtype=torch.float32).view(-1, 1, 1, 1)
        p_c = p_clean.float().unsqueeze(0)  # [1, H, M, M]
        p_obs = (1.0 - eps) * p_c + (eps / float(m - 1)) * (1.0 - p_c)
        log_p_obs = p_obs.clamp_min(1e-9).log()
        return p_obs, log_p_obs

    def multiset_counts(
        self,
        obs_x: torch.Tensor,
        obs_y: torch.Tensor,
        *,
        obs_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Build exact order-invariant multiset count tensor `[B, M, M]` (NO deduplication!)."""
        m = self.num_values
        b = obs_x.shape[0]
        device = obs_x.device
        counts = torch.zeros((b, m * m), dtype=torch.float32, device=device)
        if obs_x.shape[1] > 0:
            xs = obs_x.clamp(0, m - 1).long()
            ys = obs_y.clamp(0, m - 1).long()
            flat_idx = xs * m + ys
            if obs_mask is None:
                weights = torch.ones_like(flat_idx, dtype=torch.float32)
            else:
                weights = obs_mask.float()
            counts.scatter_add_(1, flat_idx, weights)
        return counts.view(b, m, m)

    def posterior(
        self,
        p_clean: torch.Tensor,
        obs_x: torch.Tensor,
        obs_y: torch.Tensor,
        *,
        obs_mask: torch.Tensor | None = None,
        log_h_prior: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute exact joint posterior `q(h, eps | D)` and all marginals."""
        device = obs_x.device
        h_cnt = p_clean.shape[0]
        g_cnt = int(self.eps_grid.numel())
        b = obs_x.shape[0]
        with torch.amp.autocast(device_type=device.type, enabled=False):
            p_clean_f = p_clean.float()
            p_obs, log_p_obs = self.build_observation_channel(p_clean_f)
            counts = self.multiset_counts(obs_x, obs_y, obs_mask=obs_mask)
            joint_ll = torch.einsum("bxy,ghxy->bgh", counts, log_p_obs)
            log_prior_g = self.log_eps_prior.to(device=device, dtype=torch.float32).view(1, g_cnt, 1)
            if log_h_prior is None:
                log_prior_h = torch.full((1, 1, h_cnt), -math.log(float(h_cnt)), device=device, dtype=torch.float32)
            else:
                log_prior_h = log_h_prior.float().to(device=device).view(1, 1, h_cnt)
            log_joint = joint_ll + log_prior_g + log_prior_h
            q_joint = F.softmax(log_joint.reshape(b, g_cnt * h_cnt), dim=-1).view(b, g_cnt, h_cnt)
            q_h = q_joint.sum(dim=1)
            q_eps = q_joint.sum(dim=2)
            eps_hat = (q_eps * self.eps_grid.to(device=device, dtype=torch.float32).unsqueeze(0)).sum(dim=-1)
            entropy_h = -(q_h * q_h.clamp_min(1e-12).log()).sum(dim=-1)
            pred_clean = torch.einsum("bh,hxy->bxy", q_h, p_clean_f).clamp_min(1e-9)
            pred_clean = pred_clean / pred_clean.sum(dim=-1, keepdim=True)
            return {
                "q_joint": q_joint,
                "q_h": q_h,
                "q_eps": q_eps,
                "eps_hat": eps_hat,
                "entropy_h": entropy_h,
                "pred_clean": pred_clean,
                "counts": counts,
                "p_obs": p_obs,
            }


class EpistemicActiveLearner(nn.Module):
    """Unsupervised EM hypothesis bank + Unknown-Noise Joint Estimator + 2-step VOI/EIG.

    Solves Optimus-2's G3 failure by:
      1. Learning all 64 hypotheses cleanly via balanced EM discovery with dead-slot
         revival (zero hardcoded rules, zero oracle rule IDs!).
      2. Maintaining exact joint Bayesian posterior over `(hypothesis, unknown_noise)`
         preserving repeated multiset confirmations.
      3. Selecting queries via VOI (expected clean unqueried accuracy) + EIG + 2-step
         Bellman lookahead over ALL `x in 0..M-1` INCLUDING confirmatory re-queries!
    """

    def __init__(
        self,
        num_values: int = ACTIVE_MODULUS,
        num_hypotheses: int = 64,
        eps_grid: tuple[float, ...] = DEFAULT_EPS_GRID,
    ) -> None:
        super().__init__()
        self.num_values = int(num_values)
        self.num_hypotheses = int(num_hypotheses)
        self.bank_logits = nn.Parameter(torch.randn(self.num_hypotheses, self.num_values, self.num_values) * 0.4)
        self.register_buffer("slot_usage_ema", torch.full((self.num_hypotheses,), 1.0 / self.num_hypotheses))
        self.estimator = JointEpistemicEstimator(num_values=self.num_values, eps_grid=eps_grid)

    def clean_tables(self) -> torch.Tensor:
        return F.softmax(self.bank_logits.float(), dim=-1)

    def em_discovery_loss(self, all_x: torch.Tensor, all_y: torch.Tensor) -> torch.Tensor:
        """Purely unsupervised EM discovery loss over unlabeled `(all_x, all_y)` episodes."""
        m = self.num_values
        h_cnt = self.num_hypotheses
        log_p = F.log_softmax(self.bank_logits.float(), dim=-1)
        flat_idx = all_x.long() * m + all_y.long()
        all_ll = log_p.reshape(h_cnt, m * m)[:, flat_idx].permute(1, 2, 0).sum(dim=1)  # [B, H]
        with torch.no_grad():
            usage = self.slot_usage_ema.float().to(all_x.device)
            penalty = 4.0 * torch.log((usage * float(h_cnt)).clamp_min(0.05))
            scores = all_ll - penalty.unsqueeze(0)
            resp = F.softmax(2.5 * scores, dim=-1)
            if self.training:
                self.slot_usage_ema.mul_(0.95).add_(0.05 * resp.mean(dim=0).to(self.slot_usage_ema.dtype))
        return -(resp * all_ll).sum(dim=-1).mean() / float(all_x.shape[1])

    @torch.no_grad()
    def revive_redundant_slots(
        self,
        all_x: torch.Tensor,
        all_y: torch.Tensor,
        *,
        seed: int = 0,
    ) -> int:
        """Unsupervised split-dead-cluster revival using ONLY the current unlabeled batch.

        Detects dead or exact-duplicate hypothesis slots and re-anchors them onto the
        worst-explained (highest NLL) unlabeled episodes in the current minibatch.
        Zero rule IDs or oracle metadata are ever accessed.
        """
        m = self.num_values
        h_cnt = self.num_hypotheses
        device = self.bank_logits.device
        log_p = F.log_softmax(self.bank_logits.float(), dim=-1)
        flat_idx = all_x.long() * m + all_y.long()
        all_ll = log_p.reshape(h_cnt, m * m)[:, flat_idx].permute(1, 2, 0).sum(dim=1)  # [B, H]

        # Identify dead slots or argmax-duplicate slots
        argmax_tables = self.bank_logits.argmax(dim=-1).detach().cpu().tolist()
        usage = self.slot_usage_ema.detach().cpu().tolist()
        seen_sig: dict[tuple[int, ...], int] = {}
        redundant: list[int] = []
        for slot in range(h_cnt):
            sig = tuple(argmax_tables[slot])
            if usage[slot] < 0.20 / float(h_cnt):
                redundant.append(slot)
            elif sig in seen_sig:
                prev = seen_sig[sig]
                if usage[slot] <= usage[prev]:
                    redundant.append(slot)
                else:
                    redundant.append(prev)
                    seen_sig[sig] = slot
            else:
                seen_sig[sig] = slot

        if not redundant:
            return 0

        # Rank unlabeled episodes in batch by worst explanation (lowest max log-likelihood)
        best_ll = all_ll.max(dim=-1).values
        order = torch.argsort(best_ll, descending=False).tolist()
        used_ep_sigs: set[tuple[int, ...]] = set(seen_sig.keys())
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        revived = 0
        for ep_idx in order:
            if revived >= len(redundant):
                break
            if float(best_ll[ep_idx].item()) > -1.0:
                break
            xs_row = all_x[ep_idx].detach().cpu().tolist()
            ys_row = all_y[ep_idx].detach().cpu().tolist()
            ep_map = [0] * m
            for xv, yv in zip(xs_row, ys_row):
                ep_map[int(xv)] = int(yv)
            ep_sig = tuple(ep_map)
            if ep_sig in used_ep_sigs:
                continue
            slot = redundant[revived]
            jitter = (torch.randn((m, m), generator=gen, dtype=torch.float32) * 0.1).to(device)
            anchor = torch.full((m, m), -1.0, dtype=torch.float32, device=device)
            for xv, yv in zip(xs_row, ys_row):
                anchor[int(xv), int(yv)] = 3.0
            self.bank_logits.data[slot].copy_(anchor + jitter)
            self.slot_usage_ema[slot] = 1.0 / float(h_cnt)
            used_ep_sigs.add(ep_sig)
            revived += 1
        return revived

    @torch.no_grad()
    def count_distinct_slots(self) -> int:
        """Count distinct deterministic hypotheses currently represented in the EM bank."""
        sigs = {tuple(row) for row in self.bank_logits.argmax(dim=-1).detach().cpu().tolist()}
        return len(sigs)

    def fit_em_bank(
        self,
        seed: int,
        *,
        steps: int = 340,
        batch_size: int = 128,
        lr: float = 0.14,
        device: torch.device | str | None = None,
    ) -> dict[str, Any]:
        """Train the 64-slot hypothesis bank strictly from unlabeled episodes."""
        dev = torch.device(device) if device is not None else self.bank_logits.device
        self.to(dev)
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        with torch.no_grad():
            self.bank_logits.copy_((torch.randn(self.bank_logits.shape, generator=gen) * 0.4).to(dev))
            self.slot_usage_ema.fill_(1.0 / float(self.num_hypotheses))

        opt = torch.optim.Adam([self.bank_logits], lr=lr)
        last_loss = 0.0
        revive_until = int(steps * 0.65)
        for step in range(steps):
            self.train()
            ax, ay = sample_unlabeled_active_episodes(batch_size, seed, step, device=dev)
            opt.zero_grad(set_to_none=True)
            loss = self.em_discovery_loss(ax, ay)
            loss.backward()
            opt.step()
            last_loss = float(loss.item())
            if step >= 15 and step <= revive_until and (step % 15 == 0):
                self.revive_redundant_slots(ax, ay, seed=seed * 997 + step)
        self.eval()
        return {
            "distinct_slots": self.count_distinct_slots(),
            "final_loss": round(last_loss, 6),
        }

    def posterior(
        self,
        obs_x: torch.Tensor,
        obs_y: torch.Tensor,
        *,
        obs_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute exact unknown-noise joint posterior and clean predictions."""
        return self.estimator.posterior(self.clean_tables(), obs_x, obs_y, obs_mask=obs_mask)

    @torch.no_grad()
    def _one_step_scores(
        self,
        q_joint: torch.Tensor,
        p_clean: torch.Tensor,
        p_obs: torch.Tensor,
        used_xs: set[int],
        *,
        eig_weight: float = 0.15,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute 1-step VOI (unqueried clean accuracy) and EIG_H for ALL `x in 0..M-1`."""
        m = self.num_values
        dev = q_joint.device
        qh = q_joint.sum(dim=0)
        h_now = -(qh * qh.clamp_min(1e-12).log()).sum()

        joint = q_joint[:, :, None, None] * p_obs  # [G, H, M_x, M_y]
        py = joint.sum(dim=(0, 1)).clamp_min(1e-12)  # [M_x, M_y]
        qh_post = joint.sum(dim=0) / py.unsqueeze(0)  # [H, M_x, M_y]
        h_post = -(qh_post * qh_post.clamp_min(1e-12).log()).sum(dim=0)  # [M_x, M_y]
        eig = h_now - (py * h_post).sum(dim=1)  # [M_x]

        # Expected clean accuracy on unqueried inputs after observing (x, y)
        pred_post = torch.einsum("hxy,hmn->xymn", qh_post, p_clean)  # [M_x, M_y, M_tx, M_ty]
        max_p = pred_post.max(dim=-1).values  # [M_x, M_y, M_tx]

        base_unq = torch.ones((m,), dtype=torch.float32, device=dev)
        for u in used_xs:
            if 0 <= u < m:
                base_unq[u] = 0.0
        unq_mask = base_unq.unsqueeze(0).expand(m, m).clone()
        unq_mask.fill_diagonal_(0.0)
        counts_unq = unq_mask.sum(dim=-1)
        # Fallback if every input has already been queried
        empty_rows = counts_unq < 0.5
        if bool(empty_rows.any().item()):
            unq_mask[empty_rows] = 1.0
            counts_unq = unq_mask.sum(dim=-1)

        acc_post = (max_p * unq_mask[:, None, :]).sum(dim=-1) / counts_unq[:, None]  # [M_x, M_y]
        voi = (py * acc_post).sum(dim=1)  # [M_x]
        combined = voi + float(eig_weight) * eig
        return combined, voi, eig, py, joint

    @torch.no_grad()
    def select_query(
        self,
        obs_x: list[int],
        obs_y: list[int],
        *,
        remaining_budget: int = 1,
        allow_requery: bool = True,
        use_two_step: bool = True,
        eig_weight: float = 0.15,
        beam_k: int = 5,
        device: torch.device | None = None,
    ) -> int:
        """Select optimal next query `x in 0..M-1` (INCLUDING confirmatory re-queries!).

        Uses exact unknown-noise joint posterior + unqueried-accuracy VOI + EIG, and runs
        batched 2-step Bellman lookahead whenever `remaining_budget >= 2` and `use_two_step`.
        """
        dev = device if device is not None else self.bank_logits.device
        m = self.num_values
        used = set(obs_x)
        if len(obs_x) == 0:
            bx = torch.empty((1, 0), dtype=torch.long, device=dev)
            by = torch.empty((1, 0), dtype=torch.long, device=dev)
        else:
            bx = torch.tensor([obs_x], dtype=torch.long, device=dev)
            by = torch.tensor([obs_y], dtype=torch.long, device=dev)

        post = self.posterior(bx, by)
        q_joint = post["q_joint"][0]  # [G, H]
        p_obs = post["p_obs"]  # [G, H, M, M]
        p_clean = self.clean_tables()

        score1, _, _, py1, joint1 = self._one_step_scores(
            q_joint, p_clean, p_obs, used, eig_weight=eig_weight
        )
        if not allow_requery:
            for u in used:
                score1[u] = -1e9

        if (not use_two_step) or remaining_budget < 2:
            return int(score1.argmax().item())

        # Build shortlist of top-beam_k candidates + top-2 already-queried candidates (for re-query lookahead!)
        top_all = torch.argsort(score1, descending=True).tolist()
        shortlist: list[int] = []
        for cx in top_all:
            if (not allow_requery) and (cx in used):
                continue
            if cx not in shortlist:
                shortlist.append(cx)
            if len(shortlist) >= beam_k:
                break
        if allow_requery and used:
            used_sorted = sorted(used, key=lambda u: float(score1[u].item()), reverse=True)
            for u in used_sorted[:2]:
                if u not in shortlist:
                    shortlist.append(u)

        # Exact batched 2-step Bellman lookahead across all probable outcomes (x1, y1)
        # Collect active (x1_idx, y1, prob_y1, q_next) states
        state_x1_idx: list[int] = []
        state_prob: list[float] = []
        state_q: list[torch.Tensor] = []
        for s_idx, x1 in enumerate(shortlist):
            probs_x1 = py1[x1]  # [M]
            for y1 in range(m):
                p_val = float(probs_x1[y1].item())
                if p_val < 1e-4:
                    continue
                q_nxt = joint1[:, :, x1, y1] / probs_x1[y1].clamp_min(1e-12)
                state_x1_idx.append(s_idx)
                state_prob.append(p_val)
                state_q.append(q_nxt)

        if not state_q:
            return int(score1.argmax().item())

        q_batch = torch.stack(state_q, dim=0)  # [S, G, H]
        # Compute exact step-2 MAP hypothesis identification probability + step-2 EIG!
        unnorm_h2 = torch.einsum("sgh,ghxy->shxy", q_batch, p_obs)  # [S, H, M_x2, M_y2]
        py2 = unnorm_h2.sum(dim=1).clamp_min(1e-12)  # [S, M_x2, M_y2]
        p_ident2 = unnorm_h2.max(dim=1).values.sum(dim=-1)  # [S, M_x2]
        qh2 = unnorm_h2 / py2.unsqueeze(1)  # [S, H, M_x2, M_y2]
        h2_post = -(qh2 * qh2.clamp_min(1e-12).log()).sum(dim=1)  # [S, M_x2, M_y2]
        exp_h2 = (py2 * h2_post).sum(dim=-1)  # [S, M_x2]
        step2_metric = p_ident2 - 0.12 * exp_h2  # [S, M_x2]
        if not allow_requery:
            for idx_s, s_i in enumerate(state_x1_idx):
                for u in used:
                    step2_metric[idx_s, u] = -1e9
                step2_metric[idx_s, shortlist[s_i]] = -1e9
        best_step2 = step2_metric.max(dim=-1).values  # [S]

        score2 = torch.zeros((len(shortlist),), dtype=torch.float32, device=dev)
        for idx_s, (s_i, p_val) in enumerate(zip(state_x1_idx, state_prob)):
            score2[s_i] = score2[s_i] + p_val * best_step2[idx_s]
        # Combine exact 2-step Bellman lookahead value with 1-step unqueried VOI + EIG
        s1_short = torch.tensor(
            [float(score1[x].item()) for x in shortlist], dtype=torch.float32, device=dev
        )
        total_short = 0.35 * score2 + 0.65 * s1_short
        best_local = int(total_short.argmax().item())
        return shortlist[best_local]

    # Alias matching Optimus-2 call sites
    def select_query_eig(self, obs_x: list[int], obs_y: list[int], device: torch.device) -> int:
        return self.select_query(obs_x, obs_y, remaining_budget=2, allow_requery=True, device=device)


# ---------------------------------------------------------------------------
# Suite E2: DIA-34B Regenerating Boolean Synthesizer + General GF(2) XOR Probe
# ---------------------------------------------------------------------------
def _xor_mask_to_candidate(var_mask: int) -> tuple[str, int, int]:
    """Convert an 8-bit variable mask `1..255` into `(postfix_expr, var_mask, truth_table)`."""
    bits = [i for i in range(8) if (var_mask >> i) & 1]
    if not bits:
        raise ValueError("Empty XOR variable mask")
    cur = BOOL_LEAVES[bits[0]]
    for b in bits[1:]:
        cur = join_bool_nodes(cur, BOOL_LEAVES[b], "^")
    return cur


def _solve_gf2_linear_system(
    rows: list[tuple[int, int]],
    allowed_var_mask: int = 0xFF,
    max_weight: int = 5,
    max_solutions: int = 16,
) -> list[int]:
    """Exact polynomial-time GF(2) Gaussian elimination over allowed input bits `0..7`.

    Solves `sum_{i in allowed} w_i * ((x >> i) & 1) == y (mod 2)` across `rows`.
    Returns all distinct non-zero bitmasks `w` with `1 <= popcount(w) <= max_weight`
    (enumerating up to `max_solutions` nullspace vectors if underdetermined).
    """
    cols = [i for i in range(8) if (allowed_var_mask >> i) & 1]
    n_cols = len(cols)
    if n_cols == 0 or not rows:
        return []

    # Build augmented matrix rows packed as integers: bit `j` = col `j`, bit `n_cols` = rhs `y`.
    rhs_bit = 1 << n_cols
    pivots: dict[int, int] = {}
    for x, y in rows:
        vec = 0
        for j, bit_pos in enumerate(cols):
            if (x >> bit_pos) & 1:
                vec |= 1 << j
        if y & 1:
            vec |= rhs_bit
        for p_col in sorted(pivots.keys()):
            if (vec >> p_col) & 1:
                vec ^= pivots[p_col]
        if vec == rhs_bit:
            # Inconsistent linear system over GF(2)
            return []
        if vec == 0:
            continue
        # Find lowest set variable column bit
        low_bit = (vec & -vec).bit_length() - 1
        # Eliminate `low_bit` from existing pivot rows for RREF
        for p_col in list(pivots.keys()):
            if (pivots[p_col] >> low_bit) & 1:
                pivots[p_col] ^= vec
        pivots[low_bit] = vec

    free_cols = [j for j in range(n_cols) if j not in pivots]
    # Particular solution setting all free variables to 0
    particular = 0
    for p_col, row_val in pivots.items():
        if row_val & rhs_bit:
            particular |= 1 << p_col

    # Nullspace basis vectors
    null_basis: list[int] = []
    for f_col in free_cols:
        basis_vec = 1 << f_col
        for p_col, row_val in pivots.items():
            if (row_val >> f_col) & 1:
                basis_vec |= 1 << p_col
        null_basis.append(basis_vec)

    # Enumerate solutions (particular ^ linear combination of nullspace basis)
    solutions: list[int] = []
    n_free = len(null_basis)
    limit = min(1 << n_free, max_solutions)
    for combo in range(limit):
        sol_local = particular
        for k in range(n_free):
            if (combo >> k) & 1:
                sol_local ^= null_basis[k]
        if sol_local == 0:
            continue
        if sol_local.bit_count() <= max_weight:
            full_mask = 0
            for j, bit_pos in enumerate(cols):
                if (sol_local >> j) & 1:
                    full_mask |= 1 << bit_pos
            solutions.append(full_mask)
    return solutions


class RegeneratingBoolSynthesizer:
    """DIA-34B mid-budget rival-hypothesis regenerating Boolean circuit synthesizer.

    Combines:
      1. Forward bounded beam search over `{AND, OR, XOR}` up to 5 distinct leaves.
      2. Reverse 1-hole context-propagation search.
      3. General GF(2) linear-algebraic XOR subspace solver (exact + RANSAC) and
         reverse-XOR residual peeling (handles pure XOR & mixed AND/OR/XOR circuits
         uniformly without ever knowing the panel or target!).
      4. Mid-budget committee regeneration after purchases 4 and 8 (configurable via
         `regen_turns`).
    """

    def __init__(
        self,
        *,
        committee_size: int = 64,
        forward_width: int = 16,
        reverse_width: int = 30,
        regen_turns: tuple[int, ...] = (4, 8),
        use_gf2_probe: bool = True,
    ) -> None:
        self.committee_size = int(committee_size)
        self.forward_width = int(forward_width)
        self.reverse_width = int(reverse_width)
        self.regen_turns = tuple(int(t) for t in regen_turns)
        self.use_gf2_probe = bool(use_gf2_probe)

    @staticmethod
    def _candidate_key(candidate: tuple[str, int, int], mask: int, labels: int) -> tuple[int, int, str]:
        expr, _, table = candidate
        errors = ((table & mask) ^ labels).bit_count()
        gates = len(expr) // 2
        return 2 * errors + gates, gates, expr

    def _forward_search(
        self,
        mask: int,
        labels: int,
        collect: list[tuple[str, int, int]],
    ) -> tuple[tuple[str, int, int], list[tuple[str, int, int]]]:
        if labels & ~mask:
            raise ValueError("Non-public labels leaked into synthesizer")
        key_fn = lambda c: self._candidate_key(c, mask, labels)
        pool: dict[int, list[tuple[str, int, int]]] = {2: list(_BOOL_PAIRS), 3: [], 4: [], 5: []}
        fixed = min(list(BOOL_LEAVES) + list(_BOOL_PAIRS), key=key_fn)
        top_subformulas: list[tuple[str, int, int]] = []

        for size in (2, 3, 4):
            candidates = pool[size]
            if not candidates:
                continue
            beam = sorted(candidates, key=key_fn)[: self.forward_width]
            if size <= 4:
                top_subformulas.extend(beam[:8])
            for step, atoms in ((1, BOOL_LEAVES), (2, _BOOL_PAIRS)):
                if size + step > 5:
                    continue
                out = pool[size + step]
                for left in beam:
                    l_used = left[1]
                    for right in atoms:
                        if not (l_used & right[1]):
                            for op in BOOL_OPS:
                                out.append(join_bool_nodes(left, right, op))

        collect.extend(BOOL_LEAVES)
        for cands in pool.values():
            collect.extend(cands)
        best_list = [fixed] + [min(pool[k], key=key_fn) for k in (3, 4, 5) if pool[k]]
        winner = min(best_list, key=key_fn)
        return winner, top_subformulas

    def _reverse_search(
        self,
        mask: int,
        labels: int,
        forward_best: tuple[str, int, int],
        collect: list[tuple[str, int, int]],
    ) -> tuple[str, int, int]:
        def score_expr(expr: str, table: int) -> tuple[int, int, str]:
            gates = len(expr) // 2
            return 2 * ((table & mask) ^ labels).bit_count() + gates, gates, expr

        best = score_expr(forward_best[0], forward_best[2])
        winner = forward_best
        beam: list[tuple[int, int, int, str]] = [(0, BOOL_FULL, 0, "")]

        for _ in range(4):
            pool: dict[tuple[int, int, int], str] = {}
            for lo, hi, used, suffix in beam:
                xor_diff = lo ^ hi
                for name, bit, table in BOOL_LEAVES:
                    if used & bit:
                        continue
                    for token, fn in BOOL_OPS.items():
                        left = lo ^ (xor_diff & fn(0, table))
                        right = lo ^ (xor_diff & fn(BOOL_FULL, table))
                        k = (left, right, used | bit)
                        if k not in pool:
                            pool[k] = name + token + suffix

            def rank_ctx(item: tuple[tuple[int, int, int], str]) -> tuple[int, str]:
                (a, b, _), sfx = item
                free = (a ^ b) & mask
                unavoidable = ((a ^ labels) & mask & ~free).bit_count()
                return 8 * unavoidable + free.bit_count(), sfx

            beam = []
            for (a, b, used), suffix in sorted(pool.items(), key=rank_ctx)[: self.reverse_width]:
                beam.append((a, b, used, suffix))
                diff_ab = a ^ b
                for name, bit, table in BOOL_LEAVES:
                    if bit & used:
                        continue
                    pred = a ^ (diff_ab & table)
                    expr = name + suffix
                    cand = (expr, used | bit, pred)
                    collect.append(cand)
                    sc = score_expr(expr, pred)
                    if sc < best:
                        best = sc
                        winner = cand
        return winner

    def _gf2_xor_subspace_probe(
        self,
        mask: int,
        labels: int,
        seed_subformulas: list[tuple[str, int, int]],
        collect: list[tuple[str, int, int]],
    ) -> None:
        """General algebraic GF(2) XOR solver + reverse-XOR residual peeling.

        Operates strictly on public `(mask, labels)` — zero panel identity or oracle!
        """
        obs_xs = [x for x in range(256) if (mask >> x) & 1]
        obs_rows = [(x, (labels >> x) & 1) for x in obs_xs]
        seen_xor_masks: set[int] = set()

        # Part A1: Exact GF(2) solve on all public observations
        for w in _solve_gf2_linear_system(obs_rows, allowed_var_mask=0xFF, max_weight=5, max_solutions=16):
            if w not in seen_xor_masks:
                seen_xor_masks.add(w)
                collect.append(_xor_mask_to_candidate(w))

        # Part A2: Deterministic RANSAC over GF(2) (handles corrupted initial observations!)
        if len(obs_rows) >= 9:
            rng = random.Random(34034)  # Fixed constant seed, independent of world/target!
            for _ in range(16):
                sub = rng.sample(obs_rows, 9)
                for w in _solve_gf2_linear_system(sub, allowed_var_mask=0xFF, max_weight=5, max_solutions=4):
                    if w not in seen_xor_masks:
                        seen_xor_masks.add(w)
                        collect.append(_xor_mask_to_candidate(w))

        # Part B: Reverse-XOR residual peeling over top forward subformulas (mixed AND/OR + XOR circuits!)
        for expr, used, table in seed_subformulas[:12]:
            n_used = used.bit_count()
            rem_budget = 5 - n_used
            if rem_budget <= 0:
                continue
            allowed = 0xFF ^ used
            res_mask = (table & mask) ^ labels
            res_rows = [(x, (res_mask >> x) & 1) for x in obs_xs]
            ws = _solve_gf2_linear_system(res_rows, allowed_var_mask=allowed, max_weight=rem_budget, max_solutions=4)
            if not ws and len(res_rows) >= 9:
                rng_r = random.Random(34099 + used)
                for _ in range(4):
                    ws.extend(
                        _solve_gf2_linear_system(
                            rng_r.sample(res_rows, 9),
                            allowed_var_mask=allowed,
                            max_weight=rem_budget,
                            max_solutions=2,
                        )
                    )
            for w in set(ws):
                xor_node = _xor_mask_to_candidate(w)
                if not (used & xor_node[1]):
                    collect.append(join_bool_nodes((expr, used, table), xor_node, "^"))

    def synthesize_committee(
        self,
        mask: int,
        labels: int,
        *,
        use_gf2: bool | None = None,
    ) -> tuple[tuple[str, int, int], list[tuple[int, int]]]:
        """Synthesize best candidate AND top-`committee_size` unique weighted rivals."""
        pool: list[tuple[str, int, int]] = []
        fwd_winner, top_subs = self._forward_search(mask, labels, pool)
        winner = self._reverse_search(mask, labels, fwd_winner, pool)
        run_gf2 = self.use_gf2_probe if use_gf2 is None else bool(use_gf2)
        if run_gf2:
            self._gf2_xor_subspace_probe(mask, labels, top_subs, pool)

        unique: dict[int, tuple[tuple[int, int, str], tuple[str, int, int]]] = {}
        for cand in pool:
            sc = self._candidate_key(cand, mask, labels)
            tbl = cand[2]
            if tbl not in unique or sc < unique[tbl][0]:
                unique[tbl] = (sc, cand)

        ordered = sorted(unique.values(), key=lambda item: item[0])
        best_cand = ordered[0][1] if ordered else winner
        top_committee = [(cand[2], sc[0]) for sc, cand in ordered[: self.committee_size]]
        return best_cand, top_committee

    def solve_episode(
        self,
        episode: BoolCircuitEpisode,
        *,
        arm: str = "adaptive_regen",
        initial_cache: tuple[tuple[str, int, int], list[tuple[int, int]]] | None = None,
    ) -> dict[str, Any]:
        """Run one DIA-34B arm on `episode` using ONLY public observations & query oracle.

        Supported arms:
          - `"adaptive_regen"`: adaptive disagreement + mid-budget regen at turns 4 & 8 + GF(2).
          - `"random_regen"`: matched-search random control (same initial + regen at 4 & 8).
          - `"planned_regen"`: matched-search fixed initial ranking (same initial + regen at 4 & 8).
          - `"adaptive_noregen"`: DIA-34 baseline (forward+reverse once, NO mid-budget regen).
          - `"adaptive_noregen_gf2"`: same synthesizer as regen, WITHOUT mid-budget regen.
        """
        valid_arms = ("adaptive_regen", "random_regen", "planned_regen", "adaptive_noregen", "adaptive_noregen_gf2")
        if arm not in valid_arms:
            raise ValueError(f"Unknown arm={arm!r}; expected one of {valid_arms}")

        use_gf2 = arm != "adaptive_noregen"
        do_regen = arm in ("adaptive_regen", "random_regen", "planned_regen")
        mask = episode.initial_mask
        labels = episode.initial_labels
        pool = episode.query_pool
        budget = episode.budget
        answer = episode.make_query_oracle()

        if initial_cache is not None and use_gf2 == self.use_gf2_probe:
            _, committee = initial_cache
        else:
            _, committee = self.synthesize_committee(mask, labels, use_gf2=use_gf2)

        def build_vote_arrays(comm: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
            vote = np.array([[(t >> x) & 1 for x in pool] for t, _ in comm], dtype=np.float64)
            scores = np.array([float(s) for _, s in comm], dtype=np.float64)
            return vote, scores

        vote, scores = build_vote_arrays(committee)
        used = np.zeros(len(pool), dtype=bool)
        # Fixed planned ranking computed strictly once from initial committee
        init_w = np.exp2(scores.min() - scores)
        init_prob = (init_w[:, None] * vote).sum(axis=0) / max(float(init_w.sum()), 1e-12)
        planned_order = np.argsort(np.abs(init_prob - 0.5), kind="stable")
        planned_cursor = 0

        history: list[dict[str, Any]] = []
        regen_count = 0

        for turn in range(budget):
            weights = np.exp2(scores.min() - scores)
            prob = (weights[:, None] * vote).sum(axis=0) / max(float(weights.sum()), 1e-12)
            if arm == "random_regen":
                idx = turn
            elif arm == "planned_regen":
                while used[planned_order[planned_cursor]]:
                    planned_cursor += 1
                idx = int(planned_order[planned_cursor])
                planned_cursor += 1
            else:
                rank = np.abs(prob - 0.5)
                rank[used] = np.inf
                idx = int(rank.argmin())

            x = pool[idx]
            y = answer(x)
            used[idx] = True
            mask |= 1 << x
            if y:
                labels |= 1 << x
            history.append({"x": int(x), "y": int(y), "p": float(prob[idx])})

            if arm in ("adaptive_regen", "adaptive_noregen", "adaptive_noregen_gf2"):
                scores = scores + 2.0 * (vote[:, idx] != y)

            # Mid-budget rival hypothesis pool regeneration (matched across ALL *_regen arms!)
            if do_regen and (turn + 1) in self.regen_turns and (turn + 1) < budget:
                _, new_committee = self.synthesize_committee(mask, labels, use_gf2=use_gf2)
                regen_count += 1
                if arm == "adaptive_regen":
                    committee = new_committee
                    vote, scores = build_vote_arrays(committee)
                # For random_regen and planned_regen, the extra regeneration search is executed
                # faithfully (matched compute!) without altering their non-adaptive query policy.

        final_cand, _ = self.synthesize_committee(mask, labels, use_gf2=use_gf2)
        metrics = episode.evaluate_candidate(final_cand[0], final_cand[2])
        metrics["regen_count"] = regen_count
        metrics["queries_used"] = len(history)
        return metrics


# ---------------------------------------------------------------------------
# Suite E3: Online Regime Disambiguation Filter & Utility-Regret Metacog Policy
# ---------------------------------------------------------------------------
class EpistemicMetacogPolicy(nn.Module):
    """Trainable PyTorch epistemic decision policy choosing HOLD_AND_CONFIRM vs REVISE_BELIEF."""

    def __init__(self, in_dim: int = 8, hidden: int = 48) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features.float())

    def prob_revise(self, features: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.forward(features), dim=-1)[..., ACTION_REVISE_BELIEF]

    def utility_regret_loss(self, features: torch.Tensor, utilities: torch.Tensor) -> torch.Tensor:
        """Direct expected counterfactual utility regret with non-saturating stake-weighted anchor."""
        logits = self.forward(features)
        probs = F.softmax(logits, dim=-1)
        opt_u, best_action = utilities.max(dim=-1)
        exp_u = (probs * utilities).sum(dim=-1)
        regret = (opt_u - exp_u).mean()
        # Utility-stake weighted CE prevents softmax saturation death while optimizing regret
        stake = (opt_u - utilities.min(dim=-1).values).detach()
        ce = (F.cross_entropy(logits, best_action, reduction="none") * stake).mean()
        return 2.0 * regret + 0.6 * ce


class OnlineRegimeFilter(nn.Module):
    """Multi-horizon discounted online Bayesian filter + coupled utility-regret metacog policy.

    Infers `(h_hat, e_hat)` strictly online from public binary observations (ZERO oracle!)
    by combining:
      1. Exact 2D-grid changepoint HMM marginal likelihood over a generic `(h, e)` grid
         (capturing 3-step and run-length noise-vs-drift signatures as well as abrupt switches).
      2. Multi-horizon empirical lag-1 & lag-2 autocorrelation moment inversion
         (`C(1) = (1-2e)^2 (1-2h)`, `C(2) = (1-2e)^2 (1-2h)^2`) over horizons `{3, 9, full}`.
      3. Causal discounted log-evidence weighting across experts (`discount = 0.65`).
    """

    def __init__(
        self,
        *,
        h_grid: tuple[float, ...] = (0.005, 0.03, 0.08, 0.14, 0.21, 0.29),
        e_grid: tuple[float, ...] = (0.00, 0.04, 0.09, 0.14, 0.20, 0.27),
        switch_hazard: float = 0.05,
        discount: float = 0.65,
        horizons: tuple[int, ...] = (3, 9),
        metacog_hidden: int = 48,
    ) -> None:
        super().__init__()
        hg = torch.tensor(h_grid, dtype=torch.float32)
        eg = torch.tensor(e_grid, dtype=torch.float32)
        hh, ee = torch.meshgrid(hg, eg, indexing="ij")
        self.register_buffer("grid_h", hh.reshape(-1))
        self.register_buffer("grid_e", ee.reshape(-1))
        self.switch_hazard = float(switch_hazard)
        self.discount = float(discount)
        self.horizons = tuple(int(h) for h in horizons)
        self.metacog_policy = EpistemicMetacogPolicy(in_dim=8, hidden=metacog_hidden)

    @staticmethod
    def _invert_moments(moments: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Invert causal lag-1 and lag-2 empirical autocorrelations `(C1, C2) -> (h, e)`."""
        c1, c2 = moments.unbind(dim=-1)
        rho = (c2 / c1.clamp_min(0.01)).clamp(0.02, 1.0)
        rel = (c1 / rho).clamp(0.0, 1.0).sqrt()
        e_est = 0.5 * (1.0 - rel)
        h_est = 0.5 * (1.0 - rho)
        empty = (moments == 0).all(dim=-1)
        h_out = torch.where(empty, torch.full_like(h_est, 0.12), h_est)
        e_out = torch.where(empty, torch.full_like(e_est, 0.12), e_est)
        return h_out, e_out

    @staticmethod
    def _filter_binary_hmm(
        public: torch.Tensor,
        h: torch.Tensor,
        e: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Vectorized binary HMM forward pass over `[..., L]` -> `(next_p, post_p, pre_prior, obj_ll)`."""
        pub_f = public.float()
        prior = torch.full_like(pub_f[..., 0], 0.5)
        next_ps: list[torch.Tensor] = []
        post_ps: list[torch.Tensor] = []
        pre_priors: list[torch.Tensor] = []
        obj_ll = torch.zeros_like(prior)

        for t in range(public.shape[-1]):
            obs = pub_f[..., t]
            pre_priors.append(prior)
            pred_obs = e + (1.0 - 2.0 * e) * prior
            obs_prob = torch.where(obs > 0.5, pred_obs, 1.0 - pred_obs)
            obj_ll = obj_ll + obs_prob.clamp_min(1e-6).log()

            lik1 = torch.where(obs > 0.5, 1.0 - e, e)
            lik0 = 1.0 - lik1
            num = prior * lik1
            den = num + (1.0 - prior) * lik0
            post = torch.where(den > 1e-12, num / den.clamp_min(1e-12), obs)
            post_ps.append(post)
            prior = h + (1.0 - 2.0 * h) * post
            next_ps.append(e + (1.0 - 2.0 * e) * prior)

        return (
            torch.stack(next_ps, dim=-1),
            torch.stack(post_ps, dim=-1),
            torch.stack(pre_priors, dim=-1),
            obj_ll,
        )

    def infer_stream(
        self,
        public: torch.Tensor,
        *,
        adaptive: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Strictly causal online regime inference from public binary reports `[B, O, L]`."""
        b, n_obj, length = public.shape
        dev = public.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            # 1. Exact 2D-grid HMM over all M_grid hypotheses simultaneously: [B, O, M_grid, L]
            m_grid = int(self.grid_h.numel())
            gh = self.grid_h.to(device=dev, dtype=torch.float32).view(1, 1, m_grid)
            ge = self.grid_e.to(device=dev, dtype=torch.float32).view(1, 1, m_grid)
            pub_exp = public.unsqueeze(2).expand(b, n_obj, m_grid, length)
            grid_next, grid_post, grid_pre, grid_obj_ll = self._filter_binary_hmm(pub_exp, gh, ge)

            # Causal cross-object Bayesian changepoint recursion
            w_cur = torch.full((b, m_grid), 1.0 / float(m_grid), dtype=torch.float32, device=dev)
            lam = self.switch_hazard if adaptive else 0.0
            w_list: list[torch.Tensor] = []
            for o in range(n_obj):
                w_list.append(w_cur)
                log_post = w_cur.clamp_min(1e-12).log() + grid_obj_ll[:, o, :]
                post_w = F.softmax(log_post, dim=-1)
                w_cur = (1.0 - lam) * post_w + (lam / float(m_grid))
            w_grid = torch.stack(w_list, dim=1)  # [B, O, M_grid]

            hmm_next = (w_grid.unsqueeze(-1) * grid_next).sum(dim=2)  # [B, O, L]
            hmm_post = (w_grid.unsqueeze(-1) * grid_post).sum(dim=2)  # [B, O, L]
            hmm_pre = (w_grid.unsqueeze(-1) * grid_pre).sum(dim=2)  # [B, O, L]
            hmm_h = (w_grid * self.grid_h.to(dev).view(1, 1, m_grid)).sum(dim=-1)  # [B, O]
            hmm_e = (w_grid * self.grid_e.to(dev).view(1, 1, m_grid)).sum(dim=-1)  # [B, O]
            regime_entropy = -(w_grid * w_grid.clamp_min(1e-12).log()).sum(dim=-1) / math.log(float(m_grid))

            # 2. Causal lag-1 & lag-2 autocorrelation moments across horizons
            signs = public.float() * 2.0 - 1.0
            m1 = (signs[:, :, 1:] * signs[:, :, :-1]).mean(dim=-1)
            m2 = (signs[:, :, 2:] * signs[:, :, :-2]).mean(dim=-1)
            obj_mom = torch.stack((m1, m2), dim=-1)  # [B, O, 2]
            cum_mom = F.pad(obj_mom.cumsum(dim=1)[:, :-1, :], (0, 0, 1, 0))  # Strictly causal past sums!
            t_idx = torch.arange(n_obj, device=dev, dtype=torch.long)

            expert_next = [hmm_next]
            expert_post = [hmm_post]
            expert_pre = [hmm_pre]
            expert_h = [hmm_h]
            expert_e = [hmm_e]

            horizon_list = (*self.horizons, n_obj) if adaptive else (n_obj,)
            recent_mom = None
            for horizon in horizon_list:
                prev_idx = (t_idx - horizon).clamp_min(0)
                diff = cum_mom - cum_mom[:, prev_idx, :]
                denom = t_idx.clamp(1, horizon).float().view(1, n_obj, 1)
                est_mom = diff / denom
                if recent_mom is None:
                    recent_mom = est_mom
                mh, me = self._invert_moments(est_mom)
                m_next, m_post, m_pre, _ = self._filter_binary_hmm(public, mh, me)
                expert_next.append(m_next)
                expert_post.append(m_post)
                expert_pre.append(m_pre)
                expert_h.append(mh)
                expert_e.append(me)

            # 3. Causal discounted log-evidence mixture across HMM + moment-horizon experts
            all_next = torch.stack(expert_next, dim=-1)  # [B, O, L, E]
            all_post = torch.stack(expert_post, dim=-1)
            all_pre = torch.stack(expert_pre, dim=-1)
            all_h = torch.stack(expert_h, dim=-1)  # [B, O, E]
            all_e = torch.stack(expert_e, dim=-1)

            if adaptive:
                p_clip = all_next[:, :, :-1, :].clamp(0.001, 0.999)
                y_nxt = public[:, :, 1:, None].bool()
                hit_p = torch.where(y_nxt, p_clip, 1.0 - p_clip)
                obj_ev = hit_p.log().sum(dim=2)  # [B, O, E]
                belief = torch.zeros_like(obj_ev[:, 0, :])
                mix_weights: list[torch.Tensor] = []
                for o in range(n_obj):
                    mix_weights.append(F.softmax(belief, dim=-1))
                    belief = self.discount * belief + obj_ev[:, o, :]
                mw = torch.stack(mix_weights, dim=1)  # [B, O, E]
            else:
                # Static control uses pure lifetime HMM (no forgetting, no short horizons)
                mw = torch.zeros((b, n_obj, len(expert_next)), dtype=torch.float32, device=dev)
                mw[:, :, 0] = 1.0

            next_prob = (all_next * mw.unsqueeze(2)).sum(dim=-1)
            post_prob = (all_post * mw.unsqueeze(2)).sum(dim=-1)
            pre_prior = (all_pre * mw.unsqueeze(2)).sum(dim=-1)
            h_hat = (all_h * mw).sum(dim=-1)
            e_hat = (all_e * mw).sum(dim=-1)

            # Sign-invariant strictly causal features for EpistemicMetacogPolicy
            obs_is_one = public > 0
            p_state_matches_obs = torch.where(obs_is_one, post_prob, 1.0 - post_prob)
            p_next_matches_obs = torch.where(obs_is_one, next_prob, 1.0 - next_prob)
            prev_confidence = (2.0 * pre_prior - 1.0).abs()
            c1_est = recent_mom[:, :, 0] if recent_mom is not None else torch.zeros_like(h_hat)
            c2_est = recent_mom[:, :, 1] if recent_mom is not None else torch.zeros_like(h_hat)

            feats = torch.stack(
                (
                    h_hat.unsqueeze(-1).expand(b, n_obj, length),
                    e_hat.unsqueeze(-1).expand(b, n_obj, length),
                    p_state_matches_obs,
                    p_next_matches_obs,
                    c1_est.unsqueeze(-1).expand(b, n_obj, length),
                    c2_est.unsqueeze(-1).expand(b, n_obj, length),
                    regime_entropy.unsqueeze(-1).expand(b, n_obj, length),
                    prev_confidence,
                ),
                dim=-1,
            )

            return {
                "next_report_prob": next_prob,
                "state_post_prob": post_prob,
                "h_hat": h_hat,
                "e_hat": e_hat,
                "regime_entropy": regime_entropy,
                "c1_est": c1_est,
                "c2_est": c2_est,
                "features": feats,
            }

    def decide_on_contradiction(self, public: torch.Tensor, *, adaptive: bool = True) -> dict[str, torch.Tensor]:
        """Run online regime filter + coupled utility-regret metacog policy."""
        inf = self.infer_stream(public, adaptive=adaptive)
        logits = self.metacog_policy(inf["features"])
        probs = F.softmax(logits, dim=-1)
        inf["action_logits"] = logits
        inf["p_revise"] = probs[..., ACTION_REVISE_BELIEF]
        inf["action"] = logits.argmax(dim=-1)
        return inf

    def fit_metacog_policy(
        self,
        seed: int,
        device: torch.device | str,
        *,
        n_train_lives: int = 240,
        num_objects: int = 12,
        steps: int = 240,
        lr: float = 8e-3,
    ) -> dict[str, float]:
        """Train `EpistemicMetacogPolicy` directly on utility regret over synthetic lives.

        Strictly disjoint from test regimes & test seeds (`regime="train"` only!).
        """
        dev = torch.device(device)
        self.to(dev)
        torch.manual_seed(int(seed) + 777)
        for mod in self.metacog_policy.modules():
            if isinstance(mod, nn.Linear):
                mod.reset_parameters()

        # Generate half stationary, half switching training lives from uniform (h, e)
        n_half = max(2, n_train_lives // 2)
        pub_s, hid_s, _ = sample_regime_stream(seed + 10001, n_half, num_objects, dev, regime="train", switching=False)
        pub_w, hid_w, _ = sample_regime_stream(seed + 20002, n_half, num_objects, dev, regime="train", switching=True)
        pub = torch.cat((pub_s, pub_w), dim=0)
        hid = torch.cat((hid_s, hid_w), dim=0)

        with torch.no_grad():
            inf = self.infer_stream(pub, adaptive=True)
            cmask, utils = compute_contradiction_utilities(hid, pub)
            # Exclude object 0 where no prior objects exist yet so regime signal is present
            cmask[:, 0, :] = False
            fx = inf["features"][cmask].detach()
            ut = utils[cmask].detach()

        opt = torch.optim.AdamW(self.metacog_policy.parameters(), lr=lr, weight_decay=1e-3)
        final_regret = 0.0
        for step in range(steps):
            self.metacog_policy.train()
            prog = step / float(max(1, steps - 1))
            cur_lr = 5e-4 + (lr - 5e-4) * 0.5 * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            loss = self.metacog_policy.utility_regret_loss(fx, ut)
            loss.backward()
            opt.step()
            final_regret = float(loss.item())

        self.metacog_policy.eval()
        return {
            "train_contradictions": int(fx.shape[0]),
            "train_utility_regret": round(final_regret, 5),
        }


# ---------------------------------------------------------------------------
# Unified Faculty 2 Mind Container
# ---------------------------------------------------------------------------
class EpistemicActiveMind(nn.Module):
    """Unified ANRQ · Optimus-3 Faculty 2 (`EpistemicActiveMind`) combining E1, E2, and E3."""

    def __init__(
        self,
        *,
        num_values: int = ACTIVE_MODULUS,
        num_hypotheses: int = 64,
        eps_grid: tuple[float, ...] = DEFAULT_EPS_GRID,
    ) -> None:
        super().__init__()
        self.active_learner = EpistemicActiveLearner(
            num_values=num_values,
            num_hypotheses=num_hypotheses,
            eps_grid=eps_grid,
        )
        self.bool_synthesizer = RegeneratingBoolSynthesizer()
        self.regime_filter = OnlineRegimeFilter()


# ---------------------------------------------------------------------------
# Unified Multi-Seed Benchmark Harness (Suites E1, E2, E3)
# ---------------------------------------------------------------------------
def _mean(vals: list[float]) -> float:
    return round(sum(vals) / float(max(1, len(vals))), 4)


def _run_e1_seed(
    seed: int,
    device: torch.device,
    *,
    em_steps: int = 340,
    trials_per_rule: int = 3,
    unk_trials_per_level: int = 1,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    learner = EpistemicActiveLearner(ACTIVE_MODULUS, num_hypotheses=64, eps_grid=DEFAULT_EPS_GRID).to(device)
    em_info = learner.fit_em_bank(seed, steps=em_steps, batch_size=128, lr=0.14, device=device)

    # Matched Optimus-2 fixed-eps=0.15 baseline trained on the exact same unlabeled episodes!
    torch.manual_seed(seed)
    fixed_op2 = NoisyActiveBayesLearner(ACTIVE_MODULUS, num_hypotheses=64, assumed_noise=0.15).to(device)
    opt_f = torch.optim.Adam(fixed_op2.parameters(), lr=0.05)
    for step in range(em_steps):
        fixed_op2.train()
        ax, ay = sample_unlabeled_active_episodes(96, seed, step, device=device)
        opt_f.zero_grad(set_to_none=True)
        fixed_op2.em_discovery_loss(ax, ay).backward()
        opt_f.step()
    fixed_op2.eval()

    def run_episodes(
        episodes: list[NoisyActiveTeacherEpisode],
        budget: int,
        policy: str,
    ) -> tuple[float, float]:
        ok = tot = req = qtot = 0
        for ep_i, ep in enumerate(episodes):
            rng_p = random.Random(f"op3-e1-pol-{seed}-{policy}-{budget}-{ep_i}")
            for qi in range(budget):
                rem = budget - qi
                if policy == "passive":
                    qx = (ACTIVE_MODULUS - 1) - qi
                elif policy == "random":
                    avail = [x for x in range(ACTIVE_MODULUS) if x not in ep.queried_xs]
                    qx = rng_p.choice(avail)
                elif policy == "fixed_eps_op2":
                    qx = fixed_op2.select_query_eig(ep.queried_xs, ep.observed_ys, device)
                elif policy == "eig_unk":
                    qx = learner.select_query(
                        ep.queried_xs,
                        ep.observed_ys,
                        remaining_budget=rem,
                        allow_requery=True,
                        use_two_step=True,
                        device=device,
                    )
                else:
                    raise ValueError(f"Unknown E1 policy={policy!r}")
                ep.query_teacher(qx)

            bx = torch.tensor([ep.queried_xs], dtype=torch.long, device=device)
            by = torch.tensor([ep.observed_ys], dtype=torch.long, device=device)
            with torch.no_grad():
                if policy == "fixed_eps_op2":
                    _, _, pred_clean = fixed_op2.posterior(bx, by)
                else:
                    pred_clean = learner.posterior(bx, by)["pred_clean"]
            preds = pred_clean[0].argmax(dim=-1).tolist()
            c, t = ep.evaluate_clean_unqueried(preds)
            ok += c
            tot += t
            req += ep.requery_count
            qtot += ep.total_queries
        return ok / float(max(1, tot)), req / float(max(1, qtot))

    # E1a: Direct Optimus-2 G3 Rematch (15% teacher noise, K=3)
    eig_k3, eig_k3_req = run_episodes(
        make_noisy_active_episodes(seed, 0.15, trials_per_rule=trials_per_rule, tag="g3"), 3, "eig_unk"
    )
    rnd_k3, _ = run_episodes(
        make_noisy_active_episodes(seed, 0.15, trials_per_rule=trials_per_rule, tag="g3"), 3, "random"
    )
    pas_k3, _ = run_episodes(
        make_noisy_active_episodes(seed, 0.15, trials_per_rule=trials_per_rule, tag="g3"), 3, "passive"
    )

    # E1b: Unknown-Noise Suite (eps in {0.00, 0.15, 0.25}, K=3 and K=4)
    unk_acc_eig: list[float] = []
    unk_acc_fix: list[float] = []
    req_by_eps: dict[str, float] = {}
    acc_by_eps: dict[str, float] = {}
    for eps in UNKNOWN_NOISE_LEVELS:
        eps_key = f"{int(round(eps * 100))}pct"
        # Evaluate at K=4 so confirmatory re-querying under noise has rich signal while keeping K=3 rematch exact
        e_acc3, e_req3 = run_episodes(
            make_noisy_active_episodes(seed, eps, trials_per_rule=unk_trials_per_level, tag="unk3"), 3, "eig_unk"
        )
        f_acc3, _ = run_episodes(
            make_noisy_active_episodes(seed, eps, trials_per_rule=unk_trials_per_level, tag="unk3"), 3, "fixed_eps_op2"
        )
        e_acc4, e_req4 = run_episodes(
            make_noisy_active_episodes(seed, eps, trials_per_rule=unk_trials_per_level, tag="unk4"), 4, "eig_unk"
        )
        f_acc4, _ = run_episodes(
            make_noisy_active_episodes(seed, eps, trials_per_rule=unk_trials_per_level, tag="unk4"), 4, "fixed_eps_op2"
        )
        unk_acc_eig.extend([e_acc3, e_acc4])
        unk_acc_fix.extend([f_acc3, f_acc4])
        req_by_eps[eps_key] = 0.5 * (e_req3 + e_req4)
        acc_by_eps[eps_key] = 0.5 * (e_acc3 + e_acc4)

    return {
        "distinct_slots": em_info["distinct_slots"],
        "eig_k3": eig_k3,
        "random_k3": rnd_k3,
        "passive_k3": pas_k3,
        "margin_k3": eig_k3 - rnd_k3,
        "eig_k3_req": eig_k3_req,
        "unk_eig": sum(unk_acc_eig) / float(len(unk_acc_eig)),
        "unk_fixed": sum(unk_acc_fix) / float(len(unk_acc_fix)),
        "req_clean_0pct": req_by_eps["0pct"],
        "req_noisy_15pct": req_by_eps["15pct"],
        "req_noisy_25pct": req_by_eps["25pct"],
        "acc_by_eps": acc_by_eps,
    }


def _run_e2_seed(
    seed: int,
    *,
    worlds_per_panel: int = 16,
    budget: int = 12,
) -> dict[str, Any]:
    synth = RegeneratingBoolSynthesizer()
    cohort = make_dia34b_cohort(seed, worlds_per_panel=worlds_per_panel, budget=budget)
    arms = ("adaptive_regen", "random_regen", "planned_regen", "adaptive_noregen")
    exact_counts = {a: 0 for a in arms}
    total_worlds = len(cohort)
    per_panel_exact: dict[str, dict[str, int]] = {p: {a: 0 for a in arms} for p in BOOL_PANELS}
    parity_res_acc: dict[str, list[float]] = {a: [] for a in arms}

    for ep in cohort:
        panel = ep.panel_for_eval
        # Share the exact same initial synthesis cache across the 3 matched *_regen arms!
        init_cache = synth.synthesize_committee(ep.initial_mask, ep.initial_labels, use_gf2=True)
        for arm in arms:
            res = synth.solve_episode(
                ep,
                arm=arm,
                initial_cache=(init_cache if arm != "adaptive_noregen" else None),
            )
            exact_counts[arm] += int(res["exact"])
            per_panel_exact[panel][arm] += int(res["exact"])
            if panel == "parity_5way":
                parity_res_acc[arm].append(float(res["reserved_acc"]))

    return {
        "adaptive_regen_exact": exact_counts["adaptive_regen"] / float(total_worlds),
        "random_regen_exact": exact_counts["random_regen"] / float(total_worlds),
        "planned_regen_exact": exact_counts["planned_regen"] / float(total_worlds),
        "adaptive_noregen_exact": exact_counts["adaptive_noregen"] / float(total_worlds),
        "parity_res_adaptive": sum(parity_res_acc["adaptive_regen"]) / float(max(1, len(parity_res_acc["adaptive_regen"]))),
        "parity_res_random": sum(parity_res_acc["random_regen"]) / float(max(1, len(parity_res_acc["random_regen"]))),
        "per_panel_exact_rate": {
            p: {a: round(per_panel_exact[p][a] / float(worlds_per_panel), 4) for a in arms}
            for p in BOOL_PANELS
        },
    }


def _run_e3_seed(
    seed: int,
    device: torch.device,
    *,
    eval_lives: int = 128,
    eval_objects: int = 16,
    train_steps: int = 240,
) -> dict[str, Any]:
    filt = OnlineRegimeFilter().to(device)
    filt.fit_metacog_policy(seed, device, n_train_lives=240, num_objects=12, steps=train_steps)
    filt.eval()

    with torch.no_grad():
        # 1. Counterfactual contradiction probes (identical 00001 suffix, matched d=0.217!)
        cf_probs: dict[str, float] = {}
        cf_next: dict[str, float] = {}
        for reg in ("stable_noisy", "volatile_clean"):
            pub_cf, _, _ = make_counterfactual_contradiction_batch(
                seed + 3000, eval_lives, eval_objects, device, regime=reg
            )
            out_cf = filt.decide_on_contradiction(pub_cf, adaptive=True)
            cf_probs[reg] = float(out_cf["p_revise"][:, -1, 4].mean().item())
            cf_next[reg] = float(out_cf["next_report_prob"][:, -1, 4].mean().item())

        # 2. Midway regime switches: Adaptive vs Static Brier loss over final quarter!
        tail = slice((3 * eval_objects) // 4, None)
        sw_adapt_l: list[float] = []
        sw_stat_l: list[float] = []
        sw_oracle_l: list[float] = []
        for sw_reg in ("stable_to_volatile", "volatile_to_stable"):
            pub_sw, _, rates_sw = sample_regime_stream(
                seed + 4000, eval_lives, eval_objects, device, regime=sw_reg
            )
            y_tgt = pub_sw[:, :, 1:].float()
            p_ad = filt.infer_stream(pub_sw, adaptive=True)["next_report_prob"][:, :, :-1]
            p_st = filt.infer_stream(pub_sw, adaptive=False)["next_report_prob"][:, :, :-1]
            p_or, _ = oracle_hmm_filter(pub_sw, rates_sw[:, :, 0], rates_sw[:, :, 1])
            sw_adapt_l.append(float(((p_ad - y_tgt) ** 2)[:, tail].mean().item()))
            sw_stat_l.append(float(((p_st - y_tgt) ** 2)[:, tail].mean().item()))
            sw_oracle_l.append(float(((p_or[:, :, :-1] - y_tgt) ** 2)[:, tail].mean().item()))

        # 3. Counterfactual decision utility regret across matched regimes vs always-revise & always-hold
        pol_regrets: list[float] = []
        rev_regrets: list[float] = []
        hold_regrets: list[float] = []
        for reg in ("stable_noisy", "volatile_clean"):
            pub_u, hid_u, _ = sample_regime_stream(seed + 5000, eval_lives, eval_objects, device, regime=reg)
            out_u = filt.decide_on_contradiction(pub_u, adaptive=True)
            cmask, utils = compute_contradiction_utilities(hid_u, pub_u)
            cmask[:, :2, :] = False  # Evaluate after at least 2 prior objects
            if bool(cmask.any().item()):
                sel_u = utils[cmask]  # [N, 2]
                opt_u = sel_u.max(dim=-1).values
                act = out_u["action"][cmask]
                chosen_u = sel_u[torch.arange(sel_u.shape[0], device=device), act]
                pol_regrets.append(float((opt_u - chosen_u).mean().item()))
                rev_regrets.append(float((opt_u - sel_u[:, ACTION_REVISE_BELIEF]).mean().item()))
                hold_regrets.append(float((opt_u - sel_u[:, ACTION_HOLD_AND_CONFIRM]).mean().item()))

    return {
        "cf_p_revise_stable_noisy": cf_probs["stable_noisy"],
        "cf_p_revise_volatile_clean": cf_probs["volatile_clean"],
        "cf_next_p1_stable_noisy": cf_next["stable_noisy"],
        "cf_next_p1_volatile_clean": cf_next["volatile_clean"],
        "regime_separation_gap": cf_probs["volatile_clean"] - cf_probs["stable_noisy"],
        "next_p1_separation_gap": cf_next["volatile_clean"] - cf_next["stable_noisy"],
        "switch_brier_adaptive": sum(sw_adapt_l) / float(len(sw_adapt_l)),
        "switch_brier_static": sum(sw_stat_l) / float(len(sw_stat_l)),
        "switch_brier_oracle": sum(sw_oracle_l) / float(len(sw_oracle_l)),
        "policy_utility_regret": sum(pol_regrets) / float(max(1, len(pol_regrets))),
        "always_revise_regret": sum(rev_regrets) / float(max(1, len(rev_regrets))),
        "always_hold_regret": sum(hold_regrets) / float(max(1, len(hold_regrets))),
    }


def evaluate_epistemic_benchmark(
    seeds: list[int],
    device: torch.device | str,
    *,
    e1_em_steps: int = 340,
    e1_trials: int = 3,
    e2_worlds_per_panel: int = 16,
    e3_eval_lives: int = 128,
    e3_eval_objects: int = 16,
    e3_train_steps: int = 240,
) -> dict[str, Any]:
    """Run all three Optimus-3 Faculty 2 suites (E1, E2, E3) across `seeds` on `device`.

    100% deterministic given `seeds`, zero oracle leakage, device-agnostic (`cpu` & `cuda:0`).
    Returns clean JSON-serializable metrics with matched controls for every suite.
    """
    t0 = time.monotonic()
    dev = torch.device(device)
    seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("seeds must be non-empty")

    e1_rows = [_run_e1_seed(s, dev, em_steps=e1_em_steps, trials_per_rule=e1_trials) for s in seed_list]
    e2_rows = [_run_e2_seed(s, worlds_per_panel=e2_worlds_per_panel) for s in seed_list]
    e3_rows = [
        _run_e3_seed(s, dev, eval_lives=e3_eval_lives, eval_objects=e3_eval_objects, train_steps=e3_train_steps)
        for s in seed_list
    ]

    # Aggregate E1
    e1_eig = _mean([r["eig_k3"] for r in e1_rows])
    e1_rnd = _mean([r["random_k3"] for r in e1_rows])
    e1_pas = _mean([r["passive_k3"] for r in e1_rows])
    e1_margin = round(e1_eig - e1_rnd, 4)
    e1_unk_eig = _mean([r["unk_eig"] for r in e1_rows])
    e1_unk_fix = _mean([r["unk_fixed"] for r in e1_rows])
    req_0 = _mean([r["req_clean_0pct"] for r in e1_rows])
    req_15 = _mean([r["req_noisy_15pct"] for r in e1_rows])
    req_25 = _mean([r["req_noisy_25pct"] for r in e1_rows])
    e1_out = {
        "eig_k3_clean_mean": e1_eig,
        "random_k3_clean_mean": e1_rnd,
        "passive_k3_clean_mean": e1_pas,
        "eig_k3_margin_vs_random": e1_margin,
        "unknown_noise_eig_mean": e1_unk_eig,
        "unknown_noise_fixed_eps_mean": e1_unk_fix,
        "unknown_noise_margin_vs_fixed_eps": round(e1_unk_eig - e1_unk_fix, 4),
        "requery_rate_noisy_vs_clean": {
            "clean_0pct": req_0,
            "noisy_15pct": req_15,
            "noisy_25pct": req_25,
            "delta_25pct_vs_0pct": round(req_25 - req_0, 4),
        },
        "em_distinct_slots_mean": _mean([float(r["distinct_slots"]) for r in e1_rows]),
    }

    # Aggregate E2
    e2_ad_reg = _mean([r["adaptive_regen_exact"] for r in e2_rows])
    e2_rn_reg = _mean([r["random_regen_exact"] for r in e2_rows])
    e2_pl_reg = _mean([r["planned_regen_exact"] for r in e2_rows])
    e2_ad_no = _mean([r["adaptive_noregen_exact"] for r in e2_rows])
    par_ad = _mean([r["parity_res_adaptive"] for r in e2_rows])
    par_rn = _mean([r["parity_res_random"] for r in e2_rows])
    par_delta_pp = round((par_ad - par_rn) * 100.0, 4)
    e2_out = {
        "adaptive_regen_exact_rate": e2_ad_reg,
        "random_regen_exact_rate": e2_rn_reg,
        "planned_regen_exact_rate": e2_pl_reg,
        "adaptive_noregen_exact_rate": e2_ad_no,
        "parity_reserved_acc_adaptive_vs_random": {
            "adaptive": par_ad,
            "random": par_rn,
            "delta_pp": par_delta_pp,
            "passes_parity_guard_ge_neg2pp": bool(par_delta_pp >= -2.0),
        },
        "per_panel_exact_rate": {
            p: {
                arm: _mean([r["per_panel_exact_rate"][p][arm] for r in e2_rows])
                for arm in ("adaptive_regen", "random_regen", "planned_regen", "adaptive_noregen")
            }
            for p in BOOL_PANELS
        },
    }

    # Aggregate E3
    cf_st = _mean([r["cf_p_revise_stable_noisy"] for r in e3_rows])
    cf_vo = _mean([r["cf_p_revise_volatile_clean"] for r in e3_rows])
    sep_gap = round(cf_vo - cf_st, 4)
    sw_ad = _mean([r["switch_brier_adaptive"] for r in e3_rows])
    sw_st = _mean([r["switch_brier_static"] for r in e3_rows])
    sw_or = _mean([r["switch_brier_oracle"] for r in e3_rows])
    pol_reg = _mean([r["policy_utility_regret"] for r in e3_rows])
    rev_reg = _mean([r["always_revise_regret"] for r in e3_rows])
    hold_reg = _mean([r["always_hold_regret"] for r in e3_rows])
    e3_out = {
        "counterfactual_p_revise_stable_noisy": cf_st,
        "counterfactual_p_revise_volatile_clean": cf_vo,
        "regime_separation_gap": sep_gap,
        "counterfactual_next_p1_stable_noisy": _mean([r["cf_next_p1_stable_noisy"] for r in e3_rows]),
        "counterfactual_next_p1_volatile_clean": _mean([r["cf_next_p1_volatile_clean"] for r in e3_rows]),
        "switch_brier_adaptive_vs_static": {
            "adaptive": sw_ad,
            "static": sw_st,
            "oracle_ref": sw_or,
            "improvement": round(sw_st - sw_ad, 4),
        },
        "utility_regret_vs_always_revise": {
            "policy_regret": pol_reg,
            "always_revise_regret": rev_reg,
            "always_hold_regret": hold_reg,
            "improvement": round(rev_reg - pol_reg, 4),
        },
    }

    return {
        "faculty_id": "F2_epistemic_active_learning",
        "protocol_id": OP3_PROTOCOL_ID,
        "seeds": seed_list,
        "device": str(dev),
        "elapsed_s": round(time.monotonic() - t0, 2),
        # Suite sub-dictionaries
        "E1_noisy_active": e1_out,
        "E2_dia34b_regen": e2_out,
        "E3_regime_disambiguation": e3_out,
        # Top-level flat aliases matching the benchmark contract directly
        "eig_k3_clean_mean": e1_eig,
        "random_k3_clean_mean": e1_rnd,
        "passive_k3_clean_mean": e1_pas,
        "eig_k3_margin_vs_random": e1_margin,
        "unknown_noise_eig_mean": e1_unk_eig,
        "unknown_noise_fixed_eps_mean": e1_unk_fix,
        "requery_rate_noisy_vs_clean": e1_out["requery_rate_noisy_vs_clean"],
        "adaptive_regen_exact_rate": e2_ad_reg,
        "random_regen_exact_rate": e2_rn_reg,
        "planned_regen_exact_rate": e2_pl_reg,
        "adaptive_noregen_exact_rate": e2_ad_no,
        "parity_reserved_acc_adaptive_vs_random": e2_out["parity_reserved_acc_adaptive_vs_random"],
        "counterfactual_p_revise_stable_noisy": cf_st,
        "counterfactual_p_revise_volatile_clean": cf_vo,
        "regime_separation_gap": sep_gap,
        "switch_brier_adaptive_vs_static": e3_out["switch_brier_adaptive_vs_static"],
        "utility_regret_vs_always_revise": e3_out["utility_regret_vs_always_revise"],
    }


def build_epistemic_faculty_summary(benchmark_result: dict[str, Any]) -> FacultyEvalSummary:
    """Package `evaluate_epistemic_benchmark` output into the locked Optimus-3 contract."""
    return FacultyEvalSummary(
        faculty_id="F2_epistemic_active_learning",
        protocol_id=str(benchmark_result.get("protocol_id", OP3_PROTOCOL_ID)),
        seeds=list(benchmark_result["seeds"]),
        metrics={
            "E1_noisy_active": benchmark_result["E1_noisy_active"],
            "E2_dia34b_regen": benchmark_result["E2_dia34b_regen"],
            "E3_regime_disambiguation": benchmark_result["E3_regime_disambiguation"],
        },
        controls={
            "E1_random_k3": benchmark_result["random_k3_clean_mean"],
            "E1_passive_k3": benchmark_result["passive_k3_clean_mean"],
            "E1_fixed_eps_unknown_noise": benchmark_result["unknown_noise_fixed_eps_mean"],
            "E2_random_regen": benchmark_result["random_regen_exact_rate"],
            "E2_planned_regen": benchmark_result["planned_regen_exact_rate"],
            "E2_adaptive_noregen": benchmark_result["adaptive_noregen_exact_rate"],
            "E3_switch_brier_static": benchmark_result["switch_brier_adaptive_vs_static"]["static"],
            "E3_always_revise_regret": benchmark_result["utility_regret_vs_always_revise"]["always_revise_regret"],
        },
        notes=[
            "Zero oracle leakage across E1, E2, and E3.",
            "E1 preserves multiset re-query evidence and marginalizes unknown noise rates.",
            "E2 uses matched mid-budget regenerations across adaptive, random, and planned controls.",
            "E3 evaluates matched-disagreement (d=0.217) Stable-Noisy vs Volatile-Clean streams.",
        ],
    )


__all__ = [
    "DEFAULT_EPS_GRID",
    "EpistemicActiveLearner",
    "EpistemicActiveMind",
    "EpistemicMetacogPolicy",
    "JointEpistemicEstimator",
    "OnlineRegimeFilter",
    "RegeneratingBoolSynthesizer",
    "build_epistemic_faculty_summary",
    "evaluate_epistemic_benchmark",
]
