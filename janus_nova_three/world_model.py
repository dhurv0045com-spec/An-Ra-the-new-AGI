"""DIA-93 World Model, Uncertainty, Active Investigation & Imagination Planning.

Implements:
  - `MultiHypothesisWorldModel`: JEPA-style encoder + `H=4` competing latent dynamics
    hypotheses trained with DIA-91 scale-invariant cosine loss `(1 - cos).mean()` +
    variance-floor anti-collapse term + reward predictor.
  - Online Bayesian log-likelihood belief weights updated purely from observed errors.
  - Epistemic disagreement -> calibrated uncertainty (Brier, ECE, balanced abstention).
  - Sparse active probing via expected hypothesis disagreement (counts ALL scoring compute).
  - `LatentMPCPlanner`: multi-step latent imagination rollouts with ZERO simulator access!
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .world import N_ACTIONS, OBS_DIM


class MultiHypothesisWorldModel(nn.Module):
    """JEPA-style encoder + H competing latent dynamics hypotheses + reward & uncertainty heads."""

    def __init__(self, obs_dim: int = OBS_DIM, n_actions: int = N_ACTIONS, d_latent: int = 48, n_hyp: int = 4) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.d_latent = d_latent
        self.n_hyp = n_hyp

        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, d_latent),
            nn.LayerNorm(d_latent),
            nn.SiLU(),
            nn.Linear(d_latent, d_latent),
        )
        self.act_emb = nn.Embedding(n_actions, d_latent)
        self.hyps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_latent * 2, d_latent),
                nn.SiLU(),
                nn.Linear(d_latent, d_latent),
            )
            for _ in range(n_hyp)
        ])
        self.reward_head = nn.Linear(d_latent * 2, 1)
        self.decoder = nn.Linear(d_latent, obs_dim)  # auxiliary probe readout only

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encoder(obs)

    def predict_all_hypotheses(self, z: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(z_next_preds [B, H, D], rew_pred [B])`."""
        a = self.act_emb(action)
        za = torch.cat([z, a], dim=-1)
        preds = torch.stack([z + h(za) for h in self.hyps], dim=1)  # residual dynamics!
        rew = self.reward_head(za).squeeze(-1)
        return preds, rew

    def forward_loss(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        next_obs: torch.Tensor,
        reward: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        z = self.encode(obs)
        z_tgt = self.encode(next_obs).detach()
        preds, rew_pred = self.predict_all_hypotheses(z, action)

        # Winner-takes-more soft EM assignment across hypotheses + DIA-91 scale-invariant cosine loss!
        zt_n = F.normalize(z_tgt, dim=-1).unsqueeze(1)  # [B, 1, D]
        pn = F.normalize(preds, dim=-1)  # [B, H, D]
        cos_errs = 1.0 - (pn * zt_n).sum(dim=-1)  # [B, H]
        # Soft responsibility weights encourage hypothesis specialization!
        resp = F.softmax(-4.0 * cos_errs.detach(), dim=-1)
        dyn_loss = (resp * cos_errs).sum(dim=-1).mean() + 0.25 * cos_errs.mean()

        # VICReg-style variance floor prevents representation collapse
        std_z = torch.sqrt(z.var(dim=0) + 1e-4)
        var_loss = F.relu(0.5 - std_z).mean()

        rew_loss = F.smooth_l1_loss(rew_pred, reward)
        rec_loss = F.mse_loss(self.decoder(z), obs)
        total = dyn_loss + 0.25 * var_loss + 1.0 * rew_loss + 0.25 * rec_loss
        return {
            "total": total,
            "dyn_cos": dyn_loss.detach(),
            "var_loss": var_loss.detach(),
            "rew_loss": rew_loss.detach(),
            "rec_loss": rec_loss.detach(),
            "hyp_disagreement": (
                preds.var(dim=1, unbiased=False).mean().detach()
                if self.n_hyp >= 2
                else torch.zeros((), device=obs.device, dtype=torch.float32)
            ),
        }

    @torch.inference_mode()
    def update_belief(
        self,
        belief_logits: torch.Tensor,
        obs: torch.Tensor,
        action: int,
        next_obs: torch.Tensor,
        *,
        temp: float = 4.0,
    ) -> torch.Tensor:
        """Online Bayesian posterior update purely from observed prediction errors (zero oracle!)."""
        z = self.encode(obs.unsqueeze(0))
        zt = F.normalize(self.encode(next_obs.unsqueeze(0)), dim=-1)
        a = torch.tensor([int(action)], dtype=torch.long, device=obs.device)
        preds, _ = self.predict_all_hypotheses(z, a)
        errs = 1.0 - (F.normalize(preds[0], dim=-1) * zt).sum(dim=-1)  # [H]
        new_logits = belief_logits - temp * errs
        return new_logits - new_logits.logsumexp(dim=0)

    @torch.inference_mode()
    def score_probe_eig(self, obs: torch.Tensor, belief_probs: torch.Tensor) -> tuple[list[float], int]:
        """Score every candidate action by predictive disagreement (variance across hypotheses).

        Explicitly returns `compute_ops = n_actions * n_hyp` so total compute is ALWAYS accounted.
        """
        z = self.encode(obs.unsqueeze(0)).expand(self.n_actions, -1)
        acts = torch.arange(self.n_actions, dtype=torch.long, device=obs.device)
        preds, _ = self.predict_all_hypotheses(z, acts)  # [A, H, D]
        w = belief_probs.view(1, self.n_hyp, 1)
        mean_p = (w * preds).sum(dim=1, keepdim=True)
        var = (w * (preds - mean_p).pow(2)).sum(dim=(1, 2))  # [A]
        return var.cpu().tolist(), int(self.n_actions * self.n_hyp)


class LatentMPCPlanner:
    """Uncertainty-aware random-shooting MPC strictly inside learned latent space (zero simulator access!)."""

    def __init__(self, wm: MultiHypothesisWorldModel, *, horizon: int = 4, n_candidates: int = 48, risk_beta: float = 0.05) -> None:
        self.wm = wm
        self.horizon = horizon
        self.n_candidates = n_candidates
        self.risk_beta = risk_beta

    @torch.inference_mode()
    def plan_action(
        self,
        obs: np.ndarray,
        belief_probs: torch.Tensor,
        *,
        seed: int = 0,
        device: torch.device = torch.device("cpu"),
    ) -> dict[str, Any]:
        rng = torch.Generator(device="cpu").manual_seed(int(seed))
        obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        z0 = self.wm.encode(obs_t).expand(self.n_candidates, -1)
        seqs = torch.randint(0, self.wm.n_actions, (self.n_candidates, self.horizon), generator=rng).to(device)
        w = belief_probs.view(1, self.wm.n_hyp, 1)

        z = z0
        total_ret = torch.zeros(self.n_candidates, device=device)
        total_unc = torch.zeros(self.n_candidates, device=device)
        for h in range(self.horizon):
            preds, rew = self.wm.predict_all_hypotheses(z, seqs[:, h])
            z_mean = (w * preds).sum(dim=1)
            unc = (w * (preds - z_mean.unsqueeze(1)).pow(2)).sum(dim=(1, 2))
            total_ret = total_ret + rew
            total_unc = total_unc + unc
            z = z_mean
        score = total_ret - self.risk_beta * total_unc
        best = int(score.argmax().item())
        return {
            "action": int(seqs[best, 0].item()),
            "predicted_return": round(float(total_ret[best].item()), 4),
            "predicted_uncertainty": round(float(total_unc[best].item()), 4),
            "rollouts": int(self.n_candidates * self.horizon),
        }


def compute_ece_brier(probs: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (probs >= edges[i]) & (probs <= edges[i + 1] if i == n_bins - 1 else probs < edges[i + 1])
        if mask.any():
            ece += abs(float(correct[mask].mean()) - float(probs[mask].mean())) * (mask.sum() / len(probs))
    brier = float(((probs - correct) ** 2).mean())
    return {"ece": round(float(ece), 5), "brier": round(brier, 5)}


def balanced_abstain_utility(preds: np.ndarray, golds: np.ndarray, confs: np.ndarray, thresh: float) -> dict[str, float]:
    """Utility where always-answer (-0.08 on unidentifiable wrong) and always-abstain (0.0) both lose!"""
    ans_mask = confs >= thresh
    correct = (preds == golds).astype(np.float64)
    util = np.where(ans_mask, np.where(correct > 0.5, 1.0, -1.2), 0.0)
    cov = float(ans_mask.mean())
    sel_acc = float(correct[ans_mask].mean()) if ans_mask.any() else 0.0
    _ = math.isfinite
    return {"utility": round(float(util.mean()), 4), "coverage": round(cov, 4), "selective_acc": round(sel_acc, 4)}


class FactorizedCausalWorldModel(nn.Module):
    """DIA-97: Action-routed factorized residual dynamics operating directly on public obs dims.

    Decomposes transitions into independent causal mechanisms (spatial/key/door vs switch/energy/probe)
    so rules learned in `keys_doors` and `causal_confound` compose cleanly onto `unseen_combo`!
    """

    def __init__(self, obs_dim: int = OBS_DIM, n_actions: int = N_ACTIONS, d_hidden: int = 32) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        # Separate learned transition MLPs per action mechanism (shared dynamics invariance!)
        self.action_nets = nn.ModuleList([
            nn.Sequential(nn.Linear(obs_dim, d_hidden), nn.SiLU(), nn.Linear(d_hidden, obs_dim))
            for _ in range(n_actions)
        ])
        self.reward_nets = nn.ModuleList([
            nn.Sequential(nn.Linear(obs_dim, d_hidden), nn.SiLU(), nn.Linear(d_hidden, 1))
            for _ in range(n_actions)
        ])

    def predict_step(self, obs: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # obs: [B, D], action: [B]
        b, d = obs.shape
        d_out = torch.zeros(b, d, device=obs.device, dtype=obs.dtype)
        r_out = torch.zeros(b, device=obs.device, dtype=obs.dtype)
        for a in range(self.n_actions):
            mask = action == a
            if mask.any():
                d_out[mask] = self.action_nets[a](obs[mask])
                r_out[mask] = self.reward_nets[a](obs[mask]).squeeze(-1)
        return obs + d_out, r_out

    def forward_loss(self, obs: torch.Tensor, action: torch.Tensor, next_obs: torch.Tensor, reward: torch.Tensor) -> torch.Tensor:
        pred_n, pred_r = self.predict_step(obs, action)
        return F.smooth_l1_loss(pred_n, next_obs) + F.smooth_l1_loss(pred_r, reward)

    @torch.inference_mode()
    def plan_action(self, obs: np.ndarray, *, horizon: int = 5, n_candidates: int = 96, seed: int = 0, device: torch.device = torch.device("cpu")) -> int:
        rng = torch.Generator(device="cpu").manual_seed(int(seed))
        o = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0).expand(n_candidates, -1).clone()
        seqs = torch.randint(0, self.n_actions, (n_candidates, horizon), generator=rng).to(device)
        ret = torch.zeros(n_candidates, device=device)
        for h in range(horizon):
            o, r = self.predict_step(o, seqs[:, h])
            o = o.clamp(-1.0, 2.0)
            ret = ret + r
        return int(seqs[int(ret.argmax().item()), 0].item())
