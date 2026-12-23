"""Xavier 8 Executive, Self-Improving RLVR/GRPO Loop & Unified AGI Agent.

  1. MetacognitiveExecutive (detached stop-gradient):
       Inputs: pooled latent h.detach() + observable deliberation/memory/uncertainty stats
       Actions: {THINK_MORE, QUERY_INFO, VERIFY_COUNTERFACTUAL, ANSWER, ABSTAIN}
  2. VerifiableSelfImprover:
       - Phase 1: Supervised CE + PonderNet KL with HexCoreMuonV4Torch (Weyl spectral caps).
       - Phase 2: Verifiable-Outcome RLVR / GRPO self-play (zero oracle leakage!).
       - Phase 3: Sleep consolidation (post-preconditioning CSB-GSNP v2 + 0.0-drift SFPE).
  3. Xavier8 — Unified AGI Agent combining Core + Mind + Executive + Skill Graph.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .xavier7_core import HexCoreMuonV4Torch
from .xavier8_core import MultimodalSensorAdapter, Xavier8Config, Xavier8Core
from .xavier8_mind import (
    CausalCounterfactualCritic,
    LatentWorldSimulator,
    SpectralRBASkillGraph,
)


class MetacognitiveExecutive(nn.Module):
    """Detached 5-action cognitive executive choosing how to allocate compute & queries."""

    ACTIONS = ("THINK_MORE", "QUERY_INFO", "VERIFY_COUNTERFACTUAL", "ANSWER", "ABSTAIN")

    def __init__(self, d_model: int, hidden: int = 64):
        super().__init__()
        self.stat_dim = 8
        self.feat_proj = nn.Linear(d_model, 16)
        self.net = nn.Sequential(
            nn.Linear(16 + self.stat_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.policy_head = nn.Linear(hidden, len(self.ACTIONS))
        self.p_corr_head = nn.Linear(hidden, 1)

    @staticmethod
    def build_stats(
        *,
        p_conf: float,
        entropy: float,
        thought_residual: float,
        expected_steps: float,
        world_epi_var: float,
        query_cost: float,
        think_cost: float,
        abstain_reward: float,
    ) -> list[float]:
        return [
            float(p_conf),
            float(entropy),
            float(thought_residual),
            float(expected_steps),
            float(world_epi_var),
            float(query_cost),
            float(think_cost),
            float(abstain_reward),
        ]

    def forward(self, pooled_h: torch.Tensor, stats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = F.silu(self.feat_proj(pooled_h.detach()))
        h = self.net(torch.cat([z, stats], dim=-1))
        return self.policy_head(h), torch.sigmoid(self.p_corr_head(h)).squeeze(-1)


def compute_verifiable_reward(
    *,
    action: str,
    is_correct: bool,
    r_correct: float = 1.0,
    r_wrong: float = 1.0,
    r_abstain: float = 0.25,
    query_cost: float = 0.20,
    think_cost: float = 0.05,
    post_query_correct: bool | None = None,
) -> float:
    """Pure outcome-grounded reward (ZERO oracle leakage!)."""
    if action == "ANSWER":
        return float(r_correct if is_correct else -r_wrong)
    if action == "ABSTAIN":
        return float(r_abstain)
    if action == "QUERY_INFO":
        ok = bool(post_query_correct) if post_query_correct is not None else is_correct
        return float((r_correct if ok else -r_wrong) - query_cost)
    if action == "THINK_MORE":
        return float((r_correct if is_correct else -r_wrong) - think_cost)
    if action == "VERIFY_COUNTERFACTUAL":
        return float((r_correct if is_correct else -r_wrong) - 0.5 * think_cost)
    raise ValueError(f"unknown executive action: {action!r}")


def grpo_group_advantages(rewards: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Group-relative advantage normalization: A_i = (r_i - mean(r)) / (std(r) + eps)."""
    mean = rewards.mean(dim=-1, keepdim=True)
    std = rewards.std(dim=-1, unbiased=False, keepdim=True)
    return (rewards - mean) / std.clamp_min(eps)


class VerifiableSelfImprover:
    """Three-phase AGI learning cycle:
      Phase 1: HexCoreMuonV4Torch sequence CE + PonderNet KL
      Phase 2: Verifiable-outcome RLVR / GRPO policy refinement for MetacognitiveExecutive
      Phase 3: Sleep consolidation (post-preconditioning CSB-GSNP v2 + 0.0-drift SFPE)
    """

    def __init__(self, core: Xavier8Core, executive: MetacognitiveExecutive):
        self.core = core
        self.executive = executive

    def build_muon_optimizer(
        self,
        *,
        lr_muon: float = 1.5e-3,
        lr_adamw: float = 3.5e-4,
        lr_gate: float = 1e-3,
        weyl_check_every: int = 32,
    ) -> HexCoreMuonV4Torch:
        return HexCoreMuonV4Torch(
            self.core,
            lr_muon=lr_muon,
            lr_adamw=lr_adamw,
            lr_gate=lr_gate,
            weyl_check_every=weyl_check_every,
        )

    def phase1_step(
        self,
        byte_ids: torch.Tensor,
        opt: torch.optim.Optimizer,
        *,
        kl_weight: float = 0.02,
        n_thought_steps: int | None = None,
    ) -> dict:
        self.core.train()
        inp, tgt = byte_ids[:, :-1], byte_ids[:, 1:]
        logits, _, diag = self.core.forward_bytes(inp, n_thought_steps=n_thought_steps)
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1))
        loss = ce + kl_weight * diag["halt_kl"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.core.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        return {
            "loss": float(loss.detach().item()),
            "ce": float(ce.detach().item()),
            "halt_kl": float(diag["halt_kl"].detach().item()),
            "expected_steps": float(diag["expected_steps"]),
        }

    def phase2_grpo_step(
        self,
        pooled_h: torch.Tensor,
        stats: torch.Tensor,
        rewards_per_action: torch.Tensor,
        opt_exec: torch.optim.Optimizer,
        *,
        entropy_bonus: float = 0.01,
    ) -> dict:
        """Exact expectation-GRPO update across the 5 cognitive actions per batch item.

        `rewards_per_action`: [B, 5] verifiable outcome rewards realized for each action.
        Uses group-relative advantages A_i = (r_i - mean) / (std + eps) so gradients strictly
        amplify verifiable higher-utility cognitive choices with zero oracle class targets!
        """
        self.executive.train()
        logits, _ = self.executive(pooled_h.detach(), stats)
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        adv = grpo_group_advantages(rewards_per_action.detach())
        # Policy gradient objective: maximize sum_a pi(a) * A(a) + entropy_bonus * H(pi)
        pg_loss = -(probs * adv).sum(dim=-1).mean()
        entropy = -(probs * log_probs).sum(dim=-1).mean()
        loss = pg_loss - entropy_bonus * entropy
        opt_exec.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.executive.parameters(), 1.0)
        opt_exec.step()
        with torch.no_grad():
            chosen = probs.argmax(dim=-1)
            realized = rewards_per_action.gather(-1, chosen.unsqueeze(-1)).squeeze(-1).mean()
        return {
            "pg_loss": float(pg_loss.detach().item()),
            "entropy": float(entropy.detach().item()),
            "mean_realized_reward": float(realized.item()),
        }

    @torch.no_grad()
    def phase3_sleep_consolidate(
        self,
        replay_bytes: torch.Tensor,
        *,
        energy_threshold: float = 0.88,
        sfpe_add_rank: int = 4,
    ) -> dict:
        ranks = self.core.calibrate_subspace(replay_bytes, energy_threshold=energy_threshold)
        probe_x = replay_bytes[: min(4, len(replay_bytes))].to(self.core.byte_emb.weight.device)
        self.core.eval()
        y_before = self.core(probe_x)
        grown = 0
        for layer in self.core.subspace_layers().values():
            grown += layer.expand_if_saturated(threshold=0.75, add_rank=sfpe_add_rank, max_total_rank=96)
        y_after = self.core(probe_x)
        drift = float((y_before - y_after).abs().max().item())
        return {"protected_ranks": ranks, "sfpe_rank_added": grown, "sfpe_logit_drift": drift}


class Xavier8:
    """Unified AGI Agent: Core + Mind + Executive + Skill Graph."""

    FORMAT = "xavier-8"

    def __init__(
        self,
        cfg: Xavier8Config | None = None,
        *,
        scale: str = "24m",
        device: str = "cuda",
    ):
        dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
        self.device = dev
        self.cfg = cfg if cfg is not None else Xavier8Config.for_scale(scale)
        self.core = Xavier8Core(cfg=self.cfg).to(dev)
        self.sensor_adapter = MultimodalSensorAdapter(self.cfg.d_model).to(dev)
        self.world_model = LatentWorldSimulator(self.cfg.d_model, n_actions=8, hidden=max(64, self.cfg.d_model // 2)).to(dev)
        self.executive = MetacognitiveExecutive(self.cfg.d_model).to(dev)
        self.critic = CausalCounterfactualCritic(self.core.score_choices)
        self.skill_graph = SpectralRBASkillGraph()
        self.improver = VerifiableSelfImprover(self.core, self.executive)

    @torch.no_grad()
    def think_and_act(
        self,
        prompt: str,
        candidates: Sequence[str],
        *,
        query_cost: float = 0.20,
        think_cost: float = 0.05,
        abstain_reward: float = 0.25,
        query_fn: Callable[[], str] | None = None,
        use_system2_on_think: bool = True,
    ) -> dict:
        """Full unified cognitive cycle: System-1 -> Metacognitive decision -> optional System-2 / Query."""
        self.core.eval()
        self.executive.eval()
        ids = torch.tensor([self.core.encode_text(prompt, max_len=128)], device=self.device)
        _, h, diag1 = self.core.forward_bytes(ids, n_thought_steps=1)
        pooled = h.mean(dim=1)
        sc1 = self.core.score_choices([prompt], [list(candidates)], n_thought_steps=1)[0]
        vals = torch.tensor([sc1[c] for c in candidates], dtype=torch.float32)
        probs = vals.softmax(dim=-1)
        p_conf = float(probs.max().item())
        entropy = float(-(probs * probs.clamp_min(1e-8).log()).sum().item() / max(1e-6, math.log(max(2, len(candidates)))))
        last_res = diag1["step_residuals"][-1] if diag1["step_residuals"] else 0.0
        stats = torch.tensor(
            [
                MetacognitiveExecutive.build_stats(
                    p_conf=p_conf,
                    entropy=entropy,
                    thought_residual=last_res,
                    expected_steps=diag1["expected_steps"],
                    world_epi_var=0.0,
                    query_cost=query_cost,
                    think_cost=think_cost,
                    abstain_reward=abstain_reward,
                )
            ],
            device=self.device,
        )
        pol_logits, p_est = self.executive(pooled, stats)
        exec_action = MetacognitiveExecutive.ACTIONS[int(pol_logits.argmax(-1).item())]
        chosen = max(sc1.items(), key=lambda kv: kv[1])[0]
        steps_used = 1
        if exec_action == "THINK_MORE" and use_system2_on_think:
            sc2 = self.core.score_choices([prompt], [list(candidates)], n_thought_steps=self.cfg.max_thought_steps)[0]
            chosen = max(sc2.items(), key=lambda kv: kv[1])[0]
            steps_used = self.cfg.max_thought_steps
        elif exec_action == "QUERY_INFO" and query_fn is not None:
            chosen = query_fn()
        elif exec_action == "ABSTAIN":
            chosen = "ABSTAIN"
        return {
            "executive_action": exec_action,
            "answer": chosen,
            "p_est": float(p_est.item()),
            "thought_steps_used": steps_used,
            "s1_scores": sc1,
        }

    def param_summary(self) -> dict:
        cs = self.core.param_summary()
        wm_p = sum(p.numel() for p in self.world_model.parameters())
        ex_p = sum(p.numel() for p in self.executive.parameters())
        sn_p = sum(p.numel() for p in self.sensor_adapter.parameters())
        cs.update(
            {
                "world_model_params": wm_p,
                "executive_params": ex_p,
                "sensor_adapter_params": sn_p,
                "grand_total_agi_params": cs["total_params"] + wm_p + ex_p + sn_p,
            }
        )
        return cs

    def save(self, path: str | Path) -> None:
        torch.save(
            {
                "format": self.FORMAT,
                "core": self.core.export_state(),
                "sensor_adapter": {k: v.detach().cpu() for k, v in self.sensor_adapter.state_dict().items()},
                "world_model": {k: v.detach().cpu() for k, v in self.world_model.state_dict().items()},
                "executive": {k: v.detach().cpu() for k, v in self.executive.state_dict().items()},
            },
            Path(path),
        )

    @classmethod
    def load(cls, path: str | Path, device: str = "cuda") -> "Xavier8":
        payload = torch.load(Path(path), weights_only=True, map_location="cpu")
        if payload.get("format") != cls.FORMAT:
            raise ValueError(f"unsupported format: {payload.get('format')}")
        cfg = Xavier8Config(**payload["core"]["cfg"])
        agent = cls(cfg=cfg, device=device)
        agent.core.restore_state(payload["core"])
        agent.sensor_adapter.load_state_dict(payload["sensor_adapter"])
        agent.world_model.load_state_dict(payload["world_model"])
        agent.executive.load_state_dict(payload["executive"])
        return agent
