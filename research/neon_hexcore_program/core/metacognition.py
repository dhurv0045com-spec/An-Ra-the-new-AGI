"""M20 Grounded Metacognition, Partial Structural Verifier, N04 Verifier-Residual Stopping, and CE-19 Bisection."""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ACTION_CONTINUE = 0
ACTION_ANSWER = 1
ACTION_QUERY = 2
ACTION_ABSTAIN = 3
ACTION_NAMES = ("CONTINUE", "ANSWER", "QUERY", "ABSTAIN")


class PartialStructuralVerifier:
    """Exact symbolic verifier over visible partial transition clauses."""

    def __init__(self, states: Iterable[int]) -> None:
        self.states: Set[int] = set(states)

    def feasible_answers(self, edges: Dict[Tuple[int, int], int], start: int, ops: Sequence[int]) -> Dict[str, Any]:
        """Propagate feasible state sets across observed partial transitions.

        Returns feasible set, singleton certification flag, conflict flag, and per-step trace.
        """
        current: Set[int] = {start}
        conflict = False
        trajectory: List[Set[int]] = [set(current)]
        for op in ops:
            next_states: Set[int] = set()
            unknown_branch = False
            for st in current:
                if (st, op) in edges:
                    nxt = edges[(st, op)]
                    if nxt not in self.states:
                        conflict = True
                    else:
                        next_states.add(nxt)
                else:
                    unknown_branch = True
            current = set(self.states) if unknown_branch else next_states
            if not current:
                conflict = True
            trajectory.append(set(current))

        return {
            "feasible": sorted(current),
            "feasible_count": len(current),
            "certified_singleton": (len(current) == 1 and not conflict),
            "conflict": conflict,
            "trajectory": trajectory,
        }

    def verifier_features(
        self,
        logits: torch.Tensor,
        feasible: Sequence[int],
        conflict: bool,
        gauge_ambiguity: float = 0.0,
        budget_frac: float = 1.0,
        delta_norm: float = 0.0,
    ) -> torch.Tensor:
        """Build 8-dim grounded epistemic feature vector for VerifierResidualStoppingController."""
        probs = F.softmax(logits.float(), dim=-1)
        top2 = torch.topk(probs, k=min(2, probs.shape[-1]), dim=-1).values
        margin = (top2[..., 0] - top2[..., 1]) if top2.shape[-1] >= 2 else top2[..., 0]
        entropy = -(probs * probs.clamp(min=1e-9).log()).sum(dim=-1) / math.log(max(2, probs.shape[-1]))

        f_set = set(feasible)
        mass_outside = 1.0 - sum(float(probs[s].item()) for s in f_set if 0 <= s < probs.shape[-1])
        is_single = 1.0 if (len(f_set) == 1 and not conflict) else 0.0
        log_f = math.log(max(1, len(f_set))) / math.log(max(2, len(self.states)))
        return torch.tensor(
            [
                log_f,
                is_single,
                1.0 if conflict else 0.0,
                max(0.0, min(1.0, mass_outside)),
                float(gauge_ambiguity),
                float(entropy.item()),
                float(margin.item()),
                float(budget_frac),
            ],
            dtype=torch.float32,
            device=logits.device,
        )


class VerifierResidualStoppingController(nn.Module):
    """New Invention N04: Learned 4-action controller driven by structural verifier residual + epistemic ambiguity."""

    def __init__(self, hidden_dim: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 4),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


class PureInternalStoppingController(nn.Module):
    """Theorem 12 (CE-14) blind baseline using ONLY internal features [entropy, margin, delta_norm, budget_frac]."""

    def __init__(self, hidden_dim: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 4),
        )

    def forward(self, internal_features: torch.Tensor) -> torch.Tensor:
        return self.net(internal_features)


def counterfactual_bisection_localize(
    true_states: Sequence[int],
    pred_states: Sequence[int],
    erased_mask_ok: Optional[Callable[[int, int], bool]] = None,
) -> Dict[str, Any]:
    """CE-19 counterfactual binary bisection to locate first diverging transition step.

    Explicitly reports when many-to-one state erasure masks an earlier divergence at endpoint t=L.
    """
    L = len(true_states)
    if L == 0:
        return {"detected": False, "masked_at_end": False, "queries": 0, "found_step": None}
    end_diff = true_states[-1] != pred_states[-1]
    any_diff = any(a != b for a, b in zip(true_states, pred_states))
    if not end_diff:
        return {
            "detected": False,
            "masked_at_end": bool(any_diff),
            "true_first_divergence": next((i for i, (a, b) in enumerate(zip(true_states, pred_states)) if a != b), None),
            "queries": 1,
            "found_step": None,
        }

    lo, hi = 0, L - 1
    queries = 1
    while lo < hi:
        mid = (lo + hi) // 2
        queries += 1
        diff = true_states[mid] != pred_states[mid]
        if diff:
            hi = mid
        else:
            lo = mid + 1
    return {
        "detected": True,
        "masked_at_end": False,
        "queries": queries,
        "found_step": lo,
        "true_first_divergence": next((i for i, (a, b) in enumerate(zip(true_states, pred_states)) if a != b), None),
    }
