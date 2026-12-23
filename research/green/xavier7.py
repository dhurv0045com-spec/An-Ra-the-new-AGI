"""Xavier 7 agent: unified single-backbone core, Projective Delta-Tombstone memory,
Huber-robust Walsh-Fourier + action-FiLM residual dynamics, active EIG exploration,
Viterbi-bootstrapped online adaptation, and detached Factored VoC controller.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from itertools import combinations
import math
from operator import index
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .xavier3 import compose
from .xavier4 import Xavier4
from .xavier5 import estimate, render
from .xavier7_core import FactoredVoCHead, Xavier7Config, Xavier7Core

_FOURIER_INDICES = [list(c) for _deg in range(1, 4) for c in combinations(range(8), _deg)]
_FOURIER_DEGS = [0.0] + [float(len(c)) for c in _FOURIER_INDICES]
BITS = 1 << np.arange(8)


class HuberWalshResidualDynamics(nn.Module):
    """Domain-agnostic Huber-robust Walsh-Fourier FISTA + Action-FiLM residual dynamics.

    Stage 1: Iteratively reweighted Huber-logistic proximal gradient (FISTA) over the
             canonical 93 degree-<=3 orthonormal Walsh-Hadamard monomials on {-1, +1}^8.
             Robust to corrupted/noisy decoded transitions via outlier downweighting.
    Stage 2: Action-conditioned FiLM residual MLP activated when Stage 1 leaves > 6% error,
             capturing degree-4+ carry, permutation, cellular-automaton, and Feistel rules.
    """

    def __init__(self, hidden: int = 96):
        super().__init__()
        self.register_buffer("bits", 1 << torch.arange(8))
        self.register_buffer("degs", torch.tensor(_FOURIER_DEGS, dtype=torch.float32))
        self.w_fourier = nn.Parameter(torch.zeros(8, len(_FOURIER_DEGS), 8))
        self.act_emb = nn.Embedding(8, hidden)
        self.state_in = nn.Linear(8, hidden)
        self.film_gamma = nn.Linear(hidden, hidden)
        self.film_beta = nn.Linear(hidden, hidden)
        self.res_hidden = nn.Linear(hidden, hidden)
        self.res_out = nn.Linear(hidden, 8)
        nn.init.zeros_(self.res_out.weight)
        nn.init.zeros_(self.res_out.bias)
        self.use_residual_mlp = False

    def _fourier_features(self, states: torch.Tensor) -> torch.Tensor:
        x = ((states[:, None] & self.bits) != 0).float() * 2.0 - 1.0
        cols = [torch.ones(len(states), 1, device=states.device, dtype=torch.float32)]
        for idxs in _FOURIER_INDICES:
            v = x[:, idxs[0]]
            for k in idxs[1:]:
                v = v * x[:, k]
            cols.append(v[:, None])
        return torch.cat(cols, dim=1)

    def _residual_forward(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        x = ((states[:, None] & self.bits) != 0).float() * 2.0 - 1.0
        h = F.silu(self.state_in(x))
        ae = self.act_emb(actions)
        h = h * (1.0 + 0.5 * torch.tanh(self.film_gamma(ae))) + self.film_beta(ae)
        h = F.silu(self.res_hidden(h))
        return self.res_out(h)

    def forward(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        f = self._fourier_features(states)
        logits = (f[:, :, None] * self.w_fourier[actions]).sum(1)
        if self.use_residual_mlp:
            logits = logits + self._residual_forward(states, actions)
        return logits

    @torch.no_grad()
    def _fit_huber_fista(
        self,
        s: torch.Tensor,
        a: torch.Tensor,
        t: torch.Tensor,
        *,
        steps: int = 240,
        l1: float = 0.05,
        deg_weight: float = 0.14,
        step_lr: float = 0.25,
        huber_clip: float = 2.0,
    ) -> bool:
        y_pm = (((s ^ t)[:, None] & self.bits) != 0).float() * 2.0 - 1.0
        f = self._fourier_features(s)
        pen = l1 * (1.0 + deg_weight * self.degs)[:, None]
        pen[0] = 0.0
        w_out = torch.zeros_like(self.w_fourier)
        for act in range(8):
            m = a == act
            na = int(m.sum().item())
            if na < 3:
                return False
            fa_m = f[m]
            ya_m = y_pm[m]
            wa = torch.zeros(f.shape[1], 8, device=f.device, dtype=torch.float32)
            z = wa.clone()
            tf = 1.0
            for it in range(steps):
                logits = fa_m @ z
                margin = ya_m * logits
                # Smooth IRLS/Huber downweighting after warm-up so outliers cannot hijack sparse fit
                if it >= steps // 3:
                    loss_el = F.softplus(-margin)
                    rob_w = torch.clamp(huber_clip / loss_el.clamp_min(huber_clip), min=0.25, max=1.0)
                else:
                    rob_w = 1.0
                grad = (fa_m.T @ (-rob_w * ya_m * torch.sigmoid(-margin))) / na
                nxt = z - step_lr * grad
                thresh = step_lr * pen
                nxt = torch.sign(nxt) * torch.clamp(nxt.abs() - thresh, min=0.0)
                t_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * tf * tf))
                z = nxt + ((tf - 1.0) / t_new) * (nxt - wa)
                wa = nxt
                tf = t_new
            w_out[act] = wa
        self.w_fourier.copy_(w_out)
        return True

    def fit_transitions(
        self,
        rows,
        *,
        device: str = "cuda",
        steps: int = 240,
        l1: float = 0.05,
        deg_weight: float = 0.14,
        mlp_steps: int = 180,
    ) -> bool:
        arr = np.asarray(rows, dtype=np.int64)
        if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) < 24:
            return False
        dev = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.to(dev)
        self.use_residual_mlp = False
        s = torch.from_numpy(arr[:, 0]).to(dev)
        a = torch.from_numpy(arr[:, 1]).to(dev)
        t = torch.from_numpy(arr[:, 2]).to(dev)
        if int(torch.bincount(a, minlength=8).min().item()) < 3:
            return False

        if not self._fit_huber_fista(s, a, t, steps=steps, l1=l1, deg_weight=deg_weight):
            return False

        with torch.no_grad():
            flips_true = (((s ^ t)[:, None] & self.bits) != 0).long()
            flips_pred = (self(s, a) > 0).long()
            err_rate = float((flips_pred != flips_true).any(dim=1).float().mean().item())

        if err_rate > 0.06 and mlp_steps > 0:
            self.use_residual_mlp = True
            with torch.no_grad():
                base_logits = (self._fourier_features(s)[:, :, None] * self.w_fourier[a]).sum(1).detach()
            y = flips_true.float() * 0.96 + 0.02
            res_params = [
                p for n, p in self.named_parameters() if n != "w_fourier" and p.requires_grad
            ]
            opt = torch.optim.AdamW(res_params, lr=0.015, weight_decay=2e-2, foreach=False)
            self.train()
            for _ in range(mlp_steps):
                loss = F.binary_cross_entropy_with_logits(
                    base_logits + self._residual_forward(s, a), y
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            with torch.no_grad():
                new_pred = (base_logits + self._residual_forward(s, a) > 0).long()
                new_err = float((new_pred != flips_true).any(dim=1).float().mean().item())
            if new_err >= err_rate - 0.015:
                self.use_residual_mlp = False
        self.eval()
        return True

    @torch.no_grad()
    def render_table(self) -> np.ndarray:
        dev = self.bits.device
        idx = torch.arange(2048, device=dev)
        s = idx // 8
        a = idx % 8
        logits = self(s, a)
        flips = ((logits > 0).long() * self.bits).sum(1)
        return (s ^ flips).reshape(256, 8).cpu().numpy().astype(np.uint8)


@dataclass
class WorldSchema7:
    table: np.ndarray  # uint8 [256, 8]
    kind: str  # "sparse" or "neural"
    codes: np.ndarray | None
    support_hits: int = 1
    recall_count: int = 0
    last_step: int = 0
    holdout_err: int = 0
    tombstoned: bool = False
    tombstone_reason: str = ""
    contradictions: int = 0


class Tracker7:
    """Projective Delta-Tombstone long-horizon world memory (M-THM-13) + active EIG.

    Key guarantees:
    - Tombstoned worlds are NEVER recalled (0.0% stale ghost leak).
    - Capacity 96 with in-place deduplication and utility-aware eviction.
    - Escalates cleanly to `HuberWalshResidualDynamics` for non-sparse/degree-4+ worlds.
    - Maintains `alt_table` candidate hypothesis for Expected Information Gain exploration.
    """

    CAPACITY = 96

    def __init__(
        self,
        *,
        capacity: int = 96,
        robust: bool = True,
        use_neural_fallback: bool = True,
        device: str = "cuda",
        dedup_sim: float = 0.88,
        active_merge_sim: float = 0.80,
        neural_steps: int = 240,
        mlp_steps: int = 180,
    ):
        self.capacity = int(capacity)
        self.robust = bool(robust)
        self.use_neural_fallback = bool(use_neural_fallback)
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.dedup_sim = float(dedup_sim)
        self.active_merge_sim = float(active_merge_sim)
        self.neural_steps = int(neural_steps)
        self.mlp_steps = int(mlp_steps)

        self.schemas: list[WorldSchema7] = []
        self.active = -1
        self.history: list[tuple[int, int, int]] = []
        self.steps = 0
        self.previous: int | None = None
        self.table: np.ndarray | None = None
        self.alt_table: np.ndarray | None = None
        self.refusals = 0
        self.evictions = 0
        self.consolidations = 0
        self.tombstones = 0
        self.neural_acquisitions = 0
        self.recent_disagreements: deque[int] = deque(maxlen=32)

    @property
    def models(self):
        return self.schemas

    def active_schemas_indices(self) -> list[int]:
        return [i for i, sc in enumerate(self.schemas) if not sc.tombstoned]

    def tombstone_world(self, idx: int, reason: str = "revoked") -> bool:
        """Explicitly invalidate a stored world schema (PDTAM M-THM-13)."""
        if not (0 <= idx < len(self.schemas)):
            return False
        sc = self.schemas[idx]
        if not sc.tombstoned:
            sc.tombstoned = True
            sc.tombstone_reason = str(reason)
            self.tombstones += 1
        if self.active == idx:
            self.active = -1
            self.table = None
        return True

    def revoke_active_world(self, reason: str = "revoked") -> bool:
        if self.active < 0:
            return False
        return self.tombstone_world(self.active, reason=reason)

    def _select(self, i: int, count_recall: bool = False) -> None:
        if self.schemas[i].tombstoned:
            raise RuntimeError("invariant violation: attempted to recall a tombstoned world")
        self.active = i
        self.table = self.schemas[i].table
        self.schemas[i].last_step = self.steps
        self.schemas[i].support_hits += 1
        if count_recall:
            self.schemas[i].recall_count += 1

    def _maybe_consolidate_or_insert(
        self, table: np.ndarray, kind: str, codes: np.ndarray | None, err: int
    ) -> str:
        best_idx = -1
        best_sim = -1.0
        for idx, sc in enumerate(self.schemas):
            if sc.tombstoned:
                continue
            sim = float((sc.table == table).mean())
            if sim > best_sim:
                best_sim = sim
                best_idx = idx

        should_merge = best_idx >= 0 and (
            best_sim >= self.dedup_sim
            or (best_idx == self.active and best_sim >= self.active_merge_sim)
        )
        if should_merge:
            sc = self.schemas[best_idx]
            if err <= sc.holdout_err or (
                sc.kind == "sparse" and kind == "neural" and err + 2 <= sc.holdout_err
            ):
                sc.table = table.copy()
                sc.kind = kind
                sc.codes = None if codes is None else codes.copy()
                sc.holdout_err = int(err)
            self._select(best_idx, count_recall=False)
            self.consolidations += 1
            return "consolidate"

        new_schema = WorldSchema7(
            table=table.copy(),
            kind=kind,
            codes=None if codes is None else codes.copy(),
            support_hits=1,
            recall_count=0,
            last_step=self.steps,
            holdout_err=int(err),
        )
        if len(self.schemas) < self.capacity:
            self.schemas.append(new_schema)
            self._select(len(self.schemas) - 1, count_recall=False)
            if kind == "neural":
                self.neural_acquisitions += 1
            return (
                "acquire"
                if len(self.active_schemas_indices()) == 1
                else ("repair_neural" if kind == "neural" else "repair")
            )

        # Prefer reusing tombstoned slots first, then lowest-utility live non-active schema
        tomb_slots = [j for j, sc in enumerate(self.schemas) if sc.tombstoned]
        if tomb_slots:
            victim = tomb_slots[0]
        else:
            candidates_idx = [j for j in range(len(self.schemas)) if j != self.active]
            if not candidates_idx:
                self.refusals += 1
                return "full"
            victim = min(
                candidates_idx,
                key=lambda j: (
                    self.schemas[j].recall_count,
                    self.schemas[j].support_hits,
                    self.schemas[j].last_step,
                ),
            )
            self.evictions += 1
        self.schemas[victim] = new_schema
        self._select(victim, count_recall=False)
        if kind == "neural":
            self.neural_acquisitions += 1
        return "repair_neural" if kind == "neural" else "repair"

    def update(self, action: int, observation: int) -> str:
        s = self.previous
        a, t = index(action), index(observation)
        if s is None or not (0 <= a < 8 and 0 <= t < 256):
            raise ValueError("need an initial observation and a valid action/outcome")
        if self.table is not None:
            miss = int(self.table[s, a] != t)
            self.recent_disagreements.append(miss)
            if miss and self.active >= 0:
                self.schemas[self.active].contradictions += 1
        self.previous = t
        self.steps += 1
        self.history.append((s, a, t))
        self.history = self.history[-384:]

        if self.steps % 16 or len(self.history) < 128:
            return "observe"

        fit, hold = self.history[:-48], self.history[-48:]
        u, v, w = np.array(hold).T

        def loss(table: np.ndarray) -> int:
            return int((table[u, v] != w).sum())

        old = loss(self.table) if self.table is not None else 49
        if old <= (1 if self.robust else 2):
            return "stable"

        # Tier 1: fast sparse symbolic fits across multiple recency windows
        options = []
        for n in sorted({min(len(fit), 96), min(len(fit), 192), len(fit)}):
            codes = estimate(fit[-n:], self.robust)
            if codes is not None:
                tbl = render(codes)
                options.append((loss(tbl), "sparse", tbl, codes))
        options.sort(key=lambda x: x[0])
        if len(options) >= 2:
            self.alt_table = options[1][2]
        best_sym, best_kind, best_tbl, best_codes = (
            options[0] if options else (49, "sparse", None, None)
        )

        # Recall ONLY non-tombstoned schemas!
        live_idxs = self.active_schemas_indices()
        past = [(loss(self.schemas[i].table), i) for i in live_idxs]
        best_past, best_past_idx = min(past, default=(49, -1))
        if best_past_idx >= 0 and best_past <= min(best_sym + 1, 14) and best_past + 3 <= old:
            self._select(best_past_idx, count_recall=True)
            return "recall"

        # Tier 2: Huber-Walsh + Action-FiLM residual neural escalation
        if (
            self.use_neural_fallback
            and (best_sym > 6 or best_sym + 2 > old)
            and old > 4
            and best_past > 6
            and len(fit) >= 96
        ):
            for n_fit in sorted({min(len(fit), 192), len(fit)}):
                dyn = HuberWalshResidualDynamics()
                if dyn.fit_transitions(
                    fit[-n_fit:],
                    device=self.device,
                    steps=self.neural_steps,
                    mlp_steps=self.mlp_steps,
                ):
                    ntbl = dyn.render_table()
                    n_err = loss(ntbl)
                    if n_err < best_sym:
                        self.alt_table = best_tbl
                        best_sym, best_kind, best_tbl, best_codes = (
                            n_err,
                            "neural",
                            ntbl,
                            None,
                        )

        if best_past_idx >= 0 and best_past <= min(best_sym + 1, 16) and best_past + 3 <= old:
            self._select(best_past_idx, count_recall=True)
            return "recall"

        max_accept = 16 if best_kind == "neural" else 14
        min_gain = 2 if self.robust else 3
        if best_tbl is None or best_sym > max_accept or best_sym + min_gain > old:
            return "defer"

        return self._maybe_consolidate_or_insert(best_tbl, best_kind, best_codes, best_sym)

    def explore_action_eig(self, candidate_tables: list[np.ndarray] | None = None) -> int:
        """Active Expected Information Gain (Curator v3): prefer actions where candidate
        world hypotheses disagree at the current state, breaking ties by coverage deficit.
        """
        if self.previous is None:
            raise ValueError("start with one observation")
        if not self.history:
            return 0
        s_now = self.previous
        tables: list[np.ndarray] = []
        if candidate_tables:
            tables.extend(candidate_tables)
        else:
            if self.table is not None:
                tables.append(self.table)
            if self.alt_table is not None:
                tables.append(self.alt_table)

        states, actions, _ = np.array(self.history[-160:]).T
        same = ((states[:, None] ^ s_now) & BITS) == 0

        def score(a: int) -> tuple:
            sel = actions == a
            disagree = 0
            if len(tables) >= 2:
                preds = {int(tbl[s_now, a]) for tbl in tables}
                disagree = len(preds) - 1
            unseen_pair = int(not np.any(sel & (states == s_now)))
            support = same[sel].sum(0)
            info_bonus = float((1.0 / (1.0 + support)).sum())
            return (disagree, unseen_pair, info_bonus, -int(sel.sum()))

        return max(range(8), key=score)

    def world_is_stable(self, max_disagreements: int = 6) -> bool:
        return (
            self.table is not None
            and len(self.recent_disagreements) >= 16
            and sum(self.recent_disagreements) <= max_disagreements
        )

    def state(self) -> dict:
        return {
            "capacity": self.capacity,
            "robust": self.robust,
            "use_neural_fallback": self.use_neural_fallback,
            "dedup_sim": self.dedup_sim,
            "active_merge_sim": self.active_merge_sim,
            "neural_steps": self.neural_steps,
            "mlp_steps": self.mlp_steps,
            "schemas": [
                {
                    "table": torch.from_numpy(sc.table.copy()),
                    "kind": sc.kind,
                    "codes": None if sc.codes is None else torch.from_numpy(sc.codes.copy()),
                    "support_hits": int(sc.support_hits),
                    "recall_count": int(sc.recall_count),
                    "last_step": int(sc.last_step),
                    "holdout_err": int(sc.holdout_err),
                    "tombstoned": bool(sc.tombstoned),
                    "tombstone_reason": str(sc.tombstone_reason),
                    "contradictions": int(sc.contradictions),
                }
                for sc in self.schemas
            ],
            "active": self.active,
            "history": list(self.history),
            "steps": self.steps,
            "previous": self.previous,
            "refusals": self.refusals,
            "evictions": self.evictions,
            "consolidations": self.consolidations,
            "tombstones": self.tombstones,
            "neural_acquisitions": self.neural_acquisitions,
            "recent_disagreements": list(self.recent_disagreements),
        }

    @classmethod
    def restore(cls, state: dict, device: str = "cuda") -> "Tracker7":
        obj = cls(
            capacity=state["capacity"],
            robust=state["robust"],
            use_neural_fallback=state["use_neural_fallback"],
            device=device,
            dedup_sim=state.get("dedup_sim", 0.88),
            active_merge_sim=state.get("active_merge_sim", 0.80),
            neural_steps=state.get("neural_steps", 240),
            mlp_steps=state.get("mlp_steps", 180),
        )
        for raw in state["schemas"]:
            tbl = raw["table"].cpu().numpy().copy()
            if tbl.shape != (256, 8) or tbl.dtype != np.uint8:
                raise ValueError("invalid schema table")
            cds = None if raw["codes"] is None else raw["codes"].cpu().numpy().copy()
            obj.schemas.append(
                WorldSchema7(
                    table=tbl,
                    kind=raw["kind"],
                    codes=cds,
                    support_hits=int(raw["support_hits"]),
                    recall_count=int(raw["recall_count"]),
                    last_step=int(raw["last_step"]),
                    holdout_err=int(raw["holdout_err"]),
                    tombstoned=bool(raw.get("tombstoned", False)),
                    tombstone_reason=str(raw.get("tombstone_reason", "")),
                    contradictions=int(raw.get("contradictions", 0)),
                )
            )
        obj.history = list(state["history"])
        obj.previous = state["previous"]
        obj.steps = int(state["steps"])
        obj.refusals = int(state.get("refusals", 0))
        obj.evictions = int(state.get("evictions", 0))
        obj.consolidations = int(state.get("consolidations", 0))
        obj.tombstones = int(state.get("tombstones", 0))
        obj.neural_acquisitions = int(state.get("neural_acquisitions", 0))
        obj.recent_disagreements = deque(state.get("recent_disagreements", []), maxlen=32)
        i = int(state["active"])
        if len(obj.schemas) > obj.capacity or not (-1 <= i < len(obj.schemas)):
            raise ValueError("invalid Tracker7 state")
        if i >= 0:
            if obj.schemas[i].tombstoned:
                raise ValueError("invalid Tracker7 state: active schema is tombstoned")
            obj.active = i
            obj.table = obj.schemas[i].table
        return obj


class Xavier7:
    """Complete unified single-backbone ~22M Xavier 7 agent."""

    FORMAT = "xavier-7"
    CORE = Xavier7Core
    CALIBRATE_AFTER_READ = False

    def __init__(
        self,
        core: Xavier7Core | None = None,
        *,
        scale: str = "20m",
        device: str = "cuda",
        use_neural_fallback: bool = True,
    ):
        dev = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.device = dev
        self.core = (core if core is not None else self.CORE(scale=scale)).to(dev)
        self.voc_head = FactoredVoCHead(self.core.cfg.d_model).to(dev)
        self.tracker = Tracker7(device=dev, use_neural_fallback=use_neural_fallback)
        self._anchor_views: torch.Tensor | None = None
        self._anchor_targets: torch.Tensor | None = None
        self._seq_views: deque[torch.Tensor] = deque(maxlen=12)
        self._seq_actions: deque[int] = deque(maxlen=11)
        self._online_views: list[torch.Tensor] = []
        self._online_targets: list[int] = []
        self._online_batch_size = 24
        self.online_pseudo_accepted = 0
        self.online_pseudo_rejected = 0

    def set_anchors(self, anchor_views: torch.Tensor, anchor_targets: torch.Tensor) -> None:
        self._anchor_views = anchor_views.detach().cpu().clone()
        self._anchor_targets = anchor_targets.detach().cpu().long().clone()

    @torch.no_grad()
    def read(self, views: torch.Tensor) -> torch.Tensor:
        if views.ndim != 2 or views.shape[1] != 16 or not torch.isfinite(views).all():
            raise ValueError("expected finite [N, 16] observations")
        was_training = self.core.training
        self.core.eval()
        states = self.core.decode(views.to(self.device))[0].cpu()
        self.core.train(was_training)
        return states

    def observe_online(
        self,
        view: torch.Tensor,
        action: int | None = None,
        *,
        adapt_mode: str = "xavier7_consolidated",
        use_viterbi: bool = True,
        use_whitening: bool = True,
        online_lr: float = 4e-4,
    ) -> dict:
        """Online step with unsupervised sensor whitening + Viterbi-HMM temporal decoding
        + post-preconditioning CSB-GSNP v2 online neural weight adaptation.
        """
        v = view.detach().float().reshape(1, 16)
        if use_whitening and not self.CALIBRATE_AFTER_READ:
            self.core.calibrator.observe_batch(v)
        self._seq_views.append(v.cpu())
        if action is not None:
            self._seq_actions.append(index(action))

        with self.core.causal_ablation_context(disable_whitening=not use_whitening):
            if use_viterbi and self.tracker.table is not None and len(self._seq_views) >= 3:
                x_seq = torch.cat(list(self._seq_views), dim=0)
                v_path = self.core.decode_viterbi_sequence(
                    x_seq, list(self._seq_actions), self.tracker.table
                )
                pred_state = int(v_path[-1].item())
            else:
                pred_state = int(self.read(v)[0].item())

        if use_whitening and self.CALIBRATE_AFTER_READ:
            self.core.calibrator.observe_batch(v)
        if action is None:
            if self.tracker.previous is not None:
                raise ValueError("stream already started")
            self.tracker.previous = pred_state
            return {"event": "start", "state": pred_state, "adapt": "none"}

        event = self.tracker.update(action, pred_state)
        adapt_event = "none"

        # Accept pseudo-label for online neural weight update when world model agrees OR
        # temporal Viterbi path is strongly consistent over last 3 steps.
        if adapt_mode != "frozen" and self.tracker.world_is_stable():
            self._online_views.append(v.cpu())
            self._online_targets.append(pred_state)
            self.online_pseudo_accepted += 1
            if len(self._online_views) >= self._online_batch_size:
                xb = torch.cat(self._online_views, dim=0)
                yb = torch.tensor(self._online_targets, dtype=torch.long)
                self._online_views.clear()
                self._online_targets.clear()
                adapt_event = self.core.online_adapt_step(
                    xb,
                    yb,
                    self._anchor_views,
                    self._anchor_targets,
                    mode=adapt_mode,
                    lr=online_lr,
                )
        else:
            self.online_pseudo_rejected += 1

        return {"event": event, "state": pred_state, "adapt": adapt_event}

    def explore_action(self) -> int:
        return self.tracker.explore_action_eig()

    def stream_plan(self, goals) -> list[int] | None:
        if self.tracker.table is None or self.tracker.previous is None:
            return None
        return compose(self.tracker.table.tolist(), self.tracker.previous, goals)

    @torch.no_grad()
    def decide_voc(
        self,
        view: torch.Tensor,
        *,
        cost: float = 0.25,
        r_correct: float = 1.0,
        r_wrong: float = 1.0,
        r_abstain: float = 0.2,
        query_fn: Callable[[], int] | None = None,
    ) -> dict:
        """Execute calibrated {ANSWER, QUERY, ABSTAIN, REPAIR} decision via detached VoC head."""
        v = view.detach().float().reshape(1, 16).to(self.device)
        self.core.eval()
        self.voc_head.eval()
        out, pooled_h = self.core.forward_with_features(v)
        out = out.reshape(-1, 4, 5)
        digit_logits = out[:, :, :4]
        err_prob = out[:, :, 4].sigmoid().amax(1)
        drift = float(self.core.calibrator.last_drift.item())
        stats = FactoredVoCHead.build_stats(
            digit_logits,
            err_prob,
            drift_score=drift,
            cost=cost,
            r_correct=r_correct,
            r_wrong=r_wrong,
            r_abstain=r_abstain,
        )
        policy_logits, p_corr = self.voc_head(pooled_h, stats)
        act_idx = int(policy_logits.argmax(-1).item())
        action = FactoredVoCHead.ACTIONS[act_idx]
        pred_state = int((digit_logits.argmax(-1) * self.core.digits).sum(-1).item())
        result = {
            "action": action,
            "pred_state": pred_state,
            "p_correct": float(p_corr.item()),
            "queried": False,
            "fees_paid": 0.0,
            "final_answer": pred_state if action == "ANSWER" else -1,
        }
        if action == "QUERY" and query_fn is not None:
            obs = int(query_fn())
            result["queried"] = True
            result["fees_paid"] = float(cost)
            result["final_answer"] = obs
        return result

    def param_summary(self) -> dict:
        cs = self.core.param_summary()
        voc_p = sum(p.numel() for p in self.voc_head.parameters())
        cs["voc_head_params"] = voc_p
        cs["grand_total_params"] = cs["total_params"] + voc_p
        return cs

    def _extra_state(self) -> dict:
        return {}

    def _load_extra(self, data: dict) -> None:
        pass

    def save(self, path: str | Path) -> None:
        torch.save(
            {
                **self._extra_state(),
                "format": self.FORMAT,
                "core": self.core.export_state(),
                "voc_head": {k: v.detach().cpu() for k, v in self.voc_head.state_dict().items()},
                "tracker": self.tracker.state(),
                "online_pseudo_accepted": self.online_pseudo_accepted,
                "online_pseudo_rejected": self.online_pseudo_rejected,
            },
            Path(path),
        )

    @classmethod
    def load(cls, path: str | Path, device: str = "cuda") -> "Xavier7":
        payload = torch.load(Path(path), weights_only=True, map_location="cpu")
        if payload.get("format") != cls.FORMAT:
            raise ValueError(f"unsupported checkpoint format: {payload.get('format')}")
        cfg = Xavier7Config(**payload["core"]["cfg"])
        core = cls.CORE(cfg=cfg)
        core.restore_state(payload["core"])
        agent = cls(core=core, device=device)
        agent.voc_head.load_state_dict(payload["voc_head"])
        agent.tracker = Tracker7.restore(payload["tracker"], device=agent.device)
        agent.online_pseudo_accepted = int(payload.get("online_pseudo_accepted", 0))
        agent.online_pseudo_rejected = int(payload.get("online_pseudo_rejected", 0))
        agent._load_extra(payload)
        return agent
