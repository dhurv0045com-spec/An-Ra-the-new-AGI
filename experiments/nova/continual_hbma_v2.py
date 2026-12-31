"""Self-Correcting Continual Meta-BMA & Active-Tail-Safe Drift Recovery.

DIA-77 core module (`BALAH / Janus Nova`). Extends `continual_hbma.py` without modifying
any prior DIA-72..76 module:
  1. `online_drift_recover_v2`: Active-tail-safe sequential changepoint recovery using
     `splits=(24, 36, 48, 60, 72)` (excluding the `s=84` active-boundary split) and
     sequential prior penalty `p_switch=0.14` across checks at `t=96, 112, 128`.
  2. `BayesianSkillBankV2`: Bidirectional self-correcting continual memory combining:
     - Tightened structured-pooling recall (`tau_recall=4.0`, `max_w_null_pool=0.20`),
     - Late-recall re-check after the first `mid_check=16` active queries (`N=48`), and
     - Bayesian rollback verification at `N=64` that un-pools a falsely recalled slot
       if `bf_verify <= rollback_tau` (`1.0`) or `w_null_verify >= rollback_max_w_null` (`0.25`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from .continual_hbma import (
    BayesianSkillBank,
    SkillSlot,
    _merge_excludes,
    calibrated_meta_bma,
    online_drift_recover,
)
from .hbma import DEFAULT_TIER_PRIOR
from .meta_hbma import active_discover_meta, meta_hierarchical_bma

V2_NULL_PRIOR = 0.50
V2_ABSTAIN_THRESH = 0.75
V2_GATE_THRESH = 0.65
V2_CP_SPLITS = (24, 36, 48, 60, 72)
V2_CP_P_SWITCH = 0.14
V2_SKILL_TAU = 4.0
V2_SKILL_MAX_W_NULL = 0.20
V2_ROLLBACK_TAU = 1.0
V2_ROLLBACK_MAX_W_NULL = 0.25


def online_drift_recover_v2(
    x_init: np.ndarray,
    y_init: np.ndarray,
    oracle_fn: Callable[[np.ndarray], int],
    *,
    budget: int = 32,
    chunk_size: int = 16,
    splits: Sequence[int] = V2_CP_SPLITS,
    p_switch: float = V2_CP_P_SWITCH,
    null_prior: float = V2_NULL_PRIOR,
    abstain_thresh: float = V2_ABSTAIN_THRESH,
    gate_thresh: float = V2_GATE_THRESH,
    tier_prior: Sequence[float] = DEFAULT_TIER_PRIOR,
    cand_pool_size: int = 96,
    refresh_every: int = 4,
    use_retrieval: bool = False,
    seed: int = 0,
    exclude_rows: np.ndarray | None = None,
) -> dict[str, Any]:
    """Active-tail-safe sequential online drift recovery."""
    return online_drift_recover(
        x_init,
        y_init,
        oracle_fn,
        budget=budget,
        chunk_size=chunk_size,
        splits=splits,
        p_switch=p_switch,
        null_prior=null_prior,
        abstain_thresh=abstain_thresh,
        gate_thresh=gate_thresh,
        tier_prior=tier_prior,
        cand_pool_size=cand_pool_size,
        refresh_every=refresh_every,
        use_retrieval=use_retrieval,
        seed=seed,
        exclude_rows=exclude_rows,
    )


class BayesianSkillBankV2(BayesianSkillBank):
    """Bounded LRU skill bank with late recall and Bayesian rollback verification."""

    def __init__(
        self,
        *,
        max_slots: int = 4,
        tau_recall: float = V2_SKILL_TAU,
        max_w_null_pool: float = V2_SKILL_MAX_W_NULL,
        rollback_tau: float = V2_ROLLBACK_TAU,
        rollback_max_w_null: float = V2_ROLLBACK_MAX_W_NULL,
        null_prior: float = V2_NULL_PRIOR,
        abstain_thresh: float = V2_ABSTAIN_THRESH,
        gate_thresh: float = V2_GATE_THRESH,
        tier_prior: Sequence[float] = DEFAULT_TIER_PRIOR,
        use_retrieval: bool = False,
    ) -> None:
        super().__init__(
            max_slots=max_slots,
            tau_recall=tau_recall,
            max_w_null_pool=max_w_null_pool,
            null_prior=null_prior,
            abstain_thresh=abstain_thresh,
            tier_prior=tier_prior,
            use_retrieval=use_retrieval,
        )
        if not (0.0 < rollback_max_w_null <= 1.0):
            raise ValueError(
                f"rollback_max_w_null must lie in (0, 1], got {rollback_max_w_null!r}"
            )
        if not (0.0 < gate_thresh < 1.0):
            raise ValueError(f"gate_thresh must lie in (0, 1), got {gate_thresh!r}")
        self.rollback_tau = float(rollback_tau)
        self.rollback_max_w_null = float(rollback_max_w_null)
        self.gate_thresh = float(gate_thresh)

    def _slot_by_id(self, slot_id: int) -> SkillSlot | None:
        for slot in self._slots:
            if slot.slot_id == slot_id:
                return slot
        return None

    def self_correcting_active_episode(
        self,
        x_init: np.ndarray,
        y_init: np.ndarray,
        oracle_fn: Callable[[np.ndarray], int],
        q: np.ndarray | None,
        *,
        budget: int = 32,
        mid_check: int = 16,
        cand_pool_size: int = 96,
        refresh_every: int = 4,
        seed: int = 0,
        exclude_rows: np.ndarray | None = None,
        archive_after: bool = False,
        label: str = "",
        max_rows: int = 64,
    ) -> dict[str, Any]:
        """Run immediate recall -> active chunk 1 -> late recall -> active chunk 2 -> rollback verify."""
        if budget < 0:
            raise ValueError(f"budget must be non-negative, got {budget!r}")
        if mid_check < 0:
            raise ValueError(f"mid_check must be non-negative, got {mid_check!r}")

        ep_x = np.asarray(x_init, dtype=np.intp).copy()
        ep_y = np.asarray(y_init, dtype=np.intp).copy()

        # Step A: Immediate recall at N = len(x_init)
        rec0 = self.query_recall(ep_x, ep_y, q, naive_pool=False)
        initial_recalled = bool(rec0["recalled"])
        late_recalled = False
        rolled_back = False
        active_slot: SkillSlot | None = (
            self._slot_by_id(int(rec0["slot_id"])) if initial_recalled else None
        )
        best_bf = float(rec0["best_bf"])
        pooled_w_null = float(rec0["pooled_w_null"])
        verify_bf = float("nan")

        work_x = np.asarray(rec0["pooled_x"], dtype=np.intp).copy()
        work_y = np.asarray(rec0["pooled_y"], dtype=np.intp).copy()

        b1 = min(int(mid_check), int(budget))
        b2 = int(budget) - b1
        explore_steps = 0
        eig_steps = 0
        queries_used = 0
        repeat_count = 0

        # Step B: First active chunk
        if b1 > 0:
            am1 = active_discover_meta(
                work_x,
                work_y,
                oracle_fn,
                budget=b1,
                null_prior=self.null_prior,
                gate_thresh=self.gate_thresh,
                tier_prior=self.tier_prior,
                allow_repeat=False,
                cand_pool_size=cand_pool_size,
                refresh_every=refresh_every,
                use_retrieval=self.use_retrieval,
                seed=int(seed),
                exclude_rows=_merge_excludes(exclude_rows, work_x),
            )
            nx1 = am1["final_x"][len(work_x) :]
            ny1 = am1["final_y"][len(work_y) :]
            ep_x = np.vstack([ep_x, nx1])
            ep_y = np.concatenate([ep_y, ny1])
            work_x = am1["final_x"]
            work_y = am1["final_y"]
            explore_steps += int(am1["explore_steps"])
            eig_steps += int(am1["eig_steps"])
            queries_used += int(am1["queries_used"])
            repeat_count += int(am1["repeat_count"])

            # Late-recall check at N = len(x_init) + b1
            if active_slot is None:
                rec_mid = self.query_recall(ep_x, ep_y, None, naive_pool=False)
                if rec_mid["recalled"]:
                    late_recalled = True
                    active_slot = self._slot_by_id(int(rec_mid["slot_id"]))
                    best_bf = float(rec_mid["best_bf"])
                    pooled_w_null = float(rec_mid["pooled_w_null"])
                    work_x = np.asarray(rec_mid["pooled_x"], dtype=np.intp).copy()
                    work_y = np.asarray(rec_mid["pooled_y"], dtype=np.intp).copy()

        # Step C: Second active chunk
        if b2 > 0:
            am2 = active_discover_meta(
                work_x,
                work_y,
                oracle_fn,
                budget=b2,
                null_prior=self.null_prior,
                gate_thresh=self.gate_thresh,
                tier_prior=self.tier_prior,
                allow_repeat=False,
                cand_pool_size=cand_pool_size,
                refresh_every=refresh_every,
                use_retrieval=self.use_retrieval,
                seed=int(seed) + 7,
                exclude_rows=_merge_excludes(exclude_rows, work_x),
            )
            nx2 = am2["final_x"][len(work_x) :]
            ny2 = am2["final_y"][len(work_y) :]
            ep_x = np.vstack([ep_x, nx2])
            ep_y = np.concatenate([ep_y, ny2])
            work_x = am2["final_x"]
            work_y = am2["final_y"]
            explore_steps += int(am2["explore_steps"])
            eig_steps += int(am2["eig_steps"])
            queries_used += int(am2["queries_used"])
            repeat_count += int(am2["repeat_count"])

        # Step D: Bayesian rollback verification if a slot is currently active
        final_recalled = False
        slot_id = -1
        slot_label = ""
        if active_slot is not None:
            r_ep = calibrated_meta_bma(
                ep_x,
                ep_y,
                None,
                null_prior=self.null_prior,
                abstain_thresh=self.abstain_thresh,
                tier_prior=self.tier_prior,
                use_retrieval=self.use_retrieval,
                return_components=True,
            )
            px = np.vstack([active_slot.x, ep_x])
            py = np.concatenate([active_slot.y, ep_y])
            r_pool = meta_hierarchical_bma(
                px,
                py,
                None,
                null_prior=self.null_prior,
                tier_prior=self.tier_prior,
                use_retrieval=self.use_retrieval,
                return_components=True,
            )
            verify_bf = float(r_pool["ll_struct"]) - (
                float(r_ep["log_marginal"]) + float(active_slot.log_marginal)
            )
            wn_verify = float(r_pool["w_null"])
            if (verify_bf <= self.rollback_tau) or (wn_verify >= self.rollback_max_w_null):
                rolled_back = True
                final_recalled = False
                final_x, final_y = ep_x, ep_y
            else:
                final_recalled = True
                slot_id = int(active_slot.slot_id)
                slot_label = str(active_slot.label)
                final_x, final_y = px, py
        else:
            final_x, final_y = ep_x, ep_y

        final_pred = calibrated_meta_bma(
            final_x,
            final_y,
            q,
            null_prior=self.null_prior,
            abstain_thresh=self.abstain_thresh,
            tier_prior=self.tier_prior,
            use_retrieval=self.use_retrieval,
            return_components=True,
        )

        if archive_after:
            if final_recalled and active_slot is not None:
                self.archive(final_x, final_y, label=active_slot.label, max_rows=max_rows)
            else:
                self.archive(ep_x, ep_y, label=label, max_rows=max_rows)

        return {
            "initial_recalled": initial_recalled,
            "late_recalled": late_recalled,
            "rolled_back": rolled_back,
            "final_recalled": final_recalled,
            "slot_id": slot_id,
            "slot_label": slot_label,
            "best_bf": best_bf,
            "verify_bf": verify_bf,
            "pooled_w_null": pooled_w_null,
            "immediate": rec0["pred"],
            "final": final_pred,
            "explore_steps": explore_steps,
            "eig_steps": eig_steps,
            "queries_used": queries_used,
            "repeat_count": repeat_count,
        }


__all__ = [
    "V2_ABSTAIN_THRESH",
    "V2_CP_P_SWITCH",
    "V2_CP_SPLITS",
    "V2_GATE_THRESH",
    "V2_NULL_PRIOR",
    "V2_ROLLBACK_MAX_W_NULL",
    "V2_ROLLBACK_TAU",
    "V2_SKILL_MAX_W_NULL",
    "V2_SKILL_TAU",
    "BayesianSkillBankV2",
    "online_drift_recover_v2",
]
