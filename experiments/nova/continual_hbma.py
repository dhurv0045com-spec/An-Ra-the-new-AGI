"""Decoupled Calibration, Online Drift Recovery, and Bounded Bayesian `SkillBank`.

DIA-76 core module (`BALAH / Janus Nova`). Extends `meta_hbma.py` without modifying
`bma.py`, `hbma.py`, `hbma_v2.py`, or `meta_hbma.py`:
  1. `calibrated_meta_bma`: Keeps `null_prior=0.50` for calibrated shuffled-noise Brier
     and posterior predictions while decoupling the decision-theoretic abstention
     threshold (`abstain_thresh=0.75`).
  2. `online_drift_recover`: Re-evaluates `meta_changepoint_v2` on the growing full
     observation stream after each recovery chunk (`t=96, 112, 128` by default) and
     directs remaining echo-safe EIG queries to the post-switch suffix.
  3. `BayesianSkillBank`: Bounded LRU-evicted continual skill archive that compares
     **structured** pooled log-evidence `ll_struct(D_m U D_cur)` against independent
     meta log-marginals `log P_meta(D_m) + log P_meta(D_cur)` and guards against
     null-tier pooling via `w_null(D_m U D_cur) < max_w_null_pool`. Also exposes
     `naive_pool=True` strictly as a causal ablation reproducing false noise pooling.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .hbma import DEFAULT_TIER_PRIOR
from .meta_hbma import active_discover_meta, meta_changepoint_v2, meta_hierarchical_bma

DEFAULT_NULL_PRIOR = 0.50
DEFAULT_ABSTAIN_THRESH = 0.75
DEFAULT_GATE_THRESH = 0.50
DEFAULT_SKILL_TAU = 3.0
DEFAULT_SKILL_MAX_W_NULL = 0.25
DEFAULT_CP_SPLITS = (24, 36, 48, 60, 72, 84)


def calibrated_meta_bma(
    x: np.ndarray,
    y: np.ndarray,
    q: np.ndarray | None,
    *,
    null_prior: float = DEFAULT_NULL_PRIOR,
    abstain_thresh: float = DEFAULT_ABSTAIN_THRESH,
    tier_prior: Sequence[float] = DEFAULT_TIER_PRIOR,
    use_retrieval: bool = True,
    return_components: bool = False,
) -> dict[str, Any]:
    """4-tier `MetaHierarchicalBMA` with decoupled abstention threshold."""
    if not (0.0 < abstain_thresh < 1.0):
        raise ValueError(f"abstain_thresh must lie in (0, 1), got {abstain_thresh!r}")
    res = meta_hierarchical_bma(
        x,
        y,
        q,
        null_prior=null_prior,
        tier_prior=tier_prior,
        use_retrieval=use_retrieval,
        return_components=return_components,
    )
    res["abstain_at_50"] = bool(res["w_null"] > 0.50)
    res["abstain"] = bool(res["w_null"] > float(abstain_thresh))
    res["abstain_thresh"] = float(abstain_thresh)
    return res


def _merge_excludes(exclude_rows: np.ndarray | None, hist_x: np.ndarray) -> np.ndarray:
    if exclude_rows is None or len(exclude_rows) == 0:
        return hist_x
    ex = np.asarray(exclude_rows, dtype=np.intp)
    return np.vstack([ex, hist_x])


def online_drift_recover(
    x_init: np.ndarray,
    y_init: np.ndarray,
    oracle_fn: Callable[[np.ndarray], int],
    *,
    budget: int = 32,
    chunk_size: int = 16,
    splits: Sequence[int] = DEFAULT_CP_SPLITS,
    p_switch: float = 0.25,
    null_prior: float = DEFAULT_NULL_PRIOR,
    abstain_thresh: float = DEFAULT_ABSTAIN_THRESH,
    gate_thresh: float = DEFAULT_GATE_THRESH,
    tier_prior: Sequence[float] = DEFAULT_TIER_PRIOR,
    cand_pool_size: int = 96,
    refresh_every: int = 4,
    use_retrieval: bool = False,
    seed: int = 0,
    exclude_rows: np.ndarray | None = None,
) -> dict[str, Any]:
    """Online mid-recovery changepoint re-checking with echo-safe active queries.

    Checks `meta_changepoint_v2` at `t = len(y_init)` and re-checks on the growing full
    stream after each chunk of `chunk_size` newly acquired active observations until
    a switch is detected or `budget` is exhausted. Once switched, trims the active
    working window to the post-switch suffix and directs all remaining EIG queries
    exclusively to unseen rows outside `hist_x` and `exclude_rows`.
    """
    if budget < 0:
        raise ValueError(f"budget must be non-negative, got {budget!r}")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size!r}")
    if not (0.0 < abstain_thresh < 1.0):
        raise ValueError(f"abstain_thresh must lie in (0, 1), got {abstain_thresh!r}")

    hist_x = np.asarray(x_init, dtype=np.intp).copy()
    hist_y = np.asarray(y_init, dtype=np.intp).copy()

    cp = meta_changepoint_v2(
        hist_x,
        hist_y,
        None,
        splits=splits,
        p_switch=p_switch,
        null_prior=null_prior,
        use_retrieval=use_retrieval,
    )
    switched = bool(cp["switched"])
    best_split = int(cp["best_split"]) if switched else 0
    detect_at = len(hist_y) if switched else 0
    check_history: list[dict[str, Any]] = [
        {
            "t": len(hist_y),
            "switched": switched,
            "best_split": best_split,
            "log_bf_cp": round(float(cp["log_bf_cp"]), 5),
        }
    ]
    if switched:
        cur_x = np.asarray(cp["suffix_x"], dtype=np.intp).copy()
        cur_y = np.asarray(cp["suffix_y"], dtype=np.intp).copy()
    else:
        cur_x = hist_x.copy()
        cur_y = hist_y.copy()

    remaining = int(budget)
    explore_steps = 0
    eig_steps = 0
    repeat_count = 0
    queries_used = 0
    chunk_idx = 0

    while remaining > 0:
        bsz = min(int(chunk_size), remaining)
        combined_excl = _merge_excludes(exclude_rows, hist_x)
        am = active_discover_meta(
            cur_x,
            cur_y,
            oracle_fn,
            budget=bsz,
            null_prior=null_prior,
            gate_thresh=gate_thresh,
            tier_prior=tier_prior,
            allow_repeat=False,
            cand_pool_size=cand_pool_size,
            refresh_every=refresh_every,
            use_retrieval=use_retrieval,
            seed=int(seed) + chunk_idx * 7,
            exclude_rows=combined_excl,
        )
        chunk_idx += 1
        n_got = int(am["queries_used"])
        if n_got == 0:
            break
        nx = am["final_x"][len(cur_x) :]
        ny = am["final_y"][len(cur_y) :]
        hist_x = np.vstack([hist_x, nx])
        hist_y = np.concatenate([hist_y, ny])
        explore_steps += int(am["explore_steps"])
        eig_steps += int(am["eig_steps"])
        repeat_count += int(am["repeat_count"])
        queries_used += n_got
        remaining -= n_got

        if not switched:
            cp = meta_changepoint_v2(
                hist_x,
                hist_y,
                None,
                splits=splits,
                p_switch=p_switch,
                null_prior=null_prior,
                use_retrieval=use_retrieval,
            )
            check_history.append(
                {
                    "t": len(hist_y),
                    "switched": bool(cp["switched"]),
                    "best_split": int(cp["best_split"]),
                    "log_bf_cp": round(float(cp["log_bf_cp"]), 5),
                }
            )
            if cp["switched"]:
                switched = True
                best_split = int(cp["best_split"])
                detect_at = len(hist_y)
                cur_x = np.asarray(cp["suffix_x"], dtype=np.intp).copy()
                cur_y = np.asarray(cp["suffix_y"], dtype=np.intp).copy()
            else:
                cur_x = hist_x.copy()
                cur_y = hist_y.copy()
        else:
            cur_x = np.vstack([cur_x, nx])
            cur_y = np.concatenate([cur_y, ny])

    return {
        "final_x": cur_x,
        "final_y": cur_y,
        "hist_x": hist_x,
        "hist_y": hist_y,
        "switched": switched,
        "best_split": best_split,
        "detect_at": detect_at,
        "check_history": check_history,
        "explore_steps": explore_steps,
        "eig_steps": eig_steps,
        "repeat_count": repeat_count,
        "queries_used": queries_used,
    }


@dataclass
class SkillSlot:
    """Single bounded memory slot inside `BayesianSkillBank`."""

    slot_id: int
    label: str
    x: np.ndarray
    y: np.ndarray
    log_marginal: float
    w_null: float
    last_used: int


class BayesianSkillBank:
    """Bounded LRU continual skill archive with structured-pooling Bayes-factor recall."""

    def __init__(
        self,
        *,
        max_slots: int = 4,
        tau_recall: float = DEFAULT_SKILL_TAU,
        max_w_null_pool: float = DEFAULT_SKILL_MAX_W_NULL,
        null_prior: float = DEFAULT_NULL_PRIOR,
        abstain_thresh: float = DEFAULT_ABSTAIN_THRESH,
        tier_prior: Sequence[float] = DEFAULT_TIER_PRIOR,
        use_retrieval: bool = False,
    ) -> None:
        if max_slots <= 0:
            raise ValueError(f"max_slots must be positive, got {max_slots!r}")
        if not (0.0 < max_w_null_pool <= 1.0):
            raise ValueError(f"max_w_null_pool must lie in (0, 1], got {max_w_null_pool!r}")
        if not (0.0 < null_prior < 1.0):
            raise ValueError(f"null_prior must lie in (0, 1), got {null_prior!r}")
        if not (0.0 < abstain_thresh < 1.0):
            raise ValueError(f"abstain_thresh must lie in (0, 1), got {abstain_thresh!r}")

        self.max_slots = int(max_slots)
        self.tau_recall = float(tau_recall)
        self.max_w_null_pool = float(max_w_null_pool)
        self.null_prior = float(null_prior)
        self.abstain_thresh = float(abstain_thresh)
        self.tier_prior = tuple(float(v) for v in tier_prior)
        self.use_retrieval = bool(use_retrieval)
        self._slots: list[SkillSlot] = []
        self._next_id = 0
        self._clock = 0

    def _tick(self) -> int:
        self._clock += 1
        return self._clock

    @property
    def slots(self) -> tuple[SkillSlot, ...]:
        return tuple(self._slots)

    def __len__(self) -> int:
        return len(self._slots)

    def archive(
        self,
        x: np.ndarray,
        y: np.ndarray,
        *,
        label: str = "",
        max_rows: int = 64,
    ) -> SkillSlot:
        """Archive an episode (capped to most recent `max_rows`) with LRU eviction."""
        if max_rows <= 0:
            raise ValueError(f"max_rows must be positive, got {max_rows!r}")
        xs = np.asarray(x, dtype=np.intp)[-int(max_rows) :].copy()
        ys = np.asarray(y, dtype=np.intp)[-int(max_rows) :].copy()
        stats = meta_hierarchical_bma(
            xs,
            ys,
            None,
            null_prior=self.null_prior,
            tier_prior=self.tier_prior,
            use_retrieval=self.use_retrieval,
            return_components=True,
        )
        if len(self._slots) >= self.max_slots:
            victim_idx = min(
                range(len(self._slots)),
                key=lambda i: (self._slots[i].last_used, self._slots[i].slot_id),
            )
            self._slots.pop(victim_idx)
        slot = SkillSlot(
            slot_id=self._next_id,
            label=label or f"slot_{self._next_id}",
            x=xs,
            y=ys,
            log_marginal=float(stats["log_marginal"]),
            w_null=float(stats["w_null"]),
            last_used=self._tick(),
        )
        self._next_id += 1
        self._slots.append(slot)
        return slot

    def query_recall(
        self,
        x_cur: np.ndarray,
        y_cur: np.ndarray,
        q: np.ndarray | None = None,
        *,
        naive_pool: bool = False,
        naive_tau: float = 2.0,
    ) -> dict[str, Any]:
        """Attempt Bayesian recall of an archived skill for current observations.

        When `naive_pool=False` (default), compares **structured** pooled evidence
        `ll_struct(D_m U D_cur)` against `ll_meta(D_m) + ll_meta(D_cur)` AND requires
        `w_null(D_m U D_cur) < max_w_null_pool`, blocking false pooling of unrelated
        noisy episodes under the Beta(1/2, 1/2) `null` tier.
        """
        xc = np.asarray(x_cur, dtype=np.intp)
        yc = np.asarray(y_cur, dtype=np.intp)
        r_cur = calibrated_meta_bma(
            xc,
            yc,
            q,
            null_prior=self.null_prior,
            abstain_thresh=self.abstain_thresh,
            tier_prior=self.tier_prior,
            use_retrieval=self.use_retrieval,
            return_components=True,
        )
        if not self._slots:
            return {
                "recalled": False,
                "slot_id": -1,
                "slot_label": "",
                "best_bf": float("-inf"),
                "pooled_w_null": float(r_cur["w_null"]),
                "pooled_x": xc.copy(),
                "pooled_y": yc.copy(),
                "pred": r_cur,
                "naive_pool": bool(naive_pool),
            }

        best_any_bf = float("-inf")
        best_any_wn = 1.0
        best_elig: tuple[float, SkillSlot, np.ndarray, np.ndarray, float] | None = None

        for slot in self._slots:
            xp = np.vstack([slot.x, xc])
            yp = np.concatenate([slot.y, yc])
            rp = meta_hierarchical_bma(
                xp,
                yp,
                None,
                null_prior=self.null_prior,
                tier_prior=self.tier_prior,
                use_retrieval=self.use_retrieval,
                return_components=True,
            )
            indep_ll = float(r_cur["log_marginal"]) + float(slot.log_marginal)
            wn_p = float(rp["w_null"])
            if naive_pool:
                bf = float(rp["log_marginal"]) - indep_ll
                eligible = bf > float(naive_tau)
            else:
                bf = float(rp["ll_struct"]) - indep_ll
                eligible = (bf > self.tau_recall) and (wn_p < self.max_w_null_pool)

            if bf > best_any_bf:
                best_any_bf = bf
                best_any_wn = wn_p
            if eligible and (best_elig is None or bf > best_elig[0]):
                best_elig = (bf, slot, xp, yp, wn_p)

        if best_elig is None:
            return {
                "recalled": False,
                "slot_id": -1,
                "slot_label": "",
                "best_bf": float(best_any_bf),
                "pooled_w_null": float(best_any_wn),
                "pooled_x": xc.copy(),
                "pooled_y": yc.copy(),
                "pred": r_cur,
                "naive_pool": bool(naive_pool),
            }

        bf, slot, xp, yp, wn_p = best_elig
        slot.last_used = self._tick()
        pred = calibrated_meta_bma(
            xp,
            yp,
            q,
            null_prior=self.null_prior,
            abstain_thresh=self.abstain_thresh,
            tier_prior=self.tier_prior,
            use_retrieval=self.use_retrieval,
            return_components=True,
        )
        return {
            "recalled": True,
            "slot_id": int(slot.slot_id),
            "slot_label": str(slot.label),
            "best_bf": float(bf),
            "pooled_w_null": float(wn_p),
            "pooled_x": xp,
            "pooled_y": yp,
            "pred": pred,
            "naive_pool": bool(naive_pool),
        }

    def continual_active_episode(
        self,
        x_init: np.ndarray,
        y_init: np.ndarray,
        oracle_fn: Callable[[np.ndarray], int],
        q: np.ndarray | None,
        *,
        budget: int = 32,
        naive_pool: bool = False,
        naive_tau: float = 2.0,
        cand_pool_size: int = 96,
        refresh_every: int = 4,
        seed: int = 0,
        exclude_rows: np.ndarray | None = None,
        archive_after: bool = False,
        label: str = "",
        max_rows: int = 64,
    ) -> dict[str, Any]:
        """Run immediate skill-bank recall followed by echo-safe active refinement."""
        rec = self.query_recall(
            x_init, y_init, q, naive_pool=naive_pool, naive_tau=naive_tau
        )
        combined_excl = _merge_excludes(exclude_rows, rec["pooled_x"])
        am = active_discover_meta(
            rec["pooled_x"],
            rec["pooled_y"],
            oracle_fn,
            budget=budget,
            null_prior=self.null_prior,
            gate_thresh=DEFAULT_GATE_THRESH,
            tier_prior=self.tier_prior,
            allow_repeat=False,
            cand_pool_size=cand_pool_size,
            refresh_every=refresh_every,
            use_retrieval=self.use_retrieval,
            seed=seed,
            exclude_rows=combined_excl,
        )
        final_pred = calibrated_meta_bma(
            am["final_x"],
            am["final_y"],
            q,
            null_prior=self.null_prior,
            abstain_thresh=self.abstain_thresh,
            tier_prior=self.tier_prior,
            use_retrieval=self.use_retrieval,
            return_components=True,
        )
        if archive_after:
            if rec["recalled"]:
                self.archive(am["final_x"], am["final_y"], label=rec["slot_label"], max_rows=max_rows)
            else:
                n_cur_start = len(rec["pooled_x"]) - len(x_init)
                ep_x = am["final_x"][n_cur_start:]
                ep_y = am["final_y"][n_cur_start:]
                self.archive(ep_x, ep_y, label=label, max_rows=max_rows)
        return {
            "recalled": bool(rec["recalled"]),
            "slot_id": int(rec["slot_id"]),
            "slot_label": str(rec["slot_label"]),
            "best_bf": float(rec["best_bf"]),
            "pooled_w_null": float(rec["pooled_w_null"]),
            "immediate": rec["pred"],
            "final": final_pred,
            "explore_steps": int(am["explore_steps"]),
            "eig_steps": int(am["eig_steps"]),
            "queries_used": int(am["queries_used"]),
            "repeat_count": int(am["repeat_count"]),
        }


__all__ = [
    "DEFAULT_ABSTAIN_THRESH",
    "DEFAULT_CP_SPLITS",
    "DEFAULT_GATE_THRESH",
    "DEFAULT_NULL_PRIOR",
    "DEFAULT_SKILL_MAX_W_NULL",
    "DEFAULT_SKILL_TAU",
    "BayesianSkillBank",
    "SkillSlot",
    "calibrated_meta_bma",
    "online_drift_recover",
]
