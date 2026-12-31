"""Tightened ConsolidatedMemory & AbstractionLibrary persistence for JANUS NOVA ONE."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from experiments.nova.compositional_lib import AbstractionLibrary, GroundedSubexpr


@dataclass
class MemorySlot:
    """One consolidated skill/rule slot with episodic metadata and conflict tracking."""

    slot_id: str
    tag: str
    kind: str  # "gf2_parity" | "linear"
    wires: tuple[int, ...]
    inv: int
    log_bf: float
    use_count: int = 1
    last_used: int = 0
    conflicts: int = 0
    meta: dict[str, Any] = field(default_factory=dict)

    def utility(self) -> float:
        return 2.0 * math.log1p(self.use_count) + 0.03 * self.last_used - 1.5 * self.conflicts

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "tag": self.tag,
            "kind": self.kind,
            "wires": list(self.wires),
            "inv": int(self.inv),
            "log_bf": float(self.log_bf),
            "use_count": int(self.use_count),
            "last_used": int(self.last_used),
            "conflicts": int(self.conflicts),
            "meta": dict(self.meta),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> MemorySlot:
        return cls(
            slot_id=str(d["slot_id"]),
            tag=str(d["tag"]),
            kind=str(d["kind"]),
            wires=tuple(int(w) for w in d["wires"]),
            inv=int(d["inv"]),
            log_bf=float(d["log_bf"]),
            use_count=int(d.get("use_count", 1)),
            last_used=int(d.get("last_used", 0)),
            conflicts=int(d.get("conflicts", 0)),
            meta=dict(d.get("meta", {})),
        )


class ConsolidatedMemory:
    """Strict-capacity lifelong memory (DIA-85 tightened admission: `w_null < 0.15, log_bf >= 5.0`)."""

    def __init__(
        self,
        *,
        max_slots: int = 16,
        admit_w_null: float = 0.15,
        admit_log_bf: float = 5.0,
        recall_log_bf: float = 5.0,
    ) -> None:
        self.max_slots = int(max_slots)
        self.admit_w_null = float(admit_w_null)
        self.admit_log_bf = float(admit_log_bf)
        self.recall_log_bf = float(recall_log_bf)
        self.slots: list[MemorySlot] = []
        self.abs_lib = AbstractionLibrary(max_subexprs=max_slots)
        self.step: int = 0
        self.admitted_count: int = 0
        self.rejected_count: int = 0

    def admit(
        self,
        *,
        kind: str,
        wires: tuple[int, ...],
        inv: int,
        log_bf: float,
        w_null: float,
        tag: str = "skill",
        meta: dict[str, Any] | None = None,
    ) -> bool:
        """Admit a rule ONLY if strictly calibrated (`w_null < admit_w_null` AND `log_bf >= admit_log_bf`)."""
        self.step += 1
        if not wires or w_null >= self.admit_w_null or log_bf < self.admit_log_bf:
            self.rejected_count += 1
            return False

        w_key = tuple(sorted(int(w) for w in wires))
        for s in self.slots:
            if s.kind == kind and tuple(sorted(s.wires)) == w_key:
                if s.inv == int(inv):
                    s.use_count += 1
                    s.last_used = self.step
                    s.log_bf = max(s.log_bf, float(log_bf))
                else:
                    # Obsolete rule flipped -> reset slot immediately!
                    s.inv = int(inv)
                    s.log_bf = float(log_bf)
                    s.conflicts += 1
                    s.last_used = self.step
                self.admitted_count += 1
                return True

        if len(self.slots) >= self.max_slots:
            worst_idx = min(range(len(self.slots)), key=lambda i: self.slots[i].utility())
            self.slots.pop(worst_idx)

        slot = MemorySlot(
            slot_id=f"mem_{self.admitted_count + 1}",
            tag=tag,
            kind=kind,
            wires=w_key,
            inv=int(inv),
            log_bf=float(log_bf),
            use_count=1,
            last_used=self.step,
            meta=dict(meta or {}),
        )
        self.slots.append(slot)
        if kind == "gf2_parity":
            self.abs_lib.register_subexpr(
                GroundedSubexpr(name=slot.slot_id, kind="gf2_parity", wires=w_key, inv=int(inv), log_bf=float(log_bf))
            )
        self.admitted_count += 1
        return True

    def recall(self, x_tr: np.ndarray, y_tr: np.ndarray, x_q: np.ndarray | None = None) -> dict[str, Any]:
        """Search stored slots via strict exact Binomial Bayes factor (never forces stale rules!)."""
        xi = np.asarray(x_tr, dtype=np.intp)
        yi = np.asarray(y_tr, dtype=np.intp)
        n, d = xi.shape
        if not self.slots or n < 8:
            return {"found": False, "slot": None, "log_bf": -1e9, "p": None}

        ll_null = -n * math.log(2.0)
        eps_grid = (0.01, 0.05, 0.10, 0.15, 0.20, 0.30)
        best_bf = -1e18
        best_slot: MemorySlot | None = None
        best_inv = 0
        best_eps = 0.5

        for s in self.slots:
            if max(s.wires) >= d:
                continue
            pred_tr = np.bitwise_xor.reduce(xi[:, list(s.wires)], axis=1) ^ s.inv
            n_agree = int(np.sum(pred_tr == yi))
            n_dis = n - n_agree
            if n_agree < n_dis:
                # Obsolete-rule conflict detected on this slot!
                s.conflicts += 1
                continue
            ll_h = max(n_dis * math.log(e) + n_agree * math.log(1.0 - e) for e in eps_grid)
            lbf = (ll_h - ll_null) - math.log(max(len(self.slots) * 2, 2))
            if lbf > best_bf:
                best_bf = lbf
                best_slot = s
                best_inv = s.inv
                best_eps = max(0.01, min(0.45, n_dis / max(n, 1)))

        if best_slot is not None and best_bf >= self.recall_log_bf:
            best_slot.use_count += 1
            best_slot.last_used = self.step
            p = None
            if x_q is not None:
                qi = np.asarray(x_q, dtype=np.intp)
                raw = np.bitwise_xor.reduce(qi[:, list(best_slot.wires)], axis=1) ^ best_inv
                p = np.where(raw == 1, 1.0 - best_eps, best_eps).astype(np.float64)
            return {"found": True, "slot": best_slot.to_dict(), "log_bf": float(best_bf), "p": p, "eps_hat": best_eps}

        return {"found": False, "slot": None, "log_bf": float(best_bf), "p": None}

    def state_dict(self) -> dict[str, Any]:
        return {
            "max_slots": self.max_slots,
            "admit_w_null": self.admit_w_null,
            "admit_log_bf": self.admit_log_bf,
            "recall_log_bf": self.recall_log_bf,
            "step": self.step,
            "admitted_count": self.admitted_count,
            "rejected_count": self.rejected_count,
            "slots": [s.to_dict() for s in self.slots],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.max_slots = int(state.get("max_slots", self.max_slots))
        self.admit_w_null = float(state.get("admit_w_null", self.admit_w_null))
        self.admit_log_bf = float(state.get("admit_log_bf", self.admit_log_bf))
        self.recall_log_bf = float(state.get("recall_log_bf", self.recall_log_bf))
        self.step = int(state.get("step", 0))
        self.admitted_count = int(state.get("admitted_count", 0))
        self.rejected_count = int(state.get("rejected_count", 0))
        self.slots = [MemorySlot.from_dict(d) for d in state.get("slots", [])]
        self.abs_lib = AbstractionLibrary(max_subexprs=self.max_slots)
        for s in self.slots:
            if s.kind == "gf2_parity":
                self.abs_lib.register_subexpr(
                    GroundedSubexpr(name=s.slot_id, kind="gf2_parity", wires=s.wires, inv=s.inv, log_bf=s.log_bf)
                )
