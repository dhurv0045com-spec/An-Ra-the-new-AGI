"""Xavier 6: single-backbone online neural adaptation, consolidated memory & unfamiliar rules."""

from collections import deque
from dataclasses import dataclass
from operator import index

import numpy as np
import torch

from .xavier3 import compose
from .xavier4 import Xavier4
from .xavier5 import estimate, render
from .xavier6_neural import GeneralNeuralDynamics, UnifiedStreamBackbone


@dataclass
class WorldSchema:
    table: np.ndarray  # uint8 [256, 8]
    kind: str  # "sparse" or "neural"
    codes: np.ndarray | None
    support_hits: int = 1
    recall_count: int = 0
    last_step: int = 0
    holdout_err: int = 0


class Tracker6:
    """Long-lived consolidated world memory with in-place subsumption & GPU neural fallback.

    Tier 1: fast sparse Boolean effects (compatible with Xavier 5).
    Tier 2: domain-agnostic GPU `GeneralNeuralDynamics` escalated automatically when Tier 1
            cannot explain unseen holdout transitions (e.g. XOR parity, majority, coupled swaps).
    """

    CAPACITY = 64

    def __init__(
        self,
        *,
        capacity=64,
        robust=True,
        use_neural_fallback=True,
        device="cuda",
        dedup_sim=0.88,
        active_merge_sim=0.80,
        neural_steps=220,
    ):
        self.capacity = int(capacity)
        self.robust = bool(robust)
        self.use_neural_fallback = bool(use_neural_fallback)
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.dedup_sim = float(dedup_sim)
        self.active_merge_sim = float(active_merge_sim)
        self.neural_steps = int(neural_steps)

        self.schemas: list[WorldSchema] = []
        self.active = -1
        self.history: list[tuple[int, int, int]] = []
        self.steps = 0
        self.previous = None
        self.table: np.ndarray | None = None
        self.refusals = 0
        self.evictions = 0
        self.consolidations = 0
        self.neural_acquisitions = 0
        self.recent_disagreements: deque[int] = deque(maxlen=32)

    @property
    def models(self):
        return self.schemas

    def _select(self, i, count_recall=False):
        self.active = i
        self.table = self.schemas[i].table
        self.schemas[i].last_step = self.steps
        self.schemas[i].support_hits += 1
        if count_recall:
            self.schemas[i].recall_count += 1

    def _maybe_consolidate_or_insert(self, table, kind, codes, err):
        """Deduplicate near-identical schemas in place before allocating a new slot."""
        best_idx = -1
        best_sim = -1.0
        for idx, sc in enumerate(self.schemas):
            sim = float((sc.table == table).mean())
            if sim > best_sim:
                best_sim = sim
                best_idx = idx

        # Merge into existing equivalent world or very close active schema
        should_merge = (
            best_idx >= 0
            and (
                best_sim >= self.dedup_sim
                or (best_idx == self.active and best_sim >= self.active_merge_sim)
            )
        )
        if should_merge:
            sc = self.schemas[best_idx]
            if err <= sc.holdout_err or (sc.kind == "sparse" and kind == "neural" and err + 2 <= sc.holdout_err):
                sc.table = table.copy()
                sc.kind = kind
                sc.codes = None if codes is None else codes.copy()
                sc.holdout_err = int(err)
            self._select(best_idx, count_recall=False)
            self.consolidations += 1
            return "consolidate"

        new_schema = WorldSchema(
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
            return "acquire" if len(self.schemas) == 1 else ("repair_neural" if kind == "neural" else "repair")

        # Bounded capacity: evict lowest-utility non-active schema instead of hard freeze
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
        self.schemas[victim] = new_schema
        self.evictions += 1
        self._select(victim, count_recall=False)
        if kind == "neural":
            self.neural_acquisitions += 1
        return "repair_neural" if kind == "neural" else "repair"

    def update(self, action, observation):
        s = self.previous
        a, t = index(action), index(observation)
        if s is None or not (0 <= a < 8 and 0 <= t < 256):
            raise ValueError("need an initial observation and a valid action/outcome")
        if self.table is not None:
            self.recent_disagreements.append(int(self.table[s, a] != t))
        self.previous = t
        self.steps += 1
        self.history.append((s, a, t))
        self.history = self.history[-384:]

        if self.steps % 16 or len(self.history) < 128:
            return "observe"

        fit, hold = self.history[:-48], self.history[-48:]
        u, v, w = np.array(hold).T

        def loss(table):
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
        best_sym, best_kind, best_tbl, best_codes = min(
            options, key=lambda x: x[0], default=(49, "sparse", None, None)
        )

        # Check existing consolidated schemas first
        past = [loss(sc.table) for sc in self.schemas]
        best_past = min(past, default=49)
        if past and best_past <= min(best_sym + 1, 14) and best_past + 3 <= old:
            self._select(past.index(best_past), count_recall=True)
            return "recall"

        # Tier 2: epistemic out-of-library escalation to GeneralNeuralDynamics
        if (
            self.use_neural_fallback
            and (best_sym > 8 or best_sym + 2 > old)
            and old > 4
            and best_past > 8
            and len(fit) >= 96
        ):
            for n_fit in sorted({min(len(fit), 192), len(fit)}):
                dyn = GeneralNeuralDynamics()
                if dyn.fit_transitions(
                    fit[-n_fit:], device=self.device, steps=self.neural_steps
                ):
                    ntbl = dyn.render_table()
                    n_err = loss(ntbl)
                    if n_err < best_sym:
                        best_sym, best_kind, best_tbl, best_codes = (
                            n_err,
                            "neural",
                            ntbl,
                            None,
                        )

        # Re-check recall in case neural tied an already-consolidated neural schema
        if past and best_past <= min(best_sym + 1, 16) and best_past + 3 <= old:
            self._select(past.index(best_past), count_recall=True)
            return "recall"

        max_accept = 16 if best_kind == "neural" else 14
        min_gain = 2 if self.robust else 3
        if best_tbl is None or best_sym > max_accept or best_sym + min_gain > old:
            return "defer"

        return self._maybe_consolidate_or_insert(best_tbl, best_kind, best_codes, best_sym)

    def world_is_stable(self, max_disagreements=6):
        """True only when active world model agrees with recent transitions (safe for neural self-supervision)."""
        return (
            self.table is not None
            and len(self.recent_disagreements) >= 16
            and sum(self.recent_disagreements) <= max_disagreements
        )

    def state(self):
        return {
            "capacity": self.capacity,
            "robust": self.robust,
            "use_neural_fallback": self.use_neural_fallback,
            "dedup_sim": self.dedup_sim,
            "active_merge_sim": self.active_merge_sim,
            "neural_steps": self.neural_steps,
            "schemas": [
                {
                    "table": torch.from_numpy(sc.table.copy()),
                    "kind": sc.kind,
                    "codes": None if sc.codes is None else torch.from_numpy(sc.codes.copy()),
                    "support_hits": int(sc.support_hits),
                    "recall_count": int(sc.recall_count),
                    "last_step": int(sc.last_step),
                    "holdout_err": int(sc.holdout_err),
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
            "neural_acquisitions": self.neural_acquisitions,
            "recent_disagreements": list(self.recent_disagreements),
        }

    @classmethod
    def restore(cls, state, device="cuda"):
        obj = cls(
            capacity=state["capacity"],
            robust=state["robust"],
            use_neural_fallback=state["use_neural_fallback"],
            device=device,
            dedup_sim=state.get("dedup_sim", 0.88),
            active_merge_sim=state.get("active_merge_sim", 0.80),
            neural_steps=state.get("neural_steps", 220),
        )
        obj.schemas = []
        for raw in state["schemas"]:
            tbl = raw["table"].cpu().numpy().copy()
            if tbl.shape != (256, 8) or tbl.dtype != np.uint8:
                raise ValueError("invalid schema table")
            cds = None if raw["codes"] is None else raw["codes"].cpu().numpy().copy()
            if raw["kind"] not in ("sparse", "neural"):
                raise ValueError("invalid schema kind")
            obj.schemas.append(
                WorldSchema(
                    table=tbl,
                    kind=raw["kind"],
                    codes=cds,
                    support_hits=int(raw["support_hits"]),
                    recall_count=int(raw["recall_count"]),
                    last_step=int(raw["last_step"]),
                    holdout_err=int(raw["holdout_err"]),
                )
            )
        obj.history = list(state["history"])
        obj.previous = state["previous"]
        obj.steps = int(state["steps"])
        obj.refusals = int(state.get("refusals", 0))
        obj.evictions = int(state.get("evictions", 0))
        obj.consolidations = int(state.get("consolidations", 0))
        obj.neural_acquisitions = int(state.get("neural_acquisitions", 0))
        obj.recent_disagreements = deque(state.get("recent_disagreements", []), maxlen=32)
        i = int(state["active"])
        if (
            len(obj.schemas) > obj.capacity
            or len(obj.history) != min(obj.steps, 384)
            or (obj.history and obj.history[-1][2] != obj.previous)
            or any(x[2] != y[0] for x, y in zip(obj.history, obj.history[1:]))
            or not (-1 <= i < len(obj.schemas))
            or (i < 0 and obj.schemas)
            or (obj.previous is not None and obj.previous not in range(256))
            or any(
                s not in range(256) or a not in range(8) or t not in range(256)
                for s, a, t in obj.history
            )
        ):
            raise ValueError("invalid Tracker6 state")
        if i >= 0:
            obj.active = i
            obj.table = obj.schemas[i].table
        return obj


def _hamming8(a, b):
    return (int(a) ^ int(b)).bit_count()


class Xavier6(Xavier4):
    """Unified single-backbone Xavier 6 with online subspace-protected adaptation."""

    FORMAT = "xavier-6"
    COMPATIBLE = ("xavier-5", "xavier-4")

    def __init__(self, learner):
        super().__init__(learner)
        self.unified = UnifiedStreamBackbone(learner)
        self.tracker = Tracker6()
        self._anchor_views = None
        self._anchor_targets = None
        self._triple_window: deque = deque(maxlen=3)
        self._online_views: list[torch.Tensor] = []
        self._online_targets: list[int] = []
        self._online_batch_size = 24
        self.online_pseudo_accepted = 0
        self.online_pseudo_rejected_world = 0

    def set_anchors(self, anchor_views, anchor_targets):
        self._anchor_views = anchor_views.detach().cpu().clone()
        self._anchor_targets = anchor_targets.detach().cpu().long().clone()

    @torch.no_grad()
    def read(self, views):
        if views.ndim != 2 or views.shape[1] != 16 or not torch.isfinite(views).all():
            raise ValueError("expected finite 16-channel observations")
        states, err, conf, _ = self.unified.decode(views.to(self.unified.place.device))
        return states.cpu(), err.cpu(), conf.cpu()

    def observe(
        self,
        view,
        action=None,
        *,
        online_learn=False,
        online_mode="xavier6_consolidated",
        online_lr=3e-4,
    ):
        x = view.reshape(1, 16).detach().cpu().float()
        states, _, confs = self.read(x)
        state = int(states[0].item())
        conf = float(confs[0].item())
        if action is None:
            if self.tracker.previous is not None:
                raise ValueError("stream already started")
            self.tracker.previous = state
            self._triple_window.clear()
            self._triple_window.append((x[0], None, state, conf))
            return "start"

        event = self.tracker.update(action, state)
        self._triple_window.append((x[0], index(action), state, conf))

        # Temporal-sandwich self-supervised neural learning (zero privileged labels)
        if online_learn and len(self._triple_window) == 3:
            if not self.tracker.world_is_stable():
                self.online_pseudo_rejected_world += 1
            else:
                (x0, _, s0, c0), (x1, a01, s1, _), (_, a12, s2, c2) = self._triple_window
                tbl = self.tracker.table
                s1_star = int(tbl[s0, a01])
                s2_hat = int(tbl[s1_star, a12])
                if s2_hat == s2 and c0 >= 0.65 and c2 >= 0.65 and _hamming8(s1_star, s1) <= 4:
                    self._online_views.append(x1)
                    self._online_targets.append(s1_star)
                    self.online_pseudo_accepted += 1
                    if len(self._online_views) >= self._online_batch_size:
                        xv = torch.stack(self._online_views[-self._online_batch_size :])
                        yv = torch.tensor(
                            self._online_targets[-self._online_batch_size :],
                            dtype=torch.long,
                        )
                        self._online_views.clear()
                        self._online_targets.clear()
                        self.unified.online_adapt_step(
                            xv,
                            yv,
                            anchor_views=self._anchor_views,
                            anchor_targets=self._anchor_targets,
                            mode=online_mode,
                            lr=online_lr,
                        )
        return event

    def explore_action(self):
        t = self.tracker
        if t.previous is None:
            raise ValueError("start with one sensor observation")
        if not t.history:
            return 0
        states, actions, _ = np.array(t.history[-128:]).T
        bits = 1 << np.arange(8)
        same = ((states[:, None] ^ t.previous) & bits) == 0

        def priority(a):
            selected = actions == a
            support = same[selected].sum(0)
            return (
                not np.any(selected & (states == t.previous)),
                float((1 / (1 + support)).sum()),
                -int(selected.sum()),
            )

        return max(range(8), key=priority)

    def stream_plan(self, goals):
        t = self.tracker
        if t.table is None:
            return None
        return compose(t.table.tolist(), t.previous, goals)

    def execute_goal_mission(
        self, step_fn, obs_fn, goals, *, max_steps=36, online_learn=False
    ):
        """Closed-loop multi-milestone planning with automatic replanning on faults."""
        if self.tracker.table is None:
            return {"completed": False, "reason": "no_model", "steps": 0, "milestones_hit": 0}
        steps_used = 0
        milestones_hit = 0
        for goal in goals:
            reached = False
            while steps_used < max_steps:
                plan = self.stream_plan([goal])
                if not plan or not plan[0]:
                    if self.tracker.previous == goal:
                        reached = True
                    break
                action = plan[0][0]
                true_state = step_fn(action)
                obs = obs_fn(true_state)
                self.observe(obs, action, online_learn=online_learn)
                steps_used += 1
                if true_state == goal:
                    reached = True
                    break
            if reached:
                milestones_hit += 1
            else:
                return {
                    "completed": False,
                    "reason": "budget_or_unreachable",
                    "steps": steps_used,
                    "milestones_hit": milestones_hit,
                }
        return {
            "completed": True,
            "reason": "ok",
            "steps": steps_used,
            "milestones_hit": milestones_hit,
        }

    def _records(self):
        return {
            "prior": super()._records(),
            "tracker6": self.tracker.state(),
            "unified": self.unified.adapter_state_dict(),
        }

    def _restore_records(self, records):
        if "tracker6" in records and "unified" in records:
            super()._restore_records(records["prior"])
            dev = next(self.learner.core.parameters()).device
            self.unified.to(dev)
            self.unified.load_adapter_state_dict(records["unified"])
            self.tracker = Tracker6.restore(
                records["tracker6"], device="cuda" if dev.type == "cuda" else "cpu"
            )
        elif "tracker" in records and "stream" in records:
            # Upgrade cleanly from Xavier 5 checkpoint — discards duplicate 22M stream.core!
            super()._restore_records(records["prior"])
            dev = next(self.learner.core.parameters()).device
            self.unified.to(dev)
            if "context" in records["stream"]:
                self.unified.context.load_state_dict(records["stream"]["context"])
            self.tracker = Tracker6(
                device="cuda" if dev.type == "cuda" else "cpu"
            )
        else:
            super()._restore_records(records)
            dev = next(self.learner.core.parameters()).device
            self.unified.to(dev)
            self.tracker = Tracker6(
                device="cuda" if dev.type == "cuda" else "cpu"
            )
