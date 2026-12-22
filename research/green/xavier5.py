"""Reset-free online model repair for noisy eight-bit observations."""

from operator import index

import numpy as np
import torch

from .xavier3 import compose
from .xavier4 import Xavier4, candidates
from .xavier5_sensor import StreamEncoder

# Immutable library of effects, shared across streams. No simulator wiring.
_W, _Y = candidates("cpu")
EFFECTS = _Y.numpy().astype(np.float32)
PENALTY = 0.95 * (_W[:, :8] != 0).sum(1).numpy()
BITS = 1 << np.arange(8)


def estimate(rows, robust=False):
    """Fit binary changes with per-bit disagreement counts and a sparsity penalty."""
    s, a, t = np.asarray(rows, dtype=np.int64).T
    codes = np.empty((8, 8), dtype=np.uint8)
    for action in range(8):
        take = a == action
        if take.sum() < 4:
            return None
        if robust:
            # If a repeated action has a clear modal effect, downweight isolated
            # jumps while keeping no-ops and recurring alternative effects.
            change = s ^ t
            frequencies = np.bincount(change[take], minlength=256)
            if frequencies[1:].max() >= 3:
                reliable = take & ((change == 0) | (frequencies[change] >= 2))
                if reliable.sum() >= 4:
                    take = reliable
        observed = (((s[take] ^ t[take])[:, None] & BITS) != 0).astype(np.float32)
        x = EFFECTS[s[take]]
        # Hamming loss, omitting a constant shared by all candidate effects.
        cost = x.T @ (1 - 2 * observed) + PENALTY[:, None] * (1.5 if robust else 1.0)
        codes[action] = cost.argmin(0)
    return codes


def render(codes):
    changes = (EFFECTS[:, codes].astype(np.int64) * BITS).sum(2)
    return (np.arange(256)[:, None] ^ changes).astype(np.uint8)


class Tracker:
    """Immutable accepted models. Validate a candidate on later unseen observations."""

    LIMIT = 16

    def __init__(self, robust=True):
        self.robust = robust
        self.models = []
        self.active = -1
        self.history = []
        self.steps = 0
        self.previous = None
        self.table = None

    def _select(self, i):
        self.active = i
        self.table = render(self.models[i])

    def update(self, action, observation):
        s = self.previous
        a, t = index(action), index(observation)
        if s is None or not (0 <= a < 8 and 0 <= t < 256):
            raise ValueError("need an initial observation and a valid action/outcome")
        self.previous = t
        self.steps += 1
        self.history.append((s, a, t))
        self.history = self.history[-288:]
        if self.steps % 16 or len(self.history) < 128:
            return "observe"
        # No external change labels: a model only sees recent observed transitions.
        fit, hold = self.history[:-48], self.history[-48:]
        u, v, w = np.array(hold).T

        def loss(table):
            return int((table[u, v] != w).sum())

        old = loss(self.table) if self.table is not None else 49
        if old <= (1 if self.robust else 2):
            return "stable"
        # Short and long fits trade reaction speed against resistance to bursts.
        options = []
        for n in sorted({min(len(fit), 96), len(fit)}):
            codes = estimate(fit[-n:], self.robust)
            if codes is not None:
                options.append((loss(render(codes)), codes))
        best, candidate = min(options, key=lambda x: x[0], default=(49, None))
        past = [loss(render(c)) for c in self.models]
        if past and min(past) <= min(best + 1, 14) and min(past) + 3 <= old:
            self._select(past.index(min(past)))
            return "recall"
        if candidate is None or best > 14 or best + (2 if self.robust else 3) > old:
            return "defer"
        if len(self.models) >= self.LIMIT:
            return "full"
        self.models.append(candidate)
        self._select(len(self.models) - 1)
        return "acquire" if not past else "repair"

    def state(self):
        return {
            "models": [torch.from_numpy(c.copy()) for c in self.models],
            "active": self.active,
            "robust": self.robust,
            "history": self.history.copy(),
            "steps": self.steps,
            "previous": self.previous,
        }

    @classmethod
    def restore(cls, state):
        obj = cls(state["robust"])
        obj.models = [c.cpu().numpy().copy() for c in state["models"]]
        obj.history = list(state["history"])
        obj.previous = state["previous"]
        obj.steps = state["steps"]
        i = state["active"]
        if (
            len(obj.models) > cls.LIMIT
            or any(
                c.shape != (8, 8) or c.dtype != np.uint8 or c.max() >= EFFECTS.shape[1]
                for c in obj.models
            )
            or len(obj.history) != min(obj.steps, 288)
            or (obj.history and obj.history[-1][2] != obj.previous)
            or any(x[2] != y[0] for x, y in zip(obj.history, obj.history[1:]))
            or not (-1 <= i < len(obj.models))
            or (i < 0 and obj.models)
            or (obj.previous is not None and obj.previous not in range(256))
            or any(
                s not in range(256) or a not in range(8) or t not in range(256)
                for s, a, t in obj.history
            )
        ):
            raise ValueError("invalid stream state")
        if i >= 0:
            obj._select(i)
        return obj


class Xavier5(Xavier4):
    FORMAT = "xavier-5"
    COMPATIBLE = ("xavier-4",)

    def __init__(self, learner):
        super().__init__(learner)
        self.stream = StreamEncoder(learner)
        self.tracker = Tracker()

    @torch.no_grad()
    def read(self, views):
        if views.ndim != 2 or views.shape[1] != 16 or not torch.isfinite(views).all():
            raise ValueError("expected finite 16-channel observations")
        return self.stream.decode(views.to(self.stream.place.device))[0].cpu()

    def observe(self, view, action=None):
        state = int(self.read(view.reshape(1, 16))[0])
        if action is None:
            if self.tracker.previous is not None:
                raise ValueError("stream already started")
            self.tracker.previous = state
            return "start"
        return self.tracker.update(action, state)

    def explore_action(self):
        """Pick a rarely tested operation under the current observed conditions."""
        t = self.tracker
        if t.previous is None:
            raise ValueError("start with one sensor observation")
        if not t.history:
            return 0
        states, actions, _ = np.array(t.history[-128:]).T
        same = ((states[:, None] ^ t.previous) & BITS) == 0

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

    def _records(self):
        return {
            "prior": super()._records(),
            "tracker": self.tracker.state(),
            "stream": self.stream.state_dict(),
        }

    def _restore_records(self, records):
        if "tracker" in records and "stream" in records:
            super()._restore_records(records["prior"])
            self.tracker = Tracker.restore(records["tracker"])
            self.stream.load_state_dict(records["stream"])
        else:
            super()._restore_records(records)
            self.stream = StreamEncoder(self.learner)
        self.stream.to(next(self.learner.core.parameters()).device)
