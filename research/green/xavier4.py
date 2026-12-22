"""Xavier 4: verified interface binding and transactional operation replay."""

from copy import deepcopy
from itertools import combinations, product
from operator import index

import torch

from .xavier3 import Xavier3


def facts(rows):
    result = {}
    for s, a, t in rows:
        s, a, t = map(index, (s, a, t))
        if not (0 <= s < 256 and 0 <= a < 8 and 0 <= t < 256):
            raise ValueError("invalid operation")
        if result.setdefault((s, a), t) != t:
            raise ValueError("contradictory verified transition")
    return result


def bindings(table, observed):
    """Return up to two feasible global bindings. Two suffice to prove ambiguity."""
    solutions = []
    for flip in (0, 255):
        choices = {
            a: [
                j
                for j in range(8)
                if all(
                    (table[s ^ flip][j] ^ flip) == t
                    for (s, b), t in observed.items()
                    if b == a
                )
            ]
            for a in range(8)
        }
        order = sorted(choices, key=lambda a, c=choices: len(c[a]))

        def visit(assigned, options=choices, actions=order, mask=flip):
            if len(solutions) >= 2:
                return
            if len(assigned) == 8:
                solutions.append((mask, tuple(assigned[i] for i in range(8))))
                return
            a = actions[len(assigned)]
            for j in options[a]:
                if j not in assigned.values():
                    visit({**assigned, a: j})

        visit({})
    return solutions


def candidates(device):
    """Constants, signed single features and two-literal conjunctions."""
    rows = []
    for n in range(3):
        for dims in combinations(range(8), n):
            for signs in product((-1, 1), repeat=n):
                row = [0.0] * 9
                for d, v in zip(dims, signs, strict=True):
                    row[d] = v
                row[-1] = 1 - n
                rows.append(row)
    rows.append([0.0] * 8 + [-1.0])
    w = torch.tensor(rows, device=device)
    states = torch.arange(256, device=device)
    x = ((states[:, None] >> torch.arange(8, device=device)) & 1).float() * 2 - 1
    return w * 6, (x @ w[:, :8].T + w[:, 8]) > 0


class Xavier4(Xavier3):
    FORMAT = "xavier-4"

    def __init__(self, learner):
        super().__init__(learner)
        self.replay = {}

    def _records(self):
        return {
            name: torch.tensor(
                [(s, a, t) for (s, a), t in sorted(rows.items())], dtype=torch.uint8
            ).reshape(-1, 3)
            for name, rows in self.replay.items()
        }

    def _restore_records(self, records):
        for name, data in records.items():
            known = facts(data.tolist())
            table = self.worlds[name].table().tolist()
            if any(table[s][a] != t for (s, a), t in known.items()):
                raise ValueError("checkpoint contradicts replay")
            self.replay[name] = known

    @torch.no_grad()
    def bind(self, name, source, rows):
        """Install a private copy only for a uniquely supported wiring."""
        if name in self.worlds:
            raise ValueError("world already exists")
        observed = facts(rows)
        donor = self.worlds[source]
        options = bindings(donor.table().tolist(), observed)
        if len(options) != 1:
            return "ambiguous" if options else "incompatible"
        flip, mapping = options[0]
        model = deepcopy(donor)
        model.weight.copy_(donor.weight[list(mapping)])
        if flip:
            model.weight[:, :8].neg_()
        table = model.table().tolist()
        if any(table[s][a] != t for (s, a), t in observed.items()):
            raise RuntimeError("interface verification failed")
        self.worlds[name] = model
        self.replay[name] = observed
        return "bound"

    def first_error(self, name, trajectory):
        """Report the first incorrect full next state, even after later reconvergence."""
        table = self.worlds[name].table().tolist()
        for i, (s, a, t) in enumerate(trajectory):
            facts([(s, a, t)])
            if table[s][a] != t:
                return i
        return None

    @torch.no_grad()
    def repair(self, name, rows):
        """Use verified, deterministic transitions only. Reject unsupported updates atomically."""
        new = facts(rows)
        known = self.replay.get(name, {})
        if any(k in known and known[k] != v for k, v in new.items()):
            return "conflict"
        joint = known | new
        model = self.worlds[name]
        before = model.table()
        changed = {a for (s, a), t in new.items() if int(before[s, a]) != t}
        if not changed:
            self.replay[name] = joint
            return "confirmed"
        proposed = deepcopy(model)
        device = model.weight.device
        w, outputs = candidates(device)
        bits = model.bits
        for a in changed:
            states = torch.tensor([s for s, b in joint if a == b], device=device)
            targets = torch.tensor(
                [v for (_, b), v in joint.items() if a == b], device=device
            )
            labels = ((states ^ targets)[:, None] & bits) != 0
            old = (
                (before[:, a].to(device) ^ torch.arange(256, device=device))[:, None]
                & bits
            ) != 0
            wrong = (old[states] != labels).any(0)
            viable = (outputs[states, :, None] == labels[:, None, :]).all(0)
            if (wrong & ~viable.any(0)).any():
                return "unsupported"
            distance = (outputs[:, :, None] != old[:, None, :]).sum(0)
            # Prefer the fewest literals, then minimal deviation from the donor.
            cost = (w[:, :8] != 0).sum(1)[:, None] * 257 + distance
            choice = cost.masked_fill(~viable, 10000).argmin(0)
            proposed.weight[a, :, wrong] = w[choice[wrong]].T
        actual = proposed.table().tolist()
        if any(actual[s][a] != t for (s, a), t in joint.items()):
            raise RuntimeError("replay invariant violated")
        model.weight.copy_(proposed.weight)
        self.replay[name] = joint
        return "repaired"

    def review(self, name, trajectory):
        """Replay the verified prefix through the first divergence."""
        rows = list(trajectory)
        i = self.first_error(name, rows)
        return i, self.repair(name, rows if i is None else rows[: i + 1])

    @torch.no_grad()
    def clarify(self, name, ask, budget=8):
        """Request clean, resettable simulator probes on disputed effects only."""
        if type(budget) is not int or budget < 0:
            raise ValueError("invalid question budget")
        model = self.worlds[name]
        device = model.weight.device
        _, outputs = candidates(device)
        used = []
        for _ in range(budget):
            known = self.replay.get(name, {})
            viable = torch.ones(8, len(outputs.T), 8, dtype=torch.bool, device=device)
            for a in range(8):
                pairs = [(s, s ^ t) for (s, b), t in known.items() if b == a]
                if pairs:
                    states, deltas = torch.tensor(pairs, device=device).T
                    labels = (deltas[:, None] & model.bits) != 0
                    viable[a] = (outputs[states, :, None] == labels[:, None, :]).all(0)
            # Integer counts avoid rounding a unanimous prediction into a disagreement.
            total = viable.sum(1)
            ones = outputs.float() @ viable.float()
            score = (
                (ones * (total[:, None] - ones)) / total[:, None].clamp_min(1).square()
            ).sum(2)
            if score.max() <= 0:
                break
            action, state = divmod(int(score.argmax()), 256)
            row = (state, action, index(ask(state, action)))
            status = self.repair(name, [row])
            used.append(row)
            if status not in ("confirmed", "repaired"):
                raise ValueError(f"probe rejected: {status}")
        return used

    def adapt(self, name, source, rows, *, ask=None, budget=0):
        """Learn a private world from verified transitions. Preserve all prior worlds."""
        if name in self.worlds or name in self.replay:
            raise ValueError("world already exists")
        if type(budget) is not int or budget < 0 or (budget and not callable(ask)):
            raise ValueError("invalid probe settings")
        records = list(rows)
        if not records:
            raise ValueError("empty observations")
        self.add_world(name, source)
        try:
            first = self.first_error(name, records)
            for j in range(0, len(records), 12):
                status = self.repair(name, records[j : j + 12])
                if status not in ("confirmed", "repaired"):
                    raise ValueError(f"adaptation rejected: {status}")
            probes = self.clarify(name, ask, budget) if budget else []
            return {
                "first_error": first,
                "probes": probes,
                "retained": len(self.replay[name]),
            }
        except Exception:
            del self.worlds[name]
            self.replay.pop(name, None)
            raise
