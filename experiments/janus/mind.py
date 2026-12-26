"""Only public observations enter this module. No world or scoring imports."""
from collections import Counter
from functools import lru_cache
from itertools import permutations
from hashlib import sha256
import json
import os
from pathlib import Path


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def digest(value):
    return sha256(canonical(value).encode()).hexdigest()


def save(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8") as file:
        file.write(canonical({"state": state, "sha256": digest(state)}))
        file.flush()
        os.fsync(file.fileno())
    os.replace(tmp, path)


def load(path):
    record = json.loads(Path(path).read_text(encoding="utf8"))
    if digest(record["state"]) != record["sha256"]:
        raise ValueError("checkpoint integrity failure")
    return record["state"]


@lru_cache(maxsize=16)
def rules(n):
    return tuple(permutations(range(n), 2))


def signature(old, new):
    # Relabel by order of first occurrence, invariant to sensor names.
    names = {}
    return "".join(str(names.setdefault(i, len(names))) for i in (*old, *new))


def validate(x):
    if not 4 <= len(x) <= 24 or sorted(x) != list(range(len(x))):
        raise ValueError("need a permutation of 0..n-1, 4 <= n <= 24")


class Janus:
    def __init__(self, identity, limit=64):
        if limit < 1:
            raise ValueError("invalid capacity")
        self.state = dict(version=1, identity=identity, limit=limit, clock=0,
                          contexts={}, edits={}, evictions=0)

    @classmethod
    def restore(cls, state):
        if state["version"] != 1:
            raise ValueError("unknown learner format")
        obj = cls(state["identity"], state["limit"])
        obj.state = json.loads(canonical(state))
        return obj

    def _belief(self, cue, n):
        if not isinstance(cue, str) or not 0 < len(cue) <= 80:
            raise ValueError("invalid public cue")
        entry = self.state["contexts"].get(cue)
        if entry is None:
            return dict(n=n, p=[1] * (n * (n - 1)), origin=None)
        if entry["n"] != n:
            raise ValueError("sensor count changed for existing cue")
        return entry

    def predict(self, cue, x):
        validate(x)
        p = self._belief(cue, len(x))["p"]
        return sum(w for w, (i, j) in zip(p, rules(len(x))) if x[i] > x[j]) / sum(p)

    def ask(self, cue, pool):
        if not pool:
            raise ValueError("empty pool")
        return min(range(len(pool)), key=lambda k: abs(self.predict(cue, pool[k]) - .5))

    def challenge(self, previous, cue, pool):
        """Spend one query where new and last stable beliefs disagree most."""
        return max(range(len(pool)), key=lambda i: abs(
            self.predict(cue, pool[i]) - previous.predict(cue, pool[i])))

    def checked_update(self, previous, cue, x, y):
        # Revert only this provisional update if a certain old rule survives.
        if previous.predict(cue, x) == y:
            self.state = Janus.restore(previous.state).state
            decision = "revert"
        else:
            decision = "commit"
        self.observe(cue, x, y)
        return decision

    def observe(self, cue, x, y, mode="janus"):
        validate(x)
        if y not in (0, 1) or mode not in ("janus", "flat", "fixed", "invert", "frozen"):
            raise ValueError("invalid feedback or update policy")
        s, bank = self.state, rules(len(x))
        entry = self._belief(cue, len(x))
        prior, origin = entry["p"], entry["origin"]
        ok = [(x[i] > x[j]) == y for i, j in bank]
        p = [w if fits else 0 for w, fits in zip(prior, ok)]
        conflict = not any(p)
        if conflict and mode == "frozen":
            return "ignored"
        if conflict:
            live = [k for k, w in enumerate(prior) if w]
            origin = live[0] if len(live) == 1 else None
            p = [int(v) for v in ok]
            if origin is not None and mode != "flat":
                kinds = [signature(bank[origin], h) for h in bank]
                sizes = Counter(kinds)
                for k, kind in enumerate(kinds):
                    count = s["edits"].get(kind, 0) if mode == "janus" else 0
                    if mode == "invert" and kind == "0110":
                        count = 1000
                    p[k] *= (1 + count) / sizes[kind]
        event = "conflict" if conflict else "filtered"
        if origin is not None and sum(bool(w) for w in p) == 1:
            kind = signature(bank[origin], bank[p.index(max(p))])
            if mode == "janus":
                s["edits"][kind] = s["edits"].get(kind, 0) + 1
            origin = None
            event = "resolved"
        cells = s["contexts"]
        if cue not in cells and len(cells) == s["limit"]:
            del cells[min(cells, key=lambda key: cells[key]["time"])]
            s["evictions"] += 1
        s["clock"] += 1
        cells[cue] = dict(n=len(x), p=p, origin=origin, time=s["clock"])
        return event
