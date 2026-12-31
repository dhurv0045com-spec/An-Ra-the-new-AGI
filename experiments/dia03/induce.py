"""Induce reusable string transformations from adjacent acquired procedures."""

from collections import Counter

from .analogy import contrast
from .apprentice import Apprentice
from .loom import run


def tokens(word, reverse, depth):
    if reverse:
        word = word[::-1]
    return [word[max(0, i - depth) : i + 1] for i in range(len(word))]


def apply_rule(rule, word):
    pieces = [
        rule["table"].get(k) for k in tokens(word, rule["reverse"], rule["depth"])
    ]
    return None if None in pieces else "".join(pieces)


def fits(keys, output, table):
    """Try segment boundaries without receiving a per-symbol alignment."""
    if not keys:
        if not output:
            yield table
        return
    if not len(keys) <= len(output) <= 3 * len(keys):
        return
    key = keys[0]
    if key in table:
        piece = table[key]
        if output.startswith(piece):
            yield from fits(keys[1:], output[len(piece) :], table)
    else:
        for size in range(1, min(3, len(output)) + 1):
            yield from fits(keys[1:], output[size:], {**table, key: output[:size]})


def infer(history):
    """Compare both phases of an alternating stream. Tolerate missing lessons."""
    candidates = {}
    for phase in range(2):
        pairs = [
            (a, b)
            for a, b in zip(history[phase::2], history[phase + 1 :: 2])
            if a and b
        ]
        if len(pairs) < 3:
            continue
        for reverse in (False, True):
            for depth in (0, 1):
                tables = {(): {}}
                for x, y in pairs:
                    keys = tokens(x, reverse, depth)
                    for table in list(tables.values()):
                        for result in fits(keys, y, table):
                            tables[tuple(sorted(result.items()))] = result
                    if len(tables) > 256:
                        tables = dict(
                            sorted(
                                tables.items(),
                                key=lambda item: (
                                    -sum(
                                        apply_rule(
                                            {
                                                "reverse": reverse,
                                                "depth": depth,
                                                "table": item[1],
                                            },
                                            a,
                                        )
                                        == b
                                        for a, b in pairs
                                    )
                                ),
                            )[:256]
                        )
                for table in tables.values():
                    rule = {
                        "table": table,
                        "depth": depth,
                        "reverse": reverse,
                        "phase": phase,
                    }
                    matches = [x for x, y in pairs if apply_rule(rule, x) == y]
                    if len(set(matches)) < 3:
                        continue
                    cost = sum(len(k) + len(v) for k, v in table.items()) + depth
                    rule.update(matches=len(matches), score=8 * len(matches) - cost)
                    candidates[phase, reverse, depth, tuple(sorted(table.items()))] = (
                        rule
                    )
    return sorted(candidates.values(), key=lambda r: -r["score"])


def forecast(history):
    if not history or not history[-1]:
        return [], []
    programs = infer(history[:-1])
    votes = Counter()
    for rule in programs:
        if rule["phase"] != (len(history) - 1) % 2:
            continue
        y = apply_rule(rule, history[-1])
        if y and rule["score"] > 0:
            votes[y] += 2.0 ** (rule["score"] / 4)
    return [y for y, _ in votes.most_common(8)], programs


class Scholar(Apprentice):
    """Use a prediction to ask a question. Never write its answer as truth."""

    def start(self, alphabet="rs", seed=0):
        history = [contrast(p) for p in self.mind.bank]
        self.mind.start(alphabet, seed, "reset")
        self.mind.live["analogies"], self.mind.live["rules"] = forecast(history)
        self.mind.live["analogies"] = [
            "".join(alphabet[int(i)] for i in w) for w in self.mind.live["analogies"]
        ]
        return self.question()


class Challenger(Scholar):
    """Test local perturbations of observations that changed the initial answer."""

    def question(self):
        job = self.mind.live
        if job is None:
            raise ValueError("No active lesson")
        checks = job["checks"]
        fallback = super().question()
        if checks == job["checks"] or "" not in job["seen"]:
            return fallback
        for w, label in job["seen"].items():
            if label == job["seen"][""]:
                continue
            for c in job["alphabet"]:
                for probe in (w + c, c + w):
                    if (
                        probe not in job["seen"]
                        and run(job["candidate"], probe) != label
                    ):
                        job["waiting"] = probe
                        return probe
            break
        return fallback


class Boundary(Scholar):
    """Purchase both sides of the first contrast before committing to a state merge."""

    def question(self):
        job = self.mind.live
        if job is None or job["waiting"] is not None:
            return super().question()
        seen = job["seen"]
        if "" in seen and "boundary" not in job:
            w = next((x for x, y in seen.items() if y != seen[""]), None)
            if w:
                for c in job["alphabet"]:
                    for q in (c + w, w + c):
                        if q not in seen:
                            job["waiting"] = q
                            return q
                # A letter that looked like the empty prefix can now be distinguished.
                if w not in job["tests"] and any(
                    seen.get(c) == seen[""] and seen[c + w] != seen[w]
                    for c in job["alphabet"]
                ):
                    job["tests"].append(w)
                job["boundary"] = w
        return super().question()
