"""Estimate which changes to an old forecast still elicit a different teacher response."""

from dataclasses import dataclass, field

from .induce import Boundary


def variants(word):
    """Finite search prior. The teacher never identifies a transformation."""
    for reverse in (False, True):
        s = word[::-1] if reverse else word
        for i in range(len(s)):
            yield f"{int(reverse)}/{i}", s[i:] + s[:i]


@dataclass
class Trust:
    # Separate from the program bank so that failed lessons can also leave evidence.
    counts: dict = field(default_factory=dict)

    misses: int = 0
    paused: int = 0

    def rank(self, word, mode):
        def utility(item):
            yes, no = self.counts.get(item[0], (0, 0))
            return (1 + yes) / (2 + yes + no)

        options = list(variants(word))
        if mode == "raw":
            return [word]
        if mode == "fixed":
            return list(dict.fromkeys(w for _, w in options))
        if mode not in ("adaptive", "rank", "persistent", "pause"):
            raise ValueError(mode)
        options.sort(key=utility, reverse=True)
        result = list(dict.fromkeys(w for _, w in options))
        # Keep one exploratory probe even after sustained misses.
        if mode == "adaptive" and utility(options[0]) < 0.25:
            return result[:1]
        if mode == "pause" and self.paused:
            return result[:1]
        return result

    def update(self, word, seen, decay=0.75):
        # Missing replies carry no evidence. Equivalent variants share an observation.
        if "" not in seen:
            return
        # Only charge a miss when every distinct suggestion was actually tested.
        options = {w for _, w in variants(word)}
        if any(w in seen and seen[w] != seen[""] for w in options):
            self.misses = self.paused = 0
        elif self.paused:
            self.paused -= 1
        elif options and options.issubset(seen):
            self.misses += 1
            if self.misses == 2:
                self.paused = 2
                self.misses = 0
        for name, w in variants(word):
            yes, no = self.counts.get(name, (0, 0))
            yes *= decay
            no *= decay
            if w in seen:
                if seen[w] != seen[""]:
                    yes += 1
                else:
                    no += 1
            self.counts[name] = [yes, no]


class Guide(Boundary):
    def open_lesson(self, alphabet, seed, memory, mode):
        q = super().start(alphabet, seed)
        j = self.mind.live
        assert q == "" and j["queries"] == 0
        primary = next(iter(j["analogies"]), None)
        j["primary"] = primary
        j["analogies"] = memory.rank(primary, mode) if primary else []
        return q

    def close_lesson(self, memory, decay=0.75):
        j = self.mind.live
        if j["primary"]:
            memory.update(j["primary"], j["seen"], decay)
        return self.finish()
