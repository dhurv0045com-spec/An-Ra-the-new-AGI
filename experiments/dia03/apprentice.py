"""Small restartable, binary finite-state learner. Inputs are answers only."""

from itertools import count, product

from .analogy import ask_analogy, prepare
from .loom import Loom, run, teach


def absent_suffix(seen, alphabet):
    """Find a possible untested trigger after a run of identical answers."""
    for length in count(1):
        covered = {x[-length:] for x in seen if len(x) >= length}
        for chars in product(alphabet, repeat=length):
            word = "".join(chars)
            if word not in covered:
                return word


class Apprentice:
    def __init__(self, snapshot=None):
        self.mind = Loom.restore(snapshot) if snapshot else Loom()

    def start(self, alphabet="rs", seed=0):
        if len(alphabet) != 2:
            raise ValueError("Two distinct symbols required")
        prepare(self.mind, alphabet, seed)
        return self.question()

    def question(self):
        if self.mind.live is None:
            raise ValueError("No active lesson")
        return ask_analogy(self.mind.live)

    def answer(self, y):
        if str(y) not in ("0", "1") or self.mind.live is None:
            raise ValueError("A pending question needs a binary answer")
        teach(self.mind.live, str(y))
        return self.question()

    def inspect(self):
        self.question()
        j = self.mind.live
        p = j["candidate"]
        report = {"labels": j["queries"], "symbols": j["cost"]}
        if not p or any(run(p, x) != y for x, y in j["seen"].items()):
            return dict(report, status="incomplete")
        if len(set(j["seen"].values())) < 2:
            return dict(
                report,
                status="ambiguous",
                unseen_suffix=absent_suffix(j["seen"], j["alphabet"]),
            )
        return dict(report, status="consistent", states=len(p["out"]))

    def finish(self):
        report = self.inspect()
        if report["status"] == "consistent":
            report["index"] = len(self.mind.bank)
            self.mind.commit()
        # Otherwise preserve the live questions so teaching can continue.
        return report

    def abandon(self):
        self.mind.live = None

    def predict(self, word, index=-1):
        return int(run(self.mind.bank[index], word))

    def snapshot(self):
        return self.mind.dump()
