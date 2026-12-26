"""Single-writer, offline desk for a teacher who knows a rule the learner cannot read."""

import json
from pathlib import Path

from .loom import Loom, digest, teach
from .loops import stress
from .reuse import execute, learn
from .workshop import choose


class Desk:
    def __init__(self, path="AnRq-lessons.json"):
        self.path = Path(path)
        if self.path.exists():
            d = json.loads(self.path.read_text(encoding="utf8"))
            if digest(d["history"]) != d["digest"]:
                raise ValueError("damaged history")
            self.history = d["history"]
        else:
            self.history = []
        self.mind = Loom.restore(self.history[-1]["mind"]) if self.history else Loom()

    def save(self, event):
        self.history.append({"event": event, "mind": self.mind.dump()})
        tmp = self.path.with_suffix(".pending")
        tmp.write_text(
            json.dumps({"history": self.history, "digest": digest(self.history)}),
            encoding="utf8",
        )
        tmp.replace(self.path)

    def start(self, alphabet="uv", seed=314):
        if len(alphabet) != 2:
            raise ValueError("Use two different characters for this pilot")
        self.mind.start(alphabet, seed)
        return self.question()

    def question(self):
        if self.mind.live is None:
            raise ValueError("Start a new lesson first")
        x = stress(self.mind.live)
        if not self.history or self.history[-1]["mind"] != self.mind.dump():
            self.save("pending")
        return x

    def answer(self, y):
        if str(y) not in ("0", "1"):
            raise ValueError("Expected a binary label")
        teach(self.mind.live, str(y))
        return self.question()

    def abandon(self):
        if self.mind.live is None:
            raise ValueError("No lesson in progress")
        self.mind.live = None
        self.save("abandoned")

    def finish(self):
        j = self.mind.live
        if j is None or len(j["seen"]) < 2:
            raise ValueError("More examples needed")
        x = j["seen"]
        alpha = j["alphabet"]

        # Remove old symbolic models incompatible with the public alphabet.
        def usable(p):
            if "both" in p:
                return all(usable(child) for child in p["both"])
            if "terms" in p:
                return all(set(f) <= set(alpha) for f, _ in p["terms"])
            return p["alphabet"] == alpha

        bank = [p for p in self.mind.bank if usable(p)]
        state = choose(j, False)
        program = learn(x, alpha, bank) or state
        if program is None or any(execute(program, w) != int(y) for w, y in x.items()):
            raise ValueError(
                "No consistent program yet. Continue teaching or retain uncertainty."
            )
        cold = learn(x, alpha, []) or state
        report = {
            "labels": j["queries"],
            "symbols": j["cost"],
            "alphabet": alpha,
            "support": list(x),
            "cold": cold,
            "program": digest(program),
        }
        if state is not None:
            self.mind.commit()
            self.mind.bank[-1] = program
            self.mind.journal[-1] = report
        else:
            self.mind.bank.append(program)
            self.mind.journal.append(report)
            self.mind.live = None
        self.save("frozen")
        return {
            "index": len(self.mind.bank) - 1,
            "labels": report["labels"],
            "program": program,
        }

    def predict(self, word, index=-1):
        if set(word) - set(self.mind.journal[index]["alphabet"]):
            raise ValueError("unknown symbol")
        return execute(self.mind.bank[index], word)

    def blind(self, words, index=-1):
        words = list(words)
        if not words or len(set(words)) != len(words):
            raise ValueError("test inputs must be unique")
        info = self.mind.journal[index]
        if set(words).intersection(info["support"]):
            raise ValueError("holdout overlaps a teacher answer")
        p = self.mind.bank[index]
        if digest(p) != info["program"]:
            raise ValueError("executable changed")
        results = {
            "program": digest(p),
            "words": words,
            "labels": info["labels"],
            "predicted": [self.predict(w, index) for w in words],
            "no_prior": [execute(info["cold"], w) for w in words],
        }
        # Never overwrite the first receipt after discovering the answers.
        dest = self.path.parent / ("prediction-" + digest(results)[:16] + ".json")
        if not dest.exists():
            dest.write_text(json.dumps(results, indent=2), encoding="utf8")
        return dest.name


def grade(receipt, labels):
    path = Path(receipt)
    locked = json.loads(path.read_text(encoding="utf8"))
    if path.stem != "prediction-" + digest(locked)[:16]:
        raise ValueError("prediction receipt changed")
    gold = list(labels)
    if len(gold) != len(locked["words"]) or not set(gold) <= {0, 1}:
        raise ValueError("one binary answer per test word")
    return {
        k: {
            "correct": sum(a == b for a, b in zip(locked[k], gold)),
            "n": len(gold),
            "abstained": locked[k].count(None),
        }
        for k in ("predicted", "no_prior")
    }
