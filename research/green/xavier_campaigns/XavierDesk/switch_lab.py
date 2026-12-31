"""Local action experiment. Only the simulator has access to the hidden mapping."""

import json
import random
import re
from functools import lru_cache
from itertools import permutations
from pathlib import Path

ABC = "ABCDEFGHIJK"
BASE = Path(__file__).resolve().parent


class Transition:
    def __init__(self, seed=31):
        self.w = json.loads((BASE / f"steps_{seed}.json").read_text())["weights"]

    @lru_cache(maxsize=512)
    def advance(self, state, delta):
        w = self.w
        hidden = [
            max(0, b + row[state] + row[11 + delta])
            for row, b in zip(w["0.weight"], w["0.bias"])
        ]
        logits = [
            b + sum(a * x for a, x in zip(row, hidden))
            for row, b in zip(w["2.weight"], w["2.bias"])
        ]
        return max(range(11), key=logits.__getitem__)

    def __call__(self, observations, query):
        if query in observations:
            return observations[query]
        if len(observations) < 2:
            return None
        guesses = set()
        for (i, y), (j, z) in permutations(observations.items(), 2):
            dx = (j - i) % 11
            delta = (z - y) % 11
            if not delta:
                return None
            pos, value = j, z
            for _ in range(10):
                pos = (pos + dx) % 11
                value = self.advance(value, delta)
                if pos == query:
                    break
            if pos != query:
                return None
            guesses.add(value)
            if len(guesses) > 1:
                return None
        return guesses.pop()


@lru_cache(maxsize=1)
def model():
    return Transition()


def predict(observations, query):
    return model()(observations, query)


def consistent(obs):
    if len(obs) < 3:
        return False
    return all(
        predict({i: y for i, y in obs.items() if i != q}, q) == v
        for q, v in obs.items()
    )


class Machine:
    """11 switches, one observable light per press."""

    def __init__(self, slope, offset):
        self.slope = slope
        self.offset = offset
        self.presses = 0

    def press(self, key):
        self.presses += 1
        return (self.slope * key + self.offset) % 11

    def change(self):
        self.offset = (self.offset + random.randrange(1, 11)) % 11


class Lab:
    def __init__(self, machine=None, goal=10):
        self.machine = machine or Machine(
            random.choice((9, 10)), random.randrange(4, 10)
        )
        self.goal = goal
        self.observed = {}
        self.events = []
        self.last = None
        self.paused = False
        self.revisions = 0

    def intro(self):
        return (
            "Switch Lab is a simulation. Each switch A through K lights one letter. I assume a repeating pattern. Random wiring can fool me. "
            "I need three observations before I plan. My target is "
            + ABC[self.goal]
            + ". Try Step, Why, Continue, What if D?, Goal F, Change machine or Exit lab."
        )

    def choose(self):
        if len(self.observed) < 3:
            return next(i for i in range(11) if i not in self.observed)
        if not consistent(self.observed):
            return None
        options = [i for i in range(11) if predict(self.observed, i) == self.goal]
        return options[0] if len(options) == 1 else None

    def status(self):
        obs = ", ".join(f"{ABC[i]} lit {ABC[v]}" for i, v in self.observed.items())
        return (
            f"Target {ABC[self.goal]}. "
            + (obs or "No current observations.")
            + f" Total presses {len(self.events)}. Revisions {self.revisions}."
        )

    def why(self):
        if self.last == self.goal:
            return "The last observed light matches the target."
        i = self.choose()
        if i is None:
            return "The examples disagree or the target has no unique switch. I will stop. Try a new machine."
        if len(self.observed) < 3:
            return f"I need {3 - len(self.observed)} more observations. I would try {ABC[i]}."
        return f"I expect switch {ABC[i]} to light {ABC[self.goal]}. " + (
            "I have observed that pair."
            if i in self.observed
            else "My neural predictor compared the possible switches using the observed pairs."
        )

    def press(self, i):
        if self.paused:
            return "Paused. Use Continue to resume."
        forecast = predict(self.observed, i)
        actual = self.machine.press(i)
        self.last = actual
        self.events.append((i, forecast, actual))
        mismatch = forecast is not None and forecast != actual
        msg = (
            f"I predicted {ABC[forecast]}. " if forecast is not None else ""
        ) + f"I pressed {ABC[i]} and saw {ABC[actual]}."
        if mismatch:
            self.revisions += 1
            self.observed.clear()
            msg += " The prediction failed. I set aside the prior observations and will check again."
        self.observed[i] = actual
        if actual == self.goal:
            msg += " Target reached and observed."
        return msg

    def step(self):
        if self.paused:
            return "Paused. Use Continue to resume."
        if self.last == self.goal:
            return "Target already observed. Choose another goal or change the machine."
        key = self.choose()
        return self.press(key) if key is not None else self.why()

    def ask(self, q):
        q = q.strip().lower().rstrip(".!?").removeprefix("please ")
        if q in ("history", "show history", "show your work"):
            return (
                "\n".join(
                    f"{n}. Pressed {ABC[i]}, predicted {ABC[p] if p is not None else 'unknown'}, saw {ABC[v]}."
                    for n, (i, p, v) in enumerate(self.events, 1)
                )
                or "No switches pressed yet."
            )
        if q in ("pause", "stop", "wait", "cancel"):
            self.paused = True
            return "Paused. Use Continue to resume."
        if q in ("why", "plan", "what next"):
            return self.why()
        if q in ("status", "results", "what happened"):
            return self.status()
        if q in ("step", "next"):
            return self.step()
        if q in ("change machine", "change the machine"):
            self.machine.change()
            self.last = None
            return "The simulator changed its wiring. The predictor still has the previous observations. Use Step to test them."
        if q in ("continue", "run", "resume", "do it"):
            self.paused = False
            messages = []
            for _ in range(8):
                count = len(self.events)
                messages.append(self.step())
                if self.last == self.goal or count == len(self.events):
                    break
            if self.last != self.goal:
                messages.append("Target unconfirmed. I stopped.")
            return "\n".join(messages)
        match = re.fullmatch(
            r"(goal|target|reach|light|try|press|what if|what if i press|predict) ([a-k])",
            q,
        )
        if match:
            action, key = match.groups()
            index = ABC.index(key.upper())
            if action in ("try", "press"):
                return self.press(index)
            if action in ("what if", "what if i press", "predict"):
                pred = predict(self.observed, index)
                if pred is None:
                    return "I lack a consistent prediction. Try Step."
                return (
                    f"I expect {ABC[index]} to light {ABC[pred]}. I did not press it."
                )
            self.goal = index
            return "New goal " + ABC[index] + ". " + self.why()
        return self.intro()
