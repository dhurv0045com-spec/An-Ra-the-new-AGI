"""DIA-12 paired public worlds and fixed-cost teaching. No neural training."""

import json
import random
from dataclasses import dataclass
from itertools import product
from time import process_time_ns

from .active import CONTROLS, SELECTORS, Forecast, observe
from .arena import mismatch, value
from .induce import Boundary
from .loom import digest
from .scholar_study import prefix
from .transfer import suffix

STARTS = {
    "recurring": 4001,
    "repeat": 4101,
    "stable": 4201,
    "rare": 4301,
    "independent": 4401,
}
ARMS = SELECTORS + CONTROLS
PANELS = {name: (name, False) for name in STARTS}
PANELS.update({name + "_demo": (name, True) for name in ("recurring", "repeat")})


def arms(panel):
    return [mode for mode in ARMS if not (mode == "hit" and PANELS[panel][1])]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def flip(word):
    return word.translate(str.maketrans("rs", "sr"))


def target(word, order):
    return "".join(word[i] for i in order)


def independent_target(word, order):
    """Scatter source letters using the inverse assignment, independent of target()."""
    require(sorted(order) == list(range(len(word))), "invalid teacher order")
    result = [""] * len(word)
    for i, letter in enumerate(word):
        result[order.index(i)] = letter
    return "".join(result)


@dataclass(frozen=True)
class World:
    words: tuple
    orders: tuple
    inactive: tuple | None

    @property
    def prior(self):
        return [[x, self.answer(x)] for x in self.words[:4]]

    @property
    def pool(self):
        return self.words[4:16]

    @property
    def test(self):
        return self.words[16:]

    def answer(self, word):
        return target(word, self.orders[self.words.index(word)])


def world(regime, seed):
    if regime not in STARTS:
        raise ValueError(regime)
    inputs = random.Random(f"dia12/inputs/{seed}")
    representatives = ["r" + "".join(bits) for bits in product("rs", repeat=7)][1:]
    words = tuple(
        x if inputs.getrandbits(1) else flip(x)
        for x in inputs.sample(representatives, 24)
    )
    rng = random.Random(f"dia12/orders/{seed}")

    def draw():
        return tuple(rng.sample(range(8), 8))

    if regime == "independent":
        return World(words, tuple(draw() for _ in words), None)
    a, b = draw(), draw()
    while a == b:
        b = draw()
    if regime == "stable":
        return World(words, (a,) * len(words), None)
    if regime == "rare":
        prior, active, inactive = [a, a, a, b], b, a
    else:
        prior = [a, b, a, b]
        active, inactive = (a, b) if rng.getrandbits(1) else (b, a)
    rng.shuffle(prior)
    return World(words, tuple(prior) + (active,) * 20, inactive)


def preflight_data(histories):
    """The judge sees full worlds. No row here is a learner input."""
    train, tests = [], []
    for seed, case in histories.items():
        require(len({min(w, flip(w)) for w in case.words}) == 24, "input leakage")
        for i, (word, order) in enumerate(zip(case.words, case.orders, strict=True)):
            parent = f"{seed}/{min(word, flip(word))}"
            views = [("base", word)]
            if i >= 16:
                views.append(("relevant_edit", flip(word)))
            for view, x in views:
                rows = train if i < 16 else tests
                rows.append(
                    {
                        "case_id": f"{parent}/{view}",
                        "facts": {"history": case.prior, "query": x, "order": order},
                        "parent_id": parent,
                        "gold": target(x, order),
                        "oracle_expected": independent_target(x, order),
                        "view": view,
                    }
                )
    return {"train": train, "eval": tests, "rows": train + tests}


def teach(prior, pool, ask, mode, demo):
    """Public boundary. A teacher accepts one purchase at a time."""
    remaining = list(pool)
    state = [] if mode == "scratch" else [pair[:] for pair in prior]
    snapshots = [state]
    purchases = []
    for _ in range(3):
        x, guesses, scores = Forecast(state).choose(remaining, mode, demo)
        remaining.remove(x)
        queries = [] if demo else ["", *guesses]
        reply = ask(x, queries)
        previous = digest(state)
        updated = observe(state, x, reply, mode)
        require(digest(state) == previous, "old state modified")
        require(mode != "frozen" or digest(updated) == previous, "frozen state changed")
        # Only evidence crosses the restart. Neither a forecast nor an oracle is saved.
        state = json.loads(json.dumps(updated))
        snapshots.append(state)
        purchases.append(
            {
                "word": x,
                "queries": queries,
                "reply": reply,
                "scores": scores,
                "state_sha256": digest(state),
            }
        )
    return purchases, snapshots


def procedure(ranking, answer, seed):
    """Separate downstream assay. No feedback into the teaching policy."""
    teacher = (prefix if seed % 2 else suffix)(answer)
    pupil = Boundary()
    q = pupil.start("rs", f"dia12/probe/{seed}")
    require(q == "", "expected initial empty question")
    pupil.mind.live["analogies"] = list(ranking)
    replies = []
    for i in range(128):
        if pupil.mind.live["cost"] + len(q) > 1024:
            break
        if i == 12:
            pupil = Boundary(pupil.snapshot())
            require(pupil.question() == q, "restart changed pending question")
        require(q not in pupil.mind.live["seen"], "repeated procedure query")
        y = value(teacher, q)
        replies.append([q, y])
        q = pupil.answer(y)
    result = pupil.finish()
    bank = Boundary(pupil.snapshot()).mind.bank
    require(bool(bank) == ("index" in result), "save mismatch")
    witness = mismatch(teacher, bank[-1]) if bank else None
    return {
        "replies": replies,
        "machine": bank[-1] if bank else None,
        "status": "abstain" if not bank else "exact" if witness is None else "wrong",
        "witness": witness,
    }


def run(case, seed, mode, demo=False):
    allowed = list(case.pool)

    def ask(word, questions):
        require(word in allowed, "repeated or private input")
        allowed.remove(word)
        truth = case.answer(word)
        if demo:
            require(not questions, "unexpected demo queries")
            return truth
        require(
            len(questions) == len(set(questions)) == 7
            and questions[0] == ""
            and sum(map(len, questions)) == 48,
            "unmatched budget",
        )
        return {q: str(int(q == truth)) for q in questions}

    start = process_time_ns()
    steps, states = teach(case.prior, case.pool, ask, mode, demo)
    selected = process_time_ns()
    predictions = []
    for state in states:
        learner = Forecast(state)
        predictions.append([learner.predict(x, mode)[0] for x in case.test])
    evaluated = process_time_ns()
    trial = procedure(predictions[-1][0], case.answer(case.test[0]), seed)
    end = process_time_ns()
    return {
        "purchases": steps,
        "predictions": predictions,
        "procedure": trial,
        "cpu_ns": {
            "acquisition": selected - start,
            "forecast": evaluated - selected,
            "procedure": end - evaluated,
        },
    }
