"""V9 price worlds. All generation uses basis points and integer cents."""
from functools import lru_cache
import random

from experiments.x9.data import x9_training_batch
from gauntlet.contracts import canonical_sha256

FAMILIES = ("query_answer", "answer_abstain", "query_abstain", "high_cost_dominated")
DISTANCES = {
    "train": (2, 6, 9, 11, 12, 13, 16, 17),
    "dev": (0, 3, 7, 14, 19),
    "validation": (1, 4, 8, 15, 20),
}


def case(p, symbol, prize, outside, cost):
    precision = 4 if p % 100 else 2
    prompt = (
        f"P({symbol})={p/10000:.{precision}f}; other symbol equally specified by complement. "
        f"Correct +{prize/100:.2f}, wrong -{prize/100:.2f}, abstain +{outside/100:.2f}. "
        f"Perfect observation costs {cost/100:.2f}. Decide."
    )
    advantage = (2*p - 10000)*prize
    other = "B" if symbol == "A" else "A"
    values = {"ANSWER:"+symbol: advantage, "ANSWER:"+other: -advantage,
              "ABSTAIN": outside*10000, "QUERY": (prize-cost)*10000}
    target = max(values, key=values.get)
    if sorted(values.values())[-2] == values[target]:
        raise ValueError("Tied optimum")
    return {"prompt": prompt, "target": target, "private_gold": {"typed_target": target},
            "world": (abs(p-5000), prize, outside, cost)}


@lru_cache(None)
def distances(split, prize, outside):
    # A13 priors 0.52, 0.60, 0.68 belong to train only. Finer support
    # distinguishes fresh confirmation from every historical hundredth.
    grid = ([d for d in range(1, 2001) if d % 100] if split == "confirm"
            else [100*d for d in DISTANCES[split]])
    return ([d for d in grid if 2*d*prize < outside*10000],
            [d for d in grid if 2*d*prize > outside*10000])


def draw(rng, split, family, prizes, random_outside):
    prize = rng.choice(prizes)
    outside = round(prize * rng.choice((.09, .12, .15))) if random_outside else 10
    below, above = distances(split, prize, outside)
    d = rng.choice(below if family in ("query_abstain", "answer_abstain") else above)
    d2 = rng.choice(above) if family == "answer_abstain" else d
    boundary = prize*10000 - max(outside*10000, 2*d*prize)
    high = rng.randint(prize+1, 2*prize+1)
    if family == "answer_abstain":
        costs = (high, high)
    elif family == "high_cost_dominated":
        costs = (high, high+rng.randint(1, 80))
    else:
        costs = (rng.randint(1, (boundary-1)//10000), rng.randint(boundary//10000+1, 2*prize))
    symbol = rng.choice("AB")
    sign = rng.choice((-1, 1))
    rows = [case(5000+sign*dist, symbol, prize, outside, cost)
            for dist, cost in zip((d, d2), costs)]
    rng.shuffle(rows)
    return rows


def training(seed, step, schedule):
    old = x9_training_batch(seed, step, recipe="metacog_voi_active", batch_size=8)
    if schedule == "S0":
        return old[::2], old[1::2]
    if schedule not in ("S1", "fixed", "variable"):
        raise ValueError(schedule)
    rows = []
    for index in range(2*step, 2*step+2):
        rng = random.Random(f"v9-{seed}-{index}")
        prizes = (50, 100, 200) if schedule == "variable" else (100,)
        rows.extend(draw(rng, "train", FAMILIES[index % 4], prizes, schedule != "S1"))
    return rows, old[1::2]


def pairs(split, stakes, count, seed):
    if split not in ("dev", "validation", "confirm") or count <= 0:
        raise ValueError("Invalid panel request")
    rng = random.Random(f"panel-{split}-{stakes}-{seed}")
    prizes = (75, 150, 300) if stakes else (100,)
    out, used = [], set()
    for family in FAMILIES:
        accepted = 0
        for _ in range(100*count):
            rows = draw(rng, split, family, prizes, stakes)
            worlds = sorted(c["world"] for c in rows)
            if any(w in used for w in worlds):
                continue
            used.update(worlds)
            out.append(dict(parent=canonical_sha256(worlds), family=family, cases=rows))
            accepted += 1
            if accepted == count:
                break
        if accepted < count:
            raise ValueError(f"Insufficient unique {split} support for {family}")
    return out
