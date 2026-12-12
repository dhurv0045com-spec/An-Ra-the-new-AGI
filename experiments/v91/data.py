"""Split by absolute prior distance, independent outside rewards and public prompts."""

import random
from functools import lru_cache

from experiments.v9.data import FAMILIES, case
from experiments.v9.data import training as original
from experiments.x9.data import canonical_bucket, make_comp_case
from gauntlet.contracts import canonical_sha256


@lru_cache(None)
def distances(split, prize, outside):
    residues = {"train": (0, 1, 2), "validation": (3,), "confirm": (4,)}[split]
    ds = [d for d in range(5, 4400) if d % 5 in residues]
    return (
        [d for d in ds if 2 * d * prize < outside * 10000],
        [d for d in ds if 2 * d * prize > outside * 10000],
    )


def draw(rng, split, family):
    # Every test family has seen and unseen stakes. Outside varies independently.
    prize = rng.choice(
        (80, 120, 180, 250) if split == "train" else (80, 120, 180, 250, 65, 145, 210, 320)
    )
    outside = rng.randint(6, 48)
    lo, hi = distances(split, prize, outside)
    d = rng.choice(lo if family in ("query_abstain", "answer_abstain") else hi)
    d2 = rng.choice(hi) if family == "answer_abstain" else d
    boundary = prize * 10000 - max(2 * d * prize, outside * 10000)
    high = rng.randint(prize + 1, 2 * prize)
    if family == "answer_abstain":
        fees = high, high
    elif family == "high_cost_dominated":
        fees = high, high + rng.randint(1, 99)
    elif rng.random() < 0.5:
        fees = (boundary - 1) // 10000 - rng.randrange(4), boundary // 10000 + rng.randint(1, 4)
    else:
        fees = rng.randint(1, (boundary - 1) // 10000), rng.randint(boundary // 10000 + 1, 2 * prize)
    side = rng.choice("AB")
    sign = rng.choice((-1, 1))
    rows = [case(5000 + sign * x, side, prize, outside, fee) for x, fee in zip((d, d2), fees)]
    rng.shuffle(rows)
    return rows


@lru_cache(None)
def panel(split, tiny):
    size = 2 if tiny else {"validation": 48, "confirm": 192}[split]
    rng = random.Random("v91-frozen-" + split)
    pairs, used = [], set()
    for family in FAMILIES:
        for _ in range(size):
            for _ in range(100):
                rows = draw(rng, split, family)
                keys = sorted({r["world"][:3] for r in rows})
                if not used.intersection(keys):
                    used.update(keys)
                    pairs.append({"parent": canonical_sha256(keys), "family": family, "cases": rows})
                    break
            else:
                raise RuntimeError("Parent exhaustion")
    return pairs


def demonstrations(split, index, reverse, count=4, shuffle=False):
    """Even/odd classification with a random output code. No repeated query in examples."""
    rng = random.Random(f"demo-{split}-{index}")
    # Separate integer ranges give unseen query inputs and familiar support examples.
    q = (
        rng.randrange(100, 600)
        if split == "train"
        else (600 if split == "validation" else 800) + (37 * index + 13) % 199
    )
    symbols = rng.sample("ABCDEFGH" if split == "train" or (index // 2) % 2 == 0 else "JKLMNPQR", 2)
    xs = [
        x for b in (0, 1) for x in rng.sample([a for a in range(100, 600) if a % 2 == b and a != q], 4)
    ]
    xs = xs[: count // 2] + xs[4 : 4 + count // 2]
    rng.shuffle(xs)
    labels = [symbols[(x % 2) ^ reverse] for x in xs]
    if shuffle:
        # Randomize which half of each class is corrupted. Exactly zero association.
        if count not in (4, 8):
            raise ValueError("Shuffle requires balanced groups")
        for b in (0, 1):
            for k in rng.sample([i for i, x in enumerate(xs) if x % 2 == b], count // 4):
                labels[k] = symbols[1 - symbols.index(labels[k])]
    text = " ".join(f"{x}={y}" for x, y in zip(xs, labels))
    prompt = f"Parity code {symbols[0]}/{symbols[1]}. {text} {q}=?"
    target = symbols[(q % 2) ^ reverse]
    return {"prompt": prompt, "target": target, "private_gold": {"typed_target": target}}


def training(job, step):
    if job.block == "bridge":
        return original(job.seed, step, "S1")
    rng = random.Random(f"rich-{job.seed}-{step}")
    rows = [row for i in (2 * step, 2 * step + 1) for row in draw(rng, "train", FAMILIES[i % 4])]
    comp = []
    while len(comp) < 3:
        item = make_comp_case(
            start=rng.randrange(13),
            ops=rng.choices(("INC", "ADD5", "MUL2", "INV_NEG"), k=rng.randint(1, 5)),
        )
        if canonical_bucket(item["canonical_key"]) == "train":
            comp.append(item)
    comp.append(demonstrations("train", f"{job.seed}-{step}", rng.randrange(2), rng.choice((4, 8))))
    return rows, comp
