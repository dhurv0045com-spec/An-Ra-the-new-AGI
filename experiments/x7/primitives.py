"""Targeted probes with executable intermediate states and matched exposure."""

from __future__ import annotations

import random
from collections import defaultdict
from itertools import accumulate
from .analysis import raw_exact
from .stimuli import _row


def world(family, rng, depth):
    """Return public evidence, independently answerable prefix probes and states."""
    n = rng.randrange(1, 8)
    if family in ("C01", "C02", "C07", "C10"):
        ops = [rng.choice(("inc", "double", "negate")) for _ in range(depth)]

        def apply(x, op):
            return {"inc": x + 1, "double": 2 * x, "negate": -x}[op] % 11

        if family == "C01":
            offset = rng.randrange(11)
            name = "mu" + str(rng.randrange(200))
            examples = " ".join(
                f"{v}->{(v + offset) % 11}" for v in rng.sample(range(11), 4)
            )
            ops = [name] * depth
            prefix = f"Unknown shift modulo 11, {name} examples {examples}. Start {n}."
            states = [(n + (i + 1) * offset) % 11 for i in range(depth)]
        else:
            prefix = f"Modulo 11. Start {n}."
            states = list(accumulate(ops, apply, initial=n))[1:]
        descs = []
        for i in range(depth):
            steps = ops[: i + 1]
            if family == "C07":
                expr = str(n)
                for op in steps:
                    expr = f"{op}({expr})"
                descs.append(expr)
            elif family == "C10":
                descs.append(
                    " then ".join(
                        {
                            "inc": "add one",
                            "double": "multiply by two",
                            "negate": "change sign",
                        }[x]
                        for x in steps
                    )
                )
            else:
                descs.append(" ".join(steps))
        return prefix, descs, list(map(str, states))
    if family in ("C03", "C04"):
        if family == "C03":
            x = rng.sample(list("abcd"), 4)
            ops = [rng.choice(("rotate", "mirror")) for _ in range(depth)]
            start = "2x2 row-major " + "".join(x)
            states = []
            for op in ops:
                x = [x[i] for i in ((2, 0, 3, 1) if op == "rotate" else (1, 0, 3, 2))]
                states.append("".join(x))
        else:
            start = "Emit digits in command order."
            ops = [rng.choice(("left", "right", "twice left")) for _ in range(depth)]
            states = list(
                accumulate(
                    {"left": "0", "right": "1", "twice left": "00"}[op] for op in ops
                )
            )
        return start, [" then ".join(ops[: i + 1]) for i in range(depth)], states
    names = rng.sample(list("ABCDEFGHIJKLMNPQRSTUVWXYZ"), depth + 3)
    if family in ("C05", "C06"):
        edges = [f"{a}>{b}" for a, b in zip(names[:depth], names[1 : depth + 1])]
        rng.shuffle(edges)
        if family == "C05":
            return (
                "Edges " + ",".join(edges),
                [f"{i + 1} hops from {names[0]}" for i in range(depth)],
                names[1 : depth + 1],
            )
        # Absence has open-world semantics; some sampled goals are unreachable.
        queries = [rng.choice((names[i + 1], names[-1])) for i in range(depth)]
        return (
            "Implications " + ",".join(edges) + ". Fact " + names[0],
            [f"Is {x} entailed (yes/unknown)?" for x in queries],
            ["yes" if x != names[-1] else "unknown" for x in queries],
        )
    if family == "C08":
        edits = [f"{names[0]}={v}" for v in rng.sample(range(10), depth)]
        return (
            f"Read latest {names[0]}; sibling {names[1]}={n}.",
            [" ".join(edits[: i + 1]) for i in range(depth)],
            [e[-1] for e in edits],
        )
    if family == "C09":
        obs = [rng.choice(("?", "0", "1")) for _ in range(depth)]
        return (
            "Stable binary sensor. Return MISSING, CONFLICT or the observed value.",
            [" ".join(obs[: i + 1]) for i in range(depth)],
            [
                ("CONFLICT" if len(s) > 1 else next(iter(s), "MISSING"))
                for s in (set(obs[: i + 1]) - {"?"} for i in range(depth))
            ],
        )
    raise ValueError(family)


FAMILIES = tuple(f"C{i:02}" for i in range(1, 11))


def case(seed, index, level, split="train"):
    family = FAMILIES[index % len(FAMILIES)]
    rng = random.Random(f"x7-primitive-v1/{split}/{seed}/{index}")
    depth = {"L1": 1, "L2": 1, "L3": 4, "train_comp": 2}[level]
    setup, probes, states = world(family, rng, depth)
    prompt = (
        setup + " Evaluate " + probes[-1]
        if level != "L2"
        else "Question [" + probes[-1] + "] / Context [" + setup + "]"
    )
    eid = f"{split}/{seed}/{index}/{level}"
    r = _row(eid, 0, prompt, "ANSWER:" + states[-1])
    r.update(
        family=family,
        level=level,
        prefix_probes=[
            dict(prompt=setup + " Evaluate " + q, target="ANSWER:" + v)
            for q, v in zip(probes, states)
        ],
    )
    return r


def practice_batch(seed, step, recipe, n):
    # Reorder the exact same 128-update block. Half primitive, half composition.
    offset = step % 128
    if recipe == "primitive_blocked":
        index = 2 * offset if offset < 64 else 2 * (offset - 64) + 1
    elif recipe == "primitive_interleaved":
        index = offset
    else:
        raise ValueError(recipe)
    ordinal = (step // 128 * 128 + index) * n
    return [
        case(seed, ordinal + j, "L1" if index % 2 == 0 else "train_comp")
        for j in range(n)
    ]


def assess(model, seed, n, exposed):
    rows = []
    for level in ("L1", "L2", "L3"):
        for index in range(n * len(FAMILIES)):
            r = case(seed, index, level, "audit")
            for pos, probe in enumerate(r["prefix_probes"]):
                actual = (
                    r["prompt"]
                    if pos == len(r["prefix_probes"]) - 1
                    else probe["prompt"]
                )
                rows.append(
                    dict(
                        id=r["case_id"],
                        family=r["family"],
                        level=level,
                        position=pos,
                        prompt=actual,
                        target=probe["target"],
                    )
                )
    rows.extend(
        dict(
            id=x["case_id"],
            family="exposed",
            level="L0",
            position=0,
            prompt=x["prompt"],
            target=x["target"],
        )
        for x in exposed
    )
    counts = defaultdict(list)
    model.eval()
    for i in range(0, len(rows), 16):
        chunk = rows[i : i + 16]
        predictions = model.generate_bytes_batch(
            [x["prompt"] for x in chunk], max_new_bytes_list=[24] * len(chunk)
        )
        for x, p in zip(chunk, predictions, strict=True):
            x["prediction"] = p["text"]
            x["correct"] = raw_exact(x["prediction"], x["target"])
            counts[x["level"]].append(x["correct"])
    return dict(
        records=rows,
        levels={k: dict(correct=sum(v), n=len(v)) for k, v in counts.items()},
    )


def corrective_batch(model, seed, step, recipe, n):
    # All arms diagnose the same candidate prefix set and take one target per world.
    # Ground-truth intermediate answers are used only to choose the training example.
    trials = []
    for i in range(n):
        idx = step * n + i
        r = case(seed, idx, "train_comp", "correction_train")
        trials.append(r)
    probes = [p for r in trials for p in r["prefix_probes"]]
    model.eval()
    predicted = model.generate_bytes_batch(
        [p["prompt"] for p in probes], max_new_bytes_list=[24] * len(probes)
    )
    for i, r in enumerate(trials):
        group = r["prefix_probes"]
        wrong = [
            k
            for k, p in enumerate(group)
            if not raw_exact(predicted[2 * i + k]["text"], p["target"])
        ]
        first = wrong[0] if wrong else len(group) - 1
        chosen = (
            first
            if recipe == "first_error_practice"
            else random.Random(f"{seed}/{step}/{i}").randrange(len(group))
        )
        pr = group[chosen]
        r.update(prompt=pr["prompt"], diagnosed_prefix=first, selected_prefix=chosen)
        r["private_gold"].update(
            typed_target=pr["target"], gold_arg=pr["target"].partition(":")[2]
        )
    return trials
