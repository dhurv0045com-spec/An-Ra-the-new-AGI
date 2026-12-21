"""Small addressed affine worlds, generated independently of model code."""

import random
from itertools import product


def execute(initial, program, modulus):
    state = list(initial)
    trace = []
    for dst, src, a, b in program:
        state[dst] = (a * state[src] + b) % modulus
        trace.append(state.copy())
    return trace


def consistent_rules(demonstrations, modulus):
    """Enumerate all affine hypotheses matching observed input/output pairs."""
    return [
        (a, b)
        for a, b in product(range(modulus), repeat=2)
        if all((a * x + b) % modulus == y for x, y in demonstrations)
    ]


def demonstration_world(a, b, modulus, query, ambiguous=False):
    # All residues are available for demonstrations; ambiguous cases use one.
    xs = [x for x in range(modulus) if x != query]
    demos = [(x, (a * x + b) % modulus) for x in xs]
    if ambiguous:
        demos = demos[:1]
    hypotheses = consistent_rules(demos, modulus)
    answers = sorted({(u * query + v) % modulus for u, v in hypotheses})
    return {
        "demonstrations": demos,
        "query": query,
        "hypotheses": hypotheses,
        "possible_answers": answers,
        "identifiable": len(answers) == 1,
    }


def generate_case(seed, length=8, slots=4, modulus=7):
    if length < 1 or slots < 1 or modulus < 2:
        raise ValueError("length, slots and modulus must be positive (modulus >= 2)")
    rng = random.Random(seed)
    initial = [rng.randrange(modulus) for _ in range(slots)]
    program = [
        [
            rng.randrange(slots),
            rng.randrange(slots),
            rng.randrange(modulus),
            rng.randrange(modulus),
        ]
        for _ in range(length)
    ]
    trace = execute(initial, program, modulus)
    # Last write guarantees a causal intervention on the resulting final vector.
    changed = [op.copy() for op in program]
    changed[-1][3] = (changed[-1][3] + 1) % modulus
    changed_trace = execute(initial, changed, modulus)
    tokens = [f"R{d} = {a} * R{s} + {b} ;" for d, s, a, b in program]
    layouts = {
        "compact": " ".join(tokens),
        "lines": "\n".join(tokens),
        "padded": "  \n" + "  \n\n".join(tokens) + "  ",
    }
    return {
        "initial": initial,
        "program": program,
        "trace": trace,
        "final": trace[-1],
        "modulus": modulus,
        "layouts": layouts,
        "intervention": {
            "program": changed,
            "trace": changed_trace,
            "final": changed_trace[-1],
        },
    }


def generate_batch(seeds, length=8, slots=4, modulus=7):
    """Return cases; tensor conversion stays in the learner to avoid a torch dependency."""
    return [generate_case(seed, length, slots, modulus) for seed in seeds]


def rule_partition(modulus=7):
    """Fixed disjoint rule families; held-out rules never occur in training."""
    rules = list(product(range(1, modulus), range(modulus)))
    return {
        "train": [r for r in rules if (r[0] + 2 * r[1]) % 3 != 0],
        "test": [r for r in rules if (r[0] + 2 * r[1]) % 3 == 0],
    }


def make_episode(seed, length=8, slots=4, modulus=7, split="train", ambiguous=False):
    """Same addressed program rendered parsed, as tokens, and with private aliases.

    Modulus 7 is the supported prime world. Demonstrations have exactly two
    inputs, adjacent modulo 7 when identifiable and repeated when ambiguous.
    """
    if modulus != 7 or slots < 2 or length < 1:
        raise ValueError("requires modulus 7, at least two slots, positive length")
    rng = random.Random(seed)
    pool = rule_partition(modulus)[split]
    selected = rng.sample(pool, min(3, len(pool)))
    initial = [rng.randrange(modulus) for _ in range(slots)]
    program = []
    for i in range(length):
        dst = rng.randrange(slots)
        src = (dst + rng.randrange(1, slots)) % slots
        a, b = rng.choice(selected)
        program.append([dst, src, a, b])
    trace = execute(initial, program, modulus)
    aliases = list(range(len(selected)))
    rng.shuffle(aliases)
    alias_for = dict(zip(selected, aliases))
    demos = []
    for rule in selected:
        a, b = rule
        x = rng.randrange(modulus)
        xs = [x, x if ambiguous else (x + 1) % modulus]
        demos.append(
            [alias_for[rule], *[v for xx in xs for v in (xx, (a * xx + b) % modulus)]]
        )
    demos.sort()
    private_program = [[d, s, alias_for[(a, b)]] for d, s, a, b in program]
    # Raw symbols are integer tokens with explicit syntax and boundaries.
    # Vocabulary: 0=write, 1=from, 2=mul, 3=add, 4=end,
    # registers start at 5, residues at 5+slots.
    raw = [
        v
        for d, s, a, b in program
        for v in (0, 5 + d, 1, 5 + s, 2, 5 + slots + a, 3, 5 + slots + b, 4)
    ]
    alt = [
        v
        for instruction in [raw[i : i + 9] for i in range(0, len(raw), 9)]
        for v in ([5 + slots + modulus] + instruction)
    ]
    changed = [op.copy() for op in program]
    changed[-1][3] = (changed[-1][3] + 1) % modulus
    return {
        "initial": initial,
        "program": program,
        "trace": trace,
        "final": trace[-1],
        "modulus": modulus,
        "parsed": program,
        "raw": raw,
        "raw_padded": alt,
        "private": {"program": private_program, "demonstrations": demos},
        "intervention": {
            "program": changed,
            "trace": execute(initial, changed, modulus),
            "final": execute(initial, changed, modulus)[-1],
        },
    }


def verify_private(episode):
    """Enumerate consistent shared operation hypotheses, then execute independently.

    Returns possible complete traces, preserving correlations from repeated aliases.
    Intended for small worlds; never supply result as inference input.
    """
    p = episode["private"]
    m = episode["modulus"]
    candidates = {
        alias: consistent_rules([(x1, y1), (x2, y2)], m)
        for alias, x1, y1, x2, y2 in p["demonstrations"]
    }
    keys = sorted(candidates)
    trajectories = set()
    for values in product(*(candidates[k] for k in keys)):
        rules = dict(zip(keys, values))
        state = list(episode["initial"])
        trajectory = []
        for d, s, alias in p["program"]:
            a, b = rules[alias]
            # Deliberately independent from execute.
            next_state = state.copy()
            next_state[d] = (a * state[s] + b) % m
            state = next_state
            trajectory.append(tuple(state))
        trajectories.add(tuple(trajectory))
    finals = {trajectory[-1] for trajectory in trajectories}
    return {
        "identifiable": len(finals) == 1,
        "possible_finals": sorted(finals),
        "trace_identifiable": len(trajectories) == 1,
        "hypothesis_counts": {k: len(v) for k, v in candidates.items()},
    }


def tensor_batch(seeds, length=8, slots=4, split="train", ambiguous=False):
    """Model-ready tensors and separate private verification targets."""
    import torch

    cases = [
        make_episode(seed, length, slots, split=split, ambiguous=ambiguous)
        for seed in seeds
    ]

    def tensor(path):
        return torch.tensor([path(c) for c in cases], dtype=torch.long)

    inputs = {
        "initial": tensor(lambda c: c["initial"]),
        "parsed": tensor(lambda c: c["parsed"]),
        "raw": tensor(lambda c: c["raw"]),
        "raw_padded": tensor(lambda c: c["raw_padded"]),
        "private_program": tensor(lambda c: c["private"]["program"]),
        "demonstrations": tensor(lambda c: c["private"]["demonstrations"]),
    }
    targets = {
        "final": tensor(lambda c: c["final"]),
        "trace": tensor(lambda c: c["trace"]),
        "identifiable": torch.tensor(
            [verify_private(c)["identifiable"] for c in cases]
        ),
    }
    return inputs, targets


def decode_raw(tokens, slots, padded=False):
    """Independent syntax parser; rejects malformed or out-of-range symbols."""
    width = 10 if padded else 9
    if len(tokens) % width:
        raise ValueError("truncated instruction")
    program = []
    for offset in range(0, len(tokens), width):
        row = tokens[offset : offset + width]
        if padded:
            if row[0] != 5 + slots + 7:
                raise ValueError("invalid padding")
            row = row[1:]
        if [row[i] for i in (0, 2, 4, 6, 8)] != [0, 1, 2, 3, 4]:
            raise ValueError("invalid syntax")
        d, s, a, b = row[1] - 5, row[3] - 5, row[5] - 5 - slots, row[7] - 5 - slots
        if not (0 <= d < slots and 0 <= s < slots and 0 <= a < 7 and 0 <= b < 7):
            raise ValueError("out of range symbol")
        program.append([d, s, a, b])
    return program
