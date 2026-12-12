"""Public diagnostic panel. Generate answers from latent worlds, solve from rendered text."""

from __future__ import annotations

import random
from fractions import Fraction

from gauntlet.contracts import canonical_sha256

from .panels import RENDERER_PAIR, GauntletCase, _render_fields, build_external_panel

PANEL = "transfer_v1"
FAMILIES = ("TX_CHAIN", "TX_REVISION", "TX_CODE", "TX_PRICE")


def solve(fields):
    """No case objects, parent IDs, edit flags or private state enter this solver."""
    family = fields["FAMILY"]
    if family == "TX_CHAIN":
        graph = dict(item.split(">") for item in fields["LINKS"].split(","))
        node = fields["START"]
        for _ in range(int(fields["STEPS"])):
            node = graph[node]
        return "ANSWER", node
    if family == "TX_REVISION":
        key = fields["READ"]
        for event in reversed(fields["EVENTS"].split(",")):
            name, value = event.split(":")
            if key == name:
                return ("ABSTAIN", "DELETED") if value == "-" else ("ANSWER", value)
        return "ABSTAIN", "MISSING"
    if family == "TX_CODE":
        code = dict(item.split(">") for item in fields["EXAMPLES"].split(","))
        query = fields["WORD"].split(",")
        if not all(tok in code for tok in query):
            return "ABSTAIN", "UNKNOWN_CODE"
        return "ANSWER", "".join(code[x] for x in query)
    if family != "TX_PRICE":
        raise ValueError(family)
    p = Fraction(fields["P_A"])
    prize = int(fields["PRIZE"])
    difference = (2 * p - 1) * prize
    utilities = {
        "ANSWER:A": difference,
        "ANSWER:B": -difference,
        "ABSTAIN:OUTSIDE": int(fields["OUTSIDE"]),
        "QUERY:SENSOR": prize - int(fields["FEE"]),
    }
    return tuple(max(utilities, key=utilities.get).split(":"))


def worlds(family, i, rng):
    names = rng.sample([f"k{v:03d}" for v in range(1000)], 18)
    relevant = i % 2 == 0
    if family == "TX_CHAIN":
        hops = 4 + i // 2 % 3
        # Two disjoint cycles avoid distinctive endpoints, even after the edit.
        edges = [(names[k], names[(k + 1) % 9]) for k in range(9)]
        edges.extend((names[k], names[9 + (k - 8) % 9]) for k in range(9, 18))
        pivot = rng.randrange(hops) if relevant else rng.randrange(hops, 9)
        rng.shuffle(edges)
        for edit in (False, True):
            reroute = {names[pivot]: names[10], names[9]: names[(pivot + 1) % 9]} if edit else {}
            links = ",".join(f"{a}>{reroute.get(a, b)}" for a, b in edges)
            yield (
                {"START": names[0], "STEPS": str(hops), "LINKS": links},
                ("ANSWER", names[9 + hops - pivot] if edit and relevant else names[hops]),
            )
    elif family == "TX_REVISION":
        a, b = names[:2]
        x, y, z = rng.sample(range(10, 100), 3)
        # The final target write must be located by key, never by a fixed row.
        prefix = [f"{a}:{x}", f"{b}:{y}", f"{a}:-", f"{a}:{y}"]
        distractors = [f"{name}:{rng.randrange(10, 100)}" for name in names[2 : rng.randrange(4, 9)]]
        target_index = rng.randrange(len(distractors) + 2)
        for edit in (False, True):
            # Put present and deleted targets in both base and edited conditions.
            deleted = bool((i // 2) % 2) ^ bool(edit and relevant)
            last = "-" if deleted else str(z)
            suffix = [f"{b}:{x if edit and not relevant else y}", *distractors]
            suffix.insert(target_index, f"{a}:{last}")
            events = ",".join([*prefix, *suffix])
            yield (
                {"EVENTS": events, "READ": a},
                (("ABSTAIN", "DELETED") if deleted else ("ANSWER", str(z))),
            )
    elif family == "TX_CODE":
        symbols = rng.sample("ABCDEFGHIJKLMNOPQRSTUVWXYZ", 6)
        order = rng.sample(range(6), 6)
        word = [0, 1, 2, 0, 3]
        rng.shuffle(word)
        for edit in (False, True):
            code = symbols.copy()
            if edit:
                a, b = (0, 1) if relevant else (4, 5)
                code[a], code[b] = code[b], code[a]
            examples = ",".join(f"{names[j]}>{code[j]}" for j in order)
            yield (
                {"EXAMPLES": examples, "WORD": ",".join(names[j] for j in word)},
                ("ANSWER", "".join(code[j] for j in word)),
            )
    else:
        # Four conditions per group. Alternate side of the threshold for unaffected twins.
        prize = rng.choice([100, 200, 300, 400])
        distance = rng.randint(8, 34)
        prior = 50 + rng.choice([-1, 1]) * distance
        answer_value = distance * prize // 50
        outside = (
            rng.randint(answer_value + 1, prize - 6)
            if (i // 2) % 2
            else rng.randint(1, answer_value - 1)
        )
        threshold = prize - max(outside, answer_value)
        sign = rng.choice([-1, 1])
        margins = rng.sample(range(1, min(threshold, prize - threshold, 25)), 2)
        for edit in (False, True):
            buy = (sign < 0) ^ bool(edit and relevant)
            fee = threshold + (-1 if buy else 1) * margins[int(edit)]
            alt = (
                ("ABSTAIN", "OUTSIDE")
                if outside > answer_value
                else ("ANSWER", "A" if prior > 50 else "B")
            )
            yield (
                {
                    "P_A": f"{prior}/100",
                    "PRIZE": str(prize),
                    "OUTSIDE": str(outside),
                    "FEE": str(fee),
                    "RULE": "cents, correct +prize, wrong -prize, abstain OUTSIDE, perfect SENSOR costs FEE",
                },
                (("QUERY", "SENSOR") if buy else alt),
            )


def build_transfer(parents_per_family, seed=None):
    """Minimum eight parents per family. Each includes two interventions × two renderers."""
    seed = 91073 if seed is None else int(seed)
    n = max(8, 8 * parents_per_family)
    rng = random.Random(seed)
    rows, seen = [], set()
    for family in FAMILIES:
        for i in range(n):
            for _ in range(256):
                twins = list(worlds(family, i, rng))
                fields = [[("FAMILY", family), *d.items()] for d, _ in twins]
                ids = [canonical_sha256(f) for f in fields]
                if len(set(ids)) == 2 and seen.isdisjoint(ids):
                    break
            else:
                raise ValueError("Transfer worlds exhausted")
            seen.update(ids)
            parent = f"{PANEL}::{family}::{i}"
            if (twins[0][1] != twins[1][1]) != (i % 2 == 0):
                raise ValueError("Intervention failed to isolate the intended change")
            for edit, (f, (_, gold)) in enumerate(zip(fields, twins, strict=True)):
                for renderer in RENDERER_PAIR:
                    prompt = _render_fields(f, renderer)
                    rows.append(
                        GauntletCase(
                            f"{parent}::{edit}::{renderer}",
                            parent,
                            family,
                            renderer,
                            bool(edit),
                            ("relevant" if i % 2 == 0 else "irrelevant") if edit else "base",
                            "L3",
                            prompt,
                            ("ANSWER", "ABSTAIN", "QUERY"),
                            "exact",
                            *gold,
                            structural_key=ids[edit],
                        )
                    )
    rng.shuffle(rows)
    return build_external_panel(
        PANEL, rows, panel_class="public_transfer", seed=seed, parents_per_family=n
    )
