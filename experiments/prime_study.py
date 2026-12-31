"""DIA-45 to DIA-54. Sequential public interviews with a hidden teacher."""

import json
import math
import random

import numpy as np
import torch

from experiments import prime
from experiments.prime_worlds import evaluate


def syntax(p):
    if "?" not in p:
        return prime.descriptor(p)
    size = sum(c.isdigit() for c in p)
    return [
        *[float(size == k) for k in range(3, 7)],
        *[p.count(c) / 5 for c in "&|^"],
        (1 + int(size > 3)) / 5,
        float(size == 5) / 2,
        0.0,
        0.0,
        0.0,
        size / 6,
        len(set(p) & set("&|^")) / 3,
    ]


def materialize(rows):
    table = []
    label = []
    meta = []
    for row in rows:
        names = row["names"]
        data = b"".join(evaluate(p).to_bytes(32, "little") for p in names)
        bits = np.unpackbits(
            np.frombuffer(data, dtype=np.uint8).reshape(len(names), 32),
            axis=1,
            bitorder="little",
        )
        table.append(bits[:, row["order"]].T)
        label.append([evaluate(row["expr"]) >> x & 1 for x in row["order"]])
        meta.append([syntax(p) for p in names])
    return (
        torch.from_numpy(np.stack(table)).bool(),
        torch.tensor([r["obs"] for r in rows]).bool(),
        torch.tensor(label).bool(),
        torch.tensor(meta),
    )


class Reliability:
    """Only completed episodes update a source. Empty state is a 10% prior."""

    def __init__(self, mode, records=None):
        self.mode = mode
        self.records = {} if records is None else records

    def trust(self, key):
        bad, total = self.records.get(key, (0, 0))
        rate = min(0.45, (bad + 1) / (total + 10))
        return math.log((1 - rate) / rate)

    def update(self, key, bits):
        if self.mode == "cold":
            return
        bad, total = self.records.get(key, (0, 0))
        factor = 0.8 if self.mode == "decay" else 1.0
        self.records[key] = [factor * bad + sum(bits), factor * total + len(bits)]


def interview(pool, initial, trust, teacher, rule):
    paid = torch.zeros_like(initial)
    picks = []
    answers = []
    for turn in range(3):
        cost = 2 * initial + trust * paid
        mass = (-cost).softmax(0)
        q = pool.float() @ mass
        utility = q * (1 - q)
        utility[picks] = -1
        idx = int(utility.argmax())
        if turn == 2 and rule != "fresh":
            suspicion = [
                float(q[j] if not y else 1 - q[j])
                for j, y in zip(picks, answers, strict=True)
            ]
            which = int(suspicion[1] > suspicion[0])
            if rule == "random":
                idx = picks[teacher.random_pick]
            elif rule == "target" or (rule == "selective" and suspicion[which] > 0.2):
                idx = picks[which]
        reply = teacher.ask(idx)
        # A repeated answer is conditionally scored using the advertised echo rate.
        if idx in picks:
            old = answers[picks.index(idx)]
            if reply != old:
                paid -= (pool[idx] != old).float()
            else:
                a = teacher.echo
                r = 1 / (1 + math.exp(trust))
                ratio = (a + (1 - a) * (1 - r)) / (a + (1 - a) * r)
                paid += math.log(ratio) / trust * (pool[idx] != reply)
        else:
            paid += (pool[idx] != reply).float()
        picks.append(idx)
        answers.append(reply)
    return picks, answers, int((2 * initial + trust * paid).argmin())


class Teacher:
    def __init__(self, y, seed, key, rate, echo):
        rng = random.Random(f"{seed}/{key}")
        self.random_pick = rng.randrange(2)
        self.echo = echo
        self.noise = [rng.random() < rate for _ in range(3)]
        self.repeat = rng.random() < echo
        self.y = y
        self.history = {}

    def ask(self, j):
        answer = int(self.y[j]) ^ self.noise[len(self.history)]
        if j in self.history and self.repeat:
            answer = self.history[j]
        self.history[j] = answer
        return answer


def collect(
    data, seed, mode="decay", rule="fresh", echo=0, width=160, switch=True, restart=True
):
    t, obs, gold, _ = data
    initial = (t[:, :32, :width] != obs[:, :, None]).sum(1).float()
    memory = Reliability(mode)
    results = []
    for i in range(len(t)):
        if i == 240:
            memory = Reliability(mode)
        offset = i % 240
        key = "AB"[(offset // 6) % 2]
        if restart and offset % 60 == 30:
            memory = Reliability(mode, json.loads(json.dumps(memory.records)))
        reverse = (offset >= 120) if switch else False
        rate = 0.29 if ((key == "B") ^ reverse) else 0.02
        trust = memory.trust(key)
        y = gold[i, 32:96]
        teacher = Teacher(y, seed, i, rate, echo)
        picks, replies, winner = interview(
            t[i, 32:96, :width], initial[i], trust, teacher, rule
        )
        mistakes = [int(int(y[j]) != r) for j, r in zip(picks, replies, strict=True)]
        hit = bool((t[i, :, winner] == gold[i]).all())
        results.append(
            {
                "key": key,
                "trust": trust,
                "picks": picks,
                "replies": replies,
                "winner": winner,
                "hit": hit,
                "mistakes": mistakes,
            }
        )
        memory.update(key, mistakes)
    return results


def inputs(data, receipts, width=160):
    t, obs, _, syntax = data
    args = [
        torch.tensor([r[k] for r in receipts]) for k in ("picks", "replies", "trust")
    ]
    return prime.evidence(
        t[:, :96, :width], obs, args[0], args[1], syntax[:, :width], args[2]
    )


@torch.no_grad()
def decide(m, prepared, ablate="full"):
    idx, cost, x = prepared
    if ablate == "committee":
        return idx[:, 0]
    if ablate == "syntax":
        local = (1.5 * x[:, :, 20] - cost).argmax(1)
        return idx.gather(1, local[:, None]).flatten()
    x = x.clone()
    if ablate == "no_syntax":
        x[:, :, 18:] = 0
    dev = next(m.parameters()).device
    x = x.to(dev)
    scores = []
    for i in range(8):
        parts = []
        for row in x.roll(i, 1).split(64):
            padded = torch.nn.functional.pad(row, (0, 0, 0, 0, 0, 64 - len(row)))
            parts.append(prime.logits(m, padded)[: len(row)])
        scores.append(torch.cat(parts).roll(-i, 1))
    logits = torch.stack(scores).mean(0).cpu()
    if ablate != "no_prior":
        logits -= cost
    return idx.gather(1, logits.argmax(1)[:, None]).flatten()


def score(data, id):
    t, _, gold, _ = data
    diff = t[torch.arange(len(t)), :, id] != gold
    return {
        "ids": id.tolist(),
        "exact": (~diff.any(1)).tolist(),
        "heldout": (~diff[:, 96:]).sum(1).tolist(),
    }
