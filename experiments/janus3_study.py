"""DIA-20 teacher. No true graph, sensor rate or cause label enters Janus."""

import random

import numpy as np
import torch

from experiments.dia19 import TARGETS, effects
from experiments.dia19_study import BLOCKS, simulate, world
from experiments.janus3 import Lesson

PANELS = (*BLOCKS, "storm", "storm_shift")


def make(panel, seed, repeat=False):
    shifted = panel in ("rewired", "both", "storm_shift")
    rate = (
        0.2 if panel.startswith("storm") else 0.1 if panel in ("noisy", "both") else 0.0
    )
    edges, actual, root, _ = world("rewired" if shifted else "clean", seed)
    gold = [simulate(actual, root, t) for t in TARGETS]
    if gold != effects(actual)[root, 5:].tolist():
        raise ValueError("teacher drift")
    lesson = Lesson(edges)
    for t in range(2):
        a = lesson.history[0][0] if repeat and t else lesson.ask()
        y = simulate(actual, root, a)
        rng = random.Random(f"sensor/{seed}/{t}/{a}")
        for j in range(10):
            if j != a and rng.random() < rate:
                y ^= 1 << j
        lesson.observe(a, y)
    return lesson, gold


def corpus(smoke):
    offset = 20000 if smoke else 0
    data = []
    fixture = {"train": [], "eval": []}
    for split in ("train", "eval"):
        train = split == "train"
        n = 8 if smoke else 192 if train else 128
        for i, panel in enumerate(BLOCKS if train else PANELS):
            for j in range(n):
                seed = (301000 if train else 311000) + offset + 1000 * i + j
                lesson, gold = make(panel, seed)
                x, w = lesson.evidence()
                table = lesson.model.table[:, 5:]
                expected = (table == np.array(gold)).T @ w.T
                if train:
                    data.append((x, torch.tensor(expected, dtype=torch.float32)))
                if j < 8:
                    edges, root = world(
                        "rewired"
                        if panel in ("rewired", "both", "storm_shift")
                        else "clean",
                        seed,
                    )[1:3]
                    fixture[split].append(
                        {
                            "parent_id": str(seed),
                            "facts": {"edges": edges, "root": root, "action": 5},
                            "gold": str(gold[0]),
                            "oracle_expected": str(effects(edges)[root, 5]),
                        }
                    )
                if not train:
                    yield panel, lesson, gold
                    second, truth = make(panel, seed, True)
                    if second.history[0] != lesson.history[0] or truth != gold:
                        raise ValueError("repeat drift")
                    yield panel + "_repeat", second, truth
    yield "training", tuple(torch.stack(t) for t in zip(*data, strict=True)), fixture


def panel_data(cases):
    features = []
    votes = []
    labels = []
    baselines = []
    for lesson, gold in cases:
        x, w = lesson.evidence()
        m = lesson.model
        old = []
        for extended in (False, True):
            mass = m.prior.copy()
            if not extended:
                mass[10:] = 0
            for a, y in lesson.history:
                mass = m.update(mass, a, y)
            old.append(m.predict(mass)[0])
        baselines.append(old)
        features.append(x)
        labels.append(gold)
        votes.append(
            [
                [np.bincount(m.table[:, k], weights=v, minlength=1024) for v in w]
                for k in TARGETS
            ]
        )
    return (
        torch.stack(features),
        np.asarray(votes),
        np.asarray(labels),
        np.asarray(baselines),
    )


@torch.no_grad()
def score(data, model=None):
    x, votes, gold, base = data

    def measure(mix):
        prob = np.einsum("be,bqek->bqk", mix, votes)
        pred = prob.round(11).argmax(-1)
        target = np.take_along_axis(prob, gold[..., None], axis=-1)
        return {
            "correct": int((pred == gold).sum()),
            "first": (pred[:, 0] == gold[:, 0]).tolist(),
            "nll": float(-np.log(target.clip(1e-30)).mean()),
            "change": mix[:, 2:].sum(-1).tolist(),
        }

    if model is not None:
        return measure(model(x[:, None])[:, 0].softmax(-1).double().numpy())
    return {
        "bayes": measure(x.double().softmax(-1).numpy()),
        "uniform": measure(np.full(x.shape, 0.25)),
        "fixed": {"correct": int((base[:, 0] == gold).sum())},
        "repair": {"correct": int((base[:, 1] == gold).sum())},
    }
