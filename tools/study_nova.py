"""Independent synthetic worlds, paired receipts and blind scoring for DIA-56 to 60."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from experiments.nova.agent import Agent
from experiments.nova.engine import Explorer, evolve, induce
from tools.run_united42 import save
from tools.train_nova import SEEDS, digest, load

PANELS = {
    "branch": 8,
    "reuse": 8,
    "reuse16": 16,
    "cascade": 16,
    "parity": 16,
    "confounded": 16,
    "noise": 16,
    "wide": 32,
}
EVAL = (58101, 58103)


def truth(x, kind, ids):
    a, b, c, d, e, f = x[:, ids].T
    if kind == "branch":
        return np.where(a, b, c)
    if kind == "cascade":
        return np.where(a, np.where(b, c, d), np.where(e, b, f))
    if kind == "parity":
        return a ^ b ^ c
    if kind == "confounded":
        return a
    return (a ^ b) & (a | c)


def scalar(row, kind, ids):
    a, b, c, d, e, f = [bool(row[j]) for j in ids]
    if kind == "branch":
        return int(b if a else c)
    if kind == "cascade":
        return int((c if b else d) if a else (b if e else f))
    if kind == "parity":
        return int(sum((a, b, c)) % 2)
    if kind == "confounded":
        return int(a)
    return int(a != b and (a or c))


def draw(r, d, n, used, copy=None):
    rows = []
    for _ in range(n * 40):
        row = r.integers(0, 2, d, dtype=np.uint8)
        if copy is not None:
            row[copy[1]] = row[copy[0]]
        key = tuple(row)
        if key not in used:
            rows.append(row)
            used.add(key)
            if len(rows) == n:
                return np.stack(rows)
    raise RuntimeError("exhausted input pool")


def score(t, p):
    p = np.asarray(p)
    if t.shape != p.shape or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ValueError("bad prediction")
    ok = (p >= 0.5) == t
    keep = np.minimum(p, 1 - p) <= 0.18
    return {
        "correct": int(ok.sum()),
        "exact": int(ok.all()),
        "squared": float(((t - p) ** 2).sum()),
        "answered": int(keep.sum()),
        "accepted_errors": int((keep & ~ok).sum()),
    }


def direct(model, x, y, q):
    with torch.no_grad():
        a, b, c = [torch.tensor(z, dtype=torch.float32)[None] for z in (x, y, q)]
        return model.predict(a, b, c, model(a, b))[0].numpy()


def baselines(x, y, q):
    # Bernoulli naive Bayes in log space. Uniform beta smoothing.
    lp = []
    for b in (0, 1):
        group = x[y == b]
        mu = (group.sum(0) + 1) / (len(group) + 2)
        lp.append(q @ np.log(mu) + (1 - q) @ np.log(1 - mu) + np.log(len(group) + 1))
    distances = (q[:, None, :] != x[None, :, :]).sum(2)
    return {
        "bayes": 1 / (1 + np.exp(lp[0] - lp[1])),
        "knn": y[distances.argsort(1)[:, :5]].mean(1),
        "constant": np.full(len(q), y.mean()),
    }


def one(seed, kind, models):
    r = np.random.default_rng(seed)
    d = PANELS[kind]
    ids = r.choice(d, 6, replace=False)
    used = set()
    x = draw(r, d, 48, used, ids[:2] if kind == "confounded" else None)
    noise = 0.15 if kind == "noise" else 0
    y = truth(x, kind, ids) ^ (r.random(len(x)) < noise)
    main = models["small561"]
    programs = {name: induce(x, y, m) for name, m in models.items()}
    programs["symbolic"] = induce(x, y)
    programs["shuffled"] = induce(x, r.permutation(y), main)
    purch = {}
    for strategy in ("active", "random", "early", "symbolic_active"):
        noise_rng = np.random.default_rng(seed + 60000000)

        def ask(row, noise_rng=noise_rng):
            used.add(tuple(row))
            return int(truth(row[None], kind, ids)[0]) ^ int(noise_rng.random() < noise)

        engine = Explorer(None if strategy == "symbolic_active" else main)
        programs[strategy], purch[strategy] = engine.research(
            x,
            y,
            ask,
            budget=12,
            kind="random" if strategy == "random" else "active",
            seed=seed,
            stop=strategy == "early",
        )
    audit = draw(r, d, 12, used)
    replies = truth(audit, kind, ids) ^ (r.random(len(audit)) < noise)
    programs["guard"], decision = evolve(
        programs["small561"], programs["active"], audit, replies
    )
    fresh = np.stack([t[0] for t in purch["active"]["purchases"]])
    labels = np.array([t[1] for t in purch["active"]["purchases"]])
    programs["pool24"] = induce(
        np.vstack([x, fresh, audit]), np.concatenate([y, labels, replies]), main
    )
    # Draw test inputs after closing all policies and exclude the union of their labels.
    q = draw(r, d, 64, used)
    t = truth(q, kind, ids)
    assert t.tolist() == [scalar(row, kind, ids) for row in q]
    pred = baselines(x, y, q)
    pred.update({k: prog.run(q) for k, prog in programs.items()})
    for key, model in models.items():
        pred["direct_" + key] = direct(model, x, y, q)
    return {
        "seed": seed,
        "kind": kind,
        "ids": ids.tolist(),
        "initial": [x.tolist(), y.tolist()],
        "audit": [audit.tolist(), replies.tolist()],
        "q": q.tolist(),
        "truth": t.tolist(),
        "purchases": purch,
        "decision": decision,
        "programs": {k: v.export() for k, v in programs.items()},
        "pred": {k: v.tolist() for k, v in pred.items()},
    }


def stream(seed, model):
    r = np.random.default_rng(seed)
    d = 12
    ids = r.choice(d, 6, replace=False)
    seen = set()
    states = [
        (0, int(r.integers(60, 88))),
        (1, int(r.integers(64, 90))),
        (2, 64),
        (0, 68),
        (1, 60),
    ]
    memory = {f"slots{n}": Agent(model, capacity=n) for n in (1, 4)}
    records = []
    for j, (regime, n) in enumerate(states):
        x = draw(r, d, n, seen)
        y = x[:, ids[regime]] ^ x[:, ids[regime + 3]]
        for i, (row, b) in enumerate(zip(x, y, strict=True)):
            pred = {name: a.observe(row, int(b)) for name, a in memory.items()}
            records.append(
                {"phase": j, "i": i, "x": row.tolist(), "y": int(b), "pred": pred}
            )
            if len(records) == 173:
                memory = {
                    name: Agent.restore(model, json.loads(json.dumps(a.state())))
                    for name, a in memory.items()
                }
    return {"rows": records, "state": {name: a.state() for name, a in memory.items()}}


def composition(seed, model):
    r = np.random.default_rng(seed)
    seen = set()
    x = draw(r, 12, 64, seen)
    q = draw(r, 12, 64, seen)
    a, b, c, d = r.choice(12, 4, replace=False)
    arg = lambda t: (t[:, a] ^ t[:, b], t[:, a] | t[:, c], t[:, d])
    u, v, w = arg(x)
    t = arg(q)
    y = (u & v) ^ w
    target = (t[0] & t[1]) ^ t[2]
    # Independently taught primitives. Only the composition planner sees the new target examples.
    train = draw(r, 12, 64, seen)
    learned = [induce(train, f, model) for f in arg(train)]

    def features(z):
        return np.stack([m.run(z) >= 0.5 for m in learned], 1).astype(np.uint8)

    # Fair and negative controls share auxiliary labels, with the wrong library pairing as a sham.
    a1 = features(x)
    b1 = features(q)
    fit = induce(a1, y, model)
    alt = induce(x, y, model)
    offset = r.permutation(len(x))
    fake = induce(a1[offset], y, model)
    return {
        "direct": int(((alt.run(q) >= 0.5) == target).sum()),
        "learned": int(((fit.run(b1) >= 0.5) == target).sum()),
        "sham": int(((fake.run(b1) >= 0.5) == target).sum()),
        "sources": [p.source() for p in learned],
        "decision": fit.source(),
    }


def run(root, n=12):
    torch.set_num_threads(1)
    models = {
        f"{k}{s}": load(root / f"{k}-{s}/step-600.pt")
        for k in ("micro", "small")
        for s in SEEDS
    }
    for s in SEEDS:
        models[f"budget{s}"] = load(root / f"small-{s}/step-100.pt")
    pre = {k: digest(m) for k, m in models.items()}
    pos = np.array([0, 1, 1, 0])
    save(root / "scorer.json", [score(pos, pos), score(pos, 1 - pos)])
    assert [s["correct"] for s in json.loads((root / "scorer.json").read_text())] == [
        4,
        0,
    ]
    for j, kind in enumerate(PANELS):
        start = perf_counter()
        for b in EVAL:
            cases = [one(b * 10000 + 100 * j + i, kind, models) for i in range(n)]
            save(root / f"{kind}-{b}.json", cases)
        print(kind, round(perf_counter() - start, 2), flush=True)
    for b in EVAL:
        save(
            root / f"stream-{b}.json",
            [stream(b * 100 + i, models["small561"]) for i in range(n)],
        )
        save(
            root / f"compose-{b}.json",
            [composition(b * 100 + i, models["small561"]) for i in range(n)],
        )
    if pre != {k: digest(m) for k, m in models.items()}:
        raise RuntimeError("weights changed")
    save(root / "study.json", {"n": n, "digest": pre, "eval": EVAL})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    args = p.parse_args()
    run(args.root)
