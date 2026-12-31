"""Shared post-purchase tests. One test set for every policy, with the union of paid rows excluded."""

import gzip
import json
import time

import numpy as np
import torch

from experiments.nova.engine import Explorer, Program, evolve, induce, repair
from tools.admit_nova import signal
from tools.audit_nova import compare, metrics, require
from tools.nova_gpu import ARMS, digest, frozen, save
from tools.study_nova import PANELS, baselines, composition, draw, score, stream
from tools.verify_nova import target

FAMILIES = {**PANELS, "major_pairs": 16, "parity4": 16, "heavy": 16}
PAIRS = (
    ("twin50", "continue20"),
    ("grown50", "moments20"),
    ("grown50", "continue20"),
    ("scratch50", "continue20"),
    ("grown50", "scratch50"),
    ("moments20", "continue20"),
    ("grown50", "compact"),
    ("grown50", "symbolic"),
    ("grown50", "grown50_random"),
    ("grown50", "grown50_raw"),
    ("grown50", "grown50_hard"),
    ("grown50", "grown50_direct"),
)


@torch.no_grad()
def neural(m, x, y, q):
    dev = next(m.parameters()).device
    a, b, c = [
        torch.as_tensor(z, dtype=torch.float32, device=dev)[None] for z in (x, y, q)
    ]
    return m.predict(a, b, c, m(a, b))[0].cpu().numpy()


def execute(p, q):
    return np.array(
        [p.values[sum(int(row[j]) << i for i, j in enumerate(p.wires))] for row in q]
    )


def trial(models, seed, kind, d, block):
    rng = np.random.default_rng(seed)
    ids = rng.choice(d, 6, replace=False)
    used = set()
    x = draw(rng, d, 48, used, ids[:2] if kind == "confounded" else None)
    rate = {"heavy": 0.30, "noise": 0.15}.get(kind, 0.0)
    if block:
        rate = (0, 0.05, 0.15, 0.25, 0.30)[(block - 1) % 5]

    def label(z, gen):
        return signal(z, kind, ids) ^ (gen.random(len(z)) < rate)

    y = label(x, rng)
    plans = {}
    receipts = {}
    for name, m in models.items():
        teacher = np.random.default_rng(seed + 50000000)

        def ask(row, teacher=teacher):
            used.add(tuple(row))
            return int(label(row[None], teacher)[0])

        raw, trace = Explorer(m).research(x, y, ask, 12, seed=seed)
        require(len(trace["purchases"]) == 12, "budget")
        candidate, _, cost = repair(m, x, y, raw, trace)
        plans[name] = (Program.restore(trace["original"]), raw, candidate)
        receipts[name] = {
            "purchases": trace["purchases"],
            "witnesses": trace["witnesses"],
            "repair": cost,
        }
    audit = draw(rng, d, 12, used)
    check = label(audit, rng)
    # Passive matched policy sees random rows. It never receives test labels.
    extra = draw(rng, d, 24, used)
    replies = label(extra, rng)
    q = draw(rng, d, 64, used)
    t = np.array([target(row, kind, ids) for row in q])
    require(np.array_equal(signal(q, kind, ids), t), "judge disagreement")
    pred = baselines(x, y, q)
    permutation = rng.permutation(y)
    for name, (old, hard, new) in plans.items():
        m = models[name]
        chosen, decision = evolve(old, new, audit, check)
        cold = Program.restore(json.loads(json.dumps(chosen.export())))
        pred[name] = cold.run(q)
        require(np.array_equal(execute(cold, q), pred[name]), "cold replay")
        pred[name + "_raw"] = old.run(q)
        pred[name + "_hard"] = hard.run(q)
        pred[name + "_repaired"] = new.run(q)
        pred[name + "_random"] = induce(
            np.vstack([x, extra]), np.r_[y, replies], m
        ).run(q)
        pred[name + "_shuffled"] = induce(x, permutation, m).run(q)
        if m is not None:
            pred[name + "_direct"] = neural(m, x, y, q)
        receipts[name].update(decision=decision, chosen=cold.export())
    scores = {k: score(t, p) for k, p in pred.items()}
    record = {
        "seed": seed,
        "kind": kind,
        "ids": ids.tolist(),
        "rate": rate,
        "support": [x.tolist(), y.tolist()],
        "audit": [audit.tolist(), check.tolist()],
        "extra": [extra.tolist(), replies.tolist()],
        "q": q.tolist(),
        "truth": t.tolist(),
        "receipts": receipts,
        "scores": scores,
    }
    return scores, record


def memory(m, seed):
    a = stream(seed, m)
    result = {}
    for name in ("slots1", "slots4"):
        early = [
            (r["pred"][name] >= 0.5) == r["y"]
            for r in a["rows"]
            if r["phase"] >= 3 and r["i"] < 20
        ]
        result[name] = [sum(early), len(early)]
    return result


@torch.no_grad()
def panel(root, plan, seed, device, block=0):
    base = root / f"seed-{seed}"
    models = {k: frozen(base / k, device) for k in ARMS}
    old = {k: digest(m) for k, m in models.items()}
    models["symbolic"] = None
    per = 1 if plan["smoke"] else (8 if not block else 2)
    out = base / ("primary" if not block else f"followup-{block:04d}")
    out.mkdir(parents=True, exist_ok=True)
    by_family = {}
    allrows = []
    outcomes = {k: {} for k in ARMS}
    t0 = time.monotonic()
    # Cross training seeds with identical test draws. Follow-ups use independent draws.
    for j, (kind, width) in enumerate(FAMILIES.items()):
        path = out / (kind + ".json.gz")
        d = width if not block else (16, 32, 48, 64)[((block - 1) // 5 + j) % 4]
        if not path.exists():
            temp = path.with_suffix(".writing")
            with gzip.open(temp, "wt", encoding="utf8") as f:
                for i in range(per):
                    sid = 680000000 + block * 10000 + 100 * j + i
                    _, r = trial(models, sid, kind, d, block)
                    f.write(
                        json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n"
                    )
            temp.replace(path)
        rows = []
        with gzip.open(path, "rt", encoding="utf8") as f:
            for line in f:
                r = json.loads(line)
                ids = set(map(tuple, r["support"][0]))
                for item in r["receipts"].values():
                    ids.update(tuple(a) for a, _ in item["purchases"])
                for key in ("audit", "extra"):
                    paid = set(map(tuple, r[key][0]))
                    require(not paid & ids, "audit contamination")
                    ids.update(paid)
                require(
                    not ids.intersection(map(tuple, r["q"]))
                    and len(set(map(tuple, r["q"]))) == 64,
                    "query contamination",
                )
                t = np.asarray([target(row, kind, r["ids"]) for row in r["q"]])
                require(t.tolist() == r["truth"], "judge")
                for k, receipt in r["receipts"].items():
                    cold = Program.restore(receipt["chosen"])
                    actual = score(t, execute(cold, r["q"]))
                    require(actual == r["scores"][k], "program receipt")
                    if k in outcomes:
                        outcomes[k][str(r["seed"])] = bool(actual["exact"])
                rows.append(r["scores"])
        require(len(rows) == per, "short panel")
        by_family[kind] = metrics(rows)
        allrows.extend(rows)
        if not block:
            print(
                seed,
                kind,
                "tasks",
                len(rows),
                "grown",
                by_family[kind]["grown50"]["pct"],
                flush=True,
            )
    result = {
        "block": block,
        "panels": by_family,
        "scores": metrics(allrows),
        "tasks": len(allrows),
        "elapsed": time.monotonic() - t0,
        "comparisons": {a + " vs " + b: compare(allrows, a, b) for a, b in PAIRS},
        "outcomes": outcomes,
    }
    if not block:
        result["memory"] = {}
        result["composition"] = {}
        for name, m in models.items():
            count = 1 if plan["smoke"] else 4
            result["memory"][name] = [memory(m, 690000 + i) for i in range(count)]
            result["composition"][name] = [
                composition(692000 + i, m) for i in range(count)
            ]
    require(old == {k: digest(models[k]) for k in ARMS}, "mutated weights")
    save(out / "results.json", result)
    return result
