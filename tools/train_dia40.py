"""Fit DIA-40 only on the two frozen corrected DIA-39 cohorts."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from time import process_time

import numpy as np

from experiments import dia38, dia39
from experiments.dia03.loom import digest
from experiments.dia40_rank import options, FEATURES
from tools.audit_dia36 import check


def calibration(root):
    registration = json.loads(
        (
            Path(__file__).resolve().parents[1] / "Experiment Result/BALAH/DIA39.json"
        ).read_bytes()
    )
    groups = []
    counts = Counter()
    hashes = {}
    for cohort in ("study", "repeat"):
        folder = root / cohort
        rows = [
            json.loads((folder / f"history-{s}.json").read_bytes())
            for p in dia39.PANELS
            for s in dia39.seeds(p, cohort)
        ]
        hashes[cohort] = digest(rows)
        check(
            hashes[cohort] == registration["cohorts"][cohort]["history_digest"],
            "unregistered history",
        )
        for r in rows:
            mask = int(r["mask"], 16)
            target = dia38.scalar(r["target"])
            fits = {}
            for condition in dia39.CONDITIONS:
                c = r["cases"][condition]
                labels = int(c["labels"], 16)
                h = c["history"]
                if labels not in fits:
                    fits[labels] = dia38.fit(mask, labels)[2]
                    counts["prefix_searches"] += 1
                kept = [
                    n
                    for n in fits[labels]
                    if sum(n[2] >> x & 1 != y for x, y in h) <= 1
                ]
                check(len(kept) == c["survivors"], "calibration drift")
                v = c["outcomes"]["guard"]
                for b, wt in (("good", 0.75), ("bad", 0.25)):
                    exprs, x = options(
                        mask,
                        labels,
                        h,
                        kept,
                        c["incumbent"],
                        v[b]["program"],
                        v["x"],
                        v["truth"] ^ int(b == "bad"),
                    )
                    tables = [dia38.scalar(e) for e in exprs]
                    if target not in tables:
                        counts["absent"] += 1
                    elif len(tables) == 1:
                        counts["trivial"] += 1
                    else:
                        groups.append((x, tables.index(target), wt))
                        counts["included"] += 1
                        counts["candidates"] += len(tables)
    return groups, counts, hashes


def fit(groups, shuffle=False):
    """Unit ridge penalty. Group means give the exact Hessian correction."""
    rng = random.Random(40)
    x = np.concatenate([g[0] for g in groups])
    lens = np.array([len(g[0]) for g in groups])
    start = np.cumsum(lens) - lens
    index = start + np.array(
        [rng.randrange(len(m)) if shuffle else y for m, y, _ in groups]
    )
    wt = np.array([wt for _, _, wt in groups])
    target = x[index]
    identity = np.eye(x.shape[1])

    def derivatives(w):
        scores = x @ w
        maxima = np.maximum.reduceat(scores, start)
        z = np.exp(scores - np.repeat(maxima, lens))
        sums = np.add.reduceat(z, start)
        probs = z / np.repeat(sums, lens)
        avg = np.add.reduceat(probs[:, None] * x, start, axis=0)
        loss = wt @ (np.log(sums) + maxima - scores[index]) + 0.5 * (w @ w)
        grad = wt @ (avg - target) + w
        hess = (
            x.T @ ((np.repeat(wt, lens) * probs)[:, None] * x)
            - avg.T @ (wt[:, None] * avg)
            + identity
        )
        return loss, grad, hess

    w = np.zeros(x.shape[1])
    baseline = float(derivatives(w)[0])
    for i in range(50):
        loss, grad, hess = derivatives(w)
        norm = float(abs(grad).max())
        if norm < 1e-6:
            return dict(
                coefficients=w.tolist(),
                initial_loss=baseline,
                final_loss=float(loss),
                gradient_max=norm,
                updates=i,
            )
        step = np.linalg.solve(hess, grad)
        alpha = 1.0
        while derivatives(w - alpha * step)[0] > loss - 0.0001 * alpha * (step @ grad):
            alpha /= 2
            if alpha < 1e-10:
                raise ValueError("line search failed")
        w -= alpha * step
    raise ValueError("fit did not converge")


def train(root):
    groups, counts, hashes = calibration(root)
    return dict(
        archive=hashes,
        counts=dict(counts),
        features=list(FEATURES),
        learned=fit(groups),
        shuffled=fit(groups, True),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    start = process_time()
    result = train(args.archive)
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(result["counts"], "process seconds", process_time() - start)
