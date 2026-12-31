"""Descriptive reweighting of the DIA-40 held-out predictions, without refitting."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.dia03.loom import digest
from tools.audit_dia36 import check


def load(folder):
    def read(name):
        return json.loads((folder / name).read_bytes())

    report = read("report.json")
    rows = [read(f"history-{s}.json") for s in read("plan.json")["spec"]["seeds"]]
    check(digest(rows) == report["history_digest"], "history mismatch")
    check(report["cohort"] == folder.name, "cohort mismatch")
    return rows, report


def break_even(clean, noisy):
    """Interior crossing with monotone gain. No extrapolation outside [0,1]."""
    if clean < 0 < noisy:
        return float(-clean / (noisy - clean))
    return None


def reweight(root):
    groups = [load(root / cohort) for cohort in ("study", "repeat")]
    check(len({r["calibration"] for _, r in groups}) == 1, "different weights")
    check(
        len({row["target"] for rows, _ in groups for row in rows})
        == sum(len(rows) for rows, _ in groups),
        "overlap",
    )
    results = {}
    for reg, p in (("independent", 0.25), ("reliable", 0.0)):
        rng = np.random.default_rng(40)
        resampled = []
        values = []
        for rows, report in groups:
            delta = []
            for row in rows:

                def effect(t):
                    case = row["cases"][t]

                    def gain(b):
                        scores = case[b]["scores"]
                        return scores["learned"]["exact"] - scores["guard"]["exact"]

                    return (1 - p) * gain("good") + p * gain("bad")

                delta.append((effect("clean"), (effect("late") + effect("mixed")) / 2))
            delta = np.asarray(delta)
            n = len(delta)
            means = delta.mean(axis=0)
            if reg == "independent":
                check(
                    abs(
                        100 * (means[0] + 2 * means[1]) / 3
                        - report["paired"]["guard"]["delta_pp"]
                    )
                    < 1e-10,
                    "weight drift",
                )
            values.append(delta)
            resampled.append(delta[rng.integers(n, size=(10000, n))].mean(axis=1))
        clean, noisy = np.concatenate(values).mean(axis=0)
        a, b = np.mean(resampled, axis=0).T
        # Mixtures have equal shares of late and mixed among noisy prefixes.
        table = []
        for f in (0, 0.10, 0.20, 0.25, 0.50, 2 / 3, 1.0):
            ci = np.percentile(100 * ((1 - f) * a + f * b), [2.5, 97.5])
            table.append(
                dict(
                    noisy_fraction=f,
                    gain_pp=float(100 * ((1 - f) * clean + f * noisy)),
                    ci95_pp=ci.tolist(),
                )
            )
        results[reg] = dict(crossing=break_even(clean, noisy), mixtures=table)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(reweight(parser.parse_args().root), indent=2))
