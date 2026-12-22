"""Measure policy headroom on saved worlds. Simulate correlated state failures separately."""

import json, sys, zipfile
from pathlib import Path
import numpy as np


def analyze(path):
    rows = []
    with zipfile.ZipFile(path) as z:
        identity = json.loads(z.read("identity.json"))
        assert (
            identity["source"] == "60e1e673fa09b3fa4e7608d65de3dcfdfc23193f"
            and not identity["smoke"]
        )
        for b in ("Mcore", "Mscale", "Mwide"):
            for seed in (7, 19, 41):
                cases = json.loads(z.read(f"{b}-{b}_joint-{seed}/cases.json"))
                for subset, cs in [
                    ("all", cases),
                    ("visible", [c for c in cases if not c["erase"]]),
                    ("hidden", [c for c in cases if c["erase"]]),
                ]:
                    arr = []
                    for c in cs:
                        a = c["target"] == c["no_purchase"]
                        d = c["target"] == c["forced_observation"]
                        assert c["score"] == (d if c["paid"] else a)
                        assert not c["erase"] or c["reversible"]
                        arr.append(
                            [
                                a,
                                d,
                                c["score"],
                                a or d,
                                c["utility"],
                                max(a, d - c["cost"]),
                                c["paid"],
                            ]
                        )
                    rows.append(
                        dict(
                            block=b,
                            seed=seed,
                            subset=subset,
                            n=len(cs),
                            **dict(
                                zip(
                                    [
                                        "no",
                                        "forced",
                                        "actual",
                                        "oracle",
                                        "utility",
                                        "oracle_utility",
                                        "paid",
                                    ],
                                    np.mean(arr, axis=0).tolist(),
                                )
                            ),
                        )
                    )
    return rows


def refresh():
    # Binary identity transition with irreversible absorbing corruption.
    # Each step mixes a shared Bernoulli shock with independent shocks.
    results = []
    for p in (0.001, 0.005, 0.02):
        for shared in (0.0, 0.5, 1.0):
            for length in (16, 64, 256, 512):
                q = 3 * p * p - 2 * p**3
                single = (1 - p) ** length
                synced = (1 - shared * p - (1 - shared) * q) ** length
                both = (shared * (1 - p) + (1 - shared) * (1 - p) ** 2) ** length
                three = (shared * (1 - p) + (1 - shared) * (1 - p) ** 3) ** length
                end = 3 * both - 2 * three
                assert synced + 1e-12 >= single and synced + 1e-12 >= end
                if shared == 1:
                    assert abs(end - single) < 1e-12
                results.append(
                    dict(
                        p=p,
                        shared=shared,
                        length=length,
                        single=single,
                        refresh=synced,
                        terminal_vote=end,
                    )
                )
    return results


if __name__ == "__main__":
    rows = analyze(sys.argv[1])
    for b in ("Mcore", "Mscale", "Mwide"):
        for s in ("all", "visible", "hidden"):
            print(
                b,
                s,
                *[
                    round(
                        np.mean(
                            [r[k] for r in rows if r["block"] == b and r["subset"] == s]
                        ),
                        4,
                    )
                    for k in ("actual", "oracle", "utility", "oracle_utility")
                ],
            )
    Path(sys.argv[2]).write_text(
        json.dumps(dict(saved=rows, analytic=refresh()), indent=2) + "\n"
    )
