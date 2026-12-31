"""Matched batched timing with membership and prediction replay."""

import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter_ns
import numpy as np
import torch

from experiments.nova.scout_batch import predict_batch
from experiments.nova.routes import symbols
from tools.train_scout import SEEDS, restore, save, check
from tools.audit_prism import interval


def benchmark(root):
    models = {f"pair-{s}": restore(root / "models" / f"pair-{s}") for s in SEEDS}
    models["dense"] = None
    rows = []
    for phase in ("test1", "test2"):
        with gzip.open(root / phase / "rows.jsonl.gz", "rt") as f:
            rows.extend(map(json.loads, f))
    args = [
        torch.tensor([r[k] for r in rows], dtype=torch.float32) for k in ("x", "y", "q")
    ]
    for m in models.values():
        predict_batch(*(v[:16] for v in args), m)
    rng = np.random.default_rng(712)
    times = {key: [] for key in models}
    error = 0.0
    for i in range(0, len(rows), 16):
        data = [v[i : i + 16] for v in args]
        for name in rng.permutation(list(models)):
            elapsed = []
            for _ in range(3):
                now = perf_counter_ns()
                p, keys = predict_batch(*data, models[name])
                elapsed.append((perf_counter_ns() - now) / 16e6)
            times[name].append(float(np.median(elapsed)))
            for j, r in enumerate(rows[i : i + 16]):
                old = r["models"][name]
                delta = np.max(np.abs(np.array(old["p"]) - p[j].numpy()))
                error = max(error, float(delta))
                check(
                    delta < 1e-5
                    and np.array_equal(np.array(old["p"]) >= 0.5, p[j].numpy() >= 0.5),
                    "batch answer mismatch",
                )
                if keys is not None:
                    expected = set(symbols()) | {
                        sum(1 << k for k in g) for group in old["higher"] for g in group
                    }
                    check(
                        set(keys[j]) - {0} == expected
                        and np.count_nonzero(keys[j]) == len(expected),
                        "batch group mismatch",
                    )
    dense = np.array(times["dense"])
    sparse = np.mean([v for k, v in times.items() if k != "dense"], axis=0)
    results = dict(
        batch=16,
        n=len(rows),
        max_error=error,
        times_ms=times,
        median_dense_ms=float(np.median(dense)),
        median_pair_ms=float(np.median(sparse)),
        paired_saving_ms=interval(dense - sparse),
    )
    save(root / "benchmark.json", results)
    print({k: v for k, v in results.items() if k != "times_ms"})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    torch.set_num_threads(1)
    benchmark(p.parse_args().root)
