"""Independent reconstruction of DIA-71 partial probes and paired world scores."""

import argparse
from collections import Counter
from itertools import combinations
import gzip
import json
from pathlib import Path
import numpy as np
import torch

from tools.study_scout import (
    worlds,
    table,
    read,
    save,
    check,
    score,
    SEEDS,
    load_models,
)
from tools.audit_prism import interval
from experiments.nova.routes import slices, posterior, low


def reference(x, y):
    counts = Counter()
    for rows in slices(len(x)):

        def code(bits):
            return sum(int(bit) << i for i, bit in enumerate(bits))

        cols = [code(col) for col in x[rows].T]
        goal = code(y[rows])
        parts = {1 << i: v for i, v in enumerate(cols)}
        for i, j in combinations(range(16), 2):
            parts[(1 << i) | (1 << j)] = cols[i] ^ cols[j]
        index = {}
        for key, v in parts.items():
            bucket = min(v, 1023 - v)
            index[bucket] = max(key, index.get(bucket, 0))
        for key, v in parts.items():
            target = v ^ goal
            match = index.get(min(target, 1023 - target), 0)
            if match and not key & match and (key | match).bit_count() >= 3:
                counts[key | match] += 1
    return sorted(counts, key=lambda key: (-counts[key], key)), sum(counts.values())


def expected(order, mode):
    for k in (3, 4):
        if mode == "open":
            yield from combinations(order[: k + 1], k)
            for tail in order[k + 1 :]:
                for core in combinations(order[: k + 1], k - 1):
                    yield (*core, tail)
        elif mode != "alone":
            yield from combinations(order[:8], k)
            if mode == "mixed":
                for tail in order[8:]:
                    for core in combinations(order[:k], k - 1):
                        yield (*core, tail)


def verify(row, phase):
    x, y, q, t = [np.array(row[key]) for key in ("x", "y", "q", "t")]
    check(len(set(map(bytes, np.vstack([x, q])))) == 112, "query leakage")
    picks, matches = reference(x, y)
    true = row["support"]

    def mask(g):
        return sum(1 << j for j in g)

    for name, item in row["models"].items():
        arm = name.split("-")[0]
        z = torch.tensor(item["z"])
        p = np.asarray(item["p"], np.float32)
        check(score(t, p) == item["score"], "score")
        check(
            (sorted(z.topk(len(true)).indices.tolist()) == true) == item["support"],
            "support",
        )
        if "higher" not in item:
            continue
        mode = arm if arm in ("mixed", "alone") else phase
        order = item.get("order", [])
        if order:
            check(sorted(order) == list(range(16)), "invalid order")
            check((set(true) <= set(order[:8])) == item["covered"], "coverage")
        prior = {mask(g) for g in expected(order, mode)}
        if arm != "plain" and phase != "dev":
            check((item["matches"], item["partial"]) == (matches, len(picks)), "index")
            prior.update([g for g in picks if g not in prior][:64])
        seen = {mask(g) for part in item["higher"] for g in part}
        check(
            seen == prior
            and len(seen) == sum(map(len, item["higher"])) == item["count"] - 136,
            "group budget",
        )
        if len(true) <= 4:
            check((mask(true) in seen) == item["hit"], "hit")
        if name == "pair-7001":
            groups = low() + [
                np.array(g, dtype=int).reshape(-1, k)
                for k, g in enumerate(item["higher"], 3)
            ]
            check(
                torch.equal(posterior(x.astype(np.float32), y, groups)[0], z),
                "verifier",
            )
            weights = 1 / (1 + np.exp(-np.array(item["z"])))
            sim = -5 * ((q[:, None] != x) @ weights)
            vote = np.exp(sim - sim.max(1, keepdims=True))
            check(np.max(abs(vote @ y / vote.sum(1) - p)) < 1e-5, "readout")
    return np.max(
        abs(np.array(row["models"]["dense"]["p"]) - row["models"]["original"]["p"])
    )


def values(rows, arm, key):
    def measure(v):
        if key == "acc":
            return v["score"]["correct"] / 64
        return v[key]

    return np.array(
        [
            100
            * np.mean(
                [measure(v) for k, v in row["models"].items() if k.split("-")[0] == arm]
            )
            for row in rows
            if key != "hit" or len(row["support"]) <= 4
        ]
    )


def compare(rows):
    results = {}
    for arm in table(rows):
        results[arm] = {}
        for key in ("acc", "hit", "support"):
            if (
                key == "hit"
                and key
                not in rows[0]["models"][
                    next(k for k in rows[0]["models"] if k.split("-")[0] == arm)
                ]
            ):
                continue
            results[arm][key] = interval(
                values(rows, "pair", key) - values(rows, arm, key)
            )
    return results


def panel(root, phase, start, per):
    folder = root / phase
    summary = read(folder / "summary.json")
    rows = []
    delta = 0.0
    with gzip.open(folder / "rows.jsonl.gz", "rt", encoding="utf8") as f:
        for line, world in zip(f, worlds(start, per), strict=True):
            r = json.loads(line)
            check(all(r[k] == v for k, v in world.items()), "world mismatch")
            delta = max(delta, verify(r, phase))
            rows.append(r)
    check(table(rows) == summary["all"], "totals")
    summary["max_probability_delta_dense"] = float(delta)
    print(phase, len(rows), delta, flush=True)
    return summary, rows


def audit(root, dest):
    load_models(root)
    results = {
        "scientifically_complete": False,
        "fits": {
            p.parent.name: read(p) for p in sorted((root / "models").glob("*/fit.json"))
        },
    }
    check(len(results["fits"]) == 6, "fit count")
    failed = root / "fits/cover-7013/stage1/GAUNTLET_GPU_SCORECARD.json"
    if failed.exists():
        results["first_stage1"] = read(failed)["counts"]
    for phase in ("dev", "index", "open", "mixed"):
        results[phase], _ = panel(root, phase, 810000000, 6)
    combined = []
    for i in (1, 2):
        phase = f"test{i}"
        summary, rows = panel(root, phase, 819000000 + 2000000 * i, 9)
        check(
            summary["hashes"] == results["test1"]["hashes"] if i == 2 else True,
            "new weights",
        )
        results[phase] = summary
        combined.extend(rows)
    rows = combined
    seeds = {
        str(s): table(
            [
                {
                    "models": {
                        k: v for k, v in r["models"].items() if k.endswith(f"-{s}")
                    }
                }
                for r in rows
            ]
        )
        for s in SEEDS
    }
    results["test"] = dict(
        n=len(rows),
        all=table(rows),
        seeds=seeds,
        family={
            k: table([r for r in rows if r["kind"] == k])
            for k in sorted({r["kind"] for r in rows})
        },
        noise={str(n): table([r for r in rows if r["noise"] == n]) for n in (0, 0.15)},
        paired=compare(rows),
        nonparity=compare([r for r in rows if not r["kind"].startswith("parity")]),
        novel=compare([r for r in rows if r["kind"] == "novel"]),
    )
    cases = [v for r in rows for k, v in r["models"].items() if k.startswith("pair-")]
    results["test"]["limits"] = {
        k: [min(v[k] for v in cases), max(v[k] for v in cases)]
        for k in ("count", "partial", "matches")
    }
    results["benchmark"] = read(root / "benchmark.json")
    check(
        results["benchmark"]["n"] == len(rows)
        and results["benchmark"]["max_error"] < 1e-5,
        "benchmark",
    )
    from tools.scout_transfer import audit as transfer_audit

    results["transfer"] = transfer_audit(root)
    check(
        all(
            results["test1"]["hashes"][k] == v
            for k, v in results["transfer"]["hashes"].items()
        ),
        "transfer weights",
    )
    save(dest, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--dest", type=Path, default=Path("Experiment Result/BALAH/DIA71.json")
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    audit(args.root, args.dest)
