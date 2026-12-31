"""DIA-71E. Test an evidence-dependent expansion on unfamiliar functions."""

import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter_ns
import numpy as np
import torch

from experiments.nova.model import Nova
from experiments.nova.routes import (
    augment,
    extend,
    mixed,
    shortlist,
    exhaustive,
    retrieve,
    fast_posterior,
    rank,
    Packed,
)
from tools.study_scout import (
    judge,
    table,
    public,
    world,
    SEEDS,
    restore,
    digest,
    check,
    save,
    stage2,
)
from tools.audit_scout import values, interval, reference, score


def cases():
    for sid in range(831000000, 831000160):
        x, q, ids, _, t, labels = world(sid)
        for i in (0, 1):
            yield dict(
                sid=2 * sid + i,
                kind="novel",
                noise=[0, 0.15][i],
                x=x.tolist(),
                y=labels[i].tolist(),
                q=q.tolist(),
                t=t.tolist(),
                support=sorted(map(int, ids[:4])),
            )


def evaluate(a, b, c, policy, model, seed):
    start = perf_counter_ns()
    order = None
    x, y = a[0].numpy(), b[0].long().numpy()
    if policy == "dense":
        groups = exhaustive()
    else:
        if model:
            order = np.argsort(-model(x, y), kind="stable")
        else:
            order = rank("random" if policy == "random" else "energy", a, b, seed=seed)
        if policy in ("adaptive", "fixedadaptive"):
            groups = extend(x, y, order)
        elif policy in ("pair", "energy", "cover"):
            groups = shortlist(order)
        else:
            groups = mixed(order)
        hits, _ = retrieve(x, y)
        groups = augment(groups, hits)
    z = fast_posterior(x, y, groups)
    p = Nova.predict(a, b, c, z)[0]
    return z[0], p, perf_counter_ns() - start, order, groups, {}


@torch.no_grad()
def run(root):
    out = root / "transfer"
    out.mkdir()
    nets = {
        f"{arm}-{s}": restore(root / "models" / f"{arm}-{s}")
        for arm in ("pair", "cover")
        for s in SEEDS
    }
    before = {k: digest(m) for k, m in nets.items()}
    entries = {k: (None, 0) for k in ("dense", "fixedadaptive", "energy", "fixedmixed")}
    for s in SEEDS:
        for k in ("pair", "cover", "adaptive", "mixed", "random"):
            m = (
                None
                if k == "random"
                else Packed(nets[f"{'cover' if k == 'cover' else 'pair'}-{s}"])
            )
            entries[f"{k}-{s}"] = m, s
    rng = np.random.default_rng(712)
    rows = []
    with gzip.open(out / "rows.jsonl.gz", "wt") as f:
        for row in cases():
            args = public(row)
            row["models"] = {
                k: judge(row, evaluate(*args, k.split("-")[0], *entries[k]))
                for k in rng.permutation(list(entries))
            }
            f.write(json.dumps(row, allow_nan=False) + "\n")
            rows.append(row)
    check(before == {k: digest(m) for k, m in nets.items()}, "mutation")
    save(out / "stage.json", dict(hashes=before, stage2=stage2(rows, out)))


def audit(root):
    out = root / "transfer"
    rows = []
    failure = {
        k: dict(too_few=0, missed_extension=0, missed_readout=0, recovered=0)
        for k in ("clean", "noisy")
    }
    with gzip.open(out / "rows.jsonl.gz", "rt") as f:
        for line, expected in zip(f, cases(), strict=True):
            row = json.loads(line)
            check(all(row[k] == v for k, v in expected.items()), "world")
            x, y, q, t = [np.asarray(row[k]) for k in ("x", "y", "q", "t")]
            hits, _ = reference(x, y)
            for name, v in row["models"].items():
                check(
                    score(t, np.asarray(v["p"], dtype=np.float32)) == v["score"],
                    "score",
                )
                if name == "dense":
                    continue
                order = np.array(v["order"])
                groups = (
                    shortlist(order)
                    if name.split("-")[0] in ("pair", "cover", "energy")
                    else extend(x, y, order)
                    if "adaptive" in name
                    else mixed(order)
                )
                groups = augment(groups, np.array(hits, dtype=np.int64))
                check(
                    [g.tolist() for g in groups[2:]] == v["higher"]
                    and sum(map(len, groups)) == v["count"] <= 382,
                    "route",
                )
                check((row["support"] in v["higher"][1]) == v["hit"], "visit")
                if name.startswith("adaptive"):
                    check(
                        v["order"]
                        == row["models"][name.replace("adaptive", "pair")]["order"],
                        "rank",
                    )
                    counts = failure["noisy" if row["noise"] else "clean"]
                    present = len(set(order[:8]) & set(row["support"]))
                    if v["hit"]:
                        counts["recovered" if v["support"] else "missed_readout"] += 1
                    else:
                        counts["too_few" if present < 3 else "missed_extension"] += 1
            rows.append(row)
    all_scores = table(rows)
    paired = {}
    for k in all_scores:
        paired[k] = {
            key: interval(
                (values(rows, "adaptive", key) - values(rows, k, key))
                .reshape(-1, 2)
                .mean(1)
            )
            for key in ("acc", "support", "hit")
        }
    return dict(
        n=160,
        failure=failure,
        all=all_scores,
        paired=paired,
        clean=table(rows[::2]),
        noisy=table(rows[1::2]),
        **json.loads((out / "stage.json").read_text()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.root)
    result = audit(args.root)
    save(args.root / "transfer/summary.json", result)
    print(result["all"], result["paired"])
