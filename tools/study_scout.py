"""Fresh, paired direct-prediction panels for DIA-71."""

import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from experiments.nova.model import Nova
from experiments.nova.scout import Scout
from experiments.nova.routes import low
from experiments.nova.routes import (
    rank,
    shortlist,
    exhaustive,
    evaluate,
    augment,
    retrieve,
)
from experiments.nova.routes import fast_posterior, open_slot, mixed, Packed
from tools.prism_transfer import world, bayes
from tools.study_prism import models as previous
from tools.study_prism import (
    KINDS,
    inputs,
    truth,
    wires,
    draw,
    score,
    digest,
    save,
    check,
)
from tools.train_scout import construct, restore, SEEDS, STEPS, BATCH, Bridge, read


def worlds(start, per):
    for j, kind in enumerate((*KINDS, "novel", "novel")):
        for noise in (0, 0.15):
            for i in range(per):
                sid = start + 10000 * j + 1000 * int(noise > 0) + i
                if kind == "novel":
                    x, q, ids, _, t, ys = world(sid)
                    y = ys[int(noise > 0)]
                    support = ids[:4]
                else:
                    g, used, ids, x, y, _ = inputs(sid, kind, noise)
                    q = draw(g, 16, 64, used)
                    t = truth(q, kind, ids)
                    support = ids[:4] if kind == "fork" else wires(kind, ids)
                yield dict(
                    sid=sid,
                    kind=kind,
                    noise=noise,
                    x=x.tolist(),
                    y=y.tolist(),
                    q=q.tolist(),
                    t=t.tolist(),
                    support=sorted(map(int, support)),
                )


def load_models(root):
    ms = {}
    for s in SEEDS:
        records = []
        for arm in ("pair", "cover"):
            key = f"{arm}-{s}"
            path = root / "models" / key
            m = restore(path)
            check(digest(m) == read(path / "verified.json")["digest"], "unverified")
            ms[key] = m
            rec = read(path / "fit.json")
            records.append((rec["tag"]["initial"], rec["stream"]))
        check(records[0] == records[1], "unmatched")
        ms[f"birth-{s}"] = construct(s).double().eval()
        ms[f"random-{s}"] = None
    ms.update(marginal=None, max=None, dense=None, original=bayes)
    return ms


def public(r):
    return [torch.tensor(r[k], dtype=torch.float32)[None] for k in ("x", "y", "q")]


def run_one(name, m, a, b, c, phase):
    policy, _, suffix = name.partition("-")
    order = groups = None
    stats = {}
    start = perf_counter_ns()
    if policy in ("original", "mirror4", "static4", "w4", "moments20", "grown50"):
        z = m(a, b)
        p = Nova.predict(a, b, c, z)[0]
    else:
        if policy == "dense":
            groups = exhaustive()
        else:
            if policy == "alone":
                order = None
            elif isinstance(m, Packed):
                order = np.argsort(-m(a[0].numpy(), b[0].numpy()), kind="stable")
            else:
                order = rank(policy, a, b, m, int(suffix or 0))
            if policy == "alone":
                groups = low() + [np.empty((0, k), dtype=np.intp) for k in (3, 4)]
            elif phase == "open":
                groups = open_slot(order)
            elif phase == "mixed" or policy == "mixed":
                groups = mixed(order)
            else:
                groups = shortlist(order)
            if phase != "dev" and policy != "plain":
                hits, matches = retrieve(a[0].numpy(), b[0].numpy())
                stats = dict(matches=matches, partial=len(hits))
                groups = augment(groups, hits)
        if phase in ("dev", "index"):
            z, p = evaluate(a, b, c, groups)
        else:
            z = fast_posterior(a[0].numpy(), b[0].long().numpy(), groups)
            p = Nova.predict(a, b, c, z)[0]
    elapsed = perf_counter_ns() - start
    return z[0], p, elapsed, order, groups, stats


def judge(row, result):
    z, p, ns, order, groups, stats = result
    true = row["support"]
    data = dict(
        ns=ns,
        z=z.tolist(),
        p=p.tolist(),
        score=score(np.asarray(row["t"]), p.numpy()),
        support=sorted(z.topk(len(true)).indices.tolist()) == true,
    )
    if groups is not None:
        data["count"] = sum(map(len, groups))
        if order is not None:
            data["order"] = order.tolist()
            data["covered"] = set(true) <= set(order[:8])
        if data["count"] < 2516:
            data["higher"] = [g.tolist() for g in groups[2:]]
        if len(true) <= 4:
            data["hit"] = bool((groups[len(true) - 1] == true).all(1).any())
    return {**data, **stats}


def table(rows):
    out = {}
    for arm in sorted({k.split("-")[0] for k in rows[0]["models"]}):
        items = [
            v
            for row in rows
            for k, v in row["models"].items()
            if k.split("-")[0] == arm
        ]
        data = {
            "acc": 100 * np.mean([v["score"]["correct"] / 64 for v in items]),
            "support": 100 * np.mean([v["support"] for v in items]),
            "brier": np.mean([v["score"]["squared"] / 64 for v in items]),
            "perfect": 100 * np.mean([v["score"]["exact"] for v in items]),
            "ms": np.median([v["ns"] / 1e6 for v in items]),
        }
        for field in ("count", "covered", "hit", "partial", "matches"):
            values = [v[field] for v in items if field in v]
            if values:
                data[field] = (100 if field in ("covered", "hit") else 1) * np.mean(
                    values
                )
        out[arm] = {k: round(float(v), 5) for k, v in data.items()}
    return out


def stage2(rows, folder):
    reports = []
    for arm in ("pair", "cover"):
        for seed in SEEDS:
            name = f"{arm}-{seed}"
            reports.append(
                dict(
                    model_id=name,
                    device="cpu",
                    case_outcomes={
                        str(r["sid"]): bool(r["models"][name]["score"]["exact"])
                        for r in rows
                    },
                    training_metadata=dict(
                        seed=seed,
                        n_seeds=1,
                        effective_batch_size=BATCH,
                        attempted_updates=STEPS,
                        successful_updates=STEPS,
                    ),
                )
            )
    path = folder / "stage2"
    path.mkdir()
    stage = Bridge.run_v4_stage2_campaign(reports, out_dir=path)
    save(path / "stage2.json", stage)
    check(not stage["has_adapter_error"], "stage2")
    return {k: stage[k] for k in ("counts", "coverage_summary", "warnings")}


@torch.no_grad()
def panel(root, phase):
    folder = root / phase
    folder.mkdir()
    start, per = {
        "dev": (810000000, 6),
        "index": (810000000, 6),
        "open": (810000000, 6),
        "mixed": (810000000, 6),
        "test1": (821000000, 9),
        "test2": (823000000, 9),
    }[phase]
    ms = load_models(root)
    if phase.startswith("test"):
        ms.update(energy=None, alone=None)
        for s in SEEDS:
            for policy in ("mixed", "plain"):
                ms[f"{policy}-{s}"] = ms[f"pair-{s}"]
        ms.update(
            previous(
                root.parent / "Nova70-20261231",
                ("mirror4", "static4", "w4"),
                ("moments20", "grown50"),
            )
        )

    def hashes():
        return {k: digest(m) for k, m in ms.items() if isinstance(m, torch.nn.Module)}

    pre = hashes()
    fast = {
        k: Packed(m)
        if (phase == "mixed" or phase.startswith("test")) and isinstance(m, Scout)
        else m
        for k, m in ms.items()
    }
    rows = []
    rng = np.random.default_rng(71)
    with gzip.open(folder / "rows.jsonl.gz", "wt", encoding="utf8") as f:
        for row in worlds(start, per):
            args = public(row)
            row["models"] = {}
            for name in rng.permutation(list(ms)):
                result = run_one(name, fast[name], *args, phase)
                if isinstance(fast[name], Packed):
                    expected = ms[name](*args[:2])[0].numpy()
                    actual = fast[name](args[0][0].numpy(), args[1][0].numpy())
                    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)
                    check(
                        np.array_equal(result[3], np.argsort(-expected, kind="stable")),
                        "routing parity",
                    )
                row["models"][str(name)] = judge(row, result)
            f.write(json.dumps(row, allow_nan=False) + "\n")
            rows.append(row)
    check(pre == hashes(), "mutation")
    summary = dict(
        hashes=pre,
        n=len(rows),
        all=table(rows),
        family={
            k: table([r for r in rows if r["kind"] == k]) for k in (*KINDS, "novel")
        },
        stage2=stage2(rows, folder),
    )
    save(folder / "summary.json", summary)
    for k, v in summary["all"].items():
        print(k, v)
    print(summary["stage2"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("phase")
    args = p.parse_args()
    torch.set_num_threads(1)
    panel(args.root, args.phase)
