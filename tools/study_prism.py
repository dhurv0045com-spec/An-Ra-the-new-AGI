"""Fresh paired worlds for Prism. Teacher and judge stay outside the network."""

import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter
import zipfile

import numpy as np
import torch

from experiments.nova.engine import (
    Explorer,
    Program,
    compile_rule,
    evolve,
    induce,
    repair,
)
from tools.nova_custody import load, SEEDS as OLD_SEEDS
from tools.nova_gpu import Bridge, read, digest, save
from tools.nova_receipts import wires
from tools.study_nova import draw, score
from tools.train_prism import ARMS, SECOND, MIRROR, SEEDS, BATCH, STEPS, restore, model
from experiments.nova.model import Nova
from tools.nova_contribution import Intervention
from tools.verify_nova import check, target

KINDS = ("parity", "parity4", "reuse", "cascade", "major_pairs", "fork")
DEV = (710000000,)
TEST = (721000000, 723000000)


def truth(x, kind, ids):
    if kind == "fork":
        a, b, c, d = x[:, ids[:4]].T
        return np.where(a, b ^ c, c & d)
    return np.array([target(row, kind, ids) for row in x], dtype=np.uint8)


def inputs(sid, kind, rate):
    gen = np.random.default_rng(sid)
    ids = gen.choice(16, 6, replace=False).tolist()
    used = set()

    def observe(n):
        x = draw(gen, 16, n, used)
        return x, truth(x, kind, ids) ^ (gen.random(n) < rate)

    x, y = observe(48)
    return gen, used, ids, x, y, observe


def models(root, arms=ARMS, external=("moments20",)):
    result = {}
    for arm in arms:
        for s in SEEDS:
            p = root / "fits" / f"{arm}-{s}"
            m = restore(p)
            check(
                read(p / "verified.json")["digest"] == digest(m),
                "unverified checkpoint",
            )
            result[f"{arm}-{s}"] = m
    with zipfile.ZipFile("../../NOVA_RESUME.zip") as z:
        for arm in external:
            for s in OLD_SEEDS:
                result[f"{arm}-{s}"] = load(z, s, arm)
    return result


def worlds(blocks, per):
    for block in blocks:
        for j, k in enumerate(KINDS):
            for i, rate in enumerate((0.0, 0.15)):
                for t in range(per):
                    yield block + j * 1000 + i * 100 + t, k, rate


def summarize(rows):
    out = {}
    for name in rows[0]["models"]:
        cells = [r["models"][name] for r in rows]
        data = {}
        for k in cells[0]["scores"]:
            s = [v["scores"][k] for v in cells]
            data[k] = dict(
                pct=round(100 * np.mean([a["correct"] for a in s]) / 64, 4),
                exact=sum(a["exact"] for a in s),
                brier=round(sum(a["squared"] for a in s) / len(s) / 64, 6),
            )
        if "top" in cells[0]:
            data["support"] = sum(v["top"] for v in cells)
        out[name] = data
    return out


def stage2(rows, root, arms):
    reports = []
    for arm in arms:
        for s in SEEDS:
            name = f"{arm}-{s}"
            reports.append(
                dict(
                    model_id=name,
                    device="cpu",
                    case_outcomes={
                        str(r["sid"]): bool(
                            r["models"][name]["scores"]["direct"]["exact"]
                        )
                        for r in rows
                    },
                    training_metadata=dict(
                        seed=s,
                        n_seeds=1,
                        effective_batch_size=BATCH,
                        attempted_updates=STEPS,
                        successful_updates=STEPS,
                    ),
                )
            )
    dest = root / "stage2"
    dest.mkdir(exist_ok=True)
    r = Bridge.run_v4_stage2_campaign(reports, out_dir=dest)
    save(dest / "stage2.json", r)
    check(not r["has_adapter_error"], "adapter")
    return {k: r[k] for k in ("counts", "warnings", "coverage_summary")}


def direct(ms, sid, kind, rate):
    gen, used, ids, x, y, _ = inputs(sid, kind, rate)
    q = draw(gen, 16, 64, used)
    t = truth(q, kind, ids)
    correct = ids[:4] if kind == "fork" else wires(kind, ids)
    a, b, c = [torch.as_tensor(v, dtype=torch.float32)[None] for v in (x, y, q)]
    data = {}
    for name, m in ms.items():
        start = perf_counter()
        z = m(a, b)
        p = Nova.predict(a, b, c, z)[0].numpy()
        latency = perf_counter() - start
        data[name] = dict(
            scores={"direct": score(t, p)},
            top=set(z[0].topk(len(correct)).indices.tolist()) == set(correct),
            logits=z[0].tolist(),
            p=p.tolist(),
            seconds=latency,
        )
    return dict(
        sid=sid,
        kind=kind,
        rate=rate,
        x=x.tolist(),
        y=y.tolist(),
        ids=ids,
        q=q.tolist(),
        t=t.tolist(),
        models=data,
    )


def run(root, tag, ms, blocks, per, arms, task=direct):
    out = root / tag
    out.mkdir(exist_ok=False)
    pre = {k: digest(m) for k, m in ms.items()}
    rows = []
    with gzip.open(out / "cases.jsonl.gz", "wt", encoding="utf8") as fp:
        for sid, k, r in worlds(blocks, per):
            row = task(ms, sid, k, r)
            fp.write(json.dumps(row, allow_nan=False) + "\n")
            rows.append(row)
            if len(rows) % (2 * per) == 0:
                print(tag, len(rows), k, flush=True)
    check(pre == {k: digest(m) for k, m in ms.items()}, "mutation")
    result = {
        "digests": pre,
        "all": summarize(rows),
        "family": {k: summarize([r for r in rows if r["kind"] == k]) for k in KINDS},
    }
    if task == direct:
        result["stage2"] = stage2(rows, out, arms)
    save(out / "summary.json", result)
    if task != direct:
        return
    for k, table in [("all", result["all"]), *result["family"].items()]:
        print(
            k,
            {
                arm: round(
                    float(
                        np.mean(
                            [
                                v["direct"]["pct"]
                                for name, v in table.items()
                                if name.startswith(arm + "-")
                            ]
                        )
                    ),
                    2,
                )
                for arm in sorted({name.split("-")[0] for name in ms})
            },
            flush=True,
        )


def active(ms, sid, kind, rate):
    gen, used, ids, x, y, observe = inputs(sid, kind, rate)
    plans = {}
    for name, m in {**ms, "symbolic": None}.items():
        then = perf_counter()
        flips = iter(np.random.default_rng(sid + 50000000).random(12) < rate)

        def ask(row):
            used.add(tuple(row))
            return int(truth(row[None], kind, ids)[0]) ^ int(next(flips))

        hard, trace = Explorer(m).research(x, y, ask, 12, seed=sid)
        candidate, _, _ = repair(m, x, y, hard, trace)
        check(len(trace["purchases"]) == 12, "budget")
        plans[name] = (
            m,
            Program.restore(trace["original"]),
            candidate,
            trace,
            perf_counter() - then,
        )
    audit, feedback = observe(12)
    extra, replies = observe(24)
    q = draw(gen, 16, 64, used)
    t = truth(q, kind, ids)
    data = {}
    for name, (m, old, candidate, trace, cost) in plans.items():
        px, py = zip(*trace["purchases"], strict=True)
        winner, decision = evolve(old, candidate, audit, feedback)
        full_x, full_y = np.vstack((x, px, audit)), np.concatenate((y, py, feedback))
        arms = dict(
            raw=old,
            repair=candidate,
            active=winner,
            refit=compile_rule(full_x, full_y, winner.wires),
            repair_refit=compile_rule(full_x, full_y, candidate.wires),
            passive=induce(np.vstack((x, extra)), np.r_[y, replies], m),
        )
        data[name] = dict(
            scores={k: score(t, v.run(q)) for k, v in arms.items()},
            programs={k: v.export() for k, v in arms.items()},
            questions=trace["purchases"],
            witnesses=trace["witnesses"],
            decision=decision,
            seconds=cost,
        )
    return dict(
        sid=sid,
        kind=kind,
        rate=rate,
        ids=ids,
        x=x.tolist(),
        y=y.tolist(),
        audit=audit.tolist(),
        feedback=feedback.tolist(),
        extra=extra.tolist(),
        replies=replies.tolist(),
        q=q.tolist(),
        t=t.tolist(),
        models=data,
    )


def campaign(root, phase):
    if phase == "dev":
        run(root, phase, models(root), DEV, 12, ARMS)
    elif phase == "dev2":
        run(root, phase, models(root, SECOND, ()), DEV, 12, SECOND)
    elif phase == "test":
        ms = models(root, ARMS + SECOND, ("moments20", "grown50"))
        ms["marginal-0"] = Intervention("marginal")
        for s in SEEDS:
            ms[f"initial-{s}"] = model("lattice", s).eval()
        run(root, phase, ms, TEST, 12, ARMS + SECOND)
    elif phase == "mirror":
        arms = ("m3", "w4", *SECOND, *MIRROR)
        run(
            root,
            phase,
            models(root, arms, ("moments20", "grown50")),
            (741000000, 743000000),
            12,
            arms,
        )
    elif phase == "paid":
        arms = ("mirror4", "w4", "lattice", "static4")
        run(root, phase, models(root, arms), (751000000, 753000000), 3, arms, active)
    elif phase == "active":
        arms = ("lattice", "prism", "m3", "w4")
        run(root, phase, models(root, arms), (731000000, 733000000), 3, arms, active)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "phase",
        nargs="?",
        choices=("dev", "dev2", "test", "active", "mirror", "paid"),
        default="dev",
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    with torch.no_grad():
        campaign(args.root, args.phase)
