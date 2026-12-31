"""DIA-69. Paired interventions on the relevance signal, with fresh common tests."""

import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import zipfile

import numpy as np
import torch
from torch import nn

from experiments.nova.engine import (
    Explorer,
    Program,
    compile_rule,
    evolve,
    induce,
    repair,
)
from experiments.nova.model import evidence, third_order
from tools.nova_custody import (
    SEEDS,
    check,
    digest,
    fused_uniform,
    load,
    model_for,
    read,
    write,
)
from tools.nova_receipts import wires, exact_function
from tools.study_nova import draw, score
from tools.verify_nova import target
from tools.nova_panels import neural

FAMILIES = ("reuse", "cascade", "parity", "parity4", "major_pairs")
BLOCKS = (691000000, 693000000)


class Intervention(nn.Module):
    def __init__(self, mode, base=None, order=None):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1), requires_grad=False)
        self.mode = mode
        self.base = base
        self.order = order

    def forward(self, x, y):
        if self.mode == "zero":
            return x[:, 0] * 0
        if self.mode == "marginal":
            return evidence(x, y)[..., 1] - 2
        return self.base(x, y)[:, self.order]


def features(models):
    u = torch.arange(64)[:, None]
    x = ((u >> torch.arange(6)) & 1).float()[None].expand(2, -1, -1)
    out = {}
    for k in (3, 4):
        y = torch.stack([x[0, :, :k].sum(1) % 2, x[0, :, -k:].sum(1) % 2])
        values = {"base": evidence(x, y), "third": third_order(x, y)}
        values.update({name: m(x, y) for name, m in models.items()})
        out[k] = {name: float((v[0] - v[1]).abs().max()) for name, v in values.items()}
    return out


def trial(models, sid, kind, rate, *, refit=False):
    rng = np.random.default_rng(sid)
    ids = rng.choice(16, 6, replace=False).tolist()
    seen = set()

    def labels(rows):
        return np.array([target(x, kind, ids) for x in rows], dtype=np.uint8)

    def examples(n):
        x = draw(rng, 16, n, seen)
        return x, labels(x) ^ (rng.random(n) < rate)

    x, y = examples(48)
    order = rng.permutation(16)
    if refit:
        arms = {"symbolic": None, **models}
    else:
        arms = {
            "symbolic": None,
            "zero": Intervention("zero"),
            "marginal": Intervention("marginal"),
            **models,
        }
        for s in SEEDS:
            arms[f"shuffle{s}"] = Intervention("shuffle", models[f"compact{s}"], order)
    proposals = {}
    timings = {}
    for name, m in arms.items():
        then = perf_counter()
        flips = iter(rng_flips(sid, rate))

        def ask(row):
            seen.add(tuple(row))
            return int(target(row, kind, ids)) ^ int(next(flips))

        hard, trace = Explorer(m).research(x, y, ask, 12, seed=sid)
        check(len(trace["purchases"]) == 12, "budget")
        candidate, free, cost = repair(m, x, y, hard, trace)
        proposals[name] = (
            Program.restore(trace["original"]),
            candidate,
            hard,
            free,
            trace,
        )
        timings[name] = perf_counter() - then
    audit, feedback = examples(12)
    extra, passive = examples(24)
    q = draw(rng, 16, 64, seen)
    truth = labels(q)
    rows = {}
    for name, (old, new, hard, free, trace) in proposals.items():
        m = arms[name]
        final, decision = evolve(old, new, audit, feedback)
        px, py = zip(*trace["purchases"], strict=True)
        passive12 = induce(np.vstack((x, extra[:12])), np.r_[y, passive[:12]], m)
        policies = {
            "raw": old,
            "hard": hard,
            "free": free,
            "repair": new,
            "active": final,
            "passive": induce(np.vstack((x, extra)), np.r_[y, passive], m),
            "random_audit": evolve(old, passive12, audit, feedback)[0],
            "pool": induce(np.vstack((x, px, audit)), np.r_[y, py, feedback], m),
        }
        if refit:
            full_x, full_y = np.vstack((x, px, audit)), np.r_[y, py, feedback]
            policies.update(
                refit=compile_rule(full_x, full_y, final.wires),
                preaudit=compile_rule(full_x[:60], full_y[:60], final.wires),
                repair_refit=compile_rule(full_x, full_y, new.wires),
            )
        preds = {k: p.run(q) for k, p in policies.items()}
        if name in models:
            preds["direct"] = neural(m, x, y, q)
        p = preds["active"]
        rows[name] = dict(
            scores={k: score(truth, v) for k, v in preds.items()},
            questions=trace["purchases"],
            program=final.export(),
            decision=decision,
            witnesses=trace["witnesses"],
            p=p.tolist(),
            function=exact_function(final.export(), kind, ids),
            seconds=timings[name],
        )
        if name == "zero":
            for key in ("scores", "questions", "program", "decision"):
                check(rows[name][key] == rows["symbolic"][key], "zero differs")
    # Privileged diagnostics only after all public predictions are committed.
    support = wires(kind, ids)
    address = np.zeros((1 << len(support), 16), dtype=np.uint8)
    address[:, support] = (
        np.arange(len(address))[:, None] >> np.arange(len(support))
    ) & 1
    table = compile_rule(address, labels(address), support)
    check(exact_function(table.export(), kind, ids), "representability")
    oracle = compile_rule(x, y, support)
    return dict(
        seed=sid,
        kind=kind,
        rate=rate,
        ids=ids,
        x=x.tolist(),
        y=y.tolist(),
        audit=audit.tolist(),
        feedback=feedback.tolist(),
        extra=extra.tolist(),
        passive=passive.tolist(),
        q=q.tolist(),
        truth=truth.tolist(),
        oracle=score(truth, oracle.run(q)),
        rows=rows,
    )


def rng_flips(sid, rate):
    return np.random.default_rng(sid + 50000000).random(12) < rate


def interval(diff):
    delta = np.asarray(diff) * 100 / 64
    boot = np.random.default_rng(69).choice(delta, (4000, len(delta))).mean(1)
    return [float(delta.mean()), *np.quantile(boot, [0.025, 0.975]).tolist()]


def summarize(records):
    out = {
        "tasks": len(records),
        "oracle": sum(r["oracle"]["correct"] for r in records),
    }
    for name in records[0]["rows"]:
        rows = [r["rows"][name] for r in records]
        results = {
            k: [sum(r["scores"][k][v] for r in rows) for v in ("correct", "exact")]
            for k in rows[0]["scores"]
        }
        results["function"] = sum(r["function"] for r in rows)
        results["seconds"] = sum(r["seconds"] for r in rows)
        if name.startswith(("compact", "grown50")):
            for other in [
                "symbolic",
                "marginal",
                "init" + name[-4:],
                "shuffle" + name[-4:],
                "compact" + name[-4:],
            ]:
                ctrl = [r["rows"][other] for r in records]
                pairs = list(zip(rows, ctrl, strict=True))
                a, b = [np.array([r["p"] for r in rr]) for rr in (rows, ctrl)]
                results[other] = dict(
                    pp_interval=interval(
                        [
                            u["scores"]["active"]["correct"]
                            - v["scores"]["active"]["correct"]
                            for u, v in pairs
                        ]
                    ),
                    questions=sum(u["questions"] != v["questions"] for u, v in pairs),
                    program=sum(u["program"] != v["program"] for u, v in pairs),
                    bits=int(((a >= 0.5) != (b >= 0.5)).sum()),
                    flags=int(
                        (
                            (np.minimum(a, 1 - a) <= 0.18)
                            != (np.minimum(b, 1 - b) <= 0.18)
                        ).sum()
                    ),
                )
        out[name] = results
    return out


@torch.no_grad()
def run(z, out):
    models = {}
    for s in SEEDS:
        for arm in ("compact", "grown50"):
            models[arm + str(s)] = load(z, s, arm)
        with patch.object(torch.Tensor, "uniform_", fused_uniform):
            torch.manual_seed(s)
            init = model_for(None, "compact", "cpu", False).eval()
        check(
            digest(init) == read(z, f"seed-{s}/compact/fit.json")["tag"]["initial"],
            "random",
        )
        models[f"init{s}"] = init
    before = {k: digest(m) for k, m in models.items()}
    for m in models.values():
        m.requires_grad_(False)
    results = {"collision": features(models)}
    records = []
    with gzip.open(out / "decisions.jsonl.gz", "wt", encoding="utf8") as f:
        for block in BLOCKS:
            start = len(records)
            for j, kind in enumerate(FAMILIES):
                for noise, rate in enumerate([0, 0.15]):
                    for i in range(4):
                        r = trial(models, block + 100 * j + 10 * noise + i, kind, rate)
                        f.write(json.dumps(r, allow_nan=False) + "\n")
                        records.append(r)
                print(block, kind, len(records), flush=True)
            results[str(block)] = summarize(records[start:])
    check(before == {k: digest(m) for k, m in models.items()}, "mutation")
    results["all"] = summarize(records)
    for field in ("kind", "rate"):
        for v in sorted({r[field] for r in records}):
            results[str(v)] = summarize([r for r in records if r[field] == v])
    write(out / "contribution.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    with zipfile.ZipFile(args.archive) as z:
        run(z, args.out)
