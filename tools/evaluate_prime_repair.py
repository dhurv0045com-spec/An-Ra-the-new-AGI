"""Exploratory paired evaluation. No optimization, new labels or change to DIA-55."""

import argparse
import time
from pathlib import Path

import torch

from experiments import prime_study as ps
from gauntlet.v4.bundle import load_handoff_bundle
from tools.audit_prime import SEEDS, read, require, scalar
from tools.prime_repair import replace_edits
from tools.run_united42 import save
from tools.train_prime import safety


def data_for(root, b):
    if b in SEEDS:
        rows = read(root / f"blind-{b}.json")
        cases = read(root / f"controls-{b}.json")["decay"]
    else:
        fresh = read(root / "repair-fresh.json")
        rows, cases = fresh["rows"], fresh["cases"]
    revised = [
        {**r, "names": replace_edits(r["names"], r["order"][:32], r["obs"])}
        for r in rows
    ]
    result = []
    for source in [rows, revised]:
        data = ps.materialize(source)
        prepared = ps.inputs(data, cases)
        result.append((source, data, prepared))
    return result


def counts(rows, before, after):
    out = {}
    for row, a, b in zip(rows, before, after, strict=True):
        key = {43: "conditional", 44: "repeated", 45: "varied"}.get(
            row["panel"], "standard"
        )
        group = out.setdefault(
            key, {"n": 0, "before": 0, "after": 0, "wins": 0, "losses": 0}
        )
        group["n"] += 1
        group["before"] += a
        group["after"] += b
        group["wins"] += b and not a
        group["losses"] += a and not b
    return out


@torch.no_grad()
def run(root):
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.48)
    resource = {"min_free": 99999, "max_c": 0}
    sets = {b: data_for(root, b) for b in (*SEEDS, 95503)}
    results = {}
    for seed in (401, 409, 419):
        path = root / f"prime-{seed}"
        reference = read(path / "test/results.json")
        require(safety(time.monotonic() + 90, resource), "hardware")
        live = load_handoff_bundle(path / "handoff.zip", device="cuda:0")
        require(live.get_parameter_digest() == reference["digest"], "weights")
        model = live.module.eval()
        report = {}
        for b, pair in sets.items():
            arms = []
            for rows, data, prepared in pair:
                indices = ps.decide(model, prepared)
                arm = ps.score(data, indices)
                for i, j in enumerate(arm["ids"]):
                    p = rows[i]["names"][j]
                    target = rows[i]["expr"]
                    ok = all(scalar(p, x) == scalar(target, x) for x in range(256))
                    require(ok == arm["exact"][i], "rescore")
                arms.append(arm)
            if b in SEEDS:
                require(
                    arms[0] == reference["scores"][str(b)]["full"], "original drift"
                )
            save(path / f"repair-{b}.json", arms)
            report[b] = counts(pair[0][0], arms[0]["exact"], arms[1]["exact"])
        require(live.get_parameter_digest() == reference["digest"], "mutation")
        results[seed] = report
        print(seed, report[95503], flush=True)
        del live, model
    return {"models": results, "resources": resource, "exploratory": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    save(args.output, run(args.root))
