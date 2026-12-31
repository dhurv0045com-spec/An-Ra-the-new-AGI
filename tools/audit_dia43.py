"""Independent DIA-43 rescore from saved expressions, picks and frozen transcripts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments import dia33, dia43
from tools.audit_united42 import require, truth_table
from tools.run_united42 import save


def read(path):
    return json.loads(path.read_text())


def paired(a, b):
    signed = np.asarray(a, dtype=int) - np.asarray(b, dtype=int)
    rng = np.random.default_rng(43)
    # Resample worlds within panel, preserving matched arms and panel mix.
    idx = rng.integers(24, size=(5000, 10, 24)) + np.arange(10)[None, :, None] * 24
    delta = signed[idx].mean((1, 2)) * 100
    return {
        "wins": int((signed > 0).sum()),
        "losses": int((signed < 0).sum()),
        "delta_pp": round(float(signed.mean() * 100), 3),
        "interval_pp": np.quantile(delta, [0.025, 0.975]).round(3).tolist(),
    }


def check_world(programs, order, observed, gold, arms, j, flex, wide):
    tables = [truth_table(p) for p in programs]
    require(len(set(tables)) == dia43.WIDTH, "duplicate programs")
    target = sum(int(v) << x for x, v in zip(order, gold, strict=True))
    require((target in tables[:8]) == flex and (target in tables) == wide, "coverage")
    initial = sum(1 << x for x in order[:32])
    noisy = sum(int(v) << x for x, v in zip(order[:32], observed, strict=True))
    mismatches = [(t & initial) ^ noisy for t in tables]
    held = sum(1 << x for x in order[96:])
    checked = set()
    for name, case in arms.items():
        method = name.split("/")[0]
        choice = case["winner"][j]
        picks = case["picks"][j]
        require(
            len(set(picks)) == len(picks) == 3 and min(picks) >= 0 and max(picks) < 64,
            "queries",
        )
        mask = sum(1 << order[32 + p] for p in picks)
        size = 8 if method in ("original", "old_janus", "narrow") else dia43.WIDTH
        penalty_mask = 0
        if method in ("late", "shuffled"):
            ids = (
                list(range(32))
                if method == "late"
                else torch.randperm(
                    32, generator=torch.Generator().manual_seed(43)
                ).tolist()
            )
            penalty_mask = sum(
                1 << x for t, x in zip(ids, order[:32], strict=True) if t < 24
            )

        def rank(k, penalty_mask=penalty_mask, mask=mask, method=method):
            past = (
                mismatches[k].bit_count()
                + 2 * (mismatches[k] & penalty_mask).bit_count()
            )
            paid = ((tables[k] ^ target) & mask).bit_count()
            return (
                (past + paid,)
                if method in ("original", "old_janus", "soft")
                else (paid, past)
            )

        require(choice == min(range(size), key=rank), f"choice mismatch {name}/{j}")
        if choice not in checked:
            scalar = sum(dia33.execute(programs[choice], x) << x for x in range(256))
            require(scalar == tables[choice], "postfix mismatch")
            checked.add(choice)
        errors = tables[choice] ^ target
        require(
            case["exact"][j] == (errors == 0)
            and case["heldout"][j] == 160 - (errors & held).bit_count(),
            "score",
        )
    return target


def audit(root):
    receipts = {}
    seen = set()
    functions = set()
    models = {}
    for revision, bases in ((False, dia43.BASES), (True, dia43.REPEAT)):
        folder = root / "revision" if revision else root
        reports = {}
        for job in folder.glob("robust-512-*"):
            data = read(job / "scores.json")
            require(data["cfg"]["name"] == job.name, "wrong job")
            require(
                models.setdefault(job.name, data["weights"]) == data["weights"],
                "digest",
            )
            require(read(job / "causal.json")["passed"], "causal gate")
            for stage, n in (("stage0_fixed", 9), ("stage1", 4)):
                counts = read(job / stage / "GAUNTLET_GPU_SCORECARD.json")["counts"]
                require(
                    counts["PASS"] == n
                    and counts["FAIL"] == counts["ADAPTER_ERROR"] == 0,
                    stage,
                )
            reports[job.name] = data
        require(
            len(reports) == len(set(models.values())) == 6, "six distinct jobs required"
        )
        for base in bases:
            source = folder / f"{base}.json"
            data = read(source)
            sha = hashlib.sha256(source.read_bytes()).hexdigest()
            arms = dict(data["arms"])
            for name, model in sorted(reports.items()):
                require(model["inputs"][str(base)] == sha, "input changed")
                for a, r in model["arms"][str(base)].items():
                    arms[a + "/" + name] = r
            require(len(arms) == (16 if revision else 23), "incomplete arm set")
            require(
                all(len(v) == 240 for r in arms.values() for v in r.values()),
                "case count",
            )
            repeated = 0
            for i in range(33, 43):
                order, obs, gold = dia43.transcript(i, base)
                for row in range(24):
                    j = (i - 33) * 24 + row
                    xs = order[row].tolist()
                    require(
                        len(set(xs)) == 256 and tuple(xs) not in seen, "order overlap"
                    )
                    seen.add(tuple(xs))
                    target = check_world(
                        data["programs"][j],
                        xs,
                        obs[row].tolist(),
                        gold[row].tolist(),
                        arms,
                        j,
                        data["flex"][j],
                        data["wide"][j],
                    )
                    repeated += int(target in functions)
                    functions.add(target)
            totals = {}
            for a, r in arms.items():
                ref = "committee"
                if a == "committee" and not revision:
                    ref = "original"
                totals[a] = {
                    "exact": sum(r["exact"]),
                    "heldout": sum(r["heldout"]),
                    "per_panel": [
                        sum(r["exact"][j : j + 24]) for j in range(0, 240, 24)
                    ],
                    "vs_" + ref: paired(r["exact"], arms[ref]["exact"]),
                }
                if a.startswith("paired/"):
                    totals[a]["vs_janus"] = paired(
                        r["exact"], arms[a.replace("paired/", "janus/")]["exact"]
                    )
                    totals[a]["vs_vote"] = paired(r["exact"], arms["vote4"]["exact"])
            receipts[base] = {
                "arms": totals,
                "coverage": [sum(data["flex"]), sum(data["wide"])],
                "timing": data["cost"],
                "repeated_functions": repeated,
                "stage2": read(folder / "stage2/stage2.json")["counts"],
            }
    return {
        "blocks": receipts,
        "weights": models,
        "orders": len(seen),
        "functions": len(functions),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    save(args.output, audit(args.root))
