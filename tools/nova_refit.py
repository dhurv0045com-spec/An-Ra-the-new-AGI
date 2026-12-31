"""DIA-69B. Freeze the selected wires, then reuse paid observations for their table."""

import argparse
import gzip
import json
from pathlib import Path
import zipfile

import torch
from tools.nova_contribution import SEEDS, FAMILIES, trial, interval
from tools.nova_custody import load, write, check, digest

BLOCKS = (695000000, 696000000)


def summarize(records):
    result = {"worlds": len(records)}
    for key in records[0]["rows"]:
        scores = [r["rows"][key]["scores"] for r in records]
        result[key] = {
            k: dict(
                correct=sum(s[k]["correct"] for s in scores),
                exact=sum(s[k]["exact"] for s in scores),
                brier=sum(s[k]["squared"] for s in scores) / (64 * len(scores)),
                vs_active=interval(
                    [s[k]["correct"] - s["active"]["correct"] for s in scores]
                ),
            )
            for k in scores[0]
        }
    return result


@torch.no_grad()
def run(z, out):
    models = {f"compact{s}": load(z, s, "compact") for s in SEEDS}
    before = {k: digest(m) for k, m in models.items()}
    records = []
    results = {}
    with gzip.open(out / "refit.jsonl.gz", "wt", encoding="utf8") as f:
        for block in BLOCKS:
            first = len(records)
            for j, kind in enumerate(FAMILIES):
                for i, rate in enumerate((0, 0.15, 0.30)):
                    for rep in range(8):
                        r = trial(
                            models,
                            block + 100 * j + 10 * i + rep,
                            kind,
                            rate,
                            refit=True,
                        )
                        records.append(r)
                        f.write(json.dumps(r, allow_nan=False) + "\n")
            print(block, len(records), flush=True)
            results[str(block)] = summarize(records[first:])
    check(before == {k: digest(m) for k, m in models.items()}, "mutation")
    results["all"] = summarize(records)
    for v in (0, 0.15, 0.30):
        results[str(v)] = summarize([r for r in records if r["rate"] == v])
    write(out / "refit.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    with zipfile.ZipFile(args.archive) as z:
        run(z, args.out)
