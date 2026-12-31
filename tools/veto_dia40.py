"""Matched DIA-40 exploratory veto using only the 36 observed replies."""

import argparse
import json
from pathlib import Path

from experiments import dia35, dia38, dia40
from experiments.dia03.loom import digest
from tools.audit_dia36 import check
from tools.audit_dia38 import predictions


def choose(guard, learned, observations):
    if len(observations) != 36 or len(dict(observations)) != 36:
        raise ValueError("expected 36 different inputs")
    table = dia38.scalar(guard)
    return guard if all(table >> x & 1 == y for x, y in observations) else learned


def evaluate(row):
    xs = dia35.order(row["seed"])
    gold = predictions(row["target"])
    result = {}
    for t, c in row["cases"].items():
        values = {}
        begin = [(x, int(c["labels"], 16) >> x & 1) for x in xs[:32]]
        for b in ("good", "bad"):
            branch = c[b]
            h = begin + c["history"] + [(branch["x"], branch["y"])]
            guard, learned = [branch["programs"][k] for k in ("guard", "learned")]
            expr = choose(guard, learned, h)
            check(
                expr
                == (
                    guard if all(predictions(guard)[x] == y for x, y in h) else learned
                ),
                "veto drift",
            )
            out = predictions(expr)
            values[b] = dict(
                exact=int(out == gold),
                correct=sum(out[x] == gold[x] for x in xs[160:]),
                switched=int(out != predictions(learned)),
                repaired=int(out == gold != predictions(learned)),
                damaged=int(out != gold == predictions(learned)),
                vs_guard=int(out == gold) - int(predictions(guard) == gold),
            )
        result[t] = values
    return result


def run(folder, replay=False):
    def read(path):
        return json.loads((folder / path).read_bytes())

    report = read("report.json")
    rows = [read(f"history-{s}.json") for s in read("plan.json")["spec"]["seeds"]]
    check(digest(rows) == report["history_digest"], "source drift")
    cases = [evaluate(row) for row in rows]
    results = {}
    for t in dia40.CONDITIONS:
        results[t] = {}
        for reg, p in (("reliable", 0.0), ("independent", 0.25)):
            m = {
                k: sum((1 - p) * c[t]["good"][k] + p * c[t]["bad"][k] for c in cases)
                for k in cases[0][t]["good"]
            }
            m["vs_learned"] = m["repaired"] - m["damaged"]
            check(
                m["exact"]
                == report["primary"][t][reg]["learned"]["exact"] + m["vs_learned"],
                "score drift",
            )
            results[t][reg] = m
    gain = sum(v["independent"]["vs_learned"] for v in results.values())
    summary = dict(
        digest=digest(cases),
        results=results,
        gain=gain,
        passes=gain >= 0 and results["clean"]["independent"]["vs_learned"] > 0,
    )
    if not replay:
        with (folder / "veto.json").open("x", encoding="utf8") as f:
            json.dump(summary, f, indent=2)
    check(read("veto.json") == summary, "replay drift")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.folder, args.replay), indent=2))
