"""Run from the repo root with python -m tools.v92_review FULL.zip output.json."""

import collections
import hashlib
import io
import json
import statistics as st
import sys
from pathlib import Path
from zipfile import ZipFile

import torch

from experiments.v92 import operators as op
from experiments.v92.delivery import verify

PIN = "0eac8a11a159c8964a3ebf1b7bb382f3ac3a8df5"


def digest(stream):
    return hashlib.file_digest(stream, "sha256").hexdigest()


def diagnose(r):
    rows = r["episodes"]

    def payoff(x, buy):
        return int(x["revised" if buy else "initial"] == x["truth"]) - buy * x["fee"]

    rates = {
        f: st.mean(x["gain"] > 0 for x in rows if x["fee"] == f)
        for f in {x["fee"] for x in rows}
    }

    def expected(x):
        q = rates[x["fee"]]
        return q * payoff(x, True) + (1 - q) * payoff(x, False)

    return {
        "cheap_only": st.mean(payoff(x, x["fee"] == 0.04) for x in rows),
        "shuffle_within_fee": st.mean(map(expected, rows)),
        "public_rule": st.mean(
            payoff(x, x["reliability"] > max(x["p"], 1 - x["p"]) + x["fee"])
            for x in rows
        ),
        "policies": r["policies"],
    }


def review(path):
    from experiments.v9.evaluation import UTF8, comp_panel
    from experiments.v9.scoring import oracle

    index = verify(path, PIN)
    if index["status"] != "COMPLETE":
        raise ValueError("Expected a complete V9.2 FULL")
    with path.open("rb") as stream:
        sha = digest(stream)
    out = {
        "source": PIN,
        "protocol": index["protocol"],
        "archive_sha256": sha,
        "updates": 0,
        "arm_means": {},
        "seeds": {},
        "posthoc": {},
    }
    torch.set_num_threads(1)
    with ZipFile(path) as z:

        def read(k):
            return json.loads(z.read(k))

        scores = read("REPORT.json")["scores"]
        out["sessions"] = [read(k) for k in z.namelist() if k.startswith("sessions/")]
        probes = [read(k) for k in z.namelist() if k.startswith("canaries/")]
        out["parity_passes"] = sum(x["parity"] for x in probes)
        lanes = collections.Counter()
        for key in index["completed"]:
            a, seed = key.rsplit("-", 1)
            receipt = read("receipts/" + key + ".json")
            name = "weights/" + key + ".pt"
            with z.open(name) as stream:
                if digest(stream) != receipt["weights"]:
                    raise ValueError(name)
            lanes[receipt["lane"]] += 1
            out["updates"] += len(receipt["history"])
            row = scores[key]
            r = receipt["result"]
            if a.startswith("operators"):
                blob = torch.load(
                    io.BytesIO(z.read(name)), map_location="cpu", weights_only=True
                )
                if blob["spec"] != receipt["spec"]:
                    raise ValueError("Operator identity")
                arm = a.split("-")[-1]
                model = op.build(arm, "finite", int(seed))
                model.load_state_dict(blob["model"])
                if op.evaluate(model, arm, int(seed)) != r:
                    raise ValueError("Operator inference mismatch")
                probs = model.tables.detach().reshape(3, 16, 16).softmax(-1)
                tg = model(torch.arange(16), (1, 0))[-1].argmax(1).tolist()
                maps = model.tables.detach().reshape(3, 16, 16).argmax(-1).tolist()
                out["posthoc"][key] = {
                    "TG_hits": sum(y == op.G[op.T[x]] for x, y in enumerate(tg)),
                    "T_mean_peak": float(probs[1].amax(-1).mean()),
                    "G_hits": sum(x == y for x, y in zip(maps[0], op.G)),
                    "T_hits": sum(x == y for x, y in zip(maps[1], op.T)),
                }
            if a.startswith("thinking"):
                out["posthoc"][key] = diagnose(r)
            if a.startswith("decision"):
                groups = collections.defaultdict(list)
                for k, v in r["per_parent"].items():
                    if k.startswith("confirm_fresh:"):
                        groups[v["family"]].append(v)
                out["posthoc"][key] = {
                    family: {
                        "joint": st.mean(x["accuracy"] == 1 for x in g),
                        "regret": st.mean(x["regret_cents"] for x in g),
                    }
                    for family, g in groups.items()
                }
                panel = r["gauntlet"]["confirm_fresh"]
                targets = [max(q, key=q.get) for q in map(oracle, panel["prompts"])]
                out["posthoc"][key]["optimal_queries"] = targets.count("QUERY")
                out["posthoc"][key]["query_hits"] = sum(
                    a == 0 and t == "QUERY"
                    for a, t in zip(panel["actions"], targets, strict=True)
                )
                depths = collections.defaultdict(list)
                for case, y in zip(comp_panel(False), r["composition"], strict=True):
                    depths[case["depth"]].append(
                        y == [*UTF8.encode(case["target"]), UTF8.eos_id]
                    )
                out["posthoc"][key]["depth_hits_total"] = {
                    d: [sum(v), len(v)] for d, v in depths.items()
                }
            out["seeds"].setdefault(a, {})[seed] = {
                m: v
                for m, v in row.items()
                if not m.startswith(("validation", "confirm_seen", "u513", "u768"))
            }
        out["lane_jobs"] = dict(lanes)
        for a, by_seed in out["seeds"].items():
            out["arm_means"][a] = {
                k: st.mean(x[k] for x in by_seed.values()) for k in by_seed["421"]
            }
    return out


if __name__ == "__main__":
    result = review(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf8",
    )
    print(result["archive_sha256"], result["updates"], result["lane_jobs"])
