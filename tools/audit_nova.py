"""DIA-56 to 60. Re-read receipts. Independently execute each decision table."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from anra_v5.palantiri import GauntletBridge as Bridge
from experiments.nova.agent import Agent
from tools.run_united42 import save
from tools.study_nova import EVAL, PANELS, scalar, score
from tools.train_nova import SEEDS, digest, load


def read(path):
    return json.loads(path.read_text())


def require(value, msg):
    if not value:
        raise ValueError(msg)


def replay(r):
    q = list(map(tuple, r["q"]))
    t = np.array([scalar(row, r["kind"], r["ids"]) for row in q])
    require(t.tolist() == r["truth"], "gold drift")
    used = set(map(tuple, r["initial"][0]))
    require(len(used) == 48, "duplicate support")
    for k, v in r["purchases"].items():
        ids = {tuple(a) for a, _ in v["purchases"]}
        require(
            len(ids) == len(v["purchases"]) <= 12
            and not ids.intersection(map(tuple, r["initial"][0])),
            "purchase leakage",
        )
        if k != "early":
            require(len(ids) == 12, "budget mismatch")
        used.update(ids)
    audit = set(map(tuple, r["audit"][0]))
    require(len(audit) == 12 and not used & audit, "audit leakage")
    require(len(set(q)) == 64 and not set(q) & (used | audit), "query leakage")

    def run(p, row):
        idx = sum(row[j] << bit for bit, j in enumerate(p["wires"]))
        return p["values"][idx]

    for k, p in r["programs"].items():
        require(r["pred"][k] == [run(p, row) for row in q], "bad program")
    for name, k in [("before", "small561"), ("after", "active")]:
        count = sum(
            (run(r["programs"][k], row) >= 0.5) != v
            for row, v in zip(*r["audit"], strict=True)
        )
        require(count == r["decision"][name], "bad comparison")
    chosen = (
        "active"
        if r["decision"]["before"] - r["decision"]["after"] >= 2
        else "small561"
    )
    require(r["programs"][chosen] == r["programs"]["guard"], "invalid promotion")
    return {k: score(t, v) for k, v in r["pred"].items()}


def metrics(rows):
    out = {}
    for k in rows[0]:
        totals = {j: sum(d[k][j] for d in rows) for j in rows[0][k]}
        n = len(rows) * 64
        out[k] = {
            "correct": totals["correct"],
            "pct": round(100 * totals["correct"] / n, 3),
            "exact": totals["exact"],
            "brier": round(totals["squared"] / n, 5),
            "answered": totals["answered"],
            "accepted_errors": totals["accepted_errors"],
        }
    return out


def compare(rows, k, other):
    diff = np.array([r[k]["correct"] - r[other]["correct"] for r in rows]) / 64 * 100
    boot = np.random.default_rng(56).choice(diff, (3000, len(diff))).mean(1)
    return {
        "pp": round(float(diff.mean()), 3),
        "ci": np.quantile(boot, [0.025, 0.975]).round(3).tolist(),
        "wins": int((diff > 0).sum()),
        "losses": int((diff < 0).sum()),
    }


def audit(root):
    meta = read(root / "study.json")
    allrows = []
    out = {
        "training": {},
        "panels": {},
        "streams": {},
        "composition": {},
        "scientifically_complete": False,
    }
    byseed = {b: [] for b in EVAL}
    arms = [f"{k}{s}" for s in SEEDS for k in ("micro", "small")]
    cases = {k: {} for k in arms}
    for s in SEEDS:
        for k in ("micro", "small"):
            path = root / f"{k}-{s}"
            fit = read(path / "fit.json")
            require(
                fit["digest"]
                == meta["digest"][k + str(s)]
                == digest(load(path / "step-600.pt")),
                "weights",
            )
            require(
                fit["growth"]
                and fit["cold"]
                and fit["resume_parity"]
                and read(path / "causal.json")["passed"],
                "fit gates",
            )
            out["training"][k + str(s)] = fit
    for kind in PANELS:
        rows = []
        raw = []
        for b in EVAL:
            data = read(root / f"{kind}-{b}.json")
            require(len(data) == meta["n"], "incomplete")
            for r in data:
                val = replay(r)
                for k in arms:
                    cases[k][str(r["seed"])] = bool(val[k]["exact"])
                rows.append(val)
                raw.append(r)
                byseed[b].append(val)
        allrows.extend(rows)
        out["panels"][kind] = {
            "tasks": len(rows),
            "scores": metrics(rows),
            "early_labels": sum(len(r["purchases"]["early"]["purchases"]) for r in raw),
            "revisions": sum(r["decision"]["accept"] for r in raw),
        }
    out["scores"] = metrics(allrows)
    out["by_seed"] = {k: metrics(v) for k, v in byseed.items()}
    pairs = [
        ("active", "random"),
        ("active", "small561"),
        ("active", "symbolic_active"),
        ("guard", "active"),
        ("guard", "small561"),
        ("guard", "pool24"),
        ("small561", "symbolic"),
        ("small563", "symbolic"),
    ]
    for s in SEEDS:
        pairs.extend([(f"{k}{s}", f"micro{s}") for k in ("small", "budget")])
    out["comparisons"] = {a + "-" + b: compare(allrows, a, b) for a, b in pairs}
    m = load(root / "small-561/step-600.pt")
    streams = [x for b in EVAL for x in read(root / f"stream-{b}.json")]
    for label in ("slots1", "slots4"):
        for trial in streams:
            agent = Agent(m, capacity=int(label[-1]))
            for r in trial["rows"]:
                require(
                    agent.observe(r["x"], r["y"]) == r["pred"][label],
                    "cold stream mismatch",
                )
            require(
                json.loads(json.dumps(agent.state())) == trial["state"][label],
                "cold memory mismatch",
            )
        stats = {}
        for name, where in [
            ("all", lambda r: True),
            ("new", lambda r: r["phase"] < 3),
            ("return20", lambda r: r["phase"] >= 3 and r["i"] < 20),
            ("late", lambda r: r["i"] >= 48),
        ]:
            bits = [
                (row["pred"][label] >= 0.5) == row["y"]
                for t in streams
                for row in t["rows"]
                if where(row)
            ]
            stats[name] = [sum(bits), len(bits)]
        stats["retrievals"] = sum(t["state"][label]["recalled"] for t in streams)
        out["streams"][label] = stats
    comp = [x for b in EVAL for x in read(root / f"compose-{b}.json")]
    out["composition"] = {
        k: sum(r[k] for r in comp) for k in ("direct", "learned", "sham")
    }
    out["composition"]["total"] = len(comp) * 64
    reports = [
        {
            "model_id": k,
            "device": "cpu",
            "case_outcomes": v,
            "training_metadata": {
                "seed": int(k[-3:]),
                "n_seeds": 1,
                "effective_batch_size": 32,
                "attempted_updates": 600,
                "successful_updates": 600,
            },
        }
        for k, v in cases.items()
    ]
    dest = root / "stage2"
    dest.mkdir(exist_ok=True)
    stage = Bridge.run_v4_stage2_campaign(reports, out_dir=dest)
    save(dest / "report.json", stage)
    require(not stage["has_adapter_error"], "adapter failure")
    out["stage2"] = stage["counts"]
    out["tasks"] = len(allrows)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    save(args.out, audit(args.root))
