"""DIA-61 constant input cases for parent, equal data and approximate equal MAC arms."""

import argparse
from pathlib import Path

import numpy as np
import torch

from anra_v5.palantiri import GauntletBridge as Bridge
from experiments.nova.engine import induce
from tools.audit_nova import compare, metrics, read, require
from tools.grow_nova import ARMS
from tools.run_united42 import save
from tools.study_nova import PANELS, direct, draw, scalar, score, truth
from tools.train_nova import SEEDS, digest, load


def evaluate(root):
    modelset = {}
    out = {"panels": {}, "scaling": {}, "fits": {}, "eval": [61911, 61913]}
    for s in SEEDS:
        modelset[f"parent{s}"] = load(root / f"micro-{s}/step-600.pt")
        for a in ARMS:
            path = root / f"expanded/{a}-{s}"
            modelset[a + str(s)] = load(path / "step-300.pt")
            out["fits"][a + str(s)] = read(path / "fit.json")
            if a in ("deep", "both"):
                modelset[f"{a}100_{s}"] = load(path / "step-100.pt")
    pre = {k: digest(m) for k, m in modelset.items()}
    allrows = []
    cases = {k: {} for k in out["fits"]}
    for i, (kind, d) in enumerate(PANELS.items()):
        data = []
        rows = []
        for b in out["eval"]:
            for j in range(16):
                seed = b * 10000 + 100 * i + j
                r = np.random.default_rng(seed)
                ids = r.choice(d, 6, replace=False)
                used = set()
                x = draw(r, d, 48, used, ids[:2] if kind == "confounded" else None)
                y = truth(x, kind, ids) ^ (
                    r.random(48) < (0.15 if kind == "noise" else 0)
                )
                q = draw(r, d, 64, used)
                t = np.array([scalar(row, kind, ids) for row in q])
                pred = {}
                for name, m in modelset.items():
                    prog = induce(x, y, m)
                    pred[name] = prog.run(q)
                    pred["direct_" + name] = direct(m, x, y, q)
                scores = {k: score(t, p) for k, p in pred.items()}
                rows.append(scores)
                for k, outcomes in cases.items():
                    outcomes[str(seed)] = bool(scores[k]["exact"])
                data.append(
                    {
                        "seed": seed,
                        "x": x.tolist(),
                        "y": y.tolist(),
                        "q": q.tolist(),
                        "truth": t.tolist(),
                        "pred": {k: p.tolist() for k, p in pred.items()},
                    }
                )
        save(root / f"expanded/{kind}.json", data)
        allrows.extend(rows)
        out["panels"][kind] = metrics(rows)
        print(kind, flush=True)
    require(pre == {k: digest(m) for k, m in modelset.items()}, "ablation mutation")
    out["scores"] = metrics(allrows)
    out["tasks"] = len(allrows)
    for prefix in ("", "direct_"):
        for a, b in (
            ("deep", "base"),
            ("both", "moments"),
            ("moments", "base"),
            ("both", "deep"),
            ("deep100_", "base"),
            ("both100_", "moments"),
        ):
            contrast = {}
            for s in SEEDS:
                x = prefix + a + str(s)
                y = prefix + b + str(s)
                delta = compare(allrows, x, y)
                delta["worst_pp"] = round(
                    min(v[x]["pct"] - v[y]["pct"] for v in out["panels"].values()), 3
                )
                contrast[s] = delta
            out["scaling"][prefix + a + "-" + b] = {
                "results": contrast,
                "passed": all(
                    v["pp"] > 0 and v["ci"][0] > 0 and v["worst_pp"] >= -2
                    for v in contrast.values()
                ),
            }
    reports = [
        {
            "model_id": k,
            "device": "cpu",
            "case_outcomes": v,
            "training_metadata": {
                "seed": int(k[-3:]),
                "n_seeds": 1,
                "effective_batch_size": 32,
                "attempted_updates": 300,
                "successful_updates": 300,
            },
        }
        for k, v in cases.items()
    ]
    dest = root / "expanded/stage2"
    dest.mkdir(exist_ok=True)
    stage = Bridge.run_v4_stage2_campaign(reports, out_dir=dest)
    save(dest / "report.json", stage)
    require(not stage["has_adapter_error"], "stage2 adapter")
    out["stage2"] = stage["counts"]
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    save(args.out, evaluate(args.root))
