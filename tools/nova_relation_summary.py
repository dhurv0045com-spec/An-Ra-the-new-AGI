"""Reconcile cold answers with per-checkpoint Gauntlet receipts, preserving failed controls."""

import sys
from collections import defaultdict
from pathlib import Path

from janus_nova_two.archive import SHA, check, file_hash
from tools.nova12_audit import Bridge, save
from tools.nova_relation_features import cases
from tools.nova_relation_fit import KEYS, MODES, read, stats


def stage2(folder, arms):
    result = Bridge.run_v4_stage2_campaign(
        arms,
        baseline_model_id=arms[0]["model_id"],
        out_dir=folder,
        leaderboard_path=folder / "board.jsonl",
    )
    save(folder / "stage2.json", result)
    check(not result.get("has_adapter_error"), str(result.get("adapter_errors")))
    return result["counts"]


def collect(root):
    info = read(root / "design.json")
    cold = cases("cold")
    dev = cases("dev")
    tests = [row for group in cold.values() for row in group]
    check(
        not {e.prompt for e in tests}.intersection(
            r.prompt for group in dev.values() for r in group
        ),
        "prompt overlap",
    )
    summary = {
        "wording": read(root / "wording.json"),
        "archive": SHA,
        "design": info,
        "diagnostics": {},
        "backbones": {},
        "stage2": {},
        "readouts": {},
        "development": {},
        "cold": {},
        "aggregated": {},
    }
    for key in ["nova1_s20_s7", "nova2_s100_s7"]:
        diagnostics = read(root / (key + "_diagnosis.json"))
        summary["diagnostics"][key] = {
            k: [v["status"], v["submetrics"]]
            for k, v in diagnostics.items()
            if k != "gpu"
        }
    for seed in [7, 19]:
        pair = []
        for arch in [1, 2]:
            key = f"nova{arch}_s20_s{seed}"
            rec = read(root / key / "qualified.json")
            pair.append(rec)
            summary["backbones"][key] = {
                k: v for k, v in rec.items() if k != "case_outcomes"
            }
        summary["stage2"][str(seed)] = stage2(root / f"pair_{seed}", pair)
    agg = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for key in KEYS:
        path = root / key
        seed = summary["backbones"][key]["training_metadata"]["seed"]
        models = {}
        dev_results = {}
        for phase in ("initial", "walk", "local", "bound"):
            res = read(path / (phase + ".json"))
            models.update(res["metrics"])
            dev_results.update(
                {k: v for k, v in res["results"].items() if "_no_" not in k}
            )
        summary["readouts"][key] = models
        summary["development"][key] = {
            k: {g: t["both"] for g, t in v.items()} for k, v in dev_results.items()
        }
        res = read(path / "cold.json")
        arms = []
        summary["cold"][key] = {}
        for mode, decisions in res["decisions"].items():
            panel = stats(decisions, cold)
            check(panel == res["results"][mode], "unreconciled score")
            for name, r in panel.items():
                agg[mode][name][0] += r["hits"]
                agg[mode][name][1] += r["both"]
            if "_no_" in mode:
                continue
            summary["cold"][key][mode] = {g: t["both"] for g, t in panel.items()}
            if mode not in MODES:
                continue
            rec = models[mode]
            check(file_hash(path / mode / "reader.pt") == rec["sha"], "changed head")
            correct = [int(r.gold) == y for r, y in zip(tests, decisions, strict=True)]
            outcomes = {
                r.parent: a and b
                for r, a, b in zip(tests[::2], correct[::2], correct[1::2], strict=True)
            }
            check(len(outcomes) * 2 == len(tests), "parent collision")
            arms.append(
                {
                    "model_id": key + "_" + mode,
                    "role": "baseline" if mode == "linear" else "candidate",
                    "device": "cpu",
                    "case_outcomes": outcomes,
                    "domain_axes": {
                        g: 2 * v["both"] / v["n"] for g, v in panel.items()
                    },
                    "training_metadata": {
                        "attempted_updates": rec["update_count"],
                        "successful_updates": rec["update_count"],
                        "effective_batch_size": rec["bs"],
                        "seed": seed,
                    },
                }
            )
        summary["stage2"][key] = stage2(path / "matched_heads", arms)
    summary["aggregated"] = agg
    gpus = [
        s
        for k in KEYS
        for split in ["dev", "cold"]
        for s in read(root / k / (split + "_resources.json"))
    ]
    summary["resources"] = {
        "max_sample_C": max(v["temp_C"] for v in gpus),
        "min_free_MiB": min(v["free_MiB"] for v in gpus),
    }
    for k, vals in agg.items():
        print(k, [v[1] for v in vals.values()])
    print(summary["stage2"])
    save(root / "summary.json", summary)


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
