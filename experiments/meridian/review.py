"""Keep complete seed sets, failed jobs, budgets and censored results separate."""

import json
import os
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from experiments.dia13_study import compare
from experiments.echo.train import atomic

from .train import Bridge, LEGACY, DIA30_VERSION, extension
from .train import campaign_jobs as schedule


def read(path):
    return json.loads(path.read_text())


def review(root, echo, version, stage=True):
    old = {}
    for path in echo.glob("*/result.json"):
        r = read(path)
        c = r["tag"]["config"]
        old[(c["width"], c["seed"], c["curriculum"], c["arm"])] = r
    results = {}
    for c in schedule() + extension.jobs():
        path = root / c["name"] / "result.json"
        if path.exists():
            r = read(path)
            if (
                r["tag"]["cfg"] != c
                or r["tag"]["version"] not in (version, LEGACY, DIA30_VERSION)
                or not r["cold_replay"]
            ):
                raise ValueError("receipt mismatch")
            results[c["name"]] = r
    stats = {}
    if stage:
        for w in extension.WIDTHS:
            paired = []
            for seed in extension.SEEDS:
                names = [f"robust-{w}-{seed}-{c}" for c in extension.COURSES]
                if not all(k in results for k in names):
                    continue
                for name in names:
                    m = results[name]["metrics"]["robustness"]
                    paired.append(
                        dict(
                            model_id=name,
                            device=results[name]["stage1"].get("device", "cuda:0"),
                            case_outcomes={
                                f"{p}/{j}": v
                                for p in ("rare", "third", "alternating")
                                for j, v in enumerate(m[p]["30"]["first"])
                            },
                            training_metadata=dict(
                                seed=seed,
                                n_seeds=1,
                                effective_batch_size=64,
                                attempted_updates=4096,
                                successful_updates=4096,
                            ),
                        )
                    )
            if paired:
                dest = root / "stage2" / f"robust-{w}"
                dest.mkdir(parents=True, exist_ok=True)
                score = Bridge.run_v4_stage2_campaign(paired, out_dir=dest)
                atomic(dest / "campaign.json", score)
                stats[f"robust-{w}"] = dict(
                    counts=score["counts"], adapter_error=score["has_adapter_error"]
                )
        for family in ("janus2", "meridian", "united"):
            arms = [
                r["stage1"]
                for r in results.values()
                if (
                    r["tag"]["cfg"]["arm"]
                    if r["tag"]["cfg"]["arm"] in ("janus2", "united")
                    else "meridian"
                )
                == family
            ]
            if arms:
                d = root / "stage2" / family
                d.mkdir(parents=True, exist_ok=True)
                report = Bridge.run_v4_stage2_campaign(arms, out_dir=d)
                atomic(d / "campaign.json", report)
                stats[family] = {
                    "counts": report["counts"],
                    "adapter_error": report["has_adapter_error"],
                }
        for seed in (307, 311, 313):
            names = [f"united-{width}-{seed}" for width in (0, 512)]
            if not all(name in results for name in names):
                continue
            reports = []
            for name in names:
                r = results[name]
                cfg = r["tag"]["cfg"]
                cases = {
                    f"{panel}/{j}": outcome
                    for panel in ("rare", "alternating", "third")
                    for j, outcome in enumerate(r["metrics"][panel]["full"]["first"])
                }
                reports.append(
                    {
                        "model_id": name,
                        "device": r["stage1"].get("device", "cuda:0"),
                        "case_outcomes": cases,
                        "training_metadata": {
                            "seed": seed,
                            "n_seeds": 1,
                            "effective_batch_size": cfg["batch"],
                            "attempted_updates": cfg["steps"],
                            "successful_updates": cfg["steps"],
                        },
                    }
                )
            d = root / "stage2" / f"united-{seed}"
            d.mkdir(parents=True, exist_ok=True)
            score = Bridge.run_v4_stage2_campaign(reports, out_dir=d)
            atomic(d / "campaign.json", score)
            stats[f"united-{seed}"] = {
                "counts": score["counts"],
                "adapter_error": score["has_adapter_error"],
            }
        atomic(root / "coverage.json", stats)
    elif (root / "coverage.json").exists():
        stats = read(root / "coverage.json")
    pairs = []
    for name, r in results.items():
        c = r["tag"]["cfg"]
        m = r["metrics"]
        seed = c["seed"]
        if c["arm"] == "janus2":
            for rival in ("local", "echo", "recurrent", "recent", "rates"):
                base = old.get((c["width"], seed, c["course"], rival))
                if base:
                    pairs.append(
                        {
                            "fit": name,
                            "rival": rival,
                            "seed": seed,
                            "brier_gain": {
                                k: base["metrics"][k]["brier"] - v["brier"]
                                for k, v in m.items()
                                if k != "ablation"
                            },
                            "swapped_minus_intact": m["ablation"]["permute"]
                            - m["ablation"]["none"],
                        }
                    )
        elif c["arm"] == "full":
            control = (
                name.replace("full-", "positive-")
                if c["course"] in ("mixed", "extended")
                else name.replace("interleaved", "blocked")
            )
            if control in results and control != name:
                rival = results[control]["metrics"]
                # Two comparisons: matched evaluation and the effect of masking at test alone.
                pairs.append(
                    {
                        "fit": name,
                        "rival": control,
                        "seed": seed,
                        "exact_gain": {
                            k: v["full"]["exact"] - rival[k]["positive"]["exact"]
                            if control.startswith("positive")
                            else v["full"]["exact"] - rival[k]["full"]["exact"]
                            for k, v in m.items()
                            if k != "active"
                        },
                        "test_only_mask_gain": {
                            k: m[k]["full"]["exact"] - m[k]["positive"]["exact"]
                            for k in ("rare", "switch", "three", "two")
                        },
                        "active_gain": m["active"]["uncertain"]["total"]
                        - m["active"]["random"]["total"],
                    }
                )
    sy = root / "symbolic"
    panels = {}
    for i, name in enumerate(("rare", "repeat", "recurring", "stable", "independent")):
        paths = [sy / f"DIA12-14-{31000 + i * 100 + j}.json" for j in range(64)]
        rows = []
        for path in paths:
            if path.exists():
                data = read(path)["result"]
                scores = data["within"]["scores"]
                rows.append(
                    {k: {"correct": scores[k]} for k in ("baseline", "positive", "all")}
                    | {
                        k: {"correct": data[k]["scores"]["baseline"]}
                        for k in ("random", "hit")
                    }
                )
        panels[name] = {"histories": len(rows), "complete": len(rows) == 64}
        if len(rows) == 64:
            panels[name].update(
                correct={k: sum(r[k]["correct"] for r in rows) for k in rows[0]},
                comparisons={k: compare(rows, k) for k in ("baseline", "positive")},
            )
    errors = [str(p.relative_to(root)) for p in root.rglob("*.error.json")]
    missing = [
        c["name"] for c in schedule() + extension.jobs() if c["name"] not in results
    ]
    groups = {}
    for pair in pairs:
        arm, width, _, course = pair["fit"].split("-")
        rival = (
            pair["rival"]
            if arm == "janus2"
            else ("blocked" if course == "interleaved" else "positive")
        )
        label = f"{arm}-{width}-{course} vs {rival}"
        groups.setdefault(label, []).append(pair)
    complete = {}
    incomplete = {}
    for label, group in groups.items():
        seeds = {p["seed"] for p in group}
        expected = {829, 853, 877} if "extended" in label else {701, 727, 751}
        if seeds != expected or len(group) != 3:
            incomplete[label] = sorted(seeds)
            continue
        metric = "brier_gain" if "brier_gain" in group[0] else "exact_gain"
        complete[label] = {
            k: {
                "mean": sum(row[metric][k] for row in group) / 3,
                "positive_seeds": sum(row[metric][k] > 0 for row in group),
            }
            for k in group[0][metric]
        }
    doc = {
        "complete_groups": complete,
        "incomplete_groups": incomplete,
        "new_complete": len(results),
        "united": {
            name: {
                "parameters": r["parameters"],
                "correct": {
                    arm: sum(
                        r["metrics"][k][arm]["correct"]
                        for k in ("rare", "third", "alternating")
                    )
                    for arm in r["metrics"]["rare"]
                },
            }
            for name, r in results.items()
            if name.startswith("united-")
        },
        "planned": len(schedule()) + len(extension.jobs()),
        "DIA31": extension.summary(root / "late"),
        "DIA32": extension.compare(results),
        "pending": missing,
        "errors": errors,
        "symbolic_files": len(list(sy.glob("DIA*.json")))
        - len(list(sy.glob("*.error.json"))),
        "symbolic_target": 362,
        "echo_complete": len(old),
        "coverage": stats,
        "pairs": pairs,
        "panels": panels,
        "scientifically_complete": False,
        "version": version,
        "late_studies": read(root / "late/status.json")
        if (root / "late/status.json").exists()
        else {"state": "pending"},
    }
    atomic(root / "STATUS.json", doc)
    print(
        "New fits",
        len(results),
        "/",
        doc["planned"],
        "Echo",
        len(old),
        "/ 72",
        "symbolic",
        doc["symbolic_files"],
        "/ 362",
        flush=True,
    )
    return doc


def package(root, out, heavy):
    tmp = out.with_suffix(".pending")
    with ZipFile(tmp, "w", ZIP_DEFLATED, compresslevel=1) as z:
        for p in sorted(root.rglob("*")):
            if p.is_file() and (
                p.suffix in (".json", ".jsonl", ".md", ".py", ".log")
                or (heavy and p.name in ("resume.pt", "handoff.zip"))
            ):
                z.write(p, p.relative_to(root).as_posix())
    with ZipFile(tmp) as z:
        if z.testzip() or "STATUS.json" not in z.namelist():
            raise ValueError("invalid export")
    os.replace(tmp, out)


if __name__ == "__main__":
    root, echo = map(Path, sys.argv[1:3])
    first = sys.argv[4] == "first"
    try:
        review(root, echo, sys.argv[3], first)
    except Exception:
        import traceback

        atomic(root / "review.error.json", {"error": traceback.format_exc()})
        atomic(
            root / "STATUS.json",
            {"status": "REVIEW_ERROR", "scientifically_complete": False},
        )
        raise
    finally:
        package(root, root.parent / "MERIDIAN_SUMMARY.zip", False)
        if first:
            package(root, root.parent / "MERIDIAN_RESUME.zip", True)
