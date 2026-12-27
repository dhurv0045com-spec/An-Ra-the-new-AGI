"""DIA-15B through DIA-18 CPU campaign. Run after repository qualification, outside Git."""

import argparse
import json
from pathlib import Path

from anra_v5.palantiri import GauntletBridge, write_json_safe
from anra_v5.planthir.compiler import CampaignDesignSpec, compile_campaign_plan
from experiments import dia16_study, dia16b, dia17_study, dia18
from experiments.dia03.active_campaign import ROOT, git, preflight, read
from experiments.dia03.active_study import require
from experiments.dia03.loom import digest
from experiments.dia14_15_study import panel

VERSIONS = {
    False: (dia16_study, "DIA16", 160100),
    True: (dia16b, "DIA16B", 161500),
    "learned": (dia17_study, "DIA17", 171500),
    "robust": (dia18, "DIA18", 181500),
}


def design(source, smoke, revised=False):
    study, label, smoke_start = VERSIONS[revised]
    blocks = []
    for i, (name, first) in enumerate(study.BLOCKS.items()):
        start = smoke_start + 10 * i if smoke else first
        blocks.append(
            {
                "block_id": name,
                "arms": study.ARMS,
                "updates": 3,
                "scale": "symbolic",
                "seeds": list(
                    range(start, start + (2 if smoke else (48 if revised else 64)))
                ),
            }
        )
    plan = compile_campaign_plan(
        CampaignDesignSpec(
            campaign_id=f"BALAH-{label}" + ("-SMOKE" if smoke else ""),
            question="Can robust question choice protect recurring skills?"
            if revised == "robust"
            else "Can a learned schedule prior improve memory and choice?"
            if revised == "learned"
            else "Can an alternative prior and targeted third purchase beat recency?",
            rival="The old filter, last purchase or simple entropy suffice.",
            falsifier="Missed intervals, regressions or inferior results against simpler policies.",
            source_commit=source,
            focus=("core", "measurement", "transfer", "decisions"),
            arms=tuple(
                {
                    "arm_id": m,
                    "architecture": label,
                    "optimizer": "none",
                    "recipe": m,
                }
                for m in study.ARMS
            ),
            seeds=tuple(s for b in blocks for s in b["seeds"]),
            blocks=tuple(blocks),
            contrasts=tuple(
                {"control_arm": c, "treatment_arm": t}
                for t, c in (
                    study.PAIRS
                    if revised
                    else (
                        ("equal", "filter"),
                        ("equal", "last"),
                        ("value", "equal"),
                        ("value", "entropy"),
                        ("value", "rerank"),
                    )
                )
            ),
            required_observables=("first", "correct", "fallback", "examined", "cpu_ns"),
            interventions=("partition_weight", "rule_change", "purchase_choice"),
            decision_gates=(
                {
                    "plan_text_digest": digest(
                        (ROOT / f"docs/BALAH/{label}_PLAN.md").read_text(
                            encoding="utf8"
                        )
                    ),
                    **(
                        {
                            "frozen_weights": digest(
                                read(ROOT / "experiments/dia17_weights.json")
                            )
                        }
                        if revised in ("learned", "robust")
                        else {}
                    ),
                    "min_lower_bound_exclusive": 0,
                    "max_control_loss_pp": 2,
                },
            ),
            exposure={
                "public": True,
                "units": "three purchases",
                "binary": "21 replies, 144 guess symbols",
            },
        )
    )
    return json.loads(json.dumps(plan))


def behavior(record):
    return {
        k: v
        for k, v in record.items()
        if k not in ("acquisition_ns", "shared_ns", "arms")
    } | {
        "arms": {
            m: {k: v for k, v in a.items() if k != "cpu_ns"}
            for m, a in record["arms"].items()
        }
    }


def campaign(folder, smoke=False, replay=False, revised=False):
    study, label, _ = VERSIONS[revised]
    require(
        not folder.resolve().is_relative_to(ROOT.resolve()), "keep receipts outside Git"
    )
    require(
        not git(
            "status",
            "--porcelain",
            "--",
            "experiments",
            "anra_v5",
            "gauntlet",
            f"docs/BALAH/{label}_PLAN.md",
        ),
        "commit source first",
    )
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / "plan.json"
    require(path.exists() or (not replay and not any(folder.iterdir())), "missing plan")
    source = (
        read(path)["spec"]["source_commit"]
        if path.exists()
        else git("rev-parse", "HEAD")
    )
    require(
        len(source) == 40 and all(c in "0123456789abcdef" for c in source), "bad source"
    )
    require(
        not git(
            "diff",
            "--name-only",
            source,
            "HEAD",
            "--",
            "experiments",
            "anra_v5",
            "gauntlet",
            f"docs/BALAH/{label}_PLAN.md",
        ),
        "source drift",
    )
    plan = design(source, smoke, revised)
    if path.exists():
        require(plan == read(path), "plan changed")
    else:
        write_json_safe(path, plan)
    blocks = plan["spec"]["blocks"]
    cases = {s: panel(b["block_id"], s) for b in blocks for s in b["seeds"]}
    stage = folder / ("replay" if replay else "execution")
    stage.mkdir(exist_ok=True)
    preflight(cases, stage)
    data = {}
    timings = {"acquisition_ns": 0, "shared_ns": 0, "ranking_ns": 0}
    records = []
    jobs = []
    for b in blocks:
        name = b["block_id"]
        print(name, flush=True)
        data[name] = []
        for s in b["seeds"]:
            shard = folder / f"history-{s}.json"
            require(not replay or shard.exists(), "missing history")
            record = study.trial(cases[s]) | {
                "seed": s,
                "block": name,
                "protocol": plan["protocol_sha256"],
            }
            if shard.exists():
                saved = read(shard)
                require(behavior(saved) == behavior(record), "replay mismatch")
                record = saved
            else:
                write_json_safe(shard, record)
            records.append(digest(behavior(record)))
            for k in ("acquisition_ns", "shared_ns"):
                timings[k] += record[k]
            timings["ranking_ns"] += sum(a["cpu_ns"] for a in record["arms"].values())
            data[name].append(record["arms"])
            jobs.extend(f"{name}-{m}-{s}" for m in study.ARMS)
    require(sorted(jobs) == sorted(j["job_id"] for j in plan["jobs"]), "job mismatch")
    require(len(list(folder.glob("history-*.json"))) == len(cases), "extra histories")
    reports = []
    for mode in study.ARMS:
        outcomes = {
            str(s): row[mode]["first_correct"]
            for b in blocks
            for s, row in zip(b["seeds"], data[b["block_id"]], strict=True)
        }
        reports.append(
            {
                "model_id": mode,
                "device": "cpu",
                "case_outcomes": outcomes,
                "training_metadata": {
                    "n_seeds": len(cases),
                    "attempted_updates": 3 * len(cases),
                    "successful_updates": 3 * len(cases),
                    "effective_batch_size": 1,
                    "unit": "completed purchases including misses",
                },
            }
        )
    report = GauntletBridge.run_v4_stage2_campaign(reports)
    write_json_safe(stage / "stage2.json", report)
    require(
        not report["has_adapter_error"]
        and report["coverage_summary"]["measured"] == 2
        and any(
            v["test_id"] == "G01" and v["status"] == "PASS" for v in report["verdicts"]
        ),
        "stage 2 failed",
    )
    result = (
        {"decision": "SMOKE", "scientifically_complete": False}
        if smoke
        else study.summarize(data)
    )
    result.update(
        source=source,
        jobs=len(jobs),
        protocol=plan["protocol_sha256"],
        history_digest=digest(records),
        timings=timings,
        stage2_counts=report["counts"],
    )
    if replay:
        require(result == read(folder / "report.json"), "report drift")
    else:
        write_json_safe(folder / "report.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--replay", action="store_true")
    version = parser.add_mutually_exclusive_group()
    version.add_argument("--revised", action="store_true")
    version.add_argument("--learned", action="store_true")
    version.add_argument("--robust", action="store_true")
    args = parser.parse_args()
    print(
        {
            k: v
            for k, v in campaign(
                args.folder,
                args.smoke,
                args.replay,
                "robust"
                if args.robust
                else "learned"
                if args.learned
                else args.revised,
            ).items()
            if k != "blocks"
        }
    )
