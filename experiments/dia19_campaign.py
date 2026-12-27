"""DIA-19 registration, raw histories, replay and paired checks."""

import argparse
import json
from pathlib import Path

from anra_v5.palantiri import GauntletBridge as Bridge
from anra_v5.palantiri import write_json_safe
from anra_v5.planthir.compiler import CampaignDesignSpec, compile_campaign_plan
from anra_v5.planthir.native_runtime import audit_serial_vs_batched_parity
from experiments.dia03.active_campaign import ROOT, git, read
from experiments.dia03.active_study import require
from experiments.dia03.loom import digest
from experiments.dia19 import N, effects
from experiments.dia19_study import (
    ARMS,
    BLOCKS,
    MATCH_PAIRS,
    MATCHED,
    PAIRS,
    simulate,
    summarize,
    trial,
    verify,
    world,
)


def design(source, smoke, matched=False):
    arms = MATCHED if matched else ARMS
    blocks = []
    for i, p in enumerate(BLOCKS):
        s = (
            (205000 if matched else 195000) + i * 100
            if smoke
            else (201000 if matched else 191000) + i * 1000
        )
        blocks.append(
            {
                "block_id": p,
                "arms": arms,
                "updates": 2,
                "scale": "symbolic",
                "seeds": list(range(s, s + (8 if smoke else 128))),
            }
        )
    spec = CampaignDesignSpec(
        campaign_id=("BALAH-DIA19D" if matched else "BALAH-DIA19")
        + ("-SMOKE" if smoke else ""),
        source_commit=source,
        question="Can an active learner predict unseen intervention effects?",
        rival="Random probes and a fixed graph suffice.",
        falsifier="Failed registered paired gains or excessive subgroup losses.",
        focus=("core", "measurement", "transfer", "decisions"),
        arms=tuple(
            {
                "arm_id": m,
                "architecture": "causal_tree",
                "optimizer": "none",
                "recipe": m,
            }
            for m in arms
        ),
        blocks=tuple(blocks),
        seeds=tuple(s for b in blocks for s in b["seeds"]),
        contrasts=tuple(
            {"control_arm": b, "treatment_arm": a}
            for a, b in (MATCH_PAIRS if matched else PAIRS)
        ),
        required_observables=("pred", "correct", "source"),
        interventions=("root", "edge", "sensor"),
        decision_gates=(
            {
                "registration": digest(
                    (
                        ROOT
                        / (
                            "docs/BALAH/DIA19D_PLAN.md"
                            if matched
                            else "docs/BALAH/DIA19_PLAN.md"
                        )
                    ).read_text()
                )
            },
        ),
        exposure={"interventions": 2, "unseen": 5},
    )
    return json.loads(json.dumps(compile_campaign_plan(spec)))


def preflight(blocks, stage):
    data = {"train": [], "eval": []}
    serial = []
    batch = []
    for block in blocks:
        for seed in block["seeds"]:
            _, edges, root, _ = world(block["block_id"], seed)
            all_effects = effects(edges)
            for source in range(N):
                serial.append([simulate(edges, source, k) for k in range(N)])
                batch.append(all_effects[source].tolist())
            for k in range(N):
                data["train" if k < 5 else "eval"].append(
                    {
                        "parent_id": f"{seed}/{k}",
                        "facts": {"edges": edges, "root": root, "action": k},
                        "gold": str(simulate(edges, root, k)),
                        "oracle_expected": str(all_effects[root, k]),
                    }
                )
    data["rows"] = data["train"] + data["eval"]
    report = Bridge.run_v4_stage0_preflight(None, dataset=data, fail_fast=True)
    write_json_safe(stage / "stage0.json", report)
    require(
        report["preflight_passed"]
        and not report["has_adapter_error"]
        and report["counts"]["PASS"] == 4,
        "stage0",
    )
    parity = audit_serial_vs_batched_parity(serial, batch, atol=0)
    write_json_safe(stage / "parity.json", parity)
    require(parity["passed"] and serial == batch, "oracle drift")


def run(folder, smoke, replay, matched=False):
    arms = MATCHED if matched else ARMS
    require(not folder.resolve().is_relative_to(ROOT.resolve()), "outside Git only")
    folder.mkdir(exist_ok=replay)
    source = (
        read(folder / "plan.json")["spec"]["source_commit"]
        if replay
        else git("rev-parse", "HEAD")
    )
    scope = (
        "experiments",
        "anra_v5",
        "gauntlet",
        ("docs/BALAH/DIA19D_PLAN.md" if matched else "docs/BALAH/DIA19_PLAN.md"),
    )
    require(
        not git("status", "--porcelain", "--", *scope)
        and not git("diff", "--name-only", source, "HEAD", "--", *scope),
        "source drift",
    )
    plan = design(source, smoke, matched)
    if not replay:
        write_json_safe(folder / "plan.json", plan)
    require(read(folder / "plan.json") == plan, "protocol drift")
    stage = folder / ("replay" if replay else "execution")
    stage.mkdir(exist_ok=True)
    blocks = plan["spec"]["blocks"]
    preflight(blocks, stage)
    rows = []
    jobs = []
    for block in blocks:
        p = block["block_id"]
        print(p, flush=True)
        for seed in block["seeds"]:
            row = trial(p, seed, matched)
            path = folder / f"history-{seed}.json"
            if not replay:
                write_json_safe(path, row)
            saved = read(path)
            require(digest(saved) == digest(row), "replay drift")
            verify(saved, matched)
            rows.append(saved)
            jobs.extend(f"{p}-{m}-{seed}" for m in arms)
    require(sorted(jobs) == sorted(j["job_id"] for j in plan["jobs"]), "scope mismatch")
    reports = [
        {
            "model_id": m,
            "device": "cpu",
            "case_outcomes": {
                str(r["seed"]): r["arms"][m][-1]["pred"][0] == r["gold"][0]
                for r in rows
            },
            "training_metadata": {
                "n_seeds": len(rows),
                "attempted_updates": 2 * len(rows),
                "successful_updates": 2 * len(rows),
                "effective_batch_size": 1,
            },
        }
        for m in arms
    ]
    gate = Bridge.run_v4_stage2_campaign(reports)
    write_json_safe(stage / "stage2.json", gate)
    require(
        not gate["has_adapter_error"]
        and gate["coverage_summary"]["measured"] == 2
        and any(
            v["test_id"] == "G01" and v["status"] == "PASS" for v in gate["verdicts"]
        ),
        "campaign error",
    )
    result = dict(
        summarize(rows, matched),
        source=source,
        jobs=len(jobs),
        stage2=gate["counts"],
        history_digest=digest(rows),
        protocol=plan["protocol_sha256"],
    )
    if not replay:
        write_json_safe(folder / "report.json", result)
    require(result == read(folder / "report.json"), "aggregate drift")
    print(result["history_digest"], result["stage2"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--matched", action="store_true")
    run(**vars(parser.parse_args()))
