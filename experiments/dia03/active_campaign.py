"""Palantiri custody and Gauntlet for the registered public DIA-12 CPU screen."""

import argparse
import json
import platform
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, process_time

from anra_v5.palantiri import GauntletBridge, export_session_archives, write_json_safe
from anra_v5.planthir.archives import verify_session_archive
from anra_v5.planthir.briefing import diff_planned_vs_resolved_scope
from anra_v5.planthir.compiler import CampaignDesignSpec, compile_campaign_plan
from anra_v5.planthir.native_runtime import audit_serial_vs_batched_parity
from anra_v5.planthir.obligations import (
    ScientificObligation,
    ScientificObligationLedger,
)
from gauntlet.v4.scorecard import write_gpu_scorecard

from .active import Forecast
from .active_audit import score
from .active_report import summarize
from .active_study import (
    ARMS,
    PANELS,
    STARTS,
    arms,
    preflight_data,
    require,
    run,
    world,
)
from .adaptive_groups import AdaptiveGroups
from .loom import digest

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "docs/BALAH/DIA12_PLAN.md"


def compile_plan(source, smoke=False):
    starts = {k: 101 + i * 10 for i, k in enumerate(STARTS)} if smoke else STARTS
    count = 2 if smoke else 64
    blocks = tuple(
        {
            "block_id": name,
            "arms": arms(name),
            "updates": 3,
            "scale": "symbolic",
            "seeds": list(range(starts[regime], starts[regime] + count)),
        }
        for name, (regime, _) in PANELS.items()
    )
    return compile_campaign_plan(
        CampaignDesignSpec(
            campaign_id="BALAH-DIA12-SMOKE" if smoke else "BALAH-DIA12",
            question="Does attainable group uncertainty guide useful example choices?",
            rival="Symbol counts or hit rate alone suffice.",
            falsifier="Under five points gain or a nonpositive lower bound in either recurring panel.",
            source_commit=source,
            focus=("core", "measurement", "transfer", "decisions"),
            arms=tuple(
                {
                    "arm_id": m,
                    "architecture": "DIA10" if m not in ("flat", "episodic") else m,
                    "optimizer": "none",
                    "recipe": m,
                }
                for m in ARMS
            ),
            seeds=tuple(sorted({s for b in blocks for s in b["seeds"]})),
            blocks=blocks,
            contrasts=tuple(
                {"control_arm": m, "treatment_arm": "within"}
                for m in ARMS
                if m != "within"
            ),
            required_observables=("purchases", "predictions", "procedure", "cpu_ns"),
            interventions=("choice", "prior", "write", "grouping", "teacher_interface"),
            decision_gates=(
                {
                    "plan_text_digest": digest(PROTOCOL.read_text(encoding="utf8")),
                    "min_gain_pp": 5,
                    "min_lower_bound_exclusive": 0,
                },
            ),
            exposure={
                "public": True,
                "units": "three purchase opportunities",
                "binary": "21 replies, 144 guess symbols",
                "demo": "24 answer bits",
            },
        )
    )


def histories(plan):
    return {
        seed: world(PANELS[block["block_id"]][0], seed)
        for block in plan["spec"]["blocks"]
        for seed in block["seeds"]
    }


def preflight(cases, root):
    report = GauntletBridge.run_v4_stage0_preflight(
        None, dataset=preflight_data(cases), fail_fast=True
    )
    write_json_safe(root / "stage0.json", report)
    require(
        report["preflight_passed"]
        and not report["has_adapter_error"]
        and report["counts"]["PASS"] == 4,
        "Gauntlet Stage 0 failed or lost coverage",
    )
    serial, batch = [], []
    for case in cases.values():
        ref = AdaptiveGroups(case.prior)
        learner = Forecast(case.prior)
        for x in case.pool:
            serial.append(digest(ref.rank(x, "adaptive")))
            batch.append(digest(learner.predict(x)[0]))
    audit = audit_serial_vs_batched_parity(serial, batch, atol=0)
    write_json_safe(root / "parity.json", audit)
    require(audit["passed"] and serial == batch, "DIA-10 parity failed")
    return report


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def execute(plan, cases, root):
    """One atomic shard per paired history. Resume always passes through cold scoring."""
    for block in plan["spec"]["blocks"]:
        panel = block["block_id"]
        demo = PANELS[panel][1]
        print("Teaching", panel, flush=True)
        for seed in block["seeds"]:
            path = root / "raw" / f"{panel}-{seed}.json"
            if path.exists():
                continue
            rows = {m: run(cases[seed], seed, m, demo) for m in block["arms"]}
            write_json_safe(
                path,
                {
                    "protocol": plan["protocol_sha256"],
                    "panel": panel,
                    "seed": seed,
                    "arms": rows,
                },
                indent=None,
            )


def replay(plan, cases, root):
    expected = {
        f"{b['block_id']}-{s}.json" for b in plan["spec"]["blocks"] for s in b["seeds"]
    }
    require(
        {f.name for f in (root / "raw").glob("*.json")} == expected,
        "missing or extra shard",
    )
    completed, data = [], {}
    for block in plan["spec"]["blocks"]:
        panel = block["block_id"]
        print("Cold replay", panel, flush=True)
        data[panel] = []
        for seed in block["seeds"]:
            record = read(root / "raw" / f"{panel}-{seed}.json")
            require(
                record["protocol"] == plan["protocol_sha256"]
                and record["panel"] == panel
                and record["seed"] == seed,
                "foreign shard",
            )
            require(set(record["arms"]) == set(block["arms"]), "missing or extra arm")
            pair = {}
            for mode in block["arms"]:
                payload = record["arms"][mode]
                require(
                    set(payload) == set(plan["spec"]["required_observables"]),
                    "incomplete arm",
                )
                pair[mode] = score(cases[seed], seed, mode, PANELS[panel][1], payload)
                completed.append(f"{panel}-{mode}-{seed}")
            data[panel].append(pair)
    ids = [j["job_id"] for j in plan["jobs"]]
    audit = diff_planned_vs_resolved_scope({"job_ids": ids}, {"job_ids": completed})
    require(audit["passed"] and sorted(ids) == sorted(completed), "job mismatch")
    return data


def stage2(data, plan, root):
    paired = [
        (seed, pair)
        for b in plan["spec"]["blocks"]
        if b["block_id"] in ("recurring", "repeat")
        for seed, pair in zip(b["seeds"], data[b["block_id"]], strict=True)
    ]
    reports = []
    for mode in ("random", "within"):
        outcomes = {
            str(seed): pair[mode]["trajectory"][-1]["ranks"][0] == 1
            for seed, pair in paired
        }
        require(len(outcomes) == len(paired), "reused seed")
        purchases = sum(len(pair[mode]["choices"]) for _, pair in paired)
        reports.append(
            {
                "model_id": mode,
                "device": "cpu",
                "case_outcomes": outcomes,
                "training_metadata": {
                    "n_seeds": len(paired),
                    "attempted_updates": 3 * len(paired),
                    "successful_updates": purchases,
                    "effective_batch_size": 1,
                    "unit": "completed purchases, including misses",
                },
            }
        )
    report = GauntletBridge.run_v4_stage2_campaign(reports)
    write_json_safe(root / "stage2.json", report)
    require(
        not report["has_adapter_error"] and report["coverage_summary"]["measured"] == 2,
        "Gauntlet Stage 2 adapter or coverage error",
    )
    require(
        any(
            v["test_id"] == "G01" and v["status"] == "PASS" for v in report["verdicts"]
        ),
        "exposure mismatch",
    )
    return report


def deliver(root, plan, dest, smoke):
    src = plan["spec"]["source_commit"]
    common = {
        f: root / f
        for f in (
            "DIA12.json",
            "stage0.json",
            "stage2.json",
            "parity.json",
            "GAUNTLET_GPU_SCORECARD.json",
            "GAUNTLET_GPU_SCORECARD.md",
        )
    }
    common["DIA12_PLAN.md"] = PROTOCOL
    analysis = {
        **common,
        **{f: root / f for f in ("plan.json", "ledger.json", "histories.json")},
    }
    full = {**analysis, **{f"raw/{p.name}": p for p in (root / "raw").glob("*.json")}}
    bundle = export_session_archives(
        root,
        dest,
        prefix="BALAH_DIA12_SMOKE" if smoke else "BALAH_DIA12",
        source_commit=src,
        protocol_sha256=plan["protocol_sha256"],
        status="COMPLETE",
        rescore={"status": "PASS", "scope": "public symbolic replay"},
        summary_files=common,
        analysis_files=analysis,
        full_files=full,
    )
    for key, files in (("summary", common), ("analysis", analysis), ("full", full)):
        receipt = verify_session_archive(
            bundle["archives"][key],
            expected_source_commit=src,
            required_members=list(files),
        )
        require(
            receipt["archive_sha256"] == bundle["archive_sha256"][key],
            "ZIP hash mismatch",
        )
    write_json_safe(dest / "VERIFIED.json", bundle["archive_sha256"])
    return bundle["archive_sha256"]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def campaign(folder, *, smoke=False, replay_only=False):
    start, cpu = monotonic(), process_time()
    require(
        not folder.resolve().is_relative_to(ROOT), "use an external evidence folder"
    )
    root = folder / "receipts"
    root.mkdir(parents=True, exist_ok=True)
    require(
        not (folder / "exports" / "VERIFIED.json").exists() or replay_only,
        "verified results exist, use --replay-only or a new folder",
    )
    plan_path = root / "plan.json"
    source = git("rev-parse", "HEAD")
    if not smoke:
        require(
            not git(
                "status",
                "--porcelain",
                "--",
                "experiments/dia03",
                "anra_v5",
                "gauntlet",
                "docs/BALAH/DIA12_PLAN.md",
            ),
            "commit source before the study",
        )
    if plan_path.exists():
        saved = read(plan_path)
        source = saved["spec"]["source_commit"]
        require(re.fullmatch("[0-9a-f]{40}", source), "invalid source identity")
        require(
            not git(
                "diff",
                "--name-only",
                source,
                "HEAD",
                "--",
                "experiments/dia03",
                "anra_v5",
                "gauntlet",
                "docs/BALAH/DIA12_PLAN.md",
            ),
            "source changed",
        )
    else:
        require(not replay_only and not (root / "raw").exists(), "missing plan")
    # Palantiri's capability catalog includes tuples. Normalize once at the
    # boundary so an unmodified JSON receipt survives a process restart.
    plan = json.loads(json.dumps(compile_plan(source, smoke)))
    if plan_path.exists():
        require(saved == plan, "plan mismatch")
    else:
        write_json_safe(plan_path, plan)
    cases = histories(plan)
    ledger_path = root / "ledger.json"
    if ledger_path.exists():
        require(read(ledger_path)["source_commit"] == source, "ledger source mismatch")
    ledger = ScientificObligationLedger(
        ledger_path, program=plan["spec"]["campaign_id"], source_commit=source
    )
    require(ledger.program == plan["spec"]["campaign_id"], "ledger mismatch")
    if replay_only:
        with TemporaryDirectory() as check:
            preflight(cases, Path(check))
        data = replay(plan, cases, root)
        require(read(root / "histories.json") == data, "score replay mismatch")
        previous = read(root / "DIA12.json")
        require(
            previous["protocol_sha256"] == plan["protocol_sha256"]
            and previous["source"] == source
            and previous["jobs_replayed"] == len(plan["jobs"]),
            "foreign report",
        )
        results = summarize(data, 100 if smoke else 10_000)
        require(all(previous[k] == v for k, v in results.items()), "report mismatch")
        for item in plan["obligations"]:
            key = item["obligation_id"]
            block = next(p for p in PANELS if key == f"OB_BLOCK_{p.upper()}")
            receipt = ledger.obligations[key]
            require(
                receipt.status == "COMPLETED"
                and receipt.resolution_evidence_sha256 == digest(data[block])
                and list(receipt.required_job_ids) == item["required_job_ids"],
                "ledger mismatch",
            )
        print("Replayed", len(plan["jobs"]), "jobs", flush=True)
        return previous
    for item in plan["obligations"]:
        key = item["obligation_id"]
        if key not in ledger.obligations:
            ledger.register(ScientificObligation.from_dict(item))
        require(
            list(ledger.obligations[key].required_job_ids) == item["required_job_ids"],
            "obligation changed",
        )
    require(
        len(ledger.obligations) == len(plan["obligations"]), "unexpected obligation"
    )
    s0 = preflight(cases, root)
    execute(plan, cases, root)
    data = replay(plan, cases, root)
    write_json_safe(root / "histories.json", data, indent=None)
    for item in plan["obligations"]:
        key = item["obligation_id"]
        block = next(p for p in PANELS if key == f"OB_BLOCK_{p.upper()}")
        ledger.transition(
            key,
            "COMPLETED",
            evidence_sha256=digest(data[block]),
            note="All registered histories cold-replayed. Execution only.",
        )
    s2 = stage2(data, plan, root)
    write_gpu_scorecard([s0, s2], root)
    report = summarize(data, 100 if smoke else 10_000)
    report.update(
        {
            "study": plan["spec"]["campaign_id"],
            "source": source,
            "protocol_sha256": plan["protocol_sha256"],
            "jobs_replayed": len(plan["jobs"]),
            "independent_histories": len(cases),
            "paired_panels": len(PANELS),
            "scope": "Public CPU development screen. No neural or sealed confirmation.",
            "scientifically_complete": False,
            "gauntlet": {
                **{
                    f"stage{s['stage']}": {
                        k: s[k] for k in ("counts", "coverage_summary", "warnings")
                    }
                    for s in (s0, s2)
                },
                "stage1": "Unrun. No compatible model or decoder. C01-C07 unmeasured.",
            },
            "resources": {
                "python": platform.python_version(),
                "device": "CPU",
                "invocation_wall_s_before_zip": round(monotonic() - start, 3),
                "invocation_cpu_s_before_zip": round(process_time() - cpu, 3),
            },
        }
    )
    write_json_safe(root / "DIA12.json", report)
    hashes = deliver(root, plan, folder / "exports", smoke)
    print(
        json.dumps(
            {
                "verified": hashes,
                "jobs": len(plan["jobs"]),
                "decision": report["decision"],
                "resources": report["resources"],
                "gauntlet": report["gauntlet"],
            },
            indent=2,
        )
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder",
        type=Path,
        help="new output directory outside Git, or same folder to resume",
    )
    parser.add_argument(
        "--smoke", action="store_true", help="two unrelated pilot seeds per panel"
    )
    parser.add_argument(
        "--replay-only", action="store_true", help="never purchase a new example"
    )
    args = parser.parse_args()
    campaign(args.folder.resolve(), smoke=args.smoke, replay_only=args.replay_only)
