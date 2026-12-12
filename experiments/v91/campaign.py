"""One ten-hour Palantiri session. Timing and storage alone govern replication."""

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import torch

from anra_v5.palantiri import CampaignOrchestrator, write_json_safe
from anra_v5.planthir.execution import run_session
from anra_v5.planthir.scheduler import IndependentWorkerScheduler, WorkerJobSpec
from experiments.v9.campaign import hardware
from experiments.v9.scoring import oracle
from gauntlet.contracts import canonical_sha256

from .data import training
from .delivery import bind, export, inspect, restore
from .evaluation import demo_panel, instrument, references, variants
from .plan import BY_ID, CORE, EXTRA, JOBS, NOMINEES, PROTOCOL, REQUIRED
from .train import identity, load, verified_slot

FULL = "ELENDRIL_V91_FULL.zip"


def qualify():
    if (len(BY_ID), len(CORE), len(NOMINEES), len(EXTRA)) != (110, 80, 25, 30):
        raise ValueError("Invalid V9.1 registry")
    pairs, _, _ = instrument("validation", False)
    for j in (CORE[0], CORE[-1]):
        for step in range(32):
            offers, language = training(j, step)
            if (len(offers), len(language)) != (4, 4):
                raise ValueError("Invalid microbatch")
            for row in offers:
                values = oracle(row["prompt"])
                if max(values, key=values.get) != row["target"]:
                    raise ValueError("Training oracle mismatch")
    return {
        "validation": canonical_sha256(pairs),
        "formats": canonical_sha256(variants("validation", False)),
        "demonstrations": canonical_sha256(demo_panel("validation", False)),
        "heuristic_joint": references("validation", False)["fee"]["joint"],
    }


def locate(inputs, dest):
    explicit = os.environ.get("PLANTHIR_RESUME_INPUT")
    if explicit:
        path = Path(explicit)
        if not path.is_file() or path.name != FULL:
            raise ValueError("Explicit recovery requires " + FULL)
        return path
    if (dest / FULL).is_file():
        return dest / FULL
    matches = list(inputs.rglob(FULL))
    if len(matches) > 1:
        raise ValueError("Multiple V9.1 archives. Set RESUME_INPUT explicitly.")
    if not matches and any(inputs.rglob("ELENDRIL_V9*.zip")):
        raise ValueError("Wrong input. Attach " + FULL + " or start without inputs.")
    return matches[0] if matches else None


def lanes(mode, root, session, source, devices, deadline, jobs, plan=None):
    scheduler = IndependentWorkerScheduler(coordinator_root=session / mode, max_parallel=2)
    workers = []
    queues = [[], []]
    costs = [0.0, 0.0]
    for n, j in enumerate(jobs):
        # Alternate tie-breaks so identical arm order across seeds does not fix GPU identity.
        lane = n % 2
        if plan:
            lane = costs.index(min(costs)) if costs[0] != costs[1] else (n // 2 + j.seed // 2) % 2
        queues[lane].append(j)
        if plan:
            costs[lane] += plan["seconds"][j.id]
    for i, device in enumerate(devices):
        queue = queues[i]
        if not queue:
            continue
        cmd = (
            sys.executable,
            "-m",
            "experiments.v91.worker",
            mode,
            str(root),
            source,
            str(deadline),
            *(j.id for j in queue),
        )
        workers.append(
            WorkerJobSpec(
                f"{mode}-{i}",
                session / mode / f"lane-{i}",
                command=cmd,
                device=f"cuda:{i}",
                canary=mode == "profile",
                env={"CUDA_VISIBLE_DEVICES": device, "CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
                timeout_seconds=max(60.0, deadline - time.time() + 180),
            )
        )
    receipt = scheduler.run(workers)
    return [r["stderr_tail"] or r["status"] for r in receipt["workers"] if r["status"] != "SUCCEEDED"]


def admit(root, dest, session, source, jobs, profiles, seconds, *, free=None):
    """Re-price remaining work after each wave. Truncate a slice, never a fitted endpoint."""
    conductor = CampaignOrchestrator(
        campaign_id="V91",
        source_commit=source,
        work_dir=session,
        max_minutes=max(0.0, seconds / 60),
        reserve_minutes=0,
        min_disk_bytes=512 << 20,
    )
    used = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    available = min(shutil.disk_usage(root).free, shutil.disk_usage(dest).free) if free is None else free
    queue, speed, evaluation = [], {}, {}
    for j in jobs:
        slot = verified_slot(root / "jobs" / j.id, identity(j, source))
        done = load(slot / "CHECKPOINT_TYPE_MANIFEST.json")["global_update"] if slot else 0
        profile = profiles[j.scale]
        speed[j.id] = 1.05 * profile["spu"]
        evaluation[j.id] = profile["eval_seconds"] * 1.4 + 10
        queue.append(j.session(max(1, j.updates - done)))

    def pack(items):
        return conductor.admit_slice(
            items,
            measured_seconds_per_update=max(speed.values()),
            per_job_disk_bytes=192 << 20,
            per_job_disk_bytes_by_group={"S9": 90 << 20, "S20": 180 << 20},
            per_job_seconds_per_update=speed,
            per_job_eval_seconds=evaluation,
            parallel_workers=2,
            available_disk_bytes=available,
            export_reserve_bytes=used + (2 << 30),
            startup_overhead_seconds=2,
        )

    plan = pack(queue)
    # A final pair of time-bounded continuations can save optimizer slots at the soft stop.
    if len(queue) >= 2 and len(plan["admitted_job_ids"]) < 2 and seconds > 180:
        from dataclasses import replace

        clipped = [
            replace(j, updates=max(1, min(j.updates, int((seconds - 120) / speed[j.job_id]))))
            for j in queue[:2]
        ]
        trial = pack(clipped)
        if trial["admitted_count"] > plan["admitted_count"]:
            plan = trial
            plan["time_slice"] = True
    plan["seconds"] = {j.job_id: 2 + j.updates * speed[j.job_id] + evaluation[j.job_id] for j in queue}
    write_json_safe(session / "ADMISSION.json", plan)
    return plan


def canaries(root, session, source, devices, deadline):
    probes = [CORE[1], CORE[31], CORE[24], CORE[3]]
    with TemporaryDirectory(dir=root.parent) as tmp:
        failures = lanes("profile", Path(tmp), session, source, devices, deadline, probes)
        profiles, seen = {}, set()
        for j in probes:
            path = Path(tmp) / "receipts" / f"{j.id}.json"
            if not path.exists():
                failures.append("Missing canary " + j.id)
                continue
            r = load(path)
            seen.add(r["physical"])
            if (
                not r["reload_verified"]
                or not r["profile"]
                or len(r["history"]) != 8
                or r["peak_bytes"] > 0.90 * torch.cuda.get_device_properties(0).total_memory
            ):
                failures.append("Invalid canary " + j.id)
            old = profiles.get(j.scale, {})
            profiles[j.scale] = {
                "spu": max(r["p90"], old.get("spu", 0)),
                "eval_seconds": max(r["eval_seconds"], old.get("eval_seconds", 0)),
            }
            write_json_safe(
                session / f"canary-{j.id}.json",
                {
                    k: r[k]
                    for k in (
                        "spec",
                        "physical",
                        "peak_bytes",
                        "reload_verified",
                        "p90",
                        "eval_seconds",
                        "checkpoint",
                    )
                },
            )
        if seen != set(devices):
            failures.append("Both isolated T4s must pass")
    return profiles, failures


def run(source, root, dest, inputs, deadline):
    devices = hardware()
    dest.mkdir(parents=True, exist_ok=True)
    os.environ["V91_PROGRESS_DIR"] = str(dest / "progress")
    if not root.exists():
        archive = locate(inputs, dest)
        if archive:
            print("Restoring verified FULL", archive, flush=True)
            restore(archive, root, source)
    root.mkdir(parents=True, exist_ok=True)
    bind(root, source, False)
    records, _ = inspect(root, source)
    session = root / "sessions" / uuid4().hex[:12]
    session.mkdir(parents=True)
    write_json_safe(
        session / "PREFLIGHT.json",
        {
            "devices": devices,
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "panels": qualify(),
            "protocol": PROTOCOL,
            "deadline": deadline,
        },
    )
    write_json_safe(dest / "FINAL_STATUS.json", {"status": "RUNNING", "delivery_verified": False})
    print("V9.1 paired GPU canaries and exact reload", flush=True)
    profiles, failures = canaries(root, session, source, devices, deadline)
    reason = "time limit"
    wave = 0
    while not failures and time.time() < deadline:
        pending = [j for j in CORE if j.id not in records]
        folder = session / f"wave-{wave:03d}"
        if not pending:
            ready = {jid: records[jid]["digest"] for jid in REQUIRED}
            write_json_safe(root / "CONFIRM_READY.json", ready)
            todo = [j for j in NOMINEES if not (root / "confirmation" / f"{j.id}.json").exists()]
            if todo:
                print("Locked confirmation", len(todo), flush=True)
                failures = lanes("confirm", root, folder, source, devices, deadline, todo)
                if failures or any(not (root / "confirmation" / f"{j.id}.json").exists() for j in todo):
                    break
                export(root, dest, source, reason="core snapshot")
                write_json_safe(dest / "RUN_STATE.json", {"status": "REPLICATING", "core_saved": True})
            pending = [j for j in EXTRA if j.id not in records]
            if not pending:
                reason = "registry exhausted"
                break
        jobs = [j for j in pending if j.block == pending[0].block][
            : 20 if pending[0].block == "bridge" else 10
        ]
        plan = admit(root, dest, folder, source, jobs, profiles, deadline - time.time())
        admitted = [BY_ID[k] for k in plan["admitted_job_ids"]]
        if not admitted:
            reason = "time or disk reserve"
            break
        print("Wave", wave, "done", len(records), "starting", [j.id for j in admitted], flush=True)
        failures = lanes("chain", root, folder, source, devices, deadline, admitted, plan)
        for j in admitted:
            path = root / "receipts" / f"{j.id}.json"
            if path.is_file():
                r = load(path)
                records[j.id] = r
                profiles[j.scale] = {
                    "spu": sum(h["seconds"] for h in r["history"]) / j.updates,
                    "eval_seconds": r["eval_seconds"],
                }
        if failures:
            break
        if any(j.id not in records for j in admitted):
            reason = "interrupted wave or disk reserve"
            break
        wave += 1
        if len(records) in (20, 50):
            export(root, dest, source, reason="rolling snapshot")
        write_json_safe(
            dest / "RUN_STATE.json",
            {"status": "RUNNING", "completed": len(records), "deadline": deadline, "profiles": profiles},
        )
        if set(records) == REQUIRED:
            records, _ = inspect(root, source)
    final = export(
        root, dest, source, failures=failures, reason="worker failure" if failures else reason
    )
    write_json_safe(dest / "RUN_STATE.json", {"status": final["status"], "completed": len(records)})
    print(final["status"], final["reason"], len(records), failures, flush=True)
    return final


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if head != args.source or subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"]
    ):
        raise RuntimeError("Source pin or working tree mismatch")
    if not args.launch:
        print("V9.1 registry and public instrument", len(JOBS), PROTOCOL, qualify())
        return
    budget = int(os.environ.get("PLANTHIR_SESSION_MINUTES", "600"))
    if budget != 600:
        raise ValueError("V9.1 requires a 600 minute session budget")
    deadline = float(os.environ["V91_STARTED"]) + (budget - 25) * 60
    base = Path("/tmp") / f"anra-v91-{head[:12]}"
    with run_session(
        base / "invocation",
        {"source": head, "protocol": PROTOCOL},
        resume=(base / "invocation/RUN_IDENTITY.json").exists(),
    ):
        run(head, base / "work", Path("/kaggle/working/V91"), Path("/kaggle/input"), deadline)


if __name__ == "__main__":
    main()
