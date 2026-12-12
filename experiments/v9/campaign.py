"""Owner-run V9 campaign. Run one shard or the full sequence under a shared clock."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

import torch

from anra_v5.palantiri import CampaignOrchestrator, write_json_safe
from anra_v5.planthir.scheduler import IndependentWorkerScheduler, WorkerJobSpec
from anra_v5.planthir.execution import run_session
from gauntlet.contracts import canonical_sha256

from .data import training
from .delivery import bind, export, inspect, ledger, NOMINEES, restore
from .evaluation import panel, challenges, random_offers
from .plan import BY_ID, JOBS, PARTS, PROTOCOL, UPDATES, scope
from .scoring import oracle
from .train import load


def qualify():
    if len(BY_ID) != 110 or [len(scope(p)) for p in PARTS] != [35, 35, 20, 20]:
        raise ValueError("Incomplete registry")
    hashes = {}
    for stakes in (False, True):
        for split in ("dev", "validation"):
            items = panel(split, stakes, False)
            hashes[f"{split}-{stakes}"] = canonical_sha256(items)
    challenges(False)
    random_offers(False)
    for schedule in ("S0", "S1", "fixed", "variable"):
        for step in range(12):
            voi, comp = training(41, step, schedule)
            if len(voi) != 4 or len(comp) != 4:
                raise ValueError("Batch size mismatch")
            for row in voi:
                values = oracle(row["prompt"])
                if max(values, key=values.get) != row["target"]:
                    raise ValueError("Training oracle disagreement")
    return hashes


def hardware():
    if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
        raise RuntimeError("Select GPU T4 x2. CPU fallback disabled.")
    names = [torch.cuda.get_device_name(i) for i in range(2)]
    if not all("T4" in n for n in names):
        raise RuntimeError(f"Expected two T4 GPUs, got {names}")
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
    if len(devices) != 2 or len(set(devices)) != 2:
        raise RuntimeError("Ambiguous GPU mapping")
    return devices


def locate(name, inputs, explicit=None):
    if explicit:
        return Path(explicit)
    options = [name]
    if name != "A1":
        options.append(PARTS[PARTS.index(name)-1])
    for choice in options:
        matches = sorted(inputs.rglob(f"ELENDRIL_V9{choice}_FULL.zip"))
        if len(matches) > 1:
            raise ValueError("Multiple matching FULL archives. Set RESUME_INPUT explicitly.")
        if matches:
            return matches[0]
    if name != "A1":
        raise FileNotFoundError(f"Attach {options[1]} FULL or this shard's partial FULL as Kaggle input")
    return None


def lanes(mode, root, session, source, devices, deadline, jobs, plan=None):
    scheduler = IndependentWorkerScheduler(coordinator_root=session/mode, max_parallel=2)
    workers = []
    queues = [[], []]
    costs = [0., 0.]
    for n, j in enumerate(jobs):
        lane = costs.index(min(costs)) if plan else n % 2
        queues[lane].append(j)
        if plan:
            costs[lane] += plan["seconds"][j.id]
    for i, device in enumerate(devices):
        queue = queues[i]
        if not queue:
            continue
        cmd = (sys.executable, "-m", "experiments.v9.worker", mode, str(root), source,
               str(deadline), *(j.id for j in queue))
        workers.append(WorkerJobSpec(f"{mode}-{i}", session/mode/f"lane-{i}", command=cmd,
                       device=f"cuda:{i}", canary=mode=="profile",
                       env={"CUDA_VISIBLE_DEVICES": device, "CUBLAS_WORKSPACE_CONFIG": ":4096:8"},
                       timeout_seconds=max(60., deadline-time.time()+180)))
    receipt = scheduler.run(workers)
    return [r["stderr_tail"] or r["status"] for r in receipt["workers"] if r["exit_code"]]


def admit(root, session, source, pending, slots, profiles, deadline, dest, *, combined=False):
    orchestrator = CampaignOrchestrator(campaign_id="V9", source_commit=source, work_dir=session,
        max_minutes=max(0, (deadline-time.time())/60), reserve_minutes=0, min_disk_bytes=2*1024**3)
    jobs, speed, evaluation = [], {}, {}
    for j in pending:
        profile = profiles[j.signature]
        done = 0
        if j.id in slots:
            done = load(slots[j.id]/"CHECKPOINT_TYPE_MANIFEST.json")["global_update"]
        jobs.append(j.session(max(1, UPDATES-done)))
        speed[j.id] = 1.3*profile["p90"]
        evaluation[j.id] = 1.3*profile["eval_seconds"]+15
    used = sum(p.stat().st_size for p in root.rglob("*.pt"))
    disk = {"S9": 400<<20, "S20": 820<<20}
    reserve = used+(640<<20)
    if combined:
        # Completed fits keep weights only (live and staged ZIP). Two workers
        # can each hold two optimizer generations and an in-flight write.
        disk = {"S9": 84<<20, "S20": 164<<20}
        reserve += (768 if pending[0].scale == "S9" else 1536)<<20
    plan = orchestrator.admit_slice(jobs, measured_seconds_per_update=max(speed.values()),
        per_job_disk_bytes=500<<20, per_job_disk_bytes_by_group=disk,
        per_job_seconds_per_update=speed, per_job_eval_seconds=evaluation, parallel_workers=2,
        available_disk_bytes=min(shutil.disk_usage(root).free, shutil.disk_usage(dest).free),
        export_reserve_bytes=reserve, startup_overhead_seconds=2)
    plan["seconds"] = {j.job_id: 2 + j.updates*speed[j.job_id] + evaluation[j.job_id] for j in jobs}
    return plan


def run(name, source, root, dest, inputs, deadline, *, combined=False):
    devices = hardware()
    dest.mkdir(parents=True, exist_ok=True)
    if not combined and not root.exists():
        archive = locate(name, inputs, os.environ.get("PLANTHIR_RESUME_INPUT"))
        if archive:
            print("Verifying prior FULL", archive, flush=True)
            restore(archive, root, name, source)
    root.mkdir(parents=True, exist_ok=True)
    bind(root, source, False)
    receipts, slots = inspect(root, name, source, combined=combined)
    ledger(root, receipts, None, source)
    pending = [j for j in scope(name) if j.id not in receipts]
    session = root/"sessions"/f"{name}-{uuid4().hex[:12]}"
    session.mkdir(parents=True)
    write_json_safe(session/"PREFLIGHT.json", dict(devices=devices, torch=str(torch.__version__),
                    cuda=torch.version.cuda, panel_hashes=qualify(), protocol=PROTOCOL))
    failures = []
    if pending and time.time() < deadline:
        probes = list({j.signature: j for j in pending}.values())
        if len(probes) == 1:
            probes.append(next(j for j in scope(name) if j.signature != probes[0].signature))
        with TemporaryDirectory(dir=root.parent) as tmp:
            print("Dual T4 canaries", [j.id for j in probes], flush=True)
            failures = lanes("profile", Path(tmp), session, source, devices, deadline, probes)
            profiles = {}
            for j in probes:
                path = Path(tmp)/"receipts"/f"{j.id}.json"
                if not path.exists():
                    failures.append(f"Canary missing for {j.id}")
                    continue
                rec = load(path)
                profiles[j.signature] = {k: rec[k] for k in ("p90", "eval_seconds", "peak_bytes", "physical", "reload_verified")}
                if not rec["reload_verified"] or not rec["profile"]:
                    failures.append("Canary reload failed")
                if rec["peak_bytes"] > .9*torch.cuda.get_device_properties(0).total_memory:
                    failures.append("Insufficient VRAM reserve")
            if len({p["physical"] for p in profiles.values()}) != 2:
                failures.append("Both GPU lanes must pass canaries")
            write_json_safe(session/"CANARIES.json", profiles)
        if not failures:
            plan = admit(root, session, source, pending, slots, profiles, deadline, dest, combined=combined)
            admitted = [BY_ID[j] for j in plan["admitted_job_ids"]]
            print("Admitted", len(admitted), "of", len(pending), flush=True)
            if admitted:
                failures = lanes("chain" if combined else "train", root, session, source, devices,
                                 deadline, admitted, plan)
    receipts, _ = inspect(root, name, source, combined=combined)
    if pending and not failures and not all(j.id in receipts for j in pending):
        print("Incomplete shard. Resume from this FULL before advancing.", flush=True)
    if not failures and name == "B2" and set(receipts) == set(BY_ID) and deadline-time.time() > 180:
        ready = {j.id: receipts[j.id]["digest"] for j in JOBS}
        write_json_safe(root/"CONFIRM_READY.json", ready)
        todo = [j for j in NOMINEES if not (root/"confirmation"/f"{j.id}.json").exists()]
        if todo:
            failures = lanes("confirm", root, session, source, devices, deadline, todo)
    outcome = export(root, dest, name, source, failures=failures, combined=combined)
    print(name, outcome["status"], len(outcome["completed"]), "of 110. Pending:", outcome["pending"])
    if failures:
        print("Worker errors. Keep the verified partial archive:", failures)
    print(outcome["zip_sha256"])
    return outcome


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=(*PARTS, "ALL"), required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--launch", action="store_true")
    args = parser.parse_args()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if head != args.source or subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"]):
        raise RuntimeError("Source pin or working tree mismatch")
    if not args.launch:
        print("V9 registry and public instrument", len(JOBS), PROTOCOL, qualify())
        return
    budget = int(os.environ.get("PLANTHIR_SESSION_MINUTES", "600"))
    if not 60 <= budget <= 660:
        raise ValueError("Expected 60–660 session minutes")
    deadline = float(os.environ["V9_STARTED"]) + (budget-35)*60
    base = Path("/tmp")/f"anra-v9-{args.part}-{head[:12]}"
    dest = Path("/kaggle/working")/("V9" if args.part == "ALL" else f"V9{args.part}")
    with run_session(base/"invocation", dict(source=head, part=args.part, protocol=PROTOCOL),
                     resume=(base/"invocation/RUN_IDENTITY.json").exists()):
        dest.mkdir(parents=True, exist_ok=True)
        if args.part == "ALL":
            from .combined import sequence
            os.environ["V9_PROGRESS_DIR"] = str(dest/"progress")
            return sequence(head, base/"work", dest, Path("/kaggle/input"), deadline, run)
        write_json_safe(dest/"FINAL_STATUS.json", {"status": "RUNNING", "delivery_verified": False})
        run(args.part, head, base/"work", dest, Path("/kaggle/input"), deadline)


if __name__ == "__main__":
    main()
