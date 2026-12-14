"""One ten-hour Palantiri session. Timing and storage alone govern replication."""

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

import torch

from anra_v5.palantiri import write_json_safe
from anra_v5.planthir.execution import run_session
from anra_v5.planthir.scheduler import IndependentWorkerScheduler, WorkerJobSpec
from experiments.v9.campaign import hardware

from .decision import make_pairs
from .delivery import FULL, export, inspect, restore
from .operators import certificate
from .plan import BY_ID, JOBS, PROTOCOL, SEEDS


def qualify():
    cert = certificate()
    if len(BY_ID) != len(JOBS) or len(JOBS) != 102 or not all(cert.values()):
        raise ValueError("Registry or identifiability failure")
    for seed in SEEDS:
        for split in ("validation", "confirm"):
            for fresh in (False, True):
                if len(make_pairs(split, fresh, 48, 91000 + seed)) != 192:
                    raise ValueError("Insufficient independent parents")
    return cert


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
        raise ValueError("Multiple V9.2 archives. Set RESUME_INPUT explicitly.")
    if not matches and any(inputs.rglob("ELENDRIL_V9*.zip")):
        raise ValueError("Wrong input. Attach " + FULL + " or start without inputs.")
    return matches[0] if matches else None


def lanes(mode, root, session, source, devices, deadline, jobs):
    scheduler = IndependentWorkerScheduler(
        coordinator_root=session / mode, max_parallel=2
    )
    workers = []
    queues = [[], []]
    positions = {j.id: i for i, j in enumerate(JOBS)}
    for j in jobs:
        # Swap lanes across seed blocks, independent of how many receipts were restored.
        count = sum(
            x.track == j.track and x.scale == j.scale and x.seed == j.seed for x in JOBS
        )
        lane = (positions[j.id] + SEEDS.index(j.seed) * (1 - count % 2)) % 2
        queues[lane].append(j)
    for i, device in enumerate(devices):
        queue = queues[i]
        if not queue:
            continue
        cmd = (
            sys.executable,
            "-m",
            "experiments.v92.worker",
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
                env={
                    "CUDA_VISIBLE_DEVICES": device,
                    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                },
                timeout_seconds=max(60.0, deadline - time.time() + 180),
            )
        )
    receipt = scheduler.run(workers)
    return [
        r["stderr_tail"] or r["status"]
        for r in receipt["workers"]
        if r["status"] != "SUCCEEDED"
    ]


def run(source, root, dest, inputs, deadline):
    devices = hardware()
    path = locate(inputs, dest)
    if not root.exists() and path:
        restore(path, root, source)
    root.mkdir(parents=True, exist_ok=True)
    dest.mkdir(parents=True, exist_ok=True)
    scores, _ = inspect(root, source)
    started = time.time()
    session = root.parent / "scheduler" / uuid4().hex
    failures = []
    for track, scale in dict.fromkeys((j.track, j.scale) for j in JOBS):
        jobs = [
            j
            for j in JOBS
            if (j.track, j.scale) == (track, scale) and j.id not in scores
        ]
        if not jobs:
            continue
        if time.time() > deadline - 180:
            break
        if min(shutil.disk_usage(x).free for x in (root, dest)) < 6 * (1 << 30):
            failures.append("Below 6 GiB storage reserve")
            break
        print("Starting", track, scale, len(jobs), flush=True)
        try:
            failures.extend(
                lanes(track + scale, root, session, source, devices, deadline, jobs)
            )
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            failures.append(repr(exc))
        write_json_safe(
            root / "sessions" / (session.name + ".json"),
            {
                "started": started,
                "elapsed": time.time() - started,
                "devices": devices,
                "torch": str(torch.__version__),
                "cuda": torch.version.cuda,
                "hardware": [torch.cuda.get_device_name(i) for i in range(2)],
                "deadline": deadline,
                "failures": failures,
            },
        )
        if failures or time.time() >= deadline - 180:
            break
        if track == "decision" and scale == "S9":
            export(root, dest, source)
    final = export(root, dest, source, failures)
    print(final["status"], len(final["completed"]), failures, flush=True)
    if failures:
        raise RuntimeError("Partial evidence exported. Worker failure " + str(failures))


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
        print("V9.2 registry and public instrument", len(JOBS), PROTOCOL, qualify())
        return
    budget = int(os.environ.get("PLANTHIR_SESSION_MINUTES", "600"))
    if budget != 600:
        raise ValueError("V9.2 requires a 600 minute session budget")
    deadline = float(os.environ["V92_STARTED"]) + (budget - 25) * 60
    base = Path("/tmp") / f"anra-v92-{head[:12]}"
    with run_session(
        base / "invocation",
        {"source": head, "protocol": PROTOCOL},
        resume=(base / "invocation/RUN_IDENTITY.json").exists(),
    ):
        run(
            head,
            base / "work",
            Path("/kaggle/working/V92"),
            Path("/kaggle/input"),
            deadline,
        )


if __name__ == "__main__":
    main()
