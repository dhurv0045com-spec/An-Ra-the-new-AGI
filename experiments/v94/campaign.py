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

from . import data_budget, operators, parents
from .delivery import FULL, PREFIX, export, inspect, restore
from .plan import BY_ID, JOBS, PROTOCOL, SEEDS, VOLUME


def qualify():
    if len(JOBS) != len(BY_ID) or not JOBS:
        raise ValueError("coverage")
    for j in JOBS:
        if j.track == "op" and j.arm not in operators.ARMS:
            raise ValueError(j.id)
        if j.updates and not j.probes and j.track == "op":
            raise ValueError("missing boundary")
    for seed in SEEDS:
        for group in operators.PANELS.values():
            for w in group:
                if [
                    operators._permutation(seed)[x] for x in operators.truth(w)
                ] != operators.labels(w, seed):
                    raise ValueError("map disagreement")
        for i in range(384):
            p, target = data_budget.example(seed, i, True)
            if data_budget.solve(p) != target:
                raise ValueError("oracle")
    return {
        "volume": VOLUME,
        "updates": sum(j.updates for j in JOBS),
        "jobs": len(JOBS),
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
        raise ValueError("Multiple V9.4 archives. Set RESUME_INPUT explicitly.")
    if not matches and any(inputs.rglob(PREFIX + "_ANALYSIS.zip")):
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
    from collections import Counter

    if (
        len(devices) != 2
        or len(set(devices)) != 2
        or Counter(j.id for q in queues for j in q) != Counter(j.id for j in jobs)
    ):
        raise ValueError("Dispatch mismatch")
    for i, device in enumerate(devices):
        queue = queues[i]
        if not queue:
            continue
        cmd = (
            sys.executable,
            "-m",
            "experiments.v94.worker",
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
                    "V94_VOLUME": VOLUME,
                    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                },
                timeout_seconds=max(60.0, deadline - time.time() + 180),
            )
        )
    actual = [key for w in workers for key in w.command[6:]]
    if Counter(actual) != Counter(j.id for j in jobs) or len(set(actual)) != len(
        actual
    ):
        raise ValueError("Duplicate, missing or unplanned worker job")
    receipt = scheduler.run(workers)
    if len(receipt["workers"]) != len(workers):
        raise ValueError("Missing worker status")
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
        if min(shutil.disk_usage(x).free for x in (root, dest)) < 9 * (1 << 30):
            failures.append("Below 9 GiB storage reserve")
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
        if time.time() >= deadline - 180:
            break
        if any(x.track != track for x in JOBS) and track in ("frozen", "memory"):
            export(root, dest, source, failures)
        print(
            "Receipts saved", len(list((root / "receipts").glob("*.json"))), flush=True
        )
    final = export(root, dest, source, failures)
    print(final["status"], len(final["completed"]), failures, flush=True)
    if failures:
        print(
            "Worker failure. Keep PARTIAL and inspect failure receipts before retry.",
            flush=True,
        )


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
    if any(j.parents for j in JOBS):
        path = parents.locate(Path("/kaggle/input"))
        os.environ["V94_PARENTS"] = str(path.resolve())
        if not args.launch:
            print("Verified parent count", parents.check(path))
    if not args.launch:
        print("V9.4 registry and public instrument", len(JOBS), PROTOCOL, qualify())
        return
    budget = int(os.environ.get("PLANTHIR_SESSION_MINUTES", "600"))
    if budget != 600:
        raise ValueError("V9.4 requires a 600 minute session budget")
    deadline = float(os.environ["V94_STARTED"]) + (budget - 25) * 60
    base = Path("/tmp") / f"anra-v94-{head[:12]}-{VOLUME}"
    with run_session(
        base / "invocation",
        {"source": head, "protocol": PROTOCOL},
        resume=(base / "invocation/RUN_IDENTITY.json").exists(),
    ):
        run(
            head,
            base / "work",
            Path("/kaggle/working/V94") / VOLUME,
            Path("/kaggle/input"),
            deadline,
        )


if __name__ == "__main__":
    main()
