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

from . import calibration, mix, parents, transfer
from .delivery import FULL, export, inspect, restore
from .plan import BY_ID, FROZEN, JOBS, PROTOCOL, SEEDS, TOP, TRANSFER


def qualify():
    if (
        len(JOBS) != 87
        or len(BY_ID) != len(JOBS)
        or set(TRANSFER) != set(transfer.ARMS)
        or set(FROZEN) != set(calibration.ARMS)
        or {j.arm for j in JOBS if j.track == "mix"} != set(mix.ARMS)
        or {j.arm.removesuffix("_combo") for j in JOBS if j.scale == "S50"} != set(TOP)
    ):
        raise ValueError("Incomplete V9.3 registry")
    if set(transfer._curriculum("catalyst", True)) & {
        w for key, words in transfer.PANELS.items() if key != "b_fit" for w in words
    }:
        raise ValueError("B transfer panel leaked")
    from experiments.v92.operators import TABLES, curriculum

    if TABLES != transfer.TABLES or any(
        transfer._curriculum(a, b) != curriculum("bound_" + a, b)
        for a in ("direct", "catalyst", "hidden")
        for b in (False, True)
    ):
        raise ValueError("Wrong V9.2 operator lineage")
    for seed in SEEDS:
        if (
            len(mix._depth_panel(seed)) != 440
            or len(mix._decision_cases(seed, False)) != 192
        ):
            raise ValueError("Mix panel coverage")
        for split in ("calibration", "test"):
            if len(calibration._worlds(seed, 32, split)) != 128:
                raise ValueError("Frozen coverage")
    return {"updates": sum(j.updates for j in JOBS), "S50": TOP}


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
        raise ValueError("Multiple V9.3 archives. Set RESUME_INPUT explicitly.")
    if not matches and any(inputs.rglob("ELENDRIL_V93_ANALYSIS.zip")):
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
            "experiments.v93.worker",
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
        if scale != "S50":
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
    if not args.launch:
        print("V9.3 registry and public instrument", len(JOBS), PROTOCOL, qualify())
        path = parents.locate(Path("/kaggle/input"))
        print("Verified parent count", parents.check(path))
        return
    path = parents.locate(Path("/kaggle/input"))
    os.environ["V93_PARENTS"] = str(path.resolve())
    budget = int(os.environ.get("PLANTHIR_SESSION_MINUTES", "600"))
    if budget != 600:
        raise ValueError("V9.3 requires a 600 minute session budget")
    deadline = float(os.environ["V93_STARTED"]) + (budget - 25) * 60
    base = Path("/tmp") / f"anra-v93-{head[:12]}"
    with run_session(
        base / "invocation",
        {"source": head, "protocol": PROTOCOL},
        resume=(base / "invocation/RUN_IDENTITY.json").exists(),
    ):
        run(
            head,
            base / "work",
            Path("/kaggle/working/V93"),
            Path("/kaggle/input"),
            deadline,
        )


if __name__ == "__main__":
    main()
