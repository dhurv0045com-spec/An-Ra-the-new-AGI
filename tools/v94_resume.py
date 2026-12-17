"""Embedded in the resume-only notebook. Run inside the original pinned checkout."""

import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

PIN = "df5efe94e58f42f071e3af1711cb654f0f635143"
FULL = "ELENDRIL_V94_BILLION_FULL.zip"
GOAL = 122071
FLOOR = {"budget-S50-adamw-701": 75209, "budget-S50-muon_v3-701": 49040}


def discover(inputs):
    hits = []
    for p in inputs.rglob("*"):
        if not p.is_file():
            continue
        if re.fullmatch(
            r"ELENDRIL_V94_BILLION_FULL(?:[ _-]*(?:\(\d+\)|\d+))?\.zip",
            p.name,
            re.IGNORECASE,
        ):
            hits.append(p)
        elif (
            p.name == "INDEX.json"
            and (p.parent / "BUNDLE_MANIFEST.json").is_file()
            and (p.parent / "jobs").is_dir()
            and p.stat().st_size < 1_000_000
            and json.loads(p.read_bytes()).get("volume") == "billion"
        ):
            hits.append(p.parent)
    if len(hits) != 1:
        raise ValueError(
            f"Attach exactly one latest {FULL} or its expanded FULL folder. Found {hits}. No fresh training."
        )
    return hits[0]


def normalize(src, stage):
    if src.is_file() and src.name == FULL:
        return src
    path = stage / FULL
    if src.is_file():
        shutil.copyfile(src, path)
        return path
    manifest = src / "BUNDLE_MANIFEST.json"
    if manifest.stat().st_size > 2_000_000:
        raise ValueError("Oversized manifest")
    names = [f["name"] for f in json.loads(manifest.read_bytes())["files"]] + [
        "BUNDLE_MANIFEST.json"
    ]
    if len(names) != len(set(names)) or len(names) > 5000:
        raise ValueError("Invalid manifest")
    size = 0
    with ZipFile(path, "x") as out:
        for name in names:
            if (
                not name
                or "\\" in name
                or ":" in name
                or ".." in PurePosixPath(name).parts
                or PurePosixPath(name).is_absolute()
            ):
                raise ValueError("Invalid member path")
            p = src / name
            if not p.resolve().is_relative_to(src.resolve()) or not p.is_file():
                raise ValueError("Missing or external member")
            size += p.stat().st_size
            if size > 6 * 2**30:
                raise ValueError("Expanded checkpoint too large")
            out.write(p, name)
    return path


def progress(index, read):
    if (
        index["source"] != PIN
        or index["volume"] != "billion"
        or set(index["registry"]) != set(FLOOR)
    ):
        raise ValueError("Wrong checkpoint lineage")
    done = set(index["completed"])
    if set(index["active"]) != set(FLOOR) - done or set(index["pending"]) != set(
        index["active"]
    ):
        raise ValueError("Missing checkpoint for pending job. No fresh training.")
    result = {}
    for key, minimum in FLOOR.items():
        if key in done:
            result[key] = GOAL
        else:
            slot = index["active"][key]
            n = json.loads(read(f"jobs/{key}/{slot}/CHECKPOINT_TYPE_MANIFEST.json"))[
                "global_update"
            ]
            if not minimum <= n <= GOAL:
                raise ValueError(
                    f"{key} at {n}, expected {minimum} or later. Attach the latest successful FULL."
                )
            result[key] = n
    return result


def monitor(stop, dest):
    file = dest / "GPU_USAGE.csv"
    try:
        with file.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["unix_seconds", "gpu", "utilization_percent", "used_MiB", "total_MiB"]
            )
            sample = 0
            while not stop.is_set():
                lines = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=10,
                ).splitlines()
                for line in lines:
                    writer.writerow(
                        [int(time.time()), *map(str.strip, line.split(","))]
                    )
                f.flush()
                if sample % 10 == 0:
                    print("GPU index, busy %, used MiB, total MiB:", lines, flush=True)
                sample += 1
                stop.wait(30)
    except (OSError, subprocess.SubprocessError) as exc:
        print("Telemetry unavailable:", exc, flush=True)


def prepare(inputs, root, expected):
    import torch

    from experiments.v94 import delivery, plan, worker

    src = discover(inputs)
    print("Checking", src, flush=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp)
        path = normalize(src, stage)
        with ZipFile(path) as archive:
            index = json.loads(archive.read("INDEX.json"))
            before = progress(index, archive.read)
        if not index["pending"]:
            raise ValueError("Already complete. No jobs launched.")
        work = stage / "work"
        delivery.restore(path, work, PIN)
        for j in plan.JOBS:
            if j.id in index["completed"]:
                print(j.id, "already complete, skipping", flush=True)
                continue
            slot = work / "jobs" / j.id / index["active"][j.id]
            state = torch.load(slot / "state.pt", map_location="cpu", weights_only=True)
            n = before[j.id]
            if state["runtime"] != expected:
                raise ValueError(
                    f"Runtime mismatch. Need {state['runtime']}, got {expected}"
                )
            if (
                state["spec"] != worker.identity(j, PIN)
                or state["cursor"] != 2 * n
                or len(state["history"]) != n
                or any(x["update"] != i for i, x in enumerate(state["history"], 1))
                or not state["optimizer"]["state"]
                or not state["rng"]
                or not state["python_rng"]
            ):
                raise ValueError("Invalid recovery state")
            del state
            print(
                j.id,
                "restored",
                n,
                "of",
                GOAL,
                "next",
                n + 1 if n < GOAL else "evaluation",
                flush=True,
            )
        if root.exists():
            raise ValueError("Existing session state. Use a fresh Kaggle session.")
        work.rename(root)
    return before


def session_minutes():
    value = int(os.environ.get("V94_SESSION_MINUTES", "450"))
    if not 30 <= value <= 600:
        raise ValueError("SESSION_MINUTES must be between 30 and 600")
    return value


def launch(campaign):
    # Retain the pinned launcher checks and shorten only the worker deadline.
    os.environ["PLANTHIR_SESSION_MINUTES"] = "600"
    minutes = session_minutes()
    limit = float(os.environ["V94_STARTED"]) + (minutes - 25) * 60
    print("Session target", minutes, "minutes including 25 for delivery", flush=True)
    original = campaign.run

    def bounded(source, root, dest, inputs, deadline):
        return original(source, root, dest, inputs, min(deadline, limit))

    campaign.run = bounded
    try:
        sys.argv = ["campaign", "--source", PIN, "--launch"]
        campaign.main()
    finally:
        campaign.run = original


def main():
    import torch

    from experiments.v9.train import runtime
    from experiments.v94 import campaign, plan

    if (
        plan.VOLUME != "billion"
        or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        != PIN
    ):
        raise RuntimeError("Wrong source or volume")
    session_minutes()
    campaign.hardware()
    expected = runtime(torch.device("cuda:0"))
    if runtime(torch.device("cuda:1")) != expected:
        raise RuntimeError("Mismatched GPUs")
    base = Path("/tmp") / f"anra-v94-{PIN[:12]}-billion"
    dest = Path("/kaggle/working/V94/billion")
    dest.mkdir(parents=True, exist_ok=True)
    if base.exists() or (dest / FULL).exists():
        raise RuntimeError(
            "Use a fresh session with the latest saved FULL. Existing work left untouched."
        )
    if min(shutil.disk_usage(p).free for p in (base.parent, dest)) < 12 * 2**30:
        raise RuntimeError("Insufficient disk for restore and campaign reserve")
    base.mkdir()
    before = prepare(Path("/kaggle/input"), base / "work", expected)
    os.environ.pop("PLANTHIR_RESUME_INPUT", None)
    stop = threading.Event()
    thread = threading.Thread(target=monitor, args=(stop, dest), daemon=True)
    thread.start()
    try:
        launch(campaign)
    finally:
        stop.set()
        thread.join(12)
    with ZipFile(dest / FULL) as z:
        idx = json.loads(z.read("INDEX.json"))
        after = progress(idx, z.read)
    print("BILLION saved", after, flush=True)
    (dest / "RESUME_PROGRESS.json").write_text(
        json.dumps(
            {
                "before": before,
                "after": after,
                "goal": GOAL,
                "session_minutes": session_minutes(),
            },
            indent=2,
        )
    )
    if idx["failures"] or any(
        after[k] <= n and k not in idx["completed"] for k, n in before.items()
    ):
        raise RuntimeError(
            "Resume did not advance every pending model. Keep both archives and inspect failures."
        )


if __name__ == "__main__":
    main()
