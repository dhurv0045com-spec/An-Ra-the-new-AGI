"""Run registered CPU campaigns independently of the CUDA jobs."""

import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

import torch

from experiments.echo.train import atomic

QUEUE = (
    ("DIA30", "--renewal"),
    ("DIA19", ""),
    ("DIA19D", "--matched"),
    ("DIA20-23", ""),
    ("DIA24", "--drift"),
    ("DIA25", "--reset"),
    ("DIA26-28", "--trust"),
    ("DIA29", "--compact"),
)


def reference(root):
    root.mkdir(parents=True, exist_ok=True)
    fixture = json.loads(Path("conditioned.json").read_text())
    weights = root / "frozen.pt"
    torch.save(
        dict(
            fixture,
            weights={
                k: torch.tensor(v, dtype=torch.float32)
                for k, v in fixture["weights"].items()
            },
        ),
        weights,
    )
    return weights


def run(root, cutoff):
    weights = reference(root)
    state = {}
    for name, flag in QUEUE:
        state[name] = "pending"
    atomic(root / "status.json", state)
    for name, flag in QUEUE:
        if time.monotonic() + 60 >= cutoff:
            break
        series = root / name
        marker = series / "verified.json"
        if marker.exists():
            receipt = json.loads(marker.read_text())
            report = json.loads(
                (series / receipt["run"] / "study/report.json").read_text()
            )
            if report["history_digest"] != receipt["digest"]:
                raise ValueError("late study receipt mismatch")
            state[name] = "replayed"
            atomic(root / "status.json", state)
            continue
        series.mkdir(exist_ok=True)
        folder = series / str(time.time_ns())
        folder.mkdir()
        symbolic = name.startswith("DIA19")
        module = (
            "experiments.dia19_campaign" if symbolic else "experiments.milestone3_run"
        )
        try:
            for size in ("smoke", "study"):
                args = [sys.executable, "-u", "-m", module, str(folder / size)]
                if not symbolic:
                    args.append(str(weights))
                if flag:
                    args.append(flag)
                if size == "smoke":
                    args.append("--smoke")
                for extra in ([], ["--replay"]):
                    remaining = cutoff - time.monotonic()
                    if remaining <= 0:
                        return
                    with (folder / (size + ".log")).open("a") as log:
                        subprocess.run(
                            args + extra,
                            check=True,
                            timeout=remaining,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                        )
            report = json.loads((folder / "study/report.json").read_text())
            atomic(marker, dict(run=folder.name, digest=report["history_digest"]))
            state[name] = "replayed"
            (series / "run.error.json").unlink(missing_ok=True)
        except subprocess.TimeoutExpired:
            state[name] = "interrupted"
        except Exception:
            state[name] = "failed"
            atomic(series / "run.error.json", dict(error=traceback.format_exc()))
        atomic(root / "status.json", state)
        print(name, state[name], flush=True)
    if "failed" in state.values():
        raise SystemExit(1)


if __name__ == "__main__":
    run(Path(sys.argv[1]), float(sys.argv[2]))
