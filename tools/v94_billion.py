"""Read-only partial checkpoint audit. Use python -m tools.v94_billion FULL.zip."""

import os

if __name__ == "__main__":
    os.environ["V94_VOLUME"] = "billion"
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch

from experiments.v94 import data_budget as db
from experiments.v94 import delivery, plan, worker

SOURCE = "df5efe94e58f42f071e3af1711cb654f0f635143"


def counts(probe):
    return {
        k: round(v * (1152 if k.endswith("positions") else 96))
        for k, v in db.replay(probe).items()
    }


def audit(path):
    if plan.VOLUME != "billion":
        raise ValueError("Use a fresh BILLION process")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    with ZipFile(path) as z:
        ix = json.loads(z.read("INDEX.json"))
        sessions = [
            json.loads(z.read(n)) for n in z.namelist() if n.startswith("sessions/")
        ]
        canaries = [
            json.loads(z.read(n)) for n in z.namelist() if n.startswith("canaries/")
        ]
    out = {
        "sha256": digest,
        "source": SOURCE,
        "protocol": plan.PROTOCOL,
        "status": ix["status"],
        "failures": ix["failures"],
        "sessions_seconds": [s["elapsed"] for s in sessions],
        "canaries_passed": sum(c["passed"] for c in canaries),
        "jobs": {},
    }
    with TemporaryDirectory() as tmp:
        root = Path(tmp) / "work"
        delivery.restore(path, root, SOURCE)
        for job in plan.JOBS:
            extra = None
            if job.id in ix["active"]:
                slot = root / "jobs" / job.id / ix["active"][job.id]
                state = torch.load(
                    slot / "state.pt", weights_only=True, map_location="cpu"
                )
                history = state["history"]
                if (
                    state["spec"] != worker.identity(job, SOURCE)
                    or state["cursor"] != 2 * len(history)
                    or len(history)
                    != json.loads(
                        (slot / "CHECKPOINT_TYPE_MANIFEST.json").read_bytes()
                    )["global_update"]
                ):
                    raise ValueError("Checkpoint mismatch")
                model, opt = worker.create(job, torch.device("cpu"))
                model.load_state_dict(state["model"])
                opt.load_state_dict(state["optimizer"])
                if not opt.state or not state["rng"] or not state["python_rng"]:
                    raise ValueError("Incomplete resume state")
                runtime = state["runtime"]
                del opt, state
                extra = counts(db.evaluate(model, job.arm, job.seed))
                del model
            elif job.id in ix["completed"]:
                history = json.loads(
                    (root / "receipts" / (job.id + ".json")).read_bytes()
                )["history"]
                runtime = None
            else:
                continue
            n = len(history)
            if not 0 < n <= job.updates or any(
                r["update"] != i
                or r["target_tokens"] != 8192
                or not all(math.isfinite(r[k]) for k in ("loss", "norm", "seconds"))
                for i, r in enumerate(history, 1)
            ):
                raise ValueError("Invalid history")
            probes = {}
            for row in history:
                if "probe" not in row:
                    continue
                probe = row["probe"]
                if (probe["seed"], probe["arm"], probe["tiny"]) != (
                    job.seed,
                    job.arm,
                    False,
                ):
                    raise ValueError("Probe identity")

                step = row["update"]
                probes[step] = {
                    "targets": step * 8192,
                    "loss_last_256": mean(
                        h["loss"] for h in history[step - 256 : step]
                    ),
                    "counts": counts(probe),
                }
            if list(probes) != [i for i in job.probes if i <= n]:
                raise ValueError("Missing probe")
            out["jobs"][job.id] = {
                "runtime": runtime,
                "posthoc_cpu_counts": extra,
                "updates": n,
                "goal": job.updates,
                "targets": n * 8192,
                "trace_targets": n * 1536,
                "train_seconds": sum(r["seconds"] for r in history),
                "loss_last_256": mean(h["loss"] for h in history[-256:]),
                "probes": probes,
            }
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
