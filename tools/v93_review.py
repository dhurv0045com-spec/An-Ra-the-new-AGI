"""Reproduce the curated V9.3 owner review from the private FULL archive."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from experiments.v93 import calibration, mix
from experiments.v93.delivery import verify
from experiments.v93.plan import JOBS

SOURCE = "2f383cf719a711a720a2ac80d989fa73510070ee"
DIGEST = "527360b363a2fc138624485bdbdef6f2072596030d6637b54cd95b3ef1c16578"


def accurate(seq):
    values = list(seq)
    return math.fsum(values) if any(type(v) is float for v in values) else sum(values)


def check_student(z, j, r):
    import io

    import torch

    from experiments.v92 import decision
    from experiments.v93 import transfer

    m = transfer.wrap(decision.build("value", "S20", j.seed), j.seed)
    state = torch.load(
        io.BytesIO(z.read(f"weights/{j.id}.pt")), map_location="cpu", weights_only=True
    )
    if state["spec"] != r["spec"]:
        raise ValueError(j.id)
    m.load_state_dict(state["model"])
    if transfer.evaluate(m, j.arm, j.seed) != r["result"]:
        raise ValueError("Prediction mismatch " + j.id)


def review(path, neural=False):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DIGEST:
            raise ValueError("Expected the reviewed V9.3 owner archive")
    # Python 3.11 sequential float sums straddle rounding ties. Require exact report equality.
    with (
        patch.object(calibration, "sum", accurate, create=True),
        patch.object(mix, "sum", accurate, create=True),
    ):
        index = verify(path, SOURCE)
    if index["status"] != "COMPLETE":
        raise ValueError("Incomplete owner export")
    with ZipFile(path) as z:

        def read(name):
            return json.loads(z.read(name))

        scores = read("REPORT.json")["scores"]
        runs = {}
        for j in JOBS:
            r = read(f"receipts/{j.id}.json")
            if j.updates:
                with z.open(f"weights/{j.id}.pt") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != r["weights"]:
                        raise ValueError(j.id)
            row = {
                k: r[k]
                for k in ("parameters", "train_seconds", "gpu_peak_bytes", "lane")
            }
            row["updates"] = len(r["history"])
            metrics = scores[j.id]
            if j.track == "calibration":
                metrics = {
                    k: v
                    for k, v in metrics.items()
                    if (
                        k.startswith(("test_", "change_", "calibrated_threshold"))
                        and "confusion" not in k
                    )
                }
            if j.track == "transfer":
                if neural:
                    check_student(z, j, r)
                preds = r["result"]["predictions"]
                # Post hoc. Compare every prediction with every B map at the same input.
                row["mapping_matches"] = {}
                for panel in (
                    "u:0",
                    "primitive:0",
                    *(f"cross_task:{i}" for i in range(4)),
                ):
                    result = preds[panel]
                    counts = []
                    for i in range(4):
                        trained = preds[f"b_fit:{i}"]["targets"]
                        counts.append(
                            sum(
                                a == b
                                for a, b in zip(
                                    result["predictions"], trained, strict=True
                                )
                            )
                        )
                    row["mapping_matches"][panel] = counts
            row["metrics"] = metrics
            runs[j.id] = row
        canaries = [read(k) for k in z.namelist() if k.startswith("canaries/")]
        if not all(r["passed"] for r in canaries):
            raise ValueError("Failed check")
        return {
            "source": SOURCE,
            "sha256": DIGEST,
            "protocol": index["protocol"],
            "session": [read(k) for k in z.namelist() if k.startswith("sessions/")],
            "checks": dict(Counter(c["check"] for c in canaries)),
            "mapping_order": ["UG", "GU", "UU", "UGG"],
            "runs": runs,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--neural", action="store_true")
    args = parser.parse_args()
    data = review(args.archive, args.neural)
    args.output.write_bytes(
        (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    )
