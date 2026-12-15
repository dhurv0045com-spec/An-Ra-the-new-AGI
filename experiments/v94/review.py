"""Cold verify separate volumes in isolated Python processes before paired analysis."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

from .analysis import report
from .plan import VOLUMES, jobs


def combine(paths, source):
    seen = set()
    scores = {}
    costs = {}
    for p in paths:
        with ZipFile(p) as z:
            idx = json.loads(z.read("INDEX.json"))
            volume = idx["volume"]
            if volume not in VOLUMES or volume in seen:
                raise ValueError("Unknown or duplicate volume")
            seen.add(volume)
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "from experiments.v94.delivery import verify;from pathlib import Path;import sys;verify(Path(sys.argv[1]),sys.argv[2])",
                    str(p),
                    source,
                ],
                env={**os.environ, "V94_VOLUME": volume},
                check=True,
            )
            for key, value in json.loads(z.read("REPORT.json"))["scores"].items():
                if key in scores:
                    raise ValueError("Duplicate run")
                scores[key] = value
                r = json.loads(z.read(f"receipts/{key}.json"))
                costs[key] = {
                    k: r[k]
                    for k in (
                        "parameters",
                        "exposure",
                        "train_seconds",
                        "gpu_peak_bytes",
                        "optimizer",
                        "replay_microbatches",
                    )
                }
    registered = {j.id for v in VOLUMES for j in jobs(v)}
    return {
        **report(scores),
        "resources": costs,
        "pending": sorted(registered - set(scores)),
        "missing_volumes": sorted(set(VOLUMES) - seen),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("output", type=Path)
    p.add_argument("archives", nargs="+", type=Path)
    a = p.parse_args()
    a.output.write_text(
        json.dumps(
            combine(a.archives, a.source), sort_keys=True, allow_nan=False, indent=2
        )
    )
