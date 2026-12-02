"""Smoke the registered research recipes through the real worker, on disposable tiny weights."""

import tempfile
import time
from pathlib import Path

from .custody import write_json
from .design import bind, registry
from .worker import run_job


def qualify(output=None):
    rows = {}
    with tempfile.TemporaryDirectory() as td:
        for j in registry():
            if j.seed != 7 or j.stage != "S2":
                continue
            spec, _ = bind(j, "pure-ce", "x7-worker-fixture")
            spec.update(scale="tiny", updates=2)
            result = run_job(
                spec, j.id, Path(td), [], "cpu", time.time() + 240, smoke=True
            )
            if result != "COMPLETE":
                raise RuntimeError(f"Worker smoke failed for {j.id}: {result}")
            rows[j.arm] = result
    if output:
        write_json(output, rows)
    return rows


if __name__ == "__main__":
    import sys

    print(qualify(sys.argv[1] if len(sys.argv) > 1 else None))
