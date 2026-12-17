"""Recompute the screen from a Palantiri EVIDENCE archive without loading weights."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from . import custody as c
from .study import JOBS, decide, replay


def verify(path):
    c.p.verify_session_archive(
        path,
        require_sidecar_sha256=False,
        required_members=("SESSION.json", "scores.json", "REPLAY.json"),
    )
    with ZipFile(path) as z, TemporaryDirectory() as td:
        session = json.loads(z.read("SESSION.json"))
        if session["status"] != "SCREEN_COMPLETE" or session["identity"][
            "protocol"
        ] != c.digest(JOBS):
            raise ValueError("Incomplete or foreign screen")
        recorded = json.loads(z.read("scores.json"))
        checks = json.loads(z.read("REPLAY.json"))
        results = {}
        for key, job in JOBS.items():
            dest = Path(td) / (key + ".pred.npz")
            dest.write_bytes(z.read(dest.name))
            rec = json.loads(z.read(key + ".done.json"))
            if (
                rec["checkpoint"] != checks[key]["checkpoint"]
                or c.sha(dest) != checks[key]["predictions"]
                or rec["spec"] != {"identity": session["identity"], "job": job}
                or rec["steps"] != job["steps"]
            ):
                raise ValueError("Broken receipt " + key)
            results[key] = replay(dest)
            if c.digest(results[key]) != checks[key]["replay"]:
                raise ValueError("Replay mismatch " + key)
        decisions = decide(results)
        if (
            results != recorded["metrics"]
            or decisions != recorded["decisions"]
            or decisions != session["decisions"]
        ):
            raise ValueError("Screen differs from raw predictions")
        return decisions


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1])), indent=2))
