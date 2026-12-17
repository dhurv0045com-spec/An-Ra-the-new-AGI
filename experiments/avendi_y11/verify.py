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
        for arm in ("plain", "induction"):
            gate = json.loads(z.read(arm + ".stage0.json"))
            if (
                gate["counts"].get("PASS") != 10
                or not json.loads(z.read(arm + ".u0000.json"))["passed"]
            ):
                raise ValueError("missing preflight " + arm)
        for seed in (7, 19):
            pair = json.loads(z.read(f"pair-{seed}.stage2.json"))
            if pair["has_adapter_error"] or len(pair["verdicts"]) != 4:
                raise ValueError("incomplete v4 campaign")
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
            v4 = json.loads(z.read(key + ".stage1.json"))
            parity = json.loads(z.read(key + ".parity.json"))
            if (
                v4["has_adapter_error"]
                or len(v4["verdicts"]) != 14
                or v4["training_metadata"]["checkpoint_sha256"] != rec["checkpoint"]
                or not parity["final"]["passed"]
                or parity["shapes"]["post_warmup_new_shapes"]
            ):
                raise ValueError("invalid judge or parity receipt " + key)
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
