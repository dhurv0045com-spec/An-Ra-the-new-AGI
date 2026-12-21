"""Replay native scores and check the v4 custody chain from EVIDENCE without a GPU."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from anra_v5 import palantiri as p

from . import custody as c
from . import rollout, study, training


def verify(path, smoke=False):
    p.verify_session_archive(
        path,
        require_sidecar_sha256=False,
        required_members=(
            "SESSION.json",
            "scores.json",
            "REPLAY.json",
            "stage2.json",
            "GAUNTLET_GPU_SCORECARD.md",
            "GAUNTLET_GPU_SCORECARD.json",
        ),
    )
    jobs = training.registry(smoke)
    with ZipFile(path) as z, TemporaryDirectory() as tmp:

        def read(k):
            return json.loads(z.read(k))

        session = read("SESSION.json")
        identity = session["identity"]
        expected = "FIXTURE_COMPLETE" if smoke else "SCREEN_COMPLETE"
        if (
            session["status"] != expected
            or session["pending"]
            or session["unscored"]
            or identity["protocol"] != c.digest(jobs)
            or identity["smoke"] != smoke
        ):
            raise ValueError("incomplete or foreign screen")
        recorded = read("scores.json")
        checks = read("REPLAY.json")
        feedback = read("rollout.json")
        results = {}
        for key, job in jobs.items():
            rec = read(key + ".done.json")
            live = read(key + ".stage1.json")
            gate = read(key + ".stage0.json")
            sr = read(key + ".score.json")
            if (
                rec["identity"] != identity
                or any(rec[k] != v for k, v in job.items())
                or rec["tokens"] != 128 * job["batch"] * job["steps"]
                or gate["counts"]["PASS"] != 10
                or not gate["passed"]
                or live["has_adapter_error"]
                or len(live["verdicts"]) != 14
                or (not smoke and not live["device"].startswith("cuda"))
                or len(
                    {
                        live["training_metadata"]["checkpoint_sha256"],
                        rec["checkpoint"],
                        sr["checkpoint"],
                        checks[key]["checkpoint"],
                    }
                )
                != 1
            ):
                raise ValueError("broken checkpoint receipt " + key)
            pred = Path(tmp) / (key + ".pred.npz")
            pred.write_bytes(z.read(pred.name))
            if not c.sha(pred) == checks[key]["predictions"] == sr["sha"]:
                raise ValueError("prediction hash " + key)
            results[key] = study.replay(pred, 2 if smoke else 256)
            if c.digest(results[key]) != checks[key]["replay"]:
                raise ValueError("metric mismatch " + key)
            trace = Path(tmp) / (key + ".rollout.npz")
            trace.write_bytes(z.read(trace.name))
            with np.load(trace, allow_pickle=False) as a:
                if (
                    c.sha(trace) != sr["rollout"]
                    or len(a["1_gold"]) != (2 if smoke else 64)
                    or not rollout.replay(a) == feedback[key] == sr["summary"]
                ):
                    raise ValueError("rollout mismatch " + key)
        pairs = read("stage2.json")["per_seed"]
        if pairs != [read(f"pair-{seed}.stage2.json") for seed in (7, 19)] or any(
            r["has_adapter_error"] or len(r["verdicts"]) != 4 for r in pairs
        ):
            raise ValueError("broken campaign comparison")
        decisions = study.decide(results)
        if (
            results != recorded["metrics"]
            or not decisions == recorded["decisions"] == session["decisions"]
        ):
            raise ValueError("decision mismatch")
        return decisions


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1])), indent=2))
