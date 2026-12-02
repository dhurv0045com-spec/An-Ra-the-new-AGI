"""Run the additional registered development fits and evaluate the locked cohort."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

import torch

from learner import atomic_json
from promotion_followup import analyze_retention, analyze_scaling
from register import HERE, build, jid
from full_campaign import fresh_ids


def promotion_report(evidence):
    return {"scaling": analyze_scaling(evidence, "qios", "rope"),
            "retention_vs": {arm: analyze_retention(evidence, "dsr", arm)
                             for arm in ("finetune", "fixed-null")}}


def freeze(evidence, jobs, report):
    """Read development evidence only. A resumed run must reproduce the lock."""
    scaling = report["scaling"]
    retention = list(report["retention_vs"].values())
    gated = False
    for job in jobs:
        if (job["group"] == "R" and job["initialization_seed"] in (7, 19, 41)
                and job["arm"] in ("dsr", "finetune", "fixed-null")):
            receipt = evidence / job["id"] / "receipt.json"
            if receipt.exists() and json.loads(receipt.read_text())["status"] == "GATED_PARENT_COMPETENCE":
                gated = True
    path = evidence / "cohort.json"
    if (scaling["status"] == "INSUFFICIENT_EVIDENCE" or
            (not gated and any(r["status"] == "INSUFFICIENT_EVIDENCE" for r in retention))):
        if path.exists():
            raise ValueError("Frozen cohort lost its supporting development evidence")
        return None
    ids = []
    if scaling["eligible"]:
        # One native confirmation arm. S3 is specified before viewing development scores.
        ids.append(jid("S","qios","S3",7))
    if not gated and all(r["eligible"] for r in retention):
        ids.append(jid("R","dsr","S3",7))
    winners = [j for j in jobs if j["id"] in ids]
    lock = {"winners": ids, "required": sorted(fresh_ids(winners,jobs))}
    if path.exists():
        if json.loads(path.read_text()) != lock:
            raise ValueError("Development decision differs from the frozen cohort")
    else:
        atomic_json(path, lock)
    return lock


def collect(out, minutes):
    jobs = build()["jobs"]
    dev = [j for j in jobs if j["initialization_seed"] in (7, 19, 41)]
    batches = (
        [j for j in dev if j["group"] == "G" and j["arm"] == "qios"],
        [j for j in dev if j["group"] == "R" and j["arm"] in ("dsr", "finetune", "fixed-null")],
        [j for j in dev if j["group"] == "S"],
    )
    devices = torch.cuda.device_count()
    if not devices:
        raise RuntimeError("Select a GPU for the registered development fits")
    cutoff = time.time() + 60 * minutes
    evidence = out / "development"
    evidence.mkdir(parents=True, exist_ok=True)
    commit = json.loads((HERE.parents[1] / "SOURCE_MANIFEST.json").read_text())["implementation"]
    bound = evidence / "implementation.json"
    if bound.exists() and json.loads(bound.read_text())["commit"] != commit:
        raise ValueError("Development directory belongs to a different implementation")
    atomic_json(bound, {"commit": commit})

    def lane_worker(lane, queue):
        for job in queue:
            if time.time() >= cutoff:
                return
            folder = evidence / job["id"]
            receipt = folder / "receipt.json"
            if receipt.exists() and json.loads(receipt.read_text())["status"] in (
                    "COMPLETE", "GATED_PARENT_COMPETENCE"):
                continue
            if job["parent"] and not (evidence / job["parent"] / "acquired.json").exists():
                continue
            # Replay retention from its frozen parent if interrupted. Adaptive optimizer
            # hooks and anchor buffers are reconstructed from the acquisition boundary.
            if job["group"] == "R" and (folder / "latest.json").exists():
                folder.rename(folder.with_name(folder.name + ".partial." + uuid.uuid4().hex))
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(lane))
            print("Training", job["id"], "on GPU", lane, flush=True)
            subprocess.run([sys.executable, __file__, "--out", str(out), "--job", job["id"],
                            "--cutoff", str(cutoff)], env=env, check=True)

    def dispatch(batch):
        with ThreadPoolExecutor(max_workers=devices) as pool:
            futures = [pool.submit(lane_worker, i, batch[i::devices]) for i in range(devices)]
            for future in futures:
                future.result()

    for batch in batches:
        dispatch(batch)
    report = promotion_report(evidence)
    atomic_json(out / "promotion.json", report)
    lock = freeze(evidence, jobs, report)
    if lock:
        required = set(lock["required"])
        cohort = [j for j in jobs if j["id"] in required]
        dispatch([j for j in cohort if not j["parent"]])
        dispatch([j for j in cohort if j["parent"]])
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", choices=("full", "quick"), default="full")
    parser.add_argument("--evidence", type=Path, help="Original extracted campaign evidence with cohort.json")
    parser.add_argument("--minutes", type=int, default=480, choices=range(1,721), metavar="1..720")
    parser.add_argument("--job")
    parser.add_argument("--cutoff", type=float)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    evidence = out / "development"
    if args.job:
        from scientific_worker import run
        job = next(j for j in build()["jobs"] if j["id"] == args.job)
        commit = json.loads((evidence / "implementation.json").read_text())["commit"]
        run(dict(job, followup_curve=job["group"]=="S" and job["initialization_seed"] in (7,19,41)), 0, evidence / job["id"],
            args.cutoff, commit + job["id"])
        return
    if args.profile == "full" and not torch.cuda.is_available():
        raise RuntimeError(
            "No GPU detected (Accelerator is None / CPU-only). "
            "In Kaggle, set Settings -> Accelerator -> GPU T4 x2 (or P100) before running PROFILE='full', "
            "or set PROFILE='quick' for a fast CPU smoke test."
        )
    from causal_followup import run as review
    from mechanism_followup import run
    print(f"[followup] Starting mechanism_followup (profile={args.profile})...", flush=True)
    atomic_json(out / "mechanisms.json", run(args.profile, cache_dir=out / "fits"))
    os.environ["HEXCORE_PANEL_CACHE"] = str(out / "sealed_panels")
    locked = args.evidence or evidence
    if locked.is_file():
        from anra_v5.planthir.archives import verify_session_archive, safe_extract_planthir_archive
        verify_session_archive(locked)
        from learner import digest
        restored = out / ("restored_" + digest(locked)[:16])
        if not (restored / ".extracted").exists():
            safe_extract_planthir_archive(locked, restored)
            (restored / ".extracted").touch()
        locked = restored
    if args.evidence:
        review(locked, out / "prior_campaign_review.json")
    if args.profile == "full":
        print(f"[followup] Starting registered development & cohort collection (minutes={args.minutes})...", flush=True)
        collect(out, args.minutes)
    else:
        atomic_json(out / "promotion.json", promotion_report(evidence))
    print("[followup] Running sealed causal review...", flush=True)
    review(evidence, out / "sealed_review.json")



if __name__ == "__main__":
    main()
