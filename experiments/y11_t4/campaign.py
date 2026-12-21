"""Y11 dual-T4 coordinator. Only the explicit engineering fixture can use CPU."""

import argparse
import shutil
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

import numpy as np
import torch

from anra_v5 import palantiri as p
from experiments.avendi_y11 import mirror, qualification

from . import custody as c
from . import judge, rollout, study
from . import training as t


def topology(smoke):
    if smoke:
        return ["CPU fixture"] * 2
    names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if len(names) != 2 or any("T4" not in name for name in names):
        raise RuntimeError(f"Select GPU T4 x2. Detected {names}")
    return names


def worker(root, phase, key, deadline):
    identity = c.read(root / "identity.json")
    smoke = identity["smoke"]
    job = t.registry(smoke)[key]
    device = torch.device("cpu" if smoke else "cuda:0")
    if not smoke and (
        torch.cuda.device_count() != 1 or "T4" not in torch.cuda.get_device_name(0)
    ):
        raise RuntimeError("worker GPU isolation failed")
    torch.manual_seed(job["seed"])
    if phase == "preflight":
        net = t.build(job, device)
        gate = judge.stage0(net, device, root, key)
        print(key, gate["counts"], flush=True)
    elif phase == "fit":
        if not c.read(root / f"{key}.stage0.json")["passed"]:
            raise RuntimeError("Stage 0 failed")
        t.train(root, key, job, device, identity, deadline)
    elif phase == "score":
        rec = c.read(root / f"{key}.done.json")
        path = root / f"{key}.weights.npz"
        if rec["identity"] != identity or rec["checkpoint"] != c.sha(path):
            raise ValueError("checkpoint mismatch")
        net = mirror.loader(path, device, None, job["strength"])["module"]
        study.score(net, device, root / f"{key}.pred.npz", 2 if smoke else 256)
        summary, arrays = rollout.probe(net, device, 2 if smoke else 64)
        np.savez_compressed(root / f"{key}.rollout.npz", **arrays)
        c.write(
            root / f"{key}.score.json",
            {
                "sha": c.sha(root / f"{key}.pred.npz"),
                "rollout": c.sha(root / f"{key}.rollout.npz"),
                "checkpoint": rec["checkpoint"],
                "summary": summary,
            },
        )
    else:
        raise ValueError(phase)


def dispatch(root, phase, keys, deadline, smoke):
    if not keys:
        return
    lane = p.schedule_dual_t4_waves([{"job_id": k} for k in keys], strategy="fifo")
    specs = []
    runtime = root / f"workers-{phase}-{time.time_ns()}"
    for i, queue in enumerate(lane["worker_queues"]):
        for key in queue:
            cmd = (
                sys.executable,
                "-u",
                "-m",
                "experiments.y11_t4.campaign",
                "--root",
                str(root),
                "--phase",
                phase,
                "--job-id",
                key,
                "--deadline",
                str(deadline),
            )
            specs.append(
                p.WorkerJobSpec(
                    worker_id=key,
                    work_root=runtime / key,
                    command=cmd,
                    canary=smoke,
                    device="cpu" if smoke else f"cuda:{i}",
                    env={
                        "CUDA_VISIBLE_DEVICES": "" if smoke else str(i),
                        "OMP_NUM_THREADS": "2",
                        "MKL_NUM_THREADS": "2",
                        "PYTHONUTF8": "1",
                    },
                    timeout_seconds=max(60, deadline - time.time() + 300),
                )
            )
    p.verify_dispatch_multiset(keys, [(s.worker_id, s.command) for s in specs])
    print(phase, [(s.worker_id, s.device) for s in specs], flush=True)
    scheduler = p.IndependentWorkerScheduler(coordinator_root=runtime, max_parallel=2)
    with ThreadPoolExecutor(max_workers=1) as ex:
        task = ex.submit(scheduler.run, specs)
        while not wait([task], timeout=60).done:
            for k in keys:
                log = root / f"{k}.history.json"
                if log.exists() and phase == "fit":
                    print(k, c.read(log)[-1], flush=True)
                else:
                    print(phase, k, "in progress", flush=True)
        receipt = task.result()
    c.write(root / f"{phase}-{'-'.join(keys)}.json", receipt)
    for r in receipt["workers"]:
        print(r["worker_id"], r["status"], r["stdout_tail"][-400:], flush=True)
        if r["status"] != "SUCCEEDED":
            print(Path(r["log_path"]).read_text(encoding="utf8")[-4000:], flush=True)
    if receipt["status"] != "COMPLETE":
        raise RuntimeError(f"{phase} failed: {receipt['failed_workers']}")


def check(root, jobs, identity):
    done = {}
    scored = []
    for key, job in jobs.items():
        f = root / f"{key}.done.json"
        if not f.exists():
            continue
        r = c.read(f)
        if (
            r["identity"] != identity
            or any(r[k] != v for k, v in job.items())
            or c.sha(root / f"{key}.weights.npz") != r["checkpoint"]
            or c.read(root / f"{key}.stage1.json")["training_metadata"][
                "checkpoint_sha256"
            ]
            != r["checkpoint"]
        ):
            raise ValueError("invalid completed job " + key)
        done[key] = r
        sf = root / f"{key}.score.json"
        if sf.exists():
            sr = c.read(sf)
            if (
                sr["checkpoint"] != r["checkpoint"]
                or sr["sha"] != c.sha(root / f"{key}.pred.npz")
                or sr["rollout"] != c.sha(root / f"{key}.rollout.npz")
            ):
                raise ValueError("prediction receipt mismatch")
            scored.append(key)
    return done, scored


def run(root, output, source, minutes=660, resume=None, smoke=False):
    root = root.resolve()
    output = output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    start = time.time()
    deadline = start + (minutes - 30) * 60
    jobs = t.registry(smoke)
    identity = {
        "source": source,
        "protocol": c.digest(jobs),
        "hardware": topology(smoke),
        "smoke": smoke,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
    }
    if resume and not (root / "identity.json").exists():
        c.restore(resume, root, identity)
    if (root / "identity.json").exists() and c.read(root / "identity.json") != identity:
        raise ValueError("different session identity")
    c.write(root / "identity.json", identity)
    book = c.register(root, identity, jobs)
    session = {
        "identity": identity,
        "status": "PARTIAL",
        "promotion_eligible": False,
        "independent_confirmation": False,
    }
    done, scored = check(root, jobs, identity)
    try:
        if (
            min(shutil.disk_usage(root).free, shutil.disk_usage(output).free)
            < 6_000_000_000
        ):
            raise OSError("Need 6 GB free for snapshots and archives")
        c.write(
            root / "qualification.json",
            qualification.qualify(root / f"public-{time.time_ns()}"),
        )
        # Both hardware lanes see both architectures before any fit.
        waves = [["plain-7", "induction-7"], ["induction-19", "plain-19"]]
        for keys in waves:
            dispatch(root, "preflight", keys, deadline, smoke)
        for keys in waves:
            if time.time() >= deadline:
                return
            dispatch(root, "fit", [k for k in keys if k not in done], deadline, smoke)
            done, scored = check(root, jobs, identity)
            if any(k not in done for k in keys):
                return
        for keys in waves:
            if time.time() >= deadline:
                return
            dispatch(
                root, "score", [k for k in keys if k not in scored], deadline, smoke
            )
            done, scored = check(root, jobs, identity)
        if set(jobs) != set(scored):
            raise RuntimeError("incomplete scoring")
        judge.stage2(root, output, jobs)
        c.write(
            root / "rollout.json",
            {key: c.read(root / f"{key}.score.json")["summary"] for key in jobs},
        )
        session["decisions"] = c.audit(root, book, done, jobs, 2 if smoke else 256)
        session["status"] = "FIXTURE_COMPLETE" if smoke else "SCREEN_COMPLETE"
    except Exception:
        session["status"] = "FAILED"
        c.write(
            root / f"CRASH_RECEIPT-{time.time_ns()}.json",
            {"error": traceback.format_exc()},
        )
        raise
    finally:
        # A sibling may have finished while another worker failed.
        if session["status"] == "FAILED":
            try:
                done, scored = check(root, jobs, identity)
            except (OSError, ValueError, KeyError, TypeError):
                session["receipt_error"] = traceback.format_exc()
        session.update(
            pending=sorted(set(jobs) - set(done)),
            unscored=sorted(set(jobs) - set(scored)),
            elapsed_seconds=time.time() - start,
        )
        c.export(root, output, session)
        print(session, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--phase", choices=("fit", "score", "preflight"))
    parser.add_argument("--job-id")
    parser.add_argument("--deadline", type=float)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--source")
    parser.add_argument("--minutes", type=int, default=660)
    parser.add_argument("--resume", type=Path)
    a = parser.parse_args()
    if a.phase:
        worker(a.root, a.phase, a.job_id, a.deadline)
    else:
        run(a.root, a.output, a.source, a.minutes, a.resume)
