"""Zero-input two-lane Y10 campaign with Palantiri Level-8 DynamicLaneScheduler."""
import argparse
from pathlib import Path
import shutil
import sys
import threading
import time
import traceback
import torch
from anra_v5 import palantiri as p
from . import PROGRAM
from .plan import registry, scope, ledger, digest
from .training import read, write, fit
from .custody import completed, check_cohort, score, finish, export, restore


def lane(root, phase, ids, device, deadline):
    ident = read(root / "identity.json")
    rows = registry(ident["smoke"])
    if phase == "score":
        certificate = read(root / "COHORT.json")
        if certificate["identity"] != ident or set(certificate["checkpoints"]) != set(rows):
            raise ValueError("missing complete-cohort certificate")
    for jid in ids:
        if time.time() >= deadline:
            break
        try:
            row = rows[jid]
            if phase == "fit":
                if fit(row, root, device, ident, deadline) is None:
                    break
            else:
                if certificate["checkpoints"][jid] != read(root / "jobs" / jid / "DONE.json")["model_sha"]:
                    raise ValueError("changed cohort member")
                score(row, root, device)
            print(phase, jid, "complete", flush=True)
        except Exception:
            write(root / "errors" / f"{jid}.json", dict(job=jid, phase=phase, traceback=traceback.format_exc()))
            traceback.print_exc()
            if device.type == "cuda":
                raise


def dispatch(root, out, source, minutes=660, smoke=False, devices=("cuda:0", "cuda:1"), resume=None, inline=False):
    root.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    rows = registry(smoke)
    spec = scope(rows)
    ident = dict(source=source, protocol=spec["protocol"], smoke=smoke)
    if resume and not (root / "identity.json").exists():
        restore(resume, root, ident)
    if (root / "identity.json").exists() and read(root / "identity.json") != ident:
        raise ValueError("source, mode or protocol changed")
    if not smoke and (inline or len(devices) != 2 or not all(d.startswith("cuda:") for d in devices)):
        raise ValueError("full execution requires two isolated GPU workers")
    write(root / "identity.json", ident)
    write(root / "registry.json", dict(scope=spec, rows=rows))
    lock = p.ConfirmLock(root / "confirm.lock.json")
    seal = lock.seal(sorted(rows), source_commit=source, protocol_sha256=ident["protocol"])
    if seal["protocol_sha256"] != ident["protocol"] or seal["source_commit"] != source:
        raise ValueError("foreign seal")
    path = root / "OBLIGATIONS.json"
    book = p.ScientificObligationLedger(path, program=PROGRAM, source_commit=source) if path.exists() else ledger(path, rows, source)
    if (root / "errors").exists():
        (root / "errors").rename(root / f"past-errors-{time.time_ns()}")
    runtime = root / "runtime"

    def scheduler(name):
        return p.CampaignOrchestrator(
            campaign_id="avendi_y10",
            source_commit=source,
            work_dir=runtime / name,
            max_minutes=minutes,
            reserve_minutes=0.0,
        )

    orch = scheduler("validation")
    start = time.time()
    done = completed(root, rows, ident, orch)
    scores_ok = False
    failure = None
    profiles = [read(root / f"profile{i}.json") for i in range(len(devices)) if (root / f"profile{i}.json").exists()]
    if not smoke and len(profiles) != 2:
        raise ValueError("both GPU preflights required")
    try:
        for phase, fraction in (("fit", 0.75), ("score", 0.95)):
            deadline = start + minutes * 60 * fraction
            if phase == "score":
                if len(done) != len(rows):
                    break
                check_cohort(rows, done)
                write(root / "COHORT.json", dict(identity=ident, checkpoints={k: r["model_sha"] for k, r in done.items()}))

            def ready(k):
                if phase == "score":
                    return not all((root / "jobs" / k / (s + ".json")).exists() for s in ("confirm", "transfer"))
                return k not in done and (not rows[k]["parent"] or rows[k]["parent"] in done)

            attempted = set()
            if inline:
                while time.time() < deadline:
                    candidates = [k for k in rows if ready(k) and k not in attempted]
                    if not candidates:
                        break
                    jobs = [
                        p.SessionJob(k, rows[k]["world"], rows[k]["seed"], rows[k]["seed"], rows[k]["updates"] if phase == "fit" else 1)
                        for k in candidates
                    ]
                    rates = {j.job_id: max([pr["arms"][rows[j.job_id]["group"]][phase] for pr in profiles] or [0.01]) for j in jobs}
                    free_bytes = min(shutil.disk_usage(root).free, shutil.disk_usage(out).free)
                    budget = orch.admit_slice(
                        jobs,
                        measured_seconds_per_update=max(rates.values()),
                        per_job_disk_bytes=32 * 2**20,
                        per_job_seconds_per_update=rates,
                        outer_remaining_minutes=max(0.0, (deadline - time.time()) / 60),
                        parallel_workers=len(devices),
                        available_disk_bytes=free_bytes,
                    )
                    admitted = budget["admitted_job_ids"]
                    if not admitted:
                        break
                    groups = [admitted[i :: len(devices)] for i in range(min(len(devices), len(admitted)))]
                    attempted.update(admitted)
                    for ids, dev in zip(groups, devices):
                        lane(root, phase, ids, torch.device(dev), deadline)
                    if phase == "fit":
                        done = completed(root, rows, ident, orch)
                    write(root / "PROGRESS.json", dict(phase=phase, completed=len(done), total=len(rows), attempted=sorted(attempted)))
            else:
                lock_sched = threading.Lock()
                dls = p.DynamicLaneScheduler(
                    coordinator_root=runtime / f"{phase}-dynamic-{time.time_ns()}",
                    max_parallel=len(devices),
                    remap_child_cuda_device=True,
                )

                def _next_job(dev: str, active: set[str]):
                    with lock_sched:
                        if time.time() >= deadline:
                            return None
                        candidates = [k for k in rows if ready(k) and k not in attempted and k not in active]
                        if not candidates:
                            return None
                        jobs = [
                            p.SessionJob(k, rows[k]["world"], rows[k]["seed"], rows[k]["seed"], rows[k]["updates"] if phase == "fit" else 1)
                            for k in candidates
                        ]
                        rates = {j.job_id: max([pr["arms"][rows[j.job_id]["group"]][phase] for pr in profiles] or [0.01]) for j in jobs}
                        free_bytes = min(shutil.disk_usage(root).free, shutil.disk_usage(out).free)
                        budget = orch.admit_slice(
                            jobs,
                            measured_seconds_per_update=max(rates.values()),
                            per_job_disk_bytes=32 * 2**20,
                            per_job_seconds_per_update=rates,
                            outer_remaining_minutes=max(0.0, (deadline - time.time()) / 60),
                            parallel_workers=len(devices),
                            available_disk_bytes=free_bytes,
                        )
                        admitted = budget["admitted_job_ids"]
                        if not admitted:
                            return None
                        pick = admitted[0]
                        attempted.add(pick)
                        worker_lock_root = root / "runtime" / f"{phase}-locks" / pick
                        worker_env = (
                            {"CUDA_VISIBLE_DEVICES": str(dev).split(":", 1)[1]}
                            if str(dev).startswith("cuda:")
                            else {}
                        )
                        print(f"{phase}: {len(done)}/{len(rows)} done; dispatch {pick} -> {dev}", flush=True)
                        return p.WorkerJobSpec(
                            worker_id=pick,
                            work_root=worker_lock_root,
                            command=(
                                sys.executable,
                                "-m",
                                __package__ + ".campaign",
                                "--root",
                                str(root),
                                "--device",
                                dev,
                                "--phase",
                                phase,
                                "--deadline",
                                str(deadline),
                                "--ids",
                                pick,
                            ),
                            device=dev,
                            canary=smoke,
                            env=worker_env,
                        )

                def _on_complete(outcome: dict):
                    nonlocal done
                    jid = outcome["worker_id"]
                    with lock_sched:
                        last = "DONE.json" if phase == "fit" else "transfer.json"
                        if int(outcome.get("exit_code", 0) or 0) != 0:
                            print(
                                f"{phase}: {jid} failed (exit_code={outcome.get('exit_code')}): "
                                f"{(outcome.get('stderr_tail') or '').strip()[-400:]}",
                                flush=True,
                            )
                        if not (root / "jobs" / jid / last).exists() and time.time() < deadline and not (root / "errors" / f"{jid}.json").exists():
                            write(
                                root / "errors" / f"{jid}.json",
                                dict(
                                    job=jid,
                                    phase=phase,
                                    exit_code=outcome.get("exit_code"),
                                    reason="worker exited before receipt",
                                    stderr_tail=outcome.get("stderr_tail", ""),
                                    stdout_tail=outcome.get("stdout_tail", ""),
                                ),
                            )
                        if phase == "fit" and (root / "jobs" / jid / "DONE.json").is_file():
                            done = completed(root, rows, ident, orch)
                        write(root / "PROGRESS.json", dict(phase=phase, completed=len(done), total=len(rows), attempted=sorted(attempted)))

                dls.run_dynamic(devices=devices, next_job_fn=_next_job, on_complete_fn=_on_complete)
                if phase == "fit":
                    done = completed(root, rows, ident, orch)

            if phase == "score" and not any(ready(k) for k in rows):
                if source == read(root / "identity.json")["source"]:
                    if not (root / "COMPLETE.json").exists():
                        finish(root, rows, done, lock, book, ident)
                        write(root / "COMPLETE.json", ident)
                    else:
                        from .custody import rescore

                        if digest(rescore(root, rows, done)) != digest({k: v for k, v in read(root / "scores.json").items() if k != "identity"}):
                            raise ValueError("changed published scores")
                    scores_ok = True
    except BaseException:
        failure = traceback.format_exc()
        write(root / "CRASH.json", dict(traceback=failure))
        raise
    finally:
        errors = {f.stem: read(f) for f in (root / "errors").glob("*.json")}
        unscored = [k for k in rows if not (root / "jobs" / k / "transfer.json").exists()]
        status = ("SMOKE_COMPLETE" if smoke else "TRAINING_AND_SCORING_COMPLETE") if scores_ok else "PARTIAL"
        session = dict(
            identity=ident,
            status=status,
            registered=len(rows),
            completed=sorted(done),
            pending=sorted(set(rows) - set(done)),
            unscored=unscored,
            failed=errors,
            crash=failure,
            blocked=[k for k, j in rows.items() if j["parent"] and j["parent"] not in done],
            confirmation_executed=scores_ok and not smoke,
            elapsed=time.time() - start,
        )
        write(
            root / "LEDGER_STATUS.json",
            book.evaluate_completion(
                completed_job_ids=sorted(done),
                total_registered_jobs=len(rows),
                confirmed_job_ids=sorted(done) if session["confirmation_executed"] else [],
                confirmation_executed=session["confirmation_executed"],
                promotion_eligible=False,
            ),
        )
        export(root, out, session)
        print(status, len(done), "trained,", len(rows) - len(unscored), "scored", flush=True)
    return session


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--source")
    parser.add_argument("--minutes", type=float, default=660)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--phase", choices=("fit", "score"))
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--deadline", type=float)
    a = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device(a.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if a.preflight:
        from .qualification import preflight

        preflight(a.root, device)
    elif a.phase:
        lane(a.root, a.phase, a.ids, device, a.deadline)
    else:
        if not (a.source and a.output):
            parser.error("--source and --output required")
        opts = dict(inline=True, devices=("cpu", "cpu")) if a.smoke else {}
        s = dispatch(a.root.resolve(), a.output.resolve(), a.source, a.minutes, a.smoke, resume=a.resume, **opts)
        if s["failed"]:
            raise RuntimeError("worker failure, see FINAL_STATUS.json")


if __name__ == "__main__":
    main()
