"""Run the four matched S50 jobs on one v5e-8 host."""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import jax
import numpy as np

from anra_v5 import palantiri as p
from anra_v5.palantiri import tpu

from . import custody as c
from . import data as d
from . import study as s
from .qualification import qualify


def host_log(*fields, flush=True):
    if any(hasattr(x, "device") for x in fields):
        raise TypeError("log host scalars only")
    print(*fields, flush=flush)


class ShapeGuard(p.XlaCompileGuard):
    # torch_xla cannot own the same chips as the JAX client.
    @staticmethod
    def _live_xla_compile_count():
        return None


def check_replicas(params):
    digests = [hashlib.sha256() for _ in range(jax.local_device_count())]
    for leaf in jax.tree_util.tree_leaves(params):
        for rank, arr in enumerate(np.asarray(leaf)):
            digests[rank].update(np.ascontiguousarray(arr))
    check = p.verify_spmd_weight_parity([h.hexdigest() for h in digests])
    if not check["passed"]:
        raise RuntimeError("SPMD weights diverged")
    return check


def judge(phase, root, output, timeout=None):
    subprocess.run(
        [
            sys.executable,
            "-u",
            "-m",
            "experiments.avendi_y11.judge",
            phase,
            str(root),
            str(output),
        ],
        env=dict(os.environ, JAX_PLATFORMS="cpu", PJRT_DEVICE="CPU"),
        check=True,
        timeout=timeout,
    )


def fit(root, key, identity, orch, deadline, update):
    job = s.JOBS[key]
    spec = {"identity": identity, "job": job}
    seed = job["seed"]
    path = root / (key + ".resume.npz")
    weights = root / (key + ".weights.npz")
    log = root / (key + ".history.json")
    metrics = c.read(log) if log.exists() else []
    tree = s.state(seed)
    step = 0
    if path.exists():
        tree, step = tpu.load(path, tree, spec)
    if not 0 <= step <= s.STEPS:
        raise ValueError("invalid resume cursor")
    metrics = [r for r in metrics if r["step"] <= step]
    state = tpu.replicate(tree)
    del tree
    guard = ShapeGuard(max_post_warmup_compiles=0)
    chips = jax.local_device_count()
    plan_spmd = p.compute_spmd_batch_plan(
        global_effective_batch=d.BATCH,
        num_chips=chips,
        per_chip_microbatch=d.BATCH // chips,
    )
    indices = np.array(
        [
            p.shard_indices_for_ordinal(range(d.BATCH), i, chips, drop_last=True)
            for i in range(chips)
        ]
    )
    if sorted(indices.flatten()) != list(range(d.BATCH)):
        raise ValueError("invalid shard plan")
    parity = check_replicas(state[0])
    c.write(
        root / (key + ".spmd.json"),
        {"plan": plan_spmd, "initial": parity, "cursor": step},
    )
    rate = 1.0
    while step < s.STEPS:
        count = min(8 if not metrics else 256, s.STEPS - step)
        remaining = (deadline - time.monotonic()) / 60
        if remaining <= 46:
            if step:
                tpu.save(path, tpu.host(state), spec, step)
            return None
        chunk = p.SessionJob(key, job["arm"], seed, seed, count, device="tpu")
        plan = orch.admit_slice(
            [chunk],
            measured_seconds_per_update=rate,
            per_job_disk_bytes=1_200_000_000,
            parallel_workers=1,
            outer_remaining_minutes=remaining,
            available_disk_bytes=shutil.disk_usage(root).free,
            export_reserve_bytes=3_500_000_000,
        )
        if key not in plan["admitted_job_ids"]:
            if step:
                tpu.save(path, tpu.host(state), spec, step)
            c.write(root / "admission.json", plan)
            return None
        start = time.monotonic()
        rows = []
        for _ in range(count):
            x = d.batch(seed, step)
            guard.record_step((*indices.shape, x.shape[1], str(x.dtype)))
            state, stats = update(state, x[indices], job["strength"], step)
            rows.append(stats)
            step += 1
            if step % 16 == 0:
                stats.block_until_ready()
            if time.monotonic() >= deadline - 46 * 60:
                break
        stats = np.stack([np.asarray(r) for r in rows])
        if not np.isfinite(stats).all() or not np.all(stats == stats[:, :1, :]):
            raise FloatingPointError("invalid or unsynchronized training metrics")
        elapsed = time.monotonic() - start
        rate = max(elapsed / len(rows), 1e-6)
        loss, answer, norm, lr = map(float, stats.mean(axis=(0, 1)))
        metrics.append(
            {
                "step": step,
                "loss": loss,
                "answer_ce": answer,
                "grad_norm": norm,
                "lr": lr,
                "seconds": elapsed,
                "updates": len(rows),
                "tokens_per_second": d.BATCH * d.LENGTH / rate,
            }
        )
        c.write(log, metrics)
        host_log(
            key,
            step,
            "/",
            s.STEPS,
            "answer CE",
            round(answer, 4),
            "tokens/s",
            int(d.BATCH * d.LENGTH / rate),
            flush=True,
        )
        if (
            step == s.STEPS
            or len(metrics) == 1
            or step // 1024 != (step - len(rows)) // 1024
            or time.monotonic() >= deadline - 46 * 60
        ):
            tpu.save(path, tpu.host(state), spec, step)
        if time.monotonic() >= deadline - 46 * 60 and step < s.STEPS:
            return None
    c.write(
        root / (key + ".parity.json"),
        {"final": check_replicas(state[0]), "shapes": guard.summary()},
    )
    tpu.save(weights, tpu.host(state[0]), spec, step)
    rec = {
        "checkpoint": tpu.sha(weights),
        "spec": spec,
        "steps": step,
        "tokens": step * d.BATCH * d.LENGTH,
        "answer_targets": step * d.BATCH * 8,
        "parameters": s.model.count(),
    }
    c.write(root / (key + ".done.json"), rec)
    path.unlink(missing_ok=True)
    return rec


def run(root, output, source, minutes, resume=None):
    start = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    root.mkdir(parents=True, exist_ok=True)
    identity = {
        "source": source,
        "protocol": c.digest(s.JOBS),
        "hardware": tpu.topology(),
    }
    if resume and not (root / "identity.json").exists():
        c.restore(resume, root, identity)
    if (root / "identity.json").exists() and c.read(root / "identity.json") != identity:
        raise ValueError("foreign working directory")
    c.write(root / "identity.json", identity)
    book = c.register(root, identity)
    orch = p.CampaignOrchestrator(
        campaign_id="avendi_y11",
        source_commit=source,
        work_dir=root / ("runtime-" + str(time.time_ns())),
        max_minutes=minutes,
        reserve_minutes=45.0,
    )
    done = {}
    scored = []
    session = {
        "identity": identity,
        "status": "PARTIAL",
        "promotion_eligible": False,
        "independent_confirmation": False,
    }
    try:
        c.write(
            root / "qualification.json",
            qualify(root / ("public-" + str(time.time_ns()))),
        )
        if shutil.disk_usage(output).free < 5_000_000_000:
            raise OSError("Need 5GB for Y11 outputs and reserve")
        judge("preflight", root, output)
        update = tpu.parallel_step(s.objective, s.STEPS)
        for key, job in s.JOBS.items():
            path = root / (key + ".done.json")
            if path.exists():
                rec = c.read(path)
                if (
                    rec["spec"] != {"identity": identity, "job": job}
                    or rec["steps"] != s.STEPS
                    or tpu.sha(root / (key + ".weights.npz")) != rec["checkpoint"]
                ):
                    raise ValueError("invalid completion " + key)
                done[key] = rec
        for key in s.JOBS:
            if key not in done:
                rec = fit(root, key, identity, orch, start + minutes * 60, update)
                if rec is None:
                    return
                done[key] = rec
        for key, job in s.JOBS.items():
            if time.monotonic() - start > (minutes - 45) * 60:
                return
            params, step = tpu.load(
                root / (key + ".weights.npz"),
                s.model.init(job["seed"]),
                done[key]["spec"],
            )
            if step != s.STEPS:
                raise ValueError("incomplete weights")
            host_log("Cold scoring", key, flush=True)
            s.score(params, root / (key + ".pred.npz"), job)
            scored.append(key)
        if time.monotonic() - start > (minutes - 45) * 60:
            return
        try:
            judge(
                "evaluate",
                root,
                output,
                timeout=max(1, (minutes - 45) * 60 - (time.monotonic() - start)),
            )
        except subprocess.TimeoutExpired:
            session["pending_v4"] = True
            return
        session["v4_pairs"] = [
            c.read(root / f"pair-{seed}.stage2.json")["counts"] for seed in d.SEEDS
        ]
        session["decisions"] = c.audit(root, book, done)
        session["status"] = "SCREEN_COMPLETE"
    except Exception:
        session["status"] = "FAILED"
        c.write(
            root / f"CRASH_RECEIPT-{time.time_ns()}.json",
            {"error": traceback.format_exc()},
        )
        raise
    finally:
        session.update(
            pending=sorted(set(s.JOBS) - set(done)),
            unscored=sorted(set(s.JOBS) - set(scored)),
            elapsed_seconds=time.monotonic() - start,
        )
        c.export(root, output, session)
        print(session, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source", required=True)
    parser.add_argument("--minutes", type=int, default=525)
    parser.add_argument("--resume", type=Path)
    run(**vars(parser.parse_args()))
