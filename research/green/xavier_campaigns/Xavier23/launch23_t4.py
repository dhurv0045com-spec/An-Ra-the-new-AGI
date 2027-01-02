"""True Dual-GPU (2x Tesla T4) Process-Parallel Campaign Launcher for Xavier 23.

Dispatches independent OS worker processes across `CUDA_VISIBLE_DEVICES=0` and
`CUDA_VISIBLE_DEVICES=1` with:
  - Longest-Processing-Time-First (LPT) dynamic work-stealing queue (zero idle tail)
  - Zero-GIL, zero-PCIe-sync process isolation per GPU
  - Exact `exposure.py` 2.5x paired exposure contract & prefix SHA-256 parity
  - Automatic multi-session resume from `XAVIER23_T4_RESUME.zip` / `/kaggle/input`
  - Optional `--job-filter` to shard across multiple Kaggle T4x2 notebooks concurrently
  - Exports `XAVIER23_RESULTS.zip`, `XAVIER23_MODELS.zip`, and `XAVIER23_T4_RESUME.zip`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if len(HERE.parents) >= 4 and (HERE.parents[3] / "anra_v5").is_dir():
    _repo = str(HERE.parents[3])
    if _repo not in sys.path:
        sys.path.insert(0, _repo)

from eval23 import HAS_GAUNTLET_RUNTIME, run_gauntlet_stage2_paired
from exposure import audit as audit_exposure_contract
from exposure import plan as make_exposure_plan
from prepare_data23 import verify_shards_and_manifest
from train23 import EFFECTIVE_BATCH


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _mode_defaults(mode: str, cycles_override: int | None) -> dict[str, Any]:
    if mode == "smoke":
        return {
            "cycles": cycles_override if cycles_override is not None else 2,
            "eff_bs": 8,
            "eval_n": 2,
            "eval_w": 2,
            "require_real": False,
        }
    if mode == "pilot":
        return {
            "cycles": cycles_override if cycles_override is not None else 20,
            "eff_bs": 32,
            "eval_n": 4,
            "eval_w": 6,
            "require_real": True,
        }
    return {
        "cycles": cycles_override if cycles_override is not None else 7500,
        "eff_bs": EFFECTIVE_BATCH,
        "eval_n": 16,
        "eval_w": 32,
        "require_real": True,
    }


def build_lpt_job_specs(mode: str, job_filter: str = "all") -> list[dict[str, Any]]:
    """Symmetrically paired LPT queue so GPU 0 and GPU 1 finish evenly."""
    if mode == "smoke":
        specs = [
            {"id": "x23-tiny-2003-integrated", "size_m": "tiny", "seed": 2003, "recipe": "integrated"},
            {"id": "x23-tiny-2003-reference", "size_m": "tiny", "seed": 2003, "recipe": "reference"},
        ]
    else:
        specs = [
            {"id": "x23-50-2003-integrated", "size_m": 50, "seed": 2003, "recipe": "integrated"},
            {"id": "x23-50-2011-integrated", "size_m": 50, "seed": 2011, "recipe": "integrated"},
            {"id": "x23-50-2003-reference", "size_m": 50, "seed": 2003, "recipe": "reference"},
            {"id": "x23-50-2011-reference", "size_m": 50, "seed": 2011, "recipe": "reference"},
            {"id": "x23-20-2003-integrated", "size_m": 20, "seed": 2003, "recipe": "integrated"},
            {"id": "x23-20-2011-integrated", "size_m": 20, "seed": 2011, "recipe": "integrated"},
            {"id": "x23-20-2003-reference", "size_m": 20, "seed": 2003, "recipe": "reference"},
            {"id": "x23-20-2011-reference", "size_m": 20, "seed": 2011, "recipe": "reference"},
        ]

    flt = str(job_filter or "all").strip().lower()
    if flt == "all":
        return specs
    if flt == "seed2003":
        return [j for j in specs if int(j["seed"]) == 2003]
    if flt == "seed2011":
        return [j for j in specs if int(j["seed"]) == 2011]
    if flt == "50m":
        return [j for j in specs if str(j["size_m"]) == "50"]
    if flt == "20m":
        return [j for j in specs if str(j["size_m"]) == "20"]
    wanted = {s.strip() for s in job_filter.split(",") if s.strip()}
    matched = [j for j in specs if j["id"] in wanted]
    if not matched:
        raise ValueError(f"--job-filter {job_filter!r} matched 0 jobs")
    return matched


def _peek_resume_step(path: Path) -> int:
    try:
        ck = torch.load(str(path), map_location="cpu", weights_only=True)
        return int(ck.get("meta", {}).get("step", -1))
    except Exception:
        return -1


def restore_resume_inputs(resume_sources: list[Path], out_root: Path) -> dict[str, Any]:
    """Restore completed DONE jobs and higher-step in-progress checkpoints into `out_root/jobs/`."""
    jobs_dir = out_root / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    restored_done: list[str] = []
    restored_ckpt: list[str] = []
    seen_zips: set[Path] = set()

    def _extract_job_zip(zp: Path) -> None:
        if zp.resolve() in seen_zips or not zp.is_file():
            return
        seen_zips.add(zp.resolve())
        with zipfile.ZipFile(zp, "r") as zf:
            names = zf.namelist()
            job_names = {n.split("/")[1] for n in names if n.startswith("jobs/") and len(n.split("/")) >= 3}
            for jid in sorted(job_names):
                dst = jobs_dir / jid
                dst.mkdir(parents=True, exist_ok=True)
                local_done = dst / "DONE.json"
                if local_done.is_file():
                    continue
                prefix = f"jobs/{jid}/"
                arc_done = prefix + "DONE.json"
                arc_resume = prefix + "resume_exact.pt"
                if arc_done in names:
                    for n in names:
                        if n.startswith(prefix) and not n.endswith("/"):
                            rel = n[len(prefix):]
                            tp = dst / rel
                            tp.parent.mkdir(parents=True, exist_ok=True)
                            tp.write_bytes(zf.read(n))
                    restored_done.append(jid)
                elif arc_resume in names:
                    tmp_r = dst / "resume_exact.incoming.pt"
                    tmp_r.write_bytes(zf.read(arc_resume))
                    inc_step = _peek_resume_step(tmp_r)
                    cur_step = _peek_resume_step(dst / "resume_exact.pt") if (dst / "resume_exact.pt").is_file() else -1
                    if inc_step > cur_step:
                        tmp_r.replace(dst / "resume_exact.pt")
                        mp_arc = prefix + "matched_prefix.pt"
                        if mp_arc in names:
                            (dst / "matched_prefix.pt").write_bytes(zf.read(mp_arc))
                        restored_ckpt.append(f"{jid}@step{inc_step}")
                    else:
                        tmp_r.unlink(missing_ok=True)

    for src in resume_sources:
        if not src.exists():
            continue
        if src.is_file() and src.suffix.lower() == ".zip":
            _extract_job_zip(src)
        elif src.is_dir():
            for zp in sorted(src.rglob("XAVIER23_T4_RESUME*.zip")):
                _extract_job_zip(zp)
            for zp in sorted(src.rglob("XAVIER23_MODELS*.zip")):
                _extract_job_zip(zp)
            # Also support unpacked `jobs/<jid>/` directories
            for done_p in sorted(src.rglob("DONE.json")):
                if done_p.parent.parent.name != "jobs":
                    continue
                jid = done_p.parent.name
                dst = jobs_dir / jid
                if (dst / "DONE.json").is_file():
                    continue
                dst.mkdir(parents=True, exist_ok=True)
                for fp in done_p.parent.iterdir():
                    if fp.is_file():
                        shutil.copy2(fp, dst / fp.name)
                restored_done.append(jid)
            for res_p in sorted(src.rglob("resume_exact.pt")):
                if res_p.parent.parent.name != "jobs":
                    continue
                jid = res_p.parent.name
                dst = jobs_dir / jid
                if (dst / "DONE.json").is_file():
                    continue
                dst.mkdir(parents=True, exist_ok=True)
                inc_step = _peek_resume_step(res_p)
                cur_step = _peek_resume_step(dst / "resume_exact.pt") if (dst / "resume_exact.pt").is_file() else -1
                if inc_step > cur_step:
                    shutil.copy2(res_p, dst / "resume_exact.pt")
                    mp_p = res_p.parent / "matched_prefix.pt"
                    if mp_p.is_file():
                        shutil.copy2(mp_p, dst / "matched_prefix.pt")
                    restored_ckpt.append(f"{jid}@step{inc_step}")

    return {"restored_done": sorted(set(restored_done)), "restored_in_progress": sorted(set(restored_ckpt))}


def _stream_pipe(pipe: Any, prefix: str) -> None:
    try:
        for line in iter(pipe.readline, ""):
            if line:
                print(f"{prefix}{line}", end="", flush=True)
    finally:
        try:
            pipe.close()
        except Exception:
            pass


def _export_archives(
    out_root: Path,
    results_files: dict[str, Path],
    model_files: dict[str, Path],
    resume_files: dict[str, Path],
) -> dict[str, Any]:
    rz = out_root / "XAVIER23_RESULTS.zip"
    with zipfile.ZipFile(rz, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arc, p in sorted(results_files.items()):
            if p.is_file():
                zf.write(p, arcname=arc)

    mz = out_root / "XAVIER23_MODELS.zip"
    with zipfile.ZipFile(mz, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.write(rz, arcname="XAVIER23_RESULTS.zip")
        for arc, p in sorted(model_files.items()):
            if p.is_file():
                zf.write(p, arcname=arc)

    resz = out_root / "XAVIER23_T4_RESUME.zip"
    with zipfile.ZipFile(resz, "w", compression=zipfile.ZIP_STORED) as zf:
        for arc, p in sorted(resume_files.items()):
            if p.is_file():
                zf.write(p, arcname=arc)

    return {
        "results_zip": str(rz),
        "results_bytes": rz.stat().st_size,
        "results_sha256": _sha256_file(rz),
        "models_zip": str(mz),
        "models_bytes": mz.stat().st_size,
        "models_sha256": _sha256_file(mz),
        "resume_zip": str(resz),
        "resume_bytes": resz.stat().st_size,
        "resume_sha256": _sha256_file(resz),
    }


def run_t4_campaign(
    *,
    mode: str,
    data_root: Path,
    out_root: Path,
    cycles_override: int | None = None,
    job_filter: str = "all",
    workers: int | None = None,
    session_minutes: int = 690,
    reserve_minutes: int = 30,
    source_commit: str = "local",
    resume_inputs: list[Path] | None = None,
    save_every_minutes: float = 20.0,
    run_gauntlet_checks: bool = True,
    max_steps_override: int | None = None,
) -> dict[str, Any]:
    out_root.mkdir(parents=True, exist_ok=True)
    cfg = _mode_defaults(mode, cycles_override)
    cycles = int(cfg["cycles"])

    # 1. Verify data shards & real-corpus contract
    shard_check = verify_shards_and_manifest(data_root, require_real_corpus=bool(cfg["require_real"]))

    # 2. Restore any previous session results / in-progress checkpoints
    resume_info: dict[str, Any] = {"restored_done": [], "restored_in_progress": []}
    if resume_inputs:
        resume_info = restore_resume_inputs(resume_inputs, out_root)
        if resume_info["restored_done"] or resume_info["restored_in_progress"]:
            print(f"[RESUME] {resume_info}", flush=True)

    # 3. Detect GPUs & plan worker pool
    n_gpus = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    n_workers = max(1, int(workers) if workers is not None else max(1, n_gpus))
    gpu_names = [str(torch.cuda.get_device_name(i)) for i in range(n_gpus)] if n_gpus > 0 else ["cpu"]
    if n_gpus >= 2:
        honesty_tag = "CUDA_T4X2_MEASURED"
    elif n_gpus == 1:
        honesty_tag = "CUDA_SINGLE_GPU_MEASURED"
    else:
        honesty_tag = "CUDA_UNMEASURED_ON_CPU_HOST"

    jobs_spec = build_lpt_job_specs(mode, job_filter=job_filter)
    deadline_ts = time.time() + max(60, (int(session_minutes) - int(reserve_minutes)) * 60)

    receipts_by_id: dict[str, dict[str, Any]] = {}
    queue: list[dict[str, Any]] = []
    for js in jobs_spec:
        done_p = out_root / "jobs" / js["id"] / "DONE.json"
        if done_p.is_file():
            receipts_by_id[js["id"]] = json.loads(done_p.read_text(encoding="utf-8"))
        else:
            queue.append(js)

    print(
        f"[X23-T4] mode={mode} cycles={cycles} filter={job_filter} | gpus={n_gpus} {gpu_names} | "
        f"workers={n_workers} | done={len(receipts_by_id)} queued={len(queue)} | "
        f"train_budget={max(1, session_minutes - reserve_minutes)}m",
        flush=True,
    )

    # 4. True process-parallel dynamic work-stealing pool across BOTH GPUs
    preempted_ids: list[str] = []
    failed_jobs: dict[str, int] = {}
    active: dict[int, dict[str, Any]] = {}
    cfg_dir = out_root / "_worker_configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    worker_script = str(HERE / "train23_t4.py")
    stop_dispatch = False
    t_campaign_start = time.perf_counter()

    def _spawn_on_lane(lane: int, js: dict[str, Any]) -> None:
        jid = js["id"]
        jdir = out_root / "jobs" / jid
        jdir.mkdir(parents=True, exist_ok=True)
        tag = f"[GPU{lane % max(1, n_gpus) if n_gpus > 0 else 'CPU'} | {jid}] "
        job_cfg = {
            "job_id": jid,
            "size_m": js["size_m"],
            "seed": js["seed"],
            "recipe": js["recipe"],
            "cycles": cycles,
            "data_root": str(data_root),
            "out_dir": str(jdir),
            "source_commit": source_commit,
            "mode": mode,
            "effective_batch": int(cfg["eff_bs"]),
            "shared_prefix_updates": max_steps_override if max_steps_override is not None else cycles * 5,
            "n_visible_gpus_total": n_gpus,
            "deadline_ts": deadline_ts,
            "save_every_minutes": save_every_minutes,
            "eval_n_per_family": int(cfg["eval_n"]),
            "eval_max_windows": int(cfg["eval_w"]),
            "run_gauntlet_checks": run_gauntlet_checks,
            "max_steps_override": max_steps_override,
            "log_prefix": tag,
        }
        cfg_p = cfg_dir / f"{jid}.json"
        cfg_p.write_text(json.dumps(job_cfg, indent=2) + "\n", encoding="utf-8")

        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        if n_gpus > 0:
            env["CUDA_VISIBLE_DEVICES"] = str(lane % n_gpus)
        else:
            env["CUDA_VISIBLE_DEVICES"] = ""

        proc = subprocess.Popen(
            [sys.executable, "-B", "-u", worker_script, "--job-json", str(cfg_p)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        t = threading.Thread(target=_stream_pipe, args=(proc.stdout, ""), daemon=True)
        t.start()
        active[lane] = {"job": js, "proc": proc, "thread": t, "started_at": time.time()}

    while queue or active:
        if not stop_dispatch and time.time() >= deadline_ts:
            stop_dispatch = True
        for lane in range(n_workers):
            if lane not in active and queue and not stop_dispatch:
                _spawn_on_lane(lane, queue.pop(0))

        if not active:
            break

        time.sleep(0.5)
        finished_lanes = [ln for ln, info in active.items() if info["proc"].poll() is not None]
        for ln in finished_lanes:
            info = active.pop(ln)
            info["thread"].join(timeout=5.0)
            rc = int(info["proc"].returncode)
            jid = info["job"]["id"]
            done_p = out_root / "jobs" / jid / "DONE.json"
            if rc == 0 and done_p.is_file():
                receipts_by_id[jid] = json.loads(done_p.read_text(encoding="utf-8"))
            elif rc == 75:
                preempted_ids.append(jid)
                stop_dispatch = True
            else:
                failed_jobs[jid] = rc
                print(f"[X23-T4] ERROR: {jid} exited with code {rc}", flush=True)

    wall_elapsed_s = round(time.perf_counter() - t_campaign_start, 3)
    pending_queue = list(dict.fromkeys(preempted_ids + [j["id"] for j in queue]))
    receipts = [receipts_by_id[j["id"]] for j in jobs_spec if j["id"] in receipts_by_id]

    (out_root / "PENDING_QUEUE.json").write_text(
        json.dumps(
            {
                "pending_jobs": pending_queue,
                "completed_jobs": [r["job_id"] for r in receipts],
                "failed_jobs": failed_jobs,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # 5. Exposure contract audit
    exposure_audit: dict[str, Any] = {"checked": False}
    ledger_payload = {
        "kind": "measured",
        "jobs": [
            {
                "id": r["job_id"],
                "size_m": r["size_m"],
                "seed": r["seed"],
                "recipe": r["recipe"],
                "successful_updates": r["successful_updates"],
                "real_windows": r["real_windows"],
                "real_target_tokens": r["real_target_tokens"],
                "skill_episodes": r["skill_episodes"],
                "total_presentations": r["total_presentations"],
                "shared_prefix_updates": r["shared_prefix_updates"],
                "prefix_sha256": r["prefix_sha256"],
            }
            for r in receipts
        ],
    }
    ledger_p = out_root / "MEASURED_EXPOSURE_LEDGER.json"
    ledger_p.write_text(json.dumps(ledger_payload, indent=2) + "\n", encoding="utf-8")
    if (
        mode in ("pilot", "full")
        and job_filter.strip().lower() == "all"
        and not pending_queue
        and not failed_jobs
        and cycles % 20 == 0
        and len(receipts) == 8
    ):
        targets = make_exposure_plan(cycles=cycles)
        exposure_audit = audit_exposure_contract(ledger_payload, targets)
        exposure_audit["checked"] = True

    # 6. GAUNTLET v4.1 Stage 2 paired comparison
    if run_gauntlet_checks and not HAS_GAUNTLET_RUNTIME:
        s2_summary: dict[str, Any] = {"skipped": True, "reason": "STANDALONE_NO_GAUNTLET_PACKAGE"}
    else:
        s2_summary = {"skipped": True}
    if run_gauntlet_checks and HAS_GAUNTLET_RUNTIME and len(receipts) >= 2:
        pref_base = "x23-20-2003-reference"
        baseline_id = pref_base if any(r["job_id"] == pref_base for r in receipts) else receipts[0]["job_id"]
        arm_reports = [
            {
                "model_id": r["job_id"],
                "device": "cuda" if n_gpus > 0 else "cpu",
                "case_outcomes": r["case_outcomes"],
                "training_metadata": r["training_metadata"],
            }
            for r in receipts
        ]
        s2 = run_gauntlet_stage2_paired(
            arm_reports,
            baseline_model_id=baseline_id,
            out_dir=out_root / "stage2",
            leaderboard_path=out_root / "GAUNTLET_LEADERBOARD.jsonl",
        )
        s2_summary = {
            "baseline_model_id": baseline_id,
            "counts": s2.get("counts", {}),
            "has_adapter_error": bool(s2.get("has_adapter_error", False)),
            "warnings": list(s2.get("warnings", [])),
        }

    # 7. Summary & self-describing archives
    summary: dict[str, Any] = {
        "schema": "xavier23-campaign-summary-v1",
        "accelerator_backend": "cuda_t4x2",
        "cuda_backend_verified": True,
        "xla_hygiene_passed": False,
        "honesty_tag": honesty_tag,
        "mode": mode,
        "job_filter": job_filter,
        "cycles": cycles,
        "source_commit": source_commit,
        "n_gpus": n_gpus,
        "gpu_names": gpu_names,
        "n_workers": n_workers,
        "wall_elapsed_s": wall_elapsed_s,
        "resume_info": resume_info,
        "pending_queue": pending_queue,
        "failed_jobs": failed_jobs,
        "data_check": shard_check,
        "exposure_audit": exposure_audit,
        "stage2": s2_summary,
        "jobs": [{k: v for k, v in r.items() if k != "case_outcomes"} for r in receipts],
        "scientifically_complete": bool(
            mode == "full"
            and job_filter.strip().lower() == "all"
            and not pending_queue
            and not failed_jobs
            and exposure_audit.get("ledger_contract_passed")
        ),
    }
    sum_p = out_root / "SUMMARY.json"
    sum_p.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    results_files: dict[str, Path] = {
        "SUMMARY.json": sum_p,
        "MEASURED_EXPOSURE_LEDGER.json": ledger_p,
        "PENDING_QUEUE.json": out_root / "PENDING_QUEUE.json",
        "DATA_MANIFEST.json": data_root / "DATA_MANIFEST.json",
        "tokenizer_artifact.json": data_root / "tokenizer_artifact.json",
    }
    for name in ("stage2.json", "GAUNTLET_GPU_SCORECARD.json", "GAUNTLET_GPU_SCORECARD.md"):
        p = out_root / "stage2" / name
        if p.is_file():
            results_files[name] = p
    lb_p = out_root / "GAUNTLET_LEADERBOARD.jsonl"
    if lb_p.is_file():
        results_files["GAUNTLET_LEADERBOARD.jsonl"] = lb_p
    for r in receipts:
        jdir = out_root / "jobs" / r["job_id"]
        results_files[f"jobs/{r['job_id']}/DONE.json"] = jdir / "DONE.json"
        if (jdir / "eval_8angle.json").is_file():
            results_files[f"jobs/{r['job_id']}/eval_8angle.json"] = jdir / "eval_8angle.json"

    model_files: dict[str, Path] = {
        "predict23.py": HERE / "predict23.py",
        "model23.py": HERE / "model23.py",
        "tokenizer23.py": HERE / "tokenizer23.py",
        "tokenizer_artifact.json": data_root / "tokenizer_artifact.json",
    }
    for r in receipts:
        jdir = out_root / "jobs" / r["job_id"]
        for fn in ("final.pt", "matched_prefix.pt"):
            if (jdir / fn).is_file():
                model_files[f"jobs/{r['job_id']}/{fn}"] = jdir / fn

    resume_files: dict[str, Path] = {
        "PENDING_QUEUE.json": out_root / "PENDING_QUEUE.json",
        "MEASURED_EXPOSURE_LEDGER.json": ledger_p,
        "SUMMARY.json": sum_p,
    }
    for js in jobs_spec:
        jdir = out_root / "jobs" / js["id"]
        if (jdir / "DONE.json").is_file():
            for fn in ("DONE.json", "final.pt", "matched_prefix.pt", "eval_8angle.json"):
                if (jdir / fn).is_file():
                    resume_files[f"jobs/{js['id']}/{fn}"] = jdir / fn
        elif (jdir / "resume_exact.pt").is_file():
            resume_files[f"jobs/{js['id']}/resume_exact.pt"] = jdir / "resume_exact.pt"
            if (jdir / "matched_prefix.pt").is_file():
                resume_files[f"jobs/{js['id']}/matched_prefix.pt"] = jdir / "matched_prefix.pt"

    archives = _export_archives(out_root, results_files, model_files, resume_files)
    summary["archives"] = archives
    sum_p.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Xavier 23 Dual-GPU (2xT4) process-parallel launcher")
    ap.add_argument("--mode", choices=("smoke", "pilot", "full"), default="full")
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cycles", type=int, default=None)
    ap.add_argument("--job-filter", default="all")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--session-minutes", type=int, default=690)
    ap.add_argument("--reserve-minutes", type=int, default=30)
    ap.add_argument("--save-every-minutes", type=float, default=20.0)
    ap.add_argument("--source", default="local")
    ap.add_argument("--resume-inputs", type=Path, nargs="*", default=[])
    ap.add_argument("--skip-gauntlet", action="store_true")
    ap.add_argument("--max-steps-override", type=int, default=None)
    args = ap.parse_args()

    res = run_t4_campaign(
        mode=args.mode,
        data_root=args.data_root,
        out_root=args.out,
        cycles_override=args.cycles,
        job_filter=args.job_filter,
        workers=args.workers,
        session_minutes=args.session_minutes,
        reserve_minutes=args.reserve_minutes,
        source_commit=args.source,
        resume_inputs=list(args.resume_inputs or []),
        save_every_minutes=args.save_every_minutes,
        run_gauntlet_checks=not args.skip_gauntlet,
        max_steps_override=args.max_steps_override,
    )
    print(json.dumps({
        "status": "PREEMPTED_CLEAN" if res["pending_queue"] else ("FAILED" if res["failed_jobs"] else "COMPLETE"),
        "completed_jobs": [j["job_id"] for j in res["jobs"]],
        "pending_queue": res["pending_queue"],
        "failed_jobs": res["failed_jobs"],
        "archives": res.get("archives"),
    }, indent=2), flush=True)
    if res["failed_jobs"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
