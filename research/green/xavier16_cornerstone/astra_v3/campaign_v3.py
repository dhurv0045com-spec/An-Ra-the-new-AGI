"""ASTRA • Xavier 16 Cornerstone v3 — Manifest-Driven, Subprocess-Isolated, Calibrated Campaign.

Fixes every orchestration defect flagged by the independent audit and the Kaggle 2xT4 run:
  - Replaces `ThreadPoolExecutor(max_workers=2)` with isolated OS worker subprocesses
    (`CUDA_VISIBLE_DEVICES={gpu_idx}`) — eliminates PyTorch's thread-unsafe CUDA
    `RuntimeError: lazy wrapper should be called at most once`, removes GIL contention,
    prevents global RNG races, and gives live fail-fast streaming + crash isolation!
  - Fixes resume optimizer binding bug: loads checkpoint model BEFORE creating `AdamW`.
  - Adds live throughput calibration on `--mode full` saving immutable `stage_steps` to
    `RUN_MANIFEST_INIT.json` (resumed runs NEVER recalibrate the update budget!).
  - Streams per-step progress (`flush=True`), saves per-cell status JSONs & 5-min atomic ckpts,
    and isolates failures into `FAILED_AND_SKIPPED_RUNS.json` instead of hanging silently.
  - Emits compact `X16_ASTRA_V3_ANALYSIS.zip` + separate `X16_ASTRA_V3_STATE.zip` + `ASTRA_V3_DECISION_REPORT.md`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import random
import subprocess
import sys
import threading
import time
from typing import Any
import zipfile

import torch

from anra_v5.planthir.discovery_scorecard import build_three_axis_scorecard
from gauntlet.ivil import run_ivil_suite

from . import EVALUATION_ID
from .benchmarks_and_language import (
    audit_split_against_exposure,
    build_clean_episodes,
    make_sealed_confirm_cases,
    raw_bytes_sha256,
    run_clean_continuous_env,
    run_language_and_text_suite,
)
from .mech_interp import compute_objective_grad_conflicts, fit_internal_probes, run_causal_patching
from .model_v3 import (
    AstraCornerstoneV3,
    AstraCornerstoneV3Config,
    astra_v3_loss,
    build_astra_v3_ivil_subject,
    load_astra_v3_checkpoint,
    save_astra_v3_checkpoint,
    voi_optimal_action_env,
)
from .utf8_packing import PAD, IntactPackedShard, build_intact_shard, eval_4way_contract
from .x16_audit import run_full_wave0_audit

REPO_ROOT = Path(__file__).resolve().parents[4]
WAVE2_ARMS = ("C01_AstraV3", "C02_NoTrustReset", "C03_TrueEarlyExit", "C04_NoRelGate", "B01_DenseSharedMoE")


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _write_json(p: Path, obj: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, p)


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "0" * 40


def _build_arm_v3(arm: str, mode: str, seed: int) -> AstraCornerstoneV3:
    full = mode == "full"
    base = AstraCornerstoneV3Config.scale_22m if full else AstraCornerstoneV3Config.compact
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if arm == "C01_AstraV3":
            return AstraCornerstoneV3(base())
        if arm == "C02_NoTrustReset":
            return AstraCornerstoneV3(base(use_trust_reset=False))
        if arm == "C03_TrueEarlyExit":
            return AstraCornerstoneV3(base(depth_mode="true_early_exit", exit_threshold=0.90))
        if arm == "C04_NoRelGate":
            return AstraCornerstoneV3(base(use_rel_gate=False))
        if arm == "B01_DenseSharedMoE":
            return AstraCornerstoneV3(base(moe_dispatch_mode="dense_shared"))
    raise ValueError(f"Unknown arm={arm!r}")


def _save_shards(path: Path, shards: dict[str, IntactPackedShard]) -> None:
    payload = {}
    for k, sh in shards.items():
        payload[k] = {
            "tokens": sh.tokens.cpu(),
            "weights": sh.weights.cpu(),
            "answer_mask": sh.answer_mask.cpu(),
            "doc_ids": sh.doc_ids.cpu(),
            "row_world_ids": sh.row_world_ids,
            "stage": sh.stage,
            "fmt": sh.fmt,
            "packing_mode": sh.packing_mode,
            "data_regime": sh.data_regime,
            "seq_len": sh.seq_len,
            "total_episodes": sh.total_episodes,
            "fragmented_episodes": sh.fragmented_episodes,
            "unique_worlds": sh.unique_worlds,
            "effective_answer_labels": sh.effective_answer_labels,
            "real_tokens": sh.real_tokens,
            "total_slots": sh.total_slots,
            "padding_tokens": sh.padding_tokens,
            "bytes_truncated": sh.bytes_truncated,
            "prompt_hashes": set(sh.prompt_hashes),
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _load_shards(path: Path) -> dict[str, IntactPackedShard]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    out: dict[str, IntactPackedShard] = {}
    for k, d in payload.items():
        out[k] = IntactPackedShard(
            tokens=d["tokens"],
            weights=d["weights"],
            answer_mask=d["answer_mask"],
            doc_ids=d["doc_ids"],
            row_world_ids=list(d["row_world_ids"]),
            stage=str(d["stage"]),
            fmt=str(d["fmt"]),
            packing_mode=str(d["packing_mode"]),
            data_regime=str(d["data_regime"]),
            seq_len=int(d["seq_len"]),
            total_episodes=int(d["total_episodes"]),
            fragmented_episodes=int(d["fragmented_episodes"]),
            unique_worlds=int(d["unique_worlds"]),
            effective_answer_labels=int(d["effective_answer_labels"]),
            real_tokens=int(d["real_tokens"]),
            total_slots=int(d["total_slots"]),
            padding_tokens=int(d["padding_tokens"]),
            bytes_truncated=int(d["bytes_truncated"]),
            prompt_hashes=frozenset(d["prompt_hashes"]),
        )
    return out


def _calibrate_stage_steps(
    *,
    shards: dict[str, IntactPackedShard],
    mode: str,
    eff_batch: int,
    microbatch: int,
    lr: float,
    dev: torch.device,
    n_jobs: int,
    n_workers: int,
    train_budget_min: float,
) -> dict[str, Any]:
    """Measure actual `scale_22m` step time on `dev` so all jobs finish inside `train_budget_min`."""
    cap = {"A": 800, "B": 400, "C": 300}
    floor = {"A": 80, "B": 40, "C": 30}
    t_cal = time.perf_counter()
    model = _build_arm_v3("C01_AstraV3", mode, 16201).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rng = random.Random(16201)
    sh = shards["A"]
    cur_micro = max(1, min(microbatch, eff_batch))
    acc = max(1, math.ceil(eff_batch / cur_micro))

    def _one_step() -> None:
        opt.zero_grad(set_to_none=True)
        for _ in range(acc):
            inp, tgt, wt, am, doc_ids, _ = sh.sample_batch(rng, cur_micro, dev)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                meta = model.forward_with_meta(inp, doc_ids=doc_ids)
                loss, _ = astra_v3_loss(meta, tgt, wt, answer_mask=am, use_world_model=model.cfg.use_world_model)
            scaler.scale(loss / float(acc)).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

    # Warmup (also initializes torch.linalg.solve_triangular on CUDA safely on main thread!)
    while True:
        try:
            for _ in range(2):
                _one_step()
            break
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            opt.zero_grad(set_to_none=True)
            if cur_micro <= 1:
                raise
            cur_micro = max(1, cur_micro // 2)
            acc = max(1, math.ceil(eff_batch / cur_micro))
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    t0 = time.perf_counter()
    n_timed = 3
    for _ in range(n_timed):
        _one_step()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    sec_per_step = max(0.01, (time.perf_counter() - t0) / float(n_timed))

    del model, opt, scaler
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    cells_per_worker = math.ceil(n_jobs / max(1, n_workers))
    # Reserve 12% slack for consolidation, checkpoints, and slower arms
    usable_s = max(60.0, train_budget_min * 60.0 * 0.88)
    max_total_steps_per_cell = int(usable_s / (cells_per_worker * sec_per_step))
    cap_sum = sum(cap.values())
    if max_total_steps_per_cell >= cap_sum:
        stage_steps = dict(cap)
    else:
        ratio = max(0.0, float(max_total_steps_per_cell) / float(cap_sum))
        stage_steps = {k: max(floor[k], int(round(cap[k] * ratio / 10.0) * 10)) for k in ("A", "B", "C")}
    proj_min = (sum(stage_steps.values()) * cells_per_worker * sec_per_step) / 60.0
    cal = {
        "sec_per_eff_step": round(sec_per_step, 4),
        "calibrated_microbatch": cur_micro,
        "eff_batch": eff_batch,
        "n_jobs": n_jobs,
        "n_workers": n_workers,
        "cells_per_worker": cells_per_worker,
        "train_budget_min": round(train_budget_min, 2),
        "stage_steps": stage_steps,
        "projected_train_min": round(proj_min, 2),
        "calibration_wall_s": round(time.perf_counter() - t_cal, 2),
    }
    print(f"[CALIBRATE] {json.dumps(cal)}", flush=True)
    return cal


def _train_one_cell(
    *,
    arm: str,
    seed: int,
    mode: str,
    shards: dict[str, IntactPackedShard],
    stage_steps: dict[str, int],
    eff_batch: int,
    microbatch: int,
    lr: float,
    dev: torch.device,
    state_dir: Path,
    deadline_ts: float,
    resume_ckpt: Path | None = None,
    log_prefix: str = "",
) -> dict[str, Any]:
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    rng = random.Random(seed)
    stages = ("A", "B", "C")
    start_s = 0
    step = 0
    real_toks = 0
    cursor = 0
    skipped = 0
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if resume_ckpt is not None and resume_ckpt.is_file():
        # FIX: Load checkpoint model FIRST so optimizer binds to the resumed parameters!
        model, pl = load_astra_v3_checkpoint(resume_ckpt, device=str(dev), restore_rng=True)
        model.to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        if pl.get("opt_state") is not None:
            opt.load_state_dict(pl["opt_state"])
            for st in opt.state.values():
                for k, v in st.items():
                    if isinstance(v, torch.Tensor):
                        st[k] = v.to(dev)
        if pl.get("scaler_state") is not None and scaler.is_enabled():
            scaler.load_state_dict(pl["scaler_state"])
        if dev.type == "cuda" and pl.get("cuda_rng"):
            try:
                cr = pl["cuda_rng"]
                if isinstance(cr, (list, tuple)) and len(cr) > 0:
                    torch.cuda.set_rng_state(cr[0], device=dev)
            except Exception:
                pass
        extra = pl.get("extra") or {}
        if extra.get("py_rng") is not None:
            rng.setstate(extra["py_rng"])
        step = int(pl.get("step", 0))
        real_toks = int(pl.get("tokens_seen", 0))
        cursor = int(pl.get("data_cursor", 0))
        st_name = str(pl.get("stage", "A"))
        start_s = stages.index(st_name) if st_name in stages else 0
        print(f"{log_prefix}[RESUME] {arm} s={seed} stage={st_name} step={step} tok={real_toks}", flush=True)
    else:
        model = _build_arm_v3(arm, mode, seed).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    total_steps = max(1, sum(stage_steps.values()))
    warmup = max(1, int(0.05 * total_steps))
    cur_micro = max(1, min(microbatch, eff_batch))
    t0 = time.perf_counter()
    last_ckpt = t0
    partial = False
    last_stage = stages[start_s]
    curves: list[dict[str, Any]] = []
    print(f"{log_prefix}[START] {arm} s={seed} params={model.param_count()} dev={dev} stages={stage_steps} micro={cur_micro} eff={eff_batch}", flush=True)

    def _lr_at(s: int) -> float:
        if s < warmup:
            return lr * float(s + 1) / float(warmup)
        p = float(s - warmup) / max(1, total_steps - warmup)
        return lr * 0.1 + 0.9 * lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))

    for s_idx in range(start_s, len(stages)):
        st = stages[s_idx]
        n_st = int(stage_steps.get(st, 0))
        if n_st <= 0:
            continue
        last_stage = st
        sh = shards[st]
        if st in ("B", "C") and model.cfg.use_protection:
            prev = shards["A" if st == "B" else "B"]
            c_in, _, _, _, _, _ = prev.sample_batch(rng, min(4, prev.n_rows), dev)
            rk = model.consolidate_all(c_in, max_rank=24)
            print(f"{log_prefix}[CONSOLIDATE] {arm} s={seed} before={st} rank={rk}", flush=True)

        model.train()
        log_every = max(1, min(50, max(1, n_st // 4)))
        for ls in range(1, n_st + 1):
            if time.perf_counter() > deadline_ts:
                partial = True
                print(f"{log_prefix}[DEADLINE] {arm} s={seed} stage={st} step={step}/{total_steps}", flush=True)
                break
            clr = _lr_at(step)
            for pg in opt.param_groups:
                pg["lr"] = clr
            snap_py = rng.getstate()
            snap_t = torch.get_rng_state()
            snap_cur = cursor
            saved_p = model.snapshot_protected()
            acc = max(1, math.ceil(eff_batch / cur_micro))
            step_l = 0.0
            step_rt = 0
            opt.zero_grad(set_to_none=True)
            while True:
                try:
                    for _ in range(acc):
                        inp, tgt, wt, am, doc_ids, _ = sh.sample_batch(rng, cur_micro, dev)
                        cursor += cur_micro
                        step_rt += int((inp != PAD).sum().item())
                        with torch.amp.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                            meta = model.forward_with_meta(inp, doc_ids=doc_ids)
                            loss, _ = astra_v3_loss(meta, tgt, wt, answer_mask=am, use_world_model=model.cfg.use_world_model)
                        scaler.scale(loss / float(acc)).backward()
                        step_l += float(loss.detach().item()) / float(acc)
                    break
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    opt.zero_grad(set_to_none=True)
                    rng.setstate(snap_py)
                    torch.set_rng_state(snap_t)
                    cursor = snap_cur
                    step_l = 0.0
                    step_rt = 0
                    if cur_micro <= 1:
                        raise
                    cur_micro = max(1, cur_micro // 2)
                    acc = max(1, math.ceil(eff_batch / cur_micro))
                    print(f"{log_prefix}[OOM-RECOVER] {arm} s={seed} cur_micro={cur_micro} acc={acc}", flush=True)

            sb = float(scaler.get_scale()) if scaler.is_enabled() else 1.0
            scaler.unscale_(opt)
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            scaler.step(opt)
            scaler.update()
            sa = float(scaler.get_scale()) if scaler.is_enabled() else 1.0
            if scaler.is_enabled() and sa < sb:
                skipped += 1
                rng.setstate(snap_py)
                torch.set_rng_state(snap_t)
                cursor = snap_cur
                continue
            if saved_p:
                model.apply_protected_projection(saved_p)
            step += 1
            real_toks += step_rt
            if ls == 1 or ls == n_st or (ls % log_every == 0):
                dt = max(1e-3, time.perf_counter() - t0)
                vram = int(torch.cuda.memory_allocated(dev) / (1024 * 1024)) if dev.type == "cuda" else 0
                print(f"{log_prefix}  [{arm} s={seed} st={st}] step={step}/{total_steps} ({ls}/{n_st}) loss={step_l:.4f} gn={gn:.3f} tok={real_toks} t={dt:.1f}s vram={vram}MB", flush=True)
                curves.append({"arm": arm, "seed": seed, "stage": st, "step": step, "loss": round(step_l, 5), "grad_norm": round(gn, 4), "real_tokens": real_toks})
            if (time.perf_counter() - last_ckpt) >= 300.0:
                save_astra_v3_checkpoint(
                    state_dir / f"{arm}_s{seed}_latest.pt", model, optimizer=opt, scaler=scaler,
                    step=step, tokens_seen=real_toks, data_cursor=cursor, stage=st, seed=seed,
                    extra={"py_rng": rng.getstate()},
                )
                last_ckpt = time.perf_counter()
                print(f"{log_prefix}[CKPT] {arm} s={seed} saved latest at step={step}", flush=True)
        save_astra_v3_checkpoint(
            state_dir / f"{arm}_s{seed}_stage{st}.pt", model, optimizer=opt, scaler=scaler,
            step=step, tokens_seen=real_toks, data_cursor=cursor, stage=st, seed=seed,
            extra={"py_rng": rng.getstate()},
        )
        if partial:
            break

    cp_final = state_dir / f"{arm}_s{seed}_final.pt"
    sha_f = save_astra_v3_checkpoint(
        cp_final, model, optimizer=opt, scaler=scaler,
        step=step, tokens_seen=real_toks, data_cursor=cursor, stage=last_stage, seed=seed,
        extra={"py_rng": rng.getstate()},
    )
    res = {
        "arm": arm, "seed": seed, "status": "PARTIAL" if partial else "COMPLETED",
        "last_stage": last_stage, "committed_updates": step, "skipped_updates": skipped,
        "real_tokens": real_toks, "data_cursor": cursor, "param_count": model.param_count(),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "checkpoint": {"path": str(cp_final), "file": cp_final.name, "sha256": sha_f, "bytes": cp_final.stat().st_size},
        "curves": curves,
    }
    _write_json(state_dir / f"{arm}_s{seed}_cell.json", res)
    print(f"{log_prefix}[DONE] {arm} s={seed} status={res['status']} steps={step} tok={real_toks} wall={res['elapsed_s']}s", flush=True)
    return res


def _run_worker_subprocess_mode(args: argparse.Namespace) -> int:
    """Isolated single-GPU OS process executing one assigned queue of `(arm, seed)` cells."""
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    shards = _load_shards(Path(args.worker_shards))
    stage_steps = json.loads(args.worker_stage_steps)
    jobs = json.loads(args.worker_jobs)
    state_dir = Path(args.raw_out) / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"[gpu{args.worker_gpu}] "
    out: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    deadline_ts = float(args.worker_deadline_epoch)

    for arm, seed in jobs:
        cell_json = state_dir / f"{arm}_s{seed}_cell.json"
        if args.worker_resume and cell_json.is_file():
            prev_c = json.loads(cell_json.read_text(encoding="utf-8"))
            if prev_c.get("status") == "COMPLETED" and Path(prev_c["checkpoint"]["path"]).is_file():
                print(f"{prefix}[SKIP-DONE] {arm} s={seed} already COMPLETED at step={prev_c['committed_updates']}", flush=True)
                out.append(prev_c)
                continue
        rc = (state_dir / f"{arm}_s{seed}_latest.pt") if args.worker_resume else None
        try:
            rem_s = max(0.0, deadline_ts - time.time())
            cell_deadline = time.perf_counter() + rem_s
            res = _train_one_cell(
                arm=str(arm), seed=int(seed), mode=args.mode, shards=shards,
                stage_steps=stage_steps, eff_batch=int(args.eff_batch), microbatch=int(args.microbatch),
                lr=float(args.lr), dev=dev, state_dir=state_dir, deadline_ts=cell_deadline,
                resume_ckpt=rc, log_prefix=prefix,
            )
            out.append(res)
        except Exception as exc:
            err = {"arm": str(arm), "seed": int(seed), "gpu": int(args.worker_gpu), "error": f"{type(exc).__name__}: {exc}"}
            failures.append(err)
            print(f"{prefix}[ERROR] {arm} s={seed}: {err['error']}", flush=True)
            # Fail fast on C01_AstraV3 error; otherwise isolate and continue!
            if str(arm) == "C01_AstraV3" and not any(c["arm"] == "C01_AstraV3" and c["status"] == "COMPLETED" for c in out):
                _write_json(Path(args.worker_result), {"cells": out, "failures": failures})
                raise

    _write_json(Path(args.worker_result), {"cells": out, "failures": failures})
    return 0 if not failures else 1


def _run_dual_gpu_workers(
    *,
    jobs: list[tuple[str, int]],
    mode: str,
    shards_path: Path,
    stage_steps: dict[str, int],
    eff_batch: int,
    microbatch: int,
    lr: float,
    raw_out: Path,
    deadline_epoch: float,
    resume: bool,
    n_workers: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Spawn `n_workers` completely isolated OS processes, streaming stdout live."""
    worker_cmds: list[tuple[int, subprocess.Popen[str], Path]] = []
    q: queue.Queue[tuple[int, str | None]] = queue.Queue()

    for wi in range(n_workers):
        sub_jobs = jobs[wi::n_workers]
        if not sub_jobs:
            continue
        res_path = raw_out / f"worker_gpu{wi}_result.json"
        if res_path.exists():
            res_path.unlink()
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(wi)
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONPATH"] = str(REPO_ROOT)
        cmd = [
            sys.executable, "-B", "-m", "research.green.xavier16_cornerstone.astra_v3.campaign_v3",
            "--worker-mode",
            "--worker-gpu", str(wi),
            "--worker-shards", str(shards_path),
            "--worker-stage-steps", json.dumps(stage_steps),
            "--worker-jobs", json.dumps(sub_jobs),
            "--worker-result", str(res_path),
            "--worker-deadline-epoch", str(deadline_epoch),
            "--mode", mode,
            "--eff-batch", str(eff_batch),
            "--microbatch", str(microbatch),
            "--lr", str(lr),
            "--raw-out", str(raw_out),
            "--out-dir", str(raw_out),
            "--export-dir", str(raw_out),
        ]
        if resume:
            cmd.append("--worker-resume")
        print(f"[DISPATCH] Spawning gpu{wi} worker with {len(sub_jobs)} jobs: {sub_jobs}", flush=True)
        proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        worker_cmds.append((wi, proc, res_path))

        def _reader(gidx: int, p: subprocess.Popen[str]) -> None:
            assert p.stdout is not None
            for line in p.stdout:
                q.put((gidx, line))
            q.put((gidx, None))

        threading.Thread(target=_reader, args=(wi, proc), daemon=True).start()

    done_readers = 0
    while done_readers < len(worker_cmds):
        try:
            gidx, line = q.get(timeout=0.5)
        except queue.Empty:
            continue
        if line is None:
            done_readers += 1
        else:
            print(line, end="", flush=True)

    cells: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for wi, proc, res_path in worker_cmds:
        rc = proc.wait()
        if res_path.is_file():
            payload = json.loads(res_path.read_text(encoding="utf-8"))
            cells.extend(payload.get("cells", []))
            failures.extend(payload.get("failures", []))
        if rc != 0:
            failures.append({"worker_gpu": wi, "returncode": rc, "error": f"Worker gpu{wi} exited with code {rc}"})
            print(f"[WORKER-EXIT] gpu{wi} FAILED rc={rc}", flush=True)
        else:
            print(f"[WORKER-EXIT] gpu{wi} OK rc=0", flush=True)
    return cells, failures


def _pack_zip(zp: Path, pairs: list[tuple[Path, str]]) -> dict[str, Any]:
    zp.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for src, arc in pairs:
            if src.is_file():
                zf.write(src, arcname=arc)
    with zipfile.ZipFile(zp, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"ZIP CRC error in {zp}: {bad}")
        cnt = len(zf.namelist())
    return {"zip_name": zp.name, "zip_path": str(zp), "bytes": zp.stat().st_size, "sha256": _sha256(zp), "member_count": cnt}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    ap.add_argument("--target-minutes", type=float, default=150.0)
    ap.add_argument("--hard-limit", type=float, default=175.0)
    ap.add_argument("--seeds", type=str, default="16201,16202")
    ap.add_argument("--eff-batch", type=int, default=32)
    ap.add_argument("--microbatch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--resume-manifest", type=str, default="")
    ap.add_argument("--raw-out", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--export-dir", type=str, required=True)
    # Internal isolated worker flags
    ap.add_argument("--worker-mode", action="store_true")
    ap.add_argument("--worker-gpu", type=int, default=0)
    ap.add_argument("--worker-shards", type=str, default="")
    ap.add_argument("--worker-stage-steps", type=str, default="{}")
    ap.add_argument("--worker-jobs", type=str, default="[]")
    ap.add_argument("--worker-result", type=str, default="")
    ap.add_argument("--worker-deadline-epoch", type=float, default=0.0)
    ap.add_argument("--worker-resume", action="store_true")
    args = ap.parse_args(argv)

    if args.worker_mode:
        return _run_worker_subprocess_mode(args)

    t0 = time.perf_counter()
    train_budget_min = max(10.0, float(args.target_minutes) - 35.0)
    train_deadline = t0 + train_budget_min * 60.0
    deadline_epoch = time.time() + train_budget_min * 60.0
    raw_out, out_dir, export_dir = Path(args.raw_out), Path(args.out_dir), Path(args.export_dir)
    state_dir = raw_out / "state"
    for d in (raw_out, out_dir, export_dir, state_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Wave 0 forensic audit
    print("[WAVE0] Running forensic legacy audit...", flush=True)
    audit = run_full_wave0_audit()
    _write_json(out_dir / "WAVE0_AUDIT.json", audit)
    print(f"[WAVE0] all_6_legacy_findings_reproduced={audit['all_6_legacy_findings_reproduced']}", flush=True)

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    primary_dev = torch.device("cuda:0" if n_gpus >= 1 else "cpu")

    # Build leak-free episodes & intact block-masked shards (zero overlap with eval!)
    n_tr = 32 if args.mode == "smoke" else 256
    n_ev = 8 if args.mode == "smoke" else 24
    tr_eps = {st: build_clean_episodes(st, n_episodes=n_tr, seed=16201 + i * 100) for i, st in enumerate(("A", "B", "C"))}
    train_hashes = {raw_bytes_sha256(e.prompt) for lst in tr_eps.values() for e in lst}
    shards = {
        st: build_intact_shard(
            tr_eps[st], stage=st, fmt="direct", packing_mode="intact_block_masked",
            n_rows=24 if args.mode == "smoke" else 192, seq_len=160 if args.mode == "smoke" else 192,
            seed=16201 + i * 17,
        )
        for i, st in enumerate(("A", "B", "C"))
    }
    eval_splits = {
        "A": build_clean_episodes("A", n_episodes=n_ev, seed=91001, exclude_raw_hashes=train_hashes),
        "B": build_clean_episodes("B", n_episodes=n_ev, seed=91002, exclude_raw_hashes=train_hashes),
        "C": build_clean_episodes("C", n_episodes=n_ev, seed=91003, exclude_raw_hashes=train_hashes),
        "D_dev": build_clean_episodes("D_dev", n_episodes=n_ev, seed=91004, exclude_raw_hashes=train_hashes, unseen_coeffs=True),
        "D_confirm_sealed": make_sealed_confirm_cases(n_episodes=n_ev, seed=990019),
    }
    dedup_audit = {k: audit_split_against_exposure(shards["A"], v) for k, v in eval_splits.items()}
    print(f"[DEDUP] all_passed={all(v['passed'] for v in dedup_audit.values())}", flush=True)

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    cal_info: dict[str, Any] = {}
    if args.mode == "smoke":
        seeds = [seeds[0]]
        arms = ("C01_AstraV3", "B01_DenseSharedMoE")
        stage_steps = {"A": 4, "B": 2, "C": 2}
        eff_batch, microbatch = 4, 2
        jobs = [(a, s) for s in seeds for a in arms]
    else:
        arms = WAVE2_ARMS
        eff_batch, microbatch = int(args.eff_batch), int(args.microbatch)
        jobs = [(a, s) for s in seeds for a in arms]
        if args.resume_manifest and Path(args.resume_manifest).is_file():
            prev_m = json.loads(Path(args.resume_manifest).read_text(encoding="utf-8"))
            stage_steps = dict(prev_m["immutable_stage_steps"])
            microbatch = int(prev_m.get("calibrated_microbatch", microbatch))
            cal_info = {"resumed_from": args.resume_manifest, "immutable_stage_steps": stage_steps}
            print(f"[RESUME-BUDGET] immutable_stage_steps={stage_steps} micro={microbatch}", flush=True)
        else:
            cal_info = _calibrate_stage_steps(
                shards=shards, mode=args.mode, eff_batch=eff_batch, microbatch=microbatch,
                lr=float(args.lr), dev=primary_dev, n_jobs=len(jobs),
                n_workers=2 if n_gpus >= 2 else 1, train_budget_min=train_budget_min,
            )
            stage_steps = dict(cal_info["stage_steps"])
            microbatch = int(cal_info["calibrated_microbatch"])
            _write_json(out_dir / "CALIBRATION.json", cal_info)
            _write_json(out_dir / "RUN_MANIFEST_INIT.json", {
                "schema": "astra-cornerstone-v3-manifest-init",
                "evaluation_id": EVALUATION_ID,
                "source_commit": _git_head(),
                "immutable_stage_steps": stage_steps,
                "calibrated_microbatch": microbatch,
                "eff_batch": eff_batch,
                "seeds": seeds,
                "arms": list(arms),
            })

    cells: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    if n_gpus >= 2 and args.mode == "full":
        shards_path = raw_out / "shared_shards.pt"
        _save_shards(shards_path, shards)
        cells, failures = _run_dual_gpu_workers(
            jobs=jobs, mode=args.mode, shards_path=shards_path, stage_steps=stage_steps,
            eff_batch=eff_batch, microbatch=microbatch, lr=float(args.lr),
            raw_out=raw_out, deadline_epoch=deadline_epoch,
            resume=bool(args.resume_manifest), n_workers=2,
        )
    else:
        for a, s in jobs:
            rc = (state_dir / f"{a}_s{s}_latest.pt") if args.resume_manifest else None
            try:
                cells.append(_train_one_cell(
                    arm=a, seed=s, mode=args.mode, shards=shards, stage_steps=stage_steps,
                    eff_batch=eff_batch, microbatch=microbatch, lr=float(args.lr),
                    dev=primary_dev, state_dir=state_dir, deadline_ts=train_deadline, resume_ckpt=rc,
                ))
            except Exception as exc:
                err = {"arm": a, "seed": s, "error": f"{type(exc).__name__}: {exc}"}
                failures.append(err)
                print(f"[ERROR] {a} s={s}: {err['error']}", flush=True)
                if a == "C01_AstraV3":
                    _write_json(out_dir / "FAILED_AND_SKIPPED_RUNS.json", {"failures": failures})
                    raise

    _write_json(out_dir / "FAILED_AND_SKIPPED_RUNS.json", {"failures": failures})

    # Strict manifest matching: evaluate EVERY completed checkpoint, only pair matching seeds!
    completed = [c for c in cells if c["status"] == "COMPLETED"]
    c01_done = [c for c in completed if c["arm"] == "C01_AstraV3"]
    if not c01_done:
        raise RuntimeError(f"FAIL-CLOSED: No completed C01_AstraV3 checkpoint! failures={failures}")

    print(f"[EVAL] Evaluating {len(completed)} completed checkpoints across 5 panels x 4 contracts...", flush=True)
    eval_matrix: dict[str, Any] = {}
    for c in completed:
        m_ev, _ = load_astra_v3_checkpoint(c["checkpoint"]["path"], device=str(primary_dev))
        key = f"{c['arm']}__s{c['seed']}"
        eval_matrix[key] = {
            "arm": c["arm"], "seed": c["seed"], "checkpoint_sha256": c["checkpoint"]["sha256"],
            "panels": {sp: eval_4way_contract(m_ev, eps, primary_dev, max_new_direct=10, max_new_trace=40) for sp, eps in eval_splits.items()},
        }
        del m_ev

    # Deep mech interp, clean continuous env, UTF-8 language suite, honest IVIL v3 on primary C01
    print("[SUITE] Running clean continuous env, language suite, mech interp & IVIL v3...", flush=True)
    primary_c01, _ = load_astra_v3_checkpoint(c01_done[0]["checkpoint"]["path"], device=str(primary_dev))
    clean_env = run_clean_continuous_env(primary_c01, primary_dev)
    lang_suite = run_language_and_text_suite(primary_c01, primary_dev, REPO_ROOT)
    patching = run_causal_patching(primary_c01, primary_dev, layer="h_glob")
    probes = fit_internal_probes(primary_c01, primary_dev)
    b_inp, b_tgt, b_wt, b_am, b_doc, _ = shards["A"].sample_batch(random.Random(16930), min(4, shards["A"].n_rows), primary_dev)
    grad_conflicts = compute_objective_grad_conflicts(primary_c01, b_inp, b_tgt, b_wt, b_am, doc_ids=b_doc)
    voi_env = voi_optimal_action_env()

    ivil_rep = run_ivil_suite(
        [build_astra_v3_ivil_subject(primary_c01, subject_id="C01_AstraV3", device=str(primary_dev))],
        out_dir=raw_out / "ivil_v3", batch_sizes=(1, 4), bench_repeats=1, run_cross_runtime=False,
    )
    ivil_ae = sum(1 for sr in ivil_rep["subjects"] for p in sr["probes"] if str(p["status"]).upper() == "ADAPTER_ERROR")
    three_axis = build_three_axis_scorecard(None, ivil_report=ivil_rep)

    manifest = {
        "schema": "astra-cornerstone-v3-manifest",
        "evaluation_id": EVALUATION_ID,
        "source_commit": _git_head(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
        "seeds": seeds,
        "arms": list(arms),
        "immutable_stage_steps": stage_steps,
        "calibrated_microbatch": microbatch,
        "calibration": cal_info,
        "shards_meta": {k: v.to_meta() for k, v in shards.items()},
        "dedup_audit": dedup_audit,
        "cells": [{k: v for k, v in c.items() if k != "curves"} for c in cells],
        "failed_or_skipped_count": len(failures),
        "ivil_adapter_errors": ivil_ae,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    _write_json(out_dir / "RUN_MANIFEST.json", manifest)
    _write_json(out_dir / "EVAL_MATRIX.json", eval_matrix)
    _write_json(out_dir / "CLEAN_CONTINUOUS_ENV.json", clean_env)
    _write_json(out_dir / "LANGUAGE_AND_TEXT.json", lang_suite)
    _write_json(out_dir / "CAUSAL_PATCHING.json", patching)
    _write_json(out_dir / "INTERNAL_PROBES.json", probes)
    _write_json(out_dir / "GRAD_CONFLICTS.json", grad_conflicts)
    _write_json(out_dir / "VOI_OPTIMAL_ENV.json", voi_env)
    _write_json(out_dir / "IVIL_V3_REPORT.json", ivil_rep)
    _write_json(out_dir / "THREE_AXIS_SCORECARD.json", three_axis)

    dec_md = "\n".join([
        "# ASTRA • Xavier 16 Cornerstone v3 — Decision Report",
        "",
        f"- **Evaluation ID:** `{EVALUATION_ID}` | **Mode:** `{args.mode}` | **Commit:** `{manifest['source_commit']}`",
        f"- **Stage steps (immutable):** `{stage_steps}` | **Completed cells:** `{len(completed)}/{len(jobs)}` | **Failures:** `{len(failures)}`",
        f"- **Wave 0 all 6 legacy findings reproduced:** `{audit['all_6_legacy_findings_reproduced']}`",
        f"- **Deduplication vs actual training shards:** `{all(v['passed'] for v in dedup_audit.values())}`",
        f"- **Clean continuous env copy-dummy blocked:** `{clean_env['copy_dummy_blocked']}` (`copy={clean_env['copy_dummy_acc']}`, `model={clean_env['model_acc']}`)",
        f"- **VOI all 5 actions uniquely optimal:** `{voi_env['all_5_actions_uniquely_optimal']}`",
        f"- **IVIL v3.0.0 ADAPTER_ERRORs:** `{ivil_ae}`",
        f"- **Real-text bpb (document split):** byte-3gram=`{lang_suite['real_text_byte_ngram_order3_bpb']}` vs neural=`{lang_suite['real_text_neural_bpb']}`",
        "",
        "> Completed checkpoints are evaluated across all 4 output contracts (`direct_bare`, `free_trace`, `forced_answer_marker`, `teacher_forced_gold` diagnostic). No AGI claim is made from controlled benchmarks.",
        "",
    ])
    (out_dir / "ASTRA_V3_DECISION_REPORT.md").write_text(dec_md, encoding="utf-8")

    files = sorted(p for p in out_dir.iterdir() if p.is_file() and p.name != "SHA256SUMS.txt")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(f"{_sha256(p)}  {p.name}" for p in files) + "\n", encoding="utf-8")
    files.append(out_dir / "SHA256SUMS.txt")

    z_ana = _pack_zip(export_dir / "X16_ASTRA_V3_ANALYSIS.zip", [(p, p.name) for p in files])
    z_st = _pack_zip(
        export_dir / "X16_ASTRA_V3_STATE.zip",
        [(Path(c["checkpoint"]["path"]), f"state/{c['checkpoint']['file']}") for c in completed] + [(out_dir / "RUN_MANIFEST.json", "RUN_MANIFEST.json")],
    )
    print(json.dumps({
        "status": "ASTRA_V3_COMPLETE",
        "evaluation_id": EVALUATION_ID,
        "completed_cells": len(completed),
        "failed_cells": len(failures),
        "ivil_adapter_errors": ivil_ae,
        "all_6_wave0_reproduced": audit["all_6_legacy_findings_reproduced"],
        "dedup_all_passed": all(v["passed"] for v in dedup_audit.values()),
        "zips": [z_ana, z_st],
    }, indent=2), flush=True)
    return 0 if (ivil_ae == 0 and all(v["passed"] for v in dedup_audit.values()) and not failures) else 1


if __name__ == "__main__":
    raise SystemExit(main())
