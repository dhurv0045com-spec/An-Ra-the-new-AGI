"""Native CUDA T4 FP16 AMP + GradScaler training worker for Xavier 23.

Guarantees 100% exposure.py 2.5x contract parity with `train23.py` (reusing its exact
loss, LR schedule, curriculum selectors, and prefix SHA-256 helpers) while adding:
  - FP16 AMP + GradScaler (auto-falls back to CPU FP32 when CUDA is unavailable)
  - High-throughput T4 microbatch defaults (effective_batch=128 exact) + step-0 OOM backoff
  - Fused CUDA AdamW (with fallback) and pinned-memory async H2D transfers
  - Exact weights_only=True-safe atomic resume including CUDA RNG & GradScaler state
  - Real per-GPU VRAM, throughput, and scaler-skip telemetry
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
# Auto-add repo root when running inside the worktree
if len(HERE.parents) >= 4 and (HERE.parents[3] / "anra_v5").is_dir():
    _repo = str(HERE.parents[3])
    if _repo not in sys.path:
        sys.path.insert(0, _repo)

try:
    from anra_v5.palantiri import GauntletBridge
except ImportError:
    GauntletBridge = None  # type: ignore[assignment]
from eval23 import (
    HAS_GAUNTLET_RUNTIME,
    build_x23_gauntlet_adapter,
    build_x23_ivil_subject,
    run_full_8angle_evaluation,
)
from model23 import Xavier23LM, get_x23_spec, weight_digest
from prepare_data23 import PHYSICAL_BUCKET_LEN, TARGETS_PER_WINDOW
from tokenizer23 import Xavier23Tokenizer
from train23 import (
    EFFECTIVE_BATCH,
    _atomic_json_save,
    _atomic_torch_save,
    _cpu_opt_state_dict,
    _cpu_state_dict,
    _lr_at_step,
    _select_real_batch,
    _select_skill_batch,
    _update_prefix_hash,
    compute_lm_and_aux_loss,
)


def default_t4_microbatch(size_m: int | str, recipe: str, effective_batch: int = EFFECTIVE_BATCH) -> int:
    """High-throughput Tesla T4 (15 GB VRAM) microbatch defaults preserving effective_batch=128."""
    s = str(size_m).lower().replace("m", "")
    rec = str(recipe).lower()
    if s in ("tiny", "0", "1"):
        mb = 4
    elif s == "50" and rec == "integrated":
        mb = 32
    else:
        mb = 64
    mb = min(mb, int(effective_batch))
    while mb > 1 and int(effective_batch) % mb != 0:
        mb //= 2
    return max(1, mb)


def _to_device_tensor(arr: np.ndarray, dtype: torch.dtype, dev: torch.device, use_cuda: bool) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(arr)).to(dtype=dtype)
    if use_cuda:
        t = t.pin_memory().to(dev, non_blocking=True)
    else:
        t = t.to(dev)
    return t


def _build_optimizer(model: torch.nn.Module, peak_lr: float, use_cuda: bool) -> tuple[torch.optim.Optimizer, bool]:
    if use_cuda:
        try:
            opt = torch.optim.AdamW(
                model.parameters(),
                lr=peak_lr,
                betas=(0.9, 0.95),
                weight_decay=0.05,
                fused=True,
            )
            return opt, True
        except (TypeError, RuntimeError):
            pass
    opt = torch.optim.AdamW(model.parameters(), lr=peak_lr, betas=(0.9, 0.95), weight_decay=0.05)
    return opt, False


def _save_exact_t4(
    resume_p: Path,
    model: Xavier23LM,
    opt: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    state: dict[str, Any],
    dev: torch.device,
    use_cuda: bool,
) -> None:
    np_s = np.random.get_state()
    py_s = random.getstate()
    cuda_rng = torch.cuda.get_rng_state(dev).detach().to("cpu") if use_cuda else None
    payload: dict[str, Any] = {
        "model": _cpu_state_dict(model),
        "optimizer": _cpu_opt_state_dict(opt),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "meta": state,
        "torch_rng": torch.get_rng_state(),
        "torch_cuda_rng": cuda_rng,
        "np_rng": (str(np_s[0]), [int(x) for x in np_s[1].tolist()], int(np_s[2]), int(np_s[3]), float(np_s[4])),
        "py_rng": (int(py_s[0]), [int(x) for x in py_s[1]], py_s[2]),
    }
    _atomic_torch_save(resume_p, payload)


def _restore_exact_t4(
    resume_p: Path,
    model: Xavier23LM,
    opt: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    tok_sha: str,
    job_id: str,
    seed: int,
    dev: torch.device,
    use_cuda: bool,
) -> dict[str, Any]:
    ck = torch.load(str(resume_p), map_location="cpu", weights_only=True)
    if ck["meta"]["tokenizer_sha256"] != tok_sha:
        raise ValueError("RESUME_TOKENIZER_SHA_MISMATCH")
    if ck["meta"]["job_id"] != job_id or int(ck["meta"]["seed"]) != int(seed):
        raise ValueError("RESUME_JOB_IDENTITY_MISMATCH")
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["optimizer"])
    if scaler is not None and ck.get("scaler") is not None:
        scaler.load_state_dict(ck["scaler"])
    state = dict(ck["meta"])
    torch.set_rng_state(ck["torch_rng"])
    if use_cuda and ck.get("torch_cuda_rng") is not None:
        torch.cuda.set_rng_state(ck["torch_cuda_rng"].to("cpu"), device=dev)
    np_st = ck["np_rng"]
    np.random.set_state(
        (str(np_st[0]), np.asarray(np_st[1], dtype=np.uint32), int(np_st[2]), int(np_st[3]), float(np_st[4]))
    )
    py_st = ck["py_rng"]
    random.setstate((int(py_st[0]), tuple(int(x) for x in py_st[1]), py_st[2]))
    state["preempted"] = False
    return state


def run_x23_t4_job(
    *,
    job_id: str,
    size_m: int | str,
    seed: int,
    recipe: str,
    cycles: int,
    out_dir: Path,
    tok: Xavier23Tokenizer,
    train_shard: Mapping[str, np.ndarray],
    val_shard: Mapping[str, np.ndarray],
    test_shard: Mapping[str, np.ndarray],
    source_commit: str,
    mode: str = "full",
    effective_batch: int = EFFECTIVE_BATCH,
    microbatch_size: int | None = None,
    shared_prefix_updates: int | None = None,
    sham_mode: bool = False,
    device_index: int = 0,
    n_visible_gpus_total: int | None = None,
    use_fp16: bool | None = None,
    deadline_ts: float | None = None,
    min_free_disk_gb: float = 2.0,
    save_every_minutes: float = 20.0,
    eval_n_per_family: int = 4,
    eval_max_windows: int = 8,
    run_gauntlet_checks: bool = True,
    max_steps_override: int | None = None,
    log_prefix: str = "",
) -> dict[str, Any]:
    """Run one deterministic Xavier 23 job on a single CUDA T4 (or CPU fallback)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    done_p = out_dir / "DONE.json"
    if done_p.is_file():
        return json.loads(done_p.read_text(encoding="utf-8"))

    # Strict job-identity seeding (independent of GPU ordinal)
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))

    use_cuda = bool(torch.cuda.is_available())
    if use_cuda:
        dev = torch.device(f"cuda:{int(device_index)}")
        torch.cuda.set_device(dev)
        torch.cuda.manual_seed_all(int(seed))
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        gpu_name = str(torch.cuda.get_device_name(dev))
        fp16_amp = True if use_fp16 is None else bool(use_fp16)
        torch.cuda.reset_peak_memory_stats(dev)
        total_gpus = int(n_visible_gpus_total) if n_visible_gpus_total is not None else int(torch.cuda.device_count())
        honesty_tag = "CUDA_T4X2_MEASURED" if total_gpus >= 2 else "CUDA_SINGLE_GPU_MEASURED"
    else:
        dev = torch.device("cpu")
        gpu_name = "cpu"
        fp16_amp = False
        honesty_tag = "CUDA_UNMEASURED_ON_CPU_HOST"

    is_20 = str(size_m) == "20"
    blocks = int(cycles) if is_20 else (int(cycles) * 5 // 2 if str(size_m) == "50" else int(cycles))
    total_updates = int(max_steps_override) if max_steps_override is not None else (blocks * 5)
    prefix_updates = int(shared_prefix_updates) if shared_prefix_updates is not None else (int(cycles) * 5)
    checkpoints = sorted(
        {max(1, total_updates * pct // 100) for pct in (10, 20, 40, 60, 80, 100)}
        | {min(prefix_updates, total_updates)}
    )

    mb_size = (
        int(microbatch_size)
        if microbatch_size is not None
        else default_t4_microbatch(size_m, recipe, effective_batch)
    )
    if effective_batch % mb_size != 0:
        raise ValueError(f"effective_batch ({effective_batch}) must be divisible by microbatch_size ({mb_size})")
    grad_accum = int(effective_batch) // mb_size

    spec = get_x23_spec(size_m, recipe, vocab_size=tok.vocab_size)
    model = Xavier23LM(spec, sham_mode=sham_mode).to(dev)
    peak_lr = 3.0e-4 if str(size_m) in ("tiny", "20") else 2.0e-4
    warmup = max(1, int(0.05 * total_updates))
    opt, used_fused = _build_optimizer(model, peak_lr, use_cuda)
    scaler = torch.amp.GradScaler("cuda", init_scale=4096.0, enabled=fp16_amp) if use_cuda else None

    resume_p = out_dir / "resume_exact.pt"
    state: dict[str, Any] = {
        "job_id": job_id,
        "size_m": 20 if str(size_m) == "20" else (50 if str(size_m) == "50" else 1),
        "seed": int(seed),
        "recipe": str(recipe),
        "sham_mode": bool(sham_mode),
        "step": 0,
        "real_cursor": 0,
        "skill_cursor": 0,
        "real_windows": 0,
        "real_target_tokens": 0,
        "skill_episodes": 0,
        "total_presentations": 0,
        "prefix_sha256": "00" * 32,
        "shared_prefix_updates": prefix_updates,
        "running_prefix_sha256": "00" * 32,
        "tokenizer_sha256": tok.artifact_sha256,
        "elapsed_s": 0.0,
        "loss_curve": [],
        "milestones": {},
        "nonfinite_events": 0,
        "scaler_skipped_steps": 0,
        "preempted": False,
        "microbatch_size": mb_size,
        "grad_accum": grad_accum,
    }
    if resume_p.is_file():
        state = _restore_exact_t4(
            resume_p, model, opt, scaler, tok.artifact_sha256, job_id, seed, dev, use_cuda
        )
        mb_size = int(state.get("microbatch_size", mb_size))
        grad_accum = int(effective_batch) // max(1, mb_size)
        print(f"{log_prefix}RESUMED {job_id} from step {state['step']}/{total_updates} (mb={mb_size}, ga={grad_accum})", flush=True)

    def _save_weights(label: str) -> str:
        fp = weight_digest(model)
        _atomic_torch_save(out_dir / f"{label}.pt", {
            "spec": spec.to_dict(),
            "sham_mode": bool(sham_mode),
            "tokenizer_sha256": tok.artifact_sha256,
            "step": int(state["step"]),
            "weight_sha256": fp,
            "model": _cpu_state_dict(model),
        })
        return fp

    # Stage 0 GAUNTLET 4.1 + IVIL 3.1 preflight gate before step 1
    effective_gauntlet = bool(run_gauntlet_checks and HAS_GAUNTLET_RUNTIME and GauntletBridge is not None)
    if run_gauntlet_checks and not effective_gauntlet and int(state["step"]) == 0:
        print(f"{log_prefix}STANDALONE_MODE: skipping GAUNTLET Stage 0/1 (anra_v5/gauntlet not attached)", flush=True)
    s0_summary: dict[str, Any] = (
        {"skipped": True, "reason": "STANDALONE_NO_GAUNTLET_PACKAGE"}
        if (run_gauntlet_checks and not effective_gauntlet)
        else {"skipped": True}
    )
    if effective_gauntlet and int(state["step"]) == 0:
        adp = build_x23_gauntlet_adapter(
            model, tok, model_id=job_id,
            training_metadata={
                "seed": seed,
                "n_seeds": 1,
                "effective_batch_size": effective_batch,
                "attempted_updates": total_updates,
                "successful_updates": 0,
                "device": str(dev),
                "accelerator": gpu_name,
            },
            use_tpu_bridge=False,
        )
        subj = build_x23_ivil_subject(
            model, tok,
            subject_id=job_id,
            source_commit=source_commit,
            seed=seed,
            backend_kind="pytorch_cuda_fp16" if fp16_amp else "pytorch_cpu_fp32",
        )
        s0 = GauntletBridge.run_v4_stage0_preflight(
            adp,
            loss_fn=lambda w: (w ** 2).sum(),
            out_dir=out_dir / "stage0",
            fail_fast=True,
            causal_subject=subj,
            require_causal_mask=True,
        )
        s0_summary = {
            "preflight_passed": bool(s0.get("preflight_passed", False)),
            "counts": s0.get("counts", {}),
            "has_adapter_error": bool(s0.get("has_adapter_error", False)),
        }
        if not s0_summary["preflight_passed"] or s0_summary["has_adapter_error"]:
            raise RuntimeError(f"Stage 0 failed for {job_id}: {s0_summary}")

    interrupt_env = os.environ.get("X23_INTERRUPT_STEP")
    interrupt_at = int(interrupt_env) if interrupt_env else None
    t_start = time.perf_counter()
    last_periodic_save = t_start
    save_interval_s = max(60.0, float(save_every_minutes) * 60.0)
    log_every = max(1, total_updates // 20) if total_updates >= 200 else max(1, total_updates // 10)

    print(
        f"{log_prefix}START {job_id} | size={size_m} recipe={recipe} seed={seed} | "
        f"dev={dev} ({gpu_name}) fp16={fp16_amp} fused={used_fused} | "
        f"eff_bs={effective_batch} mb={mb_size} ga={grad_accum} | steps={state['step']}->{total_updates}",
        flush=True,
    )

    step = int(state["step"])
    while step < total_updates:
        # Safety reserves (wall-clock + free disk)
        if deadline_ts is not None and time.time() >= deadline_ts:
            state["elapsed_s"] += time.perf_counter() - t_start
            state["preempted"] = True
            _save_exact_t4(resume_p, model, opt, scaler, state, dev, use_cuda)
            print(f"{log_prefix}PREEMPTED(deadline) {job_id} at step {step}/{total_updates}", flush=True)
            return {"job_id": job_id, "status": "PREEMPTED", "reason": "deadline", "step": step, "total_updates": total_updates}
        free_gb = shutil.disk_usage(out_dir).free / (1024 ** 3)
        if free_gb < min_free_disk_gb:
            state["elapsed_s"] += time.perf_counter() - t_start
            state["preempted"] = True
            _save_exact_t4(resume_p, model, opt, scaler, state, dev, use_cuda)
            print(f"{log_prefix}PREEMPTED(disk={free_gb:.2f}GB) {job_id} at step {step}/{total_updates}", flush=True)
            return {"job_id": job_id, "status": "PREEMPTED", "reason": "disk", "step": step, "total_updates": total_updates}

        cur_lr = _lr_at_step(step, total_updates, peak_lr, warmup)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        # Strict 4 text : 1 skill curriculum cycle (exact match with train23.py / exposure.py)
        is_skill = (step % 5 == 4)
        phase = 1 if step < prefix_updates else 2
        if not is_skill:
            inp_np, lbl_np, msk_np, doc_np, src_np, smp_np, next_rc = _select_real_batch(
                train_shard, int(state["real_cursor"]), effective_batch, seed
            )
            extra_ev = None
            extra_null = None
            extra_meta = None
        else:
            sk_arrs, src_np, smp_np, next_sc = _select_skill_batch(
                tok, int(state["skill_cursor"]), effective_batch, seed, phase=phase
            )
            inp_np = sk_arrs["input_ids"]
            lbl_np = sk_arrs["labels"]
            msk_np = sk_arrs["loss_mask"]
            doc_np = sk_arrs["doc_ids"]
            extra_ev = sk_arrs["evidence"]
            extra_null = sk_arrs["is_null"]
            extra_meta = sk_arrs["meta_target"]

        # Forward/backward with automatic step-0 OOM microbatch halving
        model.train()
        opt.zero_grad(set_to_none=True)
        step_loss_t = torch.zeros((), dtype=torch.float32, device=dev)
        try:
            for ga in range(grad_accum):
                s0_i = ga * mb_size
                s1_i = s0_i + mb_size
                mb: dict[str, torch.Tensor] = {
                    "input_ids": _to_device_tensor(inp_np[s0_i:s1_i], torch.long, dev, use_cuda),
                    "labels": _to_device_tensor(lbl_np[s0_i:s1_i], torch.long, dev, use_cuda),
                    "loss_mask": _to_device_tensor(msk_np[s0_i:s1_i], torch.float32, dev, use_cuda),
                    "doc_ids": _to_device_tensor(doc_np[s0_i:s1_i], torch.long, dev, use_cuda),
                }
                if is_skill and extra_ev is not None and extra_null is not None and extra_meta is not None:
                    mb["evidence"] = _to_device_tensor(extra_ev[s0_i:s1_i], torch.float32, dev, use_cuda)
                    mb["is_null"] = _to_device_tensor(extra_null[s0_i:s1_i], torch.float32, dev, use_cuda)
                    mb["meta_target"] = _to_device_tensor(extra_meta[s0_i:s1_i], torch.long, dev, use_cuda)

                if use_cuda and fp16_amp:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        micro = compute_lm_and_aux_loss(model, mb, is_skill=is_skill) / float(grad_accum)
                    assert scaler is not None
                    scaler.scale(micro).backward()
                else:
                    micro = compute_lm_and_aux_loss(model, mb, is_skill=is_skill) / float(grad_accum)
                    micro.backward()
                step_loss_t = step_loss_t + micro.detach().float()
        except torch.cuda.OutOfMemoryError:
            if not use_cuda or mb_size <= 1:
                raise
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            new_mb = max(1, mb_size // 2)
            while new_mb > 1 and effective_batch % new_mb != 0:
                new_mb //= 2
            print(f"{log_prefix}OOM_BACKOFF {job_id}: mb {mb_size} -> {new_mb} (eff_bs={effective_batch})", flush=True)
            mb_size = new_mb
            grad_accum = effective_batch // mb_size
            state["microbatch_size"] = mb_size
            state["grad_accum"] = grad_accum
            continue

        # Update cursors & exposure counters once forward/backward succeeds
        if not is_skill:
            state["real_cursor"] = next_rc
            state["real_windows"] += effective_batch
            state["real_target_tokens"] += int(msk_np.sum())
        else:
            state["skill_cursor"] = next_sc
            state["skill_episodes"] += effective_batch
        state["total_presentations"] += effective_batch

        if step < prefix_updates:
            state["running_prefix_sha256"] = _update_prefix_hash(
                state["running_prefix_sha256"],
                "skill" if is_skill else "real",
                inp_np, lbl_np, msk_np, src_np, smp_np,
            )
            if step + 1 == prefix_updates:
                state["prefix_sha256"] = state["running_prefix_sha256"]

        # Optimizer step (FP16 GradScaler or FP32)
        if scaler is not None and fp16_amp:
            scaler.unscale_(opt)
            gnorm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scale_before = float(scaler.get_scale())
            scaler.step(opt)
            scaler.update()
            scale_after = float(scaler.get_scale())
            if scale_after < scale_before:
                state["scaler_skipped_steps"] += 1
        else:
            gnorm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        step += 1
        state["step"] = step

        should_log = step == 1 or step % log_every == 0 or step == total_updates
        should_save = step in checkpoints or (interrupt_at is not None and step == interrupt_at)
        now_t = time.perf_counter()
        periodic_due = (now_t - last_periodic_save) >= save_interval_s

        if should_log or should_save or periodic_due:
            sl_val = float(step_loss_t.detach().item())
            gn_val = float(gnorm_t.detach().item())
            if not math.isfinite(sl_val) or (not fp16_amp and not math.isfinite(gn_val)):
                state["nonfinite_events"] += 1
            if should_log:
                el = max(float(state["elapsed_s"]) + (now_t - t_start), 1e-6)
                ups = step / el
                vram_mb = (torch.cuda.max_memory_allocated(dev) / (1024 ** 2)) if use_cuda else 0.0
                state["loss_curve"].append({
                    "step": step,
                    "loss": round(sl_val, 5),
                    "lr": round(cur_lr, 8),
                    "grad_norm": round(gn_val, 4) if math.isfinite(gn_val) else None,
                })
                print(
                    f"{log_prefix}step {step:>6d}/{total_updates} | loss={sl_val:.4f} gnorm={gn_val:.3f} "
                    f"lr={cur_lr:.2e} | {ups:.2f} upd/s | vram={vram_mb:.0f}MB | skp={state['scaler_skipped_steps']}",
                    flush=True,
                )
            if step == prefix_updates and str(size_m) == "50":
                state["matched_weight_sha256"] = _save_weights("matched_prefix")
            if step in checkpoints:
                state["milestones"][str(step)] = {
                    "loss": round(sl_val, 5) if math.isfinite(sl_val) else None,
                    "real_windows": int(state["real_windows"]),
                    "real_target_tokens": int(state["real_target_tokens"]),
                    "skill_episodes": int(state["skill_episodes"]),
                }
            if should_save or periodic_due:
                _save_exact_t4(resume_p, model, opt, scaler, state, dev, use_cuda)
                last_periodic_save = now_t

        if interrupt_at is not None and step == interrupt_at:
            state["elapsed_s"] += time.perf_counter() - t_start
            state["preempted"] = True
            _save_exact_t4(resume_p, model, opt, scaler, state, dev, use_cuda)
            raise SystemExit(75)

    state["elapsed_s"] += time.perf_counter() - t_start
    if state["prefix_sha256"] == "00" * 32 and state["running_prefix_sha256"] != "00" * 32:
        state["prefix_sha256"] = state["running_prefix_sha256"]

    final_sha = _save_weights("final")
    peak_vram_mb = round(float(torch.cuda.max_memory_allocated(dev) / (1024 ** 2)), 2) if use_cuda else 0.0
    elapsed_s = max(float(state["elapsed_s"]), 1e-6)
    ups = round(float(total_updates) / elapsed_s, 4)
    eps = round(float(state["total_presentations"]) / elapsed_s, 2)
    tps = round(float(state["real_target_tokens"]) / elapsed_s, 1)

    eval_report = run_full_8angle_evaluation(
        model, tok, val_shard, test_shard,
        tpu_telemetry={
            "accelerator_backend": "cuda_t4x2" if use_cuda else "cpu_fallback",
            "gpu_name": gpu_name,
            "honesty_tag": honesty_tag,
            "fp16_amp": fp16_amp,
            "fused_adamw": used_fused,
            "microbatch_size": mb_size,
            "grad_accum": grad_accum,
            "peak_vram_mb": peak_vram_mb,
            "scaler_skipped_steps": int(state["scaler_skipped_steps"]),
            "elapsed_s": round(elapsed_s, 3),
            "updates_per_s": ups,
            "examples_per_s": eps,
            "real_target_tokens_per_s": tps,
        },
        n_per_family=eval_n_per_family,
        max_lang_windows=eval_max_windows,
        seed_base=992300000 + int(seed) * 1000,
    )
    _atomic_json_save(out_dir / "eval_8angle.json", eval_report)

    s1_summary: dict[str, Any] = (
        {"skipped": True, "reason": "STANDALONE_NO_GAUNTLET_PACKAGE"}
        if (run_gauntlet_checks and not effective_gauntlet)
        else {"skipped": True}
    )
    case_outcomes: dict[str, bool] = {}
    if effective_gauntlet:
        adp = build_x23_gauntlet_adapter(
            model, tok, model_id=job_id,
            training_metadata={
                "seed": seed,
                "n_seeds": 1,
                "effective_batch_size": effective_batch,
                "attempted_updates": total_updates,
                "successful_updates": int(state["step"]),
                "device": str(dev),
                "accelerator": gpu_name,
            },
            domain_axes=eval_report["domain_axes"],
            use_tpu_bridge=False,
        )
        s1 = GauntletBridge.run_v4_stage1_checkpoint(
            adp,
            batch_size=32,
            out_dir=out_dir / "stage1",
            leaderboard_path=out_dir / "stage1" / "GAUNTLET_LEADERBOARD.jsonl",
        )
        s1_summary = {
            "counts": s1.get("counts", {}),
            "has_adapter_error": bool(s1.get("has_adapter_error", False)),
            "warnings": list(s1.get("warnings", [])),
        }
        case_outcomes = dict(s1.get("case_outcomes", {}))

    receipt = {
        "schema": "xavier23-job-receipt-v1",
        "id": job_id,
        "job_id": job_id,
        "size_m": int(state["size_m"]),
        "seed": int(seed),
        "recipe": str(recipe),
        "sham_mode": bool(sham_mode),
        "mode": str(mode),
        "accelerator_backend": "cuda_t4x2" if use_cuda else "cpu_fallback",
        "gpu_name": gpu_name,
        "fp16_amp": fp16_amp,
        "fused_adamw": used_fused,
        "microbatch_size": mb_size,
        "grad_accum": grad_accum,
        "peak_vram_mb": peak_vram_mb,
        "updates_per_s": ups,
        "examples_per_s": eps,
        "real_target_tokens_per_s": tps,
        "scaler_skipped_steps": int(state["scaler_skipped_steps"]),
        "param_inventory": model.parameter_inventory(),
        "successful_updates": int(state["step"]),
        "real_windows": int(state["real_windows"]),
        "real_target_tokens": int(state["real_target_tokens"]),
        "skill_episodes": int(state["skill_episodes"]),
        "total_presentations": int(state["total_presentations"]),
        "shared_prefix_updates": int(prefix_updates),
        "prefix_sha256": str(state["prefix_sha256"]),
        "tokenizer_sha256": tok.artifact_sha256,
        "final_weight_sha256": final_sha,
        "matched_weight_sha256": state.get("matched_weight_sha256"),
        "elapsed_s": round(elapsed_s, 3),
        "nonfinite_events": int(state["nonfinite_events"]),
        "loss_curve": state["loss_curve"],
        "stage0": s0_summary,
        "stage1": s1_summary,
        "eval_summary": {
            "val_bpb": eval_report["angle3_language"]["val"]["bpb"],
            "test_bpb": eval_report["angle3_language"]["test"]["bpb"],
            "phase1_acc": eval_report["angle4_metacognition"]["phase1"]["mean_acc"],
            "shift_acc": eval_report["angle4_metacognition"]["shift"]["mean_acc"],
            "ece": eval_report["angle4_metacognition"]["phase1"]["ece"],
            "null_abstention": eval_report["angle4_metacognition"]["phase1"]["null_abstention_rate"],
            "cache_parity_exact": eval_report["angle8_inference"]["cache_parity_exact"],
        },
        "case_outcomes": case_outcomes,
        "training_metadata": {
            "seed": int(seed),
            "n_seeds": 1,
            "effective_batch_size": int(effective_batch),
            "attempted_updates": int(total_updates),
            "successful_updates": int(state["step"]),
        },
        "targets_per_window_contract": TARGETS_PER_WINDOW,
        "honesty_tag": honesty_tag,
    }
    _atomic_json_save(done_p, receipt)

    # Free working disk after DONE.json and final.pt are safely persisted
    if resume_p.is_file() and (out_dir / "final.pt").is_file():
        resume_p.unlink(missing_ok=True)
    print(
        f"{log_prefix}DONE {job_id} | {elapsed_s:.1f}s | {ups:.2f} upd/s | vram={peak_vram_mb:.0f}MB | "
        f"val_bpb={receipt['eval_summary']['val_bpb']} | p1={receipt['eval_summary']['phase1_acc']}",
        flush=True,
    )
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser(description="Run a single Xavier 23 job on one CUDA GPU")
    ap.add_argument("--job-json", type=Path, required=True)
    args = ap.parse_args()
    cfg = json.loads(args.job_json.read_text(encoding="utf-8"))

    data_root = Path(cfg["data_root"])
    tok = Xavier23Tokenizer.load(data_root / "tokenizer_artifact.json")
    train_shard = dict(np.load(data_root / "shard_train.npz"))
    val_shard = dict(np.load(data_root / "shard_val.npz"))
    test_shard = dict(np.load(data_root / "shard_test.npz"))

    res = run_x23_t4_job(
        job_id=cfg["job_id"],
        size_m=cfg["size_m"],
        seed=int(cfg["seed"]),
        recipe=cfg["recipe"],
        cycles=int(cfg["cycles"]),
        out_dir=Path(cfg["out_dir"]),
        tok=tok,
        train_shard=train_shard,
        val_shard=val_shard,
        test_shard=test_shard,
        source_commit=cfg["source_commit"],
        mode=cfg.get("mode", "full"),
        effective_batch=int(cfg.get("effective_batch", EFFECTIVE_BATCH)),
        microbatch_size=cfg.get("microbatch_size"),
        shared_prefix_updates=cfg.get("shared_prefix_updates"),
        device_index=0,  # isolated via CUDA_VISIBLE_DEVICES per worker process
        n_visible_gpus_total=cfg.get("n_visible_gpus_total"),
        use_fp16=cfg.get("use_fp16"),
        deadline_ts=cfg.get("deadline_ts"),
        save_every_minutes=float(cfg.get("save_every_minutes", 20.0)),
        eval_n_per_family=int(cfg.get("eval_n_per_family", 16)),
        eval_max_windows=int(cfg.get("eval_max_windows", 32)),
        run_gauntlet_checks=bool(cfg.get("run_gauntlet_checks", True)),
        max_steps_override=cfg.get("max_steps_override"),
        log_prefix=str(cfg.get("log_prefix", "")),
    )
    if res.get("status") == "PREEMPTED":
        raise SystemExit(75)


if __name__ == "__main__":
    main()
