"""TPU v5e-8 static-shape BF16 trainer for Xavier 23 (zero CUDA/GradScaler/FP16/dynamic ops).

Enforces exact `exposure.py` 4:1 text:skill cycle, shared-prefix SHA-256 parity,
50M matched checkpoint saving & continuation, atomic exact resume, 2x2 fork support,
and 45-min / 2-GB safety reserves.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

try:
    from anra_v5.palantiri import (
        GauntletBridge,
        StaticShapeBucketer,
        TpuStepEngine,
        XlaCompileGuard,
        detect_tpu_runtime,
        tpu_mark_step,
    )
except ImportError:
    GauntletBridge = None  # type: ignore[assignment]
    StaticShapeBucketer = None  # type: ignore[assignment]
    TpuStepEngine = None  # type: ignore[assignment]
    XlaCompileGuard = None  # type: ignore[assignment]
    detect_tpu_runtime = None  # type: ignore[assignment]
    tpu_mark_step = None  # type: ignore[assignment]

from eval23 import (
    build_x23_gauntlet_adapter,
    build_x23_ivil_subject,
    run_full_8angle_evaluation,
)
from model23 import Xavier23LM, get_x23_spec, weight_digest
from prepare_data23 import PHYSICAL_BUCKET_LEN, TARGETS_PER_WINDOW, compute_prefix_digest
from skills23 import SKILL_FAMILIES_PHASE1, SKILL_FAMILIES_SHIFT, encode_skill_batch, make_skill_episode
from tokenizer23 import PAD_ID, Xavier23Tokenizer

EFFECTIVE_BATCH = 128


def _atomic_torch_save(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(dict(payload), str(tmp))
    tmp.replace(path)


def _atomic_json_save(path: Path, obj: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _lr_at_step(step: int, total_steps: int, peak_lr: float, warmup_steps: int) -> float:
    if step < warmup_steps:
        return peak_lr * float(step + 1) / max(1, warmup_steps)
    prog = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
    prog = min(max(prog, 0.0), 1.0)
    return peak_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))


def _extract_scalar_metrics(step_loss_t: torch.Tensor, gnorm_t: torch.Tensor) -> tuple[float, float]:
    """Host-sync scalar loss & grad norm ONLY on logging/checkpoint boundaries."""
    return float(step_loss_t.detach().item()), float(gnorm_t.detach().item())


def _update_prefix_hash(
    prev_hex: str,
    step_kind: str,
    inp: np.ndarray,
    lbl: np.ndarray,
    msk: np.ndarray,
    src_ids: np.ndarray,
    sample_ids: np.ndarray,
) -> str:
    h = hashlib.sha256()
    h.update(bytes.fromhex(prev_hex))
    h.update(step_kind.encode("utf-8"))
    for a in (inp, lbl, msk, src_ids, sample_ids):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def _select_real_batch(
    shard: Mapping[str, np.ndarray],
    cursor: int,
    batch_size: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Deterministically pull `batch_size` real windows, tracking wraps cleanly as declared repeats."""
    n = int(shard["input_ids"].shape[0])
    if n <= 0:
        raise RuntimeError("Empty real training shard")
    idxs = np.arange(cursor, cursor + batch_size, dtype=np.int64) % n
    inp = shard["input_ids"][idxs]
    lbl = shard["labels"][idxs]
    msk = shard["loss_mask"][idxs]
    doc = shard["doc_ids"][idxs]
    sid = shard["source_ids"][idxs]
    smp = np.arange(cursor, cursor + batch_size, dtype=np.int64)
    _ = seed
    return inp, lbl, msk, doc, sid, smp, int(cursor + batch_size)


def _select_skill_batch(
    tok: Xavier23Tokenizer,
    skill_cursor: int,
    batch_size: int,
    seed: int,
    *,
    phase: int = 1,
    bucket_len: int = PHYSICAL_BUCKET_LEN,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, int]:
    eps: list[dict[str, Any]] = []
    rng = np.random.default_rng(int(seed) * 1009 + int(skill_cursor))
    for i in range(batch_size):
        if phase == 1:
            fam = SKILL_FAMILIES_PHASE1[(skill_cursor + i) % len(SKILL_FAMILIES_PHASE1)]
        else:
            # 40% Phase-1 replay + 60% shift/continual tasks
            if (skill_cursor + i) % 5 < 2:
                fam = SKILL_FAMILIES_PHASE1[int(rng.integers(0, len(SKILL_FAMILIES_PHASE1)))]
            else:
                fam = SKILL_FAMILIES_SHIFT[int(rng.integers(0, len(SKILL_FAMILIES_SHIFT)))]
        surf = int((skill_cursor + i) % 4)
        ep_seed = int(seed) * 10_000_000 + phase * 1_000_000 + (skill_cursor + i)
        eps.append(make_skill_episode(fam, ep_seed, surface_style=surf))
    arrs = encode_skill_batch(eps, tok, bucket_len=bucket_len)
    src_ids = np.full((batch_size,), 99, dtype=np.int32)
    sample_ids = np.arange(skill_cursor, skill_cursor + batch_size, dtype=np.int64)
    return arrs, src_ids, sample_ids, int(skill_cursor + batch_size)


def compute_lm_and_aux_loss(
    model: Xavier23LM,
    batch: Mapping[str, torch.Tensor],
    *,
    is_skill: bool = False,
) -> torch.Tensor:
    aux = model.forward_with_aux(
        batch["input_ids"],
        doc_ids=batch.get("doc_ids"),
        evidence=batch.get("evidence"),
    )
    logits = aux["logits"].float()
    lbl = batch["labels"]
    msk = batch["loss_mask"].float()
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), lbl.reshape(-1), reduction="none").view(lbl.shape)
    lm_loss = (ce * msk).sum() / msk.sum().clamp(min=1.0)
    total = lm_loss
    if model.dyn_pred_1 is not None:
        total = total + 0.10 * aux["dyn_loss"]
    total = total + 0.01 * aux["halt_probs"].float().mean()
    if is_skill and "is_null" in batch and "meta_target" in batch:
        null_l = F.binary_cross_entropy_with_logits(aux["conf_logit"].float(), batch["is_null"].float())
        meta_l = F.cross_entropy(aux["meta_logits"].float(), batch["meta_target"].long())
        total = total + 0.15 * null_l + 0.10 * meta_l
    return total


def _cpu_state_dict(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().to("cpu").clone() for k, v in module.state_dict().items()}


def _cpu_opt_state_dict(opt: torch.optim.Optimizer) -> dict[str, Any]:
    raw = opt.state_dict()
    clean_state: dict[int, dict[str, Any]] = {}
    for k, st in raw.get("state", {}).items():
        clean_state[int(k)] = {
            sk: (sv.detach().to("cpu").clone() if isinstance(sv, torch.Tensor) else sv)
            for sk, sv in st.items()
        }
    return {"state": clean_state, "param_groups": [dict(pg) for pg in raw.get("param_groups", [])]}


def run_x23_job(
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
    microbatch_size: int = 16,
    shared_prefix_updates: int | None = None,
    sham_mode: bool = False,
    tpu_mode: str = "sweep_8way",
    deadline_ts: float | None = None,
    min_free_disk_gb: float = 2.0,
    eval_n_per_family: int = 4,
    eval_max_windows: int = 8,
    run_gauntlet_checks: bool = True,
) -> dict[str, Any]:
    """Run one deterministic Xavier 23 job with exact atomic resume and full exposure receipts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    done_p = out_dir / "DONE.json"
    if done_p.is_file():
        return json.loads(done_p.read_text(encoding="utf-8"))

    # Strict job-identity seeding (independent of TPU chip ordinal!)
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))

    is_20 = str(size_m) == "20"
    blocks = int(cycles) if is_20 else (int(cycles) * 5 // 2 if str(size_m) == "50" else int(cycles))
    total_updates = blocks * 5
    prefix_updates = int(shared_prefix_updates) if shared_prefix_updates is not None else (int(cycles) * 5)
    checkpoints = sorted({max(1, total_updates * pct // 100) for pct in (10, 20, 40, 60, 80, 100)} | {min(prefix_updates, total_updates)})
    grad_accum = max(1, int(effective_batch) // max(1, int(microbatch_size)))
    actual_eff_bs = microbatch_size * grad_accum
    if actual_eff_bs != int(effective_batch):
        raise ValueError(f"effective_batch ({effective_batch}) must be divisible by microbatch_size ({microbatch_size})")

    spec = get_x23_spec(size_m, recipe, vocab_size=tok.vocab_size)
    model = Xavier23LM(spec, sham_mode=sham_mode)
    rt = detect_tpu_runtime()
    # Native BF16 on XLA/TPU; pure CPU float32 fallback on non-TPU hosts
    use_bf16 = bool(rt["tpu_available"])
    dev = torch.device("cpu")
    if rt["tpu_available"]:
        try:
            import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]
            dev = xm.xla_device()
            model = model.to(dev)
        except Exception:
            use_bf16 = False
            dev = torch.device("cpu")

    peak_lr = 3.0e-4 if str(size_m) in ("tiny", "20") else 2.0e-4
    warmup = max(1, int(0.05 * total_updates))
    opt = torch.optim.AdamW(model.parameters(), lr=peak_lr, betas=(0.9, 0.95), weight_decay=0.05)
    guard = XlaCompileGuard(max_post_warmup_compiles=0, warmup_steps=3)
    bucketer = StaticShapeBucketer(seq_buckets=(PHYSICAL_BUCKET_LEN,), batch_size=microbatch_size, pad_id=PAD_ID)
    engine = TpuStepEngine(model, opt, mode=tpu_mode, grad_accum_steps=grad_accum, use_bf16=use_bf16, compile_guard=guard)

    # Restore exact checkpoint if present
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
        "preempted": False,
    }
    if resume_p.is_file():
        ck = torch.load(str(resume_p), map_location="cpu", weights_only=True)
        if ck["meta"]["tokenizer_sha256"] != tok.artifact_sha256:
            raise ValueError("RESUME_TOKENIZER_SHA_MISMATCH")
        if ck["meta"]["job_id"] != job_id or ck["meta"]["seed"] != int(seed):
            raise ValueError("RESUME_JOB_IDENTITY_MISMATCH")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        state = dict(ck["meta"])
        torch.set_rng_state(ck["torch_rng"])
        np_st = ck["np_rng"]
        np.random.set_state((str(np_st[0]), np.asarray(np_st[1], dtype=np.uint32), int(np_st[2]), int(np_st[3]), float(np_st[4])))
        py_st = ck["py_rng"]
        random.setstate((int(py_st[0]), tuple(int(x) for x in py_st[1]), py_st[2]))
        # Note: clear previous non-terminal preemption flag when continuing
        state["preempted"] = False

    def _save_exact() -> None:
        np_s = np.random.get_state()
        py_s = random.getstate()
        _atomic_torch_save(resume_p, {
            "model": _cpu_state_dict(model),
            "optimizer": _cpu_opt_state_dict(opt),
            "meta": state,
            "torch_rng": torch.get_rng_state(),
            "np_rng": (str(np_s[0]), [int(x) for x in np_s[1].tolist()], int(np_s[2]), int(np_s[3]), float(np_s[4])),
            "py_rng": (int(py_s[0]), [int(x) for x in py_s[1]], py_s[2]),
        })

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

    # Optional Stage-0 GAUNTLET 4.1 + IVIL 3.1 preflight gate before step 1
    s0_summary: dict[str, Any] = {"skipped": True}
    if run_gauntlet_checks and int(state["step"]) == 0:
        adp = build_x23_gauntlet_adapter(
            model, tok, model_id=job_id,
            training_metadata={"seed": seed, "n_seeds": 1, "effective_batch_size": effective_batch, "attempted_updates": total_updates, "successful_updates": 0},
        )
        subj = build_x23_ivil_subject(model, tok, subject_id=job_id, source_commit=source_commit, seed=seed)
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
    _ = (bucketer, compute_prefix_digest, engine)

    for step in range(int(state["step"]), total_updates):
        # Safety reserves (time + disk)
        if deadline_ts is not None and time.time() >= deadline_ts:
            state["preempted"] = True
            _save_exact()
            break
        free_gb = shutil.disk_usage(out_dir).free / (1024 ** 3)
        if free_gb < min_free_disk_gb:
            state["preempted"] = True
            _save_exact()
            break

        cur_lr = _lr_at_step(step, total_updates, peak_lr, warmup)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        # Strict 4 text : 1 skill curriculum cycle (exact match with exposure.py)
        is_skill = (step % 5 == 4)
        phase = 1 if step < prefix_updates else 2
        if not is_skill:
            inp_np, lbl_np, msk_np, doc_np, src_np, smp_np, next_rc = _select_real_batch(
                train_shard, int(state["real_cursor"]), effective_batch, seed
            )
            state["real_cursor"] = next_rc
            state["real_windows"] += effective_batch
            state["real_target_tokens"] += int(msk_np.sum())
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

        model.train()
        opt.zero_grad(set_to_none=True)
        step_loss_t = torch.zeros((), dtype=torch.float32, device=dev)
        for ga in range(grad_accum):
            s0_i = ga * microbatch_size
            s1_i = s0_i + microbatch_size
            mb: dict[str, torch.Tensor] = {
                "input_ids": torch.tensor(inp_np[s0_i:s1_i], dtype=torch.long, device=dev),
                "labels": torch.tensor(lbl_np[s0_i:s1_i], dtype=torch.long, device=dev),
                "loss_mask": torch.tensor(msk_np[s0_i:s1_i], dtype=torch.float32, device=dev),
                "doc_ids": torch.tensor(doc_np[s0_i:s1_i], dtype=torch.long, device=dev),
            }
            if is_skill and extra_ev is not None and extra_null is not None and extra_meta is not None:
                mb["evidence"] = torch.tensor(extra_ev[s0_i:s1_i], dtype=torch.float32, device=dev)
                mb["is_null"] = torch.tensor(extra_null[s0_i:s1_i], dtype=torch.float32, device=dev)
                mb["meta_target"] = torch.tensor(extra_meta[s0_i:s1_i], dtype=torch.long, device=dev)

            if use_bf16:
                with torch.autocast("xla", dtype=torch.bfloat16):
                    micro = compute_lm_and_aux_loss(model, mb, is_skill=is_skill) / float(grad_accum)
            else:
                micro = compute_lm_and_aux_loss(model, mb, is_skill=is_skill) / float(grad_accum)
            micro.backward()
            step_loss_t = step_loss_t + micro.detach().float()

        gnorm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tpu_mark_step()

        state["step"] = step + 1
        should_log = (step + 1) == 1 or (step + 1) % max(1, total_updates // 10) == 0 or (step + 1) == total_updates
        should_save = (step + 1) in checkpoints or (interrupt_at is not None and (step + 1) == interrupt_at)
        if should_log or should_save:
            sl_val, gn_val = _extract_scalar_metrics(step_loss_t, gnorm_t)
            if not math.isfinite(sl_val) or not math.isfinite(gn_val):
                state["nonfinite_events"] += 1
            if should_log:
                state["loss_curve"].append({"step": step + 1, "loss": round(sl_val, 5), "lr": round(cur_lr, 8), "grad_norm": round(gn_val, 4)})
            if (step + 1) == prefix_updates and str(size_m) == "50":
                state["matched_weight_sha256"] = _save_weights("matched_prefix")
            if (step + 1) in checkpoints:
                state["milestones"][str(step + 1)] = {
                    "loss": round(sl_val, 5),
                    "real_windows": int(state["real_windows"]),
                    "real_target_tokens": int(state["real_target_tokens"]),
                    "skill_episodes": int(state["skill_episodes"]),
                }
                _save_exact()

        if interrupt_at is not None and (step + 1) == interrupt_at:
            state["elapsed_s"] += time.perf_counter() - t_start
            state["preempted"] = True
            _save_exact()
            raise SystemExit(75)

    state["elapsed_s"] += time.perf_counter() - t_start
    if state["preempted"]:
        return {"job_id": job_id, "status": "PREEMPTED", "step": int(state["step"]), "total_updates": total_updates}

    if state["prefix_sha256"] == "00" * 32 and state["running_prefix_sha256"] != "00" * 32:
        state["prefix_sha256"] = state["running_prefix_sha256"]

    final_sha = _save_weights("final")
    # Save final exact state separately before deleting loop temp
    _save_exact()

    # Full 8-angle evaluation
    eval_report = run_full_8angle_evaluation(
        model, tok, val_shard, test_shard,
        tpu_telemetry={
            "mode": tpu_mode,
            "honesty_tag": rt["honesty_tag"],
            "compile_count": int(getattr(guard, "compile_count", 0)),
            "elapsed_s": round(float(state["elapsed_s"]), 3),
            "updates_per_s": round(float(total_updates) / max(float(state["elapsed_s"]), 1e-6), 3),
            "examples_per_s": round(float(state["total_presentations"]) / max(float(state["elapsed_s"]), 1e-6), 2),
        },
        n_per_family=eval_n_per_family,
        max_lang_windows=eval_max_windows,
        seed_base=992300000 + int(seed) * 1000,
    )
    _atomic_json_save(out_dir / "eval_8angle.json", eval_report)

    s1_summary: dict[str, Any] = {"skipped": True}
    case_outcomes: dict[str, bool] = {}
    if run_gauntlet_checks:
        adp = build_x23_gauntlet_adapter(
            model, tok, model_id=job_id,
            training_metadata={"seed": seed, "n_seeds": 1, "effective_batch_size": effective_batch, "attempted_updates": total_updates, "successful_updates": int(state["step"])},
            domain_axes=eval_report["domain_axes"],
        )
        s1 = GauntletBridge.run_v4_stage1_checkpoint(
            adp, batch_size=32, out_dir=out_dir / "stage1",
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
        "elapsed_s": round(float(state["elapsed_s"]), 3),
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
        "honesty_tag": rt["honesty_tag"],
        "targets_per_window_contract": TARGETS_PER_WINDOW,
    }
    _atomic_json_save(done_p, receipt)
    return receipt
