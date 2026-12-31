"""Hyperion X17 (`hyperion-x17-v1`) — Manifest-Driven, Subprocess-Isolated, Calibrated Campaign.

Preserves every orchestration guarantee proven in `astra_v3/campaign_v3.py` while wiring:
  - `CUDA_VISIBLE_DEVICES={wi}` isolated OS worker subprocesses (`subprocess.Popen` + live
    `[gpu{wi}]` streaming via reader threads + `queue.Queue`, NEVER `ThreadPoolExecutor`).
  - Shared `shared_shards.pt` across workers so both GPUs see bit-identical shards and `eval_s1`.
  - Cross-Branch Audit breakthroughs:
      * Elendril V10 CSB-GSNP v2 + sparse 1/16 replay (`HierarchicalContinualGuard` with
        `max_rank=max(32, d_model // 12)` paired with `SurpriseReplayBuffer`).
      * Arkenstone ARK-007R optional post-stage hysteretic LR decay (`0.5x` on later continual
        stages) + grad clip `1.0`.
      * Cymek FORMATION-DIAG tracking & logging (`clip_fraction`, `ans_tok_acc`, `gold_margin`,
        `loss`, `grad_norm`, `compute_saved_frac`, `real_tokens`, `vram_mb`).
  - Exact resume ordering: load model checkpoint FIRST, THEN construct optimizer, THEN restore
    `opt_state`, `scaler_state`, `guard_state`, `replay_state`, and RNG states.
  - Per-example forgetting matrix (`before_S2` right after S1 vs `after_final` on S1) exposing
    concealed forgetting across every arm including matched-parameter `B01_AstraV3_Ref`.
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
from torch import nn
from torch.nn import functional as F

from anra_v5.planthir.discovery_scorecard import build_three_axis_scorecard
from gauntlet.ivil import run_ivil_suite

from ..xavier16_cornerstone.astra_v3.model_v3 import (
    AstraCornerstoneV3,
    AstraCornerstoneV3Config,
    astra_v3_loss,
    build_astra_v3_ivil_subject,
    load_astra_v3_checkpoint,
    save_astra_v3_checkpoint,
)
from ..xavier16_cornerstone.astra_v3.utf8_packing import (
    PAD,
    EpisodeSpec,
    IntactPackedShard,
    eval_4way_contract,
)
from .benchmarks_x17 import (
    STAGES_8,
    audit_split_against_exposure,
    build_8stage_shards,
    build_depth_gen_suite,
    collect_episode_correctness,
    eval_depth_gen_suite,
    eval_per_example_forgetting,
    eval_real_text_bpb,
    make_hyperion_sealed_cases,
    run_active_voi_benchmark,
    run_hyperion_continuous_env,
)
from .mech_interp_x17 import (
    compute_hyperion_grad_conflicts,
    fit_hyperion_internal_probes,
    probe_depth_difficulty_correlation,
    probe_expert_specialization,
    probe_hypothesis_bank,
    run_hyperion_causal_patching,
)
from .model_x17 import (
    EVALUATION_ID,
    HyperionX17,
    HyperionX17Config,
    build_hyperion_x17_ivil_subject,
    hyperion_x17_loss,
    load_hyperion_x17_checkpoint,
    save_hyperion_x17_checkpoint,
    voi_optimal_action_env,
)
from .optimizer_continual import (
    HierarchicalContinualGuard,
    HyperionMuonHybrid,
    SurpriseReplayBuffer,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
WAVE2_ARMS: tuple[str, ...] = (
    "H01_HyperionX17_Full",
    "H02_NoMultiHyp",
    "H03_NoInduction",
    "H04_NoReplayGuard",
    "H05_AdamWOnly",
    "B01_AstraV3_Ref",
)
SMOKE_STAGES: tuple[str, ...] = ("S1", "S2", "S5", "S6")
SMOKE_STAGE_STEPS: dict[str, int] = {"S1": 4, "S2": 2, "S5": 2, "S6": 2}
CLIP_MAX_NORM = 1.0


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
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "0" * 40


def _is_astra_arm(arm: str) -> bool:
    return arm == "B01_AstraV3_Ref"


def _uses_guard_replay(arm: str) -> bool:
    return arm not in ("H04_NoReplayGuard", "B01_AstraV3_Ref")


def _uses_muon(arm: str) -> bool:
    return arm not in ("H05_AdamWOnly", "B01_AstraV3_Ref")


def _build_arm_model(arm: str, mode: str, seed: int) -> nn.Module:
    full = mode == "full"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if arm == "B01_AstraV3_Ref":
            cfg_fn = AstraCornerstoneV3Config.scale_22m if full else AstraCornerstoneV3Config.compact
            return AstraCornerstoneV3(cfg_fn())
        base = HyperionX17Config.scale_22m if full else HyperionX17Config.compact
        if arm == "H01_HyperionX17_Full":
            return HyperionX17(base())
        if arm == "H02_NoMultiHyp":
            return HyperionX17(base(use_multi_hyp=False))
        if arm == "H03_NoInduction":
            return HyperionX17(base(use_induction_bias=False))
        if arm == "H04_NoReplayGuard":
            return HyperionX17(base(use_protection=False))
        if arm == "H05_AdamWOnly":
            return HyperionX17(base())
    raise ValueError(f"Unknown arm={arm!r}")


def _make_optimizer(arm: str, model: nn.Module, lr: float) -> torch.optim.Optimizer:
    if _uses_muon(arm):
        return HyperionMuonHybrid(
            model,
            lr=lr,
            muon_lr=lr * 5.0,
            weight_decay=0.01,
            muon_3d_experts=True,
        )
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)


def _save_arm_checkpoint(
    arm: str,
    path: Path,
    model: nn.Module,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: Any = None,
    step: int = 0,
    tokens_seen: int = 0,
    data_cursor: int = 0,
    stage: str = "S1",
    seed: int = 17201,
    extra: dict[str, Any] | None = None,
) -> str:
    if _is_astra_arm(arm):
        assert isinstance(model, AstraCornerstoneV3)
        return save_astra_v3_checkpoint(
            path,
            model,
            optimizer=optimizer,
            scaler=scaler,
            step=step,
            tokens_seen=tokens_seen,
            data_cursor=data_cursor,
            stage=stage,
            seed=seed,
            extra=extra,
        )
    assert isinstance(model, HyperionX17)
    return save_hyperion_x17_checkpoint(
        path,
        model,
        optimizer=optimizer,
        scaler=scaler,
        step=step,
        tokens_seen=tokens_seen,
        data_cursor=data_cursor,
        stage=stage,
        seed=seed,
        extra=extra,
    )


def _load_arm_checkpoint(
    arm: str,
    path: str | Path,
    *,
    device: str = "cpu",
    restore_rng: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    if _is_astra_arm(arm):
        return load_astra_v3_checkpoint(path, device=device, restore_rng=restore_rng)
    return load_hyperion_x17_checkpoint(path, device=device, restore_rng=restore_rng)


def _compute_arm_loss(
    arm: str,
    model: nn.Module,
    meta: dict[str, Any],
    tgt: torch.Tensor,
    wt: torch.Tensor,
    am: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if _is_astra_arm(arm):
        return astra_v3_loss(
            meta, tgt, wt, answer_mask=am, use_world_model=bool(model.cfg.use_world_model)
        )
    return hyperion_x17_loss(
        meta, tgt, wt, answer_mask=am, use_world_model=bool(model.cfg.use_world_model)
    )


def _formation_batch_stats(
    logits: torch.Tensor,
    tgt: torch.Tensor,
    am: torch.Tensor,
) -> tuple[float, float, int]:
    """Compute `(ans_tok_acc_sum, gold_margin_sum, n_ans_tokens)` on answer-masked bytes."""
    with torch.no_grad():
        mask = am > 0.5
        n_ans = int(mask.sum().item())
        if n_ans <= 0:
            return 0.0, 0.0, 0
        lg_m = logits.detach().float()[mask]
        tg_m = tgt.detach().long()[mask]
        preds = lg_m.argmax(dim=-1)
        acc_sum = float((preds == tg_m).float().sum().item())
        gold_lg = lg_m.gather(-1, tg_m.unsqueeze(-1)).squeeze(-1)
        if lg_m.size(-1) >= 2:
            top2_v, top2_i = lg_m.topk(2, dim=-1)
            other_best = torch.where(top2_i[:, 0] == tg_m, top2_v[:, 1], top2_v[:, 0])
            margin_sum = float((gold_lg - other_best).sum().item())
        else:
            margin_sum = 0.0
        return acc_sum, margin_sum, n_ans


def _per_example_surprise(
    logits: torch.Tensor,
    tgt: torch.Tensor,
    am: torch.Tensor,
    wt: torch.Tensor,
) -> list[float]:
    """Compute per-example mean NLL surprise over answer tokens (fallback to weighted mask)."""
    with torch.no_grad():
        lg = logits.detach().float()
        B, T, V = lg.shape
        tok_nll = F.cross_entropy(
            lg.reshape(B * T, V), tgt.detach().long().reshape(B * T), reduction="none"
        ).reshape(B, T)
        m = am.detach().float()
        scores: list[float] = []
        for i in range(B):
            mi = m[i]
            if float(mi.sum().item()) < 0.5:
                mi = wt[i].detach().float()
            denom = max(1.0, float(mi.sum().item()))
            val = float((tok_nll[i] * mi).sum().item() / denom)
            scores.append(val if math.isfinite(val) else 0.0)
        return scores


def _serialize_shard(sh: IntactPackedShard) -> dict[str, Any]:
    return {
        "tokens": sh.tokens.cpu(),
        "weights": sh.weights.cpu(),
        "answer_mask": sh.answer_mask.cpu(),
        "doc_ids": sh.doc_ids.cpu(),
        "row_world_ids": list(sh.row_world_ids),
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


def _deserialize_shard(d: dict[str, Any]) -> IntactPackedShard:
    return IntactPackedShard(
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


def _save_shared_shards(
    path: Path,
    shards: dict[str, IntactPackedShard],
    eval_s1: list[EpisodeSpec],
) -> None:
    payload = {
        "shards": {k: _serialize_shard(sh) for k, sh in shards.items()},
        "eval_s1": list(eval_s1),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _load_shared_shards(path: Path) -> tuple[dict[str, IntactPackedShard], list[EpisodeSpec]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if "shards" in payload:
        shards = {k: _deserialize_shard(v) for k, v in payload["shards"].items()}
        eval_s1 = list(payload.get("eval_s1") or [])
        return shards, eval_s1
    # Backward compatibility if a flat dict of shards was saved.
    return {k: _deserialize_shard(v) for k, v in payload.items()}, []


def _calibrate_stage_steps(
    *,
    shards: dict[str, IntactPackedShard],
    active_stages: tuple[str, ...],
    mode: str,
    eff_batch: int,
    microbatch: int,
    lr: float,
    dev: torch.device,
    n_jobs: int,
    n_workers: int,
    train_budget_min: float,
) -> dict[str, Any]:
    """Measure real `H01_HyperionX17_Full` `scale_22m` step time on `dev` for immutable budget."""
    cap = {
        "S1": 360,
        "S2": 180,
        "S3": 180,
        "S4": 180,
        "S5": 150,
        "S6": 150,
        "S7": 150,
        "S8": 150,
    }
    floor = {st: 20 for st in active_stages}
    t_cal = time.perf_counter()
    model = _build_arm_model("H01_HyperionX17_Full", mode, 17201).to(dev)
    opt = _make_optimizer("H01_HyperionX17_Full", model, lr)
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rng = random.Random(17201)
    sh = shards[active_stages[0]]
    cur_micro = max(1, min(microbatch, eff_batch))
    acc = max(1, math.ceil(eff_batch / cur_micro))

    def _one_step() -> None:
        opt.zero_grad(set_to_none=True)
        for _ in range(acc):
            inp, tgt, wt, am, doc_ids, _ = sh.sample_batch(rng, cur_micro, dev)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                meta = model.forward_with_meta(inp, doc_ids=doc_ids)
                loss, _ = hyperion_x17_loss(
                    meta, tgt, wt, answer_mask=am, use_world_model=model.cfg.use_world_model
                )
            scaler.scale(loss / float(acc)).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_MAX_NORM)
        scaler.step(opt)
        scaler.update()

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
    # Reserve 15% slack for consolidation, replay microbatches, checkpointing, and eval overhead.
    usable_s = max(60.0, train_budget_min * 60.0 * 0.85)
    max_total_steps_per_cell = int(usable_s / (cells_per_worker * sec_per_step))
    cap_sum = sum(cap[st] for st in active_stages)
    if max_total_steps_per_cell >= cap_sum:
        stage_steps = {st: cap[st] for st in active_stages}
    else:
        ratio = max(0.0, float(max_total_steps_per_cell) / float(cap_sum))
        stage_steps = {
            st: max(floor[st], int(round(cap[st] * ratio / 10.0) * 10)) for st in active_stages
        }
    proj_min = (sum(stage_steps.values()) * cells_per_worker * sec_per_step) / 60.0
    cal = {
        "calibrated_arm": "H01_HyperionX17_Full",
        "mode": mode,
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
    eval_s1: list[EpisodeSpec],
    active_stages: tuple[str, ...],
    stage_steps: dict[str, int],
    eff_batch: int,
    microbatch: int,
    lr: float,
    post_stage_lr_decay: float,
    ewc_weight: float,
    dev: torch.device,
    state_dir: Path,
    deadline_ts: float,
    resume_ckpt: Path | None = None,
    log_prefix: str = "",
) -> dict[str, Any]:
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    full = mode == "full"
    rng = random.Random(seed)
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    use_gr = _uses_guard_replay(arm)
    replay_every = 16 if full else 2
    decay_start_idx = 4 if len(active_stages) >= 6 else 2

    start_s = 0
    step = 0
    real_toks = 0
    cursor = 0
    skipped = 0
    replay_steps = 0
    clipped_steps = 0
    committed_for_clip = 0
    s1_before_s2_preds: dict[str, bool] | None = None
    guard: HierarchicalContinualGuard | None = None
    replay: SurpriseReplayBuffer | None = None

    if resume_ckpt is not None and resume_ckpt.is_file():
        # CRITICAL RESUME ORDER: load model FIRST, THEN construct optimizer, THEN load states!
        model, pl = _load_arm_checkpoint(arm, resume_ckpt, device=str(dev), restore_rng=True)
        model.to(dev)
        opt = _make_optimizer(arm, model, lr)
        base_lrs = [float(pg["lr"]) for pg in opt.param_groups]
        if pl.get("opt_state") is not None:
            opt.load_state_dict(pl["opt_state"])
            for st_dict in opt.state.values():
                for k, v in st_dict.items():
                    if isinstance(v, torch.Tensor):
                        st_dict[k] = v.to(dev)
        if pl.get("scaler_state") is not None and scaler.is_enabled():
            scaler.load_state_dict(pl["scaler_state"])
        if use_gr:
            guard = HierarchicalContinualGuard(max_rank=max(32, int(model.cfg.d_model) // 12))
            replay = SurpriseReplayBuffer(max_items=512 if full else 128, seed=seed + 777)
        extra = pl.get("extra") or {}
        if guard is not None and extra.get("guard_state") is not None:
            guard.load_state_dict(extra["guard_state"], device=dev)
        if replay is not None and extra.get("replay_state") is not None:
            replay.load_state_dict(extra["replay_state"])
        if dev.type == "cuda" and pl.get("cuda_rng"):
            try:
                cr = pl["cuda_rng"]
                if isinstance(cr, (list, tuple)) and len(cr) > 0:
                    torch.cuda.set_rng_state(cr[0], device=dev)
            except Exception:
                pass
        if extra.get("py_rng") is not None:
            rng.setstate(extra["py_rng"])
        if extra.get("s1_before_s2_preds") is not None:
            s1_before_s2_preds = {str(k): bool(v) for k, v in extra["s1_before_s2_preds"].items()}
        step = int(pl.get("step", 0))
        real_toks = int(pl.get("tokens_seen", 0))
        cursor = int(pl.get("data_cursor", 0))
        st_name = str(pl.get("stage", active_stages[0]))
        if st_name in active_stages:
            # Resume at the next stage after the last completed stage checkpoint if marked.
            st_idx = active_stages.index(st_name)
            start_s = st_idx + (1 if extra.get("stage_completed") else 0)
            start_s = min(start_s, len(active_stages) - 1)
        clipped_steps = int(extra.get("clipped_steps", 0))
        committed_for_clip = int(extra.get("committed_for_clip", step))
        replay_steps = int(extra.get("replay_steps", 0))
        print(
            f"{log_prefix}[RESUME] {arm} s={seed} stage={st_name} start_s={start_s} "
            f"step={step} tok={real_toks} replay_len={len(replay) if replay is not None else 0}",
            flush=True,
        )
    else:
        model = _build_arm_model(arm, mode, seed).to(dev)
        opt = _make_optimizer(arm, model, lr)
        base_lrs = [float(pg["lr"]) for pg in opt.param_groups]
        if use_gr:
            guard = HierarchicalContinualGuard(max_rank=max(32, int(model.cfg.d_model) // 12))
            replay = SurpriseReplayBuffer(max_items=512 if full else 128, seed=seed + 777)

    total_steps = max(1, sum(int(stage_steps.get(st, 0)) for st in active_stages))
    warmup = max(1, int(0.05 * total_steps))
    cur_micro = max(1, min(microbatch, eff_batch))
    t0 = time.perf_counter()
    last_ckpt = t0
    partial = False
    last_stage = active_stages[start_s]
    curves: list[dict[str, Any]] = []
    print(
        f"{log_prefix}[START] {arm} s={seed} params={model.param_count()} dev={dev} "
        f"muon={_uses_muon(arm)} guard_replay={use_gr} stages={stage_steps} "
        f"micro={cur_micro} eff={eff_batch}",
        flush=True,
    )

    def _lr_mult(s: int, s_idx: int) -> float:
        if s < warmup:
            base_m = float(s + 1) / float(warmup)
        else:
            p = float(s - warmup) / max(1, total_steps - warmup)
            base_m = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))
        # Arkenstone ARK-007R post-stage hysteretic LR decay on later continual stages.
        if s_idx >= decay_start_idx and post_stage_lr_decay < 1.0:
            base_m *= float(post_stage_lr_decay)
        return base_m

    def _make_extra(stage_completed: bool) -> dict[str, Any]:
        return {
            "py_rng": rng.getstate(),
            "guard_state": guard.state_dict() if guard is not None else None,
            "replay_state": replay.state_dict() if replay is not None else None,
            "s1_before_s2_preds": s1_before_s2_preds,
            "stage_completed": stage_completed,
            "clipped_steps": clipped_steps,
            "committed_for_clip": committed_for_clip,
            "replay_steps": replay_steps,
        }

    for s_idx in range(start_s, len(active_stages)):
        st = active_stages[s_idx]
        n_st = int(stage_steps.get(st, 0))
        if n_st <= 0:
            continue
        last_stage = st
        sh = shards[st]

        # Consolidate previous stage before updating on the new stage.
        if s_idx > 0:
            prev_st = active_stages[s_idx - 1]
            prev_sh = shards[prev_st]
            c_in, _, _, _, c_doc, _ = prev_sh.sample_batch(rng, min(4, prev_sh.n_rows), dev)
            if guard is not None:
                c_routes = None
                model.eval()
                with torch.no_grad():
                    try:
                        c_meta = model.forward_with_meta(c_in, doc_ids=c_doc)
                        c_routes = c_meta.get("routes")
                    except Exception:
                        c_routes = None
                c_info = guard.consolidate_stage(
                    model,
                    c_in,
                    stage_id=prev_st,
                    doc_ids=c_doc,
                    routes=c_routes,
                    max_rank_per_stage=max(8, guard.max_rank // 4),
                )
                print(
                    f"{log_prefix}[CONSOLIDATE] {arm} s={seed} prev={prev_st}->next={st} "
                    f"ranks={c_info.get('ranks')} ewc={c_info.get('ewc_params_tracked')}",
                    flush=True,
                )
            elif _is_astra_arm(arm) and model.cfg.use_protection:
                rk = model.consolidate_all(c_in, max_rank=24)
                print(
                    f"{log_prefix}[CONSOLIDATE] {arm} s={seed} prev={prev_st}->next={st} rank={rk}",
                    flush=True,
                )

        model.train()
        log_every = max(1, min(50, max(1, n_st // 4)))
        for ls in range(1, n_st + 1):
            if time.perf_counter() > deadline_ts:
                partial = True
                print(
                    f"{log_prefix}[DEADLINE] {arm} s={seed} stage={st} step={step}/{total_steps}",
                    flush=True,
                )
                break
            mult = _lr_mult(step, s_idx)
            for pg, blr in zip(opt.param_groups, base_lrs):
                pg["lr"] = blr * mult
            snap_py = rng.getstate()
            snap_t = torch.get_rng_state()
            snap_cur = cursor
            saved_p = (
                guard.snapshot_protected(model)
                if guard is not None
                else (model.snapshot_protected() if _is_astra_arm(arm) else {})
            )
            acc = max(1, math.ceil(eff_batch / cur_micro))
            step_l = 0.0
            step_rt = 0
            ans_acc_sum = 0.0
            margin_sum = 0.0
            n_ans_tok = 0
            last_saved_frac = 0.0
            did_replay = False
            use_replay_now = (
                replay is not None and s_idx >= 1 and len(replay) > 0 and (ls == 1 or (step % replay_every == 0))
            )
            opt.zero_grad(set_to_none=True)
            while True:
                try:
                    for mi in range(acc):
                        inp, tgt, wt, am, doc_ids, row_ids = sh.sample_batch(rng, cur_micro, dev)
                        cursor += cur_micro
                        step_rt += int((inp != PAD).sum().item())
                        with torch.amp.autocast(
                            device_type=dev.type, dtype=torch.float16, enabled=use_amp
                        ):
                            meta = model.forward_with_meta(inp, doc_ids=doc_ids)
                            loss, _ = _compute_arm_loss(arm, model, meta, tgt, wt, am)
                            if guard is not None and s_idx >= 1 and ewc_weight > 0.0:
                                loss = loss + ewc_weight * guard.ewc_penalty(model)
                        scaler.scale(loss / float(acc)).backward()
                        step_l += float(loss.detach().item()) / float(acc)
                        a_s, m_s, n_a = _formation_batch_stats(meta["logits"], tgt, am)
                        ans_acc_sum += a_s
                        margin_sum += m_s
                        n_ans_tok += n_a
                        if "compute_saved_frac" in meta:
                            last_saved_frac = float(meta["compute_saved_frac"])
                        if guard is not None and meta.get("routes") is not None:
                            guard.observe_routes(meta["routes"])
                        if replay is not None and mi == 0:
                            surprises = _per_example_surprise(meta["logits"], tgt, am, wt)
                            ridx = torch.tensor(row_ids, dtype=torch.long)
                            replay.add_batch(
                                sh.tokens[ridx],
                                sh.weights[ridx],
                                sh.answer_mask[ridx],
                                sh.doc_ids[ridx],
                                st,
                                surprises,
                            )
                    # Sparse 1/16 replay microbatch injection after stage 1 (Elendril V10).
                    if use_replay_now and replay is not None:
                        r_bs = min(cur_micro, len(replay))
                        r_inp, r_tgt, r_wt, r_am, r_doc, _ = replay.sample_shifted_batch(
                            r_bs, device=dev, stage_balance=1.0
                        )
                        step_rt += int((r_inp != PAD).sum().item())
                        with torch.amp.autocast(
                            device_type=dev.type, dtype=torch.float16, enabled=use_amp
                        ):
                            r_meta = model.forward_with_meta(r_inp, doc_ids=r_doc)
                            r_loss, _ = _compute_arm_loss(arm, model, r_meta, r_tgt, r_wt, r_am)
                        scaler.scale(r_loss * 0.5).backward()
                        step_l += 0.5 * float(r_loss.detach().item())
                        did_replay = True
                    break
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    opt.zero_grad(set_to_none=True)
                    rng.setstate(snap_py)
                    torch.set_rng_state(snap_t)
                    cursor = snap_cur
                    step_l = 0.0
                    step_rt = 0
                    ans_acc_sum = 0.0
                    margin_sum = 0.0
                    n_ans_tok = 0
                    did_replay = False
                    if cur_micro <= 1:
                        raise
                    cur_micro = max(1, cur_micro // 2)
                    acc = max(1, math.ceil(eff_batch / cur_micro))
                    print(
                        f"{log_prefix}[OOM-RECOVER] {arm} s={seed} cur_micro={cur_micro} acc={acc}",
                        flush=True,
                    )

            sb = float(scaler.get_scale()) if scaler.is_enabled() else 1.0
            scaler.unscale_(opt)
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_MAX_NORM).item())
            if guard is not None:
                guard.scale_expert_gradients(model)
            scaler.step(opt)
            scaler.update()
            sa = float(scaler.get_scale()) if scaler.is_enabled() else 1.0
            if scaler.is_enabled() and sa < sb:
                skipped += 1
                rng.setstate(snap_py)
                torch.set_rng_state(snap_t)
                cursor = snap_cur
                continue
            if guard is not None and saved_p:
                guard.apply_protected_projection(model, saved_p)
            elif _is_astra_arm(arm) and saved_p:
                model.apply_protected_projection(saved_p)

            step += 1
            real_toks += step_rt
            committed_for_clip += 1
            if gn > CLIP_MAX_NORM:
                clipped_steps += 1
            if did_replay:
                replay_steps += 1
            clip_frac = clipped_steps / max(1, committed_for_clip)
            ans_tok_acc = ans_acc_sum / max(1, n_ans_tok) if n_ans_tok > 0 else 0.0
            gold_margin = margin_sum / max(1, n_ans_tok) if n_ans_tok > 0 else 0.0

            if ls == 1 or ls == n_st or (ls % log_every == 0):
                dt = max(1e-3, time.perf_counter() - t0)
                vram = (
                    int(torch.cuda.memory_allocated(dev) / (1024 * 1024))
                    if dev.type == "cuda"
                    else 0
                )
                print(
                    f"{log_prefix}  [{arm} s={seed} st={st}] step={step}/{total_steps} ({ls}/{n_st}) "
                    f"loss={step_l:.4f} gn={gn:.3f} clip={clip_frac:.3f} "
                    f"ans_acc={ans_tok_acc:.3f} margin={gold_margin:.3f} "
                    f"saved={last_saved_frac:.3f} tok={real_toks} t={dt:.1f}s vram={vram}MB"
                    f"{' [R]' if did_replay else ''}",
                    flush=True,
                )
                curves.append(
                    {
                        "arm": arm,
                        "seed": seed,
                        "stage": st,
                        "step": step,
                        "loss": round(step_l, 5),
                        "grad_norm": round(gn, 4),
                        "clip_fraction": round(clip_frac, 4),
                        "ans_tok_acc": round(ans_tok_acc, 4),
                        "gold_margin": round(gold_margin, 4),
                        "compute_saved_frac": round(last_saved_frac, 4),
                        "real_tokens": real_toks,
                        "vram_mb": vram,
                        "replay_injected": did_replay,
                    }
                )
            if (time.perf_counter() - last_ckpt) >= 300.0:
                _save_arm_checkpoint(
                    arm,
                    state_dir / f"{arm}_s{seed}_latest.pt",
                    model,
                    optimizer=opt,
                    scaler=scaler,
                    step=step,
                    tokens_seen=real_toks,
                    data_cursor=cursor,
                    stage=st,
                    seed=seed,
                    extra=_make_extra(stage_completed=False),
                )
                last_ckpt = time.perf_counter()
                print(f"{log_prefix}[CKPT] {arm} s={seed} saved latest at step={step}", flush=True)

        # Capture exact `before_S2` per-example correctness on S1 right after S1 completes!
        if st == "S1" and not partial and eval_s1:
            model.eval()
            s1_before_s2_preds = collect_episode_correctness(model, eval_s1, dev, max_new_tokens=10)
            n_ok = sum(1 for v in s1_before_s2_preds.values() if v)
            print(
                f"{log_prefix}[FORGET-SNAP] {arm} s={seed} S1 before_S2={n_ok}/{len(s1_before_s2_preds)}",
                flush=True,
            )

        _save_arm_checkpoint(
            arm,
            state_dir / f"{arm}_s{seed}_stage{st}.pt",
            model,
            optimizer=opt,
            scaler=scaler,
            step=step,
            tokens_seen=real_toks,
            data_cursor=cursor,
            stage=st,
            seed=seed,
            extra=_make_extra(stage_completed=not partial),
        )
        if partial:
            break

    cp_final = state_dir / f"{arm}_s{seed}_final.pt"
    sha_f = _save_arm_checkpoint(
        arm,
        cp_final,
        model,
        optimizer=opt,
        scaler=scaler,
        step=step,
        tokens_seen=real_toks,
        data_cursor=cursor,
        stage=last_stage,
        seed=seed,
        extra=_make_extra(stage_completed=not partial),
    )
    final_curve = curves[-1] if curves else {}
    res = {
        "arm": arm,
        "seed": seed,
        "status": "PARTIAL" if partial else "COMPLETED",
        "last_stage": last_stage,
        "committed_updates": step,
        "skipped_updates": skipped,
        "replay_steps": replay_steps,
        "clipped_steps": clipped_steps,
        "clip_fraction": round(clipped_steps / max(1, committed_for_clip), 4),
        "real_tokens": real_toks,
        "data_cursor": cursor,
        "param_count": model.param_count(),
        "uses_muon": _uses_muon(arm),
        "uses_guard_replay": use_gr,
        "guard_ranks": guard.block_ranks() if guard is not None else {},
        "replay_stage_counts": replay.stage_counts() if replay is not None else {},
        "final_formation": final_curve,
        "s1_before_s2_preds": s1_before_s2_preds,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "checkpoint": {
            "path": str(cp_final),
            "file": cp_final.name,
            "sha256": sha_f,
            "bytes": cp_final.stat().st_size,
        },
        "curves": curves,
    }
    _write_json(state_dir / f"{arm}_s{seed}_cell.json", res)
    print(
        f"{log_prefix}[DONE] {arm} s={seed} status={res['status']} steps={step} "
        f"replay={replay_steps} clip={res['clip_fraction']} tok={real_toks} wall={res['elapsed_s']}s",
        flush=True,
    )
    return res


def _run_worker_subprocess_mode(args: argparse.Namespace) -> int:
    """Isolated single-GPU OS process executing one assigned queue of `(arm, seed)` cells."""
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    shards, eval_s1 = _load_shared_shards(Path(args.worker_shards))
    active_stages = tuple(json.loads(args.worker_active_stages))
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
            ck_path = Path(str((prev_c.get("checkpoint") or {}).get("path", "")))
            if prev_c.get("status") == "COMPLETED" and ck_path.is_file():
                print(
                    f"{prefix}[SKIP-DONE] {arm} s={seed} already COMPLETED at "
                    f"step={prev_c.get('committed_updates')}",
                    flush=True,
                )
                out.append(prev_c)
                continue
        rc = (state_dir / f"{arm}_s{seed}_latest.pt") if args.worker_resume else None
        try:
            rem_s = max(0.0, deadline_ts - time.time())
            cell_deadline = time.perf_counter() + rem_s
            res = _train_one_cell(
                arm=str(arm),
                seed=int(seed),
                mode=args.mode,
                shards=shards,
                eval_s1=eval_s1,
                active_stages=active_stages,
                stage_steps=stage_steps,
                eff_batch=int(args.eff_batch),
                microbatch=int(args.microbatch),
                lr=float(args.lr),
                post_stage_lr_decay=float(args.post_stage_lr_decay),
                ewc_weight=float(args.ewc_weight),
                dev=dev,
                state_dir=state_dir,
                deadline_ts=cell_deadline,
                resume_ckpt=rc,
                log_prefix=prefix,
            )
            out.append(res)
        except Exception as exc:
            err = {
                "arm": str(arm),
                "seed": int(seed),
                "gpu": int(args.worker_gpu),
                "error": f"{type(exc).__name__}: {exc}",
            }
            failures.append(err)
            print(f"{prefix}[ERROR] {arm} s={seed}: {err['error']}", flush=True)
            if str(arm) == "H01_HyperionX17_Full" and not any(
                c["arm"] == "H01_HyperionX17_Full" and c["status"] == "COMPLETED" for c in out
            ):
                _write_json(Path(args.worker_result), {"cells": out, "failures": failures})
                raise

    _write_json(Path(args.worker_result), {"cells": out, "failures": failures})
    return 0 if not failures else 1


def _run_dual_gpu_workers(
    *,
    jobs: list[tuple[str, int]],
    mode: str,
    shards_path: Path,
    active_stages: tuple[str, ...],
    stage_steps: dict[str, int],
    eff_batch: int,
    microbatch: int,
    lr: float,
    post_stage_lr_decay: float,
    ewc_weight: float,
    raw_out: Path,
    deadline_epoch: float,
    resume: bool,
    n_workers: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Spawn `n_workers` isolated OS processes (`CUDA_VISIBLE_DEVICES={wi}`), streaming stdout live."""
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
            sys.executable,
            "-B",
            "-m",
            "research.green.hyperion_x17.campaign_x17",
            "--worker-mode",
            "--worker-gpu",
            str(wi),
            "--worker-shards",
            str(shards_path),
            "--worker-active-stages",
            json.dumps(list(active_stages)),
            "--worker-stage-steps",
            json.dumps(stage_steps),
            "--worker-jobs",
            json.dumps(sub_jobs),
            "--worker-result",
            str(res_path),
            "--worker-deadline-epoch",
            str(deadline_epoch),
            "--mode",
            mode,
            "--eff-batch",
            str(eff_batch),
            "--microbatch",
            str(microbatch),
            "--lr",
            str(lr),
            "--post-stage-lr-decay",
            str(post_stage_lr_decay),
            "--ewc-weight",
            str(ewc_weight),
            "--raw-out",
            str(raw_out),
            "--out-dir",
            str(raw_out),
            "--export-dir",
            str(raw_out),
        ]
        if resume:
            cmd.append("--worker-resume")
        print(f"[DISPATCH] Spawning gpu{wi} worker with {len(sub_jobs)} jobs: {sub_jobs}", flush=True)
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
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
            _gidx, line = q.get(timeout=0.5)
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
            failures.append(
                {"worker_gpu": wi, "returncode": rc, "error": f"Worker gpu{wi} exited with code {rc}"}
            )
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
    return {
        "zip_name": zp.name,
        "zip_path": str(zp),
        "bytes": zp.stat().st_size,
        "sha256": _sha256(zp),
        "member_count": cnt,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Hyperion X17 dual-GPU manifest-driven campaign runner.")
    ap.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    ap.add_argument("--target-minutes", type=float, default=150.0)
    ap.add_argument("--hard-limit", type=float, default=175.0)
    ap.add_argument("--seeds", type=str, default="17201,17202")
    ap.add_argument("--eff-batch", type=int, default=32)
    ap.add_argument("--microbatch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--post-stage-lr-decay", type=float, default=0.5)
    ap.add_argument("--ewc-weight", type=float, default=0.01)
    ap.add_argument("--resume-manifest", type=str, default="")
    ap.add_argument("--raw-out", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--export-dir", type=str, required=True)
    # Internal isolated subprocess worker flags
    ap.add_argument("--worker-mode", action="store_true")
    ap.add_argument("--worker-gpu", type=int, default=0)
    ap.add_argument("--worker-shards", type=str, default="")
    ap.add_argument("--worker-active-stages", type=str, default="[]")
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

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    primary_dev = torch.device("cuda:0" if n_gpus >= 1 else "cpu")
    is_smoke = args.mode == "smoke"

    # Build leak-free 8-stage curriculum + intact block-masked shards + D_SEALED.
    print(f"[DATA] Building Hyperion X17 8-stage curriculum (mode={args.mode})...", flush=True)
    curr = build_8stage_shards(
        n_train_per_stage=24 if is_smoke else 160,
        n_eval_per_stage=6 if is_smoke else 24,
        n_rows=20 if is_smoke else 128,
        seq_len=160 if is_smoke else 192,
        fmt="direct",
        seed=17101,
        data_regime="static",
    )
    shards: dict[str, IntactPackedShard] = curr["shards"]
    eval_splits: dict[str, list[EpisodeSpec]] = dict(curr["eval_episodes"])
    all_train_hashes = curr["all_train_hashes"]
    sealed_eps = make_hyperion_sealed_cases(
        n_episodes=6 if is_smoke else 32,
        seed=991717,
        exclude_raw_hashes=all_train_hashes,
    )
    eval_splits["D_SEALED"] = sealed_eps

    dedup_audit = dict(curr["dedup_audit"])
    dedup_audit["D_SEALED"] = audit_split_against_exposure(shards, sealed_eps)
    dedup_all_passed = bool(all(v.get("passed") for v in dedup_audit.values()))
    all_frag_zero = bool(curr["all_fragmentation_zero"])
    print(
        f"[DEDUP] all_passed={dedup_all_passed} all_fragmentation_zero={all_frag_zero}",
        flush=True,
    )

    depth_suite = build_depth_gen_suite(
        n_train_per_depth=8 if is_smoke else 48,
        n_eval_per_depth=4 if is_smoke else 16,
        eval_depths=(2, 4, 6) if is_smoke else (2, 4, 6, 8, 12),
        n_rows=16 if is_smoke else 64,
        seq_len=160 if is_smoke else 192,
        fmt="direct",
        seed=17401,
        exclude_raw_hashes=all_train_hashes,
    )

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    cal_info: dict[str, Any] = {}
    if is_smoke:
        seeds = [seeds[0]]
        arms: tuple[str, ...] = ("H01_HyperionX17_Full", "B01_AstraV3_Ref")
        active_stages: tuple[str, ...] = SMOKE_STAGES
        stage_steps = dict(SMOKE_STAGE_STEPS)
        eff_batch, microbatch = 4, 2
        jobs = [(a, s) for s in seeds for a in arms]
    else:
        arms = WAVE2_ARMS
        active_stages = STAGES_8
        eff_batch, microbatch = int(args.eff_batch), int(args.microbatch)
        jobs = [(a, s) for s in seeds for a in arms]
        if args.resume_manifest and Path(args.resume_manifest).is_file():
            prev_m = json.loads(Path(args.resume_manifest).read_text(encoding="utf-8"))
            stage_steps = dict(prev_m["immutable_stage_steps"])
            microbatch = int(prev_m.get("calibrated_microbatch", microbatch))
            cal_info = {
                "resumed_from": args.resume_manifest,
                "immutable_stage_steps": stage_steps,
            }
            print(
                f"[RESUME-BUDGET] immutable_stage_steps={stage_steps} micro={microbatch}",
                flush=True,
            )
        else:
            cal_info = _calibrate_stage_steps(
                shards=shards,
                active_stages=active_stages,
                mode=args.mode,
                eff_batch=eff_batch,
                microbatch=microbatch,
                lr=float(args.lr),
                dev=primary_dev,
                n_jobs=len(jobs),
                n_workers=2 if n_gpus >= 2 else 1,
                train_budget_min=train_budget_min,
            )
            stage_steps = dict(cal_info["stage_steps"])
            microbatch = int(cal_info["calibrated_microbatch"])
            _write_json(out_dir / "CALIBRATION.json", cal_info)
            _write_json(
                out_dir / "RUN_MANIFEST_INIT.json",
                {
                    "schema": "hyperion-x17-manifest-init",
                    "evaluation_id": EVALUATION_ID,
                    "source_commit": _git_head(),
                    "immutable_stage_steps": stage_steps,
                    "active_stages": list(active_stages),
                    "calibrated_microbatch": microbatch,
                    "eff_batch": eff_batch,
                    "post_stage_lr_decay": float(args.post_stage_lr_decay),
                    "seeds": seeds,
                    "arms": list(arms),
                },
            )

    # Always write shared_shards.pt so dual-GPU subprocess workers see bit-identical shards.
    shards_path = raw_out / "shared_shards.pt"
    _save_shared_shards(shards_path, shards, eval_splits["S1"])

    cells: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    if n_gpus >= 2 and not is_smoke:
        cells, failures = _run_dual_gpu_workers(
            jobs=jobs,
            mode=args.mode,
            shards_path=shards_path,
            active_stages=active_stages,
            stage_steps=stage_steps,
            eff_batch=eff_batch,
            microbatch=microbatch,
            lr=float(args.lr),
            post_stage_lr_decay=float(args.post_stage_lr_decay),
            ewc_weight=float(args.ewc_weight),
            raw_out=raw_out,
            deadline_epoch=deadline_epoch,
            resume=bool(args.resume_manifest),
            n_workers=2,
        )
    else:
        for a, s in jobs:
            cell_json = state_dir / f"{a}_s{s}_cell.json"
            if args.resume_manifest and cell_json.is_file():
                prev_c = json.loads(cell_json.read_text(encoding="utf-8"))
                ck_path = Path(str((prev_c.get("checkpoint") or {}).get("path", "")))
                if prev_c.get("status") == "COMPLETED" and ck_path.is_file():
                    print(
                        f"[SKIP-DONE] {a} s={s} already COMPLETED at "
                        f"step={prev_c.get('committed_updates')}",
                        flush=True,
                    )
                    cells.append(prev_c)
                    continue
            rc = (state_dir / f"{a}_s{s}_latest.pt") if args.resume_manifest else None
            try:
                cells.append(
                    _train_one_cell(
                        arm=a,
                        seed=s,
                        mode=args.mode,
                        shards=shards,
                        eval_s1=eval_splits["S1"],
                        active_stages=active_stages,
                        stage_steps=stage_steps,
                        eff_batch=eff_batch,
                        microbatch=microbatch,
                        lr=float(args.lr),
                        post_stage_lr_decay=float(args.post_stage_lr_decay),
                        ewc_weight=float(args.ewc_weight),
                        dev=primary_dev,
                        state_dir=state_dir,
                        deadline_ts=train_deadline,
                        resume_ckpt=rc,
                    )
                )
            except Exception as exc:
                err = {"arm": a, "seed": s, "error": f"{type(exc).__name__}: {exc}"}
                failures.append(err)
                print(f"[ERROR] {a} s={s}: {err['error']}", flush=True)
                if a == "H01_HyperionX17_Full":
                    _write_json(out_dir / "FAILED_AND_SKIPPED_RUNS.json", {"failures": failures})
                    raise

    _write_json(out_dir / "FAILED_AND_SKIPPED_RUNS.json", {"failures": failures})

    completed = [c for c in cells if c["status"] == "COMPLETED"]
    h01_done = [c for c in completed if c["arm"] == "H01_HyperionX17_Full"]
    if not h01_done:
        raise RuntimeError(
            f"FAIL-CLOSED: No completed H01_HyperionX17_Full checkpoint! failures={failures}"
        )

    # Cymek FORMATION-DIAG artifact across all cells.
    formation_diag = {
        "schema": "hyperion-x17-formation-diag",
        "clip_max_norm": CLIP_MAX_NORM,
        "arms": {
            f"{c['arm']}__s{c['seed']}": {
                "arm": c["arm"],
                "seed": c["seed"],
                "status": c["status"],
                "clip_fraction": c.get("clip_fraction"),
                "replay_steps": c.get("replay_steps", 0),
                "final_formation": c.get("final_formation") or {},
                "curves": c.get("curves") or [],
            }
            for c in cells
        },
    }
    _write_json(out_dir / "FORMATION_DIAG.json", formation_diag)

    # Evaluate every completed checkpoint across active stages + D_SEALED + forgetting matrix + depth-gen.
    eval_panel_keys = list(active_stages) + ["D_SEALED"]
    print(
        f"[EVAL] Evaluating {len(completed)} completed checkpoints across "
        f"{len(eval_panel_keys)} panels x 4 contracts + forgetting matrix + depth-gen...",
        flush=True,
    )
    eval_matrix: dict[str, Any] = {}
    forgetting_matrix: dict[str, Any] = {}
    depth_gen_matrix: dict[str, Any] = {}
    max_new_direct = 10
    max_new_trace = 24 if is_smoke else 40

    for c in completed:
        key = f"{c['arm']}__s{c['seed']}"
        m_ev, _ = _load_arm_checkpoint(c["arm"], c["checkpoint"]["path"], device=str(primary_dev))
        m_ev.eval()
        eval_matrix[key] = {
            "arm": c["arm"],
            "seed": c["seed"],
            "param_count": int(c["param_count"]),
            "checkpoint_sha256": c["checkpoint"]["sha256"],
            "panels": {
                sp: eval_4way_contract(
                    m_ev,
                    eval_splits[sp],
                    primary_dev,
                    max_new_direct=max_new_direct,
                    max_new_trace=max_new_trace,
                )
                for sp in eval_panel_keys
            },
        }
        # Per-example forgetting: `before_S2` (saved right after S1) vs `after_final` on S1.
        before_preds = c.get("s1_before_s2_preds")
        if before_preds is not None:
            after_preds = collect_episode_correctness(
                m_ev, eval_splits["S1"], primary_dev, max_new_tokens=max_new_direct
            )
            forgetting_matrix[key] = eval_per_example_forgetting(before_preds, after_preds)
        depth_gen_matrix[key] = eval_depth_gen_suite(
            m_ev, depth_suite, primary_dev, max_new_tokens=max_new_direct
        )
        del m_ev

    # Deep evaluation suite on primary H01_HyperionX17_Full checkpoint.
    print(
        "[SUITE] Running continuous env, active VOI, real-text bpb, deep mech interp & IVIL v3...",
        flush=True,
    )
    primary_h01, _ = _load_arm_checkpoint(
        "H01_HyperionX17_Full", h01_done[0]["checkpoint"]["path"], device=str(primary_dev)
    )
    primary_h01.eval()

    continuous_env = run_hyperion_continuous_env(
        primary_h01, primary_dev, n_steps=16 if is_smoke else 48, seed=17800, delay=2
    )
    active_voi = run_active_voi_benchmark(
        primary_h01, primary_dev, n_trials=6 if is_smoke else 24, seed=17900, max_queries=4 if is_smoke else 6
    )
    voi_env = voi_optimal_action_env()
    real_text_bpb = eval_real_text_bpb(
        primary_h01, primary_dev, repo_root=REPO_ROOT, seq_len=96 if is_smoke else 128, order=3
    )

    try:
        causal_patching = run_hyperion_causal_patching(primary_h01, primary_dev, seed=17911)
    except Exception as exc:
        causal_patching = {
            "schema": "hyperion-x17-multi-site-causal-patching",
            "status": "ERROR",
            "error": f"{type(exc).__name__}: {exc}",
        }
        print(f"[WARN] run_hyperion_causal_patching failed honestly: {causal_patching['error']}", flush=True)

    hyp_bank_probe = probe_hypothesis_bank(primary_h01, primary_dev, seed=17920)
    depth_corr_probe = probe_depth_difficulty_correlation(
        primary_h01,
        primary_dev,
        depth_episodes=depth_suite["eval_by_depth"],
        n_per_depth=4 if is_smoke else 12,
        depths=depth_suite["eval_depths"],
        seed=17930,
    )
    expert_spec_probe = probe_expert_specialization(
        primary_h01,
        primary_dev,
        stage_episodes={st: eval_splits[st] for st in active_stages},
        n_per_stage=4 if is_smoke else 8,
        seed=17940,
    )
    internal_probes = fit_hyperion_internal_probes(primary_h01, primary_dev, seed=17950)
    b_inp, b_tgt, b_wt, b_am, b_doc, _ = shards["S1"].sample_batch(
        random.Random(17960), min(4, shards["S1"].n_rows), primary_dev
    )
    grad_conflicts = compute_hyperion_grad_conflicts(
        primary_h01, b_inp, b_tgt, b_wt, b_am, doc_ids=b_doc
    )

    # Honest GAUNTLET IVIL v3.0.0 probes (assert zero ADAPTER_ERRORs).
    ivil_subjects = [
        build_hyperion_x17_ivil_subject(
            primary_h01, subject_id="H01_HyperionX17_Full", device=str(primary_dev)
        )
    ]
    b01_done = [c for c in completed if c["arm"] == "B01_AstraV3_Ref"]
    b01_ref_model: nn.Module | None = None
    if b01_done and not is_smoke:
        b01_ref_model, _ = _load_arm_checkpoint(
            "B01_AstraV3_Ref", b01_done[0]["checkpoint"]["path"], device=str(primary_dev)
        )
        b01_ref_model.eval()
        ivil_subjects.append(
            build_astra_v3_ivil_subject(
                b01_ref_model, subject_id="B01_AstraV3_Ref", device=str(primary_dev)
            )
        )

    ivil_rep = run_ivil_suite(
        ivil_subjects,
        out_dir=raw_out / "ivil_v3",
        batch_sizes=(1, 4),
        bench_repeats=1,
        run_cross_runtime=False,
    )
    ivil_ae = sum(
        1
        for sr in ivil_rep["subjects"]
        for p in sr["probes"]
        if str(p["status"]).upper() == "ADAPTER_ERROR"
    )
    three_axis = build_three_axis_scorecard(None, ivil_report=ivil_rep)
    del b01_ref_model

    manifest = {
        "schema": "hyperion-x17-manifest",
        "evaluation_id": EVALUATION_ID,
        "source_commit": _git_head(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
        "seeds": seeds,
        "arms": list(arms),
        "active_stages": list(active_stages),
        "immutable_stage_steps": stage_steps,
        "calibrated_microbatch": microbatch,
        "eff_batch": eff_batch,
        "post_stage_lr_decay": float(args.post_stage_lr_decay),
        "ewc_weight": float(args.ewc_weight),
        "calibration": cal_info,
        "shards_meta": {k: v.to_meta() for k, v in shards.items()},
        "all_fragmentation_zero": all_frag_zero,
        "dedup_all_passed": dedup_all_passed,
        "dedup_audit": dedup_audit,
        "cells": [
            {k: v for k, v in c.items() if k not in ("curves", "s1_before_s2_preds")}
            for c in cells
        ],
        "failed_or_skipped_count": len(failures),
        "ivil_adapter_errors": ivil_ae,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }

    _write_json(out_dir / "RUN_MANIFEST.json", manifest)
    _write_json(out_dir / "EVAL_MATRIX.json", eval_matrix)
    _write_json(out_dir / "FORGETTING_MATRIX.json", forgetting_matrix)
    _write_json(
        out_dir / "DEPTH_GEN_SUITE.json",
        {
            "meta": {
                k: v
                for k, v in depth_suite.items()
                if k not in ("train_shard", "train_episodes", "train_by_depth", "eval_by_depth")
            },
            "eval": depth_gen_matrix,
        },
    )
    _write_json(out_dir / "CONTINUOUS_ENV.json", continuous_env)
    _write_json(out_dir / "ACTIVE_VOI.json", active_voi)
    _write_json(out_dir / "VOI_OPTIMAL_ENV.json", voi_env)
    _write_json(out_dir / "REAL_TEXT_BPB.json", real_text_bpb)
    _write_json(out_dir / "CAUSAL_PATCHING.json", causal_patching)
    _write_json(out_dir / "HYPOTHESIS_BANK_PROBE.json", hyp_bank_probe)
    _write_json(out_dir / "DEPTH_DIFFICULTY_PROBE.json", depth_corr_probe)
    _write_json(out_dir / "EXPERT_SPECIALIZATION_PROBE.json", expert_spec_probe)
    _write_json(out_dir / "INTERNAL_PROBES.json", internal_probes)
    _write_json(out_dir / "GRAD_CONFLICTS.json", grad_conflicts)
    _write_json(out_dir / "IVIL_V3_REPORT.json", ivil_rep)
    _write_json(out_dir / "THREE_AXIS_SCORECARD.json", three_axis)

    h01_key = f"{h01_done[0]['arm']}__s{h01_done[0]['seed']}"
    h01_fg = forgetting_matrix.get(h01_key, {})
    h01_dg = depth_gen_matrix.get(h01_key, {})
    dec_md = "\n".join(
        [
            "# Hyperion X17 (`hyperion-x17-v1`) — Decision Report",
            "",
            f"- **Evaluation ID:** `{EVALUATION_ID}` | **Mode:** `{args.mode}` | **Commit:** `{manifest['source_commit']}`",
            f"- **Active stages:** `{list(active_stages)}` | **Stage steps (immutable):** `{stage_steps}`",
            f"- **Completed cells:** `{len(completed)}/{len(jobs)}` | **Failures:** `{len(failures)}`",
            f"- **Fragmentation zero (all 8 shards):** `{all_frag_zero}` | **Dedup all passed (incl. `D_SEALED`):** `{dedup_all_passed}`",
            f"- **IVIL v3.0.0 ADAPTER_ERRORs:** `{ivil_ae}`",
            f"- **Primary `H01` S1 forgetting (`before_S2` vs `after_final`):** `before={h01_fg.get('before_acc')}`, `after={h01_fg.get('after_acc')}`, `forgotten={h01_fg.get('forgotten')}`, `concealed={h01_fg.get('concealed_forgetting')}`",
            f"- **Primary `H01` depth-gen:** `ID(d<=4)={h01_dg.get('id_acc_d_le_4')}`, `OOD(d>4)={h01_dg.get('ood_acc_d_gt_4')}`",
            f"- **Opaque continuous env:** `copy_blocked={continuous_env['copy_dummy_blocked']}`, `maj_blocked={continuous_env['majority_dummy_blocked']}`, `model={continuous_env['model_acc']}`",
            f"- **Active VOI oracle beats random:** `{active_voi['oracle_beats_random']}` | **VOI 5 actions uniquely optimal:** `{voi_env['all_5_actions_uniquely_optimal']}`",
            f"- **Real-text UTF-8 bpb:** byte-3gram=`{real_text_bpb['byte_ngram_order3_bpb']}` vs neural=`{real_text_bpb['neural_bpb']}`",
            f"- **Causal patching status:** `{causal_patching.get('status', 'OK')}`",
            "",
            "> Every completed checkpoint is evaluated on the 4-way output contract (`direct_bare`, `free_trace`, `forced_answer_marker`, `teacher_forced_gold` diagnostic) plus per-example forgetting matrix. No AGI claim is made from controlled benchmarks.",
            "",
        ]
    )
    (out_dir / "HYPERION_X17_DECISION_REPORT.md").write_text(dec_md, encoding="utf-8")

    files = sorted(p for p in out_dir.iterdir() if p.is_file() and p.name != "SHA256SUMS.txt")
    (out_dir / "SHA256SUMS.txt").write_text(
        "\n".join(f"{_sha256(p)}  {p.name}" for p in files) + "\n", encoding="utf-8"
    )
    files.append(out_dir / "SHA256SUMS.txt")

    z_ana = _pack_zip(export_dir / "X17_HYPERION_ANALYSIS.zip", [(p, p.name) for p in files])
    state_pairs = [
        (Path(c["checkpoint"]["path"]), f"state/{c['checkpoint']['file']}") for c in completed
    ] + [(out_dir / "RUN_MANIFEST.json", "RUN_MANIFEST.json")]
    z_st = _pack_zip(export_dir / "X17_HYPERION_STATE.zip", state_pairs)

    summary = {
        "status": "HYPERION_X17_COMPLETE",
        "evaluation_id": EVALUATION_ID,
        "mode": args.mode,
        "completed_cells": len(completed),
        "failed_cells": len(failures),
        "ivil_adapter_errors": ivil_ae,
        "all_fragmentation_zero": all_frag_zero,
        "dedup_all_passed": dedup_all_passed,
        "causal_patching_status": causal_patching.get("status", "OK"),
        "zips": [z_ana, z_st],
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if (ivil_ae == 0 and dedup_all_passed and all_frag_zero and not failures) else 1


if __name__ == "__main__":
    raise SystemExit(main())
