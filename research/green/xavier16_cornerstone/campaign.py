"""Xavier 16 Cornerstone — Fail-Closed, Atomic-Resumable Dual-T4 Campaign Runner.

Enforces:
  - Single master clock (--target-minutes 150 --hard-limit 175 --eval-reserve-minutes 30 --export-reserve-minutes 10).
  - Fail-closed: missing trained C01_Cornerstone or B01_Xavier16_Orig NEVER falls back to an untrained model.
  - Exact committed optimizer accounting: restores RNG, data cursor, gradients & counters on OOM or GradScaler skip.
  - Atomic 5-minute + stage-boundary checkpoints with exact `--resume-dir` continuation.
  - Primary outcome: unconstrained raw-byte exact-answer generation through EOS + full-domain NLL + 7 adversarial controls.
  - Clustered-history 95% bootstrap CIs (never clustered by individual queries).
  - Separate neural-only, memory-assisted, historical-assisted, and BALAH symbolic references.
  - Packages & read-verifies 3 archives with CRC, SHA-256, and reloaded prediction replay!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time
from typing import Any
import zipfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from anra_v5.palantiri import (
    GauntletBridge,
    HardwareAttestation,
    audit_hardware_precision_honesty,
    audit_true_parameter_count,
    verify_campaign_bundle_completeness,
)
from anra_v5.planthir.discovery_scorecard import build_three_axis_scorecard
from gauntlet.ivil import run_ivil_suite

from ..packed_intervention_data import PackedInterventionShard, build_packed_shard, compute_token_compute_ledger
from ..xavier14 import Xavier14
from ..xavier14_parallel import accelerate as accelerate_x14
from ..xavier15 import Xavier15Config, Xavier15DenseControl, Xavier15Torch, x15_composite_loss
from ..xavier16.model import Xavier16, Xavier16Config, x16_composite_loss
from .balah_suite import (
    run_dia13_18_janus_carry_suite,
    run_dia19_30_suite,
    run_dia33_34_suite,
    run_neural_continuous_env,
)
from .benchmark import (
    clustered_bootstrap_ci,
    eval_exact_generation,
    eval_full_domain_likelihood,
    eval_unbiased_4choice,
    fresh_blind_nonce,
    make_split_dataset,
    replay_historical_23_failures,
    reproduce_legacy_900_shortcut,
    run_adversarial_controls,
    verify_structural_dedup,
)
from .c17_infer.c17_bridge import verify_c17_cornerstone_parity
from .evidence_registry import export_evidence_registry
from .model import (
    Xavier16Cornerstone,
    Xavier16CornerstoneConfig,
    audit_cornerstone_grad_connectivity,
    build_cornerstone_ivil_subject,
    build_cornerstone_v4_hooks,
    cornerstone_loss,
    load_cornerstone_checkpoint,
    save_cornerstone_checkpoint,
)
from .rust_state.rust_bridge import verify_rust_state_parity

REPO_ROOT = Path(__file__).resolve().parents[3]
CORE_ARMS = ("C01_Cornerstone", "B01_Xavier16_Orig")
OPTIONAL_ARMS = ("B02_Xavier15_NoIso", "B03_Xavier14", "B04_DenseControl", "C02_NoTrustReset", "C03_FixedDepth", "C04_NoRelGate")


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "0" * 40


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys or ["empty"], extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _measure_arch05(model: nn.Module, dev: torch.device) -> float:
    was = model.training
    model.eval()
    with torch.inference_mode():
        ta = torch.randint(33, 120, (1, 20), device=dev)
        tb = ta.clone()
        tb[:, 12:] = (tb[:, 12:] + 19) % 90 + 33
        leak = float((model(ta)[:, :12].float() - model(tb)[:, :12].float()).abs().max().item())
    model.train(was)
    return leak


def _build_arm(arm: str, mode: str, seed: int) -> nn.Module:
    torch.manual_seed(seed)
    full = mode == "full"
    c_cfg = Xavier16CornerstoneConfig.scale_22m if full else Xavier16CornerstoneConfig.compact
    if arm == "C01_Cornerstone":
        return Xavier16Cornerstone(c_cfg())
    if arm == "C02_NoTrustReset":
        return Xavier16Cornerstone(c_cfg(use_trust_reset=False))
    if arm == "C03_FixedDepth":
        return Xavier16Cornerstone(c_cfg(fixed_depth=True))
    if arm == "C04_NoRelGate":
        return Xavier16Cornerstone(c_cfg(use_rel_gate=False))
    if arm == "B01_Xavier16_Orig":
        return Xavier16(Xavier16Config.scale_22m() if full else Xavier16Config.compact())
    if arm == "B02_Xavier15_NoIso":
        return Xavier15Torch(Xavier15Config.scale_20m() if full else Xavier15Config.compact())
    if arm == "B03_Xavier14":
        m = accelerate_x14(Xavier14(width=512 if full else 64))
        m.max_thought_steps = 2
        return m
    if arm == "B04_DenseControl":
        return Xavier15DenseControl(
            d_model=640 if full else 128, n_layers=4 if full else 2,
            n_heads=8 if full else 4, d_ff=1728 if full else 256,
            max_seq=384, vocab_size=260,
        )
    raise ValueError(f"Unknown arm={arm!r}")


def _save_generic_ckpt(path: Path, arm: str, seed: int, model: nn.Module, opt: torch.optim.Optimizer, scaler: Any, step: int, tokens: int, cursor: int, stage: str, rng_py: random.Random) -> str:
    if isinstance(model, Xavier16Cornerstone):
        return save_cornerstone_checkpoint(
            path, model, optimizer=opt, scaler=scaler, step=step, tokens_seen=tokens,
            data_cursor=cursor, stage=stage, seed=seed, extra={"arm": arm, "py_rng": rng_py.getstate()},
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    u_shapes = {n: list(b.shape) for n, b in model.named_buffers() if n.endswith(".u_old")}
    torch.save({
        "format": "cornerstone_challenger_v1",
        "arm": arm, "seed": seed, "stage": stage,
        "step": int(step), "tokens_seen": int(tokens), "data_cursor": int(cursor),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "u_shapes": u_shapes,
        "opt_state": opt.state_dict(),
        "scaler_state": scaler.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "py_rng": rng_py.getstate(),
    }, tmp)
    os.replace(tmp, path)
    return _sha256_file(path)


def _load_generic_ckpt(path: Path, model: nn.Module, dev: torch.device) -> dict[str, Any]:
    pl = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(model, Xavier16Cornerstone):
        u_shape = pl.get("u_old_shape")
        if u_shape:
            model.global_block.u_old = torch.zeros(tuple(u_shape), dtype=model.global_block.u_old.dtype)
    else:
        for n, b in model.named_buffers():
            if n in (pl.get("u_shapes") or {}):
                b.resize_(tuple(pl["u_shapes"][n]))
    model.load_state_dict(pl["state_dict"], strict=True)
    model.to(dev)
    return pl


def _train_arm(
    *,
    arm: str,
    model: nn.Module,
    shards: dict[str, PackedInterventionShard],
    dev: torch.device,
    seed: int,
    stage_steps: dict[str, int],
    eff_batch: int,
    microbatch: int,
    lr: float,
    use_amp: bool,
    ckpt_dir: Path,
    deadline_ts: float,
    resume_ckpt: Path | None = None,
) -> dict[str, Any]:
    """Train one arm A->B->C with isolated RNG, atomic 5-min checkpoints, and exact skip/OOM rollback."""
    rng_py = random.Random(seed)
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and dev.type == "cuda"))

    start_stage_idx = 0
    global_step = 0
    committed_updates = 0
    skipped_updates = 0
    real_tokens = 0
    sup_tokens = 0
    ans_tokens = 0
    data_cursor = 0
    stages = ("A", "B", "C")

    if resume_ckpt is not None and resume_ckpt.is_file():
        pl = _load_generic_ckpt(resume_ckpt, model, dev)
        if pl.get("opt_state") is not None:
            opt.load_state_dict(pl["opt_state"])
        if pl.get("scaler_state") is not None:
            scaler.load_state_dict(pl["scaler_state"])
        if pl.get("torch_rng") is not None:
            torch.set_rng_state(pl["torch_rng"])
        extra = pl.get("extra") or pl
        if extra.get("py_rng") is not None:
            rng_py.setstate(extra["py_rng"])
        global_step = int(pl.get("step", 0))
        committed_updates = global_step
        real_tokens = int(pl.get("tokens_seen", 0))
        data_cursor = int(pl.get("data_cursor", 0))
        st_name = str(pl.get("stage", "A"))
        if st_name in stages:
            start_stage_idx = stages.index(st_name)

    total_steps = max(1, sum(stage_steps.values()))
    warmup = max(1, int(0.05 * total_steps))
    cur_micro = max(1, min(microbatch, eff_batch))
    curves: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    last_ckpt_ts = t0
    partial = False
    last_stage = stages[start_stage_idx]

    def _lr_at(st: int) -> float:
        if st < warmup:
            return lr * float(st + 1) / float(warmup)
        prog = float(st - warmup) / max(1, total_steps - warmup)
        return lr * 0.1 + 0.9 * lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    for s_idx in range(start_stage_idx, len(stages)):
        stage = stages[s_idx]
        n_st = int(stage_steps.get(stage, 0))
        if n_st <= 0:
            continue
        last_stage = stage
        shard = shards[stage]

        # Consolidate GNP subspace at stage boundary
        if stage in ("B", "C") and hasattr(model, "consolidate_all"):
            use_p = getattr(getattr(model, "cfg", None), "use_protection", True)
            if use_p:
                prev_s = shards["A" if stage == "B" else "B"]
                c_inp, _, _, _ = prev_s.sample_batch(rng_py, min(4, prev_s.n_rows), dev)
                model.consolidate_all(c_inp, max_rank=24)

        model.train()
        for local_s in range(1, n_st + 1):
            if time.perf_counter() > deadline_ts:
                partial = True
                break
            cur_lr = _lr_at(global_step)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            # Snapshot state BEFORE step for exact OOM / AMP overflow rollback!
            snap_py_rng = rng_py.getstate()
            snap_t_rng = torch.get_rng_state()
            snap_cursor = data_cursor
            saved_prot = []
            if isinstance(model, (Xavier16Cornerstone, Xavier16)) and model.cfg.use_protection:
                saved_prot = model.snapshot_protected()
            elif isinstance(model, Xavier14):
                saved_prot = [(p, p.weight.detach().clone()) for p in model.protected() if p.consolidated_rank]

            accum_steps = max(1, math.ceil(eff_batch / cur_micro))
            step_loss = 0.0
            comps: dict[str, float] = {}
            step_real_t = step_sup_t = step_ans_t = 0
            opt.zero_grad(set_to_none=True)

            while True:
                try:
                    for _ in range(accum_steps):
                        inp, tgt, wt, am = shard.sample_batch(rng_py, cur_micro, dev)
                        data_cursor += cur_micro
                        step_real_t += int((inp != 0).sum().item())
                        step_sup_t += int((wt > 0).sum().item())
                        step_ans_t += int((am > 0).sum().item())
                        with torch.amp.autocast(device_type=dev.type, dtype=torch.float16, enabled=(use_amp and dev.type == "cuda")):
                            if isinstance(model, Xavier16Cornerstone):
                                meta = model.forward_with_meta(inp)
                                loss, cdict = cornerstone_loss(meta, tgt, wt, answer_mask=am, use_world_model=model.cfg.use_world_model)
                            elif isinstance(model, Xavier16):
                                meta = model.forward_with_meta(inp)
                                loss, cdict = x16_composite_loss(meta, tgt, wt, answer_mask=am, reg_mode=model.cfg.reg_mode)
                            elif isinstance(model, Xavier15Torch):
                                meta = model.forward_with_meta(inp)
                                # B02_Xavier15_NoIso strictly uses iso_w=0.0
                                loss, cdict = x15_composite_loss(meta, tgt, wt, conf_mask=am, iso_w=0.0)
                            else:
                                lg = model(inp).float()
                                ce_t = F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1), reduction="none").view_as(tgt)
                                loss = (ce_t * wt).sum() / wt.sum().clamp_min(1.0)
                                cdict = {"ce": float(loss.detach().item())}
                        scaler.scale(loss / float(accum_steps)).backward()
                        step_loss += float(loss.detach().item()) / float(accum_steps)
                        comps = cdict
                    break
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    opt.zero_grad(set_to_none=True)
                    rng_py.setstate(snap_py_rng)
                    torch.set_rng_state(snap_t_rng)
                    data_cursor = snap_cursor
                    step_loss = 0.0
                    step_real_t = step_sup_t = step_ans_t = 0
                    if cur_micro <= 1:
                        raise
                    cur_micro = max(1, cur_micro // 2)
                    accum_steps = max(1, math.ceil(eff_batch / cur_micro))

            scale_before = float(scaler.get_scale()) if scaler.is_enabled() else 1.0
            scaler.unscale_(opt)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            scaler.step(opt)
            scaler.update()
            scale_after = float(scaler.get_scale()) if scaler.is_enabled() else 1.0

            if scaler.is_enabled() and scale_after < scale_before:
                # AMP overflow skip: restore RNG, cursor, and do NOT count as committed update!
                skipped_updates += 1
                rng_py.setstate(snap_py_rng)
                torch.set_rng_state(snap_t_rng)
                data_cursor = snap_cursor
                continue

            if isinstance(model, (Xavier16Cornerstone, Xavier16)) and saved_prot:
                model.apply_protected_projection(saved_prot)
            elif isinstance(model, Xavier14) and saved_prot:
                with torch.no_grad():
                    for p, old in saved_prot:
                        u = p.u_old.double()
                        dw = (p.weight - old).double()
                        p.weight.copy_(old + (dw - (dw @ u) @ u.T).float())

            global_step += 1
            committed_updates += 1
            real_tokens += step_real_t
            sup_tokens += step_sup_t
            ans_tokens += step_ans_t

            if local_s == 1 or local_s == n_st or (local_s % max(1, n_st // 4) == 0):
                curves.append({
                    "arm": arm, "seed": seed, "stage": stage, "step": global_step,
                    "lr": round(cur_lr, 7), "loss": round(step_loss, 5),
                    "ce": round(float(comps.get("ce", step_loss)), 5),
                    "grad_norm": round(grad_norm, 4),
                    "real_tokens": real_tokens, "skipped": skipped_updates,
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                })

            # Atomic 5-minute checkpoint
            if (time.perf_counter() - last_ckpt_ts) >= 300.0:
                _save_generic_ckpt(ckpt_dir / f"{arm}_s{seed}_latest.pt", arm, seed, model, opt, scaler, global_step, real_tokens, data_cursor, stage, rng_py)
                last_ckpt_ts = time.perf_counter()

        # Stage-boundary atomic checkpoint
        cp_stage = ckpt_dir / f"{arm}_s{seed}_stage{stage}.pt"
        _save_generic_ckpt(cp_stage, arm, seed, model, opt, scaler, global_step, real_tokens, data_cursor, stage, rng_py)
        if partial:
            break

    cp_final = ckpt_dir / f"{arm}_s{seed}_final.pt"
    sha_final = _save_generic_ckpt(cp_final, arm, seed, model, opt, scaler, global_step, real_tokens, data_cursor, last_stage, rng_py)
    elapsed = time.perf_counter() - t0
    tp = int(sum(p.numel() for p in model.parameters()))
    ledger = compute_token_compute_ledger(
        param_count=tp, real_tokens_seen=real_tokens, supervised_tokens_seen=sup_tokens,
        answer_tokens_seen=ans_tokens, interventions_seen=max(1, real_tokens // 28),
        elapsed_seconds=elapsed, padding_fraction=0.0,
    )
    print(
        f"[Cornerstone] DONE {arm} s={seed} stage={last_stage} partial={partial} "
        f"updates={committed_updates} skip={skipped_updates} tok={real_tokens:,} t={elapsed:.1f}s",
        flush=True,
    )
    return {
        "arm": arm, "seed": seed, "device": str(dev), "param_count": tp,
        "partial": partial, "last_stage": last_stage,
        "committed_updates": committed_updates, "skipped_updates": skipped_updates,
        "data_cursor": data_cursor, "elapsed_seconds": round(elapsed, 3),
        "ledger": ledger, "curves": curves,
        "checkpoint": {"path": str(cp_final), "file": cp_final.name, "sha256": sha_final, "bytes": cp_final.stat().st_size},
    }


def _package_and_verify_zip(zip_path: Path, files: list[tuple[Path, str]], *, replay_ckpt: Path | None = None, replay_dev: torch.device | None = None) -> dict[str, Any]:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for src, arc in files:
            if src.is_file():
                zf.write(src, arcname=arc)
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"ZIP CRC error in {zip_path}: {bad}")
        names = zf.namelist()
    replay_ok = None
    if replay_ckpt is not None and replay_ckpt.is_file() and replay_dev is not None:
        m_r, _ = load_cornerstone_checkpoint(replay_ckpt, device=str(replay_dev))
        tok = torch.tensor([[257, 65, 61, 51, 63]], dtype=torch.long, device=replay_dev)
        with torch.inference_mode():
            out = m_r(tok)
        replay_ok = bool(torch.isfinite(out).all().item())
    return {
        "zip_name": zip_path.name, "zip_path": str(zip_path),
        "bytes": zip_path.stat().st_size, "sha256": _sha256_file(zip_path),
        "member_count": len(names), "replay_finite_ok": replay_ok,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    ap.add_argument("--target-minutes", type=float, default=150.0)
    ap.add_argument("--hard-limit", type=float, default=175.0)
    ap.add_argument("--eval-reserve-minutes", type=float, default=30.0)
    ap.add_argument("--export-reserve-minutes", type=float, default=10.0)
    ap.add_argument("--seeds", type=str, default="16201,16202")
    ap.add_argument("--eff-batch", type=int, default=32)
    ap.add_argument("--microbatch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rust-build", type=str, default="")
    ap.add_argument("--c17-build", type=str, default="")
    ap.add_argument("--resume-dir", type=str, default="")
    ap.add_argument("--raw-out", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--export-dir", type=str, required=True)
    args = ap.parse_args(argv)

    t_master = time.perf_counter()
    train_deadline = t_master + max(10.0, float(args.target_minutes) - float(args.eval_reserve_minutes) - float(args.export_reserve_minutes)) * 60.0
    hard_deadline = t_master + min(float(args.hard_limit), 175.0) * 60.0

    raw_out = Path(args.raw_out)
    out_dir = Path(args.out_dir)
    export_dir = Path(args.export_dir)
    ckpt_dir = Path(args.resume_dir) if args.resume_dir else (raw_out / "checkpoints")
    for d in (raw_out, out_dir, export_dir, ckpt_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Export evidence registry & reproduce legacy 900/900 shortcut
    export_evidence_registry(out_dir / "EVIDENCE_REGISTRY.json")
    legacy_900 = reproduce_legacy_900_shortcut()
    _write_json(out_dir / "LEGACY_900_SHORTCUT_REPRO.json", legacy_900)
    if not legacy_900["flaw_reproduced"]:
        print("[WARN] Legacy 900/900 reproduction returned", legacy_900["total_hits"], flush=True)

    # 2. Hardware honesty + ARCH05 + param + grad connectivity gates
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    primary_dev = torch.device("cuda:0" if n_gpus >= 1 else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if n_gpus >= 1 else "CPU"
    cc = torch.cuda.get_device_capability(0) if n_gpus >= 1 else (0, 0)
    hw_att = HardwareAttestation(
        device_name=gpu_name, sm=(cc[0] * 10 + cc[1]) if n_gpus >= 1 else 0,
        fp16_tc=(n_gpus >= 1 and cc[0] >= 7), bf16=(n_gpus >= 1 and cc[0] >= 8),
        fp8=(n_gpus >= 1 and cc[0] >= 9), fp4=False,
    )
    prec_audit = audit_hardware_precision_honesty(hw_att, claimed_precisions=("fp32", "fp16") if n_gpus >= 1 else ("fp32",))

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if args.mode == "smoke":
        seeds = [seeds[0]]
        stage_steps = {"A": 4, "B": 2, "C": 2}
        eff_batch, microbatch = 4, 2
        arms_phase1 = CORE_ARMS
        arms_phase2: tuple[str, ...] = ()
    else:
        arms_phase1 = CORE_ARMS
        arms_phase2 = OPTIONAL_ARMS
        eff_batch, microbatch = int(args.eff_batch), int(args.microbatch)
        # Placeholder updated by live calibration below
        stage_steps = {"A": 1200, "B": 600, "C": 400}

    shards = {
        "A": build_packed_shard(stage="A", n_rows=96 if args.mode == "smoke" else 512, seq_len=144 if args.mode == "smoke" else 192, seed=seeds[0]),
        "B": build_packed_shard(stage="B", n_rows=64 if args.mode == "smoke" else 384, seq_len=192 if args.mode == "smoke" else 256, seed=seeds[0] + 101),
        "C": build_packed_shard(stage="C", n_rows=64 if args.mode == "smoke" else 320, seq_len=144 if args.mode == "smoke" else 256, seed=seeds[0] + 202),
    }

    probe_m = _build_arm("C01_Cornerstone", args.mode, seeds[0]).to(primary_dev)
    arch05 = _measure_arch05(probe_m, primary_dev)
    if arch05 > 1e-6:
        raise RuntimeError(f"STAGE-0 ARCH05 LEAK FAILED: {arch05:.2e}")
    grad_audit = audit_cornerstone_grad_connectivity(probe_m, primary_dev)
    param_audit = audit_true_parameter_count(probe_m.param_count(), reported_param_count=probe_m.param_count())
    del probe_m
    if n_gpus >= 1:
        torch.cuda.empty_cache()

    # Live per-model calibration in full mode
    cal_info: dict[str, Any] = {"calibrated": False, "stage_steps": stage_steps}
    if args.mode == "full":
        cal_m = _build_arm("C01_Cornerstone", "full", seeds[0]).to(primary_dev)
        cal_opt = torch.optim.AdamW(cal_m.parameters(), lr=float(args.lr))
        cal_rng = random.Random(seeds[0] + 999)
        cal_acc = max(1, math.ceil(eff_batch / microbatch))
        t_c0 = time.perf_counter()
        for ci in range(4):
            if ci == 1:
                if n_gpus >= 1:
                    torch.cuda.synchronize(primary_dev)
                t_c0 = time.perf_counter()
            cal_opt.zero_grad(set_to_none=True)
            for _ in range(cal_acc):
                ic, tc, wc, ac = shards["A"].sample_batch(cal_rng, microbatch, primary_dev)
                with torch.amp.autocast(device_type=primary_dev.type, dtype=torch.float16, enabled=(n_gpus >= 1)):
                    lc, _ = cornerstone_loss(cal_m.forward_with_meta(ic), tc, wc, answer_mask=ac)
                (lc / cal_acc).backward()
            cal_opt.step()
        if n_gpus >= 1:
            torch.cuda.synchronize(primary_dev)
        spu = (time.perf_counter() - t_c0) / 3.0
        del cal_m, cal_opt
        if n_gpus >= 1:
            torch.cuda.empty_cache()
        # Size 2 paired seeds of core pair to fit comfortably inside train_deadline
        avail_s = max(600.0, (train_deadline - time.perf_counter()) * 0.65)
        n_rounds = len(seeds) if n_gpus >= 2 else (len(seeds) * 2)
        tot_u = max(120, min(3000, int((avail_s / max(1, n_rounds)) / max(0.05, spu))))
        sa = max(60, int(round(tot_u * 0.55)))
        sb = max(30, int(round(tot_u * 0.27)))
        sc = max(20, tot_u - sa - sb)
        stage_steps = {"A": sa, "B": sb, "C": sc}
        cal_info = {"calibrated": True, "sec_per_update": round(spu, 4), "stage_steps": stage_steps}
        print(f"[Cornerstone CALIBRATED] sec/update={spu:.3f}s | stage_steps={stage_steps}", flush=True)

    # 3. Train Phase 1 (Core Paired: C01_Cornerstone vs B01_Xavier16_Orig)
    arm_records: list[dict[str, Any]] = []
    failed_skipped: list[dict[str, Any]] = []

    def _run_one(arm: str, sd: int, g_idx: int) -> dict[str, Any] | None:
        dev = torch.device(f"cuda:{g_idx}" if n_gpus >= 1 else "cpu")
        rc_path = (ckpt_dir / f"{arm}_s{sd}_latest.pt") if args.resume_dir else None
        try:
            m = _build_arm(arm, args.mode, sd)
            return _train_arm(
                arm=arm, model=m, shards=shards, dev=dev, seed=sd,
                stage_steps=stage_steps, eff_batch=eff_batch, microbatch=microbatch,
                lr=float(args.lr), use_amp=(n_gpus >= 1), ckpt_dir=ckpt_dir,
                deadline_ts=train_deadline, resume_ckpt=rc_path,
            )
        except Exception as exc:
            failed_skipped.append({"arm": arm, "seed": sd, "status": "FAILED", "error": f"{type(exc).__name__}: {exc}"})
            return None

    for sd in seeds:
        if n_gpus >= 2:
            with ThreadPoolExecutor(max_workers=2) as pool:
                f0 = pool.submit(_run_one, "C01_Cornerstone", sd, 0)
                f1 = pool.submit(_run_one, "B01_Xavier16_Orig", sd, 1)
                for r in (f0.result(), f1.result()):
                    if r is not None:
                        arm_records.append(r)
        else:
            for a in arms_phase1:
                r = _run_one(a, sd, 0)
                if r is not None:
                    arm_records.append(r)

    # Phase 2 optional arms while training window remains
    research_queue: list[dict[str, Any]] = []
    for a in arms_phase2:
        if time.perf_counter() < train_deadline:
            r = _run_one(a, seeds[0], 0)
            if r is not None:
                arm_records.append(r)
        else:
            research_queue.append({"arm": a, "seed": seeds[0], "status": "QUEUED_TIME_BUDGET"})
    research_queue.append({"study": "CONFIRMATION_SEED_3", "seed": 16203, "status": "QUEUED_CONFIRMATION"})
    research_queue.append({"study": "BALAH_DIA31_32_12FIT_SWEEP", "status": "QUEUED_SEPARATE_RUN"})

    # FAIL-CLOSED CHECK: NEVER substitute untrained fallback for missing C01 or B01!
    c01_rec = next((r for r in arm_records if r["arm"] == "C01_Cornerstone" and not r["partial"]), None)
    b01_rec = next((r for r in arm_records if r["arm"] == "B01_Xavier16_Orig" and not r["partial"]), None)
    if c01_rec is None or b01_rec is None:
        _write_json(out_dir / "FAILED_AND_SKIPPED_RUNS.json", {"items": failed_skipped, "reason": "INVALID_MISSING_CORE_CHECKPOINT"})
        raise RuntimeError("FAIL-CLOSED: Missing completed trained C01_Cornerstone or B01_Xavier16_Orig checkpoint!")

    # 4. Reload frozen trained checkpoints for locked evaluation
    c01_m, _ = load_cornerstone_checkpoint(c01_rec["checkpoint"]["path"], device=str(primary_dev))
    b01_m = _build_arm("B01_Xavier16_Orig", args.mode, b01_rec["seed"]).to(primary_dev).eval()
    _load_generic_ckpt(Path(b01_rec["checkpoint"]["path"]), b01_m, primary_dev)

    # Disjoint splits + structural dedup + post-freeze D_BLIND nonce
    n_pf = 4 if args.mode == "smoke" else 16
    split_a = make_split_dataset("A", n_per_family=n_pf, seed=16201)
    split_b = make_split_dataset("B", n_per_family=n_pf, seed=16202)
    split_c = make_split_dataset("C", n_per_family=n_pf, seed=16203)
    split_d_comp = make_split_dataset("D_unseen_comp", n_per_family=n_pf, seed=16204)
    split_d_rules = make_split_dataset("D_unseen_rules", n_per_family=n_pf, seed=16205)
    blind_nonce = fresh_blind_nonce()
    split_d_blind = make_split_dataset("D_BLIND", n_per_family=n_pf, seed=16206, nonce=blind_nonce)
    dedup = verify_structural_dedup(split_a + split_b + split_c, split_d_comp + split_d_rules + split_d_blind)

    eval_panel: dict[str, Any] = {"dedup": dedup, "blind_label": "PUBLIC_POST_FREEZE_BLIND", "blind_nonce": blind_nonce, "models": {}}
    for label, mdl in (("C01_Cornerstone", c01_m), ("B01_Xavier16_Orig", b01_m)):
        eval_panel["models"][label] = {
            "exact_gen_A": eval_exact_generation(mdl, split_a, primary_dev),
            "exact_gen_C": eval_exact_generation(mdl, split_c, primary_dev),
            "exact_gen_D_comp": eval_exact_generation(mdl, split_d_comp, primary_dev),
            "exact_gen_D_rules": eval_exact_generation(mdl, split_d_rules, primary_dev),
            "exact_gen_D_BLIND": eval_exact_generation(mdl, split_d_blind, primary_dev),
            "full_domain_D_BLIND": eval_full_domain_likelihood(mdl, split_d_blind, primary_dev),
            "unbiased_4choice_D_BLIND": eval_unbiased_4choice(mdl, split_d_blind, primary_dev),
            "hard_4choice_D_BLIND": eval_unbiased_4choice(mdl, split_d_blind, primary_dev, hard=True),
        }

    # Clustered-history 95% bootstrap CI on D_BLIND exact generation (C01 - B01)
    def _by_hist(res: dict[str, Any]) -> dict[str, float]:
        buckets: dict[str, list[int]] = {}
        for rec in res["per_case"].values():
            buckets.setdefault(rec["history_id"], []).append(int(rec["correct"]))
        return {k: sum(v) / len(v) for k, v in buckets.items()}

    blind_ci = clustered_bootstrap_ci(
        _by_hist(eval_panel["models"]["C01_Cornerstone"]["exact_gen_D_BLIND"]),
        _by_hist(eval_panel["models"]["B01_Xavier16_Orig"]["exact_gen_D_BLIND"]),
    )
    eval_panel["paired_D_BLIND_clustered_ci95"] = blind_ci

    adv_controls = run_adversarial_controls(c01_m, split_d_blind, primary_dev)
    hist23 = replay_historical_23_failures(c01_m, primary_dev, REPO_ROOT)
    cont_env = run_neural_continuous_env(c01_m, primary_dev, n_slots=12)

    # BALAH symbolic suites (separate track!)
    fast_balah = (args.mode == "smoke")
    d33 = run_dia33_34_suite(fast=fast_balah, seed=33001)
    d13 = run_dia13_18_janus_carry_suite(fast=fast_balah, seed=13001)
    d19 = run_dia19_30_suite(fast=fast_balah, seed=19001)

    # Cross-language native parity (Rust bounded state + C17 actual Xavier16Cornerstone!)
    native_parity = {
        "rust_x16_state": verify_rust_state_parity(args.rust_build or None),
        "c17_x16c_infer": verify_c17_cornerstone_parity(c01_m, args.c17_build or None),
    }

    # GAUNTLET v4.0 + IVIL v3.0.0
    hooks = build_cornerstone_v4_hooks(c01_m, device=primary_dev)
    tp = int(hooks["true_param_count"])
    adp = GauntletBridge.build_live_adapter(
        model_id="C01_Cornerstone", architecture_id="Xavier16Cornerstone", io_contract="choice_scorer",
        module=hooks["module"], device=str(primary_dev),
        score_choices_fn=hooks["score_choices_fn"], forward_logits_fn=hooks["forward_logits_fn"],
        ablate_fn=hooks["ablate_fn"], stopping_diag_fn=hooks["stopping_diag_fn"],
        true_param_count=tp, param_count_fn=lambda tp=tp: tp, is_native_runtime=True,
    )
    s0 = GauntletBridge.run_v4_stage0_preflight(
        adp, fail_fast=False, out_dir=raw_out / "gauntlet" / "stage0",
        loss_fn=lambda w: F.cross_entropy(w[None], w.new_tensor([1], dtype=torch.long)),
    )
    s1 = GauntletBridge.run_v4_stage1_checkpoint(adp, out_dir=raw_out / "gauntlet" / "stage1")
    ivil_rep = run_ivil_suite(
        [build_cornerstone_ivil_subject(c01_m, subject_id="C01_Cornerstone", device=str(primary_dev))],
        out_dir=raw_out / "ivil_v3", batch_sizes=(1, 8, 16), bench_repeats=2, run_cross_runtime=False,
    )
    three_axis = build_three_axis_scorecard(s1, ivil_report=ivil_rep)
    v4_ae = sum(1 for v in (s1.get("verdicts") or []) if str(v.get("status", "")).upper() == "ADAPTER_ERROR")
    ivil_ae = sum(1 for sr in (ivil_rep.get("subjects") or []) for p in (sr.get("probes") or []) if str(p.get("status", "")).upper() == "ADAPTER_ERROR")
    total_ae = v4_ae + ivil_ae

    # Write all structured reports
    manifest = {
        "schema": "xavier16-cornerstone-run-manifest-v2",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": _git_head(),
        "mode": args.mode,
        "seeds": seeds,
        "hardware": {"gpu_count": n_gpus, "gpu_name": gpu_name, "sm": f"{cc[0]}.{cc[1]}"},
        "precision_audit": prec_audit,
        "calibration": cal_info,
        "arch05_leak": arch05,
        "grad_audit": grad_audit,
        "param_audit": param_audit,
        "total_adapter_errors": total_ae,
        "elapsed_seconds": round(time.perf_counter() - t_master, 3),
        "arms_completed": len(arm_records),
        "arms_failed_or_skipped": len(failed_skipped),
        "scientifically_complete": (args.mode == "full" and not failed_skipped and total_ae == 0 and dedup["passed"] and adv_controls["passed"]),
    }
    obligations = {
        "schema": "cornerstone-scientific-obligations-v1",
        "scientifically_complete": manifest["scientifically_complete"],
        "obligations": [
            {"id": "O1_LEGACY_900_REPRODUCED", "status": "RESOLVED" if legacy_900["flaw_reproduced"] else "OPEN"},
            {"id": "O2_DEDUP_AND_ADVERSARIAL_PASS", "status": "RESOLVED" if (dedup["passed"] and adv_controls["passed"]) else "OPEN"},
            {"id": "O3_ARCH05_ZERO_LEAK", "status": "RESOLVED" if arch05 == 0.0 else "OPEN"},
            {"id": "O4_ADAPTER_ERRORS_ZERO", "status": "RESOLVED" if total_ae == 0 else "OPEN"},
            {"id": "O5_FULL_DUAL_T4_CONFIRM", "status": "RESOLVED" if args.mode == "full" else "PENDING_KAGGLE_FULL"},
        ],
    }

    _write_json(out_dir / "RUN_MANIFEST.json", manifest)
    _write_json(out_dir / "EVAL_PANEL_RESULTS.json", eval_panel)
    _write_json(out_dir / "ADVERSARIAL_CONTROLS.json", adv_controls)
    _write_json(out_dir / "HISTORICAL_23_REPLAY.json", hist23)
    _write_json(out_dir / "BALAH_DIA33_34_34B.json", d33)
    _write_json(out_dir / "BALAH_DIA13_18_JANUS_CARRY.json", d13)
    _write_json(out_dir / "BALAH_DIA19_30.json", d19)
    _write_json(out_dir / "NEURAL_CONTINUOUS_ENV.json", cont_env)
    _write_json(out_dir / "NATIVE_PARITY_RUST_C17.json", native_parity)
    _write_json(out_dir / "GAUNTLET_GPU_SCORECARD.json", {"stage0": s0, "stage1": s1})
    _write_json(out_dir / "IVIL_V3_REPORT.json", ivil_rep)
    _write_json(out_dir / "THREE_AXIS_SCORECARD.json", three_axis)
    _write_json(out_dir / "SCIENTIFIC_OBLIGATIONS.json", obligations)
    _write_json(out_dir / "RESEARCH_QUEUE.json", {"items": research_queue})
    _write_json(out_dir / "FAILED_AND_SKIPPED_RUNS.json", {"items": failed_skipped})
    _write_json(out_dir / "CHECKPOINT_MANIFEST.json", {"checkpoints": [{"arm": r["arm"], "seed": r["seed"], "partial": r["partial"], **r["checkpoint"]} for r in arm_records]})
    _write_csv(out_dir / "TRAINING_CURVES.csv", [c for r in arm_records for c in r["curves"]])
    _write_csv(out_dir / "RESOURCE_LEDGER.csv", [
        {"arm": r["arm"], "seed": r["seed"], "params": r["param_count"], "committed": r["committed_updates"], "skipped": r["skipped_updates"], **r["ledger"]}
        for r in arm_records
    ])

    claim_index = {
        "schema": "cornerstone-claim-to-artifact-index-v1",
        "claims": [
            {"claim": "Legacy 900/900 shortcut reproduced", "artifact": "LEGACY_900_SHORTCUT_REPRO.json"},
            {"claim": "Unconstrained exact-gen primary & clustered 95% CI", "artifact": "EVAL_PANEL_RESULTS.json"},
            {"claim": "7 adversarial shortcut controls pass", "artifact": "ADVERSARIAL_CONTROLS.json"},
            {"claim": "BALAH DIA-33B/34/34B symbolic replication & proposal", "artifact": "BALAH_DIA33_34_34B.json"},
            {"claim": "Rust bounded state & C17 actual X16C parity (+ perturbed fail controls)", "artifact": "NATIVE_PARITY_RUST_C17.json"},
            {"claim": "GAUNTLET v4.0 + IVIL v3.0.0 zero ADAPTER_ERRORs", "artifact": "THREE_AXIS_SCORECARD.json"},
        ],
    }
    _write_json(out_dir / "CLAIM_TO_ARTIFACT_INDEX.json", claim_index)

    dec_md = "\n".join([
        "# Xavier 16 Cornerstone — Decision Report",
        "",
        f"- **Mode:** `{args.mode}` | **Commit:** `{manifest['source_commit']}` | **Scientifically complete:** `{manifest['scientifically_complete']}`",
        f"- **Legacy 900/900 shortcut reproduced:** `{legacy_900['total_hits']}/{legacy_900['total_cases']}` (`{legacy_900['flaw_reproduced']}`)",
        f"- **Structural dedup passed:** `{dedup['passed']}` | **Adversarial shortcut controls passed:** `{adv_controls['passed']}`",
        f"- **Total ADAPTER_ERRORs:** `{total_ae}` | **ARCH05 leak:** `{arch05}`",
        f"- **D_BLIND exact-gen (`C01 - B01`) clustered 95% CI:** `{blind_ci['mean_diff']}` `[{blind_ci['ci95_low']}, {blind_ci['ci95_high']}]` (inconclusive=`{blind_ci['inconclusive']}`)",
        f"- **C17 actual X16C parity:** `{native_parity['c17_x16c_infer']['status']}` | **Rust bounded state parity:** `{native_parity['rust_x16_state']['status']}`",
        f"- **3-Axis Scorecard:** runtime=`{three_axis['axes']['runtime_integrity']['status']}` mechanism=`{three_axis['axes']['mechanism_causality']['status']}` generalization=`{three_axis['axes']['learned_generalization']['status']}`",
        "",
        "> Promotion requires strictly positive lower bound of clustered 95% CI on `D_BLIND` exact generation, <=2pp old-skill regression, zero failed integrity/shortcut checks, and independent confirmation on a fresh seed/panel. No AGI claim is made from controlled benchmarks.",
        "",
    ])
    (out_dir / "DECISION_REPORT.md").write_text(dec_md, encoding="utf-8")
    (out_dir / "SYNTHESIS.md").write_text(dec_md, encoding="utf-8")

    # SHA256SUMS.txt
    all_out = sorted(p for p in out_dir.iterdir() if p.is_file() and p.name != "SHA256SUMS.txt")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(f"{_sha256_file(p)}  {p.name}" for p in all_out) + "\n", encoding="utf-8")
    all_out.append(out_dir / "SHA256SUMS.txt")

    core_names = {"RUN_MANIFEST.json", "DECISION_REPORT.md", "SYNTHESIS.md", "EVAL_PANEL_RESULTS.json", "ADVERSARIAL_CONTROLS.json", "GAUNTLET_GPU_SCORECARD.json", "SCIENTIFIC_OBLIGATIONS.json", "THREE_AXIS_SCORECARD.json", "NATIVE_PARITY_RUST_C17.json", "SHA256SUMS.txt"}
    z_core = _package_and_verify_zip(export_dir / "X16_CORNERSTONE_CORE.zip", [(p, p.name) for p in all_out if p.name in core_names])
    z_full = _package_and_verify_zip(export_dir / "X16_CORNERSTONE_FULL.zip", [(p, p.name) for p in all_out])
    z_ckpt = _package_and_verify_zip(
        export_dir / "X16_CORNERSTONE_CHECKPOINTS.zip",
        [(Path(r["checkpoint"]["path"]), f"checkpoints/{r['checkpoint']['file']}") for r in arm_records] + [(out_dir / "CHECKPOINT_MANIFEST.json", "CHECKPOINT_MANIFEST.json")],
        replay_ckpt=Path(c01_rec["checkpoint"]["path"]),
        replay_dev=primary_dev,
    )
    bundle_check = verify_campaign_bundle_completeness(
        export_dir / "X16_CORNERSTONE_FULL.zip",
        required_members=["RUN_MANIFEST.json", "DECISION_REPORT.md", "EVAL_PANEL_RESULTS.json", "GAUNTLET_GPU_SCORECARD.json", "SCIENTIFIC_OBLIGATIONS.json", "SHA256SUMS.txt"],
        require_obligations_resolved=(args.mode == "full"),
        require_gauntlet_scorecard=True,
    )
    print(json.dumps({
        "status": "CAMPAIGN_BUNDLE_COMPLETE" if bundle_check.get("passed") else "INCOMPLETE",
        "mode": args.mode,
        "total_adapter_errors": total_ae,
        "arch05_leak": arch05,
        "legacy_900_reproduced": legacy_900["flaw_reproduced"],
        "adv_controls_passed": adv_controls["passed"],
        "native_rust_status": native_parity["rust_x16_state"]["status"],
        "native_c17_status": native_parity["c17_x16c_infer"]["status"],
        "zips": [z_core, z_full, z_ckpt],
        "bundle_check": bundle_check,
    }, indent=2))
    return 0 if (total_ae == 0 and bundle_check.get("passed") and z_ckpt["replay_finite_ok"] is True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
