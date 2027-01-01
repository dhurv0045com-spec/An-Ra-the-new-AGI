"""Dual-T4 Palantiri L10 Campaign Runner for JANUS NOVA ONE & TWO (`S20 / S50 / S100` + `PILOT`).

Wires:
  - Stage 0 GAUNTLET v4 Preflight (`fail_fast=True`) + IVIL Stage-0 Causal Leakage Kill Gate (`IVIL-ARCH05`)
  - FP16 AMP (`torch.amp.autocast` + `GradScaler`) + Cosine LR + Grad Checkpointing (`S50/S100`)
  - Phase 1 Base Curriculum + Phase 2 Continual Adaptation + Replay
  - Hot-VRAM GAUNTLET v4 Stage 1 (`14` testers incl. `C01-C07` LIVE!) + IVIL v3.0.0 (`36` probes) + `GAUNTLET-NOVA` (`T1..T8`)
  - GAUNTLET v4 Stage 2 (`G01-G04`) + IVIL Multi-Seed Aggregation + `export_session_archives`
  - Safe `--selfcheck`, `--profile pilot` (RTX 4050 safe), and `--profile full` (5-6+h Kaggle `2 x T4`)!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from anra_v5.palantiri import GauntletBridge, export_session_archives

from .curriculum import (
    PILLARS_PHASE1,
    PILLARS_PHASE2,
    build_gauntlet_stage0_dataset,
    example_to_tokens,
    make_example,
)
from .gauntlet_wiring import (
    build_ivil_subject,
    build_stage0_loss_fns,
    build_v4_adapter,
)
from .nova1_scaled import JanusNovaOneScaledLM
from .nova2_model import JanusNovaTwoModel
from .nova_tests import run_gauntlet_nova_suite
from .specs import BYTE_PAD, collate_byte_batch, get_tier_spec


def _build_model(tier: str, arch: str, *, sham_mode: bool = False, device: torch.device) -> Any:
    spec = get_tier_spec(tier, arch)
    if arch == "nova1":
        return JanusNovaOneScaledLM(spec).to(device)
    if arch == "nova2":
        return JanusNovaTwoModel(spec, sham_mode=sham_mode).to(device)
    raise ValueError(f"Unknown arch: {arch}")


def _gpu_temp_c() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return float(out.splitlines()[0].strip()) if out else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


CURRICULUM_VERSION = "nova12-v2-deep10p"


def _build_job_plan(profile: str, scales: str) -> list[dict[str, Any]]:
    if profile == "pilot":
        return [
            {"job_id": "nova1_pilot_s7", "tier": "pilot", "arch": "nova1", "sham": False, "seed": 7, "p1_steps": 40, "p2_steps": 16, "bs": 8, "grad_accum": 2, "est_min": 1},
            {"job_id": "nova2_pilot_s7", "tier": "pilot", "arch": "nova2", "sham": False, "seed": 7, "p1_steps": 40, "p2_steps": 16, "bs": 8, "grad_accum": 2, "est_min": 1},
        ]
    # Full ~6.5h balanced 2xT4 deep 10-pillar DIA campaign (LPT scheduled across both GPUs!)
    jobs = [
        # S20 (20M) x 2 seeds: 8,000 optimizer steps x eff_bs=48
        {"job_id": "nova1_s20_s7", "tier": "s20", "arch": "nova1", "sham": False, "seed": 7, "p1_steps": 6400, "p2_steps": 1600, "bs": 24, "grad_accum": 2, "est_min": 27},
        {"job_id": "nova2_s20_s7", "tier": "s20", "arch": "nova2", "sham": False, "seed": 7, "p1_steps": 6400, "p2_steps": 1600, "bs": 24, "grad_accum": 2, "est_min": 63},
        {"job_id": "nova1_s20_s19", "tier": "s20", "arch": "nova1", "sham": False, "seed": 19, "p1_steps": 6400, "p2_steps": 1600, "bs": 24, "grad_accum": 2, "est_min": 27},
        {"job_id": "nova2_s20_s19", "tier": "s20", "arch": "nova2", "sham": False, "seed": 19, "p1_steps": 6400, "p2_steps": 1600, "bs": 24, "grad_accum": 2, "est_min": 63},
        # S50 (50M) x 2 seeds + matched Sham control: 10,000 optimizer steps x eff_bs=32
        {"job_id": "nova1_s50_s7", "tier": "s50", "arch": "nova1", "sham": False, "seed": 7, "p1_steps": 8000, "p2_steps": 2000, "bs": 16, "grad_accum": 2, "est_min": 47},
        {"job_id": "nova2_s50_s7", "tier": "s50", "arch": "nova2", "sham": False, "seed": 7, "p1_steps": 8000, "p2_steps": 2000, "bs": 16, "grad_accum": 2, "est_min": 100},
        {"job_id": "nova2_s50_sham_s7", "tier": "s50", "arch": "nova2", "sham": True, "seed": 7, "p1_steps": 8000, "p2_steps": 2000, "bs": 16, "grad_accum": 2, "est_min": 67},
        {"job_id": "nova2_s50_s19", "tier": "s50", "arch": "nova2", "sham": False, "seed": 19, "p1_steps": 8000, "p2_steps": 2000, "bs": 16, "grad_accum": 2, "est_min": 100},
    ]
    if scales == "s20_s50_s100":
        # S100 (100M) flagship pair: 12,000 optimizer steps x eff_bs=24
        jobs.extend([
            {"job_id": "nova1_s100_s7", "tier": "s100", "arch": "nova1", "sham": False, "seed": 7, "p1_steps": 9600, "p2_steps": 2400, "bs": 12, "grad_accum": 2, "est_min": 80},
            {"job_id": "nova2_s100_s7", "tier": "s100", "arch": "nova2", "sham": False, "seed": 7, "p1_steps": 9600, "p2_steps": 2400, "bs": 12, "grad_accum": 2, "est_min": 152},
        ])
    return jobs


def run_single_job(
    job: dict[str, Any],
    *,
    out_root: Path,
    source_commit: str,
    device_str: str,
    profile: str,
    deadline_ts: float | None = None,
) -> dict[str, Any]:
    job_id = str(job["job_id"])
    jdir = out_root / "jobs" / job_id
    jdir.mkdir(parents=True, exist_ok=True)
    receipt_p = jdir / "DONE.json"
    if receipt_p.exists():
        print(f"[NOVA12] Skipping completed job {job_id}", flush=True)
        return json.loads(receipt_p.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    dev = torch.device(device_str)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

    seed = int(job["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = _build_model(job["tier"], job["arch"], sham_mode=bool(job["sham"]), device=dev)
    param_count = int(model.parameter_count())
    use_amp = dev.type == "cuda"

    # 1. Stage 0 GAUNTLET v4 Preflight + IVIL Stage-0 Causal Leakage Kill Gate!
    bs = int(job["bs"])
    grad_accum = max(1, int(job.get("grad_accum", 1)))
    eff_bs = bs * grad_accum
    s0_ds = build_gauntlet_stage0_dataset(seed=999000 + seed)
    loss_fn, w_loss_fn, step_fn = build_stage0_loss_fns(model, seed=9900 + seed)
    v4_adapter = build_v4_adapter(
        model,
        model_id=job_id,
        device=str(dev),
        training_metadata={"seed": seed, "n_seeds": 1, "effective_batch_size": eff_bs, "attempted_updates": int(job["p1_steps"] + job["p2_steps"]), "successful_updates": 0},
    )
    ivil_subj = build_ivil_subject(model, subject_id=job_id, display_name=job_id, source_commit=source_commit, seed=9910 + seed)
    hook_check = GauntletBridge.validate_ivil_subject_hooks(ivil_subj)
    if not hook_check.get("passed", True):
        raise RuntimeError(f"IVIL hook validation failed for {job_id}: {hook_check}")

    s0 = GauntletBridge.run_v4_stage0_preflight(
        v4_adapter,
        dataset=s0_ds,
        loss_fn=loss_fn,
        weighted_loss_fn=w_loss_fn,
        train_step_fn=step_fn,
        out_dir=jdir / "stage0",
        fail_fast=True,
        causal_subject=ivil_subj,
        require_causal_mask=True,
    )
    if not s0.get("preflight_passed", False):
        raise RuntimeError(f"Stage 0 FAILED for {job_id}: {s0.get('counts')}")
    if s0.get("has_adapter_error", False):
        raise RuntimeError(f"Stage 0 ADAPTER_ERROR for {job_id}: {s0.get('adapter_errors')}")

    # 2. Training Phase 1 (base) + Phase 2 (continual adaptation + 40% Phase-1 replay)
    base_lr = 4e-4 if job["tier"] == "pilot" else (3e-4 if job["tier"] == "s20" else (2e-4 if job["tier"] == "s50" else 1.5e-4))
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, betas=(0.9, 0.95), weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    total_steps = int(job["p1_steps"]) + int(job["p2_steps"])
    warmup = max(2, int(0.05 * total_steps))
    rng = np.random.default_rng(seed * 1009 + 17)
    loss_log: list[float] = []
    done_steps = 0
    log_every = max(10, total_steps // 10)
    max_len = 192 if job["tier"] == "pilot" else 256

    for phase in (1, 2):
        n_p = int(job["p1_steps"]) if phase == 1 else int(job["p2_steps"])
        for _ in range(n_p):
            if deadline_ts is not None and time.time() >= deadline_ts:
                print(f"[NOVA12] {job_id}: session deadline reached at step {done_steps}/{total_steps}", flush=True)
                break
            if dev.type == "cuda" and done_steps % 50 == 0 and profile == "pilot":
                tp = _gpu_temp_c()
                if tp is not None and tp > 82.0:
                    raise RuntimeError(f"RTX 4050 temp {tp}C > 82C safety cap!")

            # Cosine LR schedule with linear warmup
            if done_steps < warmup:
                cur_lr = base_lr * (done_steps + 1) / warmup
            else:
                prog = (done_steps - warmup) / max(1, total_steps - warmup)
                cur_lr = base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            opt.zero_grad(set_to_none=True)
            accum_loss_val = 0.0
            for ga_idx in range(grad_accum):
                seqs: list[list[int]] = []
                p_lens: list[int] = []
                nulls: list[float] = []
                for bi in range(bs):
                    if phase == 1:
                        fam = PILLARS_PHASE1[int(rng.integers(0, len(PILLARS_PHASE1)))]
                    else:
                        # 40% Phase-1 replay + 60% Phase-2 novel continual tasks!
                        if rng.random() < 0.40:
                            fam = PILLARS_PHASE1[int(rng.integers(0, len(PILLARS_PHASE1)))]
                        else:
                            fam = PILLARS_PHASE2[int(rng.integers(0, len(PILLARS_PHASE2)))]
                    ex_seed = int(seed * 10_000_000 + phase * 1_000_000 + (done_steps * grad_accum + ga_idx) * bs + bi)
                    surf = int(rng.integers(0, 4))
                    ex = make_example(fam, ex_seed, surface_style=surf)
                    toks, plen, isn = example_to_tokens(ex, max_len=max_len)
                    seqs.append(toks)
                    p_lens.append(plen)
                    nulls.append(isn)

                ids, _ = collate_byte_batch(seqs, device=dev, max_len=max_len)
                null_t = torch.tensor(nulls, dtype=torch.float32, device=dev)

                # Answer-focused LM weighting (0.10 prompt, 1.0 completion)
                tgt = ids[:, 1:].contiguous()
                w_mask = torch.full_like(tgt, 0.10, dtype=torch.float32)
                for bi, pl in enumerate(p_lens):
                    s_idx = max(0, pl - 1)
                    e_idx = min(len(seqs[bi]) - 1, tgt.shape[1])
                    if e_idx > s_idx:
                        w_mask[bi, s_idx:e_idx] = 1.0
                w_mask = w_mask * (tgt != BYTE_PAD).float()

                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    aux = model.forward_with_aux(ids[:, :-1])
                    logits = aux["logits"].float()
                    tok_ce = F.cross_entropy(
                        logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none"
                    ).view(tgt.shape)
                    lm_loss = (tok_ce * w_mask).sum() / w_mask.sum().clamp(min=1.0)
                    null_loss = F.binary_cross_entropy_with_logits(aux["null_logit"].float(), null_t)
                    dyn_loss = aux.get("dyn_loss", torch.zeros((), device=dev, dtype=torch.float32))
                    halt_reg = aux["halt_probs"].float().mean()
                    micro_loss = lm_loss + 0.20 * null_loss + 0.15 * dyn_loss + 0.02 * halt_reg
                    scaled_micro = micro_loss / float(grad_accum)

                scaler.scale(scaled_micro).backward()
                accum_loss_val += float(micro_loss.detach().item()) / float(grad_accum)

            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            done_steps += 1
            if done_steps == 1 or done_steps % log_every == 0 or done_steps == total_steps:
                loss_log.append(round(accum_loss_val, 5))
                print(f"[NOVA12] {job_id} P{phase} step {done_steps}/{total_steps} loss={accum_loss_val:.4f} lr={cur_lr:.2e}", flush=True)

    # Free optimizer & scaler states before Stage 1 / IVIL hot-VRAM evaluation
    del opt, scaler
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Refresh adapter metadata with actual completed updates
    v4_adapter.training_metadata["successful_updates"] = int(done_steps)

    # 3. Hot-VRAM GAUNTLET v4 Stage 1 (`14` testers incl. C01-C07 LIVE!)
    s1 = GauntletBridge.run_v4_stage1_checkpoint(
        v4_adapter,
        batch_size=32,
        out_dir=jdir / "stage1",
        leaderboard_path=jdir / "stage1" / "GAUNTLET_LEADERBOARD.jsonl",
    )
    if s1.get("has_adapter_error", False):
        raise RuntimeError(f"Stage 1 ADAPTER_ERROR for {job_id}: {s1.get('adapter_errors')}")

    # 4. GAUNTLET IVIL v3.0.0 (`36` probes)
    ivil_subj = build_ivil_subject(model, subject_id=job_id, display_name=job_id, source_commit=source_commit, seed=9920 + seed)
    ivil_rep = GauntletBridge.run_ivil_discovery([ivil_subj], out_dir=jdir / "ivil")

    # 5. Custom GAUNTLET-NOVA 8-pillar DIA stress suite (`T1..T8`)
    n_p = 12 if profile == "pilot" else 32
    nova_eval = run_gauntlet_nova_suite(model, seed_base=995000000 + seed * 10000, n_per_pillar=n_p)

    # 6. Save compact FP16 evaluation checkpoint (weights only, clean disk footprint!)
    ckpt_p = jdir / f"{job_id}_fp16.pt"
    fp16_sd = {k: v.detach().cpu().to(torch.float16) for k, v in model.state_dict().items()}
    torch.save({"arch": job["arch"], "tier": job["tier"], "sham": bool(job["sham"]), "spec": model.spec.to_dict(), "state_dict": fp16_sd}, ckpt_p)

    peak_vram_mb = round(torch.cuda.max_memory_allocated(dev) / (1024**2), 2) if dev.type == "cuda" else 0.0
    elapsed = round(time.perf_counter() - t0, 2)
    case_outcomes = dict(s1.get("case_outcomes", {}))
    # Augment with GAUNTLET-NOVA T1..T8 outcomes if Stage 1 had sparse outcomes
    if len(case_outcomes) < 8:
        case_outcomes[f"{job_id}_t2_cf"] = bool(nova_eval["T2_counterfactual_both_pct"] >= 50.0)
        case_outcomes[f"{job_id}_t3_null"] = bool(nova_eval["T3_null_abstention_pct"] >= 50.0)

    receipt = {
        "curriculum_version": CURRICULUM_VERSION,
        "job_id": job_id,
        "tier": job["tier"],
        "arch": job["arch"],
        "sham": bool(job["sham"]),
        "seed": seed,
        "param_count": param_count,
        "device": str(dev),
        "attempted_updates": total_steps,
        "successful_updates": done_steps,
        "elapsed_s": elapsed,
        "peak_vram_mb": peak_vram_mb,
        "gpu_temp_end_c": _gpu_temp_c() if dev.type == "cuda" else None,
        "loss_log": loss_log,
        "stage0_passed": bool(s0.get("preflight_passed", False)),
        "stage0_counts": s0.get("counts", {}),
        "stage1_counts": s1.get("counts", {}),
        "stage1_has_adapter_error": bool(s1.get("has_adapter_error", False)),
        "stage1_warnings": list(s1.get("warnings", [])),
        "ivil_summary": ivil_rep.get("summary", {}) if isinstance(ivil_rep, dict) else {},
        "gauntlet_nova": nova_eval,
        "checkpoint": str(ckpt_p.name),
        "checkpoint_bytes": ckpt_p.stat().st_size,
        "case_outcomes": case_outcomes,
        "training_metadata": {
            "seed": seed,
            "n_seeds": 1,
            "effective_batch_size": eff_bs,
            "grad_accum": grad_accum,
            "attempted_updates": total_steps,
            "successful_updates": done_steps,
        },
    }
    receipt_p.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def _run_lane(
    jobs: list[dict[str, Any]],
    device_str: str,
    kwargs: dict[str, Any],
    *,
    use_subprocess: bool = False,
    profile: str = "pilot",
    scales: str = "s20_s50_s100",
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    out_root: Path = kwargs["out_root"]
    source_commit: str = kwargs["source_commit"]
    for j in jobs:
        if use_subprocess and device_str.startswith("cuda:"):
            gpu_idx = device_str.split(":", 1)[1]
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
            env["OMP_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            env["PYTHONHASHSEED"] = "0"
            cmd = [
                sys.executable, "-B", "-m", "janus_nova_two.campaign",
                "--profile", profile,
                "--scales", scales,
                "--source", source_commit,
                "--out", str(out_root),
                "--device", "cuda:0",
                "--only-job", str(j["job_id"]),
            ]
            if kwargs.get("deadline_ts") is not None:
                rem_min = max(5, int((kwargs["deadline_ts"] - time.time()) // 60))
                cmd.extend(["--session-minutes", str(rem_min), "--export-reserve-minutes", "0"])
            subprocess.check_call(cmd, env=env)
            rec_p = out_root / "jobs" / str(j["job_id"]) / "DONE.json"
            out.append(json.loads(rec_p.read_text(encoding="utf-8")))
        else:
            out.append(run_single_job(j, device_str=device_str, **kwargs))
    return out


def _restore_prior_resume_jobs(kaggle_input_root: Path, out_root: Path) -> int:
    """Restore completed jobs whose `DONE.json` matches `CURRICULUM_VERSION` (rejects legacy v1 archives)."""
    if not kaggle_input_root.is_dir():
        return 0
    restored = 0
    for zp in sorted(kaggle_input_root.rglob("*BALAH_JANUS_NOVA12_RESUME*.zip")):
        try:
            with zipfile.ZipFile(zp, "r") as zf:
                names = set(zf.namelist())
                matching_job_prefixes: set[str] = set()
                for member in sorted(names):
                    if member.startswith("jobs/") and member.endswith("/DONE.json"):
                        try:
                            meta = json.loads(zf.read(member).decode("utf-8"))
                        except (ValueError, UnicodeDecodeError):
                            continue
                        if meta.get("curriculum_version") == CURRICULUM_VERSION:
                            matching_job_prefixes.add(member.rsplit("/", 1)[0] + "/")
                for member in sorted(names):
                    if not member.endswith(("DONE.json", "_fp16.pt")):
                        continue
                    if not any(member.startswith(pref) for pref in matching_job_prefixes):
                        continue
                    dest = out_root / member
                    if not dest.exists():
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        with zf.open(member) as src, dest.open("wb") as dst:
                            shutil.copyfileobj(src, dst)
                        if member.endswith("DONE.json"):
                            restored += 1
        except (OSError, zipfile.BadZipFile):
            continue

    # Second pass: Kaggle auto-unzips uploaded `.zip` datasets into `<dataset>/jobs/<job_id>/DONE.json`
    known_job_ids = {
        str(j["job_id"])
        for profile in ("pilot", "full")
        for j in _build_job_plan(profile, "s20_s50_s100")
    }
    for done_p in sorted(kaggle_input_root.rglob("DONE.json")):
        job_dir = done_p.parent
        if job_dir.parent.name != "jobs" and job_dir.name not in known_job_ids:
            continue
        try:
            meta = json.loads(done_p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if meta.get("curriculum_version") != CURRICULUM_VERSION:
            continue
        dest_dir = out_root / "jobs" / job_dir.name
        for src in sorted(job_dir.iterdir()):
            if src.is_file() and (src.name == "DONE.json" or src.name.endswith("_fp16.pt")):
                dest = dest_dir / src.name
                if not dest.exists():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dest)
                    if src.name == "DONE.json":
                        restored += 1
    return restored


def _write_resume_zip(out_root: Path, final_status_path: Path) -> Path:
    """Export compact RESUME zip with `FINAL_STATUS.json` + all `jobs/*/DONE.json` + `*_fp16.pt`."""
    rz = out_root / "BALAH_JANUS_NOVA12_RESUME.zip"
    with zipfile.ZipFile(rz, "w", compression=zipfile.ZIP_STORED) as zf:
        if final_status_path.is_file():
            zf.write(final_status_path, arcname="FINAL_STATUS.json")
        jobs_dir = out_root / "jobs"
        if jobs_dir.is_dir():
            for p in sorted(jobs_dir.rglob("*")):
                if p.is_file() and (p.name == "DONE.json" or p.name.endswith("_fp16.pt")):
                    zf.write(p, arcname=p.relative_to(out_root).as_posix())
    return rz


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=("pilot", "full"), default="pilot")
    ap.add_argument("--scales", choices=("s20_s50", "s20_s50_s100"), default="s20_s50_s100")
    ap.add_argument("--source", default="local")
    ap.add_argument("--out", type=Path, default=Path("./work/nova12"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--session-minutes", type=int, default=660)
    ap.add_argument("--export-reserve-minutes", type=int, default=30)
    ap.add_argument("--kaggle-input-root", type=Path, default=Path("/kaggle/input"))
    ap.add_argument("--only-job", default=None)
    ap.add_argument("--selfcheck", action="store_true")
    args = ap.parse_args()

    if args.selfcheck:
        for t in ("pilot", "s20", "s50", "s100"):
            m1 = _build_model(t, "nova1", device=torch.device("cpu"))
            m2 = _build_model(t, "nova2", device=torch.device("cpu"))
            p1, p2 = m1.parameter_count(), m2.parameter_count()
            print(f"SELFCHECK {t.upper()}: nova1={p1:,} nova2={p2:,} diff={100*(p2-p1)/p1:+.2f}%")
        print("SELFCHECK_PASS")
        return

    out_root = args.out.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    jobs = _build_job_plan(args.profile, args.scales)
    deadline_ts = time.time() + max(60, (args.session_minutes - args.export_reserve_minutes) * 60) if args.profile == "full" else None

    if args.only_job is not None:
        matched = [j for j in jobs if j["job_id"] == args.only_job]
        if not matched:
            raise ValueError(f"Unknown --only-job={args.only_job!r}")
        dev_str = "cuda:0" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)
        run_single_job(
            matched[0],
            out_root=out_root,
            source_commit=args.source,
            device_str=dev_str,
            profile=args.profile,
            deadline_ts=deadline_ts,
        )
        return

    restored_n = _restore_prior_resume_jobs(args.kaggle_input_root, out_root)
    if restored_n > 0:
        print(f"[NOVA12] Restored {restored_n} completed jobs from prior resume archive/dataset.", flush=True)

    completed_by_id: dict[str, dict[str, Any]] = {}
    pending_jobs: list[dict[str, Any]] = []
    for j in jobs:
        jid = str(j["job_id"])
        rec_p = out_root / "jobs" / jid / "DONE.json"
        if rec_p.is_file():
            completed_by_id[jid] = json.loads(rec_p.read_text(encoding="utf-8"))
        else:
            pending_jobs.append(j)

    if completed_by_id:
        print(f"[NOVA12] Skipping {len(completed_by_id)} completed jobs: {sorted(completed_by_id)}", flush=True)
    print(f"[NOVA12] Pending {len(pending_jobs)} jobs: {[j['job_id'] for j in pending_jobs]}", flush=True)

    if args.device == "auto":
        n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
        lanes = [f"cuda:{i}" for i in range(min(2, n_gpu))] if n_gpu > 0 else ["cpu"]
    else:
        lanes = [args.device]

    print(f"[NOVA12] profile={args.profile} scales={args.scales} jobs={len(jobs)} pending={len(pending_jobs)} lanes={lanes}", flush=True)
    kwargs = {"out_root": out_root, "source_commit": args.source, "profile": args.profile, "deadline_ts": deadline_ts}

    new_results: list[dict[str, Any]] = []
    try:
        if len(lanes) >= 2 and len(pending_jobs) >= 2:
            # Greedy LPT (Longest Processing Time first) lane balancing across GPUs
            lane_lists: list[list[dict[str, Any]]] = [[] for _ in lanes]
            lane_loads: list[float] = [0.0 for _ in lanes]
            for j in sorted(pending_jobs, key=lambda item: float(item.get("est_min", 10)), reverse=True):
                pick_idx = min(range(len(lanes)), key=lambda i: lane_loads[i])
                lane_lists[pick_idx].append(j)
                lane_loads[pick_idx] += float(j.get("est_min", 10))
            active_lanes = [(lanes[i], lane_lists[i]) for i in range(len(lanes)) if lane_lists[i]]
            for i, (ld, ljs) in enumerate(active_lanes):
                print(f"[NOVA12] LPT Lane {ld}: est={lane_loads[i]:.0f}m jobs={[j['job_id'] for j in ljs]}", flush=True)
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(active_lanes)) as ex:
                futs = [
                    ex.submit(_run_lane, l_jobs, l_dev, kwargs, use_subprocess=True, profile=args.profile, scales=args.scales)
                    for l_dev, l_jobs in active_lanes
                ]
                for f in futs:
                    new_results.extend(f.result())
        elif pending_jobs:
            new_results = _run_lane(pending_jobs, lanes[0], kwargs, use_subprocess=False, profile=args.profile, scales=args.scales)
    except BaseException as exc:
        done_files = sorted((out_root / "jobs").rglob("DONE.json")) if (out_root / "jobs").is_dir() else []
        completed_ids = [p.parent.name for p in done_files]
        partial_path = out_root / "NOVA12_PARTIAL_STATUS.json"
        partial_status = {
            "schema": "balah-nova12-partial-status-v1",
            "status": "PARTIAL_CRASH",
            "profile": args.profile,
            "scales": args.scales,
            "source_commit": args.source,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "completed_job_ids": completed_ids,
            "jobs_completed": len(completed_ids),
        }
        partial_path.write_text(json.dumps(partial_status, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        rz = _write_resume_zip(out_root, partial_path)
        print(
            f"[NOVA12] PARTIAL RESUME saved after {type(exc).__name__}: {rz} ({rz.stat().st_size} bytes, completed={completed_ids})",
            flush=True,
        )
        raise

    for r in new_results:
        completed_by_id[str(r["job_id"])] = r
    results = [completed_by_id[str(j["job_id"])] for j in jobs if str(j["job_id"]) in completed_by_id]

    # Campaign-end GAUNTLET v4 Stage 2 integration
    arm_reports = [
        {
            "model_id": r["job_id"],
            "device": r["device"],
            "case_outcomes": r["case_outcomes"],
            "training_metadata": r["training_metadata"],
        }
        for r in results
    ]
    s2 = GauntletBridge.run_v4_stage2_campaign(
        arm_reports,
        out_dir=out_root / "stage2",
        leaderboard_path=out_root / "GAUNTLET_LEADERBOARD.jsonl",
    )
    if s2.get("has_adapter_error", False):
        raise RuntimeError(f"Stage 2 ADAPTER_ERROR: {s2.get('adapter_errors')}")

    # Write final summary + export Palantiri archives
    final_status = {
        "schema": "balah-nova12-final-status-v1",
        "profile": args.profile,
        "scales": args.scales,
        "source_commit": args.source,
        "jobs_completed": len(results),
        "stage2_counts": s2.get("counts", {}),
        "stage2_has_adapter_error": bool(s2.get("has_adapter_error", False)),
        "jobs": [
            {k: v for k, v in r.items() if k != "case_outcomes"}
            for r in results
        ],
    }
    fs_path = out_root / "NOVA12_CAMPAIGN_SCORECARD.json"
    fs_path.write_text(json.dumps(final_status, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    summary_files: dict[str, Path] = {"NOVA12_CAMPAIGN_SCORECARD.json": fs_path}
    for name in ("stage2.json", "GAUNTLET_GPU_SCORECARD.json", "GAUNTLET_GPU_SCORECARD.md"):
        p = out_root / "stage2" / name
        if p.exists():
            summary_files[name] = p
    lb_p = out_root / "GAUNTLET_LEADERBOARD.jsonl"
    if lb_p.exists():
        summary_files["GAUNTLET_LEADERBOARD.jsonl"] = lb_p

    export_session_archives(
        out_root,
        out_root,
        prefix="BALAH_JANUS_NOVA12",
        summary_files=summary_files,
        analysis_files=summary_files,
        status="COMPLETE",
        source_commit=args.source,
        write_full_zip=False,
    )
    rz = _write_resume_zip(out_root, fs_path)
    print(f"[NOVA12] DONE! {len(results)} jobs | Stage 2: {s2.get('counts')} | RESUME={rz.name} ({rz.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
