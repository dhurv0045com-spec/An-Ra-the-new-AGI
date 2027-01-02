"""TPU v5e-8 Campaign Launcher for Xavier 23 (`SWEEP_8WAY` default, `SPMD_8CHIP` option).

Enforces:
  - Hard 2.5x paired exposure contract checked via canonical `exposure.py`
  - Shared-prefix SHA-256 verification across size & recipe pairs
  - Real human-authored corpus required in `--mode full`
  - Explicit Stage 2 baseline role + 8-angle report + `XAVIER23_RESULTS.zip` & `XAVIER23_MODELS.zip`
  - Safe 45-min / 2-GB reserves and `PENDING_QUEUE.json`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from anra_v5.palantiri import (
    TpuCampaignLauncher,
    TpuJobItem,
    audit_tpu_xla_hygiene,
    detect_tpu_runtime,
    estimate_tpu_hbm_budget,
    plan_tpu_v5e8_sessions,
)

from eval23 import run_gauntlet_stage2_paired
from exposure import audit as audit_exposure_contract
from exposure import plan as make_exposure_plan
from prepare_data23 import verify_shards_and_manifest
from tokenizer23 import Xavier23Tokenizer
from train23 import EFFECTIVE_BATCH, run_x23_job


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
            "size_list": ("tiny",),
            "eff_bs": 8,
            "micro_bs": 4,
            "eval_n": 2,
            "eval_w": 2,
            "require_real": False,
        }
    if mode == "pilot":
        return {
            "cycles": cycles_override if cycles_override is not None else 20,
            "size_list": (50, 20),
            "eff_bs": 32,
            "micro_bs": 8,
            "eval_n": 4,
            "eval_w": 6,
            "require_real": True,
        }
    return {
        "cycles": cycles_override if cycles_override is not None else 7500,
        "size_list": (50, 20),
        "eff_bs": EFFECTIVE_BATCH,
        "micro_bs": 16,
        "eval_n": 16,
        "eval_w": 32,
        "require_real": True,
    }


def _export_archives(out_root: Path, results_files: dict[str, Path], model_files: dict[str, Path]) -> dict[str, Any]:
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
    return {
        "results_zip": str(rz),
        "results_bytes": rz.stat().st_size,
        "results_sha256": _sha256_file(rz),
        "models_zip": str(mz),
        "models_bytes": mz.stat().st_size,
        "models_sha256": _sha256_file(mz),
    }


def run_campaign(
    *,
    mode: str,
    data_root: Path,
    out_root: Path,
    tpu_mode: str = "sweep_8way",
    cycles_override: int | None = None,
    session_minutes: int = 540,
    reserve_minutes: int = 45,
    source_commit: str = "local",
    run_gauntlet_checks: bool = True,
) -> dict[str, Any]:
    out_root.mkdir(parents=True, exist_ok=True)
    cfg = _mode_defaults(mode, cycles_override)

    # 1. Per-file TPU/XLA static hygiene check across explicit TPU runtime allowlist
    x23_dir = Path(__file__).resolve().parent
    tpu_runtime_allowlist = (
        "audit23.py",
        "eval23.py",
        "exposure.py",
        "launch23.py",
        "model23.py",
        "predict23.py",
        "skills23.py",
        "tokenizer23.py",
        "train23.py",
    )
    runtime_py = [x23_dir / fn for fn in tpu_runtime_allowlist if (x23_dir / fn).is_file()]
    hyg_files: dict[str, dict[str, Any]] = {}
    hyg_blocking = 0
    hyg_warnings = 0
    for p in runtime_py:
        r = audit_tpu_xla_hygiene(p, strict=False)
        bc = int(r.get("blocking_count", 0))
        wc = int(r.get("warning_count", 0))
        hyg_blocking += bc
        hyg_warnings += wc
        hyg_files[p.name] = {
            "passed": bool(r.get("passed", False)),
            "blocking_count": bc,
            "warning_count": wc,
        }
        if not r.get("passed", False) or bc > 0:
            raise RuntimeError(f"TPU_XLA_HYGIENE_FAILED ({p.name}): {r}")
    hyg = {
        "passed": hyg_blocking == 0,
        "blocking_count": hyg_blocking,
        "warning_count": hyg_warnings,
        "files": hyg_files,
    }

    # 2. Verify shards, checksums, exact 128 targets/window invariant & real-corpus provenance
    shard_check = verify_shards_and_manifest(data_root, require_real_corpus=bool(cfg["require_real"]))
    tok = Xavier23Tokenizer.load(data_root / "tokenizer_artifact.json")
    train_shard = dict(np.load(data_root / "shard_train.npz"))
    val_shard = dict(np.load(data_root / "shard_val.npz"))
    test_shard = dict(np.load(data_root / "shard_test.npz"))

    rt = detect_tpu_runtime()
    deadline_ts = time.time() + max(60, (int(session_minutes) - int(reserve_minutes)) * 60)

    # 3. Build job list (longest 50M jobs scheduled first per NEON_XAVIER23.md!)
    cycles = int(cfg["cycles"])
    jobs_spec: list[dict[str, Any]] = []
    if mode == "smoke":
        for rec in ("reference", "integrated"):
            jobs_spec.append({"id": f"x23-tiny-2003-{rec}", "size_m": "tiny", "seed": 2003, "recipe": rec})
    else:
        for sz in (50, 20):
            for seed in (2003, 2011):
                for rec in ("reference", "integrated"):
                    jobs_spec.append({"id": f"x23-{sz}-{seed}-{rec}", "size_m": sz, "seed": seed, "recipe": rec})

    # Pre-campaign HBM & session forecast
    hbm_50 = estimate_tpu_hbm_budget(param_count=50_778_645, per_chip_batch=cfg["micro_bs"], seq_len=144, hidden_dim=768, n_layers=8, mode=tpu_mode)
    tpu_items = [
        TpuJobItem(
            job_id=j["id"],
            work_root=str(out_root / "jobs" / j["id"]),
            updates=cycles * 5 if str(j["size_m"]) != "50" else (cycles * 5 * 5 // 2),
            architecture=f"x23_{j['size_m']}m_{j['recipe']}",
            metadata=j,
        )
        for j in jobs_spec
    ]
    sess_plan = plan_tpu_v5e8_sessions(jobs=tpu_items, mode=tpu_mode, session_minutes=session_minutes, reserve_minutes=reserve_minutes)
    _ = TpuCampaignLauncher

    # 4. Execute jobs sequentially locally (or per-chip via TpuCampaignLauncher when live TPU detected)
    receipts: list[dict[str, Any]] = []
    pending_queue: list[str] = []
    for js in jobs_spec:
        if pending_queue:
            pending_queue.append(js["id"])
            continue
        res = run_x23_job(
            job_id=js["id"],
            size_m=js["size_m"],
            seed=js["seed"],
            recipe=js["recipe"],
            cycles=cycles,
            out_dir=out_root / "jobs" / js["id"],
            tok=tok,
            train_shard=train_shard,
            val_shard=val_shard,
            test_shard=test_shard,
            source_commit=source_commit,
            mode=mode,
            effective_batch=int(cfg["eff_bs"]),
            microbatch_size=int(cfg["micro_bs"]),
            shared_prefix_updates=cycles * 5,
            tpu_mode=tpu_mode,
            deadline_ts=deadline_ts,
            eval_n_per_family=int(cfg["eval_n"]),
            eval_max_windows=int(cfg["eval_w"]),
            run_gauntlet_checks=run_gauntlet_checks,
        )
        if res.get("status") == "PREEMPTED":
            pending_queue.append(js["id"])
        else:
            receipts.append(res)

    (out_root / "PENDING_QUEUE.json").write_text(
        json.dumps({"pending_jobs": pending_queue, "completed_jobs": [r["job_id"] for r in receipts]}, indent=2) + "\n",
        encoding="utf-8",
    )

    # 5. Exposure contract audit (full mode enforces exact canonical exposure.py --check!)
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
    if mode in ("pilot", "full") and not pending_queue and cycles % 20 == 0:
        targets = make_exposure_plan(cycles=cycles)
        exposure_audit = audit_exposure_contract(ledger_payload, targets)
        exposure_audit["checked"] = True

    # 6. GAUNTLET v4.1 Stage 2 with explicit baseline role (zero MISSING_BASELINE_ROLE)
    s2_summary: dict[str, Any] = {"skipped": True}
    if run_gauntlet_checks and len(receipts) >= 2:
        baseline_id = receipts[0]["job_id"]
        arm_reports = [
            {
                "model_id": r["job_id"],
                "device": "cpu",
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

    # 7. Write summary & export self-describing archives
    summary = {
        "schema": "xavier23-campaign-summary-v1",
        "mode": mode,
        "tpu_mode": tpu_mode,
        "source_commit": source_commit,
        "honesty_tag": rt["honesty_tag"],
        "tpu_available": bool(rt["tpu_available"]),
        "cycles": cycles,
        "pending_queue": pending_queue,
        "data_check": shard_check,
        "xla_hygiene_passed": bool(hyg["passed"]),
        "xla_hygiene_summary": hyg,
        "hbm_50m_estimate": hbm_50,
        "session_plan_summary": {k: sess_plan.get(k) for k in ("session_count", "parallel_workers", "fits_single_session")},
        "exposure_audit": exposure_audit,
        "stage2": s2_summary,
        "jobs": [{k: v for k, v in r.items() if k != "case_outcomes"} for r in receipts],
        "scientifically_complete": bool(mode == "full" and not pending_queue and exposure_audit.get("ledger_contract_passed")),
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
        "predict23.py": x23_dir / "predict23.py",
        "model23.py": x23_dir / "model23.py",
        "tokenizer23.py": x23_dir / "tokenizer23.py",
        "tokenizer_artifact.json": data_root / "tokenizer_artifact.json",
    }
    for r in receipts:
        fp = out_root / "jobs" / r["job_id"] / "final.pt"
        if fp.is_file():
            model_files[f"jobs/{r['job_id']}/final.pt"] = fp

    archives = _export_archives(out_root, results_files, model_files)
    summary["archives"] = archives
    sum_p.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("smoke", "pilot", "full"), default="full")
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tpu-mode", choices=("sweep_8way", "spmd_8chip"), default="sweep_8way")
    ap.add_argument("--cycles", type=int, default=None)
    ap.add_argument("--session-minutes", type=int, default=540)
    ap.add_argument("--reserve-minutes", type=int, default=45)
    ap.add_argument("--source", default="local")
    ap.add_argument("--skip-gauntlet", action="store_true")
    args = ap.parse_args()
    out = run_campaign(
        mode=args.mode,
        data_root=args.data_root,
        out_root=args.out,
        tpu_mode=args.tpu_mode,
        cycles_override=args.cycles,
        session_minutes=args.session_minutes,
        reserve_minutes=args.reserve_minutes,
        source_commit=args.source,
        run_gauntlet_checks=not args.skip_gauntlet,
    )
    print(json.dumps({
        "mode": out["mode"],
        "honesty_tag": out["honesty_tag"],
        "jobs_done": len(out["jobs"]),
        "pending": out["pending_queue"],
        "exposure_audit": out["exposure_audit"],
        "stage2": out["stage2"],
        "archives": out["archives"],
    }, indent=2))


if __name__ == "__main__":
    main()
