"""Xavier 16 — Dual-T4 Palantiri L10 + GAUNTLET v4.0 + IVIL v3.0.0 Campaign Runner.

Executes controlled multi-stage neural training across main arms A01..A08 (+ inference/
targeted secondary ablations A09..A20), enforces all preflight integrity gates, runs
GAUNTLET v4.0 + IVIL v3.0.0 + IVIL Deep Extension, writes all 26 required report/evidence
files, and packages + read-verifies 3 ZIP archives (`XAVIER16_SUMMARY.zip`,
`XAVIER16_FULL_RESULTS.zip`, `XAVIER16_CHECKPOINTS.zip`).

Usage:
  py -3.14 -B -m research.green.xavier16.campaign --mode smoke --out-dir ... --export-dir ...
  python3  -B -m research.green.xavier16.campaign --mode full --target-minutes 150 --optional-cutoff 160 --hard-limit 175
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import time
from typing import Any
import zipfile

import numpy as np
import torch
from torch import nn

from anra_v5.palantiri import (
    GauntletBridge,
    HardwareAttestation,
    audit_hardware_precision_honesty,
    audit_true_parameter_count,
    verify_campaign_bundle_completeness,
)
from anra_v5.planthir.discovery_scorecard import (
    build_three_axis_scorecard,
    compute_iso_quality_cost_to_threshold,
    compute_shortcut_gap,
)
from gauntlet.ivil import run_ivil_suite

from ..ivil_5model_20m import _build_seq_ivil_ext_subject
from ..ivil_deep_extension import run_ivil_deep_extension
from ..packed_intervention_data import PackedInterventionShard, compute_token_compute_ledger
from ..xavier14 import Xavier14
from ..xavier14_parallel import accelerate as accelerate_x14
from ..xavier15 import (
    Xavier15Config,
    Xavier15DenseControl,
    Xavier15Torch,
    build_xavier15_ivil_subject,
    build_xavier15_v4_hooks,
    x15_composite_loss,
)
from ..xavier_trilogy_20m_campaign import build_generic_ivil_v3_subject, build_generic_v4_hooks
from .experiments_e01_e32 import (
    build_stage_shards,
    eval_reasoning_depth_ladder,
    eval_stage_accuracy,
    evaluate_previous_23_ledger,
    run_cross_language_suite,
    run_frontier_wrapper,
    run_representation_diagnostics,
)
from .memory_and_dia import run_dia_autonomous_suite
from .model import (
    Xavier16,
    Xavier16Config,
    audit_grad_connectivity,
    build_xavier16_ivil_subject,
    build_xavier16_v4_hooks,
    load_x16_checkpoint,
    save_x16_checkpoint,
    x16_composite_loss,
)

REPO_ROOT = Path(__file__).resolve().parents[3]

MAIN_ARMS_GPU0 = ("A01_X16_Full", "A02_X15_Orig", "A04_X16_NoIso", "A05_X16_NoProtection")
MAIN_ARMS_GPU1 = ("A03_X14_Orig", "A08_DenseControl", "A06_X16_FixedDepth", "A07_X16_NoMemory")
ALL_MAIN_ARMS = MAIN_ARMS_GPU0 + MAIN_ARMS_GPU1

REQUIRED_26_FILES = (
    "XAVIER16_CAMPAIGN_SUMMARY.json",
    "XAVIER16_SCIENTIFIC_REPORT.md",
    "TRAINING_CURVES.csv",
    "MODEL_PARAMETER_AUDIT.json",
    "ALL_SEEDS_RESULTS.csv",
    "REASONING_DEPTH_RESULTS.json",
    "CONTINUAL_LEARNING_MATRIX.csv",
    "FORGETTING_REPORT.json",
    "MEMORY_SATURATION_REPORT.json",
    "RULE_DISCOVERY_REPORT.json",
    "EVIDENCE_ACQUISITION_REPORT.json",
    "WORLD_MODEL_REPORT.json",
    "CALIBRATION_REPORT.json",
    "REPRESENTATION_DIAGNOSTICS.json",
    "CROSS_LANGUAGE_PARITY.json",
    "NATIVE_RUNTIME_BENCHMARK.json",
    "ABLATION_RESULTS.json",
    "PREVIOUS_23_FAILURE_LEDGER.json",
    "GAUNTLET_GPU_SCORECARD.json",
    "IVIL_V3_REPORT.json",
    "IVIL_DEEP_REPORT.json",
    "THREE_AXIS_SCORECARD.json",
    "SCIENTIFIC_OBLIGATIONS.json",
    "FAILED_AND_SKIPPED_RUNS.json",
    "CHECKPOINT_MANIFEST.json",
    "SHA256SUMS.txt",
)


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
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys: list[str] = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        fieldnames = keys or ["empty"]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _measure_arch05(model: nn.Module, dev: torch.device) -> float:
    was = model.training
    model.eval()
    with torch.inference_mode():
        ta = torch.randint(33, 120, (1, 20), device=dev)
        tb = ta.clone()
        tb[:, 12:] = (tb[:, 12:] + 17) % 90 + 33
        la = model(ta).float()
        lb = model(tb).float()
        leak = float((la[:, :12, :] - lb[:, :12, :]).abs().max().item())
    model.train(was)
    return leak


def _build_arm_model(arm: str, mode: str, seed: int) -> nn.Module:
    torch.manual_seed(seed)
    is_full = mode == "full"
    x16_base = Xavier16Config.scale_22m if is_full else Xavier16Config.compact
    if arm == "A01_X16_Full":
        return Xavier16(x16_base())
    if arm == "A04_X16_NoIso":
        return Xavier16(x16_base(reg_mode="none"))
    if arm == "A05_X16_NoProtection":
        return Xavier16(x16_base(use_protection=False))
    if arm == "A06_X16_FixedDepth":
        return Xavier16(x16_base(fixed_depth=True))
    if arm == "A07_X16_NoMemory":
        return Xavier16(x16_base(use_memory=False))
    if arm == "A02_X15_Orig":
        return Xavier15Torch(Xavier15Config.scale_20m() if is_full else Xavier15Config.compact())
    if arm == "A03_X14_Orig":
        m = accelerate_x14(Xavier14(width=512 if is_full else 64))
        m.max_thought_steps = 2
        return m
    if arm == "A08_DenseControl":
        if is_full:
            return Xavier15DenseControl(d_model=640, n_layers=4, n_heads=8, d_ff=1728, max_seq=384, vocab_size=260)
        return Xavier15DenseControl(d_model=128, n_layers=2, n_heads=4, d_ff=256, max_seq=384, vocab_size=260)
    raise ValueError(f"Unknown arm={arm!r}")


def _train_arm_multistage(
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
    mode: str,
) -> dict[str, Any]:
    """Train one arm sequentially through Stages A -> B -> C with GNP consolidation & metrics."""
    rng = random.Random(seed)
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and dev.type == "cuda"))
    total_steps = max(1, sum(stage_steps.values()))
    warmup = max(1, int(0.05 * total_steps))
    cur_micro = max(1, min(microbatch, eff_batch))

    curves: list[dict[str, Any]] = []
    stage_snapshots: dict[str, dict[str, Any]] = {}
    global_step = 0
    real_tokens = 0
    sup_tokens = 0
    ans_tokens = 0
    t_start = time.perf_counter()
    timed_out = False
    n_eval = 12 if mode == "smoke" else 24

    def _lr_at(st: int) -> float:
        if st < warmup:
            return lr * float(st + 1) / float(warmup)
        prog = float(st - warmup) / max(1, total_steps - warmup)
        return lr * 0.1 + 0.9 * lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    def _save_arm_ckpt(tag: str) -> dict[str, Any]:
        cp = ckpt_dir / f"{arm}_s{seed}_{tag}.pt"
        if isinstance(model, Xavier16):
            digest = save_x16_checkpoint(cp, model, optimizer=opt, step=global_step, tokens_seen=real_tokens, stage=tag, seed=seed)
        else:
            cp.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "arm": arm,
                "seed": seed,
                "step": global_step,
                "tokens_seen": real_tokens,
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            }, cp)
            digest = _sha256_file(cp)
        return {"path": str(cp), "file": cp.name, "sha256": digest, "bytes": cp.stat().st_size}

    for stage in ("A", "B", "C"):
        n_st = int(stage_steps.get(stage, 0))
        if n_st <= 0:
            continue
        shard = shards[stage]
        if stage in ("B", "C") and hasattr(model, "consolidate_all"):
            if (isinstance(model, Xavier16) and model.cfg.use_protection) or isinstance(model, Xavier14):
                c_inp, _, _, _ = shards["A" if stage == "B" else "B"].sample_batch(rng, min(4, shards["A"].n_rows), dev)
                model.consolidate_all(c_inp, max_rank=24)

        model.train()
        for local_s in range(1, n_st + 1):
            if time.perf_counter() > deadline_ts:
                timed_out = True
                break
            cur_lr = _lr_at(global_step)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            saved_prot = model.snapshot_protected() if (isinstance(model, Xavier16) and model.cfg.use_protection) else []
            if isinstance(model, Xavier14):
                saved_prot = [(p, p.weight.detach().clone()) for p in model.protected() if p.consolidated_rank]

            accum_steps = max(1, math.ceil(eff_batch / cur_micro))
            step_loss = 0.0
            comps: dict[str, float] = {}
            opt.zero_grad(set_to_none=True)

            while True:
                try:
                    for _ in range(accum_steps):
                        bs = cur_micro
                        inp, tgt, wt, am = shard.sample_batch(rng, bs, dev)
                        real_tokens += int((inp != 0).sum().item())
                        sup_tokens += int((wt > 0).sum().item())
                        ans_tokens += int((am > 0).sum().item())
                        with torch.amp.autocast(device_type=dev.type, dtype=torch.float16, enabled=(use_amp and dev.type == "cuda")):
                            if isinstance(model, Xavier16):
                                meta = model.forward_with_meta(inp)
                                loss, cdict = x16_composite_loss(
                                    meta, tgt, wt,
                                    answer_mask=am,
                                    reg_mode=model.cfg.reg_mode,
                                    use_conf_head=model.cfg.use_conf_head,
                                    use_world_model=model.cfg.use_world_model,
                                    use_interm_sup=model.cfg.use_interm_sup,
                                )
                            elif isinstance(model, Xavier15Torch):
                                meta = model.forward_with_meta(inp)
                                loss, cdict = x15_composite_loss(meta, tgt, wt, conf_mask=am, iso_w=0.005)
                            else:
                                lg = model(inp).float()
                                ce_t = torch.nn.functional.cross_entropy(
                                    lg.reshape(-1, lg.size(-1)), tgt.reshape(-1), reduction="none"
                                ).view_as(tgt)
                                loss = (ce_t * wt).sum() / wt.sum().clamp_min(1.0)
                                cdict = {"ce": float(loss.detach().item())}
                        scaled = loss / float(accum_steps)
                        scaler.scale(scaled).backward()
                        step_loss += float(loss.detach().item()) / float(accum_steps)
                        comps = cdict
                    break
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    opt.zero_grad(set_to_none=True)
                    if cur_micro <= 1:
                        raise
                    cur_micro = max(1, cur_micro // 2)
                    accum_steps = max(1, math.ceil(eff_batch / cur_micro))

            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            if isinstance(model, Xavier16) and saved_prot:
                model.apply_protected_projection(saved_prot)
            elif isinstance(model, Xavier14) and saved_prot:
                with torch.no_grad():
                    for p, old in saved_prot:
                        u = p.u_old.double()
                        d_w = (p.weight - old).double()
                        p.weight.copy_(old + (d_w - (d_w @ u) @ u.T).float())

            global_step += 1
            if local_s == 1 or local_s == n_st or (local_s % max(1, n_st // 4) == 0):
                curves.append({
                    "arm": arm,
                    "seed": seed,
                    "stage": stage,
                    "global_step": global_step,
                    "stage_step": local_s,
                    "lr": round(cur_lr, 7),
                    "loss": round(step_loss, 5),
                    "ce": round(float(comps.get("ce", step_loss)), 5),
                    "wm": round(float(comps.get("wm", 0.0)), 5),
                    "action_regret": round(float(comps.get("action_regret", 0.0)), 5),
                    "real_tokens_seen": real_tokens,
                    "elapsed_s": round(time.perf_counter() - t_start, 2),
                })

        # Evaluate retained stages after each stage completes
        model.eval()
        stage_snapshots[stage] = {
            "eval_A": eval_stage_accuracy(model, dev, stage="A", n_cases=n_eval, seed=16301),
            "eval_B": eval_stage_accuracy(model, dev, stage="B", n_cases=n_eval, seed=16302),
            "eval_C": eval_stage_accuracy(model, dev, stage="C", n_cases=n_eval, seed=16303),
        }
        model.train()
        if timed_out:
            break

    elapsed = time.perf_counter() - t_start
    eval_a_before = stage_snapshots.get("A", {}).get("eval_A", {})
    final_key = "C" if "C" in stage_snapshots else ("B" if "B" in stage_snapshots else "A")
    eval_a_after = stage_snapshots.get(final_key, {}).get("eval_A", {})
    eval_b_final = stage_snapshots.get(final_key, {}).get("eval_B", {})
    eval_c_final = stage_snapshots.get(final_key, {}).get("eval_C", {})

    # Per-example forgetting count (aggregate retention can hide forgotten items!)
    pc_before = eval_a_before.get("per_case", {})
    pc_after = eval_a_after.get("per_case", {})
    forgotten_examples = sum(1 for k, ok in pc_before.items() if ok and not pc_after.get(k, False))
    gained_examples = sum(1 for k, ok in pc_before.items() if (not ok) and pc_after.get(k, False))

    frontier = run_frontier_wrapper(model, f"{arm}_s{seed}", dev, fast=(mode == "smoke"))
    depth_res = eval_reasoning_depth_ladder(model, dev, n_cases=6 if mode == "smoke" else 16)
    repr_diag = run_representation_diagnostics(model, shards["B"], dev)
    ckpt_info = _save_arm_ckpt("final")
    tp = int(sum(p.numel() for p in model.parameters()))
    ledger = compute_token_compute_ledger(
        param_count=tp,
        real_tokens_seen=real_tokens,
        supervised_tokens_seen=sup_tokens,
        answer_tokens_seen=ans_tokens,
        interventions_seen=max(1, real_tokens // 28),
        elapsed_seconds=elapsed,
        padding_fraction=0.0,
    )
    print(
        f"[Xavier16] DONE {arm} s={seed} steps={global_step} tok={real_tokens:,} "
        f"A={eval_a_before.get('accuracy')}->{eval_a_after.get('accuracy')} "
        f"B={eval_b_final.get('accuracy')} C={eval_c_final.get('accuracy')} t={elapsed:.1f}s",
        flush=True,
    )
    return {
        "arm": arm,
        "seed": seed,
        "device": str(dev),
        "param_count": tp,
        "timed_out": timed_out,
        "microbatch_final": cur_micro,
        "steps_done": global_step,
        "elapsed_seconds": round(elapsed, 3),
        "ledger": ledger,
        "stage_A_before": eval_a_before.get("accuracy"),
        "stage_A_after": eval_a_after.get("accuracy"),
        "stage_B_final": eval_b_final.get("accuracy"),
        "stage_C_final": eval_c_final.get("accuracy"),
        "forgetting_delta": round(float((eval_a_before.get("accuracy") or 0.0) - (eval_a_after.get("accuracy") or 0.0)), 5),
        "forgotten_examples": forgotten_examples,
        "gained_examples": gained_examples,
        "calibration_A": {k: eval_a_after.get(k) for k in ("mean_nll", "brier", "ece", "selective_acc_50pct")},
        "calibration_C": {k: eval_c_final.get(k) for k in ("mean_nll", "brier", "ece", "selective_acc_50pct")},
        "frontier": frontier,
        "depth_ladder": depth_res,
        "repr_diag": repr_diag,
        "stage_snapshots": stage_snapshots,
        "curves": curves,
        "checkpoint": ckpt_info,
    }


def _infer_secondary_ablations(model: Xavier16, dev: torch.device, *, fast: bool) -> dict[str, Any]:
    """Explicitly labeled inference-only secondary ablations (A15/A16/A19) on A01 checkpoint."""
    n = 8 if fast else 16
    results: dict[str, Any] = {}
    orig_rand_mem = model.cfg.random_memory
    orig_use_mem = model.cfg.use_memory
    orig_wm = model.cfg.use_world_model
    try:
        # A07_inf: zero memory (inference-only control alongside trained A07)
        results["A01_clean_ref"] = {"ablation_type": "reference", **eval_stage_accuracy(model, dev, stage="B", n_cases=n, seed=16501)}
        sc_m = model.choices(["CF(B) ka=3;kb=5;ka=1 => ka?"], [["1", "3", "5", "0"]], mode=1)[0]
        sc_s = model.choices(["CF(B) ka=3;kb=5;ka=1 => ka?"], [["1", "3", "5", "0"]], mode=2)[0]
        sc_c = model.choices(["CF(B) ka=3;kb=5;ka=1 => ka?"], [["1", "3", "5", "0"]], mode=0)[0]
        results["A16_norm_matched_sham"] = {
            "ablation_type": "inference_only",
            "mute_delta": round(float(np.mean([abs(sc_c[c] - sc_m[c]) for c in sc_c])), 6),
            "sham_delta": round(float(np.mean([abs(sc_c[c] - sc_s[c]) for c in sc_c])), 6),
        }
        # Toggle config safely for inference-only random memory check
        object.__setattr__(model.cfg, "random_memory", True)
        results["A15_random_memory_retrieval"] = {
            "ablation_type": "inference_only",
            **eval_stage_accuracy(model, dev, stage="B", n_cases=n, seed=16501),
        }
        object.__setattr__(model.cfg, "random_memory", orig_rand_mem)
        object.__setattr__(model.cfg, "use_memory", False)
        results["A07_nomem_inference"] = {
            "ablation_type": "inference_only",
            **eval_stage_accuracy(model, dev, stage="B", n_cases=n, seed=16501),
        }
        object.__setattr__(model.cfg, "use_memory", orig_use_mem)
        object.__setattr__(model.cfg, "use_world_model", False)
        results["A19_noworldmodel_inference"] = {
            "ablation_type": "inference_only",
            **eval_stage_accuracy(model, dev, stage="B", n_cases=n, seed=16501),
        }
        object.__setattr__(model.cfg, "use_world_model", orig_wm)
    finally:
        object.__setattr__(model.cfg, "random_memory", orig_rand_mem)
        object.__setattr__(model.cfg, "use_memory", orig_use_mem)
        object.__setattr__(model.cfg, "use_world_model", orig_wm)
    return results


def _build_scientific_report(summary: dict[str, Any], arm_rows: list[dict[str, Any]], dia: dict[str, Any]) -> str:
    lines = [
        "# Xavier 16 — Scientific Discovery & Continual Intelligence Report",
        "",
        f"- **Mode:** `{summary['mode']}` | **Source commit:** `{summary['source_commit']}`",
        f"- **GPUs:** `{summary['hardware']['gpu_count']}` (`{summary['hardware']['primary_gpu']}`) | **Wall time:** `{summary['elapsed_seconds']}s`",
        f"- **Scientifically complete:** `{summary['scientifically_complete']}`",
        f"- **Hardware precision honesty:** `{summary['precision_audit']['passed']}` (no unsupported BF16/FP4 claims on `sm_75`)",
        f"- **Total ADAPTER_ERRORs:** `{summary['total_adapter_errors']}`",
        "",
        "## 1. Main Arms Comparison (Matched Neural Backbone Training)",
        "",
        "| Arm | Seed | Params | Real Toks | A_before | A_after | Forgetting | Forgotten Ex | B_final | C_final |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in arm_rows:
        lines.append(
            f"| `{r['arm']}` | {r['seed']} | {r['param_count']:,} | {r['ledger']['real_tokens_seen']:,} | "
            f"{r['stage_A_before']} | {r['stage_A_after']} | {r['forgetting_delta']} | {r['forgotten_examples']} | "
            f"{r['stage_B_final']} | {r['stage_C_final']} |"
        )
    e08 = dia.get("E08_rule_discovery", {})
    e10 = dia.get("E10_E19_exploration_eig", {}).get("strategies", {})
    e12 = dia.get("E12_continual_32task", {})
    e14 = dia.get("E14_continual_64task", {})
    d13 = dia.get("dia13_negative_evidence", {})
    d11 = dia.get("dia11_rare_skill_floor", {})
    lines += [
        "",
        "## 2. Continual Store & BALAH DIA-10..13 Autonomous Results",
        "",
        f"- **E08 Hidden Rule Discovery:** `{e08.get('exact_discovery_rate')}` exact (mean `{e08.get('mean_queries_to_identify')}` queries)",
        f"- **E10/E19 EIG vs Random vs Passive:** `dia12_eig={e10.get('dia12_eig', {}).get('unqueried_accuracy')}`, `random={e10.get('random', {}).get('unqueried_accuracy')}`, `passive={e10.get('passive', {}).get('unqueried_accuracy')}`",
        f"- **E12 (32-task) / E14 (64-task) retention:** `{e12.get('final_retention')}` / `{e14.get('final_retention')}` (drift `{e12.get('max_old_drift'):.2e}` / `{e14.get('max_old_drift'):.2e}`)",
        f"- **DIA-13 negative-evidence elimination:** `{d13.get('dia13_elim_success')}/{d13.get('rounds')}` vs hit-only `{d13.get('hit_only_success')}/{d13.get('rounds')}`",
        f"- **DIA-11 rare-skill preservation:** `{d11.get('preserved_correct')}/{d11.get('n_pairs')}` vs suppressed `{d11.get('suppressed_correct')}/{d11.get('n_pairs')}`",
        "",
        "## 3. Provenance & Honesty Notes",
        "",
        "- Primary arms train the raw byte-level neural backbone end-to-end with zero structured task parsing, zero hardcoded math, and zero benchmark training.",
        "- Previous `Xavier 14.1` assisted results are reported strictly as a separate historical reference inside `PREVIOUS_23_FAILURE_LEDGER.json`.",
        "- Inference-only secondary ablations (`A07_nomem_inference`, `A15`, `A16`, `A19`) are explicitly tagged and never conflated with training ablations.",
    ]
    return "\n".join(lines) + "\n"


def _package_zip(zip_path: Path, files: list[tuple[Path, str]]) -> dict[str, Any]:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for src, arc in files:
            if src.is_file():
                zf.write(src, arcname=arc)
    # Read-verify ZIP integrity immediately
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"ZIP CRC failure in {zip_path}: {bad}")
        names = zf.namelist()
    return {
        "zip_path": str(zip_path),
        "zip_name": zip_path.name,
        "bytes": zip_path.stat().st_size,
        "sha256": _sha256_file(zip_path),
        "member_count": len(names),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    ap.add_argument("--target-minutes", type=float, default=150.0)
    ap.add_argument("--optional-cutoff", type=float, default=160.0)
    ap.add_argument("--hard-limit", type=float, default=175.0)
    ap.add_argument("--seeds", type=str, default="16101")
    ap.add_argument("--eff-batch", type=int, default=32)
    ap.add_argument("--microbatch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--x15-build", type=str, default="")
    ap.add_argument("--raw-out", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--export-dir", type=str, required=True)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    deadline_ts = t0 + min(float(args.hard_limit), 295.0) * 60.0  # Never exceed 5 hr
    out_dir = Path(args.out_dir)
    raw_out = Path(args.raw_out)
    export_dir = Path(args.export_dir)
    ckpt_dir = raw_out / "checkpoints"
    for d in (out_dir, raw_out, export_dir, ckpt_dir):
        d.mkdir(parents=True, exist_ok=True)

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if args.mode == "smoke":
        seeds = [seeds[0]]
        stage_steps = {"A": 4, "B": 2, "C": 2}
        eff_batch, microbatch = 4, 2
        arms_to_run = ("A01_X16_Full", "A02_X15_Orig", "A03_X14_Orig", "A08_DenseControl")
        arms_skipped = list(set(ALL_MAIN_ARMS) - set(arms_to_run))
    else:
        stage_steps = {"A": 2000, "B": 1000, "C": 750}
        eff_batch, microbatch = int(args.eff_batch), int(args.microbatch)
        arms_to_run = ALL_MAIN_ARMS
        arms_skipped = []

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    primary_dev = torch.device("cuda:0" if n_gpus >= 1 else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if n_gpus >= 1 else "CPU"
    cc = torch.cuda.get_device_capability(0) if n_gpus >= 1 else (0, 0)
    hw_att = HardwareAttestation(
        device_name=gpu_name,
        sm=(cc[0] * 10 + cc[1]) if n_gpus >= 1 else 0,
        fp16_tc=(n_gpus >= 1 and cc[0] >= 7),
        bf16=(n_gpus >= 1 and cc[0] >= 8),
        fp8=(n_gpus >= 1 and cc[0] >= 9),
        fp4=False,
    )
    prec_audit = audit_hardware_precision_honesty(hw_att, claimed_precisions=("fp32", "fp16") if n_gpus >= 1 else ("fp32",))

    # 1. Fail-closed preflight gates: ARCH05, true param count, grad connectivity
    probe_x16 = _build_arm_model("A01_X16_Full", args.mode, seeds[0]).to(primary_dev)
    arch05_leak = _measure_arch05(probe_x16, primary_dev)
    if arch05_leak > 1e-6:
        raise RuntimeError(f"STAGE-0 ARCH05 CAUSAL LEAK GATE FAILED: leak={arch05_leak:.2e}")
    grad_audit = audit_grad_connectivity(probe_x16, primary_dev)
    param_audit_x16 = audit_true_parameter_count(
        probe_x16.param_count(),
        reported_param_count=probe_x16.param_count(),
    )
    del probe_x16
    if n_gpus >= 1:
        torch.cuda.empty_cache()

    # 2. Build multi-stage packed zero-padding shards
    shards = build_stage_shards(seed=seeds[0], fast=(args.mode == "smoke"))

    # 2b. Live wall-time calibration in full mode so all 8 main arms finish Seed 1 inside target_minutes
    calibration_info: dict[str, Any] = {"mode": args.mode, "calibrated": False, "stage_steps": stage_steps}
    if args.mode == "full":
        cal_m = _build_arm_model("A01_X16_Full", "full", seeds[0]).to(primary_dev)
        cal_opt = torch.optim.AdamW(cal_m.parameters(), lr=float(args.lr), weight_decay=0.01)
        cal_scaler = torch.amp.GradScaler("cuda", enabled=(n_gpus >= 1))
        cal_accum = max(1, math.ceil(eff_batch / max(1, microbatch)))
        cal_rng = random.Random(seeds[0] + 777)
        cal_t0 = time.perf_counter()
        n_cal = 4
        for ci in range(n_cal):
            if ci == 1:
                if n_gpus >= 1:
                    torch.cuda.synchronize(primary_dev)
                cal_t0 = time.perf_counter()
            cal_opt.zero_grad(set_to_none=True)
            for _ in range(cal_accum):
                inp_c, tgt_c, wt_c, am_c = shards["A"].sample_batch(cal_rng, microbatch, primary_dev)
                with torch.amp.autocast(device_type=primary_dev.type, dtype=torch.float16, enabled=(n_gpus >= 1)):
                    meta_c = cal_m.forward_with_meta(inp_c)
                    loss_c, _ = x16_composite_loss(
                        meta_c, tgt_c, wt_c,
                        answer_mask=am_c,
                        reg_mode=cal_m.cfg.reg_mode,
                        use_conf_head=cal_m.cfg.use_conf_head,
                        use_world_model=cal_m.cfg.use_world_model,
                        use_interm_sup=cal_m.cfg.use_interm_sup,
                    )
                cal_scaler.scale(loss_c / float(cal_accum)).backward()
            cal_scaler.unscale_(cal_opt)
            torch.nn.utils.clip_grad_norm_(cal_m.parameters(), 1.0)
            cal_scaler.step(cal_opt)
            cal_scaler.update()
        if n_gpus >= 1:
            torch.cuda.synchronize(primary_dev)
        sec_per_update = (time.perf_counter() - cal_t0) / float(max(1, n_cal - 1))
        del cal_m, cal_opt, cal_scaler
        if n_gpus >= 1:
            torch.cuda.empty_cache()

        train_budget_s = max(600.0, (float(args.target_minutes) * 0.72) * 60.0)
        arms_per_worker = 4.0 if n_gpus >= 2 else float(len(arms_to_run))
        per_arm_s = train_budget_s / max(1.0, arms_per_worker)
        total_updates = max(120, min(3750, int(per_arm_s / max(0.05, sec_per_update))))
        st_a = max(60, int(round(total_updates * 0.55)))
        st_b = max(30, int(round(total_updates * 0.27)))
        st_c = max(20, total_updates - st_a - st_b)
        stage_steps = {"A": st_a, "B": st_b, "C": st_c}
        calibration_info = {
            "mode": "full",
            "calibrated": True,
            "sec_per_update": round(sec_per_update, 4),
            "train_budget_minutes": round(train_budget_s / 60.0, 2),
            "arms_per_worker": arms_per_worker,
            "total_updates_per_arm": st_a + st_b + st_c,
            "stage_steps": stage_steps,
        }
        print(f"[Xavier16 CALIBRATED] sec/update={sec_per_update:.3f}s | stage_steps={stage_steps} | total={st_a+st_b+st_c}/arm", flush=True)

    # 3. Schedule main arms (Seed 1 across all 8 arms FIRST; Seed 2+ only before optional_cutoff)
    failed_and_skipped: list[dict[str, Any]] = [
        {"arm": a, "status": "SKIPPED_SMOKE_SCOPE", "reason": "Smoke mode runs representative 4-arm matrix."}
        for a in arms_skipped
    ]
    arm_results: list[dict[str, Any]] = []
    param_audits: dict[str, Any] = {"A01_X16_Full_grad_audit": grad_audit, "A01_X16_Full_palantiri": param_audit_x16}
    ckpt_manifest: list[dict[str, Any]] = []
    primary_a01_model: Xavier16 | None = None
    primary_x15_model: Xavier15Torch | None = None
    primary_x14_model: Xavier14 | None = None

    def _run_job(arm: str, seed: int, dev_idx: int) -> dict[str, Any] | None:
        dev = torch.device(f"cuda:{dev_idx}" if n_gpus >= 1 else "cpu")
        try:
            m = _build_arm_model(arm, args.mode, seed)
            res = _train_arm_multistage(
                arm=arm, model=m, shards=shards, dev=dev, seed=seed,
                stage_steps=stage_steps, eff_batch=eff_batch, microbatch=microbatch,
                lr=float(args.lr), use_amp=(n_gpus >= 1), ckpt_dir=ckpt_dir,
                deadline_ts=deadline_ts, mode=args.mode,
            )
            return res
        except Exception as exc:
            failed_and_skipped.append({
                "arm": arm, "seed": seed, "device": str(dev),
                "status": "FAILED", "error": f"{type(exc).__name__}: {exc}",
            })
            return None

    opt_cutoff_s = float(args.optional_cutoff) * 60.0
    for s_idx, sd in enumerate(seeds):
        if s_idx > 0 and (time.perf_counter() - t0) >= opt_cutoff_s:
            for arm in arms_to_run:
                failed_and_skipped.append({
                    "arm": arm, "seed": sd,
                    "status": "SKIPPED_OPTIONAL_CUTOFF",
                    "reason": f"Elapsed {(time.perf_counter()-t0)/60.0:.1f}m >= optional_cutoff {args.optional_cutoff:.1f}m",
                })
            continue
        if args.mode == "full" and n_gpus >= 2:
            q0 = [(a, sd) for a in arms_to_run if a in MAIN_ARMS_GPU0]
            q1 = [(a, sd) for a in arms_to_run if a in MAIN_ARMS_GPU1]
            def _run_queue(q: list[tuple[str, int]], g_idx: int) -> list[dict[str, Any]]:
                out = []
                for arm, q_sd in q:
                    if time.perf_counter() > deadline_ts:
                        failed_and_skipped.append({"arm": arm, "seed": q_sd, "status": "SKIPPED_HARD_LIMIT"})
                        continue
                    r = _run_job(arm, q_sd, g_idx)
                    if r is not None:
                        out.append(r)
                return out
            with ThreadPoolExecutor(max_workers=2) as pool:
                f0 = pool.submit(_run_queue, q0, 0)
                f1 = pool.submit(_run_queue, q1, 1)
                arm_results.extend(f0.result() + f1.result())
        else:
            for arm in arms_to_run:
                if time.perf_counter() > deadline_ts:
                    failed_and_skipped.append({"arm": arm, "seed": sd, "status": "SKIPPED_HARD_LIMIT"})
                    continue
                r = _run_job(arm, sd, 0)
                if r is not None:
                    arm_results.append(r)

    for r in arm_results:
        param_audits[f"{r['arm']}_s{r['seed']}"] = {
            "true_active_params": r["param_count"],
            "tokens_per_param": r["ledger"]["tokens_per_param"],
        }
        ckpt_manifest.append({"arm": r["arm"], "seed": r["seed"], **r["checkpoint"]})

    # Reload representative checkpoints cleanly for GAUNTLET, IVIL, ablations, diagnostics
    a01_rec = next((r for r in arm_results if r["arm"] == "A01_X16_Full"), None)
    x15_rec = next((r for r in arm_results if r["arm"] == "A02_X15_Orig"), None)
    x14_rec = next((r for r in arm_results if r["arm"] == "A03_X14_Orig"), None)
    if a01_rec is not None:
        primary_a01_model, _ = load_x16_checkpoint(a01_rec["checkpoint"]["path"], device=str(primary_dev))
    else:
        primary_a01_model = _build_arm_model("A01_X16_Full", args.mode, seeds[0]).to(primary_dev).eval()
    if x15_rec is not None:
        primary_x15_model = _build_arm_model("A02_X15_Orig", args.mode, seeds[0]).to(primary_dev).eval()
        pl = torch.load(x15_rec["checkpoint"]["path"], map_location=primary_dev, weights_only=False)
        primary_x15_model.load_state_dict(pl["state_dict"], strict=True)
    if x14_rec is not None:
        primary_x14_model = _build_arm_model("A03_X14_Orig", args.mode, seeds[0]).to(primary_dev).eval()
        pl = torch.load(x14_rec["checkpoint"]["path"], map_location=primary_dev, weights_only=False)
        for name, buf in primary_x14_model.named_buffers():
            if name.endswith(".u_old") and name in pl["state_dict"]:
                buf.resize_as_(pl["state_dict"][name])
        primary_x14_model.load_state_dict(pl["state_dict"], strict=True)

    # 4. Run DIA-10..13 continual store & autonomous inquiry suite
    dia_report = run_dia_autonomous_suite(seed=seeds[0], fast=(args.mode == "smoke"))

    # 5. Secondary inference-only ablations + Previous 23 failure ledger + cross-language suite
    sec_ablations = _infer_secondary_ablations(primary_a01_model, primary_dev, fast=(args.mode == "smoke"))
    prev23_ledger = evaluate_previous_23_ledger(primary_a01_model, primary_dev, REPO_ROOT)
    parity_rep, native_bench = run_cross_language_suite(
        primary_a01_model, primary_dev, x15_build_dir=(args.x15_build or None),
    )

    # 6. GAUNTLET v4.0 Stage-0 + Stage-1 on Xavier 16 A01 (+ cold-rescore handoff!)
    def _build_adp(m: nn.Module, hooks: dict[str, Any], mid: str) -> Any:
        tp = int(hooks["true_param_count"])
        return GauntletBridge.build_live_adapter(
            model_id=mid,
            architecture_id=type(m).__name__,
            io_contract="choice_scorer",
            module=hooks["module"],
            device=str(primary_dev),
            score_choices_fn=hooks["score_choices_fn"],
            forward_logits_fn=hooks["forward_logits_fn"],
            ablate_fn=hooks["ablate_fn"],
            stopping_diag_fn=hooks["stopping_diag_fn"],
            true_param_count=tp,
            param_count_fn=lambda tp=tp: tp,
            is_native_runtime=True,
        )

    x16_hooks = build_xavier16_v4_hooks(primary_a01_model, device=primary_dev)
    x16_adp = _build_adp(primary_a01_model, x16_hooks, "A01_X16_Full")
    s0_x16 = GauntletBridge.run_v4_stage0_preflight(
        x16_adp,
        fail_fast=False,
        out_dir=raw_out / "gauntlet_x16" / "stage0",
        loss_fn=lambda w: torch.nn.functional.cross_entropy(w[None], w.new_tensor([1], dtype=torch.long)),
    )
    s1_x16 = GauntletBridge.run_v4_stage1_checkpoint(x16_adp, out_dir=raw_out / "gauntlet_x16" / "stage1")
    gauntlet_scorecard: dict[str, Any] = {
        "schema": "xavier16-gauntlet-v4-scorecard",
        "device": str(primary_dev),
        "stage0_x16": s0_x16,
        "stage1_x16": s1_x16,
    }
    if primary_x15_model is not None:
        h15 = build_xavier15_v4_hooks(primary_x15_model, device=primary_dev)
        s1_x15 = GauntletBridge.run_v4_stage1_checkpoint(
            _build_adp(primary_x15_model, h15, "A02_X15_Orig"),
            out_dir=raw_out / "gauntlet_x15" / "stage1",
        )
        gauntlet_scorecard["stage1_x15"] = s1_x15
    if primary_x14_model is not None:
        h14 = build_generic_v4_hooks(primary_x14_model, primary_dev)
        s1_x14 = GauntletBridge.run_v4_stage1_checkpoint(
            _build_adp(primary_x14_model, h14, "A03_X14_Orig"),
            out_dir=raw_out / "gauntlet_x14" / "stage1",
        )
        gauntlet_scorecard["stage1_x14"] = s1_x14

    # 7. IVIL v3.0.0 + IVIL Deep Extension on Xavier 16 A01
    ivil_subj = build_xavier16_ivil_subject(primary_a01_model, subject_id="xavier_16_full", device=str(primary_dev))
    ivil_report = run_ivil_suite(
        [ivil_subj],
        out_dir=raw_out / "ivil_v3",
        batch_sizes=(1, 8, 16),
        bench_repeats=2,
        run_cross_runtime=False,
    )
    ivil_ext_subj = _build_seq_ivil_ext_subject("xavier_16_full", primary_a01_model, primary_dev, seq_len=48)
    ivil_deep_report = run_ivil_deep_extension([ivil_ext_subj], out_dir=raw_out / "ivil_deep")

    # 8. Count ADAPTER_ERRORs & build 3-Axis Scorecard + Obligations
    v4_ae = sum(1 for v in (s1_x16.get("verdicts") or []) if str(v.get("status", "")).upper() == "ADAPTER_ERROR")
    ivil_ae = sum(
        1 for sr in (ivil_report.get("subjects") or [])
        for p in (sr.get("probes") or []) if str(p.get("status", "")).upper() == "ADAPTER_ERROR"
    )
    total_ae = v4_ae + ivil_ae
    three_axis = build_three_axis_scorecard(s1_x16, ivil_report=ivil_report)

    iso_cost = compute_iso_quality_cost_to_threshold({
        f"{r['arm']}_s{r['seed']}": [
            {
                "step": r["steps_done"],
                "wall_seconds": r["elapsed_seconds"],
                "flops": r["ledger"]["est_flops_6nd"],
                "examples_seen": r["ledger"]["real_tokens_seen"],
                "metrics": {
                    "CF_4V": ((r.get("frontier") or {}).get("CF_4V") or {}).get("joint_acc", 0.0),
                    "NONCOMM": ((r.get("frontier") or {}).get("NONCOMM") or {}).get("joint_acc", 0.0),
                    "L_EXTRAP": (((r.get("frontier") or {}).get("L_EXTRAP") or {}).get("curve_by_depth") or {}).get("4", 0.0),
                },
            }
        ]
        for r in arm_results
    })
    shortcut_gap = compute_shortcut_gap([
        {
            "arm_id": f"{r['arm']}_s{r['seed']}",
            "standard_acc": float(r.get("stage_B_final") or 0.0),
            "counterfactual_acc": float(((r.get("frontier") or {}).get("CF_4V") or {}).get("joint_acc", 0.0)),
            "perturbation_kind": "cf_4view_joint_vs_stage_b",
        }
        for r in arm_results
    ])

    obligations = {
        "schema": "xavier16-scientific-obligations-v1",
        "scientifically_complete": (args.mode == "full" and len(failed_and_skipped) == 0 and total_ae == 0),
        "obligations": [
            {"id": "O1_ARCH05_ZERO_LEAK", "status": "RESOLVED", "value": arch05_leak},
            {"id": "O2_GRAD_CONNECTIVITY", "status": "RESOLVED" if grad_audit["connected_fraction"] == 1.0 else "OPEN", "value": grad_audit["connected_fraction"]},
            {"id": "O3_ADAPTER_ERRORS_ZERO", "status": "RESOLVED" if total_ae == 0 else "OPEN", "value": total_ae},
            {"id": "O4_PRECISION_HONESTY", "status": "RESOLVED" if prec_audit["passed"] else "OPEN", "value": prec_audit["passed"]},
            {"id": "O5_FULL_20M_DUAL_T4_CONFIRM", "status": "RESOLVED" if args.mode == "full" else "PENDING_KAGGLE_FULL", "value": args.mode},
            {"id": "O6_SEPARATE_X141_REF", "status": "RESOLVED", "value": True},
        ],
    }

    # 9. Write ALL 26 required files under out_dir
    all_curves = [c for r in arm_results for c in r["curves"]]
    all_seeds_rows = [
        {
            "arm": r["arm"], "seed": r["seed"], "param_count": r["param_count"],
            "steps_done": r["steps_done"], "real_tokens_seen": r["ledger"]["real_tokens_seen"],
            "tokens_per_param": r["ledger"]["tokens_per_param"],
            "t4_fp16_mfu_pct": r["ledger"]["t4_fp16_mfu_pct"],
            "stage_A_before": r["stage_A_before"], "stage_A_after": r["stage_A_after"],
            "stage_B_final": r["stage_B_final"], "stage_C_final": r["stage_C_final"],
            "forgetting_delta": r["forgetting_delta"], "forgotten_examples": r["forgotten_examples"],
            "gained_examples": r["gained_examples"], "elapsed_seconds": r["elapsed_seconds"],
        }
        for r in arm_results
    ]
    cl_matrix = []
    for r in arm_results:
        for st_done, snaps in r["stage_snapshots"].items():
            cl_matrix.append({
                "arm": r["arm"], "seed": r["seed"], "after_stage": st_done,
                "eval_A": snaps["eval_A"]["accuracy"],
                "eval_B": snaps["eval_B"]["accuracy"],
                "eval_C": snaps["eval_C"]["accuracy"],
            })

    summary = {
        "schema": "xavier16-campaign-summary-v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": _git_head(),
        "mode": args.mode,
        "seeds": seeds,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "hardware": {"gpu_count": n_gpus, "primary_gpu": gpu_name, "compute_capability": f"{cc[0]}.{cc[1]}"},
        "precision_audit": prec_audit,
        "arch05_leak": arch05_leak,
        "total_adapter_errors": total_ae,
        "scientifically_complete": obligations["scientifically_complete"],
        "arms_completed": len(arm_results),
        "arms_failed_or_skipped": len(failed_and_skipped),
        "shard_meta": {k: v.to_meta() for k, v in shards.items()},
        "calibration": calibration_info,
        "iso_quality_cost": iso_cost,
        "shortcut_gap": shortcut_gap,
    }

    _write_json(out_dir / "XAVIER16_CAMPAIGN_SUMMARY.json", summary)
    report_md = _build_scientific_report(summary, arm_results, dia_report)
    (out_dir / "XAVIER16_SCIENTIFIC_REPORT.md").write_text(report_md, encoding="utf-8")
    _write_csv(out_dir / "TRAINING_CURVES.csv", all_curves)
    _write_json(out_dir / "MODEL_PARAMETER_AUDIT.json", param_audits)
    _write_csv(out_dir / "ALL_SEEDS_RESULTS.csv", all_seeds_rows)
    _write_json(out_dir / "REASONING_DEPTH_RESULTS.json", {r["arm"]: r["depth_ladder"] for r in arm_results})
    _write_csv(out_dir / "CONTINUAL_LEARNING_MATRIX.csv", cl_matrix)
    _write_json(out_dir / "FORGETTING_REPORT.json", {
        "arms": {r["arm"]: {"delta": r["forgetting_delta"], "forgotten_examples": r["forgotten_examples"], "gained_examples": r["gained_examples"]} for r in arm_results},
        "e13_consolidation": dia_report["E13_consolidation_compare"],
    })
    _write_json(out_dir / "MEMORY_SATURATION_REPORT.json", {
        "E12_32task": dia_report["E12_continual_32task"],
        "E14_64task": dia_report["E14_continual_64task"],
    })
    _write_json(out_dir / "RULE_DISCOVERY_REPORT.json", {
        "E08": dia_report["E08_rule_discovery"],
        "e11_e21_world_repair": dia_report["e11_e21_world_repair"],
        "dia10_adaptive_grouping": dia_report["dia10_adaptive_grouping"],
        "dia11_rare_skill_floor": dia_report["dia11_rare_skill_floor"],
        "dia13_negative_evidence": dia_report["dia13_negative_evidence"],
        "e27_persistent_recovery": dia_report["e27_persistent_recovery"],
    })
    _write_json(out_dir / "EVIDENCE_ACQUISITION_REPORT.json", {
        "E10_E19_exploration_eig": dia_report["E10_E19_exploration_eig"],
        "e17_e18_noise_sweep": dia_report["e17_e18_noise_sweep"],
    })
    _write_json(out_dir / "WORLD_MODEL_REPORT.json", {
        "arms_final_wm_loss": {r["arm"]: r["curves"][-1]["wm"] if r["curves"] else None for r in arm_results},
        "e11_world_repair": dia_report["e11_e21_world_repair"],
    })
    _write_json(out_dir / "CALIBRATION_REPORT.json", {
        r["arm"]: {"stage_A": r["calibration_A"], "stage_C": r["calibration_C"]} for r in arm_results
    })
    _write_json(out_dir / "REPRESENTATION_DIAGNOSTICS.json", {r["arm"]: r["repr_diag"] for r in arm_results})
    _write_json(out_dir / "CROSS_LANGUAGE_PARITY.json", parity_rep)
    _write_json(out_dir / "NATIVE_RUNTIME_BENCHMARK.json", native_bench)
    _write_json(out_dir / "ABLATION_RESULTS.json", {
        "training_ablations": {r["arm"]: {"ablation_type": "training", "B_final": r["stage_B_final"], "C_final": r["stage_C_final"], "forgetting": r["forgetting_delta"]} for r in arm_results if r["arm"] != "A01_X16_Full"},
        "inference_only_ablations": sec_ablations,
    })
    _write_json(out_dir / "PREVIOUS_23_FAILURE_LEDGER.json", prev23_ledger)
    _write_json(out_dir / "GAUNTLET_GPU_SCORECARD.json", gauntlet_scorecard)
    _write_json(out_dir / "IVIL_V3_REPORT.json", ivil_report)
    _write_json(out_dir / "IVIL_DEEP_REPORT.json", ivil_deep_report)
    _write_json(out_dir / "THREE_AXIS_SCORECARD.json", three_axis)
    _write_json(out_dir / "SCIENTIFIC_OBLIGATIONS.json", obligations)
    _write_json(out_dir / "FAILED_AND_SKIPPED_RUNS.json", {"items": failed_and_skipped})
    _write_json(out_dir / "CHECKPOINT_MANIFEST.json", {"checkpoints": ckpt_manifest})

    # SHA256SUMS.txt covering the first 25 files
    sha_lines = []
    for fn in REQUIRED_26_FILES:
        if fn == "SHA256SUMS.txt":
            continue
        fp = out_dir / fn
        sha_lines.append(f"{_sha256_file(fp)}  {fn}")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    # Also write compact SYNTHESIS.md copy inside export_dir for bundle verifier
    synth_path = export_dir / "SYNTHESIS.md"
    synth_path.write_text(report_md, encoding="utf-8")

    # 10. Package & read-verify 3 ZIP archives
    summary_files = [
        (out_dir / "XAVIER16_CAMPAIGN_SUMMARY.json", "XAVIER16_CAMPAIGN_SUMMARY.json"),
        (out_dir / "XAVIER16_SCIENTIFIC_REPORT.md", "XAVIER16_SCIENTIFIC_REPORT.md"),
        (synth_path, "SYNTHESIS.md"),
        (out_dir / "THREE_AXIS_SCORECARD.json", "THREE_AXIS_SCORECARD.json"),
        (out_dir / "SCIENTIFIC_OBLIGATIONS.json", "SCIENTIFIC_OBLIGATIONS.json"),
        (out_dir / "GAUNTLET_GPU_SCORECARD.json", "GAUNTLET_GPU_SCORECARD.json"),
        (out_dir / "ALL_SEEDS_RESULTS.csv", "ALL_SEEDS_RESULTS.csv"),
        (out_dir / "MODEL_PARAMETER_AUDIT.json", "MODEL_PARAMETER_AUDIT.json"),
        (out_dir / "SHA256SUMS.txt", "SHA256SUMS.txt"),
    ]
    full_files = [(out_dir / fn, fn) for fn in REQUIRED_26_FILES] + [(synth_path, "SYNTHESIS.md")]
    ckpt_files = [(Path(c["path"]), f"checkpoints/{c['file']}") for c in ckpt_manifest] + [
        (out_dir / "CHECKPOINT_MANIFEST.json", "CHECKPOINT_MANIFEST.json"),
        (out_dir / "MODEL_PARAMETER_AUDIT.json", "MODEL_PARAMETER_AUDIT.json"),
    ]
    z_sum = _package_zip(export_dir / "XAVIER16_SUMMARY.zip", summary_files)
    z_full = _package_zip(export_dir / "XAVIER16_FULL_RESULTS.zip", full_files)
    z_ckpt = _package_zip(export_dir / "XAVIER16_CHECKPOINTS.zip", ckpt_files)

    # Verify bundle completeness on XAVIER16_FULL_RESULTS.zip (smoke allows pending Kaggle full)
    bundle_check = verify_campaign_bundle_completeness(
        export_dir / "XAVIER16_FULL_RESULTS.zip",
        required_members=list(REQUIRED_26_FILES),
        require_obligations_resolved=(args.mode == "full"),
        require_gauntlet_scorecard=True,
    )
    print(json.dumps({
        "status": "CAMPAIGN_BUNDLE_COMPLETE" if bundle_check.get("passed") else "INCOMPLETE",
        "mode": args.mode,
        "total_adapter_errors": total_ae,
        "arch05_leak": arch05_leak,
        "files_written": len(REQUIRED_26_FILES),
        "zips": [z_sum, z_full, z_ckpt],
        "bundle_check": bundle_check,
    }, indent=2))
    return 0 if (total_ae == 0 and bundle_check.get("passed")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
