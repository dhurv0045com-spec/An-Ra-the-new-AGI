"""Live local RTX 4050 proof of ELENDIL V11 · Briareus V5 directly on GAUNTLET V10 (T1..T5).

NO notebooks built yet. Enforces 55% VRAM cap, width=128, sequential FP16 AMP execution.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.v10.gauntlet_v10_stress import (
    audit_v10_components,
    stress_t1_binding_counterfactual,
    stress_t2_raw_invariance,
    stress_t3_induction_integrity,
    stress_t4_continual_integrity,
    stress_t5_code_trace_integrity,
)
from experiments.v11.briareus_v5 import build_v11_model, compute_v11_loss
from experiments.v11.recipes_v11 import V11_RECIPES
from experiments.v11.worker_v11 import build_v11_optimizer, lr_schedule_mult, make_v11_step_batch


def _reset_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _train_v11(
    recipe_id: str,
    *,
    updates: int,
    seed: int = 701,
    width: int = 128,
    batch_size: int | None = None,
    lr_override: float | None = None,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    _reset_gpu()
    rec = V11_RECIPES[recipe_id]
    bsz = batch_size if batch_size is not None else rec.batch_size
    job = {
        "recipe_id": recipe_id,
        "family": rec.family,
        "seed": seed,
        "updates": updates,
        "batch": bsz,
        "replay_policy": rec.replay_policy,
    }
    model = build_v11_model(recipe_id, scale="local", seed=seed, override_width=width).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    main_lr = (lr_override if lr_override is not None else rec.lr) * min(1.0, (512.0 / max(1, width)) ** 0.5)
    opt = build_v11_optimizer(model, main_lr=main_lr, bank_lr=rec.bank_lr, bank_wd=rec.bank_weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    b1 = max(1, updates // 3)
    b2 = max(b1 + 1, (2 * updates) // 3)
    t0 = time.monotonic()
    last_met: dict[str, float] = {}

    for step in range(updates):
        torch.manual_seed(seed * 1000003 + step)
        mult = lr_schedule_mult(step, updates)
        for pg in opt.param_groups:
            pg["lr"] = float(pg["base_lr"]) * mult

        batch = make_v11_step_batch(job, step)
        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            loss, met = compute_v11_loss(model, batch, device=device)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)

        # Upgrade 3: Always-on CSB-GSNP v3 projection across ALL steps in UNIFIED mode after b1!
        if rec.family in ("R4_ABC", "UNIFIED") and hasattr(model, "protector") and model.protector.mode != "none":
            in_r4 = (rec.family == "R4_ABC") or (step % 9 in (7, 8))
            is_pre_b1 = max(0, b1 - 16) <= step < b1 - 1
            is_pre_b2 = max(b1, b2 - 16) <= step < b2 - 1
            if in_r4 and (is_pre_b1 or is_pre_b2):
                model.protector.accumulate_grad(model)
            elif step in (b1 - 1, b2 - 1):
                snap = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
                model.protector.consolidate(model, snap)
            elif model.protector.consolidated:
                model.protector.project_gradients(model)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        last_met = met

    elapsed = round(time.monotonic() - t0, 2)
    peak_mb = round(torch.cuda.max_memory_allocated() / 1048576.0, 1)
    return model, {
        "recipe_id": recipe_id,
        "width": width,
        "params": param_count,
        "updates": updates,
        "elapsed_s": elapsed,
        "peak_vram_mb": peak_mb,
        "last_metrics": {k: round(v, 4) for k, v in last_met.items()},
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA RTX 4050 required!")
    torch.cuda.set_per_process_memory_fraction(0.55)
    dev = torch.device("cuda:0")
    print(f"[RTX4050-V11] Device={torch.cuda.get_device_name(0)} VRAM_cap=55% torch={torch.__version__}", flush=True)

    out: dict[str, Any] = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "tests": {}}

    # Test 1: T2 Raw-Token Wall
    print("\n=== Test 1: T1/T2 Raw-Token Wall (v11_r2_raw_parser, 1000 upd) ===", flush=True)
    m, st = _train_v11("v11_r2_raw_parser", updates=1000, width=128, lr_override=1e-3, device=dev)
    t1 = stress_t1_binding_counterfactual(m, 701, device=dev)
    t2 = stress_t2_raw_invariance(m, 701, device=dev)
    aud = audit_v10_components(m, 701, device=dev)
    out["tests"]["T2_raw_parser"] = {"stats": st, "T1": t1, "T2": t2, "ablations": aud["ablations"]}
    print(f"  t={st['elapsed_s']}s vram={st['peak_vram_mb']}MB | T1={t1['all_written_acc']:.3f}/{t1['paired_both_correct']:.3f} | T2={t2['clean_by_length']} pad16_agr={t2['pad16_agreement_rate']:.3f} dist_agr={t2['distractor_agreement_rate']:.3f} cursor_abl={aud['ablations']['disable_parser_cursor']['delta']:.3f}", flush=True)
    del m
    _reset_gpu()

    # Test 2: T5 Mini-Python Branch-Flip Wall
    print("\n=== Test 2: T5 Mini-Python Wall (v11_code_trace_briareus, 1000 upd) ===", flush=True)
    m, st = _train_v11("v11_code_trace_briareus", updates=1000, width=128, lr_override=1e-3, device=dev)
    t5 = stress_t5_code_trace_integrity(m, 701, device=dev)
    out["tests"]["T5_code_trace"] = {"stats": st, "T5": t5}
    print(f"  t={st['elapsed_s']}s vram={st['peak_vram_mb']}MB | aw_L4={t5['all_written_clean_L4']:.3f} (copy={t5['all_written_copy_floor_L4']:.3f}) br_F={t5['branch_false_acc']:.3f} br_T={t5['branch_true_acc']:.3f} br_pair={t5['branch_paired_both_correct']:.3f} comm_agr={t5['comment_distractor_agreement']:.3f} L8={t5['extrap_L8_acc']:.3f} L12={t5['extrap_L12_acc']:.3f}", flush=True)
    del m
    _reset_gpu()

    # Test 3: T3 Unseen GF(11) Rule Induction vs Unpaired
    print("\n=== Test 3: T3 Unseen GF(11) Rule Induction (1500 upd, batch=64) ===", flush=True)
    t3_res = {}
    for rid in ("v11_r3_inducer", "v11_r3_inducer_unpaired"):
        m, st = _train_v11(rid, updates=1500, width=128, batch_size=64, lr_override=1e-3, device=dev)
        t3 = stress_t3_induction_integrity(m, 701, device=dev)
        t3_res[rid] = {"stats": st, "T3": t3}
        print(f"  {rid}: t={st['elapsed_s']}s vram={st['peak_vram_mb']}MB loss={st['last_metrics']['total']:.3f} | q_acc={t3['unseen_query_acc']:.3f} pair={t3['paired_both_correct']:.3f} unp={t3['unpaired_acc']:.3f} comp={t3['r3_in_r2_unseen_src_acc']:.3f} ab={t3['ab_just_k2']:.2f}/{t3['ab_just_k3']:.2f}/{t3['ab_false_k3']:.2f}", flush=True)
        del m
        _reset_gpu()
    out["tests"]["T3_induction"] = t3_res

    # Test 4: Unified Monster (ALL FIVE GAUNTLET V10 Tests!)
    print("\n=== Test 4: Unified Briareus V5 (2700 upd, T1..T5!) ===", flush=True)
    m, st = _train_v11("v11_briareus_v5_unified", updates=2700, width=128, lr_override=1e-3, device=dev)
    u_t1 = stress_t1_binding_counterfactual(m, 701, device=dev)
    u_t2 = stress_t2_raw_invariance(m, 701, device=dev)
    u_t3 = stress_t3_induction_integrity(m, 701, device=dev)
    u_t4 = stress_t4_continual_integrity(m, 701, device=dev)
    u_t5 = stress_t5_code_trace_integrity(m, 701, device=dev)
    u_aud = audit_v10_components(m, 701, device=dev)
    out["tests"]["Unified_V5"] = {"stats": st, "T1": u_t1, "T2": u_t2, "T3": u_t3, "T4": u_t4, "T5": u_t5, "ablations": u_aud["ablations"]}
    print(
        f"  t={st['elapsed_s']}s vram={st['peak_vram_mb']}MB | T1={u_t1['all_written_acc']:.3f}/{u_t1['paired_both_correct']:.3f} "
        f"| T2_L4={u_t2['clean_by_length']['4']:.3f} p16={u_t2['pad16_agreement_rate']:.3f} "
        f"| T3_q={u_t3['unseen_query_acc']:.3f} comp={u_t3['r3_in_r2_unseen_src_acc']:.3f} "
        f"| T4_mABu={u_t4['mean_AB_unique']:.3f} X={u_t4['cross_task_composed_acc']:.3f} "
        f"| T5_aw={u_t5['all_written_clean_L4']:.3f} bp={u_t5['branch_paired_both_correct']:.3f}",
        flush=True,
    )
    del m
    _reset_gpu()

    out_path = REPO_ROOT / "Experiment Result" / "V11" / "RTX4050_V11_PROOF.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[RTX4050-V11] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
