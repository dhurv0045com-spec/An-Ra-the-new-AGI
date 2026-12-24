"""Real local RTX 4050 GPU verification & head-to-head benchmark for ELENDIL V10 · Briareus V4.

Hardware safety guarantees (6 GB Laptop VRAM, ~4.7 GB free RAM):
  - Enforces `torch.cuda.set_per_process_memory_fraction(0.55)`
  - Sequential single-process execution, `width=128` (~0.8M–1.5M params), FP16 AMP
  - `gc.collect()` + `torch.cuda.empty_cache()` after every fit
  - Logs exact peak VRAM (MiB) and wall seconds for every run
"""

from __future__ import annotations

import argparse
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

from experiments.v10.briareus_v4 import build_v10_model, compute_v10_loss
from experiments.v10.eval_v10 import (
    eval_code_trace_suite,
    eval_r2_binding,
    eval_r3_in_r2_composed,
    eval_r3_mod11_suite,
    eval_r4_abc_diagnostic_swaps,
    eval_r4_abc_retention,
    eval_raw_layout_ladder,
)
from experiments.v10.recipes import V10_RECIPES
from experiments.v10.worker_v10 import _lr_schedule_mult, _make_step_batch, build_v10_optimizer


def _reset_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _train_local(
    recipe_id: str,
    *,
    updates: int,
    seed: int = 701,
    width: int = 128,
    batch_size: int | None = None,
    lr_override: float | None = None,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any], dict[str, torch.Tensor] | None]:
    _reset_gpu()
    rec = V10_RECIPES[recipe_id]
    bsz = batch_size if batch_size is not None else rec.batch_size
    job = {
        "id": f"local-{recipe_id}-{seed}",
        "recipe_id": recipe_id,
        "family": rec.family,
        "seed": seed,
        "scale": "local",
        "updates": updates,
        "batch": bsz,
        "lr": lr_override if lr_override is not None else rec.lr,
        "bank_lr": rec.bank_lr,
        "replay_policy": rec.replay_policy,
        "tiny": False,
    }
    model = build_v10_model(recipe_id, scale="local", seed=seed, num_values=16, override_width=width).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    main_lr = float(job["lr"]) * min(1.0, (512.0 / max(1, width)) ** 0.5)
    opt = build_v10_optimizer(model, main_lr=main_lr, bank_lr=float(job["bank_lr"]))
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_amp else None

    b1 = max(1, updates // 3)
    b2 = max(b1 + 1, (2 * updates) // 3)
    boundary_state = None
    last_metrics: dict[str, float] = {}
    t0 = time.monotonic()

    for step in range(updates):
        torch.manual_seed(seed * 1000003 + step)
        mult = _lr_schedule_mult(step, updates)
        for pg in opt.param_groups:
            pg["lr"] = float(pg["base_lr"]) * mult

        batch, _ = _make_step_batch(job, step)
        model.train()
        opt.zero_grad(set_to_none=True)
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss, metrics = compute_v10_loss(model, batch, device=device)
            assert scaler is not None
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
        else:
            loss, metrics = compute_v10_loss(model, batch, device=device)
            loss.backward()

        if rec.family in ("R4_ABC", "UNIFIED") and hasattr(model, "protector") and model.protector.mode != "none":
            in_r4 = (rec.family == "R4_ABC") or (step % 6 == 4)
            is_pre_b1 = max(0, b1 - 16) <= step < b1 - 1
            is_pre_b2 = max(b1, b2 - 16) <= step < b2 - 1
            if in_r4 and (is_pre_b1 or is_pre_b2):
                model.protector.accumulate_grad(model)
            elif step in (b1 - 1, b2 - 1):
                snap = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
                model.protector.consolidate(model, snap)
                if boundary_state is None:
                    boundary_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            elif in_r4 and step >= b1:
                model.protector.project_gradients(model)

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        if scaler is not None:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        last_metrics = metrics

    elapsed = round(time.monotonic() - t0, 2)
    peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if device.type == "cuda" else 0.0
    stats = {
        "recipe_id": recipe_id,
        "width": width,
        "params": param_count,
        "updates": updates,
        "batch_size": bsz,
        "final_loss": round(last_metrics["total"], 4),
        "final_ce": round(last_metrics["ce"], 4),
        "elapsed_s": elapsed,
        "peak_vram_mb": peak_mb,
    }
    return model, stats, boundary_state


def main() -> None:
    parser = argparse.ArgumentParser(description="RTX 4050 GPU benchmark for ELENDIL V10 · Briareus V4")
    parser.add_argument("--pillars", default="1,2,3,4,5", help="Comma-separated pillar numbers to run")
    parser.add_argument("--out", default="", help="Optional output JSON path")
    args = parser.parse_args()
    run_set = {p.strip() for p in args.pillars.split(",") if p.strip()}

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA RTX 4050 not detected in this interpreter!")
    torch.cuda.set_per_process_memory_fraction(0.55)
    device = torch.device("cuda:0")
    dev_name = torch.cuda.get_device_name(0)
    print(f"[RTX4050] Device={dev_name} VRAM_cap=55% torch={torch.__version__} pillars={sorted(run_set)}", flush=True)

    results: dict[str, Any] = {
        "device": dev_name,
        "torch": torch.__version__,
        "vram_fraction_cap": 0.55,
        "pillars": {},
    }

    # --- Pillar 1: Surgical A -> B -> C Continual Learning (600 updates = 200x3) ---
    if "1" in run_set:
        print("\n=== Pillar 1: A -> B -> C Continual Learning ===", flush=True)
        p1: dict[str, Any] = {}
        for rid in ("v10_r4_abc_none_noreplay", "v10_r4_abc_none_primreplay", "v10_r4_abc_csb_v2_noreplay", "v10_r4_abc_csb_v2_primreplay"):
            m, st, bstate = _train_local(rid, updates=600, width=128, batch_size=16, lr_override=1e-3, device=device)
            ret = eval_r4_abc_retention(m, seed=701, device=device)
            swaps = eval_r4_abc_diagnostic_swaps(m, bstate, seed=701, device=device) if bstate is not None else None
            p1[rid] = {"stats": st, "retention": ret, "swap_shared_core": swaps["swap_shared_core"] if swaps else None}
            print(f"  {rid}: params={st['params']:,} t={st['elapsed_s']}s vram={st['peak_vram_mb']}MB | A={ret['task_A_acc']:.3f} B={ret['task_B_acc']:.3f} C={ret['task_C_acc']:.3f} meanAB={ret['mean_AB_acc']:.3f}", flush=True)
            del m
            _reset_gpu()
        results["pillars"]["pillar1_continual_abc"] = p1

    # --- Pillar 2: Neural Operator Synthesizer R3 Mod-11 + R3-in-R2 Composition (1200 updates) ---
    if "2" in run_set:
        print("\n=== Pillar 2: NeuralOpSynth R3 Mod-11 + R3-in-R2 Composition ===", flush=True)
        p2: dict[str, Any] = {}
        for rid in ("v10_r3_bayes_v2", "v10_r3_bayes_v2_unpaired"):
            m, st, _ = _train_local(rid, updates=1200, width=128, batch_size=64, lr_override=1.2e-3, device=device)
            r3_eval = eval_r3_mod11_suite(m, seed=701, device=device)
            comp_eval = eval_r3_in_r2_composed(m, seed=701, device=device)
            p2[rid] = {"stats": st, "r3_mod11": r3_eval, "r3_in_r2": comp_eval}
            print(
                f"  {rid}: params={st['params']:,} loss={st['final_loss']:.4f} ce={st['final_ce']:.4f} t={st['elapsed_s']}s vram={st['peak_vram_mb']}MB "
                f"| clean={r3_eval['clean']['exact_acc']:.3f} rev={r3_eval['reversed']['exact_acc']:.3f} unpair={r3_eval['unpaired']['exact_acc']:.3f} "
                f"ab_just={r3_eval['ambiguous']['justified_abstention_rate']:.3f} ab_false={r3_eval['ambiguous']['false_abstention_rate']:.3f} "
                f"r3_in_r2={comp_eval['composed_acc']:.3f}",
                flush=True,
            )
            del m
            _reset_gpu()
        results["pillars"]["pillar2_r3_and_composition"] = p2

    # --- Pillar 3: Raw-Token Execution & Extrapolation L4 -> L32 (1000 updates) ---
    if "3" in run_set:
        print("\n=== Pillar 3: Conv1d-Plateau RoPESpanParser vs Matched Transformer ===", flush=True)
        p3: dict[str, Any] = {}
        for rid, w in (("v10_r2_rel_post", 128), ("v10_transformer_r2", 144)):
            m, st, _ = _train_local(rid, updates=1000, width=w, batch_size=16, lr_override=1e-3, device=device)
            r2_eval = eval_r2_binding(m, seed=701, device=device)
            lad = eval_raw_layout_ladder(m, seed=701, device=device, lengths=(4, 8, 12, 16, 24, 32))
            p3[rid] = {"stats": st, "r2_binding": r2_eval, "raw_ladder": lad}
            print(f"  {rid}: params={st['params']:,} t={st['elapsed_s']}s vram={st['peak_vram_mb']}MB | R2={r2_eval['clean_acc']:.3f} | ladder={lad['per_length_acc']} | copy={lad['copy_initial_floor']}", flush=True)
            del m
            _reset_gpu()
        results["pillars"]["pillar3_raw_token_extrapolation"] = p3

    # --- Pillar 5: Mini-Python Code-Trace w/ branches & distractors (1000 updates) ---
    if "5" in run_set:
        print("\n=== Pillar 5: Mini-Python Code-Trace vs Matched Transformer ===", flush=True)
        p5: dict[str, Any] = {}
        for rid, w in (("v10_code_trace_briareus", 128), ("v10_transformer_code_trace", 144)):
            m, st, _ = _train_local(rid, updates=1000, width=w, batch_size=16, lr_override=1e-3, device=device)
            ct = eval_code_trace_suite(m, seed=701, device=device)
            p5[rid] = {"stats": st, "code_trace": ct}
            print(f"  {rid}: params={st['params']:,} t={st['elapsed_s']}s vram={st['peak_vram_mb']}MB | {ct}", flush=True)
            del m
            _reset_gpu()
        results["pillars"]["pillar5_code_trace"] = p5

    # --- Pillar 4: Unified Briareus V4 vs Matched Transformer (1000 updates) ---
    if "4" in run_set:
        print("\n=== Pillar 4: Unified Briareus V4 vs Matched Transformer ===", flush=True)
        p4: dict[str, Any] = {}
        for rid, w in (("v10_briareus_v4_unified", 128), ("v10_transformer_unified", 184)):
            m, st, bstate = _train_local(rid, updates=1000, width=w, batch_size=16, lr_override=1e-3, device=device)
            r2_eval = eval_r2_binding(m, seed=701, device=device)
            lad = eval_raw_layout_ladder(m, seed=701, device=device, lengths=(4, 8, 16, 32))
            r3_eval = eval_r3_mod11_suite(m, seed=701, device=device)
            comp = eval_r3_in_r2_composed(m, seed=701, device=device)
            ret = eval_r4_abc_retention(m, seed=701, device=device)
            ct = eval_code_trace_suite(m, seed=701, device=device)
            p4[rid] = {
                "stats": st,
                "r2_binding": r2_eval,
                "raw_ladder": lad,
                "r3_mod11": r3_eval,
                "r3_in_r2": comp,
                "r4_abc": ret,
                "code_trace": ct,
            }
            print(
                f"  {rid}: params={st['params']:,} t={st['elapsed_s']}s vram={st['peak_vram_mb']}MB "
                f"| R2={r2_eval['clean_acc']:.3f} L4={lad['per_length_acc']['4']:.3f} (copy={lad['copy_initial_floor']['4']:.3f}) "
                f"L16={lad['per_length_acc']['16']:.3f} R3={r3_eval['clean']['exact_acc']:.3f} "
                f"ab={r3_eval['ambiguous']['justified_abstention_rate']:.2f}/{r3_eval['ambiguous']['false_abstention_rate']:.2f} "
                f"Comp={comp['composed_acc']:.3f} R4_ABC={ret['mean_ABC_acc']:.3f} "
                f"Code={ct['clean_L4']:.3f} (copy={ct['copy_initial_floor']['clean_L4']:.3f})",
                flush=True,
            )
            del m
            _reset_gpu()
        results["pillars"]["pillar4_unified"] = p4

    out_path = Path(args.out) if args.out else (REPO_ROOT / "Experiment Result" / "V10" / "RTX4050_LOCAL_PROOF.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[RTX4050] Saved report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
