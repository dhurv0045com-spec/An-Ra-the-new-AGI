"""NB4 Experiment Suite: Multi-Seed S20 Elendril Graft Replication, Dual-T4 Dispatch & Sealed ConfirmLock."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
import torch.nn.functional as F

from anra_v5.planthir.custody import ConfirmLock
from anra_v5.planthir.instrument import amp_autocast_context

from ..architectures.models import ElendrilHexcoreGraftWrapper, parameter_receipt
from ..benchmarks.identifiable_worlds import (
    collate_execution_batch,
    sample_execution_dataset,
    stream_execution_batch,
)
from ..observatory import (
    compute_process_funnel,
    holm_adjust_map,
    paired_statistical_report,
    run_frozen_causal_suite,
    write_atomic_json_safe,
)


def _train_graft_variant(
    variant: str,
    scale: str,
    seed: int,
    steps: int,
    batch_size: int,
    mode: str,
    device: torch.device,
    quick_train_rows: Sequence[Dict[str, Any]],
    dev_families: List[Dict[str, Any]],
    confirm_families: List[Dict[str, Any]],
    ckpt_dir: Path,
) -> Dict[str, Any]:
    ckpt_path = ckpt_dir / f"{variant}_{scale}_s{seed}.pt"
    torch.manual_seed(seed)
    model = ElendrilHexcoreGraftWrapper(variant=variant, scale=scale).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3 if scale == "micro" else 5e-4, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    start_step = 0
    if ckpt_path.is_file() and mode == "full":
        saved = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        start_step = int(saved.get("step", 0))
        print(f"[NB4] Resumed {variant} s{seed} from step {start_step}/{steps}", flush=True)

    stream_rng = random.Random(seed * 313 + 17 + start_step)
    quick_rng = torch.Generator().manual_seed(seed * 313 + 17)
    log_every = max(1, steps // 6) if mode == "full" else steps + 1
    t0 = time.monotonic()

    model.train()
    for step in range(start_step, steps):
        if mode == "full":
            xb, yb, lb = stream_execution_batch("train", batch_size=batch_size, depths=(1, 2, 3), rng=stream_rng, device=device)
        else:
            idx = torch.randint(0, len(quick_train_rows), (min(batch_size, len(quick_train_rows)),), generator=quick_rng).tolist()
            xb, yb, lb = collate_execution_batch([quick_train_rows[i] for i in idx], device)

        opt.zero_grad(set_to_none=True)
        with amp_autocast_context(device, use_amp=True if device.type == "cuda" else None):
            out = model(xb, lengths=lb)
            loss = F.nll_loss(out["logits"].float(), yb) + out.get("aux_loss", 0.0)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if (step + 1) % log_every == 0:
            df = compute_process_funnel(model, dev_families[:12], collate_execution_batch, device)
            model.train()
            print(f"[NB4] {variant} {scale} s{seed} step {step + 1}/{steps} loss={float(loss.detach().item()):.4f} dev_view={df['stage2_view_accuracy']:.4f} dev_joint={df['stage5_4view_joint_accuracy']:.4f} ({time.monotonic()-t0:.1f}s)", flush=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step + 1}, ckpt_path)

    donor_cert = model.donor.activity_certificate() if hasattr(model, "donor") else None
    dev_funnel = compute_process_funnel(model, dev_families, collate_execution_batch, device)
    dev_rows = [v for f in dev_families for v in f["views"]]
    x_dev, y_dev, l_dev = collate_execution_batch(dev_rows, device)
    causal = run_frozen_causal_suite(model, x_dev, y_dev, lengths=l_dev)

    model.eval()
    with torch.no_grad():
        preds = model(x_dev, lengths=l_dev)["logits"].argmax(dim=-1)
    view_correct = (preds == y_dev).cpu().tolist()
    fam_scores = [1.0 if all(view_correct[4 * i : 4 * (i + 1)]) else 0.0 for i in range(len(dev_families))]

    confirm_funnel = compute_process_funnel(model, confirm_families, collate_execution_batch, device)
    return {
        "variant": variant,
        "scale": scale,
        "seed": seed,
        "steps": steps,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "params": parameter_receipt(model),
        "donor_cert": donor_cert,
        "dev_funnel": dev_funnel,
        "causal": causal,
        "confirm_funnel": confirm_funnel,
        "dev_view_correct": view_correct,
        "dev_fam_scores": fam_scores,
    }


def _check_x7_bridge_availability() -> Dict[str, Any]:
    try:
        from experiments.x7.tasks import audit_x7_split_independence
        return {"available": True, "audit_fn": audit_x7_split_independence.__name__}
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def main() -> None:
    parser = argparse.ArgumentParser(description="NB4 Multi-Seed Elendril Graft Confirmation Suite")
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument("--out", type=Path, default=Path("research/neon_hexcore_program/results/local_qualification"))
    args = parser.parse_args()

    device = torch.device("cuda" if (args.mode == "full" and torch.cuda.is_available()) else "cpu")
    if args.mode == "full" and device.type != "cuda":
        raise RuntimeError("NB4 full mode requires GPU; pass --mode quick on CPU.")

    t0 = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.out / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f"[NB4] Running mode={args.mode} on device={device}", flush=True)

    if args.mode == "quick":
        scale, seeds, steps, bsz = "micro", (7,), 14, 16
        quick_train = sample_execution_dataset("train", depths=(1, 2, 3), worlds_per_cell=2)
        quick_rows = [v for f in quick_train for v in f["views"]]
        dev_fams = sample_execution_dataset("dev", depths=(4,), worlds_per_cell=2, start_world_id=5_000_000)
        confirm_fams = sample_execution_dataset("confirm", depths=(6,), worlds_per_cell=2, start_world_id=7_000_000)
    else:
        scale, seeds, steps, bsz = "S20", (7, 19, 41), 1500, 24
        quick_rows = []
        dev_fams = sample_execution_dataset("dev", depths=(4, 8), worlds_per_cell=4, start_world_id=5_000_000)
        confirm_fams = sample_execution_dataset("confirm", depths=(8, 16), worlds_per_cell=4, start_world_id=7_000_000)

    variants = ("parent", "graft_cdce", "dense_ctrl", "sham_ctrl")
    lock = ConfirmLock(args.out / "nb4_confirm_lock.json")
    required_keys = [f"{v}_s{s}" for v in variants for s in seeds]
    lock.seal(required_keys)

    jobs = [(var, seed) for seed in seeds for var in variants]
    n_gpus = torch.cuda.device_count() if device.type == "cuda" else 1

    def _worker(lane: int, sub_jobs: List[tuple[str, int]]) -> List[Dict[str, Any]]:
        dev = torch.device(f"cuda:{lane}" if device.type == "cuda" else "cpu")
        if dev.type == "cuda":
            torch.cuda.set_device(dev)
        rows = []
        for var, seed in sub_jobs:
            rows.append(_train_graft_variant(var, scale, seed, steps, bsz, args.mode, dev, quick_rows, dev_fams, confirm_fams, ckpt_dir))
        return rows

    all_records: List[Dict[str, Any]] = []
    if n_gpus > 1:
        with ThreadPoolExecutor(max_workers=n_gpus) as pool:
            for fut in [pool.submit(_worker, g, jobs[g::n_gpus]) for g in range(n_gpus)]:
                all_records.extend(fut.result())
    else:
        all_records = _worker(0, jobs)

    dev_records: Dict[str, List[Dict[str, Any]]] = {v: [] for v in variants}
    completed_keys: List[str] = []
    for rec in all_records:
        dev_records[rec["variant"]].append(rec)
        completed_keys.append(f"{rec['variant']}_s{rec['seed']}")
    for v in variants:
        dev_records[v].sort(key=lambda r: int(r["seed"]))

    lock_state = lock.unlock_if_ready(completed_keys)

    pvals: Dict[str, float] = {}
    paired_contrasts: Dict[str, Any] = {}
    parent_views = [b for r in dev_records["parent"] for b in r["dev_view_correct"]]
    parent_fams = [f for r in dev_records["parent"] for f in r["dev_fam_scores"]]
    for comp in ("graft_cdce", "dense_ctrl", "sham_ctrl"):
        comp_views = [b for r in dev_records[comp] for b in r["dev_view_correct"]]
        comp_fams = [f for r in dev_records[comp] for f in r["dev_fam_scores"]]
        st = paired_statistical_report(parent_views, comp_views, parent_fams, comp_fams)
        paired_contrasts[f"{comp}_vs_parent"] = st
        pvals[f"{comp}_vs_parent"] = float(st["mcnemar"].get("p_value", 1.0))

    holm = holm_adjust_map(pvals)
    confirm_results: Dict[str, Any] = {}
    if lock_state.get("unlocked"):
        for var in variants:
            confirm_results[var] = [r["confirm_funnel"] for r in dev_records[var]]

    clean_dev = {
        var: [{k: v for k, v in r.items() if k not in ("dev_view_correct", "dev_fam_scores", "confirm_funnel")} for r in recs]
        for var, recs in dev_records.items()
    }

    report = {
        "schema": "neon-gen-c-nb4-v2",
        "mode": args.mode,
        "device": str(device),
        "n_gpus": n_gpus,
        "x7_bridge": _check_x7_bridge_availability(),
        "confirm_lock": lock_state,
        "dev_records": clean_dev,
        "paired_contrasts": paired_contrasts,
        "holm_bonferroni": holm,
        "confirm_results": confirm_results,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    out_file = write_atomic_json_safe(args.out / f"nb4_{args.mode}.json", report)
    print(f"[NB4] Finished in {report['elapsed_s']}s -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
