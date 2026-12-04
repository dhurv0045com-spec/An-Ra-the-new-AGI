"""NB4 Experiment Suite: Multi-Seed Elendril Graft Replication, Frozen Causal Observatory, & ConfirmLock."""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

from anra_v5.planthir.custody import ConfirmLock
from anra_v5.planthir.instrument import amp_autocast_context

from ..architectures.models import ElendrilHexcoreGraftWrapper, parameter_receipt
from ..benchmarks.identifiable_worlds import collate_execution_batch, sample_execution_dataset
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
    device: torch.device,
    train_families: List[Dict[str, Any]],
    dev_families: List[Dict[str, Any]],
    confirm_families: List[Dict[str, Any]],
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    model = ElendrilHexcoreGraftWrapper(variant=variant, scale=scale).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3 if scale == "micro" else 6e-4, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    tr_rows = [v for f in train_families for v in f["views"]]
    batch_size = min(16 if scale == "micro" else 32, len(tr_rows))
    rng = torch.Generator().manual_seed(seed * 313 + 17)
    model.train()

    for _ in range(steps):
        idx = torch.randint(0, len(tr_rows), (batch_size,), generator=rng).tolist()
        xb, yb, lb = collate_execution_batch([tr_rows[i] for i in idx], device)
        opt.zero_grad(set_to_none=True)
        with amp_autocast_context(device, use_amp=True if device.type == "cuda" else None):
            out = model(xb, lengths=lb)
            loss = F.nll_loss(out["logits"].float(), yb) + out.get("aux_loss", 0.0)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

    donor_cert = model.donor.activity_certificate() if hasattr(model, "donor") else None
    dev_funnel = compute_process_funnel(model, dev_families, collate_execution_batch, device)

    dev_rows = [v for f in dev_families for v in f["views"]]
    x_dev, y_dev, l_dev = collate_execution_batch(dev_rows, device)
    causal = run_frozen_causal_suite(model, x_dev, y_dev, lengths=l_dev)

    # Per-family 4-view correctness vector for paired McNemar & Bootstrap
    model.eval()
    with torch.no_grad():
        preds = model(x_dev, lengths=l_dev)["logits"].argmax(dim=-1)
    view_correct = (preds == y_dev).cpu().tolist()
    fam_scores = [
        1.0 if all(view_correct[4 * i : 4 * (i + 1)]) else 0.0
        for i in range(len(dev_families))
    ]

    return {
        "variant": variant,
        "scale": scale,
        "seed": seed,
        "params": parameter_receipt(model),
        "donor_cert": donor_cert,
        "dev_funnel": dev_funnel,
        "causal": causal,
        "_model": model,
        "_dev_view_correct": view_correct,
        "_dev_fam_scores": fam_scores,
    }


def _check_x7_bridge_availability() -> Dict[str, Any]:
    """Verify historical X7 tasks/primitives bridge availability without running heavy loops on CPU."""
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
    print(f"[NB4] Running mode={args.mode} on device={device}", flush=True)

    scale = "micro" if args.mode == "quick" else "S20"
    seeds = (7,) if args.mode == "quick" else (7, 19, 41)
    steps = 14 if args.mode == "quick" else 300

    train_fams = sample_execution_dataset("train", depths=(1, 2, 3), worlds_per_cell=2 if args.mode == "quick" else 8)
    dev_fams = sample_execution_dataset("dev", depths=(4,) if args.mode == "quick" else (8, 16), worlds_per_cell=2 if args.mode == "quick" else 6, start_world_id=10000)
    confirm_fams = sample_execution_dataset("confirm", depths=(6,) if args.mode == "quick" else (16, 32), worlds_per_cell=2 if args.mode == "quick" else 6, start_world_id=30000)

    variants = ("parent", "graft_cdce", "dense_ctrl", "sham_ctrl")
    lock = ConfirmLock(args.out / "nb4_confirm_lock.json")
    required_keys = [f"{v}_s{s}" for v in variants for s in seeds]
    lock.seal(required_keys)

    completed_keys: List[str] = []
    dev_records: Dict[str, List[Dict[str, Any]]] = {v: [] for v in variants}

    for seed in seeds:
        for var in variants:
            rec = _train_graft_variant(var, scale, seed, steps, device, train_fams, dev_fams, confirm_fams)
            dev_records[var].append(rec)
            completed_keys.append(f"{var}_s{seed}")

    lock_state = lock.unlock_if_ready(completed_keys)

    # Paired stats comparing graft_cdce vs parent / dense_ctrl / sham_ctrl on dev
    pvals: Dict[str, float] = {}
    paired_contrasts: Dict[str, Any] = {}
    parent_views = [b for r in dev_records["parent"] for b in r["_dev_view_correct"]]
    parent_fams = [f for r in dev_records["parent"] for f in r["_dev_fam_scores"]]
    for comp in ("graft_cdce", "dense_ctrl", "sham_ctrl"):
        comp_views = [b for r in dev_records[comp] for b in r["_dev_view_correct"]]
        comp_fams = [f for r in dev_records[comp] for f in r["_dev_fam_scores"]]
        st = paired_statistical_report(parent_views, comp_views, parent_fams, comp_fams)
        paired_contrasts[f"{comp}_vs_parent"] = st
        pvals[f"{comp}_vs_parent"] = float(st["mcnemar"].get("p_value", 1.0))

    holm = holm_adjust_map(pvals)

    # Evaluate untouched confirm split ONLY if ConfirmLock unlocked cleanly
    confirm_results: Dict[str, Any] = {}
    if lock_state.get("unlocked"):
        for var in variants:
            con_scores = []
            for rec in dev_records[var]:
                fun = compute_process_funnel(rec["_model"], confirm_fams, collate_execution_batch, device)
                con_scores.append(fun)
            confirm_results[var] = con_scores

    # Strip non-JSON model objects before serialization
    clean_dev: Dict[str, List[Dict[str, Any]]] = {}
    for var, recs in dev_records.items():
        clean_dev[var] = [
            {k: v for k, v in r.items() if not k.startswith("_")}
            for r in recs
        ]

    report = {
        "schema": "neon-gen-c-nb4-v1",
        "mode": args.mode,
        "device": str(device),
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
