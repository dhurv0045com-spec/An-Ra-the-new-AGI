"""NB3 Experiment Suite: 5 Complete Architectures at micro/S3/S9/S20, Cosine-vs-Dot Rescue, & Causal Funnel."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
import torch.nn.functional as F

from ..observatory import (
    compute_process_funnel,
    run_frozen_causal_suite,
    run_preflight_shields,
    write_atomic_json_safe,
)

from anra_v5.planthir.instrument import amp_autocast_context
from ..architectures.models import (
    SCALE_SPECS,
    HitchhikerHexcoreDecomposedModel,
    build_architecture,
    parameter_receipt,
)
from ..benchmarks.identifiable_worlds import collate_execution_batch, sample_execution_dataset
from ..core.learning_algorithms import build_hexcore_optimizer
from ..observatory import (
    compute_process_funnel,
    run_frozen_causal_suite,
    run_preflight_shields,
)


def _train_and_eval_arm(
    arch_name: str,
    scale: str,
    seed: int,
    steps: int,
    device: torch.device,
    use_amp: bool,
    train_families: Sequence[Dict[str, Any]],
    eval_families: Sequence[Dict[str, Any]],
    out_dir: Path,
) -> Dict[str, Any]:
    ckpt_path = out_dir / f"{arch_name}_{scale}_s{seed}.pt"
    torch.manual_seed(seed)
    model = build_architecture(arch_name, scale=scale).to(device)
    receipt = parameter_receipt(model)

    opt_kind = "muon_v2" if arch_name in ("qios_v2", "neon_cdce") else "adamw"
    opt, opt_rep = build_hexcore_optimizer(model, kind=opt_kind, lr=2e-3 if scale == "micro" else 6e-4, muon_lr=8e-3 if scale == "micro" else 2.5e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(use_amp and device.type == "cuda"))

    tr_rows = [v for f in train_families for v in f["views"]]
    batch_size = min(16 if scale == "micro" else 32, len(tr_rows))

    start_step = 0
    if ckpt_path.is_file():
        saved = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        start_step = int(saved.get("step", 0))
        print(f"[NB3] Resumed {arch_name} ({scale}, seed={seed}) from step {start_step}/{steps}", flush=True)

    t0 = time.monotonic()
    first_loss = None
    last_loss = None
    rng = torch.Generator().manual_seed(seed * 101 + 7)
    model.train()

    for step in range(start_step, steps):
        idx = torch.randint(0, len(tr_rows), (batch_size,), generator=rng).tolist()
        xb, yb, lb = collate_execution_batch([tr_rows[i] for i in idx], device)
        opt.zero_grad(set_to_none=True)
        with amp_autocast_context(device, use_amp=use_amp if device.type == "cuda" else None):
            out = model(xb, lengths=lb)
            ce = F.cross_entropy(out["logits"].float(), yb)
            # Small auxiliary LM signal on prompt continuation preserving S_lang without drowning answer gradients
            lm = F.cross_entropy(out["lm_logits"][:, :-1].float().reshape(-1, out["lm_logits"].shape[-1]), xb[:, 1:].reshape(-1), ignore_index=0)
            loss = ce + 0.05 * lm + out.get("aux_loss", 0.0)
        if first_loss is None:
            first_loss = float(ce.detach().item())
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        last_loss = float(ce.detach().item())

        if (step + 1) % max(20, steps // 2) == 0:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step + 1}, ckpt_path)

    elapsed = round(time.monotonic() - t0, 2)
    funnel = compute_process_funnel(model, eval_families, collate_execution_batch, device)
    ev_rows = [v for f in eval_families for v in f["views"]]
    x_ev, y_ev, l_ev = collate_execution_batch(ev_rows, device)
    causal = run_frozen_causal_suite(model, x_ev, y_ev, lengths=l_ev)

    # Automatic failure-recovery check: if joint score < 0.15, verify gradient & attention vs transport sensitivity
    diagnostic_branch = None
    if funnel.get("stage5_4view_joint_accuracy", 0.0) < 0.15:
        diagnostic_branch = {
            "triggered": True,
            "reason": "joint_4view < 0.15",
            "top_pred_concentration": causal["top_pred_concentration"],
            "transport_flip_rate": causal["interventions"].get("disable_state_transport", {}).get("flip_rate", None),
            "attention_flip_rate": causal["interventions"].get("disable_attention", {}).get("flip_rate", None),
        }

    return {
        "architecture": arch_name,
        "scale": scale,
        "seed": seed,
        "steps": steps,
        "elapsed_s": elapsed,
        "param_receipt": receipt,
        "optimizer": opt_rep["kind"],
        "first_ce_loss": round(first_loss or 0.0, 4),
        "last_ce_loss": round(last_loss or 0.0, 4),
        "process_funnel": funnel,
        "causal_interventions": causal["interventions"],
        "diagnostic_branch": diagnostic_branch,
    }


def run_y8_cosine_vs_dot_probe(mode: str, device: torch.device) -> Dict[str, Any]:
    """Direct scaling-width probe testing Hitchhiker Y8 Cosine-vs-Dot addressing on Arch E."""
    scale = "micro" if mode == "quick" else "S20"
    steps = 12 if mode == "quick" else 90
    train_fams = sample_execution_dataset("train", families=("pointer_graph", "automata"), depths=(1, 2), worlds_per_cell=2 if mode == "quick" else 6)
    eval_fams = sample_execution_dataset("dev", families=("pointer_graph", "automata"), depths=(3 if mode == "quick" else 8,), worlds_per_cell=2 if mode == "quick" else 6, start_world_id=8000)

    out: Dict[str, Any] = {}
    for use_cos in (False, True):
        label = f"{scale}_{'cosine' if use_cos else 'dot'}"
        torch.manual_seed(7)
        model = HitchhikerHexcoreDecomposedModel(scale=scale, use_cosine=use_cos).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        tr_rows = [v for f in train_fams for v in f["views"]]
        x_tr, y_tr, l_tr = collate_execution_batch(tr_rows[: min(32, len(tr_rows))], device)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x_tr, lengths=l_tr)["logits"], y_tr)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        funnel = compute_process_funnel(model, eval_fams, collate_execution_batch, device)
        out[label] = {"scale": scale, "use_cosine": use_cos, "funnel": funnel, "params": parameter_receipt(model)["total_params"]}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="NB3 Complete Architectures & Scaling Suite")
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument("--out", type=Path, default=Path("research/neon_hexcore_program/results/local_qualification"))
    parser.add_argument("--minutes", type=int, default=420)
    args = parser.parse_args()

    device = torch.device("cuda" if (args.mode == "full" and torch.cuda.is_available()) else "cpu")
    if args.mode == "full" and device.type != "cuda":
        raise RuntimeError("NB3 full mode requires GPU; pass --mode quick on CPU.")

    t0 = time.monotonic()
    cutoff = t0 + 60.0 * args.minutes
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"[NB3] Running mode={args.mode} on device={device}", flush=True)

    # Preflight shields across all 5 architectures first
    from ..core import contextual_compiler, geometries, parallel_scan
    from ..architectures import models as arch_models

    sample_train = sample_execution_dataset("train", families=("automata",), depths=(1, 2), worlds_per_cell=1)
    sample_x, sample_y, _ = collate_execution_batch(sample_train[0]["views"], device)
    preflight_models = {
        a: build_architecture(a, scale="micro").to(device)
        for a in ("baseline_rope", "pointer_rope", "qios_v2", "neon_cdce", "graft_cdce", "hitchhiker_hexcore")
    }
    shields = run_preflight_shields(
        preflight_models,
        sample_x,
        sample_y,
        source_modules=(parallel_scan, geometries, contextual_compiler, arch_models),
    )
    if not shields["passed"]:
        raise RuntimeError(f"Palantiri preflight shield failed: {shields}")

    scale_receipts = {s: parameter_receipt(build_architecture("neon_cdce", scale=s)) for s in SCALE_SPECS}

    train_fams = sample_execution_dataset("train", depths=(1, 2, 3), worlds_per_cell=1 if args.mode == "quick" else 6)
    eval_fams = sample_execution_dataset("confirm", depths=(4, 8) if args.mode == "quick" else (8, 16, 32), worlds_per_cell=1 if args.mode == "quick" else 4, start_world_id=20000)

    arms = ("baseline_rope", "pointer_rope", "qios_v2", "neon_cdce", "hitchhiker_hexcore")
    scales = ("micro",) if args.mode == "quick" else ("S3", "S9", "S20")
    seeds = (7,) if args.mode == "quick" else (7, 19)
    steps = 10 if args.mode == "quick" else 240

    jobs = [(a, s, seed) for s in scales for a in arms for seed in seeds]
    results: List[Dict[str, Any]] = []
    n_gpus = torch.cuda.device_count() if device.type == "cuda" else 1

    def _run_job(lane: int, sub_jobs: List[tuple[str, str, int]]) -> List[Dict[str, Any]]:
        dev = torch.device(f"cuda:{lane}" if device.type == "cuda" else "cpu")
        out_rows = []
        for a, s, seed in sub_jobs:
            if time.monotonic() >= cutoff:
                break
            out_rows.append(
                _train_and_eval_arm(
                    a,
                    s,
                    seed,
                    steps=steps,
                    device=dev,
                    use_amp=(dev.type == "cuda"),
                    train_families=train_fams,
                    eval_families=eval_fams,
                    out_dir=args.out / "checkpoints",
                )
            )
        return out_rows

    (args.out / "checkpoints").mkdir(parents=True, exist_ok=True)
    if n_gpus > 1:
        with ThreadPoolExecutor(max_workers=n_gpus) as pool:
            futs = [pool.submit(_run_job, g, jobs[g::n_gpus]) for g in range(n_gpus)]
            for fut in futs:
                results.extend(fut.result())
    else:
        results = _run_job(0, jobs)

    report = {
        "schema": "neon-gen-c-nb3-v1",
        "mode": args.mode,
        "device": str(device),
        "preflight_shields_passed": shields["passed"],
        "scale_receipts": scale_receipts,
        "runs": results,
        "y8_cosine_vs_dot_probe": run_y8_cosine_vs_dot_probe(args.mode, device),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    out_file = write_atomic_json_safe(args.out / f"nb3_{args.mode}.json", report)
    print(f"[NB3] Finished in {report['elapsed_s']}s -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
