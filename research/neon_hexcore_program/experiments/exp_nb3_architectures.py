"""NB3 Experiment Suite: 5 Complete Architectures at micro/S3/S9/S20, Fresh Streaming, Cosine-vs-Dot Rescue & Funnel."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
import torch.nn.functional as F

from anra_v5.planthir.instrument import amp_autocast_context

from ..architectures.models import (
    SCALE_SPECS,
    HitchhikerHexcoreDecomposedModel,
    build_architecture,
    parameter_receipt,
)
from ..benchmarks.identifiable_worlds import (
    collate_execution_batch,
    sample_execution_dataset,
    stream_execution_batch,
)
from ..core.learning_algorithms import build_hexcore_optimizer
from ..observatory import (
    compute_process_funnel,
    run_frozen_causal_suite,
    run_preflight_shields,
    write_atomic_json_safe,
)


def _train_and_eval_arm(
    arch_name: str,
    scale: str,
    seed: int,
    steps: int,
    batch_size: int,
    mode: str,
    device: torch.device,
    use_amp: bool,
    quick_train_rows: Sequence[Dict[str, Any]],
    eval_families: Sequence[Dict[str, Any]],
    out_dir: Path,
) -> Dict[str, Any]:
    ckpt_path = out_dir / f"{arch_name}_{scale}_s{seed}.pt"
    done_path = out_dir / f"{arch_name}_{scale}_s{seed}.done.json"
    if done_path.is_file() and mode == "full":
        import json
        print(f"[NB3] Loaded completed receipt {done_path.name}", flush=True)
        return json.loads(done_path.read_text(encoding="utf-8"))

    torch.manual_seed(seed)
    model = build_architecture(arch_name, scale=scale).to(device)
    receipt = parameter_receipt(model)

    opt_kind = "muon_v2" if arch_name in ("qios_v2", "neon_cdce") else "adamw"
    lr = 2e-3 if scale == "micro" else (8e-4 if scale == "S3" else 5e-4)
    opt, opt_rep = build_hexcore_optimizer(model, kind=opt_kind, lr=lr, muon_lr=lr * 4.0)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(use_amp and device.type == "cuda"))

    start_step = 0
    milestones: List[Dict[str, Any]] = []
    if ckpt_path.is_file():
        saved = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        start_step = int(saved.get("step", 0))
        milestones = saved.get("milestones", [])
        print(f"[NB3] Resumed {arch_name} ({scale}, s{seed}) from step {start_step}/{steps}", flush=True)

    t0 = time.monotonic()
    first_loss = None
    last_loss = None
    stream_rng = random.Random(seed * 1009 + 17 + start_step)
    quick_rng = torch.Generator().manual_seed(seed * 101 + 7)
    log_every = max(1, steps // 4) if mode == "full" else steps + 1

    model.train()
    for step in range(start_step, steps):
        if mode == "full":
            xb, yb, lb = stream_execution_batch("train", batch_size=batch_size, depths=(1, 2, 3), rng=stream_rng, device=device)
        else:
            idx = torch.randint(0, len(quick_train_rows), (min(batch_size, len(quick_train_rows)),), generator=quick_rng).tolist()
            xb, yb, lb = collate_execution_batch([quick_train_rows[i] for i in idx], device)

        opt.zero_grad(set_to_none=True)
        with amp_autocast_context(device, use_amp=use_amp if device.type == "cuda" else None):
            out = model(xb, lengths=lb)
            ce = F.cross_entropy(out["logits"].float(), yb)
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

        if (step + 1) % log_every == 0:
            mf = compute_process_funnel(model, eval_families[:16], collate_execution_batch, device)
            model.train()
            m_entry = {
                "step": step + 1,
                "ce_loss": round(last_loss, 4),
                "dev_view": round(mf.get("stage2_view_accuracy", 0.0), 4),
                "dev_joint": round(mf.get("stage5_4view_joint_accuracy", 0.0), 4),
                "elapsed_s": round(time.monotonic() - t0, 1),
            }
            milestones.append(m_entry)
            print(f"[NB3] {arch_name} {scale} s{seed} step {step + 1}/{steps} ce={m_entry['ce_loss']} view={m_entry['dev_view']} joint={m_entry['dev_joint']} ({m_entry['elapsed_s']}s)", flush=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step + 1, "milestones": milestones}, ckpt_path)

    elapsed = round(time.monotonic() - t0, 2)
    funnel = compute_process_funnel(model, eval_families, collate_execution_batch, device)
    ev_rows = [v for f in eval_families for v in f["views"]]
    x_ev, y_ev, l_ev = collate_execution_batch(ev_rows, device)
    causal = run_frozen_causal_suite(model, x_ev, y_ev, lengths=l_ev)

    diagnostic_branch = None
    if funnel.get("stage5_4view_joint_accuracy", 0.0) < 0.15:
        diagnostic_branch = {
            "triggered": True,
            "reason": "joint_4view < 0.15",
            "top_pred_concentration": causal["top_pred_concentration"],
            "transport_flip_rate": causal["interventions"].get("disable_state_transport", {}).get("flip_rate", None),
            "attention_flip_rate": causal["interventions"].get("disable_attention", {}).get("flip_rate", None),
        }

    result = {
        "architecture": arch_name,
        "scale": scale,
        "seed": seed,
        "steps": steps,
        "batch_size": batch_size,
        "elapsed_s": elapsed,
        "param_receipt": receipt,
        "optimizer": opt_rep["kind"],
        "first_ce_loss": round(first_loss or 0.0, 4),
        "last_ce_loss": round(last_loss or 0.0, 4),
        "milestones": milestones,
        "process_funnel": funnel,
        "causal_interventions": causal["interventions"],
        "diagnostic_branch": diagnostic_branch,
    }
    if mode == "full":
        write_atomic_json_safe(done_path, result)
    return result


def run_y8_cosine_vs_dot_probe(mode: str, device: torch.device) -> Dict[str, Any]:
    """Direct scaling-width probe testing Hitchhiker Y8 Cosine-vs-Dot addressing (+ frozen swap rescue)."""
    if mode == "quick":
        scales, seeds, steps, bsz = ("micro",), (7,), 12, 16
        eval_fams = sample_execution_dataset("dev", families=("pointer_graph", "automata"), depths=(3,), worlds_per_cell=2, start_world_id=5_100_000)
    else:
        scales, seeds, steps, bsz = ("S3", "S20"), (7, 19), 1000, 24
        eval_fams = sample_execution_dataset("dev", families=("pointer_graph", "automata"), depths=(4, 8), worlds_per_cell=4, start_world_id=5_100_000)

    out: Dict[str, Any] = {}
    for scale in scales:
        for use_cos in (False, True):
            label = f"{scale}_{'cosine' if use_cos else 'dot'}"
            view_accs, joint_accs, frozen_rescue_deltas = [], [], []
            params = 0
            for seed in seeds:
                rng = random.Random(seed * 997 + (1 if use_cos else 0))
                torch.manual_seed(seed)
                model = HitchhikerHexcoreDecomposedModel(scale=scale, use_cosine=use_cos).to(device)
                params = parameter_receipt(model)["total_params"]
                opt = torch.optim.AdamW(model.parameters(), lr=1e-3 if scale == "micro" else 6e-4)
                for _ in range(steps):
                    xb, yb, lb = stream_execution_batch("train", batch_size=bsz, families=("pointer_graph", "automata"), depths=(1, 2, 3), rng=rng, device=device)
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(model(xb, lengths=lb)["logits"], yb)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                funnel = compute_process_funnel(model, eval_fams, collate_execution_batch, device)
                view_accs.append(funnel["stage2_view_accuracy"])
                joint_accs.append(funnel["stage5_4view_joint_accuracy"])

                if not use_cos:
                    model.set_cosine_mode(True)
                    f_swap = compute_process_funnel(model, eval_fams, collate_execution_batch, device)
                    frozen_rescue_deltas.append(round(f_swap["stage2_view_accuracy"] - funnel["stage2_view_accuracy"], 4))
                    model.set_cosine_mode(False)

            out[label] = {
                "scale": scale,
                "use_cosine": use_cos,
                "params": params,
                "mean_view_acc": round(sum(view_accs) / len(view_accs), 4),
                "mean_joint_acc": round(sum(joint_accs) / len(joint_accs), 4),
                "frozen_cosine_swap_view_deltas": frozen_rescue_deltas if not use_cos else None,
            }
            if mode == "full":
                print(f"[NB3][Y8-Probe] {label}: view={out[label]['mean_view_acc']} joint={out[label]['mean_joint_acc']}", flush=True)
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
    (args.out / "checkpoints").mkdir(parents=True, exist_ok=True)
    print(f"[NB3] Running mode={args.mode} on device={device}", flush=True)

    from ..core import contextual_compiler, geometries, parallel_scan
    from ..architectures import models as arch_models

    sample_train = sample_execution_dataset("train", families=("automata",), depths=(1, 2), worlds_per_cell=1)
    sample_x, sample_y, _ = collate_execution_batch(sample_train[0]["views"], device)
    preflight_models = {
        a: build_architecture(a, scale="micro").to(device)
        for a in ("baseline_rope", "pointer_rope", "qios_v2", "neon_cdce", "graft_cdce", "hitchhiker_hexcore")
    }
    shields = run_preflight_shields(preflight_models, sample_x, sample_y, source_modules=(parallel_scan, geometries, contextual_compiler, arch_models))
    if not shields["passed"]:
        raise RuntimeError(f"Palantiri preflight shield failed: {shields}")

    scale_receipts = {s: parameter_receipt(build_architecture("neon_cdce", scale=s)) for s in SCALE_SPECS}

    if args.mode == "quick":
        quick_train = sample_execution_dataset("train", depths=(1, 2, 3), worlds_per_cell=1)
        quick_rows = [v for f in quick_train for v in f["views"]]
        eval_fams = sample_execution_dataset("confirm", depths=(4, 8), worlds_per_cell=1, start_world_id=7_000_000)
        jobs = [(a, "micro", 7, 10, 16) for a in ("baseline_rope", "pointer_rope", "qios_v2", "neon_cdce", "hitchhiker_hexcore")]
    else:
        quick_rows = []
        eval_fams = sample_execution_dataset("confirm", depths=(4, 8, 16), worlds_per_cell=3, start_world_id=7_000_000)
        jobs = (
            [(a, "S3", seed, 1600, 32) for a in ("baseline_rope", "pointer_rope", "qios_v2", "neon_cdce", "hitchhiker_hexcore") for seed in (7, 19, 41)]
            + [(a, "S9", seed, 1200, 32) for a in ("pointer_rope", "qios_v2", "neon_cdce", "hitchhiker_hexcore") for seed in (7, 19)]
            + [(a, "S20", seed, 1000, 24) for a in ("pointer_rope", "qios_v2", "neon_cdce", "hitchhiker_hexcore") for seed in (7, 19)]
        )

    results: List[Dict[str, Any]] = []
    n_gpus = torch.cuda.device_count() if device.type == "cuda" else 1

    def _run_job(lane: int, sub_jobs: List[tuple[str, str, int, int, int]]) -> List[Dict[str, Any]]:
        dev = torch.device(f"cuda:{lane}" if device.type == "cuda" else "cpu")
        if dev.type == "cuda":
            torch.cuda.set_device(dev)
        out_rows = []
        for a, s, seed, steps, bsz in sub_jobs:
            if time.monotonic() >= cutoff:
                print(f"[NB3] Budget reached; stopping lane {lane} cleanly.", flush=True)
                break
            out_rows.append(
                _train_and_eval_arm(
                    a, s, seed, steps=steps, batch_size=bsz, mode=args.mode,
                    device=dev, use_amp=(dev.type == "cuda"),
                    quick_train_rows=quick_rows, eval_families=eval_fams,
                    out_dir=args.out / "checkpoints",
                )
            )
        return out_rows

    if n_gpus > 1:
        with ThreadPoolExecutor(max_workers=n_gpus) as pool:
            futs = [pool.submit(_run_job, g, jobs[g::n_gpus]) for g in range(n_gpus)]
            for fut in futs:
                results.extend(fut.result())
    else:
        results = _run_job(0, jobs)

    report = {
        "schema": "neon-gen-c-nb3-v2",
        "mode": args.mode,
        "device": str(device),
        "n_gpus": n_gpus,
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
