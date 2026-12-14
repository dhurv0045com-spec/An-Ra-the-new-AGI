"""Stage S1: Controlled scaling-repair factorial, function-preserving expansion, and cross-architecture repairs."""
from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path
import time
from typing import Any, Mapping

import torch
from torch import nn
from torch.nn import functional as F

from anra_v5.palantiri import amp_autocast_context
from experiments.avendi_y8.scale import _answer_loss, _episode_batch, _sample_exposure, _score, _transformer_structured_loss
from experiments.avendi_y8b.architectures import BoundTransformer, GatedHybrid, IndependentHeads, NormalizedRecurrent
from experiments.avendi_y8b.objectives import categorical_loss
from experiments.avendi_y8b.scaling import expand_frozen
from . import SEEDS
from .models import (
    BoundTransformerRepaired,
    GatedHybridRepaired,
    IndependentHeadsRepaired,
    NormalizedRecurrentRepaired,
    TemperatureExecutorV9,
)

Y9_LARGE_WIDTHS = {
    "categorical": 3091,
    "multihead": 3087,
    "continuous": 1563,
    "hybrid": 1189,
    "transformer": 512,
}


def jobs() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def add(stage: str, arm: str, width: int, seed: int, **kw: Any) -> None:
        row = {
            "id": f"S1-{stage}-{arm}-w{width}-s{seed}",
            "worker": "scaling",
            "stage": stage,
            "arm": arm,
            "width": width,
            "seed": seed,
            "updates": 512,
            "families": 192,
            "dev_families": 128,
            "batch_size": 16,
            "lr": 1e-3,
            "objective": "endpoint_loss",
            "profile_group": "S_LARGE" if width >= 512 else "S_SMALL",
            **kw,
        }
        rows.append(row)

    # 1. Controlled 2x2 factorial at width 3091 + compact reference + width-aware LR control
    for seed in SEEDS:
        add("S1_compact", "native", 96, seed, lr=1e-3)
        add("S1_factorial", "native", 3091, seed, lr=1e-3, addressing="native")
        add("S1_factorial", "native_lr1e4", 3091, seed, lr=1e-4, addressing="native")
        add("S1_factorial", "cosine_lr1e3", 3091, seed, lr=1e-3, addressing="cosine")
        add("S1_factorial", "cosine_lr1e4", 3091, seed, lr=1e-4, addressing="cosine")
        add("S1_control", "width_aware", 3091, seed, lr=1e-3, optimizer_rule="width_aware")

    # 2. Function-preserving expansion from fresh compact donor (disclosing donor + child exposure)
    for arm in ("expanded_unfrozen", "expanded_gradual"):
        for seed in SEEDS:
            parent_id = f"S1-S1_compact-native-w96-s{seed}"
            add(
                "S1_expansion",
                arm,
                96,
                seed,
                target_width=3091,
                parent=parent_id,
                profile_group="S_LARGE",
            )

    # 3. Cross-architecture scaling repairs vs un-repaired large baselines + sham head-gate control
    cross_arms = (
        ("multihead_unrepaired", "multihead", 96, "small"),
        ("multihead_unrepaired", "multihead", Y9_LARGE_WIDTHS["multihead"], "large"),
        ("multihead_repaired", "multihead", Y9_LARGE_WIDTHS["multihead"], "large"),
        ("multihead_sham_gate", "multihead", Y9_LARGE_WIDTHS["multihead"], "large"),
        ("continuous_unrepaired", "continuous", 96, "small"),
        ("continuous_unrepaired", "continuous", Y9_LARGE_WIDTHS["continuous"], "large"),
        ("continuous_repaired", "continuous", Y9_LARGE_WIDTHS["continuous"], "large"),
        ("hybrid_unrepaired", "hybrid", 96, "small"),
        ("hybrid_unrepaired", "hybrid", Y9_LARGE_WIDTHS["hybrid"], "large"),
        ("hybrid_repaired", "hybrid", Y9_LARGE_WIDTHS["hybrid"], "large"),
        ("transformer_unrepaired", "transformer", 128, "small"),
        ("transformer_unrepaired", "transformer", Y9_LARGE_WIDTHS["transformer"], "large"),
        ("transformer_repaired", "transformer", Y9_LARGE_WIDTHS["transformer"], "large"),
    )
    for arm, arch, width, size in cross_arms:
        for seed in SEEDS:
            add(
                "S1_cross_arch",
                arm,
                width,
                seed,
                arch=arch,
                size=size,
                lr=3e-4 if arm.endswith("_repaired") and arch == "transformer" else 1e-3,
                profile_group="S_LARGE" if size == "large" else "S_SMALL",
            )
    return rows


def build_model(arm: str, width: int, seed: int, size: str = "small") -> nn.Module:
    if arm in {"native", "native_lr1e4", "width_aware", "expanded_unfrozen", "expanded_gradual"}:
        return TemperatureExecutorV9(width=width, seed=seed, treatment="native")
    if arm in {"cosine_lr1e3", "cosine_lr1e4"}:
        return TemperatureExecutorV9(width=width, seed=seed, treatment="cosine")
    if arm == "multihead_unrepaired":
        return IndependentHeads(width=width, seed=seed)
    if arm == "multihead_repaired":
        return IndependentHeadsRepaired(width=width, seed=seed, sham_gate=False)
    if arm == "multihead_sham_gate":
        return IndependentHeadsRepaired(width=width, seed=seed, sham_gate=True)
    if arm == "continuous_unrepaired":
        return NormalizedRecurrent("continuous", width=width, seed=seed)
    if arm == "continuous_repaired":
        return NormalizedRecurrentRepaired(width=width, seed=seed)
    if arm == "hybrid_unrepaired":
        return GatedHybrid(width=width, seed=seed)
    if arm == "hybrid_repaired":
        return GatedHybridRepaired(width=width, seed=seed)
    if arm == "transformer_unrepaired":
        return BoundTransformer(512, 6, 8) if size == "large" else BoundTransformer(128, 2, 4)
    if arm == "transformer_repaired":
        return BoundTransformerRepaired(512, 6, 8) if size == "large" else BoundTransformerRepaired(128, 2, 4)
    raise ValueError(f"unknown S1 arm: {arm}")


def _config_hash(job: Mapping[str, Any]) -> str:
    stable = {k: v for k, v in job.items() if k not in {"updates", "canary"}}
    return hashlib.sha256(json.dumps(stable, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def run(job: Mapping[str, Any], output: Path, device: str) -> dict[str, Any]:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    canary = bool(job.get("canary"))
    seed = int(job["seed"])
    arm = str(job["arm"])
    width = int(job["width"])
    size = str(job.get("size", "large" if width >= 512 else "small"))
    torch.manual_seed(seed)
    random.seed(seed)
    dev = torch.device(device)

    donor_exposure = 0
    frozen_hooks = []
    if arm in {"expanded_unfrozen", "expanded_gradual"}:
        target_width = int(job.get("target_width", 3091))
        parent_ckpt = Path(job["parent_checkpoint"])
        cp_parent = torch.load(parent_ckpt, map_location=dev, weights_only=True)
        donor_exposure = int(cp_parent.get("rows_seen", 0))
        small = build_model("native", width, seed, "small").to(dev)
        small.load_state_dict(cp_parent["model"])
        small.eval()
        model = build_model("native", target_width, seed, "large").to(dev)
        expand_frozen(small, model)
        width = target_width
        if arm == "expanded_gradual":
            cw = small.width

            def _mask(param: nn.Parameter, mask: torch.Tensor) -> None:
                frozen_hooks.append(param.register_hook(lambda g: g * mask))

            em = torch.ones_like(model.emb.weight)
            em[: model.vocab_size, :cw] = 0
            _mask(model.emb.weight, em)
            for proj_name in ("q_proj", "k_proj"):
                p = getattr(model, proj_name).weight
                m = torch.ones_like(p)
                m[:cw, :cw] = 0
                _mask(p, m)
    else:
        model = build_model(arm, width, seed, size).to(dev)

    lr = float(job.get("lr", 1e-3))
    rule = str(job.get("optimizer_rule", "adamw_global"))
    if rule == "width_aware":
        core, proj = [], []
        for n, p in model.named_parameters():
            (proj if n.startswith(("q_proj.", "k_proj.")) else core).append(p)
        factor = math.sqrt(96.0 / max(1, width))
        opt = torch.optim.AdamW([{"params": core, "lr": lr}, {"params": proj, "lr": lr * factor}], weight_decay=0.01)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0 if arm == "expanded_gradual" else 0.01)

    base_lrs = [g["lr"] for g in opt.param_groups]
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_path = output / f"{job['id']}.pt"
    start = 0
    rows_seen = 0
    train_seconds = 0.0
    if ckpt_path.exists():
        prior = torch.load(ckpt_path, map_location=dev, weights_only=True)
        if prior.get("job_id") != job["id"] or prior.get("config_hash") != _config_hash(job):
            raise ValueError("foreign S1 checkpoint")
        if prior.get("resume_kind") == "inference_only":
            raise ValueError("cannot resume inference_only checkpoint")
        model.load_state_dict(prior["model"])
        opt.load_state_dict(prior["optimizer"])
        start = int(prior["update"])
        rows_seen = int(prior.get("rows_seen", 0))
        train_seconds = float(prior.get("train_seconds", 0.0))
        if prior.get("torch_rng") is not None:
            torch.set_rng_state(prior["torch_rng"].cpu())
        if dev.type == "cuda" and prior.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all([t.cpu() for t in prior["cuda_rng"]])

    epochs = 2 if canary else int(job.get("updates", 512))
    families = 8 if canary else int(job.get("families", 192))
    dev_families = 8 if canary else int(job.get("dev_families", 128))
    batch_size = 4 if canary else int(job.get("batch_size", 16))
    eval_episodes = _episode_batch(seed + 740_001, dev_families, "dev")

    def compute_loss(batch: list[dict[str, Any]]) -> torch.Tensor:
        if isinstance(model, (BoundTransformer, BoundTransformerRepaired)):
            return _transformer_structured_loss(model, batch)
        if getattr(model, "arch", None) == "categorical" and job.get("objective") == "logspace_loss":
            return categorical_loss(model, batch, "logspace_loss")
        return _answer_loss(model, batch)

    t0 = time.perf_counter()
    last_loss = None
    for update in range(start, epochs):
        if arm == "transformer_repaired":
            warm = max(1, int(epochs * 0.08))
            frac = (update + 1) / max(1, epochs)
            factor = min(1.0, (update + 1) / warm) * 0.5 * (1.0 + math.cos(math.pi * frac))
            for grp, blr in zip(opt.param_groups, base_lrs):
                grp["lr"] = blr * factor
        if arm == "expanded_gradual" and update >= epochs // 4 and frozen_hooks:
            for h in frozen_hooks:
                h.remove()
            frozen_hooks.clear()

        pool = _episode_batch(seed + 100_003 * (update + 1), max(2, families // 8), "train", data="fresh")
        rng = random.Random(seed * 1_000_003 + update)
        batch = _sample_exposure(pool, rng, "fresh", min(batch_size, len(pool)))
        rows_seen += len(batch)

        opt.zero_grad(set_to_none=True)
        step_t0 = time.perf_counter()
        model.train()
        with amp_autocast_context(dev, use_amp=use_amp):
            loss = compute_loss(batch)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite S1 loss")
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        train_seconds += time.perf_counter() - step_t0
        last_loss = float(loss.detach())

        if (update + 1) % max(1, epochs // 8) == 0 or update + 1 == epochs:
            tmp = ckpt_path.with_suffix(".pt.tmp")
            torch.save(
                {
                    "job_id": job["id"],
                    "config_hash": _config_hash(job),
                    "update": update + 1,
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if dev.type == "cuda" else None,
                    "rows_seen": rows_seen,
                    "train_seconds": train_seconds,
                    "arm": arm,
                    "width": width,
                    "size": size,
                    "seed": seed,
                },
                tmp,
            )
            tmp.replace(ckpt_path)

    model.eval()
    pred_rows, dev_metrics = _score(model, eval_episodes, mode="y9_scaling", arm=arm, seed=seed, split="dev")

    ablation_metrics = None
    if hasattr(model, "ablate_mechanism"):
        with model.ablate_mechanism():
            _, ablation_metrics = _score(model, eval_episodes[: min(32, len(eval_episodes))], mode="y9_ablation", arm=arm, seed=seed, split="dev")

    pred_path = output / f"{job['id']}.predictions.jsonl"
    with pred_path.open("w", encoding="utf-8") as f:
        for row in pred_rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")

    return {
        "id": job["id"],
        "status": "COMPLETED",
        "stage": job["stage"],
        "arm": arm,
        "seed": seed,
        "width": width,
        "size": size,
        "lr": lr,
        "parameters": sum(p.numel() for p in model.parameters()),
        "updates_completed": epochs,
        "rows_seen": rows_seen,
        "donor_rows_seen": donor_exposure,
        "total_rows_seen": rows_seen + donor_exposure,
        "loss": last_loss,
        "dev_metrics": dev_metrics,
        "ablation_metrics": ablation_metrics,
        "elapsed_seconds": time.perf_counter() - t0,
        "train_seconds": train_seconds,
        "checkpoint": str(ckpt_path),
        "predictions": str(pred_path),
    }
