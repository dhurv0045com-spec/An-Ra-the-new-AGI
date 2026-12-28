"""Wave 1 Local Factorial (`{intact_block_masked, legacy_unmasked} x {direct, trace} x {fresh, repeated}`
+ separate `mixed` cell = 9 cells) + Overfit-Tiny-Clean vs Fail-Randomized-Targets Sanity Check."""

from __future__ import annotations

import json
from pathlib import Path
import random
import time
from typing import Any

import torch
from torch.nn import functional as F

from .benchmarks_and_language import build_clean_episodes, raw_bytes_sha256
from .model_v3 import AstraCornerstoneV3, AstraCornerstoneV3Config, astra_v3_loss
from .utf8_packing import build_intact_shard, eval_4way_contract


def _train_cell(
    *,
    packing_mode: str,
    fmt: str,
    data_regime: str,
    steps: int,
    batch_size: int,
    dev: torch.device,
    seed: int = 16501,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    rng = random.Random(seed)
    n_pool = 16 if data_regime == "repeated" else 160
    train_eps = build_clean_episodes("A", n_episodes=n_pool, seed=seed)
    train_hashes = {raw_bytes_sha256(e.prompt) for e in train_eps}
    eval_eps = build_clean_episodes("A", n_episodes=16, seed=seed + 9001, exclude_raw_hashes=train_hashes)

    shard = build_intact_shard(
        train_eps, stage="A", fmt=fmt, packing_mode=packing_mode,
        data_regime="static" if data_regime == "repeated" else "fresh_worlds",
        n_rows=32 if data_regime == "repeated" else 96, seq_len=160, seed=seed,
    )
    torch.manual_seed(seed)
    m = AstraCornerstoneV3(AstraCornerstoneV3Config.compact(d_model=64, n_heads=4, n_kv_heads=4, d_kv=8, n_experts=4, d_ff=96, d_ff_block=128, conv_groups=8, d_belief=32, max_thought_steps=2, max_seq=256)).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=8e-4)
    t0 = time.perf_counter()
    losses = []
    real_toks = 0
    m.train()
    for st in range(1, steps + 1):
        inp, tgt, wt, am, doc_ids, _ = shard.sample_batch(rng, batch_size, dev)
        real_toks += int((inp != 256).sum().item())
        opt.zero_grad(set_to_none=True)
        dmask = doc_ids if packing_mode == "intact_block_masked" else None
        meta = m.forward_with_meta(inp, doc_ids=dmask)
        loss, _ = astra_v3_loss(meta, tgt, wt, answer_mask=am)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if st == 1 or st == steps:
            losses.append(round(float(loss.detach().item()), 4))
    elapsed = time.perf_counter() - t0
    ev = eval_4way_contract(m, eval_eps, dev, max_new_direct=8, max_new_trace=32)
    return {
        "cell": f"{packing_mode}__{fmt}__{data_regime}",
        "packing_mode": packing_mode,
        "fmt": fmt,
        "data_regime": data_regime,
        "fragmentation_rate": round(shard.fragmentation_rate, 5),
        "unique_worlds": shard.unique_worlds,
        "real_tokens": real_toks,
        "steps": steps,
        "loss_start_end": losses,
        "elapsed_s": round(elapsed, 2),
        "eval_4way": ev,
    }


def _overfit_vs_random_sanity(dev: torch.device, seed: int = 16599) -> dict[str, Any]:
    """Verify a tiny model can overfit clean targets while failing randomized targets on unseen."""
    rng = random.Random(seed)
    clean_eps = build_clean_episodes("A", n_episodes=6, seed=seed)
    unseen_eps = build_clean_episodes("A", n_episodes=8, seed=seed + 500, exclude_raw_hashes={raw_bytes_sha256(e.prompt) for e in clean_eps})
    # Randomize answers on unseen evaluation
    rand_unseen = [type(e)(e.world_id, e.rule_id, e.prompt, e.trace, str((int(e.answer) + 3) % 7) if e.answer.isdigit() else "5", e.domain_mod, e.split, e.is_abstain, e.n_interventions) for e in unseen_eps]
    sh = build_intact_shard(clean_eps, stage="A", fmt="direct", packing_mode="intact_block_masked", n_rows=8, seq_len=96, seed=seed)
    torch.manual_seed(seed)
    m = AstraCornerstoneV3(AstraCornerstoneV3Config.compact(d_model=64, n_heads=4, n_kv_heads=4, d_kv=8, n_experts=4, d_ff=96, d_ff_block=128, conv_groups=8, d_belief=32, max_thought_steps=2, max_seq=192)).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
    m.train()
    l0 = l_end = 0.0
    for st in range(1, 61):
        inp, tgt, wt, am, doc_ids, _ = sh.sample_batch(rng, 4, dev)
        opt.zero_grad(set_to_none=True)
        loss, _ = astra_v3_loss(m.forward_with_meta(inp, doc_ids=doc_ids), tgt, wt, answer_mask=am)
        loss.backward(); opt.step()
        if st == 1:
            l0 = float(loss.detach().item())
        l_end = float(loss.detach().item())
    ev_clean = eval_4way_contract(m, clean_eps, dev, max_new_direct=6, max_new_trace=24)
    ev_rand = eval_4way_contract(m, rand_unseen, dev, max_new_direct=6, max_new_trace=24)
    return {
        "loss_start": round(l0, 4),
        "loss_end": round(l_end, 4),
        "clean_loss_dropped": l_end < l0 * 0.5,
        "clean_direct_acc": ev_clean["direct_bare"]["exact_acc"],
        "rand_unseen_direct_acc": ev_rand["direct_bare"]["exact_acc"],
    }


def run_wave1_factorial(*, steps: int = 32, batch_size: int = 4, out_path: str | Path | None = None) -> dict[str, Any]:
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cells = []
    for pack in ("intact_block_masked", "legacy_unmasked"):
        for fmt in ("direct", "trace"):
            for reg in ("fresh", "repeated"):
                cells.append(_train_cell(packing_mode=pack, fmt=fmt, data_regime=reg, steps=steps, batch_size=batch_size, dev=dev))
    # 9th cell: explicitly tagged mixed format
    cells.append(_train_cell(packing_mode="intact_block_masked", fmt="mixed", data_regime="fresh", steps=steps, batch_size=batch_size, dev=dev))
    sanity = _overfit_vs_random_sanity(dev)
    res = {
        "schema": "astra-v3-wave1-9cell-factorial",
        "device": str(dev),
        "steps_per_cell": steps,
        "batch_size": batch_size,
        "sanity_overfit_vs_random": sanity,
        "cells": cells,
    }
    if out_path is not None:
        p = Path(out_path); p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


if __name__ == "__main__":
    print(json.dumps(run_wave1_factorial(steps=24, batch_size=4), indent=2))
