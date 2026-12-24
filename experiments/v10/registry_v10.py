"""ELENDIL V10 · Briareus V4 compressed 2-wave campaign registry (fits Kaggle 12h cap!).

  1. `v10_s20_full_suite` (S20 · 20M, 13 recipes x 3 seeds = 39 fits):
     ALL 5 pillars, all falsifiers, Unified Briareus V4, Mini-Python bridge, and all 3 matched
     Transformer baselines — with full Gauntlet V9.5 + Gauntlet V10 anti-shortcut stress suite.
  2. `v10_s50_sealed_confirm` (S50 · 50M, 5 recipes x 3 seeds = 15 fits):
     Open-scale confirmation on BOTH `public_test` AND independent `sealed_confirm` (`seed+77777`).
"""

from __future__ import annotations

from typing import Any

from experiments.v10 import V10_PROTOCOL_ID
from experiments.v10.recipes import V10_RECIPES

V10_WAVES = (
    "v10_s20_full_suite",
    "v10_s50_sealed_confirm",
)

V10_WAVE_SEEDS: dict[str, tuple[int, ...]] = {
    "v10_s20_full_suite": (701, 727, 751),
    "v10_s50_sealed_confirm": (701, 727, 751),
}

V10_WAVE_SCALE: dict[str, str] = {
    "v10_s20_full_suite": "S20",
    "v10_s50_sealed_confirm": "S50",
}

V10_WAVE_RECIPES: dict[str, tuple[str, ...]] = {
    "v10_s20_full_suite": (
        # Pillar 4: Unified showdown
        "v10_briareus_v4_unified",
        "v10_transformer_unified",
        # Pillar 1: Surgical A->B->C continual memory
        "v10_r4_abc_csb_v2_primreplay",
        "v10_r4_abc_csb_v2_noreplay",
        "v10_r4_abc_none_primreplay",
        "v10_r4_abc_none_noreplay",
        # Pillar 2: Rule induction + R3-in-R2 composition
        "v10_r3_bayes_v2",
        "v10_r3_bayes_v2_unpaired",
        # Pillar 3: Raw-token extrapolation & binding
        "v10_r2_rel_post",
        "v10_r2_rel_permuted",
        "v10_transformer_r2",
        # Pillar 5: Mini-Python code-trace bridge
        "v10_code_trace_briareus",
        "v10_transformer_code_trace",
    ),
    "v10_s50_sealed_confirm": (
        "v10_briareus_v4_unified",
        "v10_transformer_unified",
        "v10_r2_rel_post",
        "v10_r4_abc_csb_v2_primreplay",
        "v10_code_trace_briareus",
    ),
}


def build_v10_wave_jobs(wave: str, *, tiny: bool = False) -> dict[str, dict[str, Any]]:
    if wave not in V10_WAVES:
        raise ValueError(f"Unknown V10 wave: {wave!r}; expected one of {V10_WAVES}")
    seeds = V10_WAVE_SEEDS[wave][:1] if tiny else V10_WAVE_SEEDS[wave]
    scale = "tiny" if tiny else V10_WAVE_SCALE[wave]
    jobs: dict[str, dict[str, Any]] = {}
    for rid in V10_WAVE_RECIPES[wave]:
        rec = V10_RECIPES[rid]
        for seed in seeds:
            job_id = f"{wave}-{rid}-{seed}"
            base_steps = {
                "tiny": 4,
                "S9": rec.default_updates_s9,
                "S20": rec.default_updates_s20,
                "S50": rec.default_updates_s50,
            }[scale]
            jobs[job_id] = {
                "id": job_id,
                "protocol_id": V10_PROTOCOL_ID,
                "wave": wave,
                "recipe_id": rid,
                "arch": rec.arch,
                "family": rec.family,
                "seed": seed,
                "scale": scale,
                "updates": base_steps,
                "batch": 2 if tiny else rec.batch_size,
                "lr": rec.lr,
                "bank_lr": rec.bank_lr,
                "num_values": rec.num_values,
                "optimizer": rec.optimizer,
                "memory_policy": rec.memory_policy,
                "memory_scope": rec.memory_scope,
                "replay_policy": rec.replay_policy,
                "is_control": rec.is_control,
                "is_unified": rec.is_unified,
                "tiny": tiny,
                "estimated_minutes_t4": 0.2 if tiny else (16.0 if scale == "S20" else 30.0),
            }
    return jobs


def build_v10_full_registry(*, tiny: bool = False) -> dict[str, Any]:
    waves = {w: build_v10_wave_jobs(w, tiny=tiny) for w in V10_WAVES}
    counts = {w: len(j) for w, j in waves.items()}
    return {
        "schema": "elendil-v10-registry-v2",
        "protocol_id": V10_PROTOCOL_ID,
        "counts_by_wave": counts,
        "total_jobs": sum(counts.values()),
        "waves": waves,
    }


__all__ = [
    "V10_WAVES",
    "V10_WAVE_RECIPES",
    "V10_WAVE_SCALE",
    "V10_WAVE_SEEDS",
    "build_v10_full_registry",
    "build_v10_wave_jobs",
]
