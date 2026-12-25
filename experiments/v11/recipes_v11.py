"""Immutable, versioned recipes for ELENDIL V11 · Briareus V5."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from experiments.v11 import V11_PROTOCOL_ID


@dataclass(frozen=True)
class BriareusV5Recipe:
    recipe_id: str
    arch: str  # "briareus_v5" or "transformer_baseline"
    family: str  # R2_RAW, CODE, R3, R4_ABC, UNIFIED
    parent: str
    delta_from_parent: str
    memory_policy: str  # none, csb_gsnp_v3
    memory_scope: str  # shared_core
    replay_policy: str  # none, primitive
    loss_weights: dict[str, float]
    optimizer: str = "adamw"
    default_updates_s20: int = 6144
    default_updates_s50: int = 8192
    batch_size: int = 16
    lr: float = 3e-4
    bank_lr: float = 1.5e-2
    bank_weight_decay: float = 0.005
    anchor_weight: float = 1.0
    monotonic_weight: float = 0.05
    num_values: int = 16
    is_control: bool = False
    is_unified: bool = False
    version: str = V11_PROTOCOL_ID
    extra: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if d["extra"] is None:
            d["extra"] = {}
        return d


def build_v11_recipes() -> dict[str, BriareusV5Recipe]:
    recipes: dict[str, BriareusV5Recipe] = {}

    def add(rec: BriareusV5Recipe) -> None:
        assert rec.recipe_id not in recipes, f"Duplicate V11 recipe {rec.recipe_id}"
        recipes[rec.recipe_id] = rec

    # --- Unified Briareus V5 Monster ---
    add(BriareusV5Recipe(
        recipe_id="v11_briareus_v5_unified",
        arch="briareus_v5",
        family="UNIFIED",
        parent="v10:v10_briareus_v4_unified",
        delta_from_parent=(
            "Integrates all 3 V11 Round 2 upgrades: (1) RoPESpanParserV5 + Shared-Symbol Bridge "
            "(exact NOOP_OP=0 non_pad_pos invariance + dedicated raw address routers + soft symbol "
            "bridge into shared prog_op_emb/prog_const_emb + training-only step-parse supervision), "
            "(2) LearnedHypothesisBayesSynthesizer (differentiable Bayesian [H, M, M] library with "
            "exact unique-evidence deduplication + EM slot-discovery M-step, ZERO demo_ce copy), "
            "(3) SurgicalSubspaceProtectorV3 (width-scaled rank + always-on projection across all steps)."
        ),
        memory_policy="csb_gsnp_v3",
        memory_scope="shared_core",
        replay_policy="primitive",
        loss_weights={"ce": 1.0, "abstain": 0.6, "unseen_rows": 1.0, "aux_parse": 0.5, "anchor": 1.0, "monotonic": 0.05},
        is_unified=True,
        extra={"rel_mode": "post", "use_demo_bank": True, "use_rope_parser": True},
    ))

    # --- Upgrade 1: Raw-Token Wall Specialist ---
    add(BriareusV5Recipe(
        recipe_id="v11_r2_raw_parser",
        arch="briareus_v5",
        family="R2_RAW",
        parent="v10:v10_r2_rel_post",
        delta_from_parent="RoPESpanParserV5 + Shared-Symbol Bridge + training-only step-parse supervision on raw_tokens.",
        memory_policy="none",
        memory_scope="shared_core",
        replay_policy="none",
        loss_weights={"ce": 1.0, "abstain": 0.0, "unseen_rows": 0.0, "aux_parse": 0.6, "anchor": 0.0, "monotonic": 0.05},
        anchor_weight=0.0,
        extra={"rel_mode": "post", "use_demo_bank": False, "use_rope_parser": True},
    ))

    # --- Upgrade 1: Mini-Python Branching Wall Specialist ---
    add(BriareusV5Recipe(
        recipe_id="v11_code_trace_briareus",
        arch="briareus_v5",
        family="CODE",
        parent="v10:v10_code_trace_briareus",
        delta_from_parent="RoPESpanParserV5 + Shared-Symbol Bridge + training-only step-parse & cond_gate/cond_src supervision on UTF-8 mini-Python traces.",
        memory_policy="none",
        memory_scope="shared_core",
        replay_policy="none",
        loss_weights={"ce": 1.0, "abstain": 0.0, "unseen_rows": 0.0, "aux_parse": 0.6, "anchor": 0.0, "monotonic": 0.05},
        anchor_weight=0.0,
        extra={"rel_mode": "post", "use_demo_bank": False, "use_rope_parser": True},
    ))

    # --- Upgrade 2: Unseen GF(11) Rule Induction Specialist + Falsifier ---
    add(BriareusV5Recipe(
        recipe_id="v11_r3_inducer",
        arch="briareus_v5",
        family="R3",
        parent="v10:v10_r3_bayes_v2",
        delta_from_parent="LearnedHypothesisBayesSynthesizer (differentiable Bayesian [H, M, M] library + unique-evidence dedup + EM slot discovery + all-8-unseen-row CE, ZERO demo_ce).",
        memory_policy="none",
        memory_scope="shared_core",
        replay_policy="none",
        loss_weights={"ce": 1.0, "abstain": 0.7, "unseen_rows": 1.2, "aux_parse": 0.0, "anchor": 0.0, "monotonic": 0.0},
        batch_size=64,
        lr=1e-3,
        bank_lr=1.5e-2,
        bank_weight_decay=0.005,
        anchor_weight=0.0,
        extra={"rel_mode": "post", "use_demo_bank": True, "demo_ablation": "clean"},
    ))
    add(BriareusV5Recipe(
        recipe_id="v11_r3_inducer_unpaired",
        arch="briareus_v5",
        family="R3",
        parent="v11_r3_inducer",
        delta_from_parent="Unpaired demo ablation falsifier.",
        memory_policy="none",
        memory_scope="shared_core",
        replay_policy="none",
        loss_weights={"ce": 1.0, "abstain": 0.7, "unseen_rows": 0.0, "aux_parse": 0.0, "anchor": 0.0, "monotonic": 0.0},
        batch_size=64,
        lr=1e-3,
        bank_lr=1.5e-2,
        bank_weight_decay=0.005,
        anchor_weight=0.0,
        is_control=True,
        extra={"rel_mode": "post", "use_demo_bank": True, "demo_ablation": "unpaired"},
    ))

    # --- Upgrade 3: Width-Scaled CSB-GSNP v3 Continual Memory ---
    add(BriareusV5Recipe(
        recipe_id="v11_r4_abc_csb_v3_primreplay",
        arch="briareus_v5",
        family="R4_ABC",
        parent="v10:v10_r4_abc_csb_v2_primreplay",
        delta_from_parent="Width-proportional max_rank=max(48, min(128, w//10)) + anchor_weight=1.0 + masked primitive replay.",
        memory_policy="csb_gsnp_v3",
        memory_scope="shared_core",
        replay_policy="primitive",
        loss_weights={"ce": 1.0, "abstain": 0.0, "unseen_rows": 0.0, "aux_parse": 0.0, "anchor": 1.0, "monotonic": 0.0},
        anchor_weight=1.0,
        extra={"rel_mode": "post", "use_demo_bank": False, "use_rope_parser": False},
    ))
    add(BriareusV5Recipe(
        recipe_id="v11_r4_abc_none_primreplay",
        arch="briareus_v5",
        family="R4_ABC",
        parent="v11_r4_abc_csb_v3_primreplay",
        delta_from_parent="Plain masked primitive replay control.",
        memory_policy="none",
        memory_scope="shared_core",
        replay_policy="primitive",
        loss_weights={"ce": 1.0, "abstain": 0.0, "unseen_rows": 0.0, "aux_parse": 0.0, "anchor": 0.0, "monotonic": 0.0},
        anchor_weight=0.0,
        is_control=True,
        extra={"rel_mode": "post", "use_demo_bank": False, "use_rope_parser": False},
    ))

    # --- Fair Parameter-Matched Standard Transformer Rival ---
    add(BriareusV5Recipe(
        recipe_id="v11_transformer_unified",
        arch="transformer_baseline",
        family="UNIFIED",
        parent="v10:v10_transformer_unified",
        delta_from_parent="Parameter-matched Pre-Norm RoPE SwiGLU Transformer rival.",
        memory_policy="none",
        memory_scope="shared_core",
        replay_policy="none",
        loss_weights={"ce": 1.0, "abstain": 0.6, "unseen_rows": 0.0, "aux_parse": 0.0, "anchor": 0.0, "monotonic": 0.0},
        anchor_weight=0.0,
        is_control=True,
        is_unified=True,
        extra={"n_layers": 4, "n_heads": 4},
    ))

    return recipes


V11_RECIPES = build_v11_recipes()

__all__ = ["BriareusV5Recipe", "V11_RECIPES", "build_v11_recipes"]
