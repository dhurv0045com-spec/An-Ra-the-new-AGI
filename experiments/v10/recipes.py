"""Immutable, versioned recipes for ELENDIL V10 · Briareus V4."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from experiments.v10 import V10_PROTOCOL_ID

CODE_VERIFIED_OPTIMIZERS = ("adamw",)


@dataclass(frozen=True)
class BriareusV4Recipe:
    recipe_id: str
    arch: str  # "briareus_v4" or "transformer_baseline"
    family: str  # R2, R3, R4_ABC, CODE, UNIFIED
    parent: str
    delta_from_parent: str
    memory_policy: str  # none, dsr_n09, csb_gsnp, csb_gsnp_v2
    memory_scope: str  # shared_core, all, op_bank, router
    replay_policy: str  # none, primitive, whole, mixed
    data_generator: str
    loss_weights: dict[str, float]
    optimizer: str = "adamw"
    default_updates_s9: int = 2048
    default_updates_s20: int = 6144
    default_updates_s50: int = 8192
    batch_size: int = 16
    lr: float = 3e-4
    bank_lr: float = 1.5e-2
    anchor_weight: float = 0.5
    monotonic_weight: float = 0.05
    num_values: int = 16
    is_control: bool = False
    is_unified: bool = False
    version: str = V10_PROTOCOL_ID
    extra: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if d["extra"] is None:
            d["extra"] = {}
        return d


def build_v10_recipes() -> dict[str, BriareusV4Recipe]:
    recipes: dict[str, BriareusV4Recipe] = {}

    def add(rec: BriareusV4Recipe) -> None:
        assert rec.recipe_id not in recipes, f"Duplicate V10 recipe {rec.recipe_id}"
        recipes[rec.recipe_id] = rec

    # --- Pillar 4: Unified Briareus V4 Monster ---
    add(BriareusV4Recipe(
        recipe_id="v10_briareus_v4_unified",
        arch="briareus_v4",
        family="UNIFIED",
        parent="vx95:r2_rel_post+r4_ab_csb_gsnp_primreplay+r3_center_learned",
        delta_from_parent=(
            "Single unified num_values=16 checkpoint combining RoPESpanParser, "
            "MultiHeadRelationalBlock(post), FactorizedBayesianBankV2 (unscaled bank LR), "
            "5-col R3-in-R2 composition, and SurgicalSubspaceProtectorV2 (shared_core + anchor)."
        ),
        memory_policy="csb_gsnp_v2",
        memory_scope="shared_core",
        replay_policy="primitive",
        data_generator="v10_unified_all_pillars",
        loss_weights={"ce": 1.0, "abstain": 0.6, "demo_ce": 0.5, "anchor": 0.5, "monotonic": 0.05},
        is_unified=True,
        extra={"rel_mode": "post", "use_demo_bank": True, "use_rope_parser": True},
    ))

    # --- Pillar 3: Raw-Token Extrapolation & Variable Binding ---
    add(BriareusV4Recipe(
        recipe_id="v10_r2_rel_post",
        arch="briareus_v4",
        family="R2",
        parent="vx95:r2_rel_post",
        delta_from_parent="Adds RoPESpanParser monotonic cursor + MultiHeadRelationalBlock(post) with latent slot fallback + 50% raw-token curriculum up to L16.",
        memory_policy="none",
        memory_scope="shared_core",
        replay_policy="none",
        data_generator="v10_r2_binding+raw_tokens",
        loss_weights={"ce": 1.0, "abstain": 0.2, "demo_ce": 0.0, "anchor": 0.0, "monotonic": 0.05},
        extra={"rel_mode": "post", "use_demo_bank": False, "use_rope_parser": True},
    ))
    add(BriareusV4Recipe(
        recipe_id="v10_r2_rel_permuted",
        arch="briareus_v4",
        family="R2",
        parent="v10_r2_rel_post",
        delta_from_parent="Edge-permuted relational falsifier control.",
        memory_policy="none",
        memory_scope="shared_core",
        replay_policy="none",
        data_generator="v10_r2_binding+raw_tokens",
        loss_weights={"ce": 1.0, "abstain": 0.2, "demo_ce": 0.0, "anchor": 0.0, "monotonic": 0.05},
        is_control=True,
        extra={"rel_mode": "permuted", "use_demo_bank": False, "use_rope_parser": True},
    ))

    # --- Pillar 2: Unfrozen Rule Induction + R3-in-R2 Composition ---
    add(BriareusV4Recipe(
        recipe_id="v10_r3_bayes_v2",
        arch="briareus_v4",
        family="R3",
        parent="vx95:r3_center_learned",
        delta_from_parent="FactorizedBayesianBankV2 (FP32 low-rank+residual tables, unscaled bank_lr=1.5e-2) + multi-period cyclic Fourier + R3-in-R2 composition.",
        memory_policy="none",
        memory_scope="shared_core",
        replay_policy="none",
        data_generator="v10_r3_mod11+r3_in_r2",
        loss_weights={"ce": 1.0, "abstain": 0.7, "demo_ce": 0.5, "anchor": 0.0, "monotonic": 0.0},
        batch_size=32,
        lr=1.0e-3,
        bank_lr=1.5e-3,
        extra={"rel_mode": "post", "use_demo_bank": True, "demo_ablation": "clean"},
    ))
    add(BriareusV4Recipe(
        recipe_id="v10_r3_bayes_v2_unpaired",
        arch="briareus_v4",
        family="R3",
        parent="v10_r3_bayes_v2",
        delta_from_parent="Unpaired demo ablation falsifier.",
        memory_policy="none",
        memory_scope="shared_core",
        replay_policy="none",
        data_generator="v10_r3_mod11+r3_in_r2",
        loss_weights={"ce": 1.0, "abstain": 0.7, "demo_ce": 0.0, "anchor": 0.0, "monotonic": 0.0},
        batch_size=32,
        lr=1.0e-3,
        bank_lr=1.5e-3,
        is_control=True,
        extra={"rel_mode": "post", "use_demo_bank": True, "demo_ablation": "unpaired"},
    ))

    # --- Pillar 1: Surgical Continual Memory (A -> B -> C) ---
    for rid, mem, rep, anc, is_ctrl, delta in [
        (
            "v10_r4_abc_csb_v2_primreplay", "csb_gsnp_v2", "primitive", 0.5, False,
            "Surgical CSB-GSNP v2 (shared_core, rank 48, strength 0.95) + incremental A/B SVD + subspace anchor + masked primitive replay.",
        ),
        (
            "v10_r4_abc_csb_v2_noreplay", "csb_gsnp_v2", "none", 0.5, False,
            "Surgical CSB-GSNP v2 zero-replay stress test on A -> B -> C.",
        ),
        (
            "v10_r4_abc_none_primreplay", "none", "primitive", 0.0, True,
            "Plain masked primitive replay control on A -> B -> C.",
        ),
        (
            "v10_r4_abc_none_noreplay", "none", "none", 0.0, True,
            "No-protection catastrophic forgetting control on A -> B -> C.",
        ),
    ]:
        add(BriareusV4Recipe(
            recipe_id=rid,
            arch="briareus_v4",
            family="R4_ABC",
            parent="vx95:r4_ab_csb_gsnp_primreplay",
            delta_from_parent=delta,
            memory_policy=mem,
            memory_scope="shared_core",
            replay_policy=rep,
            data_generator="v10_r4_abc_continual",
            loss_weights={"ce": 1.0, "abstain": 0.0, "demo_ce": 0.0, "anchor": anc, "monotonic": 0.0},
            anchor_weight=anc,
            is_control=is_ctrl,
            extra={"rel_mode": "post", "use_demo_bank": False, "use_rope_parser": False},
        ))

    # --- Pillar 5: Mini-Python Code-Trace Execution Bridge ---
    add(BriareusV4Recipe(
        recipe_id="v10_code_trace_briareus",
        arch="briareus_v4",
        family="CODE",
        parent="v10_r2_rel_post",
        delta_from_parent="Briareus V4 with RoPESpanParser + conditional branch gate on UTF-8 mini-Python traces with `# note:` distractors.",
        memory_policy="none",
        memory_scope="shared_core",
        replay_policy="none",
        data_generator="v10_code_trace_mini_python",
        loss_weights={"ce": 1.0, "abstain": 0.0, "demo_ce": 0.0, "anchor": 0.0, "monotonic": 0.05},
        extra={"rel_mode": "post", "use_demo_bank": False, "use_rope_parser": True},
    ))

    # --- Parameter-Matched Standard RoPE SwiGLU Transformer Baselines ---
    for rid, fam, dgen, is_uni, delta in [
        (
            "v10_transformer_r2", "R2", "v10_r2_binding+raw_tokens", False,
            "Parameter-matched Pre-Norm RoPE SwiGLU Transformer baseline on R2 + Raw-Token Ladder.",
        ),
        (
            "v10_transformer_code_trace", "CODE", "v10_code_trace_mini_python", False,
            "Parameter-matched Pre-Norm RoPE SwiGLU Transformer baseline on mini-Python code traces.",
        ),
        (
            "v10_transformer_unified", "UNIFIED", "v10_unified_all_pillars", True,
            "Parameter-matched Pre-Norm RoPE SwiGLU Transformer baseline on unified multi-capability stream.",
        ),
    ]:
        add(BriareusV4Recipe(
            recipe_id=rid,
            arch="transformer_baseline",
            family=fam,
            parent="standard_rope_swiglu_transformer",
            delta_from_parent=delta,
            memory_policy="none",
            memory_scope="shared_core",
            replay_policy="none",
            data_generator=dgen,
            loss_weights={"ce": 1.0, "abstain": 0.6 if is_uni else 0.0, "demo_ce": 0.0, "anchor": 0.0, "monotonic": 0.0},
            is_control=True,
            is_unified=is_uni,
            extra={"n_layers": 4, "n_heads": 4},
        ))

    return recipes


V10_RECIPES = build_v10_recipes()

__all__ = ["BriareusV4Recipe", "CODE_VERIFIED_OPTIMIZERS", "V10_RECIPES", "build_v10_recipes"]
