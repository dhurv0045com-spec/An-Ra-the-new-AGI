"""Immutable, versioned Briareus recipes (`ELENDIL-VX9.5-BRIAREUS-v1`).

Every arrangement records initialization, representation, state update, routing, supervision,
loss weights, code-verified optimizer, schedule, replay/memory budget, data generator,
gradient reach map, and exact delta from parent.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from experiments.vx95 import VX95_PROTOCOL_ID

CODE_VERIFIED_OPTIMIZERS = ("adamw", "muon_v3")


@dataclass(frozen=True)
class BriareusRecipe:
    recipe_id: str
    family: str  # R0, R1, R2, R3, R4, R5, DG, BYTE, DONOR
    parent: str
    delta_from_parent: str
    representation: str
    state_update: str
    routing: str
    supervision: str
    loss_weights: dict[str, float]
    optimizer: str  # Strictly code-verified: adamw or muon_v3
    memory_policy: str  # none, dsr_n09, csb_gsnp, dg_ema
    replay_policy: str  # none, primitive, whole, mixed
    data_generator: str
    supplied_info: str
    learned_info: str
    gradient_reach: str
    default_updates_s9: int = 2048
    default_updates_s20: int = 6144
    default_updates_s50: int = 8192
    batch_size: int = 16
    lr: float = 3e-4
    is_control: bool = False
    is_invention: bool = False
    admissible_to_open_scale: bool = True
    version: str = VX95_PROTOCOL_ID
    status: str = "implemented_cpu_verified"
    defeater: str = ""
    extra: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if d["extra"] is None:
            d["extra"] = {}
        return d


def _r(
    recipe_id: str,
    family: str,
    parent: str,
    delta: str,
    *,
    representation: str = "P-Ref+ byte/slot embedding",
    state_update: str = "V9.4 shared 1-step register update",
    routing: str = "learned soft dst/src/op selector",
    supervision: str = "CE + final-state supervision",
    loss_weights: dict[str, float] | None = None,
    optimizer: str = "adamw",
    memory_policy: str = "none",
    replay_policy: str = "none",
    data_generator: str = "vx95_r2_binding",
    supplied_info: str = "raw tokens / initial register values",
    learned_info: str = "routing, transition dynamics, answer & abstention",
    gradient_reach: str = "end-to-end all trainable parameters",
    updates_s9: int = 2048,
    batch_size: int = 16,
    lr: float = 3e-4,
    is_control: bool = False,
    is_invention: bool = False,
    defeater: str = "",
    extra: dict[str, Any] | None = None,
) -> BriareusRecipe:
    if optimizer not in CODE_VERIFIED_OPTIMIZERS:
        raise ValueError(f"Unverified optimizer {optimizer!r}; allowed={CODE_VERIFIED_OPTIMIZERS}")
    return BriareusRecipe(
        recipe_id=recipe_id,
        family=family,
        parent=parent,
        delta_from_parent=delta,
        representation=representation,
        state_update=state_update,
        routing=routing,
        supervision=supervision,
        loss_weights=loss_weights or {"ce": 1.0, "final_state": 0.5, "abstain": 0.2},
        optimizer=optimizer,
        memory_policy=memory_policy,
        replay_policy=replay_policy,
        data_generator=data_generator,
        supplied_info=supplied_info,
        learned_info=learned_info,
        gradient_reach=gradient_reach,
        default_updates_s9=updates_s9,
        batch_size=batch_size,
        lr=lr,
        is_control=is_control,
        is_invention=is_invention,
        defeater=defeater,
        extra=extra,
    )


def build_vx95_recipes() -> dict[str, BriareusRecipe]:
    recipes: dict[str, BriareusRecipe] = {}

    def add(rec: BriareusRecipe) -> None:
        assert rec.recipe_id not in recipes, f"Duplicate recipe {rec.recipe_id}"
        recipes[rec.recipe_id] = rec

    # --- R0: Reference Anchors & Common-Contract Comparison ---
    for rid, parent, delta, is_ctrl in [
        ("r0_plain_core", "v5_model/core.py", "Plain core baseline on common contract", True),
        ("r0_pref_plus", "experiments/x7b", "Full P-Ref+ evidence/copy path (retained, not dropped)", False),
        ("r0_x9_triplet", "experiments/x9/models.py", "Full X9-Triplet wrapper on common contract", False),
        ("r0_r_ref", "C-REL+ (X6-X8)", "R-Ref slot baseline on common contract", False),
        ("r0_h_ref_plus", "H-Ref+ (X8)", "Hexcore reference wrapper on common contract", False),
        ("r0_byte_value", "V9.3 Byte Value", "Raw byte core + value supervision anchor", False),
        ("r0_v94_shared", "V9.4 operators.py", "V9.4 shared 1-step transition anchor", False),
        ("r0_adapter_noop", "r0_plain_core", "No-op adapter control (zero added delta)", True),
        ("r0_adapter_dense", "r0_plain_core", "Equal-capacity dense adapter control", True),
    ]:
        add(_r(
            rid, "R0", parent, delta,
            is_control=is_ctrl,
            defeater="Fails to match stronger specialized rival under identical CE, data, and exposure",
        ))

    # --- R1: Shared Execution ---
    add(_r("r1_shared", "R1", "r0_pref_plus+r0_v94_shared", "Evidence/copy -> learned routing -> shared 1-step register update",
           replay_policy="primitive", defeater="Loses to r1_terminal_ctrl or fails when routing must be learned"))
    add(_r("r1_terminal_ctrl", "R1", "r1_shared", "Matched terminal prediction head (no iterative 1-step register update)",
           state_update="single terminal MLP head", is_control=True,
           defeater="Beating r1_shared refutes value of iterative shared transition"))
    add(_r("r1_supplied_anchor", "R1", "r1_shared", "Diagnostic upper anchor with supplied dst/src/op addresses",
           routing="supplied parsed addresses", supplied_info="parsed dst/src/op (diagnostic anchor)", is_control=True,
           defeater="Large gap vs r1_shared isolates routing failure"))

    # --- R2: Relational Execution ---
    for rid, mode, delta, is_ctrl in [
        ("r2_rel_pre", "pre", "R-Ref directed messages BEFORE register routing", False),
        ("r2_rel_post", "post", "R-Ref directed messages ONLY AFTER state update", True),
        ("r2_rel_nomsg", "none", "Slots retained, zero messages sent", True),
        ("r2_rel_permuted", "permuted", "Permuted relation edges (capacity vs structure falsifier)", True),
        ("r2_rel_dense", "dense", "Parameter-matched dense layer replacing messages", True),
    ]:
        add(_r(
            rid, "R2", "r1_shared", delta,
            extra={"rel_mode": mode},
            is_control=is_ctrl,
            defeater="If r2_rel_permuted or r2_rel_dense matches r2_rel_pre, relational explanation is refuted",
        ))

    # --- R3: Rule Induction (Encoders x Routes + Novel mod-11 + Demo Ablations) ---
    for enc in ("direct", "raw_pair", "diff", "center", "hexcore"):
        for route in ("supplied", "learned"):
            add(_r(
                f"r3_{enc}_{route}", "R3", "r1_shared",
                f"Demo-inferred op bank ({enc}) with {route} routing",
                data_generator="vx95_r3_novel_mod11+mod7",
                batch_size=32,
                lr=1e-3,
                extra={"encoder": enc, "route": route, "demo_ablation": "clean"},
                defeater="Fails on novel non-affine mod-11 or survives scrambled/unpaired demos",
            ))
    for rid, extra_cfg, delta, is_ctrl in [
        ("r3_n07", {"encoder": "center", "route": "learned", "n07": True}, "N07 competence-weighted induction", False),
        ("r3_n07_sham", {"encoder": "center", "route": "learned", "n07": "sham"}, "Shuffled N07 sham control", True),
        ("r3_pointer", {"encoder": "center", "route": "learned", "pointer": True}, "Learned syntax pointer + demo_center (admitted to open scale)", False),
        ("r3_center_shuffled", {"encoder": "center", "route": "supplied", "demo_ablation": "shuffled"}, "Shuffled demos ablation", True),
        ("r3_center_unpaired", {"encoder": "center", "route": "supplied", "demo_ablation": "unpaired"}, "Unpaired (x,y) demos ablation", True),
        ("r3_center_reversed", {"encoder": "center", "route": "supplied", "demo_ablation": "reversed"}, "Reversed demo order invariance test", True),
        ("r3_center_renamed", {"encoder": "center", "route": "supplied", "demo_ablation": "renamed"}, "Disjoint symbol renaming invariance test", True),
    ]:
        add(_r(
            rid, "R3", "r3_center_learned", delta,
            data_generator="vx95_r3_novel_mod11+mod7",
            batch_size=32,
            lr=1e-3,
            is_control=is_ctrl,
            extra=extra_cfg,
            defeater="If shuffled/unpaired match clean, model ignored demonstrations",
        ))

    # --- R4: Protected Memory (A->B and B->A x {none, dsr_n09, csb_gsnp} x {none, primitive}) ---
    for order in ("ab", "ba"):
        for mem in ("none", "dsr_n09", "csb_gsnp"):
            for rep in ("noreplay", "primreplay"):
                replay_pol = "none" if rep == "noreplay" else "primitive"
                add(_r(
                    f"r4_{order}_{mem}_{rep}", "R4", "r1_shared",
                    f"Order {order.upper()}, memory={mem}, replay={replay_pol}",
                    memory_policy=mem,
                    replay_policy=replay_pol,
                    data_generator="vx95_r4_continual",
                    is_control=(mem == "none" and rep == "noreplay"),
                    extra={"order": order, "target_scope": "all"},
                    defeater="Old-task drop >2pp or decision regret >2c on any seed, or no competence to forget",
                ))
    # Target ablations (op_bank / router / shared_proj) & whole/mixed replay disambiguation
    for scope in ("op_bank", "router", "shared_proj"):
        add(_r(
            f"r4_ab_csb_gsnp_scope_{scope}", "R4", "r4_ab_csb_gsnp_noreplay",
            f"CSB-GSNP applied strictly to {scope}",
            memory_policy="csb_gsnp",
            replay_policy="none",
            data_generator="vx95_r4_continual",
            extra={"order": "ab", "target_scope": scope},
        ))
    for rep in ("whole", "mixed"):
        add(_r(
            f"r4_ab_none_{rep}replay", "R4", "r4_ab_none_primreplay",
            f"Replay disambiguation: {rep} replay vs primitive replay",
            memory_policy="none",
            replay_policy=rep,
            data_generator="vx95_r4_continual",
            is_control=True,
            extra={"order": "ab", "target_scope": "all"},
        ))

    # --- Open Invention: Briareus-DG (Disagreement-Gated Dual-Path Protection & Abstention) ---
    for rid, dg_mode, delta, is_ctrl in [
        ("dg_gated", "jsd_gated", "Inference-time JSD(p_local||p_shared) gates mixing, abstention & EMA plasticity (NO task ID)", False),
        ("dg_fixed_mix", "fixed_mix", "Static 0.5/0.5 mixing control", True),
        ("dg_conf_only", "conf_only", "Entropy/confidence-only gating control (no disagreement)", True),
        ("dg_shuffled", "shuffled", "Batch-shuffled JSD signal sham control", True),
        ("dg_dense_ctrl", "dense_ctrl", "Parameter-matched dense gate with no JSD formula", True),
    ]:
        add(_r(
            rid, "DG", "r1_shared", delta,
            memory_policy="dg_ema" if dg_mode == "jsd_gated" else "none",
            replay_policy="none",
            data_generator="vx95_r4_continual+r3_ambiguous",
            supplied_info="same view as R1/R4; ZERO task ID, ZERO gold label",
            is_control=is_ctrl,
            is_invention=(dg_mode == "jsd_gated"),
            extra={"dg_mode": dg_mode},
            defeater="If fixed_mix, conf_only, shuffled, or dense_ctrl matches dg_gated, invention is refuted",
        ))

    # --- R5: Integrated Briareus Candidate (Joint vs Staged, Single Ablations, Antagonistic Pairs, Specialist Router) ---
    for rid, cfg, delta, is_ctrl in [
        ("r5_integrated_joint", {"use_rel": True, "use_center": True, "use_mem": True, "use_dg": True, "training": "joint"},
         "Full Briareus integrated model (joint end-to-end training)", False),
        ("r5_integrated_staged", {"use_rel": True, "use_center": True, "use_mem": True, "use_dg": True, "training": "staged"},
         "Same integrated model, staged training at matched exposure", True),
        ("r5_no_rel", {"use_rel": False, "use_center": True, "use_mem": True, "use_dg": True, "training": "joint"},
         "Single ablation: remove R2 relational messages", True),
        ("r5_no_center", {"use_rel": True, "use_center": False, "use_mem": True, "use_dg": True, "training": "joint"},
         "Single ablation: remove R3 centered induction", True),
        ("r5_no_mem", {"use_rel": True, "use_center": True, "use_mem": False, "use_dg": True, "training": "joint"},
         "Single ablation: remove R4 protected memory", True),
        ("r5_no_dg", {"use_rel": True, "use_center": True, "use_mem": True, "use_dg": False, "training": "joint"},
         "Single ablation: remove Briareus-DG disagreement gate", True),
        # Antagonistic pair cells for exact interaction: score(AB) - score(A) - score(B) + score(neither)
        ("r5_pair_rel_only", {"use_rel": True, "use_center": True, "use_mem": False, "use_dg": False, "training": "joint"},
         "Interaction cell: rel=ON, mem/dg=OFF", True),
        ("r5_pair_mem_only", {"use_rel": False, "use_center": True, "use_mem": True, "use_dg": True, "training": "joint"},
         "Interaction cell: rel=OFF, mem/dg=ON", True),
        ("r5_pair_neither", {"use_rel": False, "use_center": True, "use_mem": False, "use_dg": False, "training": "joint"},
         "Interaction cell: rel=OFF, mem/dg=OFF", True),
        ("r5_specialist_router", {"use_rel": True, "use_center": True, "use_mem": True, "use_dg": False, "training": "joint", "specialist_router": True},
         "Learned non-oracle router over specialist pathways (full cost charged)", True),
    ]:
        add(_r(
            rid, "R5", "r1_shared+r2_rel_pre+r3_center_learned+r4_ab_csb_gsnp_primreplay+dg_gated",
            delta,
            memory_policy="csb_gsnp" if cfg.get("use_mem") else "none",
            replay_policy="primitive",
            data_generator="vx95_r2+r3+r4",
            is_control=is_ctrl,
            extra=cfg,
            defeater="Any single ablation matching full, or negative interaction term, or >2c regret",
        ))

    # --- Completed Byte 2x2 Factorial (adds missing plain_low!) ---
    for bid, delta, is_ctrl in [
        ("byte_plain_low", "MISSING CELL COMPLETED: plain CE + low LR (no balance, no 6x digits)", True),
        ("byte_balance_low", "Balanced residues + low LR", False),
        ("byte_digits_low", "6x digit weighting + low LR", False),
        ("byte_combo_low", "Balanced + 6x digits + low LR", False),
        ("byte_combo_base", "Balanced + 6x digits + base LR", True),
    ]:
        add(_r(
            bid, "BYTE", "V9.3 Byte Value", delta,
            representation="packed UTF-8 core + Byte Value head",
            state_update="autoregressive transformer (no register scaffold)",
            routing="none",
            supervision="byte CE + value MSE",
            data_generator="v95_byte_mod13",
            updates_s9=8192,
            batch_size=4,
            lr=1e-4 if bid.endswith("_low") else 3e-4,
            is_control=is_ctrl,
        ))

    # --- Donor Curation-vs-Order & Equal-Updates/Equal-Time Optimizer Controls ---
    for cid, opt, delta, is_ctrl in [
        ("donor_pool_curated_adamw", "adamw", "Curated selection order, AdamW (matched candidate pool)", False),
        ("donor_pool_permuted_adamw", "adamw", "Exact selected multiset permuted, AdamW (order vs curation)", True),
        ("donor_pool_fresh_adamw", "adamw", "Independent broad_fresh pool, AdamW", True),
        ("donor_pool_curated_muon_v3", "muon_v3", "Curated pool, code-verified HexCoreMuonV3 (track updates & wall-time)", False),
        ("donor_pool_permuted_muon_v3", "muon_v3", "Permuted multiset, HexCoreMuonV3", True),
    ]:
        add(_r(
            cid, "DONOR", "V9.5 donors.py", delta,
            optimizer=opt,
            data_generator="x9_curator_pool_vs_fresh",
            updates_s9=384,
            batch_size=8,
            is_control=is_ctrl,
        ))

    return recipes


VX95_RECIPES = build_vx95_recipes()

__all__ = ["BriareusRecipe", "CODE_VERIFIED_OPTIMIZERS", "VX95_RECIPES", "build_vx95_recipes"]
