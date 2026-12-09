"""Shared X9 registry, Palantiri Level-8 corrective rules, and ScientificObligationLedger setup."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

from anra_v5.palantiri import SessionJob
from anra_v5.planthir.gauntlet_bridge import PreregisteredCorrectiveRule
from anra_v5.planthir.obligations import (
    ObligationKind,
    ObligationStatus,
    ScientificObligation,
    ScientificObligationLedger,
)

X9A_SEEDS: tuple[int, ...] = (7, 19)
X9B_SEEDS: tuple[int, ...] = (7, 19, 41)
X9_EFFECTIVE_BATCH: int = 16


@dataclass(frozen=True)
class X9JobSpec:
    job_id: str
    partition: str  # "X9A" or "X9B"
    stage: str
    arm_id: str
    architecture: str
    scale: str  # "S9", "S20", "S50"
    objective: str
    optimizer: str  # "adamw" or "muon_v3"
    recipe: str
    seed: int
    updates: int = 384
    microbatch: int = 8
    grad_accum: int = 2
    effective_batch: int = X9_EFFECTIVE_BATCH
    continual_mode: str = ""
    dynamic_gauntlet_routed: bool = False
    depends_on: tuple[str, ...] = ()
    hypothesis: str = ""

    def __post_init__(self) -> None:
        if int(self.microbatch) * int(self.grad_accum) != int(self.effective_batch):
            raise ValueError(
                f"{self.job_id}: microbatch({self.microbatch}) * grad_accum({self.grad_accum}) "
                f"!= effective_batch({self.effective_batch})"
            )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["depends_on"] = list(self.depends_on)
        d["profile_group"] = self.scale
        return d

    def to_session_job(self, *, source_commit: str | None = None) -> SessionJob:
        extra: dict[str, Any] = {
            "arm_id": self.arm_id,
            "partition": self.partition,
            "stage": self.stage,
            "scope": self.scale,
            "scale": self.scale,
            "objective": self.objective,
            "optimizer": self.optimizer,
            "recipe": self.recipe,
            "microbatch": int(self.microbatch),
            "grad_accum": int(self.grad_accum),
            "effective_batch": int(self.effective_batch),
            "continual_mode": self.continual_mode,
            "dynamic_gauntlet_routed": bool(self.dynamic_gauntlet_routed),
            "depends_on": list(self.depends_on),
            "profile_group": self.scale,
            "hypothesis": self.hypothesis,
        }
        if source_commit is not None:
            extra["source_commit"] = str(source_commit)
        return SessionJob(
            job_id=self.job_id,
            architecture=self.architecture,
            init_seed=int(self.seed),
            order_seed=int(self.seed) * 1009 + 7,
            updates=int(self.updates),
            session=self.stage,
            extra=extra,
        )


def _batch_layout(scale: str) -> tuple[int, int]:
    if scale == "S9":
        return 8, 2  # 8 * 2 = 16
    if scale in ("S20", "S50"):
        return 4, 4  # 4 * 4 = 16
    return 8, 2


def build_x9_registry(partition: str = "ALL") -> list[X9JobSpec]:
    """Return preregistered X9A (54 jobs) and shared X9B validation/scaling definitions."""
    part = str(partition).upper()
    if part not in ("ALL", "X9A", "X9B"):
        raise ValueError(f"Unsupported X9 partition: {partition!r}")

    jobs: list[X9JobSpec] = []

    # --- X9A: 23 S9 arms x 2 seeds = 46 discovery/control/sham/ablation fits ---
    s9_arms: tuple[tuple[str, str, str, str, str, str, str], ...] = (
        ("A01", "X9-S9-Ref", "pure-ce", "adamw", "broad_fresh", "", "Ordinary S9 reference"),
        ("A02", "X9-S9-Ref", "pure-ce", "adamw", "curator_v2", "", "D07 Curator v2 data identifiability vs A01"),
        ("A03", "X9-N08v5", "n08v5-latent-internalize", "adamw", "n08_latent_curriculum", "", "D15 N08-v5 latent internalization"),
        ("A04", "X9-N08v5", "coprime-bezout-terminal", "adamw", "coprime_depth", "", "D19 Coprime-depth operator discovery Thm 49b"),
        ("A04-NonInv", "X9-S9-Ref", "coprime-bezout-terminal", "adamw", "coprime_depth", "", "CE-52 non-invertible semigroup boundary control"),
        ("A05", "X9-N07v5", "n07v5-residual-ce", "adamw", "curator_v2", "", "D13 N07-v5 soft-RMS residual competence routing"),
        ("A05-Sham", "X9-N07v5-Sham", "n07v5-residual-ce", "adamw", "curator_v2", "", "Matched N07-v5 sham control (<=2% param parity)"),
        ("A06", "X9-N07v5", "pure-ce", "adamw", "curator_v2", "", "D09/D12 contextual dual-cone execution under Pure CE"),
        ("A07", "X9-N07v5", "n07v5-residual-ce", "adamw", "n08_latent_curriculum", "", "D05 contractive cone geometry under latent curriculum"),
        ("A08", "X9-N08v5", "four-cell-invariance", "adamw", "four_cell_cf", "", "D17 four-cell counterfactual invariance"),
        ("A09", "X9-N08v5", "four-cell-invariance", "adamw", "broad_fresh", "", "D17 invariance loss isolated on broad_fresh"),
        ("A10", "X9-PDTAM", "pure-ce", "adamw", "dynamic_memory", "", "D18 PDTAM projective delta tombstone memory Thm 48"),
        ("A11", "X9-RecencySink", "pure-ce", "adamw", "dynamic_memory", "", "Equal-capacity Recency-Sink memory control"),
        ("A12", "X9-CSB-GSNP", "csb-gsnp-continual", "adamw", "continual_multi_skill", "csb_gsnp", "D19 Layerwise CSB-GSNP continual retention N09-v6"),
        ("A12-FT", "X9-S9-Ref", "pure-ce", "adamw", "continual_multi_skill", "ft", "Naive sequential fine-tuning continual control"),
        ("A13", "X9-Metacog", "metacog-executed-rl-ce", "adamw", "metacog_voi_active", "", "D04 executed metacognitive inference & VOI"),
        ("A14", "X9-SFPE", "n07v5-residual-ce", "adamw", "curator_v2", "sfpe", "D16 MuP + SFPE function-preserving capacity growth"),
        ("A15-AdamW", "X9-Triplet", "n07v5-residual-ce", "adamw", "curator_v2", "", "Integrated Triplet baseline optimizer (AdamW)"),
        ("A15-MuonV3", "X9-Triplet", "n07v5-residual-ce", "muon_v3", "curator_v2", "", "D03 HexCoreMuonV3 Weyl-amortized optimizer bakeoff"),
        ("A16", "X9-N08v5", "meta-equivariant", "adamw", "meta_task_distribution", "", "D17 meta-learning equivariant adaptation"),
        ("A17", "X9-AdaptiveDepth", "metacog-executed-rl-ce", "adamw", "curator_v2", "", "Adaptive halted computational depth up to 4 steps"),
        ("A18", "X9-ELMOL", "elmol-error-localized", "adamw", "curator_v2", "", "Invented X9-ELMOL error-localized modular operator library"),
        ("A18-Sham", "X9-ELMOL-Sham", "elmol-error-localized", "adamw", "curator_v2", "", "Matched X9-ELMOL sham control (<=2% param parity)"),
    )
    mb9, ga9 = _batch_layout("S9")
    for arm_id, arch, obj, opt, rec, cmode, hyp in s9_arms:
        for seed in X9A_SEEDS:
            jobs.append(
                X9JobSpec(
                    job_id=f"X9A_DISC_{arm_id}_S9_{seed}",
                    partition="X9A",
                    stage="X9A-DISC",
                    arm_id=arm_id,
                    architecture=arch,
                    scale="S9",
                    objective=obj,
                    optimizer=opt,
                    recipe=rec,
                    seed=seed,
                    updates=384,
                    microbatch=mb9,
                    grad_accum=ga9,
                    effective_batch=X9_EFFECTIVE_BATCH,
                    continual_mode=cmode,
                    hypothesis=hyp,
                )
            )

    # --- X9A: 3 S20 capacity bridges x 2 seeds = 6 bridge fits ---
    mb20, ga20 = _batch_layout("S20")
    s20_bridges = (
        ("B-S20-Ref", "X9-S9-Ref", "pure-ce", "adamw", "curator_v2", "Matched S20 reference bridge"),
        ("B-S20-Triplet", "X9-Triplet", "n07v5-residual-ce", "adamw", "curator_v2", "Matched S20 HEXCORE triplet bridge"),
        ("B-S20-ELMOL", "X9-ELMOL", "elmol-error-localized", "adamw", "curator_v2", "Matched S20 X9-ELMOL bridge"),
    )
    for arm_id, arch, obj, opt, rec, hyp in s20_bridges:
        for seed in X9A_SEEDS:
            jobs.append(
                X9JobSpec(
                    job_id=f"X9A_BRIDGE_{arm_id}_S20_{seed}",
                    partition="X9A",
                    stage="X9A-BRIDGE",
                    arm_id=arm_id,
                    architecture=arch,
                    scale="S20",
                    objective=obj,
                    optimizer=opt,
                    recipe=rec,
                    seed=seed,
                    updates=384,
                    microbatch=mb20,
                    grad_accum=ga20,
                    effective_batch=X9_EFFECTIVE_BATCH,
                    hypothesis=hyp,
                )
            )

    # --- X9A: 2 Preregistered GAUNTLET dynamic corrective slots ---
    gcorr_specs = (
        ("X9A_GCORR_1_S9_7", "G-CORR-1", 7, ("X9A_DISC_A15-AdamW_S9_7", "X9A_DISC_A05_S9_7")),
        ("X9A_GCORR_2_S9_19", "G-CORR-2", 19, ("X9A_DISC_A18_S9_19", "X9A_DISC_A15-MuonV3_S9_19")),
    )
    for jid, arm_id, seed, deps in gcorr_specs:
        jobs.append(
            X9JobSpec(
                job_id=jid,
                partition="X9A",
                stage="X9A-CORR",
                arm_id=arm_id,
                architecture="X9-Triplet",
                scale="S9",
                objective="n08v5-latent-internalize",
                optimizer="adamw",
                recipe="n08_latent_curriculum",
                seed=seed,
                updates=384,
                microbatch=mb9,
                grad_accum=ga9,
                effective_batch=X9_EFFECTIVE_BATCH,
                dynamic_gauntlet_routed=True,
                depends_on=deps,
                hypothesis="Preregistered GAUNTLET corrective rule slot driven by completed discovery diagnostics",
            )
        )

    # --- Shared X9B validation/scaling definitions (filtered out when partition == "X9A") ---
    mb50, ga50 = _batch_layout("S50")
    x9b_templates = (
        ("X9B-ORIG-S20-PRef", "P-Ref+", "S20", "pure-ce", "adamw", "broad_fresh", mb20, ga20),
        ("X9B-ORIG-S50-PRef", "P-Ref+", "S50", "pure-ce", "adamw", "broad_fresh", mb50, ga50),
        ("X9B-ORIG-S50-CREAD", "C-READ+", "S50", "pure-ce", "adamw", "broad_fresh", mb50, ga50),
        ("X9B-ORIG-S50-CREL", "C-REL+", "S50", "pure-ce", "adamw", "broad_fresh", mb50, ga50),
        ("X9B-HEX-S20-Cand", "X9-Triplet", "S20", "n07v5-residual-ce", "adamw", "curator_v2", mb20, ga20),
        ("X9B-HEX-S50-Cand", "X9-Triplet", "S50", "n07v5-residual-ce", "adamw", "curator_v2", mb50, ga50),
        ("X9B-ELMOL-S50-Cand", "X9-ELMOL", "S50", "elmol-error-localized", "adamw", "curator_v2", mb50, ga50),
    )
    for arm_id, arch, scale, obj, opt, rec, mb, ga in x9b_templates:
        for seed in X9B_SEEDS:
            jobs.append(
                X9JobSpec(
                    job_id=f"X9B_VAL_{arm_id}_{scale}_{seed}",
                    partition="X9B",
                    stage="X9B-SCALE",
                    arm_id=arm_id,
                    architecture=arch,
                    scale=scale,
                    objective=obj,
                    optimizer=opt,
                    recipe=rec,
                    seed=seed,
                    updates=768 if scale == "S50" else 512,
                    microbatch=mb,
                    grad_accum=ga,
                    effective_batch=X9_EFFECTIVE_BATCH,
                    hypothesis=f"X9B downstream validation & scaling fit promoted from X9A handoff ({scale})",
                )
            )

    if part == "ALL":
        return jobs
    return [j for j in jobs if j.partition == part]


def registry_digest(partition: str = "ALL") -> str:
    payload = [j.to_dict() for j in build_x9_registry(partition)]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


X9_PREREGISTERED_CORRECTIVE_RULES: tuple[PreregisteredCorrectiveRule, ...] = (
    PreregisteredCorrectiveRule(
        rule_id="X9_RULE_PATHWAY_BYPASS",
        action_id="SWITCH_TO_RESIDUAL_ROUTING_AND_N08_CURRICULUM",
        job_patch={
            "architecture": "X9-ELMOL",
            "updates": 384,
            "extra": {
                "objective": "elmol-error-localized",
                "recipe": "n08_latent_curriculum",
                "optimizer": "adamw",
            },
        },
        trigger_test_ids=("C4-01", "D1-01", "HX01"),
        trigger_epistemic_statuses=("CAUSAL_MECHANISM_BYPASSED", "MECHANISM_INACTIVE"),
        rationale="Promote X9-ELMOL with N08 latent curriculum if GAUNTLET identifies bypassed internal routing.",
        max_triggers=1,
    ),
    PreregisteredCorrectiveRule(
        rule_id="X9_RULE_PRIMITIVE_DEFICIT",
        action_id="APPLY_CURATOR_V2_AND_N08V5_RESCUE",
        job_patch={
            "architecture": "X9-N08v5",
            "updates": 384,
            "extra": {
                "objective": "n08v5-latent-internalize",
                "recipe": "curator_v2",
                "optimizer": "adamw",
            },
        },
        trigger_test_ids=("C1-01", "C3-01", "HX03"),
        trigger_symptom_substring="primitive",
        rationale="Route to N08-v5 latent internalization on Curator v2 when primitive composition lags.",
        max_triggers=1,
    ),
    PreregisteredCorrectiveRule(
        rule_id="X9_RULE_BACKBONE_DRIFT",
        action_id="ROUTE_TO_CSB_GSNP_CONTINUAL",
        job_patch={
            "architecture": "X9-CSB-GSNP",
            "updates": 384,
            "extra": {
                "objective": "csb-gsnp-continual",
                "recipe": "continual_multi_skill",
                "continual_mode": "csb_gsnp",
            },
        },
        trigger_test_ids=("D3-01", "HX04"),
        trigger_symptom_substring="forget",
        rationale="Isolate layerwise backbone drift with CSB-GSNP when retention degrades.",
        max_triggers=1,
    ),
    PreregisteredCorrectiveRule(
        rule_id="X9_RULE_GENERAL_FALLBACK",
        action_id="PROMOTE_TRIPLET_CURATOR_MUONV3",
        job_patch={
            "architecture": "X9-Triplet",
            "updates": 384,
            "extra": {
                "objective": "n07v5-residual-ce",
                "recipe": "curator_v2",
                "optimizer": "muon_v3",
            },
        },
        require_blocking=False,
        rationale="Fallback corrective arm testing integrated Triplet + Weyl HexCoreMuonV3 when any non-trivial diagnostic triggers.",
        max_triggers=1,
    ),
)


def initialize_x9_obligation_ledger(
    ledger_path: Path | str,
    *,
    source_commit: str | None = None,
    include_historical: bool = True,
) -> ScientificObligationLedger:
    """Register all X9A primary/control/sham/causal obligations and X7/X7B/X8 carry-overs."""
    ledger = ScientificObligationLedger(
        ledger_path,
        program="ELENDRIL-V8-X9A",
        source_commit=source_commit,
    )
    obs: list[ScientificObligation] = [
        ScientificObligation(
            obligation_id="X9A_OB_CURATOR_V2",
            program="ELENDRIL-V8-X9A",
            title="D07 Curator v2 beats ordinary broad_fresh at matched S9 exposure (A02 vs A01)",
            kind=ObligationKind.PRIMARY_HYPOTHESIS.value,
            status=ObligationStatus.PENDING.value,
            required_job_ids=("X9A_DISC_A01_S9_7", "X9A_DISC_A01_S9_19", "X9A_DISC_A02_S9_7", "X9A_DISC_A02_S9_19"),
            required_evidence_keys=("matched_exposure", "dev_comp_accuracy"),
        ),
        ScientificObligation(
            obligation_id="X9A_OB_N07V5_SHAM",
            program="ELENDRIL-V8-X9A",
            title="D13 N07-v5 residual competence routing beats matched sham (A05 vs A05-Sham)",
            kind=ObligationKind.SHAM_CONTROL.value,
            status=ObligationStatus.PENDING.value,
            required_job_ids=("X9A_DISC_A05_S9_7", "X9A_DISC_A05_S9_19", "X9A_DISC_A05-Sham_S9_7", "X9A_DISC_A05-Sham_S9_19"),
            required_evidence_keys=("c4_01_causal_drop", "param_parity"),
        ),
        ScientificObligation(
            obligation_id="X9A_OB_ELMOL_SHAM",
            program="ELENDRIL-V8-X9A",
            title="Invented X9-ELMOL outperforms matched X9-ELMOL-Sham with positive causal drop (A18 vs A18-Sham)",
            kind=ObligationKind.CAUSAL_INTERVENTION.value,
            status=ObligationStatus.PENDING.value,
            required_job_ids=("X9A_DISC_A18_S9_7", "X9A_DISC_A18_S9_19", "X9A_DISC_A18-Sham_S9_7", "X9A_DISC_A18-Sham_S9_19"),
            required_evidence_keys=("c4_01_causal_drop", "dev_comp_accuracy", "param_parity"),
        ),
        ScientificObligation(
            obligation_id="X9A_OB_PDTAM_MEMORY",
            program="ELENDRIL-V8-X9A",
            title="D18 PDTAM projective delta memory outperforms equal-capacity RecencySink (A10 vs A11)",
            kind=ObligationKind.CONTROL_ARM.value,
            status=ObligationStatus.PENDING.value,
            required_job_ids=("X9A_DISC_A10_S9_7", "X9A_DISC_A10_S9_19", "X9A_DISC_A11_S9_7", "X9A_DISC_A11_S9_19"),
            required_evidence_keys=("dynamic_memory_accuracy",),
        ),
        ScientificObligation(
            obligation_id="X9A_OB_CSB_GSNP_CONTINUAL",
            program="ELENDRIL-V8-X9A",
            title="D19 Layerwise CSB-GSNP limits continual forgetting vs naive fine-tune (A12 vs A12-FT)",
            kind=ObligationKind.CONTROL_ARM.value,
            status=ObligationStatus.PENDING.value,
            required_job_ids=("X9A_DISC_A12_S9_7", "X9A_DISC_A12_S9_19", "X9A_DISC_A12-FT_S9_7", "X9A_DISC_A12-FT_S9_19"),
            required_evidence_keys=("continual_retention_score",),
        ),
        ScientificObligation(
            obligation_id="X9A_OB_MUONV3_PARITY",
            program="ELENDRIL-V8-X9A",
            title="D03 Weyl-amortized HexCoreMuonV3 improves optimization speed/score vs AdamW (A15-MuonV3 vs A15-AdamW)",
            kind=ObligationKind.EXPOSURE_MATCHED_COMPARISON.value,
            status=ObligationStatus.PENDING.value,
            required_job_ids=("X9A_DISC_A15-AdamW_S9_7", "X9A_DISC_A15-AdamW_S9_19", "X9A_DISC_A15-MuonV3_S9_7", "X9A_DISC_A15-MuonV3_S9_19"),
            required_evidence_keys=("optimizer_receipt", "step_ms"),
        ),
        ScientificObligation(
            obligation_id="X9A_OB_S20_BRIDGES",
            program="ELENDRIL-V8-X9A",
            title="S20 bridges verify S9->S20 transfer across Reference, Triplet, and X9-ELMOL",
            kind=ObligationKind.EXPOSURE_MATCHED_COMPARISON.value,
            status=ObligationStatus.PENDING.value,
            required_job_ids=(
                "X9A_BRIDGE_B-S20-Ref_S20_7",
                "X9A_BRIDGE_B-S20-Triplet_S20_7",
                "X9A_BRIDGE_B-S20-ELMOL_S20_7",
            ),
            required_evidence_keys=("matched_exposure", "handoff_manifest"),
        ),
    ]
    if include_historical:
        obs.extend(
            [
                ScientificObligation(
                    obligation_id="CARRY_X8_WEIGHT_CUSTODY",
                    program="ELENDRIL-V8-X9A",
                    title="Cure X8 missing-weights archive defect and verify binary checkpoints inside X9A_FULL.zip",
                    kind=ObligationKind.CARRIED_FORWARD.value,
                    origin_program="V8-X8",
                    status=ObligationStatus.PENDING.value,
                    required_evidence_keys=("full_zip_binary_audit",),
                ),
                ScientificObligation(
                    obligation_id="CARRY_X7B_CONFIRMATION_HANDOFF",
                    program="ELENDRIL-V8-X9A",
                    title="Reconcile historical X7/X7B/X8 artifacts and freeze X9A_TO_X9B_HANDOFF.json for sealed confirmation in X9B",
                    kind=ObligationKind.CARRIED_FORWARD.value,
                    origin_program="V8-X7B",
                    status=ObligationStatus.PENDING.value,
                    required_evidence_keys=("historical_inventory", "handoff_manifest"),
                ),
            ]
        )
    ledger.register_many(obs)
    return ledger
