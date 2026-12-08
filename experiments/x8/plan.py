"""Preregistered 69-job X8 campaign ledger partitioned into coordinated X8A and X8B Kaggle 2xT4 runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any

X8_SEEDS: tuple[int, ...] = (7, 19, 41)


@dataclass(frozen=True)
class X8JobSpec:
    job_id: str
    partition: str  # "X8A" or "X8B"
    stage: str
    cohort: str
    architecture: str
    scale: str  # "S20" or "S50"
    objective: str
    recipe: str
    seed: int
    updates: int = 1024
    continual_mode: str = ""  # "", "ft", "ewc", "dsr_n09"
    dynamic_gauntlet_routed: bool = False
    depends_on: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["depends_on"] = list(self.depends_on)
        d["profile_group"] = self.scale
        return d


def build_x8_registry(partition: str = "ALL") -> list[X8JobSpec]:
    """Return the complete preregistered 69-job X8 registry (or X8A / X8B partition)."""
    jobs: list[X8JobSpec] = []

    # 1. Stage M1-S20 & M1-S50: Original Mandatory Elendril Scaling (9 S20 + 9 mandatory S50 = 18 jobs)
    for scale, stage in (("S20", "M1-S20"), ("S50", "M1-S50")):
        for arch in ("P-Ref+", "C-READ+", "C-REL+"):
            for seed in X8_SEEDS:
                jobs.append(
                    X8JobSpec(
                        job_id=f"X8_{stage}_{arch}_{scale}_{seed}",
                        partition="X8A",
                        stage=stage,
                        cohort="H0" if (scale == "S20" and arch == "P-Ref+") else f"ORIG_{scale}",
                        architecture=arch,
                        scale=scale,
                        objective="pure-ce",
                        recipe="broad_fresh",
                        seed=seed,
                        updates=1024,
                    )
                )

    # 2. Stage H-FACT: HEXCORE S20 Factorial Cohort H1..H6 + H1-Sham (7 x 3 = 21 jobs)
    # Note: H0 reuses X8_M1-S20_P-Ref+_S20_{seed} to avoid wasted compute.
    factorial_arms = (
        ("H1", "H-Ref+", "pure-ce", "broad_fresh"),
        ("H1-Sham", "H-Ref+-Sham", "pure-ce", "broad_fresh"),
        ("H2", "P-Ref+", "n08-trajsup-ce", "broad_fresh"),
        ("H3", "P-Ref+", "pure-ce", "curator_identifiable"),
        ("H4", "H-Ref+", "hexcore-combined", "broad_fresh"),
        ("H5", "H-Ref+", "pure-ce", "curator_identifiable"),
        ("H6", "P-Ref+", "n08-trajsup-ce", "curator_identifiable"),
    )
    for cohort, arch, obj, rec in factorial_arms:
        for seed in X8_SEEDS:
            jobs.append(
                X8JobSpec(
                    job_id=f"X8_HFACT_{cohort}_S20_{seed}",
                    partition="X8A",
                    stage="H-FACT",
                    cohort=cohort,
                    architecture=arch,
                    scale="S20",
                    objective=obj,
                    recipe=rec,
                    seed=seed,
                    updates=1024,
                )
            )

    # 3. Stage H-INT: Qualified Combined Triplet & Family Upgrades at S20 (3 x 3 = 9 jobs)
    integrated_arms = (
        ("H7", "H-INT+", "hexcore-combined", "curator_identifiable"),
        ("H-READ", "H-READ+", "hexcore-combined", "curator_identifiable"),
        ("H-REL", "H-REL+", "hexcore-combined", "curator_identifiable"),
    )
    for cohort, arch, obj, rec in integrated_arms:
        for seed in X8_SEEDS:
            jobs.append(
                X8JobSpec(
                    job_id=f"X8_HINT_{cohort}_S20_{seed}",
                    partition="X8B",
                    stage="H-INT",
                    cohort=cohort,
                    architecture=arch,
                    scale="S20",
                    objective=obj,
                    recipe=rec,
                    seed=seed,
                    updates=1024,
                )
            )

    # 4. Stage R-MEM: Continual Retention (N09 GSNP-DSR) & Active Metacognition (4 x 3 = 12 jobs)
    retention_arms = (
        ("R0-FT", "C-MEM+", "pure-ce", "continual_stream", "ft"),
        ("R1-EWC", "C-MEM+", "pure-ce", "continual_stream", "ewc"),
        ("R2-DSR-N09", "H-MEM+", "hexcore-dsr-continual", "continual_stream", "dsr_n09"),
        ("R3-ACTIVE-VOI", "H-INT+", "hexcore-combined", "curator_active_voi", ""),
    )
    for cohort, arch, obj, rec, cmode in retention_arms:
        for seed in X8_SEEDS:
            jobs.append(
                X8JobSpec(
                    job_id=f"X8_RMEM_{cohort}_S20_{seed}",
                    partition="X8B",
                    stage="R-MEM",
                    cohort=cohort,
                    architecture=arch,
                    scale="S20",
                    objective=obj,
                    recipe=rec,
                    seed=seed,
                    updates=1024,
                    continual_mode=cmode,
                )
            )

    # 5. Stage S50-H: Mandatory HEXCORE-Enhanced S50 Scaling Comparison (2 x 3 = 6 jobs)
    s50_hex_arms = (
        ("H-S50-INT", "H-INT+", "hexcore-combined", "curator_identifiable"),
        ("H-S50-SHAM", "H-Ref+-Sham", "pure-ce", "broad_fresh"),
    )
    for cohort, arch, obj, rec in s50_hex_arms:
        for seed in X8_SEEDS:
            jobs.append(
                X8JobSpec(
                    job_id=f"X8_S50H_{cohort}_S50_{seed}",
                    partition="X8B",
                    stage="S50-H",
                    cohort=cohort,
                    architecture=arch,
                    scale="S50",
                    objective=obj,
                    recipe=rec,
                    seed=seed,
                    updates=1024,
                )
            )

    # 6. Stage G-FEEDBACK: Preregistered GAUNTLET Corrective Feedback Arm (1 x 3 = 3 jobs)
    feedback_deps = tuple(j.job_id for j in jobs if j.stage in ("H-FACT", "H-INT"))
    for seed in X8_SEEDS:
        jobs.append(
            X8JobSpec(
                job_id=f"X8_GFEEDBACK_CORRECTIVE_S20_{seed}",
                partition="X8B",
                stage="G-FEEDBACK",
                cohort="G-FEEDBACK",
                architecture="H-INT+",
                scale="S20",
                objective="hexcore-combined",
                recipe="curator_identifiable",
                seed=seed,
                updates=1024,
                dynamic_gauntlet_routed=True,
                depends_on=feedback_deps,
            )
        )

    part = str(partition).upper()
    if part == "ALL":
        return jobs
    if part in ("X8A", "X8B"):
        return [j for j in jobs if j.partition == part]
    raise ValueError(f"Unsupported partition: {partition!r}; expected X8A, X8B, or ALL")


def registry_digest(partition: str = "ALL") -> str:
    payload = [j.to_dict() for j in build_x8_registry(partition)]
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()
