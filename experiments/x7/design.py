"""Immutable experimental assignments and development-only treatment selection."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from statistics import mean

from .custody import digest

SEEDS = (7, 19, 41)
FRESH = (101, 202, 303)
TOP = ("P-Ref+", "C-READ+", "C-REL+")


@dataclass(frozen=True)
class Job:
    stage: str
    arm: str
    seed: int
    arch: str = "P-Ref+"
    objective: str = "pure-ce"
    recipe: str = "broad_fresh"
    scale: str = "S20"
    updates: int = 1024
    parent: str = ""

    @property
    def id(self):
        return f"{self.stage}_{self.arm}_{self.scale}_{self.seed}"


def registry():
    from .models import X7_ARCHITECTURES
    from .objectives import X7_OBJECTIVES

    rows = []
    for seed in (19, 41):
        for exposure in ("fresh", "repeated"):
            rows.append(
                Job(
                    "S1",
                    exposure,
                    seed,
                    "R-Ref",
                    recipe="broad_" + exposure,
                    updates=3072,
                    parent=f"X6-S1-broad-{exposure}-s{seed}",
                )
            )
    for seed in SEEDS:
        for objective in (*X7_OBJECTIVES, "token-ce"):
            recipe = {
                "persist-mem-v2": "episodes",
                "step-utility-v2": "belief",
                "action-margin-v2": "belief",
                "adaptive-margin-v2": "belief",
            }.get(objective, "broad_fresh")
            arch = "C-MEM+" if recipe == "episodes" else "P-Ref+"
            rows.append(
                Job(
                    "S2", objective, seed, arch=arch, objective=objective, recipe=recipe
                )
            )
        for recipe, arch in (("episodes", "C-MEM+"), ("belief", "P-Ref+")):
            rows.append(Job("S2", recipe + "-ce", seed, arch=arch, recipe=recipe))
        for arch in X7_ARCHITECTURES:
            if arch.startswith("D-GRAFT+") and arch != "D-GRAFT+-Parent":
                continue
            rows.append(Job("S3", arch, seed, arch, "selected"))
        for recipe in (
            "broad_fresh",
            "primitive_blocked",
            "primitive_interleaved",
            "first_error_practice",
            "random_prefix_practice",
            "mixed",
            "broad_repeated",
        ):
            rows.append(Job("S4", recipe, seed, objective="pure-ce", recipe=recipe))
        for arch in TOP:
            for scale in ("S20", "S50"):
                rows.append(
                    Job("S5", arch, seed, arch, "selected", scale=scale, updates=2048)
                )
        for arch in (
            "D-GRAFT+-Parent",
            "D-GRAFT+",
            "D-GRAFT+-Sham",
            "D-GRAFT+-DenseCtrl",
        ):
            rows.append(
                Job(
                    "S6",
                    arch,
                    seed,
                    arch,
                    "selected",
                    parent=f"S3_D-GRAFT+-Parent_S20_{seed}",
                )
            )
        for treatment in ("parent-replay", "permuted-parent-replay"):
            rows.append(
                Job(
                    "S6",
                    treatment,
                    seed,
                    "D-GRAFT+",
                    "selected",
                    parent=f"S3_D-GRAFT+-Parent_S20_{seed}",
                )
            )
    for seed in FRESH:
        rows.append(Job("S3", "D-GRAFT+-Parent", seed, "D-GRAFT+-Parent", "selected"))
        for arch in (
            "D-GRAFT+-Parent",
            "D-GRAFT+",
            "D-GRAFT+-Sham",
            "D-GRAFT+-DenseCtrl",
        ):
            rows.append(
                Job(
                    "S7",
                    "replicate-" + arch,
                    seed,
                    arch,
                    "selected",
                    parent=f"S3_D-GRAFT+-Parent_S20_{seed}",
                )
            )
        for arch in TOP + ("Base", "P-Ref+-Sham", "C-READ+-Single", "C-REL+-NoMessage"):
            rows.append(Job("S7", arch, seed, arch, "selected", updates=2048))
    if len({j.id for j in rows}) != len(rows):
        raise ValueError("Duplicate job registration")
    return rows


def select_objective(jobs, receipts, failed=()):
    cohort = [j for j in jobs if j.stage == "S2" and j.recipe == "broad_fresh"]
    if any(j.id not in receipts and j.id not in failed for j in cohort):
        return None
    scores = {
        (j.arm, j.seed): receipts[j.id]["score"] for j in cohort if j.id in receipts
    }
    if any(("pure-ce", s) not in scores for s in SEEDS):
        return None
    options = []
    for arm in sorted({j.arm for j in cohort}):
        if any((arm, s) not in scores for s in SEEDS):
            continue
        deltas = [scores[arm, s] - scores["pure-ce", s] for s in SEEDS]
        if min(deltas) > 0 and mean(deltas) >= 0.03:
            options.append((mean(deltas), arm))
    return max(options)[1] if options else "pure-ce"


def bind(job, objective, source, parent_hash="", microbatch=2):
    if job.objective == "selected":
        if not objective:
            raise ValueError("Missing development-only objective decision")
        job = replace(job, objective=objective)
    spec = {
        **asdict(job),
        "source": source,
        "parent_sha256": parent_hash,
        "effective_batch": 16,
        "microbatch": 4 if job.recipe in ("belief", "episodes") else microbatch,
        "lr": 0.0001,
        "dev_seed": 82071,
        "dev_parents_per_family": 64,
    }
    return spec, digest(spec)


def gate(job, jobs, receipts, selected):
    if job.objective == "selected" and selected is None:
        return "WAIT_S2_COMPLETE"
    if job.stage in ("S5", "S7"):
        if job.arm.startswith("replicate-"):
            discovery = [
                f"S6_{a}_S20_{s}"
                for s in SEEDS
                for a in (
                    "D-GRAFT+",
                    "D-GRAFT+-Sham",
                    "D-GRAFT+-DenseCtrl",
                    "D-GRAFT+-Parent",
                )
            ]
            if any(k not in receipts for k in discovery):
                return "WAIT_GRAFT_DISCOVERY"
            deltas = [
                receipts[f"S6_D-GRAFT+_S20_{s}"]["score"]
                - max(
                    receipts[f"S6_{a}_S20_{s}"]["score"]
                    for a in ("D-GRAFT+-Parent", "D-GRAFT+-DenseCtrl", "D-GRAFT+-Sham")
                )
                for s in SEEDS
            ]
            return (
                ""
                if min(deltas) > 0 and mean(deltas) >= 0.03
                else "GATED_GRAFT_BELOW_CONTROLS"
            )
        if job.arch == "Base":
            return ""
        baseline = [f"S3_Base_S20_{s}" for s in SEEDS]
        candidate = {
            "P-Ref+-Sham": "P-Ref+",
            "C-READ+-Single": "C-READ+",
            "C-REL+-NoMessage": "C-REL+",
        }.get(job.arch, job.arch)
        arms = [f"S3_{candidate}_S20_{s}" for s in SEEDS]
        if any(k not in receipts for k in baseline + arms):
            return "WAIT_MATCHED_S20_COHORT"
        # Scaling is exploratory; require demonstrable learning on all three seeds.
        if any(receipts[k]["score"] <= receipts[k]["initial_score"] for k in arms):
            return "GATED_NO_REPLICATED_S20_LEARNING"
    if job.stage == "S6":
        controls = [f"S3_D-GRAFT+-Parent_S20_{s}" for s in SEEDS]
        if any(k not in receipts for k in controls):
            return "WAIT_PARENT_COHORT"
        if any(receipts[k]["score"] <= receipts[k]["initial_score"] for k in controls):
            return "GATED_PARENT_FAILED_TO_LEARN"
    return ""
