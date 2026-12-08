"""X7B preregistration, migration crosswalk, and fail-closed research gates.

X7's 205 assignments remain addressable by their historical IDs.  X7B adds
matched controls and corrected-mathematics reruns without rewriting receipts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json

from experiments.x7.design import registry as x7_registry

SEEDS = (7, 19, 41)
BELIEF_OBJECTIVES = ("action-margin-v2", "adaptive-margin-v2", "step-utility-v2")
X7B_OBJECTIVES = (
    "pure-ce-x7b-v1", "exactcf-x7b-v1", "fixed-margin-x7b-v1",
    "q-adaptive-margin-x7b-v1", "competence-gated-margin-x7b-v1",
    "delayed-gate-margin-control-x7b-v1", "action-choice-x7b-v1",
    "utility-choice-x7b-v1", "adaptive-choice-x7b-v1",
)
COGNITIVE_FAMILIES = (
    "C01_NOVEL_OP_INDUCTION", "C02_FST_RULE_COMPOSITION", "C03_GRID_TRANSFORM_ARC",
    "C04_COMPOSITIONAL_SCAN", "C05_RELATIONAL_GRAPH_CF", "C06_OPEN_WORLD_DEDUCTION",
    "C07_HIERARCHICAL_LISTOPS", "C08_ADAPTIVE_MEMORY_REVISION",
    "C09_METACOGNITION_SELF_CHECK", "C10_LANGUAGE_MATH_TRANSFER",
)


@dataclass(frozen=True)
class JobSpec:
    job_id: str
    stage: str
    arm: str
    seed: int
    arch: str = "P-Ref+"
    objective: str = "pure-ce"
    recipe: str = "broad_fresh"
    scale: str = "S20"
    updates: int = 1024
    dependencies: tuple[str, ...] = ()
    lane: str = "any"
    estimated_seconds: int = 0
    disposition: str = "REQUIRES_NEW_MATCHED_COMPARISON"
    original_job_ids: tuple[str, ...] = ()
    kind: str = "train"
    levels: tuple[int, ...] = ()

    @property
    def id(self) -> str:
        return self.job_id

    @property
    def legacy_id(self) -> str | None:
        return self.job_id if self.original_job_ids else None

    def to_dict(self) -> dict:
        return asdict(self)


def _duration(stage: str, scale: str, updates: int) -> int:
    # Planning estimate only; replaced by device-specific admission profiles.
    base = {"S1": 1800, "S2": 900, "S3": 1200, "S4": 900,
            "S5": 2400, "S6": 1500, "S7": 2400}.get(stage, 300)
    return int(base * max(1, updates) / (2048 if stage in ("S5", "S7") else 1024)
               * (2.5 if scale == "S50" else 1.0))


def _legacy_disposition(job) -> str:
    # Existing scores remain usable as historical evidence, not as qualified X7B
    # outcomes. Only a separately verified full-volume/identity check can promote
    # an old checkpoint to exact-resume status.
    return "HISTORICAL_DIAGNOSTIC_ONLY"


def historical_registry() -> list:
    """Immutable original X7 assignments, used for crosswalk and receipt checks."""
    return x7_registry()


def _successor(j) -> JobSpec:
    # Original S2 assignments retain their exact objective. Repaired variants have new IDs.
    objective = "pure-ce" if j.objective=="selected" else j.objective
    dependencies = tuple(
        f"X7B_{d}" if d.startswith(("S1_", "S2_", "S3_", "S4_", "S5_", "S6_", "S7_")) else d
        for d in ((j.parent,) if j.parent else ())
    )
    return JobSpec(
        job_id=f"X7B_{j.id}", stage=j.stage, arm=j.arm, seed=j.seed,
        arch=j.arch, objective=objective, recipe=j.recipe, scale=j.scale,
        updates=j.updates, dependencies=dependencies,
        lane="gpu0" if j.seed % 2 else "gpu1",
        estimated_seconds=_duration(j.stage, j.scale, j.updates),
        disposition="REQUIRES_NEW_MATCHED_COMPARISON", original_job_ids=(j.id,),
    )


def registry() -> list[JobSpec]:
    """Executable X7B successors plus matched controls and diagnostic panels."""
    rows: list[JobSpec] = [_successor(j) for j in historical_registry()]

    # Correct the confound that made the former specialized-belief results
    # uninterpretable: each narrow recipe now has its own CE control and each
    # objective is paired with broad-only and broad+belief exposure.
    for seed in SEEDS:
        for objective in X7B_OBJECTIVES:
            recipes = (("broad_fresh", "belief", "broad_belief_mixed")
                       if objective in ("pure-ce-x7b-v1", "action-choice-x7b-v1", "utility-choice-x7b-v1","adaptive-choice-x7b-v1")
                       else ("broad_fresh",))
            for recipe in recipes:
                if objective=="pure-ce-x7b-v1" and recipe=="belief":
                    continue  # Existing belief-ce is a fresh fit on the same narrow exposure.

                arm = f"{objective}-{recipe}"
                jid = f"X7B_S2_{arm}_S20_{seed}"
                rows.append(JobSpec(
                    jid, "S2", arm, seed, "P-Ref+", objective, recipe,
                    updates=1024, lane="any", estimated_seconds=1200,
                    disposition="NEW_MATCHED_DIAGNOSTIC",
                ))

    for seed in SEEDS:
        for arch in ("P-Ref+", "C-READ+", "C-REL+"):
            for scale in ("S20","S50"):
                rows.append(JobSpec(f"X7B_S5Q_{arch}_{scale}_{seed}","S5Q",arch,seed,
                                    arch,"selected","broad_fresh",scale,2048,
                                    disposition="CONDITIONAL_QUALIFIED_OBJECTIVE"))

    for seed in SEEDS:
        for recipe in ("trace_aligned","trace_unrelated"):
            rows.append(JobSpec(f"X7B_TRACE_{recipe}_S20_{seed}","TRACE",recipe,seed,
                                objective="pure-ce-x7b-v1",recipe=recipe,updates=1024))
    # Fresh S20 cohort: Base, standard P-Ref, and two second-read variants use
    # the same X7B CE objective, exposure order, updates, and seeds.
    for seed in SEEDS:
        for arch in ("Base", "P-Ref+", "BindingRead", "BindingRead-Parallel"):
            jid = f"X7B_S3_binding-{arch}_S20_{seed}"
            rows.append(JobSpec(
                jid, "S3B", f"binding-{arch}", seed, arch,
                "pure-ce-x7b-v1", "broad_fresh", updates=1024,
                estimated_seconds=1500, disposition="NEW_MATCHED_ARCHITECTURE_COHORT",
            ))

    # One checkpoint load evaluates all six levels for a family.
    for seed in SEEDS:
        for family in COGNITIVE_FAMILIES:
            slug = family.removeprefix("C0")[:2] + family.split("_", 1)[1].lower().replace("_", "-")
            jid = f"X7B_DIAG_{slug}_{seed}"
            rows.append(JobSpec(
                jid, "DIAG", family, seed,
                updates=0, dependencies=(f"X7B_S2_pure-ce_S20_{seed}",),
                estimated_seconds=240, disposition="NEW_EVALUATION",
                kind="evaluation", levels=tuple(range(6)),
            ))

    if len({j.job_id for j in rows}) != len(rows):
        raise ValueError("Duplicate X7B job identity")
    return rows


def crosswalk() -> list[dict]:
    """Return one explicit X7B disposition for every original registered job."""
    out = []
    additions = {
        "action-margin-v2": "X7B_S2_action-choice-x7b-v1-broad_fresh_S20_{seed}",
        "adaptive-margin-v2": "X7B_S2_adaptive-choice-x7b-v1-broad_fresh_S20_{seed}",
        "step-utility-v2": "X7B_S2_utility-choice-x7b-v1-broad_fresh_S20_{seed}",
    }
    for j in historical_registry():
        successor = _successor(j)
        out.append({
            "original_job_id": j.id,
            "x7b_job_id": successor.job_id,
            "comparison_cohort": f"{j.stage}/{j.scale}/{j.seed}",
            "resource_requirement": {"updates": j.updates, "scale": j.scale,
                                     "estimated_seconds": _duration(j.stage, j.scale, j.updates)},
            "disposition": ("EXACT_RESUME_COMPATIBLE" if j.id=="S2_grammar-ce-v2_S20_7" else
                            ("VERIFIED_REUSABLE" if j.stage=="S2" and j.seed==7 and j.arm in
                            {"pure-ce","pairmargin-v2","exactcf-v2","difficulty-weighted-control","ecco-v2","equivariance-v2",
                             "action-margin-v2","adaptive-margin-v2","step-utility-v2"} else "REQUIRES_NEW_MATCHED_COMPARISON")),
            "reason": ("Continue the verified historical checkpoint at update 917 with frozen code." if j.id=="S2_grammar-ce-v2_S20_7" else
                       "Import the published complete checkpoint and replay its development score." if j.seed==7 and j.stage=="S2" and j.arm in
                       {"pure-ce","pairmargin-v2","exactcf-v2","difficulty-weighted-control","ecco-v2","equivariance-v2",
                        "action-margin-v2","adaptive-margin-v2","step-utility-v2"} else
                       "Test architecture or scale with a fixed CE comparator." if j.objective=="selected" else
                       "An eligible run must supply its own checkpoint and evaluation; no completed historical fit is available."),
            "corrected_comparison": additions[j.arm].format(seed=j.seed) if j.arm in additions else "",
        })
    if len(out) != 205:
        raise ValueError(f"Expected 205 original obligations, found {len(out)}")
    return out


def registry_digest_payload() -> str:
    return sha256(json.dumps([j.to_dict() for j in registry()], sort_keys=True,
                             separators=(",", ":")).encode()).hexdigest()


def choose(receipts):
    candidates=[o for o in X7B_OBJECTIVES if o!="pure-ce-x7b-v1"]
    baseline=[f"X7B_S2_pure-ce-x7b-v1-broad_fresh_S20_{s}" for s in SEEDS]
    if not all(k in receipts for k in baseline):return None
    eligible=[]
    for obj in candidates:
        ids=[f"X7B_S2_{obj}-broad_fresh_S20_{s}" for s in SEEDS]
        if not all(k in receipts for k in ids):return None
        delta=[receipts[k]["score"]-receipts[b]["score"] for k,b in zip(ids,baseline)]
        if min(delta)>0 and sum(delta)/3>=0.03:eligible.append((sum(delta),obj))
    return max(eligible)[1] if eligible else "pure-ce"


def gate(job, receipts, decisions=None):
    if job.id in receipts:return "ALREADY_COMPLETE"
    for parent in job.dependencies:
        if job.stage!="S1" and parent not in receipts:return "WAIT_PARENT:"+parent
    if job.stage=="S5Q":
        selected=choose(receipts)
        if selected is None:return "WAIT_QUALIFIED_OBJECTIVE"
        if selected=="pure-ce":return "GATED_NO_QUALIFIED_ALTERNATIVE"
        if job.scale=="S50":
            parents=[f"X7B_S5Q_{job.arch}_S20_{s}" for s in SEEDS]
            if not all(p in receipts for p in parents):return "WAIT_MATCHED_S20"
            if not all(receipts[p]["score"]>receipts[p]["initial_score"] for p in parents):return "GATED_S20_NO_GAIN"
    if job.stage in ("S5","S6","S7"):
        from experiments.x7.design import gate as original_gate
        original=next(j for j in historical_registry() if j.id==job.original_job_ids[0])
        mapped={k.removeprefix("X7B_"):v for k,v in receipts.items()}
        if job.stage=="S7" and original.arm.startswith("replicate-"):
            ids=[f"S3_D-GRAFT+-Parent_S20_{s}" for s in SEEDS]
            if all(p in mapped for p in ids) and any(mapped[p]["score"]<=mapped[p]["initial_score"] for p in ids):return "GATED_PARENT_FAILED_TO_LEARN"
        return original_gate(original,historical_registry(),mapped,"pure-ce")
    return ""
