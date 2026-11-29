"""Avendi V8-Y7 campaign ledger, coverage inventory, split hashes, and dependency graph.

Every registered row is an executable investigation with a question, comparator,
pre-declared decision, cost class, saved artifact and permanent result location.
The coverage table is generated from these executable definitions; preflight fails
when a required arm is absent.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

SEEDS: tuple[int, ...] = (7, 19, 41)
SCORER_VERSION = "avendi_y7_scorer_v2"
PROTOCOL_VERSION = "avendi-y7-protocol-v2"
MAX_WORKING_BYTES = int(19.5 * (1024**3))
SESSION_MINUTES = 420
RESULT_ROOT = "Experiment Result/Avendi-V8-Y7"

STAGE_QUESTIONS: dict[str, str] = {
    "Y7-0": "Does the actual Y6 sampler reproduce the depth x condition diagonal, and are donor inputs intact?",
    "X1": "Can the categorical executor perform every transition at held-out depths 4-8 under crossed exposure?",
    "X2": "Can stopping be decided from public evidence without a depth/step-fraction shortcut?",
    "X3": "Does persistent memory causally change downstream answers under KEEP/OVERWRITE/FORGET/ERASE/EDIT/DISTRACTOR?",
    "X4": "Does the agent choose paid information by expected utility and then reason with the observation?",
    "R1": "Does procedural grammar plus demonstrations beat templates on held-out compositions and grammar families?",
    "F": "Can old and new skills coexist after successive episodes without an oracle-only trick?",
    "U": "Does the qualified modular system beat matched monolithic baselines on familiar and unfamiliar axes?",
    "D1": "At the first wrong hop, does inserting the correct state rescue the suffix (accumulation) or not (transition/readout)?",
    "D2": "Do suffix-edited graph twins with a certified shared prefix localize failures to suffix transitions, interface or readout?",
    "H": "Which historical byte-answering stage fails: extraction, binding, relational computation, selection or optimization?",
}

STAGE_COMPARATORS: dict[str, str] = {
    "Y7-0": "Y6 diagonal sampler vs corrected independent sampler",
    "X1": "archived Y6 executor, Y6-aliased retrain, crossed-exposure retrain, depth-supplied control, exact solver",
    "X2": "original stopping, step-fraction removal, evidence-based learned stopping, engineered public rule",
    "X3": "KEEP/OVERWRITE/FORGET/ERASE/EDIT/DISTRACTOR and oracle memory",
    "X4": "learned policy vs never-query/always-query/noiseless/useless controls and exact enumeration",
    "R1": "template vs procedural vs procedural+demonstrations on identical targets",
    "F": "ordinary, norm cap, replay, adapter, adapter+replay, old rehearsal from identical parents",
    "U": "gated modular vs mono_s3 vs mono_s20 at matched exposure and measured compute",
    "D1": "untouched, self-reinsert, true-state insert, alternative-donor insert at each interior hop",
    "D2": "oracle-parse vs learned-parse suffix twins, exact shared-state insertion, distractor edit",
    "H": "paired query-only vs edge-only counterfactuals and teacher-forced vs free decoding",
}

STAGE_DECISIONS: dict[str, str] = {
    "Y7-0": "Reject any sampler with a diagonal or unreproducible exposure; BLOCK descendants only with a witness.",
    "X1": "Require >.90 family accuracy at each held-out depth 4-8 and all seeds; otherwise route to D1/D2.",
    "X2": "Require >.90 families, <.05 premature stops and <.05 false abstentions separately per seed.",
    "X3": "Require >.90 memory families, relevant erase cost >=.30, irrelevant erase cost <=.05, edit change >.90.",
    "X4": "Require positive paired utility in prespecified positive cells, regret <=.05, >.90 noiseless post-query.",
    "R1": "Familiar >=.95; unseen compositional gain >=.10; one-shot >=.90 and >=.15 above irrelevant demos.",
    "F": "Old and each new endpoint >.90 after the subsequent episode; report oracle/public/learned routing separately.",
    "U": "Admit an axis only after all component development gates pass; report witnesses and oracle substitutions.",
    "D1": "Support accumulation only with >=.20 family rescue over self-reinsert and >=.90 oracle-start next-step.",
    "D2": "Require >.90 twin answers and >.95 distractor invariance; otherwise localize interface/readout/suffix.",
    "H": "Do not authorize another conventional training arm without a specific falsifier from the diagnosis.",
}


def encode_json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def canonical_digest(value: Any) -> str:
    return hashlib.sha256(encode_json_bytes(value)).hexdigest()


def _row(
    *,
    jid: str,
    stage: str,
    arm: str,
    seed: int,
    depends: list[str],
    updates: int,
    role: str,
    profile_group: str,
    objective: str,
    split_counts: Mapping[str, int],
    checkpoint_parent: str | None = None,
    allowed_exclusions: list[str] | None = None,
    evaluation_only: bool = False,
    cost_class: str | None = None,
) -> dict[str, Any]:
    cost = cost_class or ("inference" if evaluation_only or updates == 0 else "training")
    return {
        "id": jid,
        "stage": stage,
        "arm": arm,
        "seed": seed,
        "depends": list(depends),
        "updates": int(updates),
        "role": role,
        "profile_group": profile_group,
        "objective": objective,
        "checkpoint_parent": checkpoint_parent,
        "split_counts": dict(split_counts),
        "allowed_exclusions": list(allowed_exclusions or ()),
        "evaluation_only": bool(evaluation_only or updates == 0),
        "cost_class": cost,
        "question": STAGE_QUESTIONS[stage],
        "comparator": STAGE_COMPARATORS[stage],
        "decision": STAGE_DECISIONS[stage],
        "saved_artifact": "result receipt + predictions + checkpoint (if trained)",
        "result_path": f"{RESULT_ROOT}/<run-id>/{stage}/{jid}.json",
    }


def registry() -> dict[str, dict[str, Any]]:
    """Build the uncompressed Y7 campaign DAG (3 paired seeds, all owner-mandate investigations)."""
    rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        # --- Y7-0: reproduce the Y6 defect and establish donor custody ---
        rows.append(_row(jid=f"Y7-0-repro-s{seed}", stage="Y7-0", arm="repro", seed=seed, depends=[], updates=0, role="diagnostic", profile_group="Y7-0", objective="exposure_audit", split_counts={"dev": 256, "confirm": 0, "transfer": 0}, evaluation_only=True))
        rows.append(_row(jid=f"Y7-0-donor-s{seed}", stage="Y7-0", arm="donor", seed=seed, depends=[], updates=0, role="diagnostic", profile_group="Y7-0", objective="custody", split_counts={"dev": 1, "confirm": 0, "transfer": 0}, evaluation_only=True))

        # --- X1: transition learning and matched exposure arms ---
        x1_counts = {"train": 576, "dev": 2560, "confirm": 2560, "transfer": 2560, "stress": 1024}
        rows.append(_row(jid=f"X1-archived_y6-s{seed}", stage="X1", arm="archived_y6", seed=seed, depends=[], updates=0, role="evaluation", profile_group="X1-archived", objective="frozen_replay", split_counts={"dev": 64, "confirm": 64, "transfer": 64}, evaluation_only=True, allowed_exclusions=["missing_y6_archive"]))
        rows.append(_row(jid=f"X1-frozen_y4-s{seed}", stage="X1", arm="frozen_y4", seed=seed, depends=[], updates=0, role="evaluation", profile_group="X1-frozen", objective="frozen_y4", split_counts={"dev": 64, "confirm": 64, "transfer": 64}, evaluation_only=True, allowed_exclusions=["missing_y4_archive"]))
        rows.append(_row(jid=f"X1-y6_aliased-s{seed}", stage="X1", arm="y6_aliased", seed=seed, depends=[], updates=768, role="primary", profile_group="X1", objective="y6_aliased", split_counts=x1_counts))
        rows.append(_row(jid=f"X1-crossed-s{seed}", stage="X1", arm="crossed", seed=seed, depends=[], updates=768, role="primary", profile_group="X1", objective="crossed", split_counts=x1_counts))
        rows.append(_row(jid=f"X1-depth_control-s{seed}", stage="X1", arm="depth_control", seed=seed, depends=[f"X1-crossed-s{seed}"], updates=0, role="evaluation", profile_group="X1", objective="depth_supplied", checkpoint_parent=f"X1-crossed-s{seed}", evaluation_only=True, split_counts=x1_counts))
        rows.append(_row(jid=f"X1-exact_solver-s{seed}", stage="X1", arm="exact_solver", seed=seed, depends=[], updates=0, role="evaluation", profile_group="X1-exact", objective="solver", split_counts={"dev": 64, "confirm": 64, "transfer": 64}, evaluation_only=True))

        # --- X2: independent stopping on frozen qualified transitions ---
        x2_counts = {"train": 240, "dev": 320, "confirm": 320, "transfer": 128}
        for arm in ("original", "no_step_frac", "learned_evidence"):
            rows.append(_row(jid=f"X2-{arm}-s{seed}", stage="X2", arm=arm, seed=seed, depends=[f"X1-crossed-s{seed}"], updates=192, role="primary", profile_group="X2", objective=arm, checkpoint_parent=f"X1-crossed-s{seed}", split_counts=x2_counts, allowed_exclusions=["X1_parent_unqualified"]))
        rows.append(_row(jid=f"X2-engineered-s{seed}", stage="X2", arm="engineered", seed=seed, depends=[f"X1-crossed-s{seed}"], updates=0, role="evaluation", profile_group="X2-engineered", objective="public_rule", split_counts={"dev": 320, "confirm": 320, "transfer": 128}, checkpoint_parent=f"X1-crossed-s{seed}", evaluation_only=True, allowed_exclusions=["X1_parent_unqualified"]))

        # --- X3: memory-dependent reasoning ---
        rows.append(_row(jid=f"X3-memory-s{seed}", stage="X3", arm="memory", seed=seed, depends=[f"X1-crossed-s{seed}"], updates=384, role="primary", profile_group="X3", objective="memory_ops", checkpoint_parent=f"X1-crossed-s{seed}", split_counts={"train": 288, "dev": 384, "confirm": 384, "transfer": 192}, allowed_exclusions=["X1_parent_unqualified"]))

        # --- X4: paid information ---
        rows.append(_row(jid=f"X4-voi-s{seed}", stage="X4", arm="voi", seed=seed, depends=[], updates=384, role="primary", profile_group="X4", objective="voi_3x3", checkpoint_parent=None, split_counts={"train": 288, "dev": 384, "confirm": 384, "transfer": 192}, allowed_exclusions=["X1_parent_unqualified"]))

        # --- R1-R3: reader arms ---
        r_counts = {"train": 192, "dev": 96, "confirm": 96, "transfer": 96}
        for arm in ("template", "procedural", "demo"):
            rows.append(_row(jid=f"R1-{arm}-s{seed}", stage="R1", arm=arm, seed=seed, depends=[], updates=512, role="primary", profile_group="R1", objective=arm, split_counts=r_counts))

        # --- F: six matched continual-learning comparisons ---
        f_parent = f"R1-demo-s{seed}"
        for arm in ("ordinary", "cap", "ordinary_replay", "adapter", "adapter_replay", "old_rehearsal"):
            rows.append(_row(jid=f"F-{arm}-s{seed}", stage="F", arm=arm, seed=seed, depends=[f_parent], updates=256, role="primary", profile_group="F", objective=arm, checkpoint_parent=f_parent, split_counts={"train": 240, "dev": 96, "confirm": 96, "transfer": 96}, allowed_exclusions=["F_parent_unqualified"]))

        # --- U: integrated comparisons, gated on development prerequisites ---
        u_deps = [f"{prefix}-s{s}" for s in SEEDS for prefix in
                  ("X1-crossed","X2-learned_evidence","X3-memory","X4-voi","R1-demo","R1-template")]
        rows.append(_row(jid=f"U-modular-s{seed}", stage="U", arm="modular", seed=seed, depends=u_deps, updates=0, role="evaluation", profile_group="U-modular", objective="frozen_modular", checkpoint_parent=f"X3-memory-s{seed}", evaluation_only=True, split_counts={"train": 192, "dev": 192, "confirm": 192, "transfer": 192}, allowed_exclusions=["U_prerequisite_gate_failed"]))
        rows.append(_row(jid=f"U-mono_s3-s{seed}", stage="U", arm="mono_s3", seed=seed, depends=u_deps, updates=768, role="primary", profile_group="U-s3", objective="mono_s3", split_counts={"train": 192, "dev": 192, "confirm": 192, "transfer": 192}))
        rows.append(_row(jid=f"U-mono_s20-s{seed}", stage="U", arm="mono_s20", seed=seed, depends=u_deps, updates=512, role="primary", profile_group="U-s20", objective="mono_s20", split_counts={"train": 192, "dev": 192, "confirm": 192, "transfer": 192}))

        # --- D1/D2: inference-only causal diagnostics on the qualified executor ---
        rows.append(_row(jid=f"D1-state_reset-s{seed}", stage="D1", arm="state_reset", seed=seed, depends=[f"X1-crossed-s{seed}"], updates=0, role="diagnostic", profile_group="D1", objective="state_reset", split_counts={"dev": 320, "confirm": 320, "transfer": 0}, checkpoint_parent=f"X1-crossed-s{seed}", evaluation_only=True, allowed_exclusions=["X1_parent_unqualified", "no_wrong_hops_at_ceiling"]))
        rows.append(_row(jid=f"D2-suffix_twins-s{seed}", stage="D2", arm="suffix_twins", seed=seed, depends=[f"X1-crossed-s{seed}", f"R1-demo-s{seed}"], updates=0, role="diagnostic", profile_group="D2", objective="suffix_twins", split_counts={"dev": 320, "confirm": 320, "transfer": 0}, checkpoint_parent=f"X1-crossed-s{seed}", evaluation_only=True, allowed_exclusions=["X1_parent_unqualified", "no_certified_twin_pairs"]))

        # --- H: historical byte-answering diagnosis (inference-only) ---
        rows.append(_row(jid=f"H-byte_diag-s{seed}", stage="H", arm="byte_diag", seed=seed, depends=[], updates=0, role="diagnostic", profile_group="H", objective="historical_byte", split_counts={"dev": 128, "confirm": 0, "transfer": 0}, evaluation_only=True, allowed_exclusions=["missing_historical_checkpoint"]))

    out = {j["id"]: j for j in rows}
    expected = 29 * len(SEEDS)
    if len(out) != len(rows) or len(out) != expected:
        raise ValueError(f"invalid Y7 registry count: {len(out)} vs {len(rows)} (expected {expected})")
    for j in rows:
        if j["id"] in j["depends"] or any(p not in out for p in j["depends"]):
            raise ValueError(f"invalid dependency in {j['id']}: {j['depends']}")
    _validate_registry(out)
    return out


def _validate_registry(jobs: Mapping[str, Mapping[str, Any]]) -> None:
    for jid, j in jobs.items():
        if j["updates"] and j["evaluation_only"]:
            raise ValueError(f"evaluation-only job has updates: {jid}")
        if not j["updates"] and not j["evaluation_only"] and j["role"] == "primary":
            raise ValueError(f"primary job without training or evaluation flag: {jid}")
        if j["checkpoint_parent"] and j["checkpoint_parent"] not in jobs:
            raise ValueError(f"missing checkpoint parent for {jid}: {j['checkpoint_parent']}")
        if j["role"] == "primary" and not j["updates"] and not j["evaluation_only"]:
            raise ValueError(f"unregistered cost class: {jid}")


REQUIRED_INVESTIGATIONS: dict[str, tuple[str, ...]] = {
    "Y6_distribution_reproducer": ("Y7-0-repro",),
    "donor_custody": ("Y7-0-donor",),
    "X1_transition_arms": ("X1-archived_y6", "X1-frozen_y4", "X1-y6_aliased", "X1-crossed", "X1-depth_control", "X1-exact_solver"),
    "X2_stopping_arms": ("X2-original", "X2-no_step_frac", "X2-learned_evidence", "X2-engineered"),
    "X3_memory_ops": ("X3-memory",),
    "X4_paid_information": ("X4-voi",),
    "R1_reader_arms": ("R1-template", "R1-procedural", "R1-demo"),
    "F_continual_arms": ("F-ordinary", "F-cap", "F-ordinary_replay", "F-adapter", "F-adapter_replay", "F-old_rehearsal"),
    "U_integration_arms": ("U-modular", "U-mono_s3", "U-mono_s20"),
    "D1_state_reset": ("D1-state_reset",),
    "D2_suffix_twins": ("D2-suffix_twins",),
    "H_historical_byte": ("H-byte_diag",),
}


def coverage(jobs: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """Generate the coverage table from executable job definitions and fail on a missing arm."""
    jobs = jobs or registry()
    table: dict[str, Any] = {}
    missing: list[str] = []
    for package, prefixes in REQUIRED_INVESTIGATIONS.items():
        ids = sorted(jid for jid in jobs if any(jid.startswith(p) for p in prefixes))
        if any(f"{prefix}-s{seed}" not in jobs for prefix in prefixes for seed in SEEDS):
            missing.append(package)
        table[package] = {
            "job_ids": ids,
            "job_count": len(ids),
            "stages": sorted({jobs[j]["stage"] for j in ids}),
            "seeds": sorted({int(jobs[j]["seed"]) for j in ids}),
            "training_jobs": sum(1 for j in ids if int(jobs[j]["updates"]) > 0),
            "inference_jobs": sum(1 for j in ids if int(jobs[j]["updates"]) == 0),
        }
    return {
        "schema": "avendi-y7-coverage-v1",
        "complete": not missing,
        "missing_packages": missing,
        "table": table,
        "total_jobs": len(jobs),
        "total_training_jobs": sum(1 for j in jobs.values() if int(j["updates"]) > 0),
        "total_inference_jobs": sum(1 for j in jobs.values() if int(j["updates"]) == 0),
    }


def registry_manifest(jobs: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        jid: {
            "id": j["id"],
            "stage": j["stage"],
            "arm": j["arm"],
            "seed": j["seed"],
            "role": j["role"],
            "depends": list(j["depends"]),
            "updates": j["updates"],
            "split_counts": dict(j["split_counts"]),
            "profile_group": j["profile_group"],
            "objective": j["objective"],
            "checkpoint_parent": j["checkpoint_parent"],
            "allowed_exclusions": list(j["allowed_exclusions"]),
            "evaluation_only": j["evaluation_only"],
            "cost_class": j["cost_class"],
            "question": j["question"],
            "comparator": j["comparator"],
            "decision": j["decision"],
            "saved_artifact": j["saved_artifact"],
            "result_path": j["result_path"],
        }
        for jid, j in sorted(jobs.items())
    }


def split_design_hashes(jobs: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Freeze canonical split definitions BEFORE training without loading confirmation panels."""
    spec = {
        jid: {
            "seed": j["seed"],
            "stage": j["stage"],
            "split_counts": dict(j["split_counts"]),
            "profile_group": j["profile_group"],
            "evaluation_only": j["evaluation_only"],
        }
        for jid, j in sorted(jobs.items())
    }
    return {
        "schema": "avendi-y7-split-design-v1",
        "scorer_version": SCORER_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "confirm_panels_loaded_at_design": False,
        "design_split_sha256": canonical_digest(spec),
        "stage_splits": {
            st: canonical_digest({k: v for k, v in spec.items() if jobs[k]["stage"] == st})
            for st in sorted({j["stage"] for j in jobs.values()})
        },
    }
