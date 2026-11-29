"""Avendi V8-Y6 60-job campaign ledger, split hashes, and dependency graph."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

SEEDS: tuple[int, ...] = (7, 19, 41)
SCORER_VERSION = "avendi_y6_scorer_v1"
MAX_WORKING_BYTES = int(19.5 * (1024**3))


def encode_json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def canonical_digest(value: Any) -> str:
    return hashlib.sha256(encode_json_bytes(value)).hexdigest()


def registry() -> dict[str, dict[str, Any]]:
    """Build the uncompressed 60-job Y6 campaign DAG (Y5.5 closure + Avendi-6 unified cognitive architecture)."""
    rows: list[dict[str, Any]] = []

    # Part I (~20%): Y55-C (12 jobs) & Y55-Bridge (3 diagnostic jobs)
    for seed in SEEDS:
        parent_ep = f"Y55-C-parent_ep-s{seed}"
        rows.append(
            {
                "id": parent_ep,
                "stage": "Y55-C",
                "arm": "parent_ep",
                "seed": seed,
                "depends": [],
                "updates": 512,
                "role": "primary",
                "profile_group": "Y55-C",
                "objective": "endpoint_only",
                "checkpoint_parent": None,
                "split_counts": {"train": 1024, "dev": 256, "confirm": 256, "transfer": 256},
                "allowed_exclusions": [],
            }
        )
        for arm in ("ordinary", "iit", "sham"):
            rows.append(
                {
                    "id": f"Y55-C-{arm}-s{seed}",
                    "stage": "Y55-C",
                    "arm": arm,
                    "seed": seed,
                    "depends": [parent_ep],
                    "updates": 512,
                    "role": "primary",
                    "profile_group": "Y55-C",
                    "objective": arm,
                    "checkpoint_parent": parent_ep,
                    "split_counts": {"train": 1024, "dev": 512, "confirm": 512, "transfer": 512},
                    "allowed_exclusions": ["Y55C_insufficient_headroom"],
                }
            )
        rows.append(
            {
                "id": f"Y55-Bridge-s{seed}",
                "stage": "Y55-Bridge",
                "arm": "bridge",
                "seed": seed,
                "depends": [],
                "updates": 0,
                "role": "diagnostic",
                "profile_group": "Y55-Bridge",
                "objective": "frozen_replay",
                "checkpoint_parent": f"A-pointer-s{seed}",
                "split_counts": {"dev": 128, "confirm": 0, "transfer": 0},
                "allowed_exclusions": ["optional_y4_y5_archive_missing"],
            }
        )

    # Part II (~80%): Y6-R (9 jobs), Y55-F (9 jobs), Y6-X (12 jobs), Y6-U (15 jobs)
    for seed in SEEDS:
        for arm in ("fixed3", "procedural", "procedural_sham"):
            rows.append(
                {
                    "id": f"Y6-R-{arm}-s{seed}",
                    "stage": "Y6-R",
                    "arm": arm,
                    "seed": seed,
                    "depends": [],
                    "updates": 1024,
                    "role": "primary",
                    "profile_group": "Y6-R",
                    "objective": "sham" if "sham" in arm else "reader",
                    "checkpoint_parent": None,
                    "split_counts": {"train": 128, "dev": 16, "confirm": 16, "transfer": 16},
                    "allowed_exclusions": [],
                }
            )
        r_parent = f"Y6-R-procedural-s{seed}"
        for arm in ("new", "new_cap", "old_control"):
            rows.append(
                {
                    "id": f"Y55-F-{arm}-s{seed}",
                    "stage": "Y55-F",
                    "arm": arm,
                    "seed": seed,
                    "depends": [r_parent],
                    "updates": 512,
                    "role": "primary",
                    "profile_group": "Y55-F",
                    "objective": arm,
                    "checkpoint_parent": r_parent,
                    "split_counts": {"train": 128, "dev": 16, "confirm": 16, "transfer": 16},
                    "allowed_exclusions": ["F_parent_unqualified"],
                }
            )
        for arm in ("cat_halt", "cont_halt", "dense_halt", "cat_sham"):
            rows.append(
                {
                    "id": f"Y6-X-{arm}-s{seed}",
                    "stage": "Y6-X",
                    "arm": arm,
                    "seed": seed,
                    "depends": [],
                    "updates": 1024,
                    "role": "primary",
                    "profile_group": "Y6-X",
                    "objective": "sham" if "sham" in arm else arm,
                    "checkpoint_parent": None,
                    "split_counts": {"train": 96, "dev": 64, "confirm": 64, "transfer": 64},
                    "allowed_exclusions": [],
                }
            )
        u_specs = [
            ("avendi6_cat", [f"Y6-R-procedural-s{seed}", f"Y6-X-cat_halt-s{seed}"], 1024, "Y6-U-unified"),
            ("avendi6_cont", [f"Y6-R-procedural-s{seed}", f"Y6-X-cont_halt-s{seed}"], 1024, "Y6-U-unified"),
            ("avendi6_sham", [f"Y6-R-procedural_sham-s{seed}", f"Y6-X-cat_sham-s{seed}"], 1024, "Y6-U-unified"),
            ("mono_s3", [], 1536, "Y6-U-s3"),
            ("mono_s20", [], 1024, "Y6-U-s20"),
        ]
        for arm, deps, upd, pgroup in u_specs:
            rows.append(
                {
                    "id": f"Y6-U-{arm}-s{seed}",
                    "stage": "Y6-U",
                    "arm": arm,
                    "seed": seed,
                    "depends": deps,
                    "updates": upd,
                    "role": "primary",
                    "profile_group": pgroup,
                    "objective": "sham" if "sham" in arm else arm,
                    "checkpoint_parent": deps[0] if deps else None,
                    "split_counts": {"train": 96, "dev": 48, "confirm": 48, "transfer": 48},
                    "allowed_exclusions": [],
                }
            )

    out = {j["id"]: j for j in rows}
    if len(out) != len(rows) or len(out) != 60:
        raise ValueError(f"invalid Y6 registry count: {len(out)} vs {len(rows)}")
    for j in rows:
        if j["id"] in j["depends"] or any(p not in out for p in j["depends"]):
            raise ValueError(f"invalid dependency in {j['id']}: {j['depends']}")
    return out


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
        }
        for jid, j in sorted(jobs.items())
    }
    return {
        "scorer_version": SCORER_VERSION,
        "confirm_panels_loaded_at_design": False,
        "design_split_sha256": canonical_digest(spec),
        "stage_splits": {
            st: canonical_digest({k: v for k, v in spec.items() if v["stage"] == st})
            for st in sorted({j["stage"] for j in jobs.values()})
        },
    }
