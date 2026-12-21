"""VX9.5 · Briareus amended 5-wave registry & full 264-fit reconciliation map.

Preserves `research/v95/registry.json` untouched while reconciling every single one of its
264 original IDs (69 discovery, 42 donors, 54 retention, 12 byte, 75 replication, 12 scale).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from experiments.vx95 import VX95_PROTOCOL_ID
from experiments.vx95.recipes import VX95_RECIPES

WAVES = (
    "wave1_audit_anchors",
    "wave2_briareus_core",
    "wave3_memory_invention",
    "wave4_integration_replication",
    "wave5_open_scale_confirm",
)

WAVE_SEEDS: dict[str, tuple[int, ...]] = {
    "wave1_audit_anchors": (701, 727, 751),
    "wave2_briareus_core": (701, 727, 751),
    "wave3_memory_invention": (601, 617, 643),
    "wave4_integration_replication": (701, 727, 751, 773, 797),
    "wave5_open_scale_confirm": (701, 727, 751),
}

WAVE_DEFAULT_SCALE: dict[str, str] = {
    "wave1_audit_anchors": "S9",
    "wave2_briareus_core": "S9",
    "wave3_memory_invention": "S20",
    "wave4_integration_replication": "S20",
    "wave5_open_scale_confirm": "S50",
}

WAVE_DEPENDENCIES: dict[str, list[str]] = {
    "wave1_audit_anchors": [],
    "wave2_briareus_core": [],
    "wave3_memory_invention": [],
    "wave4_integration_replication": ["wave1_audit_anchors", "wave2_briareus_core", "wave3_memory_invention"],
    "wave5_open_scale_confirm": ["wave4_integration_replication"],
}


def wave_recipes(wave: str) -> list[str]:
    if wave == "wave1_audit_anchors":
        return [r for r, rec in VX95_RECIPES.items() if rec.family in ("R0", "BYTE", "DONOR")]
    if wave == "wave2_briareus_core":
        return [r for r, rec in VX95_RECIPES.items() if rec.family in ("R1", "R2", "R3")]
    if wave == "wave3_memory_invention":
        return [r for r, rec in VX95_RECIPES.items() if rec.family in ("R4", "DG")]
    if wave == "wave4_integration_replication":
        return [r for r, rec in VX95_RECIPES.items() if rec.family == "R5"]
    if wave == "wave5_open_scale_confirm":
        # Default placeholder slots; actual winners are dynamically chosen by selection.py!
        return ["r0_pref_plus", "r1_shared", "r3_pointer", "r5_integrated_joint", "dg_gated"]
    raise ValueError(f"Unknown VX9.5 wave: {wave!r}")


def build_wave_jobs(wave: str, *, tiny: bool = False) -> dict[str, dict[str, Any]]:
    if wave not in WAVES:
        raise ValueError(f"Unknown VX9.5 wave: {wave!r}")
    seeds = WAVE_SEEDS[wave][:1] if tiny else WAVE_SEEDS[wave]
    scale = "tiny" if tiny else WAVE_DEFAULT_SCALE[wave]
    jobs: dict[str, dict[str, Any]] = {}
    for rid in wave_recipes(wave):
        rec = VX95_RECIPES[rid]
        for seed in seeds:
            job_id = f"{wave}-{rid}-{seed}"
            base_steps = {
                "S9": rec.default_updates_s9,
                "S20": rec.default_updates_s20,
                "S50": rec.default_updates_s50,
                "tiny": 4,
            }[scale]
            jobs[job_id] = {
                "id": job_id,
                "protocol_id": VX95_PROTOCOL_ID,
                "wave": wave,
                "recipe_id": rid,
                "family": rec.family,
                "seed": seed,
                "scale": scale,
                "updates": base_steps,
                "batch": 2 if tiny else rec.batch_size,
                "lr": rec.lr,
                "optimizer": rec.optimizer,
                "memory_policy": rec.memory_policy,
                "replay_policy": rec.replay_policy,
                "is_control": rec.is_control,
                "is_invention": rec.is_invention,
                "tiny": tiny,
                "depends_on_waves": list(WAVE_DEPENDENCIES[wave]),
                "estimated_minutes_t4": 0.2 if tiny else (12.0 if scale == "S9" else (28.0 if scale == "S20" else 75.0)),
            }
    return jobs


def build_full_registry(*, tiny: bool = False) -> dict[str, Any]:
    waves_out = {w: build_wave_jobs(w, tiny=tiny) for w in WAVES}
    counts = {w: len(j) for w, j in waves_out.items()}
    return {
        "schema": "elendil-vx95-registry-v1",
        "protocol_id": VX95_PROTOCOL_ID,
        "legacy_s50_billion_retraining": False,
        "open_scale_qualification": True,
        "counts_by_wave": counts,
        "total_jobs": sum(counts.values()),
        "waves": waves_out,
    }


def _map_original_job(volume: str, job_id: str, spec: dict[str, Any]) -> dict[str, Any]:
    arm = str(spec.get("arm", ""))
    seed = spec.get("seed")
    if volume == "discovery":
        direct_map = {
            "hybrid": ("retained", "r1_shared", "Mapped to R1 shared execution anchor."),
            "shared": ("revised", "r1_shared", "Combined with P-Ref+ reader under common contract."),
            "registers": ("combined_operationally", "r1_shared", "Register bank integrated into R1 executor."),
            "unstructured": ("retained", "r1_terminal_ctrl", "Preserved as matched non-iterative control."),
            "dependency": ("revised", "r2_rel_pre", "Upgraded with R-Ref directed messages & edge-perm falsifiers."),
            "hybrid_first": ("deferred", "r1_shared", "First-error supervision deferred pending R1 base screen."),
            "hybrid_random": ("deferred", "r1_shared", "Random-step supervision deferred pending R1 base screen."),
            "hybrid_fixed": ("superseded", "r1_shared", "Replaced by independent layout/length ladder panel."),
            "raw_content": ("retained", "r0_pref_plus", "Preserved as raw reader anchor & open-scale eligible."),
            "raw_relative": ("retained", "r0_r_ref", "Preserved as relative-address control."),
            "raw_sham": ("revised", "r2_rel_permuted", "Replaced by edge-permuted relational falsifier."),
            "raw_fixed": ("superseded", "r1_shared", "Replaced by independent layout/length ladder panel."),
            "demo_pointer": ("revised", "r3_pointer", "Promoted into open-scale eligible R3 pointer."),
            "demo_pointer_sham": ("retained", "r3_n07_sham", "Preserved as sham routing control."),
            "demo_pool": ("combined_operationally", "r3_raw_pair_supplied", "Pooled pair encoder consolidated in R3."),
            "demo_pair": ("retained", "r3_raw_pair_supplied", "Preserved as raw pair induction control."),
            "demo_center": ("retained", "r3_center_supplied", "Preserved as centered displacement bank."),
            "demo_kernel": ("retained", "r3_diff_supplied", "Preserved as difference-feature induction control."),
            "demo_unpaired": ("retained", "r3_center_unpaired", "Preserved as unpaired demo ablation."),
            "demo_shuffled": ("retained", "r3_center_shuffled", "Preserved as shuffled demo ablation."),
            "demo_kernel_first": ("deferred", "r3_diff_supplied", "Deferred pending R3 encoder screen."),
            "demo_kernel_random": ("deferred", "r3_diff_supplied", "Deferred pending R3 encoder screen."),
            "demo_direct": ("retained", "r3_direct_supplied", "Preserved as direct neural update rival."),
        }
        status, rep, reason = direct_map.get(arm, ("retained", "r1_shared", "Mapped to VX9.5 R1."))
        return {
            "original_id": job_id,
            "original_volume": volume,
            "original_arm": arm,
            "seed": seed,
            "status": status,
            "reason": reason,
            "replacement_ids": [f"wave2_briareus_core-{rep}-{seed}" if rep.startswith(("r1", "r2", "r3")) else f"wave1_audit_anchors-{rep}-{seed}"],
        }
    if volume == "donors":
        if "triplet" in arm:
            rep = "r0_x9_triplet"
        elif "muon" in arm:
            rep = "donor_pool_curated_muon_v3" if "curator" in arm else "donor_pool_permuted_muon_v3"
        elif "broad" in arm:
            rep = "donor_pool_fresh_adamw"
        elif "fresh" in arm:
            rep = "donor_pool_permuted_adamw"
        elif arm.startswith("x4_"):
            rep = "r0_plain_core"
        else:
            rep = "donor_pool_curated_adamw"
        return {
            "original_id": job_id,
            "original_volume": volume,
            "original_arm": arm,
            "seed": seed,
            "status": "revised",
            "reason": "Separated curation vs ordering over matched candidate pool and explicit optimizer receipts.",
            "replacement_ids": [f"wave1_audit_anchors-{rep}-{seed}"],
        }
    if volume == "retention":
        order = "ab" if arm.startswith("ab_") else "ba"
        op_mode = "noreplay" if "op0" in arm else "primreplay"
        return {
            "original_id": job_id,
            "original_volume": volume,
            "original_arm": arm,
            "seed": seed,
            "status": "revised",
            "reason": "Upgraded to cross {none, DSR-N09, CSB-GSNP} x {noreplay, primreplay} in A->B and B->A + Briareus-DG.",
            "replacement_ids": [
                f"wave3_memory_invention-r4_{order}_none_{op_mode}-{seed}",
                f"wave3_memory_invention-r4_{order}_dsr_n09_{op_mode}-{seed}",
                f"wave3_memory_invention-r4_{order}_csb_gsnp_{op_mode}-{seed}",
            ],
        }
    if volume == "byte":
        rep = f"byte_{arm}" if f"byte_{arm}" in VX95_RECIPES else "byte_plain_low"
        return {
            "original_id": job_id,
            "original_volume": volume,
            "original_arm": arm,
            "seed": seed,
            "status": "retained",
            "reason": "Retained and completed missing 2x2 factorial cell byte_plain_low.",
            "replacement_ids": [f"wave1_audit_anchors-{rep}-{seed}"],
        }
    if volume == "replication":
        return {
            "original_id": job_id,
            "original_volume": volume,
            "original_arm": arm,
            "seed": seed,
            "status": "gated",
            "reason": "Gated on Wave 1-3 development evidence; 5-seed replication preserved for dynamically selected finalists.",
            "replacement_ids": [f"wave4_integration_replication-r5_integrated_joint-{seed}"],
        }
    # scale
    return {
        "original_id": job_id,
        "original_volume": volume,
        "original_arm": arm,
        "seed": seed,
        "status": "gated",
        "reason": "Original 4-arm whitelist replaced by executable open selection function (retaining original contrast checks).",
        "replacement_ids": [f"wave5_open_scale_confirm-r5_integrated_joint-{seed}"],
    }


def build_old_to_new_map(orig_registry_path: str | Path = "research/v95/registry.json") -> dict[str, Any]:
    orig = json.loads(Path(orig_registry_path).read_text(encoding="utf-8"))
    entries: list[dict[str, Any]] = []
    for volume, jobs in orig.items():
        for job_id, spec in jobs.items():
            entries.append(_map_original_job(volume, job_id, spec))
    counts_by_status: dict[str, int] = {}
    for e in entries:
        counts_by_status[e["status"]] = counts_by_status.get(e["status"], 0) + 1
    return {
        "schema": "elendil-vx95-old-to-new-registry-map-v1",
        "protocol_id": VX95_PROTOCOL_ID,
        "original_total_fits": len(entries),
        "counts_by_status": dict(sorted(counts_by_status.items())),
        "entries": entries,
    }


def main() -> None:
    out_dir = Path("research/vx95")
    out_dir.mkdir(parents=True, exist_ok=True)
    reg = build_full_registry(tiny=False)
    (out_dir / "VX95_REGISTRY.json").write_text(json.dumps(reg, indent=2), encoding="utf-8")
    mapping = build_old_to_new_map("research/v95/registry.json")
    (out_dir / "OLD_TO_NEW_REGISTRY_MAP.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    print(f"Wrote VX95_REGISTRY.json (total_jobs={reg['total_jobs']})")
    print(f"Wrote OLD_TO_NEW_REGISTRY_MAP.json (mapped={mapping['original_total_fits']}, statuses={mapping['counts_by_status']})")


if __name__ == "__main__":
    main()
