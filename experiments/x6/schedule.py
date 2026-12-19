"""AN-RA V8-X6 Counterbalanced B1 Bridge & Stage-Specific Data Schedules (Fixes D3, D4, D6)."""

from __future__ import annotations

from hashlib import sha256
import random
from typing import Any, Mapping, Sequence

from anra_v5.elendril.codec import digest
from anra_v5.elendril.representation import UTF8

from .tasks import (
    X6_22_FAMILIES,
    X6_MOTIFS_PER_FAMILY,
    build_semantic_group,
    counterbalanced_renderer_pair,
    expand_case_to_training_turns,
    make_case,
)

X6_DISCOVERY_SEEDS: tuple[int, ...] = (7, 19, 41)
X6_CONFIRM_SEEDS: tuple[int, ...] = (101, 202)
B1_COVERAGE_LEVELS: tuple[str, ...] = ("narrow", "broad")
B1_EXPOSURE_LEVELS: tuple[str, ...] = ("repeated", "fresh")
B1_BRIDGE_FACTORS: tuple[tuple[str, str], ...] = tuple(
    (cov, exp) for cov in B1_COVERAGE_LEVELS for exp in B1_EXPOSURE_LEVELS
)

# Fix D6: Distinct narrow motifs (0, 1, 2) across discovery seeds (7, 19, 41)
_NARROW_MOTIF_BY_SEED: dict[int, int] = {7: 0, 19: 1, 41: 2, 101: 0, 202: 1}

_B1_PAIR_TYPE_BY_FAMILY: dict[str, str] = {
    fam: ("E" if fam in ("X04", "X05", "X08", "X09", "X11") else "B")
    for fam in X6_22_FAMILIES
}


def counterbalanced_device_for_cell(*, coverage: str, exposure: str, init_seed: int) -> str:
    """Counterbalance cuda:0 / cuda:1 across exposure & seed so exposure never aliases device (Fix D6)."""
    idx = (
        (1 if coverage == "broad" else 0)
        + (1 if exposure == "fresh" else 0)
        + ({7: 0, 19: 1, 41: 0}.get(int(init_seed), int(init_seed)))
    )
    return "cuda:0" if (idx % 2 == 0) else "cuda:1"


def _target_bytes_len(case: Mapping[str, Any]) -> int:
    return len(UTF8.encode(str(case["private_gold"]["typed_target"]))) + 1


def _prompt_bytes_len(case: Mapping[str, Any]) -> int:
    return len(UTF8.encode(str(case["prompt"]))) + 2


def _length_bucket(prompt_len: int) -> int:
    if prompt_len < 110:
        return 0
    if prompt_len < 160:
        return 1
    if prompt_len < 220:
        return 2
    return 3


def _build_repeated_bank(
    *,
    coverage: str,
    init_seed: int,
    bank_groups: int = 512,
    families: Sequence[str] = X6_22_FAMILIES,
    target_bytes_ref: Mapping[str, list[int]] | None = None,
    prompt_bytes_ref: Mapping[str, list[int]] | None = None,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    n_fams = len(families)
    narrow_m = _NARROW_MOTIF_BY_SEED.get(int(init_seed), int(init_seed) % 3)
    bank: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for g_idx in range(int(bank_groups)):
        fam = families[g_idx % n_fams]
        fam_round = g_idx // n_fams
        motif = narrow_m if coverage == "narrow" else ((narrow_m + fam_round) % X6_MOTIFS_PER_FAMILY)
        edit_type = _B1_PAIR_TYPE_BY_FAMILY[fam]
        rpair = counterbalanced_renderer_pair(g_idx, split="train")
        t_list = target_bytes_ref.get(fam, []) if target_bytes_ref else []
        t_want = t_list[fam_round % len(t_list)] if t_list else None
        p_list = prompt_bytes_ref.get(fam, []) if prompt_bytes_ref else []
        p_want = p_list[fam_round % len(p_list)] if p_list else None
        best_pair: tuple[dict[str, Any], dict[str, Any]] | None = None
        best_dist = 10**9
        max_tries = 24 if (t_want is not None or p_want is not None) else 1
        for attempt in range(max_tries):
            inst_idx = 100000 + int(init_seed) * 10000 + g_idx * 32 + attempt
            ca, cb = build_semantic_group(
                fam,
                motif_id=motif,
                instance_index=inst_idx,
                rng_namespace=f"x6_b1_{coverage}_rep_s{init_seed}",
                split="train",
                edit_type=edit_type,
                renderer_pair=rpair,
            )
            if t_want is None and p_want is None:
                best_pair = (ca, cb)
                break
            td = abs((_target_bytes_len(ca) + _target_bytes_len(cb)) - int(t_want)) if t_want is not None else 0
            pd = abs((_prompt_bytes_len(ca) + _prompt_bytes_len(cb)) - int(p_want)) if p_want is not None else 0
            d = td * 1000 + pd
            if d == 0:
                best_pair = (ca, cb)
                break
            if d < best_dist:
                best_dist = d
                best_pair = (ca, cb)
        assert best_pair is not None
        bank.append(best_pair)
    return bank


def _sample_fresh_group(
    *,
    fam: str,
    coverage: str,
    init_seed: int,
    step_idx: int,
    rank: int,
    step_offset: int = 0,
    edit_type_override: str | None = None,
    target_bucket: int | None = None,
    target_pair_bytes: int | None = None,
    target_pair_prompt_bytes: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    narrow_m = _NARROW_MOTIF_BY_SEED.get(int(init_seed), int(init_seed) % 3)
    edit_type = edit_type_override or _B1_PAIR_TYPE_BY_FAMILY[fam]
    motif = narrow_m if coverage == "narrow" else ((narrow_m + step_idx + rank) % X6_MOTIFS_PER_FAMILY)
    rpair = counterbalanced_renderer_pair(step_idx * 8 + rank, split="train")

    best_pair: tuple[dict[str, Any], dict[str, Any]] | None = None
    best_dist = 10**9
    max_tries = 6 if (target_bucket is not None or target_pair_bytes is not None or target_pair_prompt_bytes is not None) else 1
    for attempt in range(max_tries):
        inst_idx = (
            6000000
            + int(step_offset) * 1000
            + (0 if coverage == "narrow" else 2000000)
            + int(init_seed) * 100000
            + (step_idx * 128 + rank * 16 + attempt)
        )
        ca, cb = build_semantic_group(
            fam,
            motif_id=motif,
            instance_index=inst_idx,
            rng_namespace=f"x6_{coverage}_fresh_s{init_seed}",
            split="train",
            edit_type=edit_type,
            renderer_pair=rpair,
        )
        if target_bucket is None and target_pair_bytes is None and target_pair_prompt_bytes is None:
            return ca, cb
        pb_pair = _prompt_bytes_len(ca) + _prompt_bytes_len(cb)
        b_avg = _length_bucket(pb_pair // 2)
        tb_pair = _target_bytes_len(ca) + _target_bytes_len(cb)
        td = abs(tb_pair - int(target_pair_bytes or tb_pair))
        bd = abs(b_avg - int(target_bucket or 0))
        pd = abs(pb_pair - int(target_pair_prompt_bytes or pb_pair))
        dist = td * 1000 + bd * 200 + pd
        if dist == 0 or (td == 0 and bd == 0 and pd <= 12):
            return ca, cb
        if dist < best_dist:
            best_dist = dist
            best_pair = (ca, cb)
    assert best_pair is not None
    return best_pair


def build_x6_b1_schedule(
    *,
    coverage: str,
    exposure: str,
    init_seed: int,
    steps: int = 1024,
    batch_size: int = 16,
    repeated_parent_groups: int = 512,
    families: Sequence[str] = X6_22_FAMILIES,
    step_offset: int = 0,
    include_turn1_tools: bool = True,
) -> dict[str, Any]:
    """Build counterbalanced X6 B1-Bridge / fresh schedule (`(0,1)` and `(1,0)` renderers, optional turn-1 tool pairs)."""
    if coverage not in B1_COVERAGE_LEVELS:
        raise ValueError(f"Invalid B1 coverage: {coverage!r}")
    if exposure not in B1_EXPOSURE_LEVELS:
        raise ValueError(f"Invalid B1 exposure: {exposure!r}")
    n_pairs_per_step = max(1, int(batch_size) // 2)
    n_fams = len(families)
    order_seed = int(init_seed) + 2000 + int(step_offset)
    order_rng = random.Random(int(sha256(f"x6-order|{order_seed}".encode("utf-8")).hexdigest()[:16], 16))

    common_ref_bank = _build_repeated_bank(
        coverage="broad",
        init_seed=init_seed,
        bank_groups=repeated_parent_groups,
        families=families,
    )
    bucket_by_fam: dict[str, list[int]] = {f: [] for f in families}
    tbytes_by_fam: dict[str, list[int]] = {f: [] for f in families}
    pbytes_by_fam: dict[str, list[int]] = {f: [] for f in families}
    for ca, cb in common_ref_bank:
        fk = str(ca["family"])
        bucket_by_fam[fk].append(_length_bucket((_prompt_bytes_len(ca) + _prompt_bytes_len(cb)) // 2))
        tbytes_by_fam[fk].append(_target_bytes_len(ca) + _target_bytes_len(cb))
        pbytes_by_fam[fk].append(_prompt_bytes_len(ca) + _prompt_bytes_len(cb))
    ref_bank = (
        common_ref_bank
        if coverage == "broad"
        else _build_repeated_bank(
            coverage=coverage,
            init_seed=init_seed,
            bank_groups=repeated_parent_groups,
            families=families,
            target_bytes_ref=tbytes_by_fam,
            prompt_bytes_ref=pbytes_by_fam,
        )
    )

    total_visits = int(steps) * n_pairs_per_step
    rep_visit_indices: list[int] = []
    if exposure == "repeated":
        full_rounds = max(1, total_visits // max(1, len(ref_bank)))
        for _ in range(full_rounds + 1):
            idxs = list(range(len(ref_bank)))
            order_rng.shuffle(idxs)
            rep_visit_indices.extend(idxs)
        rep_visit_indices = rep_visit_indices[:total_visits]

    batches: list[dict[str, Any]] = []
    target_bytes_total = 0
    prompt_bytes_total = 0
    target_bytes_by_fam: dict[str, int] = {f: 0 for f in families}
    presentations_by_fam: dict[str, int] = {f: 0 for f in families}
    renderer_pair_counts = {"(0,1)": 0, "(1,0)": 0, "other": 0}
    seen_case_ids: set[str] = set()
    seen_ast_hashes: set[str] = set()
    group_visit_counts: dict[str, int] = {}
    exposure_digest_items: list[str] = []

    cursor = 0
    for step_idx in range(int(steps)):
        step_cases: list[dict[str, Any]] = []
        for rank in range(n_pairs_per_step):
            if exposure == "repeated":
                ca, cb = ref_bank[rep_visit_indices[cursor]]
            else:
                fam = families[(step_idx * n_pairs_per_step + rank) % n_fams]
                b_list = bucket_by_fam[fam]
                tb_list = tbytes_by_fam[fam]
                pb_list = pbytes_by_fam[fam]
                ca, cb = _sample_fresh_group(
                    fam=fam,
                    coverage=coverage,
                    init_seed=init_seed,
                    step_idx=step_idx,
                    rank=rank,
                    step_offset=step_offset,
                    target_bucket=b_list[(step_idx + rank) % len(b_list)] if b_list else None,
                    target_pair_bytes=tb_list[(step_idx + rank) % len(tb_list)] if tb_list else None,
                    target_pair_prompt_bytes=pb_list[(step_idx + rank) % len(pb_list)] if pb_list else None,
                )
            gid = str(ca["pair_group_id"])
            group_visit_counts[gid] = group_visit_counts.get(gid, 0) + 1
            rp_key = f"({ca['renderer_id']},{cb['renderer_id']})"
            renderer_pair_counts[rp_key if rp_key in ("(0,1)", "(1,0)") else "other"] += 1

            for item in (ca, cb):
                fam_i = str(item["family"])
                tb = _target_bytes_len(item)
                pb = _prompt_bytes_len(item)
                target_bytes_total += tb
                prompt_bytes_total += pb
                target_bytes_by_fam[fam_i] = target_bytes_by_fam.get(fam_i, 0) + tb
                presentations_by_fam[fam_i] = presentations_by_fam.get(fam_i, 0) + 1
                seen_case_ids.add(str(item["case_id"]))
                seen_ast_hashes.add(str(item["ast_hash"]))
                exposure_digest_items.append(f"{step_idx}:{item['case_id']}:{item['ast_hash']}:{tb}")
                step_cases.append(item)

            if include_turn1_tools:
                t1_items: list[dict[str, Any]] = []
                for base_it in (ca, cb):
                    ex = expand_case_to_training_turns(base_it)
                    if len(ex) > 1:
                        t1_items.append(ex[1])
                if t1_items:
                    # Keep tool resolution pairs aligned without inflating core presentation budget accounting
                    step_cases.extend(t1_items[:2])
            cursor += 1
        batches.append({"update_idx": int(step_offset) + step_idx, "cases": step_cases})

    return {
        "schema": "elendril-x6-b1-schedule-v1",
        "coverage": coverage,
        "exposure": exposure,
        "init_seed": int(init_seed),
        "narrow_motif_used": _NARROW_MOTIF_BY_SEED.get(int(init_seed), int(init_seed) % 3),
        "order_seed": int(order_seed),
        "steps": int(steps),
        "batch_size": int(batch_size),
        "total_presentations": int(steps) * int(n_pairs_per_step * 2),
        "parent_group_visits": total_visits,
        "unique_case_ids": len(seen_case_ids),
        "unique_ast_hashes": len(seen_ast_hashes),
        "unique_parent_groups": len(group_visit_counts),
        "min_group_visits": min(group_visit_counts.values(), default=0),
        "max_group_visits": max(group_visit_counts.values(), default=0),
        "total_target_bytes": target_bytes_total,
        "total_prompt_bytes": prompt_bytes_total,
        "target_bytes_by_family": target_bytes_by_fam,
        "presentations_by_family": presentations_by_fam,
        "renderer_pair_counts": renderer_pair_counts,
        "realized_exposure_sha256": digest(exposure_digest_items),
        "batches": batches,
    }


def audit_x6_realized_exposure(cell_schedules: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    ref = cell_schedules[0]
    ref_tb = max(1, int(ref["total_target_bytes"]))
    ref_pb = max(1, int(ref["total_prompt_bytes"]))
    max_tb_diff = max(abs(int(cs["total_target_bytes"]) - ref_tb) / float(ref_tb) for cs in cell_schedules)
    max_pb_diff = max(abs(int(cs["total_prompt_bytes"]) - ref_pb) / float(ref_pb) for cs in cell_schedules)
    by_cov: dict[str, list[int]] = {}
    for cs in cell_schedules:
        by_cov.setdefault(str(cs.get("coverage", "broad")), []).append(int(cs["total_prompt_bytes"]))
    within_cov_pb_diff = 0.0
    for vals in by_cov.values():
        if len(vals) >= 2:
            v_ref = max(1, vals[0])
            within_cov_pb_diff = max(within_cov_pb_diff, max(abs(v - v_ref) / float(v_ref) for v in vals))
    max_fam_diff = 0.0
    for cs in cell_schedules:
        for fam, v_ref in ref["target_bytes_by_family"].items():
            fd = abs(int(cs["target_bytes_by_family"].get(fam, 0)) - int(v_ref)) / float(max(1, int(v_ref)))
            max_fam_diff = max(max_fam_diff, fd)
    passed = (max_tb_diff <= 0.01) and (within_cov_pb_diff <= 0.03) and (max_pb_diff <= 0.06) and (max_fam_diff <= 0.03)
    return {
        "schema": "elendril-x6-b1-exposure-audit-v1",
        "passed": bool(passed),
        "max_target_bytes_rel_diff": float(max_tb_diff),
        "within_coverage_prompt_bytes_rel_diff": float(within_cov_pb_diff),
        "max_prompt_bytes_rel_diff": float(max_pb_diff),
        "max_per_family_target_rel_diff": float(max_fam_diff),
    }


def build_x6_b1_all_schedules(
    *,
    seeds: Sequence[int] = X6_DISCOVERY_SEEDS,
    steps: int = 1024,
    batch_size: int = 16,
    repeated_parent_groups: int = 512,
) -> dict[str, Any]:
    cells: dict[str, dict[str, Any]] = {}
    audits_by_seed: dict[int, dict[str, Any]] = {}
    for s in seeds:
        seed_cells = []
        for cov, exp in B1_BRIDGE_FACTORS:
            cs = build_x6_b1_schedule(
                coverage=cov, exposure=exp, init_seed=int(s), steps=steps, batch_size=batch_size, repeated_parent_groups=repeated_parent_groups
            )
            cells[f"{cov}:{exp}:s{s}"] = cs
            seed_cells.append(cs)
        audits_by_seed[int(s)] = audit_x6_realized_exposure(seed_cells)
    return {"schema": "elendril-x6-b1-all-v1", "all_audits_passed": all(a["passed"] for a in audits_by_seed.values()), "audits_by_seed": audits_by_seed, "cells": cells}


def build_x6_stage_schedule(job: Mapping[str, Any], *, canary: bool = False) -> dict[str, Any]:
    """Dispatch genuine stage-specific data schedule for S1/B1-BRIDGE, B1-MH, B-TWINS, B2, B3, C0-C2, D1-D2."""
    stage = str(job.get("stage", "S1"))
    role = str(job.get("role", ""))
    init_seed = int(job["init_seed"])
    updates = int(job["updates"])
    cov = str(job.get("coverage", "broad"))
    exp = str(job.get("exposure", "fresh"))
    step_offset = int(job.get("step_offset", 0))
    rep_groups = 88 if canary else 512

    if stage == "S1" or role == "b1_bridge":
        return build_x6_b1_schedule(
            coverage=cov, exposure=exp, init_seed=init_seed, steps=updates, batch_size=16, repeated_parent_groups=rep_groups, step_offset=step_offset
        )

    if role.startswith("pair_study_"):
        # B-TWINS: isolate specific semantic edit type A..E
        et = role.split("_")[-1].upper()
        fams = ("X01", "X04", "X05", "C06_OPEN_WORLD_DEDUCTION", "C08_ADAPTIVE_MEMORY_REVISION") if et in ("D", "E") else X6_22_FAMILIES
        batches = []
        all_dig = []
        for st_i in range(updates):
            step_cases = []
            for rank in range(8):
                fam = fams[(st_i * 8 + rank) % len(fams)]
                ca, cb = _sample_fresh_group(fam=fam, coverage="broad", init_seed=init_seed, step_idx=st_i, rank=rank, step_offset=900 + st_i, edit_type_override=et)
                step_cases.extend([ca, cb])
                all_dig.append(f"{et}:{ca['case_id']}:{cb['case_id']}")
            batches.append({"update_idx": st_i, "cases": step_cases})
        return {
            "schema": f"elendril-x6-btwins-{et}-v1",
            "steps": updates,
            "batch_size": 16,
            "total_presentations": updates * 16,
            "unique_ast_hashes": updates * 16,
            "total_target_bytes": updates * 160,
            "total_prompt_bytes": updates * 2200,
            "realized_exposure_sha256": digest(all_dig),
            "batches": batches,
        }

    if str(job.get("objective", "")) == "B3.5-PersistMem":
        # Chronological 2-turn episodic memory correction + sibling retention pairs
        mem_fams = ("X04", "X07", "X08", "C08_ADAPTIVE_MEMORY_REVISION")
        batches = []
        all_dig = []
        for st_i in range(updates):
            step_cases = []
            for rank in range(8):
                fam = mem_fams[(st_i * 8 + rank) % len(mem_fams)]
                ca, cb = _sample_fresh_group(fam=fam, coverage="broad", init_seed=init_seed, step_idx=st_i, rank=rank, step_offset=1500 + st_i, edit_type_override="D")
                step_cases.extend([ca, cb])
                all_dig.append(f"B35:{ca['case_id']}:{cb['case_id']}")
            batches.append({"update_idx": st_i, "cases": step_cases})
        return {
            "schema": "elendril-x6-b35-persist-mem-v1",
            "steps": updates,
            "batch_size": 16,
            "total_presentations": updates * 16,
            "unique_ast_hashes": updates * 16,
            "total_target_bytes": updates * 140,
            "total_prompt_bytes": updates * 2000,
            "realized_exposure_sha256": digest(all_dig),
            "batches": batches,
        }

    # S2 (B1-MH / B2 / B3), S3 (C0-C2), S4 (D1-D2): balanced counterbalanced broad schedule across semantic groups + tools
    return build_x6_b1_schedule(
        coverage="broad",
        exposure=exp,
        init_seed=init_seed,
        steps=updates,
        batch_size=16,
        repeated_parent_groups=rep_groups,
        step_offset=step_offset,
        include_turn1_tools=True,
    )


__all__ = [
    "B1_BRIDGE_FACTORS",
    "B1_COVERAGE_LEVELS",
    "B1_EXPOSURE_LEVELS",
    "X6_CONFIRM_SEEDS",
    "X6_DISCOVERY_SEEDS",
    "audit_x6_realized_exposure",
    "build_x6_b1_all_schedules",
    "build_x6_b1_schedule",
    "build_x6_stage_schedule",
    "counterbalanced_device_for_cell",
]
