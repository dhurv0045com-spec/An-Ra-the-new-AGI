"""AN-RA V8-X5 Stage B1 2x2 Balanced Realized-Exposure Schedules & Byte-Budget Rejection Matching."""

from __future__ import annotations

from hashlib import sha256
import random
from typing import Any, Mapping, Sequence

from anra_v5.elendril.codec import digest
from anra_v5.elendril.representation import UTF8

from .tasks import (
    X5_22_FAMILIES,
    X5_MOTIFS_PER_FAMILY,
    build_semantic_group,
)

B1_COVERAGE_LEVELS: tuple[str, ...] = ("narrow", "broad")
B1_EXPOSURE_LEVELS: tuple[str, ...] = ("repeated", "fresh")
B1_DISCOVERY_SEEDS: tuple[int, ...] = (7, 19, 41)
B1_CELL_FACTORS: tuple[tuple[str, str], ...] = tuple(
    (cov, exp) for cov in B1_COVERAGE_LEVELS for exp in B1_EXPOSURE_LEVELS
)

# Balanced B1 pair type per family held fixed across all factorial cells (§9)
_B1_PAIR_TYPE_BY_FAMILY: dict[str, str] = {
    fam: ("E" if fam in ("X04", "X05", "X08", "X09", "X11") else "B")
    for fam in X5_22_FAMILIES
}


def _target_bytes_len(case: Mapping[str, Any]) -> int:
    tgt = str(case["private_gold"]["typed_target"])
    return len(UTF8.encode(tgt)) + 1  # payload + EOS


def _prompt_bytes_len(case: Mapping[str, Any]) -> int:
    return len(UTF8.encode(str(case["prompt"]))) + 2  # BOS + prompt + ANSWER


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
    families: Sequence[str] = X5_22_FAMILIES,
    target_bytes_ref: Mapping[str, list[int]] | None = None,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Build exact balanced 512-parent group bank for repeated exposure across all 22 families."""
    n_fams = len(families)
    motif_seed_off = int(init_seed) % X5_MOTIFS_PER_FAMILY
    bank: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for g_idx in range(int(bank_groups)):
        # Equal family quota BEFORE any slicing so tail families are never dropped
        fam = families[g_idx % n_fams]
        fam_round = g_idx // n_fams
        if coverage == "narrow":
            motif = motif_seed_off
        elif coverage == "broad":
            motif = (motif_seed_off + fam_round) % X5_MOTIFS_PER_FAMILY
        else:
            raise ValueError(f"Unknown coverage: {coverage!r}")
        edit_type = _B1_PAIR_TYPE_BY_FAMILY[fam]
        t_list = target_bytes_ref.get(fam, []) if target_bytes_ref else []
        t_want = t_list[fam_round % len(t_list)] if t_list else None
        best_pair: tuple[dict[str, Any], dict[str, Any]] | None = None
        best_dist = 10**9
        max_tries = 12 if t_want is not None else 1
        for attempt in range(max_tries):
            inst_idx = 100000 + int(init_seed) * 10000 + g_idx * 16 + attempt
            ca, cb = build_semantic_group(
                fam,
                motif_id=motif,
                instance_index=inst_idx,
                rng_namespace=f"b1_{coverage}_rep_s{init_seed}",
                split="train",
                edit_type=edit_type,
            )
            if t_want is None:
                best_pair = (ca, cb)
                break
            d = abs((_target_bytes_len(ca) + _target_bytes_len(cb)) - int(t_want))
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
    target_bucket: int | None = None,
    target_pair_bytes: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Sample fresh semantic parent group with stratified rejection matching length & target-byte buckets."""
    motif_seed_off = int(init_seed) % X5_MOTIFS_PER_FAMILY
    edit_type = _B1_PAIR_TYPE_BY_FAMILY[fam]
    if coverage == "narrow":
        motif = motif_seed_off
    elif coverage == "broad":
        motif = (motif_seed_off + step_idx + rank) % X5_MOTIFS_PER_FAMILY
    else:
        raise ValueError(f"Unknown coverage: {coverage!r}")

    best_pair: tuple[dict[str, Any], dict[str, Any]] | None = None
    best_dist = 10**9
    max_tries = 24 if (target_bucket is not None or target_pair_bytes is not None) else 1
    for attempt in range(max_tries):
        inst_idx = (
            5000000
            + (0 if coverage == "narrow" else 2000000)
            + int(init_seed) * 100000
            + (step_idx * 128 + rank * 16 + attempt)
        )
        ca, cb = build_semantic_group(
            fam,
            motif_id=motif,
            instance_index=inst_idx,
            rng_namespace=f"b1_{coverage}_fresh_s{init_seed}",
            split="train",
            edit_type=edit_type,
        )
        if target_bucket is None and target_pair_bytes is None:
            return ca, cb
        b_avg = _length_bucket((_prompt_bytes_len(ca) + _prompt_bytes_len(cb)) // 2)
        tb_pair = _target_bytes_len(ca) + _target_bytes_len(cb)
        dist = abs(b_avg - int(target_bucket or 0)) * 5 + abs(tb_pair - int(target_pair_bytes or tb_pair))
        if dist == 0:
            return ca, cb
        if dist < best_dist:
            best_dist = dist
            best_pair = (ca, cb)
    assert best_pair is not None
    return best_pair


def build_b1_cell_schedule(
    *,
    coverage: str,
    exposure: str,
    init_seed: int,
    steps: int = 1024,
    batch_size: int = 16,
    repeated_parent_groups: int = 512,
    families: Sequence[str] = X5_22_FAMILIES,
) -> dict[str, Any]:
    """Build one B1 factorial cell schedule (`8 parent pairs * 2 views = 16/step`, `1024 steps = 16,384`)."""
    if coverage not in B1_COVERAGE_LEVELS:
        raise ValueError(f"Invalid B1 coverage: {coverage!r}")
    if exposure not in B1_EXPOSURE_LEVELS:
        raise ValueError(f"Invalid B1 exposure: {exposure!r}")
    if int(batch_size) % 2 != 0 or int(batch_size) < 2:
        raise ValueError("B1 batch_size must be an even integer >= 2 (parent pairs * 2 views)")

    n_pairs_per_step = int(batch_size) // 2
    n_fams = len(families)
    order_seed = int(init_seed) + 2000
    order_rng = random.Random(int(sha256(f"x5-b1-order|{order_seed}".encode("utf-8")).hexdigest()[:16], 16))

    # Build common broad seed reference bank so fresh AND narrow/broad match identical bucket + target-byte targets!
    common_ref_bank = _build_repeated_bank(
        coverage="broad",
        init_seed=init_seed,
        bank_groups=repeated_parent_groups,
        families=families,
    )
    bucket_by_fam: dict[str, list[int]] = {f: [] for f in families}
    tbytes_by_fam: dict[str, list[int]] = {f: [] for f in families}
    for ca, cb in common_ref_bank:
        f_k = str(ca["family"])
        bucket_by_fam[f_k].append(_length_bucket((_prompt_bytes_len(ca) + _prompt_bytes_len(cb)) // 2))
        tbytes_by_fam[f_k].append(_target_bytes_len(ca) + _target_bytes_len(cb))
    ref_bank = (
        common_ref_bank
        if coverage == "broad"
        else _build_repeated_bank(
            coverage=coverage,
            init_seed=init_seed,
            bank_groups=repeated_parent_groups,
            families=families,
            target_bytes_ref=tbytes_by_fam,
        )
    )

    # Pre-schedule repeated visits uniformly: for 1024*8=8192 visits & 512 groups -> exact 16 visits/group!
    total_visits = int(steps) * n_pairs_per_step
    rep_visit_indices: list[int] = []
    if exposure == "repeated":
        full_rounds = max(1, total_visits // max(1, len(ref_bank)))
        for _ in range(full_rounds + 1):
            idxs = list(range(len(ref_bank)))
            order_rng.shuffle(idxs)
            rep_visit_indices.extend(idxs)
        rep_visit_indices = rep_visit_indices[:total_visits]

    # Build step batches
    batches: list[dict[str, Any]] = []
    target_bytes_total = 0
    prompt_bytes_total = 0
    target_bytes_by_fam: dict[str, int] = {f: 0 for f in families}
    presentations_by_fam: dict[str, int] = {f: 0 for f in families}
    seen_case_ids: set[str] = set()
    seen_ast_hashes: set[str] = set()
    group_visit_counts: dict[str, int] = {}
    exposure_digest_items: list[str] = []

    global_visit_cursor = 0
    for step_idx in range(int(steps)):
        step_cases: list[dict[str, Any]] = []
        for rank in range(n_pairs_per_step):
            if exposure == "repeated":
                g_idx = rep_visit_indices[global_visit_cursor]
                ca, cb = ref_bank[g_idx]
            else:
                fam = families[(step_idx * n_pairs_per_step + rank) % n_fams]
                b_list = bucket_by_fam[fam]
                tb_list = tbytes_by_fam[fam]
                t_bkt = b_list[(step_idx + rank) % len(b_list)] if b_list else None
                t_tb = tb_list[(step_idx + rank) % len(tb_list)] if tb_list else None
                ca, cb = _sample_fresh_group(
                    fam=fam,
                    coverage=coverage,
                    init_seed=init_seed,
                    step_idx=step_idx,
                    rank=rank,
                    target_bucket=t_bkt,
                    target_pair_bytes=t_tb,
                )
            gid = str(ca["pair_group_id"])
            group_visit_counts[gid] = group_visit_counts.get(gid, 0) + 1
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
            global_visit_cursor += 1
        batches.append({"update_idx": step_idx, "cases": step_cases})

    realized_sha256 = digest(exposure_digest_items)
    return {
        "schema": "elendril-x5-b1-schedule-v1",
        "coverage": coverage,
        "exposure": exposure,
        "init_seed": int(init_seed),
        "order_seed": int(order_seed),
        "steps": int(steps),
        "batch_size": int(batch_size),
        "total_presentations": int(steps) * int(batch_size),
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
        "realized_exposure_sha256": realized_sha256,
        "batches": batches,
    }


def audit_b1_realized_exposure(cell_schedules: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Audit byte-budget parity (<=1% overall target bytes, <=3% per family, <=3% prompt tokens) across cells."""
    if not cell_schedules:
        raise ValueError("audit_b1_realized_exposure requires >= 1 cell schedule")
    ref = cell_schedules[0]
    ref_tb = max(1, int(ref["total_target_bytes"]))
    ref_pb = max(1, int(ref["total_prompt_bytes"]))
    max_tb_diff = 0.0
    max_pb_diff = 0.0
    max_fam_diff = 0.0
    for cs in cell_schedules:
        tb_d = abs(int(cs["total_target_bytes"]) - ref_tb) / float(ref_tb)
        pb_d = abs(int(cs["total_prompt_bytes"]) - ref_pb) / float(ref_pb)
        max_tb_diff = max(max_tb_diff, tb_d)
        max_pb_diff = max(max_pb_diff, pb_d)
        for fam, v_ref in ref["target_bytes_by_family"].items():
            v_cur = int(cs["target_bytes_by_family"].get(fam, 0))
            fd = abs(v_cur - int(v_ref)) / float(max(1, int(v_ref)))
            max_fam_diff = max(max_fam_diff, fd)

    passed = (max_tb_diff <= 0.01) and (max_pb_diff <= 0.03) and (max_fam_diff <= 0.03)
    return {
        "schema": "elendril-x5-b1-exposure-audit-v1",
        "passed": bool(passed),
        "max_target_bytes_rel_diff": float(max_tb_diff),
        "max_prompt_bytes_rel_diff": float(max_pb_diff),
        "max_per_family_target_rel_diff": float(max_fam_diff),
        "thresholds": {"target_overall": 0.01, "prompt_overall": 0.03, "per_family_target": 0.03},
    }


def build_b1_all_cell_schedules(
    *,
    seeds: Sequence[int] = B1_DISCOVERY_SEEDS,
    steps: int = 1024,
    batch_size: int = 16,
    repeated_parent_groups: int = 512,
) -> dict[str, Any]:
    """Build schedules & exposure parity report for the full B1 2x2 x seeds matrix."""
    cells: dict[str, dict[str, Any]] = {}
    audits_by_seed: dict[int, dict[str, Any]] = {}
    for seed in seeds:
        seed_cells = []
        for cov, exp in B1_CELL_FACTORS:
            key = f"{cov}:{exp}:s{int(seed)}"
            cs = build_b1_cell_schedule(
                coverage=cov,
                exposure=exp,
                init_seed=int(seed),
                steps=steps,
                batch_size=batch_size,
                repeated_parent_groups=repeated_parent_groups,
            )
            cells[key] = cs
            seed_cells.append(cs)
        audits_by_seed[int(seed)] = audit_b1_realized_exposure(seed_cells)

    all_passed = all(a["passed"] for a in audits_by_seed.values())
    return {
        "schema": "elendril-x5-b1-matrix-schedules-v1",
        "all_audits_passed": bool(all_passed),
        "audits_by_seed": audits_by_seed,
        "cells": cells,
    }


__all__ = [
    "B1_CELL_FACTORS",
    "B1_COVERAGE_LEVELS",
    "B1_DISCOVERY_SEEDS",
    "B1_EXPOSURE_LEVELS",
    "audit_b1_realized_exposure",
    "build_b1_all_cell_schedules",
    "build_b1_cell_schedule",
]
