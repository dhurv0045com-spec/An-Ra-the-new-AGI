#!/usr/bin/env python3
"""
GAUNTLET HEXCORE V7 Diagnostic Extension Pack (HX11–HX13)

Dual-gate (positive capability + planted-defect detection) pre-GPU audit testers
for the three Gen C-V7 foundational breakthroughs:
  - HX11 [T1]: Non-Monotonic Dynamic Memory Audit (CE-51 conflict_last_write, erase_relevant,
               & multi-hop erasure propagation; PDTAM & Recency-Sink vs closed-world softmax).
  - HX12 [T1]: Unsupervised Coprime-Depth Identifiability & CE-52 Semigroup Absorption Audit
               (Theorem 49/49b Bezout-Transpose vs non-coprime CE-32 & absorbing CE-52).
  - HX13 [T2]: Deep Multi-Layer Continual Saturation (T > d/r) & CE-53 Unfrozen Shared-Basis
               Drift Audit (Layerwise CSB-GSNP N09-v6 vs unfrozen shared LoRA & static freeze).
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import Dict, List

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from research.gen_c_v7_breakthroughs.hexcore_v7_mechanisms import (
    LayerwiseCSBGSNPAdapter,
    PDTAMEvent,
    ProjectiveDeltaTombstoneMemory,
    RecencySinkSoftmaxMemory,
    bezout_transpose_factorize,
    check_coprime_depth_identifiability,
    detect_semigroup_absorption_risk,
)


def run_hx11_nonmonotonic_memory() -> Dict[str, object]:
    """HX11: Verifies conflict_last_write, erase_relevant, multihop_erasure & parallel-scan parity."""
    d = 4
    keys = [[1.0 if i == j else 0.0 for j in range(d)] for i in range(d)]
    events = [
        PDTAMEvent(key=keys[0], value=keys[3]),          # A -> D
        PDTAMEvent(key=keys[1], value=keys[2]),          # B -> C
        PDTAMEvent(key=keys[0], value=keys[1]),          # A -> B (conflict_last_write)
        PDTAMEvent(key=keys[2], value=keys[3]),          # C -> D
        PDTAMEvent(key=keys[1], value=None, erase=True), # ERASE B
    ]
    mem_seq = ProjectiveDeltaTombstoneMemory(dim=d)
    for ev in events:
        mem_seq.apply_event(ev)
    mem_par = ProjectiveDeltaTombstoneMemory(dim=d)
    mem_par.load_parallel_scan(events)

    par_diff = max(
        abs(mem_seq.M[r][c] - mem_par.M[r][c]) for r in range(d) for c in range(d)
    )
    a_ent, _ = mem_par.query_entity(keys[0], keys)
    b_ent, _ = mem_par.query_entity(keys[1], keys)
    c_ent, _ = mem_par.query_entity(keys[2], keys)
    mh_ent, _, mh_present = mem_par.multihop_query(keys[0], hops=2, entity_embeddings=keys)

    # Also verify RecencySinkSoftmaxMemory on the same stream
    rs = RecencySinkSoftmaxMemory()
    entries = [(keys[0], 3), (keys[1], 2), (keys[0], 1), (keys[2], 3), (keys[1], None)]
    rs_a, _ = rs.read(keys[0], entries, d)
    rs_b, _ = rs.read(keys[1], entries, d)

    pos_ok = (
        par_diff < 1e-12
        and a_ent == 1
        and b_ent is None
        and c_ent == 3
        and (mh_ent is None and not mh_present)
        and rs_a == 1
        and rs_b is None
    )

    # Planted defect (CE-51): closed-world position-free softmax (gamma=0, no sink) MUST fail erase/conflict
    defective_rs = RecencySinkSoftmaxMemory(temp_scale=14.0, recency_gamma=0.0, sink_logit=-1e9)
    # Remove tombstone entry as closed-world reader cannot represent ABSENT:
    closed_entries = [(keys[0], 3), (keys[0], 1), (keys[2], 3)]
    def_b, _ = defective_rs.read(keys[1], closed_entries, d)
    defect_caught = def_b is not None  # closed-world hallucinated an entity for erased key B!

    return {
        "id": "HX11",
        "tier": "T1",
        "name": "Non-Monotonic Dynamic Memory (Conflict Last-Write, Erasure & Multi-Hop)",
        "passed": bool(pos_ok and defect_caught),
        "pos_ok": bool(pos_ok),
        "defect_caught": bool(defect_caught),
    }


def run_hx12_coprime_depth_and_ce52() -> Dict[str, object]:
    """HX12: Verifies Bezout-Transpose zero-label recovery (Thm 49b) and CE-52 semigroup detection."""
    # Positive: Z_6 shift +1 -> P2 = shift +2, P3 = shift +3 -> P3 @ P2^T == shift +1 exactly!
    n = 6
    P2 = [[1.0 if r == (c + 2) % n else 0.0 for c in range(n)] for r in range(n)]
    P3 = [[1.0 if r == (c + 3) % n else 0.0 for c in range(n)] for r in range(n)]
    T_hat = bezout_transpose_factorize(P2, P3)
    exact_shift1 = all(
        abs(T_hat[r][c] - (1.0 if r == (c + 1) % n else 0.0)) < 1e-9
        for r in range(n)
        for c in range(n)
    )
    coprime_ok = check_coprime_depth_identifiability([2, 3])["identifiable_for_groups"]
    pos_ok = bool(exact_shift1 and coprime_ok)

    # Planted defects: non-coprime [3, 6] AND CE-52 non-invertible absorbing semigroup [1, 2, 2]
    noncoprime_caught = not check_coprime_depth_identifiability([3, 6])["identifiable_for_groups"]
    ce52_caught = bool(detect_semigroup_absorption_risk([1, 2, 2])["ce52_absorption_risk"])
    defect_caught = noncoprime_caught and ce52_caught

    return {
        "id": "HX12",
        "tier": "T1",
        "name": "Unsupervised Coprime-Depth Bezout Recovery & CE-52 Semigroup Boundary",
        "passed": bool(pos_ok and defect_caught),
        "pos_ok": bool(pos_ok),
        "defect_caught": bool(defect_caught),
    }


def run_hx13_layerwise_csb_and_ce53() -> Dict[str, object]:
    """HX13: Verifies exact zero drift & sub-linear growth of LayerwiseCSBGSNP vs CE-53 unfrozen basis."""
    d = 8
    adapter = LayerwiseCSBGSNPAdapter(d_in=d, d_out=d, novelty_energy_threshold=0.08, max_atoms=8)
    # Two underlying rank-1 semantic atoms
    B1 = [[1.0 if i == 0 and j == 0 else 0.0 for j in range(d)] for i in range(d)]
    B2 = [[1.0 if i == 1 and j == 1 else 0.0 for j in range(d)] for i in range(d)]

    def comb(c1: float, c2: float) -> List[List[float]]:
        return [[c1 * B1[i][j] + c2 * B2[i][j] for j in range(d)] for i in range(d)]

    adapter.consolidate_task_delta(0, comb(1.0, 0.5))
    x0 = [1.0, 2.0] + [0.0] * (d - 2)
    y0_before = adapter.forward_delta(x0, task_id=0)

    # Add 11 more tasks spanning the same 2D manifold (T=12 > d=8!)
    reused_count = 0
    for tid in range(1, 12):
        stat = adapter.consolidate_task_delta(tid, comb(0.3 * tid, -0.2 * tid))
        reused_count += int(stat["reused_basis"])

    y0_after = adapter.forward_delta(x0, task_id=0)
    drift = math.sqrt(sum((a - b) ** 2 for a, b in zip(y0_before, y0_after)))
    pos_ok = (drift < 1e-12) and (len(adapter.atoms) == 2) and (reused_count >= 10)

    # Planted defect (CE-53): mutating frozen shared atom 0 directly leaks nonzero drift into Task 0!
    adapter.atoms[0].u[1] += 0.5
    y0_corrupted = adapter.forward_delta(x0, task_id=0)
    ce53_drift = math.sqrt(sum((a - b) ** 2 for a, b in zip(y0_before, y0_corrupted)))
    defect_caught = ce53_drift > 0.1

    return {
        "id": "HX13",
        "tier": "T2",
        "name": "Deep Continual Sub-Linear Shared-Basis Consolidation & CE-53 Drift Audit",
        "passed": bool(pos_ok and defect_caught),
        "pos_ok": bool(pos_ok),
        "defect_caught": bool(defect_caught),
    }


def run_all_hx_v7() -> List[Dict[str, object]]:
    return [
        run_hx11_nonmonotonic_memory(),
        run_hx12_coprime_depth_and_ce52(),
        run_hx13_layerwise_csb_and_ce53(),
    ]


def main() -> None:
    results = run_all_hx_v7()
    passed = sum(1 for r in results if r["passed"])
    print(f"=== GAUNTLET HEXCORE V7 EXTENSION PACK ({passed}/{len(results)} PASS) ===")
    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        print(
            f"{r['id']} [{r['tier']}] {status} | pos={str(r['pos_ok']):<5} "
            f"| defect_caught={str(r['defect_caught']):<5} | {r['name']}"
        )
    if passed != len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
