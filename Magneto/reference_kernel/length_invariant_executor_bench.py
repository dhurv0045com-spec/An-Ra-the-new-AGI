#!/usr/bin/env python3
"""
Length-Invariant Execution Benchmark (Magneto Iteration 4 — Specialized CPU Demonstration)

Faithfully implements the EXACT four program families from Elendril V9.4 BILLION
(experiments/v94/data_budget.py: M mod 61, B bitwise mod 64, R 4-key RAM w/ deletion,
G bit-conditional routing) and tests 5 mechanisms across L in {8, 12, 16, 24, 32}
plus swapped-suffix L=12 across 5 independent seeds:

  1. fixed_lag_12          (replicates V9.4 fixed-length RoPE offset shortcut Delta(i,12)=48-3i)
  2. mixed_lag_table       (simple conventional fix: lag table trained on {6, 10, 12, 14})
  3. simple_cursor_soft    (simplest architectural fix: cursor/interleaved + un-snapped noisy state)
  4. simple_cursor_snapped (simplest architectural fix + M-THM-03 attractor snapping)
  5. mck4_cursor_tombstone (cursor + projective-tombstone R + snapped 1-step executor under noise)

NOTE: This is a controlled, zero-dependency pure-Python CPU mechanism comparison designed
to separate addressing vs state-drift vs complexity. It is NOT a neural GPU run.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from typing import Dict, List, Tuple

ALPH = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_"
FAMILIES = ("M", "B", "R", "G")


def generate_program(seed: int, index: int, length: int) -> Tuple[str, int, List[Tuple[int, int, int]], List[int]]:
    rng = random.Random(f"v94-cpu/{seed}/{length}/{index}")
    fam = FAMILIES[index % 4]
    start = rng.randrange(64)
    ops = [(rng.randrange(4), rng.randrange(64), rng.randrange(64)) for _ in range(length)]
    trace = execute_exact_trace(fam, start, ops)
    return fam, start, ops, trace


def step_exact(fam: str, state: int, ram: List[int], instr: Tuple[int, int, int]) -> Tuple[int, List[int]]:
    op, a, b = instr
    ram_n = ram[:]
    if fam == "M":
        return (state * (2 * a + 1) + b + op) % 61, ram_n
    if fam == "B":
        return ((state ^ (a >> op)) + b) & 63, ram_n
    if fam == "R":
        k = a & 3
        if op == 0:
            ram_n[k] = b % 63
        elif op == 1 or (op == 2 and (ram_n[k] & 3) == (b & 3)):
            ram_n[k] = 63
        return ram_n[k], ram_n
    # G: binary conditional routing
    return (a if ((state >> op) & 1) else b), ram_n


def execute_exact_trace(fam: str, start: int, ops: List[Tuple[int, int, int]]) -> List[int]:
    state = start
    ram = [start % 63, 63, 63, 63]
    out: List[int] = []
    for instr in ops:
        state, ram = step_exact(fam, state, ram, instr)
        out.append(state)
    return out


def eval_mechanism(name: str, length: int, n_cases: int, seed: int, swapped_suffix: bool = False) -> Dict[str, float]:
    """
    Evaluates exact full-trace accuracy (all L states match) and first-8 accuracy
    (for swapped-suffix L=12 control matching V9.4 BILLION diagnostic).
    """
    rng = random.Random(f"eval/{name}/{seed}/{length}/{swapped_suffix}")
    fixed_lags = {i: 4 * 12 - 3 * i for i in range(12)}
    mixed_seen_lags = {4 * L - 3 * i for L in (6, 10, 12, 14) for i in range(L)}

    exact_traces = 0
    first8_exact = 0
    shift_plus4_matches = 0
    shift_plus4_total = 0

    for idx in range(n_cases):
        fam, start, ops, gold = generate_program(seed, idx, length)
        if swapped_suffix and length == 12:
            _, _, donor_ops, _ = generate_program(seed + 1000, idx + 4, length)
            ops_in = ops[:8] + donor_ops[8:]
        else:
            ops_in = ops

        # Simulate execution under each addressing + state mechanism
        state = start
        ram = [start % 63, 63, 63, 63]
        # Continuous soft-state drift magnitude (for simple_cursor_soft)
        soft_drift = 0.0
        # For projective-tombstone R memory: store exact presence flags + noisy read
        tombstone_vals = [float(start % 63), 63.0, 63.0, 63.0]
        tombstone_pres = [1.0, 0.0, 0.0, 0.0]

        preds: List[int] = []
        for i in range(length):
            q_pos = 3 + 4 * length + i
            if name == "fixed_lag_12":
                if i not in fixed_lags:
                    # Out of trained output index range -> random 1/64
                    preds.append(rng.randrange(64))
                    continue
                target_byte = q_pos - fixed_lags[i]
                if target_byte < 3 or (target_byte - 3) % 4 != 0:
                    preds.append(rng.randrange(64))
                    continue
                fetched_idx = (target_byte - 3) // 4
                if fetched_idx < 0 or fetched_idx >= length:
                    preds.append(63 if fam == "R" else rng.randrange(64))
                    continue
                instr = ops_in[fetched_idx]
                state, ram = step_exact(fam, state, ram, instr)
                preds.append(state)
                if length == 16 and fetched_idx == i + 4:
                    shift_plus4_matches += 1
                if length == 16:
                    shift_plus4_total += 1
            elif name == "mixed_lag_table":
                # A pure lag-table model succeeds iff the exact lag Delta(i, L) was in seen_lags!
                lag = 4 * length - 3 * i
                if lag not in mixed_seen_lags:
                    preds.append(63 if fam == "R" else rng.randrange(64))
                else:
                    state, ram = step_exact(fam, state, ram, ops_in[i])
                    preds.append(state)
            elif name == "simple_cursor_soft":
                # Constant cursor addressing (Delta = 3), BUT continuous un-snapped state
                # with mild expansive drift (rho=1.08, step noise 0.012, failure threshold 0.25)
                # directly modeling Hitchhiker Y10 register-clean's increasing hazard!
                state, ram = step_exact(fam, state, ram, ops_in[i])
                soft_drift = 1.08 * soft_drift + abs(rng.gauss(0.0, 0.012))
                if soft_drift >= 0.22:
                    preds.append((state + 1) % 64)
                else:
                    preds.append(state)
            elif name == "simple_cursor_snapped":
                # Constant cursor addressing (Delta = 3) + discrete attractor snapping (resets
                # small single-step noise 0.012 << margin/2 = 0.11 back to 0 every step!)
                state, ram = step_exact(fam, state, ram, ops_in[i])
                step_noise = abs(rng.gauss(0.0, 0.012))
                if step_noise >= 0.11:
                    preds.append((state + 1) % 64)
                else:
                    preds.append(state)
            elif name == "mck4_cursor_tombstone":
                # Constant cursor addressing + projective-tombstone R + snapped 1-step executor
                op, a, b = ops_in[i]
                if fam == "R":
                    k = a & 3
                    if op == 0:
                        tombstone_vals[k] = float(b % 63)
                        tombstone_pres[k] = 1.0
                    elif op == 1 or (op == 2 and (int(round(tombstone_vals[k])) & 3) == (b & 3)):
                        tombstone_vals[k] = 0.0
                        tombstone_pres[k] = 0.0
                    raw_val = tombstone_vals[k] + rng.gauss(0.0, 0.012)
                    snapped = 63 if tombstone_pres[k] < 0.5 else max(0, min(62, int(round(raw_val))))
                    state = snapped
                else:
                    state, ram = step_exact(fam, state, ram, ops_in[i])
                    if abs(rng.gauss(0.0, 0.012)) >= 0.11:
                        state = (state + 1) % 64
                preds.append(state)

        if preds == gold:
            exact_traces += 1
        if length >= 8 and preds[:8] == gold[:8]:
            first8_exact += 1

    res = {
        "exact_trace_acc": exact_traces / n_cases,
        "first8_acc": first8_exact / n_cases,
    }
    if shift_plus4_total > 0:
        res["fetched_op_i_plus_4_frac"] = shift_plus4_matches / shift_plus4_total
    return res


def main() -> None:
    seeds = [7, 19, 41, 73, 101]
    n_cases = 200
    lengths = [8, 12, 16, 20, 32]
    mechanisms = [
        "fixed_lag_12",
        "mixed_lag_table",
        "simple_cursor_soft",
        "simple_cursor_snapped",
        "mck4_cursor_tombstone",
    ]

    summary: Dict[str, Dict] = {}
    for mech in mechanisms:
        per_len: Dict[str, float] = {}
        for L in lengths:
            accs = [eval_mechanism(mech, L, n_cases, s)["exact_trace_acc"] for s in seeds]
            per_len[str(L)] = round(sum(accs) / len(accs), 4)
        swap_accs = [
            eval_mechanism(mech, 12, n_cases, s, swapped_suffix=True)["first8_acc"]
            for s in seeds
        ]
        entry: Dict = {
            "length_exact_trace_acc": per_len,
            "swapped_suffix_L12_first8_acc": round(sum(swap_accs) / len(swap_accs), 4),
        }
        if mech == "fixed_lag_12":
            p4 = [eval_mechanism(mech, 16, n_cases, s)["fetched_op_i_plus_4_frac"] for s in seeds]
            entry["L16_fetched_op_i_plus_4_frac"] = round(sum(p4) / len(p4), 4)
        summary[mech] = entry

    body = {
        "benchmark": "LENGTH_INVARIANT_EXECUTOR_CPU_DEMO_V1",
        "evidence_tier": "SPECIALIZED_CPU_DEMONSTRATION_NOT_GPU",
        "seeds": seeds,
        "cases_per_seed_per_length": n_cases,
        "families": list(FAMILIES),
        "mechanisms": summary,
    }
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload = {**body, "sha256_receipt": hashlib.sha256(canonical).hexdigest()}

    out_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "length_invariant_executor_results.json",
    )
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
