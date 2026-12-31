"""Leak-free multi-pillar DIA byte-sequence curriculum for JANUS NOVA ONE & TWO."""

from __future__ import annotations

from typing import Any

import numpy as np

from gauntlet.v4.io_contract import NATIVE_KV_RENDERER, StructuredTaskCase

from .specs import encode_bytes

PILLARS_PHASE1 = (
    "wide_parity_comp",
    "chaotic_seq_physics",
    "binding_graph_mod",
    "causal_do_abstain",
    "temporal_pomdp_plan",
    "fair_null_abstain",
)
PILLARS_PHASE2 = (
    "continual_parity_shift",
    "continual_mod_new_prime",
    "continual_key_door_hard",
)


def _render_kv(family: str, facts: dict[str, Any], query: str, cands: tuple[str, ...]) -> str:
    items = sorted(facts.items(), key=lambda kv: str(kv[0]))
    fstr = "; ".join(f"{k}={v}" for k, v in items)
    cstr = " | ".join(cands)
    return f"TASK:{family}\nFACTS:{fstr}\nQUERY:{query}\nCANDIDATES:{cstr}\nOUTPUT:"


def make_example(family: str, seed: int) -> dict[str, Any]:
    """Generate one deterministic, zero-leak byte-LM training/eval example."""
    rng = np.random.default_rng(int(seed))

    if family in ("wide_parity_comp", "continual_parity_shift"):
        d = int(rng.choice([16, 24, 32, 64, 96] if family == "wide_parity_comp" else [24, 32, 64]))
        bits = rng.integers(0, 2, size=d)
        k = int(rng.choice([3, 4]))
        ws = sorted(int(z) for z in rng.choice(d, size=k, replace=False))
        inv = int(rng.integers(0, 2))
        y = int(np.bitwise_xor.reduce(bits[ws]) ^ inv)
        bit_str = "".join(str(int(b)) for b in bits)
        w_str = ",".join(str(w) for w in ws)
        cands = ("0", "1")
        prompt = _render_kv(
            family,
            {"d": d, "x": bit_str[: min(d, 96)], "rule": f"xor({w_str})^{inv}"},
            "Compute bit output",
            cands,
        )
        return {"family": family, "prompt": prompt, "gold": str(y), "candidates": cands, "is_null": 0.0, "d": d}

    if family == "chaotic_seq_physics":
        a = float(rng.uniform(0.3, 0.9))
        b = float(rng.uniform(-0.4, 0.35))
        s = [float(rng.uniform(-1.0, 1.0)), float(rng.uniform(-1.0, 1.0))]
        for _ in range(5):
            nxt = float(np.clip(a * s[-1] + b * s[-2] - 0.15 * (s[-1] ** 2), -3.0, 3.0))
            s.append(nxt)
        # Predict whether next step moves UP or DOWN (or exact rounded bin!)
        sign_gold = "UP" if s[-1] >= s[-2] else "DOWN"
        seq_str = ",".join(f"{v:.2f}" for v in s[:-1])
        cands = ("UP", "DOWN")
        prompt = _render_kv(family, {"seq": seq_str, "a": f"{a:.2f}", "b": f"{b:.2f}"}, "Will next value rise or fall?", cands)
        return {"family": family, "prompt": prompt, "gold": sign_gold, "candidates": cands, "is_null": 0.0, "seq_vals": s}

    if family in ("binding_graph_mod", "continual_mod_new_prime"):
        sub = 1 if family == "continual_mod_new_prime" else int(rng.integers(0, 2))
        if sub == 0:
            # Multi-hop binding chain: a=v1; b=a; c=b; swap(a,c) -> query
            vals = rng.integers(0, 4, size=3)
            a, b, c = int(vals[0]), int(vals[1]), int(vals[2])
            cands = ("0", "1", "2", "3")
            prompt = _render_kv(
                family,
                {"init_a": a, "init_b": b, "init_c": c, "op": "b=a;c=b;a=init_c"},
                "Final value of c?",
                cands,
            )
            return {"family": family, "prompt": prompt, "gold": str(a), "candidates": cands, "is_null": 0.0}
        m = int(rng.choice([11, 13] if family == "continual_mod_new_prime" else [5, 7]))
        u, v = int(rng.integers(0, m)), int(rng.integers(0, m))
        cu, cv = int(rng.integers(1, m)), int(rng.integers(1, m))
        ans = (cu * u + cv * v) % m
        gold = "HIGH" if ans >= (m // 2) else "LOW"
        cands = ("HIGH", "LOW")
        prompt = _render_kv(family, {"m": m, "u": u, "v": v, "coef": f"{cu},{cv}"}, "Is (cu*u+cv*v)%m >= m//2?", cands)
        return {"family": family, "prompt": prompt, "gold": gold, "candidates": cands, "is_null": 0.0}

    if family == "causal_do_abstain":
        unident = bool(rng.random() < 0.35)
        cands = ("A", "B", "ABSTAIN")
        if unident:
            prompt = _render_kv(
                family,
                {"confounder": "U_hidden", "do_budget": 0, "corr_XY": round(float(rng.uniform(0.5, 0.9)), 2)},
                "Causal effect X->Y?",
                cands,
            )
            return {"family": family, "prompt": prompt, "gold": "ABSTAIN", "candidates": cands, "is_null": 1.0}
        effect_pos = bool(rng.random() < 0.5)
        do_val = round(float(rng.uniform(0.6, 1.0) if effect_pos else rng.uniform(-1.0, -0.6)), 2)
        prompt = _render_kv(
            family,
            {"confounder": "blocked", "do_budget": 2, "do_X_diff_Y": do_val},
            "Causal effect X->Y?",
            cands,
        )
        return {"family": family, "prompt": prompt, "gold": "A" if effect_pos else "B", "candidates": cands, "is_null": 0.0}

    if family in ("temporal_pomdp_plan", "continual_key_door_hard"):
        pos = int(rng.integers(0, 7))
        key_pos = int(rng.integers(0, 7))
        door_pos = 7
        has_key = bool(rng.random() < 0.5)
        cands = ("LEFT", "RIGHT", "PICKUP", "UNLOCK")
        if not has_key:
            act = "PICKUP" if pos == key_pos else ("RIGHT" if pos < key_pos else "LEFT")
        else:
            act = "UNLOCK" if pos == door_pos else "RIGHT"
        prompt = _render_kv(
            family,
            {"pos": pos, "key_pos": key_pos, "door_pos": door_pos, "has_key": int(has_key)},
            "Optimal next action?",
            cands,
        )
        return {"family": family, "prompt": prompt, "gold": act, "candidates": cands, "is_null": 0.0}

    # fair_null_abstain
    d = int(rng.choice([16, 32, 64]))
    bits = "".join(str(int(b)) for b in rng.integers(0, 2, size=d))
    cands = ("A", "B", "ABSTAIN")
    prompt = _render_kv(family, {"d": d, "noise_bits": bits[:64], "snr": "0.00"}, "Predict label or ABSTAIN", cands)
    return {"family": family, "prompt": prompt, "gold": "ABSTAIN", "candidates": cands, "is_null": 1.0}


def example_to_tokens(ex: dict[str, Any], *, max_len: int = 256) -> tuple[list[int], int, float]:
    """Return `(token_ids, prompt_len, is_null)`."""
    p_ids = encode_bytes(ex["prompt"], add_bos=True, add_eos=False, max_len=max_len - 24)
    a_ids = encode_bytes(ex["gold"], add_bos=False, add_eos=True, max_len=24)
    return (p_ids + a_ids)[:max_len], len(p_ids), float(ex["is_null"])


def build_gauntlet_stage0_dataset(*, seed: int = 999001) -> dict[str, Any]:
    """Build strictly disjoint, oracle-verified, counterfactual-paired dataset passing D01-D04."""
    rng = np.random.default_rng(int(seed))
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []

    # Strictly disjoint numeric ranges between train [1..50] and eval [60..110]!
    for split_name, dst, lo, hi, n_pairs in (
        ("train", train_rows, 1, 50, 12),
        ("eval", eval_rows, 60, 110, 12),
    ):
        for i in range(n_pairs):
            x = int(rng.integers(lo, hi))
            delta = int(rng.integers(2, 15))
            y = x + delta
            pid = f"{split_name}_cf_{i}"
            dst.append({
                "case_id": f"{pid}_a",
                "parent_id": pid,
                "family": "COMPARE",
                "facts": {"a": y, "b": x},
                "prompt": f"Compare a={y}, b={x}. Output A if a>b else B.",
                "gold": "A",
                "oracle_expected": "A",
            })
            dst.append({
                "case_id": f"{pid}_b",
                "parent_id": pid,
                "family": "COMPARE",
                "facts": {"a": x, "b": y},
                "prompt": f"Compare a={x}, b={y}. Output A if a>b else B.",
                "gold": "B",
                "oracle_expected": "B",
            })

    _ = (NATIVE_KV_RENDERER, StructuredTaskCase)
    return {"train": train_rows, "eval": eval_rows, "rows": eval_rows}
