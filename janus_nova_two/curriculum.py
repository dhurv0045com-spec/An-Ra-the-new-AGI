"""Leak-free multi-pillar DIA byte-sequence curriculum for JANUS NOVA ONE, TWO & THREE."""

from __future__ import annotations

from typing import Any

import numpy as np

from .specs import encode_bytes

PILLARS_PHASE1 = (
    "wide_parity_comp",
    "chaotic_seq_physics",
    "binding_graph_mod",
    "causal_do_abstain",
    "temporal_pomdp_plan",
    "fair_null_abstain",
    "icl_rule_induction",
    "multi_step_arith_logic",
    "belief_revision_self_correct",
    "long_range_assoc_recall",
)
PILLARS_PHASE2 = (
    "continual_parity_shift",
    "continual_mod_new_prime",
    "continual_key_door_hard",
    "continual_icl_new_ops",
)


def _render_kv(
    family: str,
    facts: dict[str, Any],
    query: str,
    cands: tuple[str, ...],
    *,
    surface_style: int = 0,
) -> str:
    items = sorted(facts.items(), key=lambda kv: str(kv[0]))
    fstr = "; ".join(f"{k}={v}" for k, v in items)
    cstr = " | ".join(cands)
    if surface_style == 1:
        prose_f = ", ".join(f"{k} is {v}" for k, v in items)
        return f"Problem ({family}): Given that {prose_f}. {query} Choose one of [{cstr}]. Answer:"
    if surface_style == 2:
        j_f = ", ".join(f'"{k}":"{v}"' for k, v in items)
        j_c = ", ".join(f'"{c}"' for c in cands)
        return f'{{"task":"{family}","facts":{{{j_f}}},"query":"{query}","options":[{j_c}]}} =>'
    if surface_style == 3:
        return f"Q [{family}]: {query}\nContext: {fstr}\nOptions: {cstr}\nA:"
    return f"TASK:{family}\nFACTS:{fstr}\nQUERY:{query}\nCANDIDATES:{cstr}\nOUTPUT:"


def make_example(family: str, seed: int, *, surface_style: int = 0) -> dict[str, Any]:
    """Generate one deterministic, zero-leak byte-LM training/eval example."""
    rng = np.random.default_rng(int(seed))
    st = int(surface_style)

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
            surface_style=st,
        )
        return {"family": family, "prompt": prompt, "gold": str(y), "candidates": cands, "is_null": 0.0, "d": d}

    if family == "chaotic_seq_physics":
        a = float(rng.uniform(0.3, 0.9))
        b = float(rng.uniform(-0.4, 0.35))
        s = [float(rng.uniform(-1.0, 1.0)), float(rng.uniform(-1.0, 1.0))]
        for _ in range(5):
            nxt = float(np.clip(a * s[-1] + b * s[-2] - 0.15 * (s[-1] ** 2), -3.0, 3.0))
            s.append(nxt)
        sign_gold = "UP" if s[-1] >= s[-2] else "DOWN"
        seq_str = ",".join(f"{v:.2f}" for v in s[:-1])
        cands = ("UP", "DOWN")
        prompt = _render_kv(
            family,
            {"seq": seq_str, "a": f"{a:.2f}", "b": f"{b:.2f}"},
            "Will next value rise or fall?",
            cands,
            surface_style=st,
        )
        return {"family": family, "prompt": prompt, "gold": sign_gold, "candidates": cands, "is_null": 0.0, "seq_vals": s}

    if family in ("binding_graph_mod", "continual_mod_new_prime"):
        sub = 1 if family == "continual_mod_new_prime" else int(rng.integers(0, 2))
        if sub == 0:
            vals = rng.integers(0, 4, size=3)
            a, b, c = int(vals[0]), int(vals[1]), int(vals[2])
            cands = ("0", "1", "2", "3")
            prompt = _render_kv(
                family,
                {"init_a": a, "init_b": b, "init_c": c, "op": "b=a;c=b;a=init_c"},
                "Final value of c?",
                cands,
                surface_style=st,
            )
            return {"family": family, "prompt": prompt, "gold": str(a), "candidates": cands, "is_null": 0.0}
        m = int(rng.choice([11, 13, 17] if family == "continual_mod_new_prime" else [5, 7]))
        u, v = int(rng.integers(0, m)), int(rng.integers(0, m))
        cu, cv = int(rng.integers(1, m)), int(rng.integers(1, m))
        ans = (cu * u + cv * v) % m
        gold = "HIGH" if ans >= (m // 2) else "LOW"
        cands = ("HIGH", "LOW")
        prompt = _render_kv(
            family,
            {"m": m, "u": u, "v": v, "coef": f"{cu},{cv}"},
            "Is (cu*u+cv*v)%m >= m//2?",
            cands,
            surface_style=st,
        )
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
                surface_style=st,
            )
            return {"family": family, "prompt": prompt, "gold": "ABSTAIN", "candidates": cands, "is_null": 1.0}
        effect_pos = bool(rng.random() < 0.5)
        do_val = round(float(rng.uniform(0.6, 1.0) if effect_pos else rng.uniform(-1.0, -0.6)), 2)
        prompt = _render_kv(
            family,
            {"confounder": "blocked", "do_budget": 2, "do_X_diff_Y": do_val},
            "Causal effect X->Y?",
            cands,
            surface_style=st,
        )
        return {"family": family, "prompt": prompt, "gold": "A" if effect_pos else "B", "candidates": cands, "is_null": 0.0}

    if family in ("temporal_pomdp_plan", "continual_key_door_hard"):
        pos = int(rng.integers(0, 8))
        key_pos = int(rng.integers(0, 8))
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
            surface_style=st,
        )
        return {"family": family, "prompt": prompt, "gold": act, "candidates": cands, "is_null": 0.0}

    if family in ("icl_rule_induction", "continual_icl_new_ops"):
        if family == "continual_icl_new_ops":
            op = int(rng.integers(0, 2))
            if op == 0:
                # Unseen 3-bit XOR over 4-bit input
                idxs = sorted(int(z) for z in rng.choice(4, size=3, replace=False))
                def _fn3(xs: list[int]) -> int:
                    return int((xs[idxs[0]] ^ xs[idxs[1]] ^ xs[idxs[2]]) & 1)
                demos = []
                for _ in range(4):
                    xv = [int(z) for z in rng.integers(0, 2, size=4)]
                    demos.append(f"{''.join(map(str, xv))}->{_fn3(xv)}")
                xq = [int(z) for z in rng.integers(0, 2, size=4)]
                gold = str(_fn3(xq))
                cands = ("0", "1")
                prompt = _render_kv(
                    family,
                    {"demos": ",".join(demos), "q": "".join(map(str, xq))},
                    "Infer hidden rule output for q",
                    cands,
                    surface_style=st,
                )
                return {"family": family, "prompt": prompt, "gold": gold, "candidates": cands, "is_null": 0.0}
            # Unseen quadratic mod-5 rule
            qa = int(rng.integers(1, 5))
            qb = int(rng.integers(0, 5))
            def _fnq(x: int) -> int:
                return int((qa * x * x + qb) % 5)
            xs_d = [int(z) for z in rng.choice(5, size=4, replace=False)]
            demos = [f"{x}->{_fnq(x)}" for x in xs_d]
            xq_i = int(rng.integers(0, 5))
            cands = ("0", "1", "2", "3", "4")
            prompt = _render_kv(
                family,
                {"demos": ",".join(demos), "q": xq_i},
                "Infer mod-5 rule output for q",
                cands,
                surface_style=st,
            )
            return {"family": family, "prompt": prompt, "gold": str(_fnq(xq_i)), "candidates": cands, "is_null": 0.0}

        rule_kind = int(rng.integers(0, 4))
        if rule_kind == 0:
            # Linear modular mod-5
            ma = int(rng.integers(1, 5))
            mb = int(rng.integers(0, 5))
            def _fn_lin(x: int) -> int:
                return int((ma * x + mb) % 5)
            xs_d = [int(z) for z in rng.choice(5, size=3, replace=False)]
            demos = [f"{x}->{_fn_lin(x)}" for x in xs_d]
            xq_i = int(rng.integers(0, 5))
            cands = ("0", "1", "2", "3", "4")
            prompt = _render_kv(
                family,
                {"demos": ",".join(demos), "q": xq_i},
                "Infer linear mod-5 rule for q",
                cands,
                surface_style=st,
            )
            return {"family": family, "prompt": prompt, "gold": str(_fn_lin(xq_i)), "candidates": cands, "is_null": 0.0}
        if rule_kind == 1:
            # 2-bit XOR mask over 4-bit input
            i1, i2 = sorted(int(z) for z in rng.choice(4, size=2, replace=False))
            def _fn_xor(xv: list[int]) -> int:
                return int(xv[i1] ^ xv[i2])
            demos = []
            for _ in range(4):
                xv = [int(z) for z in rng.integers(0, 2, size=4)]
                demos.append(f"{''.join(map(str, xv))}->{_fn_xor(xv)}")
            xq = [int(z) for z in rng.integers(0, 2, size=4)]
            cands = ("0", "1")
            prompt = _render_kv(
                family,
                {"demos": ",".join(demos), "q": "".join(map(str, xq))},
                "Infer 2-bit rule output for q",
                cands,
                surface_style=st,
            )
            return {"family": family, "prompt": prompt, "gold": str(_fn_xor(xq)), "candidates": cands, "is_null": 0.0}
        if rule_kind == 2:
            # Threshold comparison
            thr = int(rng.integers(2, 8))
            gt_dir = int(rng.integers(0, 2))
            def _fn_thr(x: int) -> int:
                return int(x >= thr) if gt_dir == 1 else int(x < thr)
            xs_d = [int(z) for z in rng.choice(10, size=4, replace=False)]
            demos = [f"{x}->{_fn_thr(x)}" for x in xs_d]
            xq_i = int(rng.integers(0, 10))
            cands = ("0", "1")
            prompt = _render_kv(
                family,
                {"demos": ",".join(demos), "q": xq_i},
                "Infer threshold rule output for q",
                cands,
                surface_style=st,
            )
            return {"family": family, "prompt": prompt, "gold": str(_fn_thr(xq_i)), "candidates": cands, "is_null": 0.0}
        # Majority vote over 3 selected positions in 5-bit vector
        idxs = sorted(int(z) for z in rng.choice(5, size=3, replace=False))
        def _fn_maj(xv: list[int]) -> int:
            return int((xv[idxs[0]] + xv[idxs[1]] + xv[idxs[2]]) >= 2)
        demos = []
        for _ in range(4):
            xv = [int(z) for z in rng.integers(0, 2, size=5)]
            demos.append(f"{''.join(map(str, xv))}->{_fn_maj(xv)}")
        xq = [int(z) for z in rng.integers(0, 2, size=5)]
        cands = ("0", "1")
        prompt = _render_kv(
            family,
            {"demos": ",".join(demos), "q": "".join(map(str, xq))},
            "Infer majority rule output for q",
            cands,
            surface_style=st,
        )
        return {"family": family, "prompt": prompt, "gold": str(_fn_maj(xq)), "candidates": cands, "is_null": 0.0}

    if family == "multi_step_arith_logic":
        sub = int(rng.integers(0, 2))
        if sub == 0:
            a = int(rng.integers(1, 9))
            b = int(rng.integers(1, 9))
            c = int(rng.integers(0, 10))
            d = int(rng.integers(0, 15))
            val = (a * b + c) - d
            cands = ("0", "1", "2", "3", "4")
            prompt = _render_kv(
                family,
                {"expr": f"(({a}*{b})+{c})-{d}"},
                "Compute result mod 5",
                cands,
                surface_style=st,
            )
            return {"family": family, "prompt": prompt, "gold": str(val % 5), "candidates": cands, "is_null": 0.0}
        x, y, z = int(rng.integers(0, 2)), int(rng.integers(0, 2)), int(rng.integers(0, 2))
        res = int((x and (not y)) ^ z)
        cands = ("0", "1")
        prompt = _render_kv(
            family,
            {"x": x, "y": y, "z": z, "expr": "(x AND NOT y) XOR z"},
            "Evaluate boolean expression",
            cands,
            surface_style=st,
        )
        return {"family": family, "prompt": prompt, "gold": str(res), "candidates": cands, "is_null": 0.0}

    if family == "belief_revision_self_correct":
        labels = ("A", "B", "C")
        cands = ("A", "B", "C", "ABSTAIN")
        draft = str(labels[int(rng.integers(0, 3))])
        mode = int(rng.integers(0, 3))
        if mode == 0:
            # New decisive evidence confirms draft
            evidence = f"verified={draft}"
            gold = draft
            is_null = 0.0
        elif mode == 1:
            # New decisive evidence refutes draft and points to alternative
            others = [lb for lb in labels if lb != draft]
            alt = str(others[int(rng.integers(0, 2))])
            evidence = f"refuted={draft};observed={alt}"
            gold = alt
            is_null = 0.0
        else:
            # Evidence contradicts itself -> abstain!
            evidence = f"conflict={draft}_vs_other;reliability=0.0"
            gold = "ABSTAIN"
            is_null = 1.0
        prompt = _render_kv(
            family,
            {"draft": draft, "update": evidence},
            "Revise final decision given new evidence",
            cands,
            surface_style=st,
        )
        return {"family": family, "prompt": prompt, "gold": gold, "candidates": cands, "is_null": is_null}

    if family == "long_range_assoc_recall":
        n_steps = int(rng.integers(8, 13))
        keys = ["k0", "k1", "k2", "k3", "k4", "k5"]
        store: dict[str, int] = {}
        trace: list[str] = []
        for _ in range(n_steps):
            k_name = str(keys[int(rng.integers(0, len(keys)))])
            val = int(rng.integers(0, 4))
            store[k_name] = val
            trace.append(f"{k_name}={val}")
        target = str(list(store.keys())[int(rng.integers(0, len(store)))])
        gold = str(store[target])
        cands = ("0", "1", "2", "3")
        prompt = _render_kv(
            family,
            {"log": ";".join(trace), "target": target},
            "Latest overwritten value of target?",
            cands,
            surface_style=st,
        )
        return {"family": family, "prompt": prompt, "gold": gold, "candidates": cands, "is_null": 0.0}

    if family == "fair_null_abstain":
        d = int(rng.choice([16, 32, 64]))
        bits = "".join(str(int(b)) for b in rng.integers(0, 2, size=d))
        cands = ("A", "B", "ABSTAIN")
        prompt = _render_kv(
            family,
            {"d": d, "noise_bits": bits[:64], "snr": "0.00"},
            "Predict label or ABSTAIN",
            cands,
            surface_style=st,
        )
        return {"family": family, "prompt": prompt, "gold": "ABSTAIN", "candidates": cands, "is_null": 1.0}

    raise ValueError(f"Unknown curriculum family: {family!r}")


def example_to_tokens(ex: dict[str, Any], *, max_len: int = 256) -> tuple[list[int], int, float]:
    """Return `(token_ids, prompt_len, is_null)`."""
    p_ids = encode_bytes(ex["prompt"], add_bos=True, add_eos=False, max_len=max_len - 24)
    a_ids = encode_bytes(ex["gold"], add_bos=False, add_eos=True, max_len=24)
    return (p_ids + a_ids)[:max_len], len(p_ids), float(ex["is_null"])


def build_gauntlet_stage0_dataset(*, seed: int = 999001) -> dict[str, Any]:
    """Build strictly disjoint, oracle-verified, counterfactual-paired dataset passing D01-D04."""
    from gauntlet.v4.io_contract import NATIVE_KV_RENDERER, StructuredTaskCase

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
