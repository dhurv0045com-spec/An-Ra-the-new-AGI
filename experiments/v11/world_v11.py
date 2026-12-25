"""Training-only auxiliary supervision worlds for ELENDIL V11 · Briareus V5.

Zero hints at inference: all evaluation runs directly against the untouched V10
`gauntlet_v10_stress` anti-shortcut battery (`T1..T5`), passing ONLY public inputs.
"""

from __future__ import annotations

import random
import re
from typing import Any

from experiments.v10.world_v10 import (
    DISTRACTOR_END,
    DISTRACTOR_START,
    NOOP_OP,
    _eval_quad_mod11,
    _independent_eval_code_trace,
    enumerate_consistent_mod11_quadratics,
)

_RE_ASSIGN = re.compile(r"^r(\d+)=\((\d+)\*r(\d+)\+(\d+)\)%(\d+)$")
_RE_IF = re.compile(r"^if r(\d+)>=(\d+): r(\d+)=\((\d+)\*r(\d+)\+(\d+)\)%(\d+)$")


def make_v11_binding_episode(
    uid: str,
    *,
    length: int = 4,
    slots: int = 4,
    modulus: int = 7,
    split: str = "train",
    inert_pad: int = 0,
    distractor_tokens: int = 0,
    interleave_pad: bool = False,
    all_written: bool = True,
) -> dict[str, Any]:
    """Binding episode with training-only per-step `(dst, src, a, b, trace)` targets."""
    rng = random.Random(f"v11-r2-{uid}")
    initial = [rng.randrange(modulus) for _ in range(slots)]
    if all_written and length >= slots:
        dst_seq = list(range(slots))
        rng.shuffle(dst_seq)
        dst_seq.extend(rng.randrange(slots) for _ in range(length - slots))
    else:
        dst_seq = [rng.randrange(slots) for _ in range(length)]

    ops: list[tuple[int, int, int, int]] = []
    edges: list[tuple[int, int]] = []
    state = list(initial)
    step_trace: list[list[int]] = []
    for dst in dst_seq:
        src = rng.randrange(slots)
        a = rng.randrange(1, modulus)
        b = rng.randrange(modulus)
        ops.append((dst, src, a, b))
        edges.append((src, dst))
        state[dst] = (a * state[src] + b) % modulus
        step_trace.append(list(state))

    adj = [[0 for _ in range(slots)] for _ in range(slots)]
    for src, dst in edges:
        adj[dst][src] = 1

    raw_tokens: list[int] = [NOOP_OP] * inert_pad if inert_pad > 0 else []
    for idx, (dst, src, a, b) in enumerate(ops):
        if distractor_tokens > 0 and idx == length // 2:
            inner = [rng.randrange(202, 230) for _ in range(distractor_tokens)]
            raw_tokens.extend([DISTRACTOR_START, *inner, DISTRACTOR_END])
        raw_tokens.extend([1, dst + 5, 2, src + 5, 3, a + 16, b + 32, 4])
        if interleave_pad and idx % 2 == 0 and idx < length - 1:
            raw_tokens.append(NOOP_OP)

    return {
        "uid": uid,
        "split": split,
        "modulus": modulus,
        "slots": slots,
        "initial": initial,
        "program": ops,
        "raw_tokens": raw_tokens,
        "adj": adj,
        "final": list(state),
        # Training-only auxiliary supervision targets (NEVER passed to model.forward!)
        "step_dst": [op[0] for op in ops],
        "step_src": [op[1] for op in ops],
        "step_a": [op[2] for op in ops],
        "step_b": [op[3] for op in ops],
        "step_trace": step_trace,
    }


def make_v11_code_trace_episode(
    uid: str,
    *,
    length: int = 4,
    slots: int = 4,
    modulus: int = 7,
    with_branch: bool = True,
    with_distractor: bool = True,
    split: str = "train",
    all_written: bool = False,
) -> dict[str, Any]:
    """Dual-verified mini-Python trace with training-only per-step parse & branch targets."""
    rng = random.Random(f"v11-code-{uid}")
    initial = [rng.randrange(modulus) for _ in range(slots)]
    state = list(initial)
    if all_written and length >= slots:
        dst_seq = list(range(slots))
        rng.shuffle(dst_seq)
        dst_seq.extend(rng.randrange(slots) for _ in range(length - slots))
    else:
        dst_seq = [rng.randrange(slots) for _ in range(length)]

    lines = [" ".join(f"r{i}={v}" for i, v in enumerate(initial))]
    s_dst, s_src, s_a, s_b, s_cond_r, s_taken = [], [], [], [], [], []
    step_trace: list[list[int]] = []

    for t, dst in enumerate(dst_seq):
        if with_distractor and t == length // 2:
            d_val = rng.randrange(10, 99)
            lines.append(f"# note: skip {d_val}")
        src = rng.randrange(slots)
        a = rng.randrange(1, modulus)
        b = rng.randrange(modulus)
        use_if = with_branch and (rng.random() < 0.45)
        if use_if:
            cond_r = rng.randrange(slots)
            thresh = rng.randrange(1, modulus)
            lines.append(f"if r{cond_r}>={thresh}: r{dst}=({a}*r{src}+{b})%{modulus}")
            taken = state[cond_r] >= thresh
            if taken:
                state[dst] = (a * state[src] + b) % modulus
            s_cond_r.append(cond_r)
            s_taken.append(1.0 if taken else 0.0)
        else:
            lines.append(f"r{dst}=({a}*r{src}+{b})%{modulus}")
            state[dst] = (a * state[src] + b) % modulus
            s_cond_r.append(-1)
            s_taken.append(1.0)
        s_dst.append(dst)
        s_src.append(src)
        s_a.append(a)
        s_b.append(b)
        step_trace.append(list(state))

    text = "\n".join(lines)
    reparsed = _independent_eval_code_trace(text, initial)
    assert reparsed == state, f"V11 code trace dual-eval mismatch: {reparsed} != {state}"

    raw_bytes = [b + 1 for b in text.encode("utf-8")]
    return {
        "uid": uid,
        "split": split,
        "modulus": modulus,
        "slots": slots,
        "initial": initial,
        "text": text,
        "raw_bytes": raw_bytes,
        "n_steps": length,
        "final": list(state),
        # Training-only auxiliary supervision targets (NEVER passed to model.forward!)
        "step_dst": s_dst,
        "step_src": s_src,
        "step_a": s_a,
        "step_b": s_b,
        "step_cond_r": s_cond_r,
        "step_branch_taken": s_taken,
        "step_trace": step_trace,
    }


def make_v11_r3_mod11_episode(
    uid: str,
    *,
    ambiguous: bool = False,
    unpair_demos: bool = False,
    split: str = "train",
) -> dict[str, Any]:
    """Non-affine mod-11 episode exposing ALL 8 unseen rows `(x ∉ demo_xs)` for training CE."""
    rng = random.Random(f"v11-r3-m11-{uid}")
    a = rng.randrange(1, 4)
    b = rng.randrange(11)
    c = rng.randrange(11)
    coeff = (a, b, c)

    xs = rng.sample(range(11), 4)
    demo_xs = xs[:2] if ambiguous else xs[:3]
    query_x = xs[3]
    demos = [(x, _eval_quad_mod11(x, coeff)) for x in demo_xs]
    query_y = _eval_quad_mod11(query_x, coeff)
    enum_info = enumerate_consistent_mod11_quadratics(demos, query_x)

    demo_set = set(demo_xs)
    all_unseen_xs = [x for x in range(11) if x not in demo_set]
    all_unseen_ys = [_eval_quad_mod11(x, coeff) for x in all_unseen_xs]
    # Pad to length 9 when ambiguous (2 demos -> 9 unseen) vs 8 (3 demos -> 8 unseen) via mask
    if len(all_unseen_xs) > 8:
        all_unseen_xs = all_unseen_xs[:8]
        all_unseen_ys = all_unseen_ys[:8]

    model_demos = list(demos)
    if unpair_demos and len(model_demos) >= 2:
        ys = [y for _, y in model_demos]
        ys = ys[1:] + ys[:1]
        model_demos = [(x, y) for (x, _), y in zip(model_demos, ys)]

    return {
        "uid": uid,
        "split": split,
        "modulus": 11,
        "model_demos": model_demos,
        "model_query_x": query_x,
        "model_query_y": query_y,
        "abstain_expected": not enum_info["identifiable"],
        # Training-only all-unseen-row targets (ZERO demo-copy supervision!)
        "all_unseen_xs": all_unseen_xs,
        "all_unseen_ys": all_unseen_ys,
    }


__all__ = [
    "make_v11_binding_episode",
    "make_v11_code_trace_episode",
    "make_v11_r3_mod11_episode",
]
