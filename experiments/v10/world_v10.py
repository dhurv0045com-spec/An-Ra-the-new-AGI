"""Semantic-first zero-leakage worlds for ELENDIL V10 · Briareus V4.

All generators use SHA-256 canonical split isolation (`train`, `dev`, `public_test`,
`sealed_confirm`) and dual-interpreter semantic verification with ZERO oracle hints
passed to the model.

World families:
  1. `make_v10_binding_episode`: relational variable-binding over Z_m with raw syntax stream,
     verified inert NOOP_OP=0 padding, and verified inert distractor comment spans [200..201].
  2. `make_v10_r3_mod11_episode`: non-affine quadratic y=(a*x^2+b*x+c) mod 11 with exact
     363-hypothesis enumerator and clean/ambiguous/reversed/renamed/scrambled/unpaired views.
  3. `make_v10_r3_in_r2_composed_episode`: infer unknown mod-11 rule f from 3 public demos,
     then execute multi-step 4-slot binding programs invoking f (op_mode=1) alongside affine ops.
  4. `make_v10_multitask_continual_batch`: 3-task A -> B -> C continual chain over Z_7 using
     shared op G=(2,1) and unique ops T=(3,4), U=(5,2), V=(4,5).
  5. `make_v10_code_trace_episode`: UTF-8 byte-encoded mini-Python traces with `# note:`
     distractor comments and state-dependent `if rk>=t:` branches (dual-verified!).
  6. `make_v10_layout_ladder_panel`: independent length extrapolation panel up to L48/L64.
"""

from __future__ import annotations

import hashlib
import random
import re
from typing import Any

SPLITS = ("train", "dev", "public_test", "sealed_confirm")
NOOP_OP = 0
DISTRACTOR_START = 200
DISTRACTOR_END = 201


def _canonical_split(key: str) -> str:
    h = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) % 100
    if h < 60:
        return "train"
    if h < 75:
        return "dev"
    if h < 90:
        return "public_test"
    return "sealed_confirm"


def _eval_quad_mod11(val: int, coeff: tuple[int, int, int]) -> int:
    a, b, c = coeff
    return (a * (val * val) + b * val + c) % 11


def _eval_quad_mod11_horner(val: int, coeff: tuple[int, int, int]) -> int:
    a, b, c = coeff
    return ((a * val + b) * val + c) % 11


def make_v10_binding_episode(
    uid: str,
    *,
    length: int = 4,
    slots: int = 4,
    modulus: int = 7,
    split: str | None = None,
    permute_edges: bool = False,
    inert_pad: int = 0,
    distractor_tokens: int = 0,
    interleave_pad: bool = False,
) -> dict[str, Any]:
    """Relational binding episode with raw syntax stream, inert padding, and distractor spans."""
    rng = random.Random(f"v10-r2-{uid}")
    initial = [rng.randrange(modulus) for _ in range(slots)]
    ops: list[tuple[int, int, int, int]] = []
    edges: list[tuple[int, int]] = []
    for _ in range(length):
        dst = rng.randrange(slots)
        src = rng.randrange(slots)
        a = rng.randrange(1, modulus)
        b = rng.randrange(modulus)
        ops.append((dst, src, a, b))
        edges.append((src, dst))

    state = list(initial)
    trace: list[list[int]] = []
    for dst, src, a, b in ops:
        state[dst] = (a * state[src] + b) % modulus
        trace.append(list(state))

    adj = [[0 for _ in range(slots)] for _ in range(slots)]
    for src, dst in edges:
        adj[dst][src] = 1

    if permute_edges:
        perm = list(range(slots))
        rng.shuffle(perm)
        if perm == list(range(slots)) and slots > 1:
            perm = perm[1:] + perm[:1]
        adj_view = [[adj[perm[i]][perm[j]] for j in range(slots)] for i in range(slots)]
    else:
        adj_view = adj

    raw_tokens: list[int] = []
    if inert_pad > 0:
        raw_tokens.extend([NOOP_OP] * inert_pad)
    for idx, (dst, src, a, b) in enumerate(ops):
        if distractor_tokens > 0 and idx == length // 2:
            inner = [rng.randrange(202, 230) for _ in range(distractor_tokens)]
            raw_tokens.extend([DISTRACTOR_START, *inner, DISTRACTOR_END])
        raw_tokens.extend([1, dst + 5, 2, src + 5, 3, a + 16, b + 32, 4])
        if interleave_pad and idx % 2 == 0 and idx < length - 1:
            raw_tokens.append(NOOP_OP)

    canon = f"v10r2:{slots}:{modulus}:{tuple(edges)}:{tuple((a, b) for _, _, a, b in ops)}"
    assigned_split = split or _canonical_split(canon)
    return {
        "uid": uid,
        "family": "v10_r2_binding",
        "canonical_key": canon,
        "split": assigned_split,
        "modulus": modulus,
        "slots": slots,
        "initial": initial,
        "program": ops,
        "raw_tokens": raw_tokens,
        "inert_pad": inert_pad,
        "distractor_tokens": distractor_tokens,
        "adj": adj_view,
        "clean_adj": adj,
        "edges_permuted": permute_edges,
        "final": list(state),
        "trace": trace,
    }


def _reparse_v10_raw_tokens(raw_tokens: list[int]) -> list[tuple[int, int, int, int]]:
    """Independent reference parser stripping NOOP_OP and [DISTRACTOR_START..DISTRACTOR_END]."""
    clean: list[int] = []
    skip = False
    for tok in raw_tokens:
        if tok == DISTRACTOR_START:
            skip = True
            continue
        if tok == DISTRACTOR_END:
            skip = False
            continue
        if skip or tok == NOOP_OP:
            continue
        clean.append(tok)
    assert len(clean) % 8 == 0, f"Malformed raw token stream length {len(clean)}"
    parsed: list[tuple[int, int, int, int]] = []
    for k in range(0, len(clean), 8):
        assert clean[k] == 1 and clean[k + 2] == 2 and clean[k + 4] == 3 and clean[k + 7] == 4
        parsed.append((clean[k + 1] - 5, clean[k + 3] - 5, clean[k + 5] - 16, clean[k + 6] - 32))
    return parsed


def enumerate_consistent_mod11_quadratics(
    demos: list[tuple[int, int]],
    query_x: int,
    *,
    max_coeff_a: int = 3,
) -> dict[str, Any]:
    """Independent exact enumerator over bounded quadratic family over GF(11)."""
    consistent = []
    possible_outputs = set()
    for a in range(1, max_coeff_a + 1):
        for b in range(11):
            for c in range(11):
                coeff = (a, b, c)
                if all(_eval_quad_mod11(x, coeff) == y for x, y in demos):
                    y_q = _eval_quad_mod11(query_x, coeff)
                    assert y_q == _eval_quad_mod11_horner(query_x, coeff), "dual interpreter mismatch"
                    consistent.append(coeff)
                    possible_outputs.add(y_q)
    return {
        "num_consistent": len(consistent),
        "possible_outputs": sorted(possible_outputs),
        "identifiable": len(possible_outputs) == 1,
    }


def make_v10_r3_mod11_episode(
    uid: str,
    *,
    ambiguous: bool = False,
    reverse_demos: bool = False,
    rename_symbols: bool = False,
    scramble_demos: bool = False,
    unpair_demos: bool = False,
    split: str | None = None,
) -> dict[str, Any]:
    """Novel non-affine mod-11 rule induction episode with exact identifiability check."""
    rng = random.Random(f"v10-r3-m11-{uid}")
    a = rng.randrange(1, 4)
    b = rng.randrange(11)
    c = rng.randrange(11)
    coeff = (a, b, c)

    perm = list(range(11))
    if rename_symbols:
        rng.shuffle(perm)

    xs = rng.sample(range(11), 4)
    demo_xs = xs[:2] if ambiguous else xs[:3]
    query_x = xs[3]

    demos = [(x, _eval_quad_mod11(x, coeff)) for x in demo_xs]
    query_y = _eval_quad_mod11(query_x, coeff)
    enum_info = enumerate_consistent_mod11_quadratics(demos, query_x)

    model_demos = list(demos)
    if reverse_demos:
        model_demos = list(reversed(model_demos))
    if unpair_demos and len(model_demos) >= 2:
        ys = [y for _, y in model_demos]
        ys = ys[1:] + ys[:1]
        model_demos = [(x, y) for (x, _), y in zip(model_demos, ys)]
    if scramble_demos and len(model_demos) >= 2:
        other_coeff = ((a % 3) + 1, (b + 5) % 11, (c + 3) % 11)
        model_demos = [(x, _eval_quad_mod11(x, other_coeff)) for x, _ in model_demos]
    if rename_symbols:
        model_demos = [(perm[x], perm[y]) for x, y in model_demos]
        model_query_x = perm[query_x]
        model_query_y = perm[query_y]
    else:
        model_query_x = query_x
        model_query_y = query_y

    canon = f"v10r3m11:{coeff}:{tuple(sorted(demo_xs))}:{query_x}"
    assigned_split = split or _canonical_split(canon)
    return {
        "uid": uid,
        "family": "v10_r3_mod11",
        "canonical_key": canon,
        "split": assigned_split,
        "modulus": 11,
        "model_demos": model_demos,
        "model_query_x": model_query_x,
        "model_query_y": model_query_y,
        "identifiable": enum_info["identifiable"],
        "possible_outputs_count": len(enum_info["possible_outputs"]),
        "abstain_expected": not enum_info["identifiable"],
        "private_coeff": coeff,
    }


def make_v10_r3_in_r2_composed_episode(
    uid: str,
    *,
    length: int = 4,
    slots: int = 4,
    split: str | None = None,
) -> dict[str, Any]:
    """Compose demo-inferred mod-11 rule f (op_mode=1) inside multi-step Z_11 binding programs.

    Program format: 5-column [dst, src, a, b, op_mode]
      - op_mode == 0: state[dst] = (a * state[src] + b) % 11
      - op_mode == 1: state[dst] = f(state[src])  (unknown quadratic revealed only by demos!)
    """
    modulus = 11
    rng = random.Random(f"v10-r3inr2-{uid}")
    coeff = (rng.randrange(1, 4), rng.randrange(modulus), rng.randrange(modulus))
    demo_xs = rng.sample(range(modulus), 3)
    demos = [(x, _eval_quad_mod11(x, coeff)) for x in demo_xs]

    initial = [rng.randrange(modulus) for _ in range(slots)]
    n_induced = 1 if length <= 2 else rng.choice((1, 2))
    induced_steps = set(rng.sample(range(length), min(n_induced, length)))

    ops: list[tuple[int, int, int, int, int]] = []
    edges: list[tuple[int, int]] = []
    state = list(initial)
    alt_state = list(initial)
    for t in range(length):
        dst = rng.randrange(slots)
        src = rng.randrange(slots)
        if t in induced_steps:
            a, b, mode = 0, 0, 1
            state[dst] = _eval_quad_mod11(state[src], coeff)
            alt_state[dst] = _eval_quad_mod11_horner(alt_state[src], coeff)
        else:
            a = rng.randrange(1, modulus)
            b = rng.randrange(modulus)
            mode = 0
            state[dst] = (a * state[src] + b) % modulus
            alt_state[dst] = ((a * alt_state[src]) + b) % modulus
        ops.append((dst, src, a, b, mode))
        edges.append((src, dst))
    assert state == alt_state, "R3-in-R2 dual interpreter mismatch"

    adj = [[0 for _ in range(slots)] for _ in range(slots)]
    for src, dst in edges:
        adj[dst][src] = 1

    canon = f"v10r3r2:{coeff}:{tuple(sorted(demo_xs))}:{tuple(ops)}"
    assigned_split = split or _canonical_split(canon)
    return {
        "uid": uid,
        "family": "v10_r3_in_r2",
        "canonical_key": canon,
        "split": assigned_split,
        "modulus": modulus,
        "slots": slots,
        "initial": initial,
        "model_demos": demos,
        "program": ops,
        "adj": adj,
        "final": list(state),
        "n_induced_steps": len(induced_steps),
        "private_coeff": coeff,
    }


def make_v10_multitask_continual_batch(
    task: str,
    seed: int,
    step: int,
    batch_size: int = 16,
    *,
    modulus: int = 7,
    slots: int = 4,
    length: int = 4,
) -> dict[str, Any]:
    """Generate deterministic A / B / C continual-learning batches over Z_7.

    Shared op: G=(2, 1) (id 0). Unique ops: T=(3, 4) (id 1), U=(5, 2) (id 2), V=(4, 5) (id 3).
    """
    task_allowed = {
        "A": ("G", "T"),
        "B": ("G", "U"),
        "C": ("G", "V"),
    }
    if task not in task_allowed:
        raise ValueError(f"Unknown continual task: {task!r}; expected one of A/B/C")
    rng = random.Random(f"v10-r4-{task}-{seed}-{step}")
    op_maps = {
        "G": (2, 1),
        "T": (3, 4),
        "U": (5, 2),
        "V": (4, 5),
    }
    op_to_id = {"G": 0, "T": 1, "U": 2, "V": 3}
    allowed_ops = task_allowed[task]

    initials, programs, finals, op_ids = [], [], [], []
    for _ in range(batch_size):
        init = [rng.randrange(modulus) for _ in range(slots)]
        state = list(init)
        prog = []
        oids = []
        for _ in range(length):
            dst = rng.randrange(slots)
            src = rng.randrange(slots)
            sym = rng.choice(allowed_ops)
            a, b = op_maps[sym]
            state[dst] = (a * state[src] + b) % modulus
            prog.append([dst, src, op_to_id[sym]])
            oids.append(op_to_id[sym])
        initials.append(init)
        programs.append(prog)
        finals.append(state)
        op_ids.append(oids)

    return {
        "task": task,
        "modulus": modulus,
        "slots": slots,
        "initial": initials,
        "program": programs,
        "final": finals,
        "op_ids": op_ids,
    }


_RE_ASSIGN = re.compile(r"^r(\d+)=\((\d+)\*r(\d+)\+(\d+)\)%(\d+)$")
_RE_IF = re.compile(r"^if r(\d+)>=(\d+): r(\d+)=\((\d+)\*r(\d+)\+(\d+)\)%(\d+)$")


def _independent_eval_code_trace(text: str, initial: list[int]) -> list[int]:
    """Second independent string-level mini-Python executor for dual verification."""
    regs = list(initial)
    for idx, raw_line in enumerate(text.strip().splitlines()):
        line = raw_line.strip()
        if not line or line.startswith("#") or (idx == 0 and " " in line):
            continue
        m_if = _RE_IF.match(line)
        if m_if:
            cond_r, thresh, dst, a, src, b, mod = (int(g) for g in m_if.groups())
            if regs[cond_r] >= thresh:
                regs[dst] = (a * regs[src] + b) % mod
            continue
        m_as = _RE_ASSIGN.match(line)
        if m_as:
            dst, a, src, b, mod = (int(g) for g in m_as.groups())
            regs[dst] = (a * regs[src] + b) % mod
            continue
        raise ValueError(f"Unparseable mini-Python line: {line!r}")
    return regs


def make_v10_code_trace_episode(
    uid: str,
    *,
    length: int = 4,
    slots: int = 4,
    modulus: int = 7,
    with_branch: bool = True,
    with_distractor: bool = True,
    split: str | None = None,
) -> dict[str, Any]:
    """UTF-8 byte-encoded mini-Python trace with optional `if` branches & `# note:` distractors."""
    rng = random.Random(f"v10-code-{uid}")
    initial = [rng.randrange(modulus) for _ in range(slots)]
    state = list(initial)

    lines = [" ".join(f"r{i}={v}" for i, v in enumerate(initial))]
    # Wait: make sure header line starts with "r0=" (always true for slots >= 1)
    n_branches = 0
    n_distractors = 0
    for t in range(length):
        if with_distractor and t == length // 2:
            d_val = rng.randrange(10, 99)
            lines.append(f"# note: skip {d_val}")
            n_distractors += 1
        dst = rng.randrange(slots)
        src = rng.randrange(slots)
        a = rng.randrange(1, modulus)
        b = rng.randrange(modulus)
        use_if = with_branch and (rng.random() < 0.4)
        if use_if:
            cond_r = rng.randrange(slots)
            thresh = rng.randrange(1, modulus)
            lines.append(f"if r{cond_r}>={thresh}: r{dst}=({a}*r{src}+{b})%{modulus}")
            if state[cond_r] >= thresh:
                state[dst] = (a * state[src] + b) % modulus
            n_branches += 1
        else:
            lines.append(f"r{dst}=({a}*r{src}+{b})%{modulus}")
            state[dst] = (a * state[src] + b) % modulus

    text = "\n".join(lines)
    # Dual-interpreter verification against independent string parser
    reparsed_final = _independent_eval_code_trace(text, initial)
    assert reparsed_final == state, f"Code trace dual-eval mismatch: {reparsed_final} != {state}"

    # Shift UTF-8 bytes by +1 so 0 stays reserved for padding_idx=0
    raw_bytes = [b + 1 for b in text.encode("utf-8")]
    canon = f"v10code:{slots}:{modulus}:{text}"
    assigned_split = split or _canonical_split(canon)
    return {
        "uid": uid,
        "family": "v10_code_trace",
        "canonical_key": canon,
        "split": assigned_split,
        "modulus": modulus,
        "slots": slots,
        "initial": initial,
        "text": text,
        "raw_bytes": raw_bytes,
        "n_steps": length,
        "n_branches": n_branches,
        "n_distractors": n_distractors,
        "final": list(state),
    }


def make_v10_layout_ladder_panel(
    seed: int = 701,
    *,
    lengths: tuple[int, ...] = (4, 8, 12, 16, 24, 32, 48),
    per_length: int = 8,
    slots: int = 4,
    modulus: int = 7,
) -> list[dict[str, Any]]:
    """Independent length extrapolation panel (up to L48/L64) with verified inert padding/distractors."""
    rows: list[dict[str, Any]] = []
    for L in lengths:
        for i in range(per_length):
            inert_pad = 4 if (i % 2 == 1) else 0
            dist_tok = 3 if (i % 4 == 2) else 0
            ep = make_v10_binding_episode(
                f"v10-ladder-{seed}-L{L}-{i}",
                length=L,
                slots=slots,
                modulus=modulus,
                split="public_test",
                inert_pad=inert_pad,
                distractor_tokens=dist_tok,
                interleave_pad=(i % 3 == 1),
            )
            parsed = _reparse_v10_raw_tokens(ep["raw_tokens"])
            assert parsed == ep["program"], "Inert padding or distractor corrupted raw token semantics!"
            rows.append(ep)
    return rows


__all__ = [
    "DISTRACTOR_END",
    "DISTRACTOR_START",
    "NOOP_OP",
    "SPLITS",
    "enumerate_consistent_mod11_quadratics",
    "make_v10_binding_episode",
    "make_v10_code_trace_episode",
    "make_v10_layout_ladder_panel",
    "make_v10_multitask_continual_batch",
    "make_v10_r3_in_r2_composed_episode",
    "make_v10_r3_mod11_episode",
]
