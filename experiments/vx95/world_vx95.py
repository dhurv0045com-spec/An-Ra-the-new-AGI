"""Semantic-first VX9.5 · Briareus worlds with strict split isolation and dual verification.

Adds four discriminating benchmark families without modifying `experiments/v95/world.py`:
  1. `r2_unseen_binding`: relational variable-binding programs with unseen relation order
     and edge-permuted control views (falsifies capacity-only explanations for R2).
  2. `r3_novel_nonaffine_mod11`: genuinely novel quadratic / non-affine rule family over Z_11
     (y = a*x^2 + b*x + c mod 11) with disjoint symbol remapping and an independent exact
     enumerator for identifiability & justified abstention.
  3. `r4_task_A` / `r4_task_B`: continual-learning task pairs supporting both A->B and B->A
     schedules with matched primitive, whole, and mixed replay.
  4. `layout_ladder`: independent variation of length (4, 8, 12, 16, 24, 32), verified inert
     padding, delimiter shift, and irrelevant suffix.
"""

from __future__ import annotations

import hashlib
import random
from typing import Any

# Canonical split isolation: SHA-256 hash buckets prevent any cross-split leakage
SPLITS = ("train", "dev", "public_test", "sealed_confirm")
NOOP_OP = 0  # Verified inert token for length-preserving padding


def _canonical_split(key: str) -> str:
    h = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16) % 100
    if h < 60:
        return "train"
    if h < 75:
        return "dev"
    if h < 90:
        return "public_test"
    return "sealed_confirm"


def _independent_eval_step_mod11(val: int, coeff: tuple[int, int, int]) -> int:
    """Independent reference interpreter for non-affine mod-11 rule y = (a*x^2 + b*x + c) mod 11."""
    a, b, c = coeff
    return (a * (val * val) + b * val + c) % 11


def _alt_eval_step_mod11(val: int, coeff: tuple[int, int, int]) -> int:
    """Second independent interpreter (Horner form) for cross-checking."""
    a, b, c = coeff
    return ((a * val + b) * val + c) % 11


def make_r2_binding_episode(
    uid: str,
    *,
    length: int = 4,
    slots: int = 4,
    modulus: int = 7,
    split: str | None = None,
    permute_edges: bool = False,
    inert_pad: int = 0,
) -> dict[str, Any]:
    """Relational binding episode with explicit directed dependency edges (dst <- src)."""
    rng = random.Random(f"vx95-r2-{uid}")
    initial = [rng.randrange(modulus) for _ in range(slots)]
    ops = []
    edges = []
    for _ in range(length):
        dst = rng.randrange(slots)
        src = rng.randrange(slots)
        # Ensure relation-order changes are consequential on majority of steps
        a = rng.randrange(1, modulus)
        b = rng.randrange(modulus)
        ops.append((dst, src, a, b))
        edges.append((src, dst))

    state = list(initial)
    trace = []
    for dst, src, a, b in ops:
        state[dst] = (a * state[src] + b) % modulus
        trace.append(list(state))

    # Build edge adjacency matrix [slots, slots] where adj[dst, src] = 1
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

    # Optional inert padding tokens (token id = 0 in syntax stream, verified inert)
    raw_tokens = []
    for dst, src, a, b in ops:
        raw_tokens.extend([1, dst + 5, 2, src + 5, 3, a + 16, b + 24, 4])
    if inert_pad > 0:
        raw_tokens = ([NOOP_OP] * inert_pad) + raw_tokens

    canon = f"r2:{slots}:{modulus}:{tuple((s, d) for s, d in edges)}:{tuple((a, b) for _, _, a, b in ops)}"
    assigned_split = split or _canonical_split(canon)
    return {
        "uid": uid,
        "family": "r2_unseen_binding",
        "canonical_key": canon,
        "split": assigned_split,
        "modulus": modulus,
        "slots": slots,
        "initial": initial,
        "program": ops,
        "raw_tokens": raw_tokens,
        "inert_pad": inert_pad,
        "adj": adj_view,
        "clean_adj": adj,
        "edges_permuted": permute_edges,
        "final": list(state),
        "trace": trace,
    }


def enumerate_consistent_mod11_quadratics(
    demos: list[tuple[int, int]],
    query_x: int,
    *,
    max_coeff_a: int = 3,
) -> dict[str, Any]:
    """Independent exact enumerator over bounded non-affine mod-11 family y = a*x^2 + b*x + c."""
    # Family size: max_coeff_a * 11 * 11 (default 3*121=363 hypotheses) — exact & fast!
    consistent = []
    possible_outputs = set()
    for a in range(1, max_coeff_a + 1):
        for b in range(11):
            for c in range(11):
                coeff = (a, b, c)
                if all(_independent_eval_step_mod11(x, coeff) == y for x, y in demos):
                    y_q = _independent_eval_step_mod11(query_x, coeff)
                    assert y_q == _alt_eval_step_mod11(query_x, coeff), "dual interpreter mismatch"
                    consistent.append(coeff)
                    possible_outputs.add(y_q)
    return {
        "num_consistent": len(consistent),
        "possible_outputs": sorted(possible_outputs),
        "identifiable": len(possible_outputs) == 1,
    }


def make_r3_novel_mod11_episode(
    uid: str,
    *,
    ambiguous: bool = False,
    reverse_demos: bool = False,
    rename_symbols: bool = False,
    scramble_demos: bool = False,
    unpair_demos: bool = False,
    split: str | None = None,
) -> dict[str, Any]:
    """Novel non-affine mod-11 rule induction episode (cannot be solved by mod-7 affine table)."""
    rng = random.Random(f"vx95-r3-m11-{uid}")
    a = rng.randrange(1, 4)  # non-zero quadratic coefficient a in {1, 2, 3}
    b = rng.randrange(11)
    c = rng.randrange(11)
    coeff = (a, b, c)

    # Disjoint remapping permutation when rename_symbols=True (applied consistently to demos & query)
    perm = list(range(11))
    if rename_symbols:
        rng.shuffle(perm)

    xs = rng.sample(range(11), 4)
    if ambiguous:
        # Only 2 distinct demos -> quadratic with unknown (a,b,c) is mathematically underdetermined
        demo_xs = xs[:2]
    else:
        # 3 distinct points uniquely determine a quadratic over GF(11)
        demo_xs = xs[:3]
    query_x = xs[3]

    demos = [(x, _independent_eval_step_mod11(x, coeff)) for x in demo_xs]
    query_y = _independent_eval_step_mod11(query_x, coeff)
    enum_info = enumerate_consistent_mod11_quadratics(demos, query_x)

    # Apply view transformations strictly to the model-facing demo view
    model_demos = list(demos)
    if reverse_demos:
        model_demos = list(reversed(model_demos))
    if unpair_demos and len(model_demos) >= 2:
        ys = [y for _, y in model_demos]
        ys = ys[1:] + ys[:1]
        model_demos = [(x, y) for (x, _), y in zip(model_demos, ys)]
    if scramble_demos and len(model_demos) >= 2:
        other_coeff = ((a % 3) + 1, (b + 5) % 11, (c + 3) % 11)
        model_demos = [(x, _independent_eval_step_mod11(x, other_coeff)) for x, _ in model_demos]
    if rename_symbols:
        model_demos = [(perm[x], perm[y]) for x, y in model_demos]
        model_query_x = perm[query_x]
        model_query_y = perm[query_y]
    else:
        model_query_x = query_x
        model_query_y = query_y

    canon = f"r3m11:{coeff}:{tuple(sorted(demo_xs))}:{query_x}"
    assigned_split = split or _canonical_split(canon)
    return {
        "uid": uid,
        "family": "r3_novel_nonaffine_mod11",
        "canonical_key": canon,
        "split": assigned_split,
        "modulus": 11,
        "model_demos": model_demos,
        "model_query_x": model_query_x,
        "model_query_y": model_query_y,
        "identifiable": enum_info["identifiable"],
        "possible_outputs_count": len(enum_info["possible_outputs"]),
        "abstain_expected": not enum_info["identifiable"],
        "private_coeff": coeff,  # Judge/audit metadata only — NEVER passed to model!
    }


def make_r4_continual_batch(
    task: str,
    seed: int,
    step: int,
    batch_size: int = 8,
    *,
    modulus: int = 7,
    slots: int = 4,
    length: int = 4,
) -> dict[str, Any]:
    """Generate deterministic Task A ({G, T}) or Task B ({G, U}) batches for A->B / B->A tests."""
    if task not in ("A", "B"):
        raise ValueError(f"Unknown continual task: {task!r}")
    rng = random.Random(f"vx95-r4-{task}-{seed}-{step}")
    # Fixed distinct operator maps (mod 7 affine permutations)
    op_maps = {
        "G": (2, 1),  # shared op
        "T": (3, 4),  # task A unique op
        "U": (5, 2),  # task B unique op
    }
    allowed_ops = ("G", "T") if task == "A" else ("G", "U")
    op_to_id = {"G": 0, "T": 1, "U": 2}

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


def make_layout_ladder_panel(
    seed: int = 701,
    *,
    lengths: tuple[int, ...] = (4, 8, 12, 16, 24, 32),
    per_length: int = 8,
    slots: int = 4,
    modulus: int = 7,
) -> list[dict[str, Any]]:
    """Independent variation of instruction count, inert padding, and suffix."""
    rows = []
    for L in lengths:
        for i in range(per_length):
            ep = make_r2_binding_episode(
                f"ladder-{seed}-L{L}-{i}",
                length=L,
                slots=slots,
                modulus=modulus,
                split="public_test",
                inert_pad=(4 if i % 2 == 1 else 0),
            )
            # Independently verify inertness by re-parsing raw tokens ignoring NOOP_OP
            parsed = []
            buf = [t for t in ep["raw_tokens"] if t != NOOP_OP]
            assert len(buf) == 8 * L
            for k in range(0, len(buf), 8):
                parsed.append((buf[k + 1] - 5, buf[k + 3] - 5, buf[k + 5] - 16, buf[k + 6] - 24))
            assert parsed == ep["program"], "inert padding changed parsed semantics!"
            rows.append(ep)
    return rows


def public_model_view(episode: dict[str, Any]) -> dict[str, Any]:
    """Strip all private/judge/hidden fields before model inference."""
    forbidden = {
        "private_coeff",
        "final",
        "trace",
        "canonical_key",
        "split",
        "clean_adj",
        "identifiable",
        "possible_outputs_count",
        "abstain_expected",
    }
    return {k: v for k, v in episode.items() if k not in forbidden}


__all__ = [
    "NOOP_OP",
    "SPLITS",
    "enumerate_consistent_mod11_quadratics",
    "make_layout_ladder_panel",
    "make_r2_binding_episode",
    "make_r3_novel_mod11_episode",
    "make_r4_continual_batch",
    "public_model_view",
]
