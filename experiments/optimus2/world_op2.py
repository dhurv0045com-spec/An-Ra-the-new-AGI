"""Benchmark worlds & exact-reference auditor for ANRQ · Optimus-2 (branch BALAH).

Key upgrades over Optimus-1 (`GF(23)`):
  - `OP2_MODULUS = 61` (`3,721` entries/skill; 32/32 strictly unique skills across `S1..S4`).
  - Explicit parent -> child -> grandchild dependency chain (`skill 8 -> 16=(8,5), 24=(8,2)`)
    for Causal Revision Propagation vs Local Override verification (`G2`).
  - Exact-reference upper-bound enumerator `compute_exact_reference_audit()` mirroring the
    standalone DIA-02 reference audit over `GF(61)`.
  - Raw-token multi-step register program stream with `NOOP_OP=0` padding & distractors (`G5`).
  - `15%` noisy-teacher active-query world (`G3`, evaluated on clean unqueried inputs).
"""

from __future__ import annotations

import random
from typing import Any

OP2_MODULUS = 61
ACTIVE_MODULUS = 13
NUM_SLOTS = 4
TRAIN_XS = list(range(0, 45))
UNSEEN_EVAL_XS = list(range(45, 61))

NOOP_OP = 0
DISTRACTOR_START = 200
DISTRACTOR_END = 201


def _make_table(fn, mod: int = OP2_MODULUS) -> list[int]:
    return [int(fn(x) % mod) for x in range(mod)]


def _compose(t_first: list[int], t_second: list[int]) -> list[int]:
    return [t_second[v] for v in t_first]


# Stage 1: 8 elementary GF(61) primitives (6 affine + 2 non-linear quadratics)
STAGE1_IDS = list(range(0, 8))
_S1_TABLES = [
    _make_table(lambda x: 2 * x + 1),
    _make_table(lambda x: 3 * x + 4),
    _make_table(lambda x: 5 * x + 2),
    _make_table(lambda x: 7 * x + 3),
    _make_table(lambda x: 11 * x + 6),
    _make_table(lambda x: 13 * x + 9),
    _make_table(lambda x: x * x + 1),
    _make_table(lambda x: 2 * x * x + 5),
]

# Stage 2: 8 depth-2 compositions over S1 (IDs 8..15)
STAGE2_IDS = list(range(8, 16))
STAGE2_SPECS = [(0, 1), (2, 3), (4, 5), (6, 0), (7, 1), (3, 6), (5, 7), (2, 4)]

# Stage 3: 8 depth-3 compositions over S2 o S1 (IDs 16..23; skill 16 = (8, 5) depends on 8!)
STAGE3_IDS = list(range(16, 24))
STAGE3_SPECS = [(8, 5), (9, 4), (10, 6), (11, 2), (12, 3), (13, 0), (14, 1), (15, 7)]

# Stage 4: 8 strictly disjoint held-out compositions (IDs 24..31; skill 24 = (8, 2) depends on 8!)
STAGE4_IDS = list(range(24, 32))
STAGE4_SPECS = [(8, 2), (1, 3), (6, 7), (9, 5), (10, 4), (11, 3), (12, 6), (13, 7)]

ALL_SPECS: dict[int, tuple[int, int]] = {}
for _sid, _sp in zip(STAGE2_IDS, STAGE2_SPECS):
    ALL_SPECS[_sid] = _sp
for _sid, _sp in zip(STAGE3_IDS, STAGE3_SPECS):
    ALL_SPECS[_sid] = _sp
for _sid, _sp in zip(STAGE4_IDS, STAGE4_SPECS):
    ALL_SPECS[_sid] = _sp


def _build_skill_tables() -> dict[int, list[int]]:
    tables: dict[int, list[int]] = {i: _S1_TABLES[i] for i in STAGE1_IDS}
    for sid in STAGE2_IDS + STAGE3_IDS + STAGE4_IDS:
        a, b = ALL_SPECS[sid]
        tables[sid] = _compose(tables[a], tables[b])
    seen: dict[tuple[int, ...], int] = {}
    for sid, tbl in tables.items():
        k = tuple(tbl)
        assert k not in seen, f"Duplicate GF(61) skill table: {sid} == {seen[k]}"
        seen[k] = sid
    return tables


SKILL_TABLES: dict[int, list[int]] = _build_skill_tables()
STAGE_MAP: dict[str, list[int]] = {"S1": STAGE1_IDS, "S2": STAGE2_IDS, "S3": STAGE3_IDS, "S4": STAGE4_IDS}


def make_op2_perm(seed: int, idx: int = 0) -> list[int]:
    rng = random.Random(f"op2-perm-{seed}-{idx}")
    perm = list(range(OP2_MODULUS))
    while True:
        rng.shuffle(perm)
        if perm != list(range(OP2_MODULUS)):
            return perm


def make_op2_polarity_perm() -> list[int]:
    return [(-x) % OP2_MODULUS for x in range(OP2_MODULUS)]


def _invert_perm(perm: list[int]) -> list[int]:
    inv = [0] * len(perm)
    for i, q in enumerate(perm):
        inv[q] = i
    return inv


def make_op2_single_batch(
    skill_ids: list[int],
    seed: int,
    step: int,
    batch_size: int,
    *,
    allowed_xs: list[int] | None = None,
    perm: list[int] | None = None,
    override_tables: dict[int, list[int]] | None = None,
    split: str = "train",
) -> dict[str, Any]:
    rng = random.Random(f"op2-1s-{split}-{seed}-{step}-{tuple(skill_ids)}-{len(allowed_xs) if allowed_xs else 'all'}")
    inv = _invert_perm(perm) if perm is not None else None
    domain = allowed_xs if allowed_xs is not None else list(range(OP2_MODULUS))
    sids, xs, ys = [], [], []
    for _ in range(batch_size):
        sid = rng.choice(skill_ids)
        x = rng.choice(domain)
        tbl = override_tables[sid] if (override_tables and sid in override_tables) else SKILL_TABLES[sid]
        y = perm[tbl[inv[x]]] if (perm is not None and inv is not None) else tbl[x]
        sids.append(sid)
        xs.append(x)
        ys.append(y)
    return {"skill_id": sids, "x": xs, "y": ys}


def make_op2_parent_revision_override(parent_id: int = 8, delta: int = 17) -> dict[int, list[int]]:
    """Corrupt parent skill `8` and propagate identically to dependent children `16=(8,5)`, `24=(8,2)`."""
    new_p = [(v + delta) % OP2_MODULUS for v in SKILL_TABLES[parent_id]]
    return {
        parent_id: new_p,
        16: _compose(new_p, SKILL_TABLES[5]),
        24: _compose(new_p, SKILL_TABLES[2]),
    }


def make_op2_local_override(child_id: int = 16, delta: int = 29) -> dict[int, list[int]]:
    """Local override on child `16` ONLY (parent `8` and sibling `24` remain strictly unchanged!)."""
    return {child_id: [(v + delta) % OP2_MODULUS for v in SKILL_TABLES[child_id]]}


def make_op2_raw_program_batch(
    skill_ids: list[int],
    seed: int,
    step: int,
    batch_size: int,
    *,
    n_steps: int = 2,
    inert_pad: int = 0,
    distractor_tokens: int = 0,
    split: str = "train",
) -> dict[str, Any]:
    """Raw-token multi-step register programs over GF(61) with training-only parse targets."""
    rng = random.Random(f"op2-raw-{split}-{seed}-{step}-{n_steps}")
    initials, raws, finals, s_dst, s_src, s_sid = [], [], [], [], [], []
    for _ in range(batch_size):
        init = [rng.randrange(OP2_MODULUS) for _ in range(NUM_SLOTS)]
        st = list(init)
        raw: list[int] = [NOOP_OP] * inert_pad if inert_pad > 0 else []
        d_list, sr_list, sk_list = [], [], []
        for idx in range(n_steps):
            if distractor_tokens > 0 and idx == n_steps // 2:
                raw.extend([DISTRACTOR_START, *([210 + (idx % 10)] * distractor_tokens), DISTRACTOR_END])
            dst = rng.randrange(NUM_SLOTS)
            src = rng.randrange(NUM_SLOTS)
            sid = rng.choice(skill_ids)
            st[dst] = SKILL_TABLES[sid][st[src]]
            raw.extend([1, dst + 5, 2, src + 5, 3, sid + 16, 4])
            d_list.append(dst)
            sr_list.append(src)
            sk_list.append(sid)
        initials.append(init)
        raws.append(raw)
        finals.append(st)
        s_dst.append(d_list)
        s_src.append(sr_list)
        s_sid.append(sk_list)
    max_t = max(len(r) for r in raws)
    raws_pad = [r + [NOOP_OP] * (max_t - len(r)) for r in raws]
    return {
        "initial": initials,
        "raw_tokens": raws_pad,
        "final": finals,
        "n_steps": n_steps,
        # Training-only auxiliary parse targets (NEVER passed to inference forward!)
        "step_dst": s_dst,
        "step_src": s_src,
        "step_skill": s_sid,
    }


def compute_exact_reference_audit(n_samples_per_k: int = 200, seed: int = 42) -> dict[str, Any]:
    """Exact-table upper-reference audit mirroring the DIA-02 reference script over GF(61)."""
    rng = random.Random(seed)
    library = {(i, j): _compose(SKILL_TABLES[i], SKILL_TABLES[j]) for i in range(24) for j in range(24)}
    support_report: dict[str, dict[str, Any]] = {}
    for k in (1, 2, 3, 4):
        n = single = 0
        acc = 0.0
        for sid in STAGE4_IDS:
            target = SKILL_TABLES[sid]
            matches = {
                x: {p for p, row in library.items() if row[x] == target[x]}
                for x in TRAIN_XS
            }
            correct = {
                p: sum(row[x] == target[x] for x in UNSEEN_EVAL_XS) / float(len(UNSEEN_EVAL_XS))
                for p, row in library.items()
            }
            for _ in range(n_samples_per_k):
                sup = rng.sample(TRAIN_XS, k)
                surv = set(library)
                for x in sup:
                    surv.intersection_update(matches[x])
                if not surv:
                    continue
                single += int(len(surv) == 1)
                acc += sum(correct[p] for p in surv) / float(len(surv))
                n += 1
        support_report[str(k)] = {
            "skill_support_pairs": n,
            "unique_pair_fraction": round(single / float(max(1, n)), 6),
            "expected_unseen_accuracy": round(acc / float(max(1, n)), 6),
        }

    changed_8 = [(v + 17) % OP2_MODULUS for v in SKILL_TABLES[8]]
    effects = {
        str(sid): sum(a != b for a, b in zip(SKILL_TABLES[sid], _compose(changed_8, SKILL_TABLES[right])))
        for sid, right in ((16, 5), (24, 2))
    }
    return {
        "modulus": OP2_MODULUS,
        "ordered_pairs": len(library),
        "distinct_functions": len({tuple(v) for v in library.values()}),
        "support_per_skill": support_report,
        "changed_rows_if_parent_8_propagates": effects,
    }


def build_noisy_active_query_rules() -> list[list[int]]:
    """64 unique rules over ACTIVE_MODULUS=13 (diagnostic x=0..4, targets x=5..9, low-info x=10..12)."""
    rules: list[list[int]] = []
    for r_id in range(64):
        b0, b1, b2, b3, b4, b5 = [(r_id >> i) & 1 for i in range(6)]
        tbl = [0] * ACTIVE_MODULUS
        tbl[0] = (b0 * 4 + b1 * 2 + b2) % ACTIVE_MODULUS
        tbl[1] = (b3 * 4 + b4 * 2 + b5) % ACTIVE_MODULUS
        tbl[2] = (b0 * 2 + b3) % ACTIVE_MODULUS
        tbl[3] = (b1 * 2 + b4) % ACTIVE_MODULUS
        tbl[4] = (b2 * 2 + b5) % ACTIVE_MODULUS
        for x in range(5, 10):
            tbl[x] = ((1 + b0 + 2 * b1 + 3 * b2) * (x - 4) + (b3 + 2 * b4 + 4 * b5) + (b0 * b4 + b1 * b5) * 2) % ACTIVE_MODULUS
        tbl[10] = (10 + b0) % ACTIVE_MODULUS
        tbl[11] = (11 + b1) % ACTIVE_MODULUS
        tbl[12] = (12 + b2) % ACTIVE_MODULUS
        rules.append(tbl)
    assert len({tuple(r) for r in rules}) == 64
    return rules


NOISY_ACTIVE_RULES: list[list[int]] = build_noisy_active_query_rules()


__all__ = [
    "ACTIVE_MODULUS",
    "ALL_SPECS",
    "DISTRACTOR_END",
    "DISTRACTOR_START",
    "NOISY_ACTIVE_RULES",
    "NOOP_OP",
    "NUM_SLOTS",
    "OP2_MODULUS",
    "SKILL_TABLES",
    "STAGE1_IDS",
    "STAGE2_IDS",
    "STAGE3_IDS",
    "STAGE4_IDS",
    "STAGE_MAP",
    "TRAIN_XS",
    "UNSEEN_EVAL_XS",
    "compute_exact_reference_audit",
    "make_op2_local_override",
    "make_op2_parent_revision_override",
    "make_op2_perm",
    "make_op2_polarity_perm",
    "make_op2_raw_program_batch",
    "make_op2_single_batch",
]
