"""Developmental test worlds for ANRQ · DIA-01 Stage 0.5 & DIA-02 (branch BALAH).

Upgrades over Stage 0:
  1. F1 (`DIA-Transfer`): `MODULUS = 23` (529 entries/skill), strictly disjoint `S1..S4`
     (24/24 unique), train-only `x in 0..17` vs strictly unseen `x in 18..22` split on Stage 4,
     and 2-skill -> 16-skill zero-shot alphabet renaming bijections.
  2. F2 (`DIA-ActiveTeacher`): 64 unique rules over `ACTIVE_MODULUS = 13` with clean
     separation between diagnostic splits (`x=0..4`), high-entropy joint targets (`x=5..9`),
     and genuinely low-information passive tail (`x=10..12`, 1 bit each).
  3. F3 (`DIA-Growth`): Genuinely capacity-bound 2-step multi-register composition task
     over `S=4` slots in `GF(23)` (`23^4 * 24^2 > 161M` state-program combinations).
  4. F4 (`DIA-Metacog`): 96 paired counterfactual cases (`32` each of 3 flip types),
     targeted single-skill belief revision, and adversarial polarity flip (`x -> -x mod 23`).
"""

from __future__ import annotations

import random
from typing import Any

MODULUS = 23
ACTIVE_MODULUS = 13
NUM_SLOTS = 4
TRAIN_XS = list(range(0, 18))
UNSEEN_EVAL_XS = list(range(18, 23))


def _make_table(fn, mod: int = MODULUS) -> list[int]:
    return [int(fn(x) % mod) for x in range(mod)]


def _compose_tables(t_first: list[int], t_second: list[int]) -> list[int]:
    """Row-vector composition: apply `t_first`, then `t_second`."""
    return [t_second[t_first[x]] for x in range(len(t_first))]


# Stage 1: 6 elementary GF(23) primitives (IDs 0..5)
STAGE1_IDS = list(range(0, 6))
_S1_TABLES = [
    _make_table(lambda x: 2 * x + 1),
    _make_table(lambda x: 3 * x + 4),
    _make_table(lambda x: 5 * x + 2),
    _make_table(lambda x: 7 * x + 3),
    _make_table(lambda x: x * x + 1),
    _make_table(lambda x: 4 * x + 9),
]

# Stage 2: 6 two-op compositions over Stage 1 (IDs 6..11)
STAGE2_IDS = list(range(6, 12))
STAGE2_SPECS = [(0, 1), (2, 3), (4, 0), (1, 5), (3, 4), (5, 2)]

# Stage 3: 6 three-op compositions over Stage 2 o Stage 1 (IDs 12..17)
STAGE3_IDS = list(range(12, 18))
STAGE3_SPECS = [(6, 2), (7, 4), (8, 5), (9, 0), (10, 1), (11, 3)]

# Stage 4: 6 strictly disjoint held-out unseen compositions (IDs 18..23)
STAGE4_IDS = list(range(18, 24))
STAGE4_SPECS = [(2, 0), (1, 3), (4, 5), (6, 3), (7, 5), (8, 2)]


def _build_all_skill_tables() -> dict[int, list[int]]:
    tables: dict[int, list[int]] = {i: _S1_TABLES[i] for i in STAGE1_IDS}
    for sid, (a, b) in zip(STAGE2_IDS, STAGE2_SPECS):
        tables[sid] = _compose_tables(tables[a], tables[b])
    for sid, (a, b) in zip(STAGE3_IDS, STAGE3_SPECS):
        tables[sid] = _compose_tables(tables[a], tables[b])
    for sid, (a, b) in zip(STAGE4_IDS, STAGE4_SPECS):
        tables[sid] = _compose_tables(tables[a], tables[b])
    seen: dict[tuple[int, ...], int] = {}
    for sid, tbl in tables.items():
        key = tuple(tbl)
        assert key not in seen, f"Duplicate skill table between {sid} and {seen[key]}"
        seen[key] = sid
    return tables


SKILL_TABLES: dict[int, list[int]] = _build_all_skill_tables()

STAGE_MAP: dict[str, list[int]] = {
    "S1": STAGE1_IDS,
    "S2": STAGE2_IDS,
    "S3": STAGE3_IDS,
    "S4": STAGE4_IDS,
}

TASK_ORDERS: dict[str, list[str]] = {
    "canonical": ["S1", "S2", "S3", "S4"],
    "reversed": ["S3", "S2", "S1", "S4"],
}


def make_heldout_perm(seed: int, idx: int = 0, mod: int = MODULUS) -> list[int]:
    rng = random.Random(f"dia-perm-{mod}-{seed}-{idx}")
    perm = list(range(mod))
    while True:
        rng.shuffle(perm)
        if perm != list(range(mod)):
            return perm


def make_polarity_perm(mod: int = MODULUS) -> list[int]:
    """Adversarial polarity reflection `x -> (-x) mod M` (hardening against Xavier-13 flip)."""
    return [(-x) % mod for x in range(mod)]


def _invert_perm(perm: list[int]) -> list[int]:
    inv = [0] * len(perm)
    for i, p in enumerate(perm):
        inv[p] = i
    return inv


def apply_skill_table(table: list[int], x: int, perm: list[int] | None = None) -> int:
    if perm is None:
        return table[x]
    inv = _invert_perm(perm)
    return perm[table[inv[x]]]


def make_stage_batch(
    skill_ids: list[int],
    seed: int,
    step: int,
    batch_size: int,
    *,
    perm: list[int] | None = None,
    n_steps: int = 2,
    override_tables: dict[int, list[int]] | None = None,
    split: str = "train",
) -> dict[str, Any]:
    """Generate deterministic register-skill episodes over GF(23)."""
    rng = random.Random(f"dia-stage-{split}-{seed}-{step}-{tuple(skill_ids)}")
    initials, skill_seq, src_seq, dst_seq, finals = [], [], [], [], []
    inv_perm = _invert_perm(perm) if perm is not None else None

    for _ in range(batch_size):
        init = [rng.randrange(MODULUS) for _ in range(NUM_SLOTS)]
        state = list(init)
        s_ops, srcs, dsts = [], [], []
        for _ in range(n_steps):
            sid = rng.choice(skill_ids)
            src = rng.randrange(NUM_SLOTS)
            dst = rng.randrange(NUM_SLOTS)
            tbl = override_tables[sid] if (override_tables and sid in override_tables) else SKILL_TABLES[sid]
            if perm is not None and inv_perm is not None:
                state[dst] = perm[tbl[inv_perm[state[src]]]]
            else:
                state[dst] = tbl[state[src]]
            s_ops.append(sid)
            srcs.append(src)
            dsts.append(dst)
        initials.append(init)
        skill_seq.append(s_ops)
        src_seq.append(srcs)
        dst_seq.append(dsts)
        finals.append(state)

    return {
        "initial": initials,
        "skill_seq": skill_seq,
        "src_seq": src_seq,
        "dst_seq": dst_seq,
        "final": finals,
    }


def make_growth_multistep_batch(
    skill_ids: list[int],
    seed: int,
    step: int,
    batch_size: int,
    *,
    split: str = "train",
) -> dict[str, Any]:
    """Genuinely capacity-bound 2-step multi-register composition task over GF(23)."""
    b = make_stage_batch(skill_ids, seed, step, batch_size, n_steps=2, split=split)
    return {
        "initial": b["initial"],
        "sid1": [row[0] for row in b["skill_seq"]],
        "src1": [row[0] for row in b["src_seq"]],
        "dst1": [row[0] for row in b["dst_seq"]],
        "sid2": [row[1] for row in b["skill_seq"]],
        "src2": [row[1] for row in b["src_seq"]],
        "dst2": [row[1] for row in b["dst_seq"]],
        "final": b["final"],
    }


def make_single_skill_batch(
    skill_ids: list[int],
    seed: int,
    step: int,
    batch_size: int,
    *,
    perm: list[int] | None = None,
    allowed_xs: list[int] | None = None,
    override_tables: dict[int, list[int]] | None = None,
    split: str = "train",
) -> dict[str, Any]:
    """Single-step `(skill_id, x) -> y` episodes supporting `allowed_xs` unseen-input splits."""
    rng = random.Random(f"dia-1step-{split}-{seed}-{step}-{tuple(skill_ids)}-{tuple(allowed_xs) if allowed_xs else 'all'}")
    inv_perm = _invert_perm(perm) if perm is not None else None
    domain = allowed_xs if allowed_xs is not None else list(range(MODULUS))
    sids, xs, ys = [], [], []
    for _ in range(batch_size):
        sid = rng.choice(skill_ids)
        x = rng.choice(domain)
        tbl = override_tables[sid] if (override_tables and sid in override_tables) else SKILL_TABLES[sid]
        y = perm[tbl[inv_perm[x]]] if (perm is not None and inv_perm is not None) else tbl[x]
        sids.append(sid)
        xs.append(x)
        ys.append(y)
    return {"skill_id": sids, "x": xs, "y": ys}


def make_polarity_flip_batch(
    skill_ids: list[int],
    seed: int,
    step: int,
    batch_size: int,
    *,
    split: str = "eval",
) -> dict[str, Any]:
    """Adversarial polarity-reflection batch `x -> (-x) mod 23` (tests Xavier-13 failure mode)."""
    return make_single_skill_batch(skill_ids, seed, step, batch_size, perm=make_polarity_perm(MODULUS), split=split)


# ---------------------------------------------------------------------------
# F2: Distinguishing-Input Active-Query World (64 rules, ACTIVE_MODULUS = 13)
# ---------------------------------------------------------------------------
def build_active_query_world() -> list[list[int]]:
    """64 unique rules over M=13 with clean diagnostic vs low-information passive separation.

    - `x = 0, 1`: exact 3-bit diagnostic splits (8-way partition each -> full ID in 2 queries!).
    - `x = 2, 3, 4`: 2-bit secondary splits.
    - `x = 5..9`: high-entropy joint outputs depending on all 6 hidden bits.
    - `x = 10, 11, 12`: genuinely low-information passive tail (1 bit each: `(x + b_i) % 13`).
    """
    rules: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    for r_id in range(64):
        b0 = (r_id >> 0) & 1
        b1 = (r_id >> 1) & 1
        b2 = (r_id >> 2) & 1
        b3 = (r_id >> 3) & 1
        b4 = (r_id >> 4) & 1
        b5 = (r_id >> 5) & 1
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
        key = tuple(tbl)
        assert key not in seen, f"Duplicate active-query rule {r_id}"
        seen.add(key)
        rules.append(tbl)
    return rules


ACTIVE_QUERY_RULES: list[list[int]] = build_active_query_world()


def oracle_best_query(
    true_rule_id: int,
    observed_xs: list[int],
    rule_tables: list[list[int]],
) -> int:
    """Oracle upper-bound query selector (NEVER passed to learner during eval!)."""
    obs_set = set(observed_xs)
    true_tbl = rule_tables[true_rule_id]
    mod = len(true_tbl)
    consistent = [idx for idx, tbl in enumerate(rule_tables) if all(tbl[ox] == true_tbl[ox] for ox in obs_set)]
    best_x = 0
    best_rem = len(rule_tables) + 1
    for x in range(mod):
        if x in obs_set:
            continue
        ty = true_tbl[x]
        rem = sum(1 for idx in consistent if rule_tables[idx][x] == ty)
        if rem < best_rem:
            best_rem = rem
            best_x = x
    return best_x


# ---------------------------------------------------------------------------
# F4: Paired Counterfactual Metacognition & Belief-Revision World
# ---------------------------------------------------------------------------
METACOG_ACTIONS = ("ACT_FAST", "COMPUTE_MORE", "QUERY_TEACHER", "ABSTAIN")


def compute_action_utility(
    action: int,
    p_fast: float,
    p_deep: float,
    p_post_query: float,
    query_cost: float,
    compute_cost: float,
    abstain_reward: float,
) -> float:
    if action == 0:
        return p_fast
    if action == 1:
        return p_deep - compute_cost
    if action == 2:
        return p_post_query - query_cost
    if action == 3:
        return abstain_reward
    raise ValueError(f"Unknown metacog action {action}")


def make_metacog_case(
    p_fast: float,
    p_deep: float,
    p_post_query: float,
    query_cost: float,
    compute_cost: float,
    abstain_reward: float,
    *,
    pair_type: str,
) -> dict[str, Any]:
    utils = [
        compute_action_utility(a, p_fast, p_deep, p_post_query, query_cost, compute_cost, abstain_reward)
        for a in range(4)
    ]
    best_action = int(max(range(4), key=lambda a: utils[a]))
    ent_proxy = max(0.0, min(1.0, 1.0 - p_fast))
    eig_proxy = max(0.0, min(1.0, p_post_query - p_fast))
    features = [ent_proxy, p_fast, eig_proxy, p_fast, p_deep, query_cost, compute_cost, abstain_reward]
    return {
        "pair_type": pair_type,
        "features": [round(float(v), 5) for v in features],
        "utilities": [round(float(u), 5) for u in utils],
        "best_action": best_action,
    }


def make_metacog_counterfactual_pairs(
    seed: int,
    n_per_type: int = 32,
    *,
    split: str = "test",
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Build 3*n_per_type counterfactual pairs where ONE variable flips optimal action."""
    rng = random.Random(f"dia-metacog-{split}-{seed}")
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []

    # 1. ACT_FAST (0) <-> QUERY_TEACHER (2): change ONLY query_cost
    for _ in range(n_per_type):
        p_fast = rng.uniform(0.35, 0.72)
        p_deep = p_fast + rng.uniform(0.0, 0.08)
        p_pq = rng.uniform(max(0.88, p_fast + 0.25), 0.99)
        comp_cost = rng.uniform(0.18, 0.30)
        ab_rew = rng.uniform(0.15, p_fast - 0.12)
        margin = p_pq - p_fast
        q_low = max(0.02, margin - rng.uniform(0.08, 0.18))
        q_high = min(0.95, margin + rng.uniform(0.08, 0.18))
        ca = make_metacog_case(p_fast, p_deep, p_pq, q_low, comp_cost, ab_rew, pair_type="ACT_vs_QUERY")
        cb = make_metacog_case(p_fast, p_deep, p_pq, q_high, comp_cost, ab_rew, pair_type="ACT_vs_QUERY")
        assert ca["best_action"] == 2 and cb["best_action"] == 0, (ca["utilities"], cb["utilities"])
        pairs.append((ca, cb))

    # 2. QUERY_TEACHER (2) <-> ABSTAIN (3): change ONLY query_cost
    for _ in range(n_per_type):
        p_fast = rng.uniform(0.08, 0.32)
        p_deep = p_fast + rng.uniform(0.0, 0.08)
        p_pq = rng.uniform(0.85, 0.99)
        comp_cost = rng.uniform(0.20, 0.35)
        ab_rew = rng.uniform(0.45, 0.62)
        margin = p_pq - ab_rew
        q_low = max(0.02, margin - rng.uniform(0.08, 0.18))
        q_high = min(0.95, margin + rng.uniform(0.08, 0.18))
        ca = make_metacog_case(p_fast, p_deep, p_pq, q_low, comp_cost, ab_rew, pair_type="QUERY_vs_ABSTAIN")
        cb = make_metacog_case(p_fast, p_deep, p_pq, q_high, comp_cost, ab_rew, pair_type="QUERY_vs_ABSTAIN")
        assert ca["best_action"] == 2 and cb["best_action"] == 3, (ca["utilities"], cb["utilities"])
        pairs.append((ca, cb))

    # 3. ACT_FAST (0) <-> COMPUTE_MORE (1): change ONLY compute_cost
    for _ in range(n_per_type):
        p_fast = rng.uniform(0.32, 0.58)
        p_deep = rng.uniform(max(0.82, p_fast + 0.30), 0.98)
        p_pq = rng.uniform(p_deep, min(0.99, p_deep + 0.02))
        q_cost = rng.uniform(max(0.55, p_pq - p_fast + 0.08), 0.98)
        ab_rew = rng.uniform(0.10, p_fast - 0.12)
        margin = p_deep - p_fast
        c_low = max(0.02, margin - rng.uniform(0.08, 0.18))
        c_high = min(0.95, margin + rng.uniform(0.08, 0.18))
        ca = make_metacog_case(p_fast, p_deep, p_pq, q_cost, c_low, ab_rew, pair_type="ACT_vs_COMPUTE")
        cb = make_metacog_case(p_fast, p_deep, p_pq, q_cost, c_high, ab_rew, pair_type="ACT_vs_COMPUTE")
        assert ca["best_action"] == 1 and cb["best_action"] == 0, (ca["utilities"], cb["utilities"])
        pairs.append((ca, cb))

    return pairs


def make_corrupted_skill_override(skill_id: int = 8) -> dict[int, list[int]]:
    true_tbl = SKILL_TABLES[skill_id]
    corrupted = [(v + 7) % MODULUS for v in true_tbl]
    return {skill_id: corrupted}


__all__ = [
    "ACTIVE_MODULUS",
    "ACTIVE_QUERY_RULES",
    "METACOG_ACTIONS",
    "MODULUS",
    "NUM_SLOTS",
    "SKILL_TABLES",
    "STAGE1_IDS",
    "STAGE2_IDS",
    "STAGE3_IDS",
    "STAGE4_IDS",
    "STAGE_MAP",
    "TASK_ORDERS",
    "TRAIN_XS",
    "UNSEEN_EVAL_XS",
    "apply_skill_table",
    "build_active_query_world",
    "compute_action_utility",
    "make_corrupted_skill_override",
    "make_growth_multistep_batch",
    "make_heldout_perm",
    "make_metacog_case",
    "make_metacog_counterfactual_pairs",
    "make_polarity_flip_batch",
    "make_polarity_perm",
    "make_single_skill_batch",
    "make_stage_batch",
    "oracle_best_query",
]
