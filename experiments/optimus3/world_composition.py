"""Compositional GF(61) Wake-Sleep curriculum & 3-level Causal DAG benchmark world.

Designed for ANRQ · Optimus-3 (`PrometheusMind`, branch PROMETHEUS) Faculty 1:
  - `COMP_MODULUS = 61`, strictly disjoint `COMP_TRAIN_XS = 0..44` and `COMP_UNSEEN_XS = 45..60`.
  - 8 elementary birth primitives (`0..7`): 6 affine bijections + 2 non-linear quadratics over `GF(61)`.
  - `GEN1_TASKS` (24 tasks, depth 3–4): constructed around 4 latent depth-2 macro-motifs
    (`M0=(0,6)`, `M1=(1,7)`, `M2=(2,4)`, `M3=(3,5)`) and 2 latent depth-3 sub-motifs
    (`H0=(0,6,2)`, `H1=(1,7,3)`) — NEVER revealed to the learner.
  - `GEN2_TASKS` (16 strictly held-out HARD tasks, depth 5–6): built by composing those latent
    motifs into depth-5 and depth-6 chains (`8^5 = 32,768`, `8^6 = 262,144` raw programs) with
    ZERO algebraic aliases of depth <= 4 over birth primitives.
  - Explicit 3-level Causal DAG revision (`base_p=0 -> macro_L1=(0,6) -> macro_L2=(M0,2) -> T`)
    and `local_override` isolation specifications with mathematically verified zero collateral.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any, Sequence

COMP_MODULUS = 61
COMP_TRAIN_XS: list[int] = list(range(0, 45))
COMP_UNSEEN_XS: list[int] = list(range(45, 61))
BIRTH_PRIMITIVE_IDS: list[int] = list(range(0, 8))

CAUSAL_BASE_PRIMITIVE_ID = 0
CAUSAL_REVISION_DELTA = 19
LOCAL_OVERRIDE_DELTA = 23


def _make_table(fn, mod: int = COMP_MODULUS) -> list[int]:
    return [int(fn(x) % mod) for x in range(mod)]


def compose_tables(t_first: Sequence[int], t_second: Sequence[int]) -> list[int]:
    """Compose two GF(61) lookup tables in pipeline order: `(t_first -> t_second)(x) = t_second[t_first[x]]`."""
    return [int(t_second[int(v)]) for v in t_first]


# 8 elementary GF(61) birth primitives: 6 affine bijections + 2 distinct quadratics.
_PRIMITIVE_LIST: list[list[int]] = [
    _make_table(lambda x: 2 * x + 1),
    _make_table(lambda x: 3 * x + 4),
    _make_table(lambda x: 5 * x + 2),
    _make_table(lambda x: 7 * x + 3),
    _make_table(lambda x: 11 * x + 6),
    _make_table(lambda x: 13 * x + 9),
    _make_table(lambda x: x * x + 1),
    _make_table(lambda x: 2 * x * x + 5),
]

PRIMITIVE_TABLES: dict[int, list[int]] = {i: list(_PRIMITIVE_LIST[i]) for i in BIRTH_PRIMITIVE_IDS}
PRIMITIVE_DESCRIPTIONS: dict[int, str] = {
    0: "(2x + 1) mod 61",
    1: "(3x + 4) mod 61",
    2: "(5x + 2) mod 61",
    3: "(7x + 3) mod 61",
    4: "(11x + 6) mod 61",
    5: "(13x + 9) mod 61",
    6: "(x^2 + 1) mod 61",
    7: "(2x^2 + 5) mod 61",
}


def eval_primitive_chain(seq: Sequence[int], prim_tables: dict[int, list[int]] | None = None) -> list[int]:
    """Evaluate a sequence of birth primitives left-to-right over all `0..60`."""
    tables = prim_tables if prim_tables is not None else PRIMITIVE_TABLES
    cur = list(range(COMP_MODULUS))
    for p in seq:
        cur = compose_tables(cur, tables[int(p)])
    return cur


# Latent macro-motifs used ONLY to synthesize the curriculum (NEVER revealed to any learner!).
_M0: tuple[int, ...] = (0, 6)
_M1: tuple[int, ...] = (1, 7)
_M2: tuple[int, ...] = (2, 4)
_M3: tuple[int, ...] = (3, 5)
_H0: tuple[int, ...] = _M0 + (2,)  # (0, 6, 2) -> depends on base_p = 0 via M0
_H1: tuple[int, ...] = _M1 + (3,)  # (1, 7, 3) -> strictly independent of base_p = 0

LATENT_MOTIF_SPECS: dict[str, tuple[int, ...]] = {
    "M0": _M0,
    "M1": _M1,
    "M2": _M2,
    "M3": _M3,
    "H0": _H0,
    "H1": _H1,
}

# Generation 1 Curriculum: 24 tasks of depth 3–4 built around latent motifs M0..M3 and H0, H1.
_GEN1_SEQS: list[tuple[int, ...]] = [
    # Depth 3 (12 tasks)
    _M0 + (2,),          # G1_00: (0, 6, 2) = H0
    _M0 + (3,),          # G1_01: (0, 6, 3)
    (4,) + _M0,          # G1_02: (4, 0, 6)
    _M1 + (3,),          # G1_03: (1, 7, 3) = H1
    _M1 + (4,),          # G1_04: (1, 7, 4)
    (5,) + _M1,          # G1_05: (5, 1, 7)
    _M2 + (6,),          # G1_06: (2, 4, 6)
    (6,) + _M2,          # G1_07: (6, 2, 4)
    _M2 + (7,),          # G1_08: (2, 4, 7)
    _M3 + (6,),          # G1_09: (3, 5, 6)
    (7,) + _M3,          # G1_10: (7, 3, 5)
    _M3 + (7,),          # G1_11: (3, 5, 7)
    # Depth 4 (12 tasks)
    _M0 + _M2,           # G1_12: (0, 6, 2, 4)
    _M2 + _M0,           # G1_13: (2, 4, 0, 6)
    _M1 + _M3,           # G1_14: (1, 7, 3, 5)
    _M3 + _M1,           # G1_15: (3, 5, 1, 7)
    (7,) + _M2 + (1,),   # G1_16: (7, 2, 4, 1)
    (6,) + _M3 + (1,),   # G1_17: (6, 3, 5, 1)
    _H0 + (5,),          # G1_18: (0, 6, 2, 5)
    (5,) + _H0,          # G1_19: (5, 0, 6, 2)
    (3,) + _H0,          # G1_20: (3, 0, 6, 2)
    _H1 + (4,),          # G1_21: (1, 7, 3, 4)
    (4,) + _H1,          # G1_22: (4, 1, 7, 3)
    (2,) + _H1,          # G1_23: (2, 1, 7, 3)
]

# Generation 2 Curriculum: 16 strictly held-out HARD tasks of depth 5–6.
# ZERO algebraic aliases of depth <= 4 over birth primitives {0..7}.
_GEN2_SEQS: list[tuple[int, ...]] = [
    # Compressed depth 2 over Sleep-invented {M0..M3, H0, H1} (raw depth 5–6)
    _H0 + _M1,                    # G2_00: (0, 6, 2, 1, 7)    depth 5 [3-level DAG: 0->M0->H0->T]
    _H0 + _H1,                    # G2_01: (0, 6, 2, 1, 7, 3) depth 6 [3-level DAG: 0->M0->H0->T]
    _H1 + _H0,                    # G2_02: (1, 7, 3, 0, 6, 2) depth 6
    # Compressed depth 3 over Sleep-invented macros (raw depth 6)
    _H0 + (4,) + _M1,             # G2_03: (0, 6, 2, 4, 1, 7) depth 6 [3-level DAG]
    _H1 + _M2 + (7,),             # G2_04: (1, 7, 3, 2, 4, 7) depth 6 [unrelated to 0]
    _M2 + _H1 + (6,),             # G2_05: (2, 4, 1, 7, 3, 6) depth 6 [unrelated to 0]
    # Compressed depth 4 over Sleep-invented macros (raw depth 6, Fwd-3 + Rev-1)
    _M0 + (4,) + _M1 + (7,),      # G2_06: (0, 6, 4, 1, 7, 7) depth 6
    _M1 + (5,) + _M0 + (6,),      # G2_07: (1, 7, 5, 0, 6, 6) depth 6
    _M0 + (3,) + _M1 + (6,),      # G2_08: (0, 6, 3, 1, 7, 6) depth 6
    _M1 + (2,) + _M0 + (7,),      # G2_09: (1, 7, 2, 0, 6, 7) depth 6
    _M0 + (5,) + _M1 + (6,),      # G2_10: (0, 6, 5, 1, 7, 6) depth 6
    _M1 + (4,) + _M0 + (7,),      # G2_11: (1, 7, 4, 0, 6, 7) depth 6
    (4,) + _M0 + _M1 + (7,),      # G2_12: (4, 0, 6, 1, 7, 7) depth 6
    (5,) + _M1 + _M0 + (6,),      # G2_13: (5, 1, 7, 0, 6, 6) depth 6
    (4,) + _M1 + (6,) + _M1,      # G2_14: (4, 1, 7, 6, 1, 7) depth 6 [unrelated to 0]
    (5,) + _M1 + (7,) + _M1,      # G2_15: (5, 1, 7, 7, 1, 7) depth 6 [unrelated to 0]
]


@dataclass(frozen=True)
class CompositionTask:
    """Single compositional synthesis task over `GF(61)` with disjoint train/unseen splits."""

    task_id: str
    generation: int
    primitive_seq: tuple[int, ...]
    depth: int
    full_table: tuple[int, ...]
    train_xs: tuple[int, ...]
    train_ys: tuple[int, ...]
    unseen_xs: tuple[int, ...]
    unseen_ys: tuple[int, ...]
    depends_on_base0: bool


def _build_tasks(seqs: Sequence[tuple[int, ...]], generation: int, prefix: str) -> list[CompositionTask]:
    tasks: list[CompositionTask] = []
    tx = tuple(COMP_TRAIN_XS)
    ux = tuple(COMP_UNSEEN_XS)
    for idx, seq in enumerate(seqs):
        tbl = tuple(eval_primitive_chain(seq))
        tasks.append(
            CompositionTask(
                task_id=f"{prefix}_{idx:02d}",
                generation=generation,
                primitive_seq=tuple(seq),
                depth=len(seq),
                full_table=tbl,
                train_xs=tx,
                train_ys=tuple(tbl[x] for x in tx),
                unseen_xs=ux,
                unseen_ys=tuple(tbl[x] for x in ux),
                depends_on_base0=(CAUSAL_BASE_PRIMITIVE_ID in seq),
            )
        )
    return tasks


GEN1_TASKS: list[CompositionTask] = _build_tasks(_GEN1_SEQS, generation=1, prefix="G1")
GEN2_TASKS: list[CompositionTask] = _build_tasks(_GEN2_SEQS, generation=2, prefix="G2")
ALL_COMPOSITION_TASKS: list[CompositionTask] = GEN1_TASKS + GEN2_TASKS
TASK_BY_ID: dict[str, CompositionTask] = {t.task_id: t for t in ALL_COMPOSITION_TASKS}


def make_base_revision_tables(
    base_id: int = CAUSAL_BASE_PRIMITIVE_ID,
    delta: int = CAUSAL_REVISION_DELTA,
) -> dict[int, list[int]]:
    """Return birth primitive tables with ONLY `base_id` shifted by `+delta (mod 61)`."""
    revised = {k: list(v) for k, v in PRIMITIVE_TABLES.items()}
    revised[int(base_id)] = [(v + int(delta)) % COMP_MODULUS for v in PRIMITIVE_TABLES[int(base_id)]]
    return revised


def make_multilevel_causal_spec(
    base_id: int = CAUSAL_BASE_PRIMITIVE_ID,
    delta: int = CAUSAL_REVISION_DELTA,
    override_delta: int = LOCAL_OVERRIDE_DELTA,
) -> dict[str, Any]:
    """Explicit 3-level Causal DAG propagation & local-override specification.

    Causal chain: `base_p (0) -> macro_L1 (0, 6) -> macro_L2 ((0, 6), 2) -> T (G2_00, G2_01)`.
    """
    rev_prims = make_base_revision_tables(base_id=base_id, delta=delta)
    target_ids = ["G2_00", "G2_01"]
    unrelated_gen1_ids = [t.task_id for t in GEN1_TASKS if base_id not in t.primitive_seq]
    unrelated_gen2_ids = [t.task_id for t in GEN2_TASKS if base_id not in t.primitive_seq]

    revised_task_tables = {
        t.task_id: eval_primitive_chain(t.primitive_seq, rev_prims) for t in ALL_COMPOSITION_TASKS
    }
    macro_l1_orig = eval_primitive_chain(_M0, PRIMITIVE_TABLES)
    macro_l1_rev = eval_primitive_chain(_M0, rev_prims)
    macro_l2_rev = eval_primitive_chain(_H0, rev_prims)
    macro_l1_override = [(v + int(override_delta)) % COMP_MODULUS for v in macro_l1_orig]

    changed_rows = {
        tid: sum(a != b for a, b in zip(TASK_BY_ID[tid].full_table, revised_task_tables[tid]))
        for tid in target_ids
    }
    return {
        "base_id": int(base_id),
        "delta": int(delta),
        "override_delta": int(override_delta),
        "macro_l1_seq": _M0,
        "macro_l2_seq": _H0,
        "target_gen2_task_ids": target_ids,
        "unrelated_gen1_task_ids": unrelated_gen1_ids,
        "unrelated_gen2_task_ids": unrelated_gen2_ids,
        "revised_primitive_tables": rev_prims,
        "revised_task_tables": revised_task_tables,
        "macro_l1_revised_table": macro_l1_rev,
        "macro_l2_revised_table": macro_l2_rev,
        "macro_l1_local_override_table": macro_l1_override,
        "changed_rows_per_target": changed_rows,
    }


def _assert_fast_invariants() -> None:
    assert COMP_MODULUS == 61
    assert set(COMP_TRAIN_XS).isdisjoint(COMP_UNSEEN_XS)
    assert sorted(COMP_TRAIN_XS + COMP_UNSEEN_XS) == list(range(COMP_MODULUS))
    assert len(PRIMITIVE_TABLES) == 8
    assert len({tuple(t) for t in PRIMITIVE_TABLES.values()}) == 8
    assert len(GEN1_TASKS) == 24 and all(t.depth in (3, 4) for t in GEN1_TASKS)
    assert len(GEN2_TASKS) == 16 and all(t.depth in (5, 6) for t in GEN2_TASKS)
    # Strictly unique full tables & train signatures across all 40 tasks
    full_seen: dict[tuple[int, ...], str] = {}
    train_seen: dict[tuple[int, ...], str] = {}
    for task in ALL_COMPOSITION_TASKS:
        assert task.full_table not in full_seen, f"Duplicate full table: {task.task_id} == {full_seen[task.full_table]}"
        assert task.train_ys not in train_seen, f"Duplicate train signature: {task.task_id} == {train_seen[task.train_ys]}"
        full_seen[task.full_table] = task.task_id
        train_seen[task.train_ys] = task.task_id
    # Causal revision invariance on all unrelated tasks & strong propagation on 3-level targets
    spec = make_multilevel_causal_spec()
    for tid in spec["target_gen2_task_ids"]:
        assert spec["changed_rows_per_target"][tid] >= 50, f"Weak causal propagation on {tid}"
    for tid in spec["unrelated_gen1_task_ids"] + spec["unrelated_gen2_task_ids"]:
        assert tuple(spec["revised_task_tables"][tid]) == TASK_BY_ID[tid].full_table, (
            f"Unrelated task {tid} unexpectedly changed under base_p revision"
        )


def verify_world_composition_integrity(*, check_depth4_aliases: bool = True) -> dict[str, Any]:
    """Full mathematical integrity & algebraic-alias audit across Gen-1, Gen-2, and causal revision."""
    _assert_fast_invariants()
    report: dict[str, Any] = {
        "modulus": COMP_MODULUS,
        "num_primitives": len(PRIMITIVE_TABLES),
        "num_gen1": len(GEN1_TASKS),
        "num_gen2": len(GEN2_TASKS),
        "all_full_tables_unique": True,
        "all_train_signatures_unique": True,
    }
    if not check_depth4_aliases:
        return report

    # Exhaustively enumerate all 8 + 64 + 512 + 4096 = 4,680 birth-primitive programs of depth <= 4
    depth_index: dict[int, dict[tuple[int, ...], list[tuple[int, ...]]]] = {}
    for d in (1, 2, 3, 4):
        cur: dict[tuple[int, ...], list[tuple[int, ...]]] = {}
        for seq in product(BIRTH_PRIMITIVE_IDS, repeat=d):
            tbl = eval_primitive_chain(seq)
            tk = tuple(tbl[x] for x in COMP_TRAIN_XS)
            cur.setdefault(tk, []).append(seq)
        depth_index[d] = cur

    for task in GEN1_TASKS:
        shorter = [seq for d in range(1, task.depth) for seq in depth_index[d].get(task.train_ys, ())]
        assert not shorter, f"GEN1 task {task.task_id} {task.primitive_seq} has shorter alias {shorter}"
        same = depth_index[task.depth].get(task.train_ys, [])
        assert same == [task.primitive_seq], f"GEN1 task {task.task_id} has multiple depth-{task.depth} aliases: {same}"
        if not task.depends_on_base0:
            for d in (1, 2, 3, 4):
                for seq in depth_index[d].get(task.train_ys, ()):
                    assert CAUSAL_BASE_PRIMITIVE_ID not in seq, (
                        f"Unrelated GEN1 task {task.task_id} shares algebraic alias {seq} with base_p=0"
                    )

    for task in GEN2_TASKS:
        aliases_le4 = [seq for d in (1, 2, 3, 4) for seq in depth_index[d].get(task.train_ys, ())]
        assert not aliases_le4, f"GEN2 task {task.task_id} {task.primitive_seq} has depth<=4 alias {aliases_le4}"

    # Verify unrelated birth primitives (1..7) and latent unrelated macros (M1, M2, M3, H1) have no alias with base_p=0
    for pid in range(1, 8):
        tk = tuple(PRIMITIVE_TABLES[pid][x] for x in COMP_TRAIN_XS)
        for d in (1, 2, 3):
            for seq in depth_index[d].get(tk, ()):
                assert CAUSAL_BASE_PRIMITIVE_ID not in seq, f"Primitive {pid} aliases {seq} containing base_p=0"

    report["gen1_zero_shorter_or_multi_aliases"] = True
    report["gen2_zero_depth_le4_aliases"] = True
    report["unrelated_zero_base0_aliases"] = True
    return report


_assert_fast_invariants()

__all__ = [
    "ALL_COMPOSITION_TASKS",
    "BIRTH_PRIMITIVE_IDS",
    "CAUSAL_BASE_PRIMITIVE_ID",
    "CAUSAL_REVISION_DELTA",
    "COMP_MODULUS",
    "COMP_TRAIN_XS",
    "COMP_UNSEEN_XS",
    "CompositionTask",
    "GEN1_TASKS",
    "GEN2_TASKS",
    "LATENT_MOTIF_SPECS",
    "LOCAL_OVERRIDE_DELTA",
    "PRIMITIVE_DESCRIPTIONS",
    "PRIMITIVE_TABLES",
    "TASK_BY_ID",
    "compose_tables",
    "eval_primitive_chain",
    "make_base_revision_tables",
    "make_multilevel_causal_spec",
    "verify_world_composition_integrity",
]
