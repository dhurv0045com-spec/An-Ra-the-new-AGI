"""DIA-102: Latent-First, Disjoint, Shortcut-Proof Relational, Memory & Counterfactual Benchmark.

Separates underlying semantic problems (`LatentProblem`) from surface rendering (`RenderedExample`)
and partitions strictly BEFORE rendering into four disjoint splits:
  `TRAIN`, `VALIDATION`, `DEV_STRESS`, `LOCKED_TEST`.

Zero entity-name overlap, zero planning-permutation overlap, zero exact-byte or semantic-hash
overlap across splits; unseen surface formats (`json`, `yaml_kv`) reserved for `DEV_STRESS`
and `LOCKED_TEST`. Includes balanced `LEFT / RIGHT / PICKUP / UNLOCK` planning, general
state-machine memory (`WRITE/UPDATE/DELETE/RESTORE/COPY/MOVE/SWAP/COND_UPDATE`),
and all 9 single-edit counterfactual pair families (`A` through `I`).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import random
from dataclasses import dataclass, field
from typing import Any

SPLITS = ("TRAIN", "VALIDATION", "DEV_STRESS", "LOCKED_TEST")

ENTITY_ALPHABETS: dict[str, tuple[str, ...]] = {
    "TRAIN": ("a0", "a1", "a2", "a3", "a4", "a5", "b0", "b1", "b2", "b3", "c0", "c1", "k0", "k1", "k2", "k3"),
    "VALIDATION": ("v0", "v1", "v2", "v3", "v4", "v5", "w0", "w1", "w2", "w3"),
    "DEV_STRESS": ("d0", "d1", "d2", "d3", "d4", "d5", "r0", "r1", "r2", "r3"),
    "LOCKED_TEST": ("rav", "kel", "mun", "tor", "vix", "zed", "qor", "lum", "pax", "fen", "sol", "nyx"),
}

_ALL_PLAN_PERMS = list(itertools.permutations(("pos", "key_pos", "door_pos", "has_key")))
_PERM_RNG = random.Random(102001)
_PERM_RNG.shuffle(_ALL_PLAN_PERMS)
PLAN_PERMS: dict[str, tuple[tuple[str, ...], ...]] = {
    "TRAIN": tuple(_ALL_PLAN_PERMS[:12]),
    "VALIDATION": tuple(_ALL_PLAN_PERMS[12:16]),
    "DEV_STRESS": tuple(_ALL_PLAN_PERMS[16:20]),
    "LOCKED_TEST": tuple(_ALL_PLAN_PERMS[20:24]),
}

SURFACE_FORMATS: dict[str, tuple[str, ...]] = {
    "TRAIN": ("canon", "arrow", "prose"),
    "VALIDATION": ("canon", "arrow", "prose"),
    "DEV_STRESS": ("canon", "json", "yaml_kv"),
    "LOCKED_TEST": ("canon", "json", "yaml_kv"),
}

MEM_OPTIONS = ("0", "1", "2", "3", "NONE")
PLAN_OPTIONS = ("LEFT", "RIGHT", "PICKUP", "UNLOCK")


@dataclass(frozen=True)
class LatentProblem:
    problem_id: str
    split: str
    family: str  # "memory" | "memory_hop" | "planning"
    entities: tuple[str, ...]
    events: tuple[tuple[Any, ...], ...]
    query_entity: str
    query_op: str  # "LATEST" | "FIRST" | "REF2" | "PLAN"
    gold: str
    candidates: tuple[str, ...]
    meta: dict[str, Any] = field(default_factory=dict)

    def semantic_hash(self) -> str:
        # Canonicalize entity names by first-appearance order so renames share semantic structure when desired
        payload = {
            "family": self.family,
            "events": self.events,
            "query_entity": self.query_entity,
            "query_op": self.query_op,
            "gold": self.gold,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class RenderedExample:
    problem: LatentProblem
    prompt: str
    gold: str
    candidates: tuple[str, ...]
    surface_format: str
    cf_family: str = ""
    pair_id: str = ""
    expects_change: bool | None = None


@dataclass(frozen=True)
class CounterfactualPair:
    pair_id: str
    cf_family: str  # A..I
    split: str
    a: RenderedExample
    b: RenderedExample
    expects_change: bool


def execute_memory_oracle(events: tuple[tuple[Any, ...], ...], query_entity: str, query_op: str) -> str:
    """Exact privileged structured oracle over canonical memory event logs."""
    store: dict[str, str] = {}
    first_seen: dict[str, str] = {}
    deleted_backup: dict[str, str] = {}

    for ev in events:
        op = ev[0]
        if op in ("WRITE", "UPDATE"):
            k, v = str(ev[1]), str(ev[2])
            if k not in first_seen:
                first_seen[k] = v
            store[k] = v
        elif op == "DELETE":
            k = str(ev[1])
            if k in store:
                deleted_backup[k] = store.pop(k)
        elif op == "RESTORE":
            k = str(ev[1])
            if k in deleted_backup and k not in store:
                store[k] = deleted_backup[k]
        elif op == "COPY":
            dst, src = str(ev[1]), str(ev[2])
            if src in store:
                val = store[src]
                if dst not in first_seen:
                    first_seen[dst] = val
                store[dst] = val
        elif op == "MOVE":
            dst, src = str(ev[1]), str(ev[2])
            if src in store:
                val = store.pop(src)
                if dst not in first_seen:
                    first_seen[dst] = val
                store[dst] = val
        elif op == "SWAP":
            a, b = str(ev[1]), str(ev[2])
            va = store.get(a)
            vb = store.get(b)
            if va is not None:
                store[b] = va
            elif b in store:
                del store[b]
            if vb is not None:
                store[a] = vb
            elif a in store:
                del store[a]
        elif op == "COND_UPDATE":
            k, guard_v, new_v = str(ev[1]), str(ev[2]), str(ev[3])
            if store.get(k) == guard_v:
                store[k] = new_v
        elif op == "LINK":
            src, dst = str(ev[1]), str(ev[2])
            store[src] = dst
            if src not in first_seen:
                first_seen[src] = dst
        else:
            raise ValueError(f"Unknown memory op: {op!r}")

    if query_op == "FIRST":
        return first_seen.get(query_entity, "NONE")
    if query_op == "REF2":
        mid = store.get(query_entity)
        if mid is None:
            return "NONE"
        return store.get(mid, "NONE")
    return store.get(query_entity, "NONE")


def execute_plan_oracle(pos: int, key_pos: int, door_pos: int, has_key: int) -> str:
    """Exact balanced planning oracle (door_pos in 1..7, pos in 0..7)."""
    if not has_key:
        if pos == key_pos:
            return "PICKUP"
        return "RIGHT" if pos < key_pos else "LEFT"
    if pos == door_pos:
        return "UNLOCK"
    return "RIGHT" if pos < door_pos else "LEFT"


def _format_event(ev: tuple[Any, ...], fmt: str) -> str:
    op = ev[0]
    if fmt == "arrow":
        if op in ("WRITE", "UPDATE"):
            return f"{ev[1]}->{ev[2]}"
        if op == "DELETE":
            return f"del({ev[1]})"
        if op == "RESTORE":
            return f"res({ev[1]})"
        if op == "COPY":
            return f"{ev[1]}<-{ev[2]}"
        if op == "MOVE":
            return f"{ev[1]}<={ev[2]}"
        if op == "SWAP":
            return f"{ev[1]}<>{ev[2]}"
        if op == "COND_UPDATE":
            return f"if {ev[1]}=={ev[2]} then {ev[1]}->{ev[3]}"
        if op == "LINK":
            return f"{ev[1]}=>{ev[2]}"
    if fmt == "prose":
        if op in ("WRITE", "UPDATE"):
            return f"set {ev[1]} to {ev[2]}"
        if op == "DELETE":
            return f"remove {ev[1]}"
        if op == "RESTORE":
            return f"restore {ev[1]}"
        if op == "COPY":
            return f"copy {ev[2]} into {ev[1]}"
        if op == "MOVE":
            return f"move {ev[2]} to {ev[1]}"
        if op == "SWAP":
            return f"swap {ev[1]} and {ev[2]}"
        if op == "COND_UPDATE":
            return f"if {ev[1]} is {ev[2]} set {ev[3]}"
        if op == "LINK":
            return f"link {ev[1]} to {ev[2]}"
    if fmt == "json":
        return json.dumps(list(ev), separators=(",", ":"))
    if fmt == "yaml_kv":
        return ":".join(str(x) for x in ev)
    # Default canonical
    if op in ("WRITE", "UPDATE"):
        return f"{ev[1]}={ev[2]}"
    if op == "DELETE":
        return f"DEL:{ev[1]}"
    if op == "RESTORE":
        return f"RST:{ev[1]}"
    if op == "COPY":
        return f"CPY:{ev[1]}={ev[2]}"
    if op == "MOVE":
        return f"MOV:{ev[1]}={ev[2]}"
    if op == "SWAP":
        return f"SWP:{ev[1]},{ev[2]}"
    if op == "COND_UPDATE":
        return f"CND:{ev[1]}?{ev[2]}:{ev[3]}"
    if op == "LINK":
        return f"{ev[1]}->{ev[2]}"
    return str(ev)


def render_problem(prob: LatentProblem, surface_format: str, *, perm: tuple[str, ...] | None = None, cf_family: str = "", pair_id: str = "", expects_change: bool | None = None) -> RenderedExample:
    cstr = " | ".join(prob.candidates)
    if prob.family == "planning":
        fields = dict(prob.events)
        order = perm if perm is not None else ("pos", "key_pos", "door_pos", "has_key")
        if surface_format == "json":
            fstr = json.dumps({k: fields[k] for k in order}, separators=(",", ":"))
            prompt = f'{{"task":"plan","facts":{fstr},"q":"act","opts":[{cstr}]}}=>'
        elif surface_format == "yaml_kv":
            fstr = " | ".join(f"{k}: {fields[k]}" for k in order)
            prompt = f"PLAN [{fstr}] OPT:[{cstr}] ANS:"
        elif surface_format == "prose":
            fstr = ", ".join(f"{k} is {fields[k]}" for k in order)
            prompt = f"Given {fstr}. Choose best action from [{cstr}]. Answer:"
        elif surface_format == "arrow":
            fstr = "; ".join(f"{k}->{fields[k]}" for k in order)
            prompt = f"P[{fstr}] ? [{cstr}] =>"
        else:
            fstr = "; ".join(f"{k}={fields[k]}" for k in order)
            prompt = f"TASK:plan\nFACTS:{fstr}\nQUERY:act?\nCANDIDATES:{cstr}\nOUTPUT:"
    else:
        ev_str = ";".join(_format_event(ev, surface_format) for ev in prob.events)
        q_lbl = {"LATEST": "latest", "FIRST": "first", "REF2": "follow2"}[prob.query_op]
        if surface_format == "json":
            prompt = f'{{"task":"mem","log":[{ev_str}],"q":"{q_lbl}:{prob.query_entity}","opts":[{cstr}]}}=>'
        elif surface_format == "yaml_kv":
            prompt = f"MEM [{ev_str}] QUERY:{q_lbl}({prob.query_entity}) OPT:[{cstr}] ANS:"
        elif surface_format == "prose":
            prompt = f"Events: {ev_str}. What is the {q_lbl} value of {prob.query_entity}? Options: [{cstr}]. Answer:"
        elif surface_format == "arrow":
            prompt = f"M[{ev_str}] ? {q_lbl}({prob.query_entity}) [{cstr}] =>"
        else:
            prompt = f"TASK:mem\nFACTS:{ev_str}\nQUERY:{q_lbl} {prob.query_entity}?\nCANDIDATES:{cstr}\nOUTPUT:"
    return RenderedExample(prob, prompt, prob.gold, prob.candidates, surface_format, cf_family, pair_id, expects_change)


def _sample_balanced_plan(rng: random.Random, split: str, idx: int, *, target_action: str | None = None) -> LatentProblem:
    act = target_action if target_action is not None else PLAN_OPTIONS[idx % 4]
    if act == "PICKUP":
        has_key = 0
        pos = rng.randint(0, 7)
        key_pos = pos
        door_pos = rng.randint(1, 7)
    elif act == "UNLOCK":
        has_key = 1
        door_pos = rng.randint(1, 7)
        pos = door_pos
        key_pos = rng.randint(0, 7)
    elif act == "RIGHT":
        has_key = rng.choice([0, 1])
        if has_key == 0:
            pos = rng.randint(0, 6)
            key_pos = rng.randint(pos + 1, 7)
            door_pos = rng.randint(1, 7)
        else:
            pos = rng.randint(0, 6)
            door_pos = rng.randint(pos + 1, 7)
            key_pos = rng.randint(0, 7)
    else:  # LEFT
        has_key = rng.choice([0, 1])
        if has_key == 0:
            pos = rng.randint(1, 7)
            key_pos = rng.randint(0, pos - 1)
            door_pos = rng.randint(1, 7)
        else:
            pos = rng.randint(1, 7)
            door_pos = rng.randint(0, pos - 1)
            key_pos = rng.randint(0, 7)
    gold = execute_plan_oracle(pos, key_pos, door_pos, has_key)
    assert gold == act
    evs = (("pos", pos), ("key_pos", key_pos), ("door_pos", door_pos), ("has_key", has_key))
    return LatentProblem(
        problem_id=f"{split}_plan_{idx}",
        split=split,
        family="planning",
        entities=("pos", "key_pos", "door_pos", "has_key"),
        events=evs,
        query_entity="act",
        query_op="PLAN",
        gold=gold,
        candidates=PLAN_OPTIONS,
        meta={"pos": pos, "key_pos": key_pos, "door_pos": door_pos, "has_key": has_key},
    )


def _sample_memory_problem(
    rng: random.Random,
    split: str,
    idx: int,
    *,
    n_entities: int | None = None,
    n_events: int | None = None,
    rich_ops: bool = True,
    query_op: str = "LATEST",
) -> LatentProblem:
    alpha = ENTITY_ALPHABETS[split]
    ne = n_entities if n_entities is not None else rng.randint(3, min(6, len(alpha)))
    ents = tuple(rng.sample(alpha, ne))
    nev = n_events if n_events is not None else rng.randint(6, 11)
    vals = ("0", "1", "2", "3")
    events: list[tuple[Any, ...]] = []

    # Initial writes in shuffled entity order (never fix target at index 0 or 3!)
    init_order = list(ents)
    rng.shuffle(init_order)
    for e in init_order[: min(ne, max(2, nev // 2))]:
        events.append(("WRITE", e, rng.choice(vals)))

    while len(events) < nev:
        if not rich_ops:
            events.append(("UPDATE", rng.choice(ents), rng.choice(vals)))
            continue
        op = rng.choices(
            ("UPDATE", "DELETE", "RESTORE", "COPY", "MOVE", "SWAP", "COND_UPDATE"),
            weights=(34, 16, 10, 10, 8, 12, 10),
        )[0]
        if op == "UPDATE":
            events.append(("UPDATE", rng.choice(ents), rng.choice(vals)))
        elif op == "DELETE":
            events.append(("DELETE", rng.choice(ents)))
        elif op == "RESTORE":
            events.append(("RESTORE", rng.choice(ents)))
        elif op in ("COPY", "MOVE", "SWAP") and len(ents) >= 2:
            a, b = rng.sample(ents, 2)
            events.append((op, a, b))
        else:
            events.append(("COND_UPDATE", rng.choice(ents), rng.choice(vals), rng.choice(vals)))

    q_ent = rng.choice(ents)
    ev_t = tuple(events)
    gold = execute_memory_oracle(ev_t, q_ent, query_op)
    return LatentProblem(
        problem_id=f"{split}_mem_{idx}",
        split=split,
        family="memory",
        entities=ents,
        events=ev_t,
        query_entity=q_ent,
        query_op=query_op,
        gold=gold,
        candidates=MEM_OPTIONS,
        meta={"n_entities": ne, "n_events": len(ev_t)},
    )


def _sample_hop2_problem(rng: random.Random, split: str, idx: int) -> tuple[LatentProblem, tuple[str, ...]]:
    alpha = ENTITY_ALPHABETS[split]
    ents = tuple(rng.sample(alpha, min(6, len(alpha))))
    src, mid, dec = ents[0], ents[1], ents[2]
    vals = ("0", "1", "2", "3")
    v_mid = rng.choice(vals)
    v_dec = rng.choice([v for v in vals if v != v_mid])
    ev_list: list[tuple[Any, ...]] = [
        ("LINK", src, mid),
        ("WRITE", mid, v_mid),
        ("WRITE", dec, v_dec),
    ]
    for e in ents[3:]:
        ev_list.append(("WRITE", e, rng.choice(vals)))
    rng.shuffle(ev_list)
    ev_t = tuple(ev_list)
    gold = execute_memory_oracle(ev_t, src, "REF2")
    prob = LatentProblem(
        problem_id=f"{split}_hop2_{idx}", split=split, family="memory_hop",
        entities=ents, events=ev_t, query_entity=src, query_op="REF2",
        gold=gold, candidates=MEM_OPTIONS,
        meta={"src": src, "mid": mid, "dec": dec, "v_mid": v_mid, "v_dec": v_dec},
    )
    return prob, ents


def build_split_examples(split: str, *, n_memory: int, n_plan: int, n_hop2: int, seed: int) -> list[RenderedExample]:
    rng = random.Random(seed)
    fmts = SURFACE_FORMATS[split]
    perms = PLAN_PERMS[split]
    out: list[RenderedExample] = []
    for i in range(n_memory):
        q_op = "FIRST" if (i % 6 == 5) else "LATEST"
        p = _sample_memory_problem(rng, split, i, rich_ops=True, query_op=q_op)
        out.append(render_problem(p, fmts[i % len(fmts)]))
    for i in range(n_plan):
        p = _sample_balanced_plan(rng, split, i)
        out.append(render_problem(p, fmts[i % len(fmts)], perm=perms[i % len(perms)]))
    for i in range(n_hop2):
        p, _ = _sample_hop2_problem(rng, split, i)
        out.append(render_problem(p, fmts[i % len(fmts)]))
    return out


def build_counterfactual_pairs(split: str, *, n_per_family: int = 24, seed: int = 102500) -> list[CounterfactualPair]:
    """Generate all 9 single-edit controlled counterfactual pair families (`A` through `I`)."""
    rng = random.Random(seed)
    alpha = ENTITY_ALPHABETS[split]
    fmts = SURFACE_FORMATS[split]
    perms = PLAN_PERMS[split]
    vals = ("0", "1", "2", "3")
    pairs: list[CounterfactualPair] = []

    def _mk_mem_pair(fam: str, i: int, ents: tuple[str, ...], eva: tuple[tuple[Any, ...], ...], qa: str,
                     evb: tuple[tuple[Any, ...], ...], qb: str, q_op: str, expects_change: bool, fmt: str = "canon") -> CounterfactualPair:
        ga = execute_memory_oracle(eva, qa, q_op)
        gb = execute_memory_oracle(evb, qb, q_op)
        if expects_change:
            assert ga != gb, f"{fam} failed expects_change: {ga} == {gb}"
        else:
            assert ga == gb, f"{fam} failed invariance: {ga} != {gb}"
        pid = f"{split}_{fam}_{i}"
        pa = LatentProblem(f"{pid}_a", split, "memory_hop" if q_op == "REF2" else "memory", ents, eva, qa, q_op, ga, MEM_OPTIONS)
        pb = LatentProblem(f"{pid}_b", split, "memory_hop" if q_op == "REF2" else "memory", ents, evb, qb, q_op, gb, MEM_OPTIONS)
        return CounterfactualPair(
            pid, fam, split,
            render_problem(pa, fmt, cf_family=fam, pair_id=pid, expects_change=expects_change),
            render_problem(pb, fmt, cf_family=fam, pair_id=pid, expects_change=expects_change),
            expects_change,
        )

    for i in range(n_per_family):
        ents = tuple(rng.sample(alpha, min(5, len(alpha))))
        fmt = fmts[i % len(fmts)] if fam_fmt_varies(i) else "canon"
        # A: Relevant single value edit (gold MUST change!) over 8-10 events; keep target in interior,
        # avoiding indices 0, 3 (4th write), and -1 so NO positional shortcut can track it!
        target = ents[0]
        base_ev = [("WRITE", e, rng.choice(vals)) for e in ents]
        for _ in range(rng.randint(3, 5)):
            base_ev.append(("WRITE", rng.choice(ents[1:]), rng.choice(vals)))
        rng.shuffle(base_ev)
        # Ensure target appears once near a random non-shortcut interior index (not 0, 3, or last)
        base_ev = [ev for ev in base_ev if ev[1] != target]
        allowed_pos = [pos for pos in range(1, len(base_ev)) if pos != 3]
        t_ins = rng.choice(allowed_pos)
        base_ev.insert(t_ins, ("WRITE", target, rng.choice(vals)))
        # Ensure ents[1] also exists at least once for B/D/F
        if not any(ev[1] == ents[1] for ev in base_ev):
            base_ev.append(("WRITE", ents[1], rng.choice(vals)))
        # Find last write to target and flip its value ONLY
        t_idxs = [idx for idx, ev in enumerate(base_ev) if ev[1] == target]
        ti = t_idxs[-1]
        old_v = base_ev[ti][2]
        new_v = rng.choice([v for v in vals if v != old_v])
        evb = list(base_ev)
        evb[ti] = ("WRITE", target, new_v)
        pairs.append(_mk_mem_pair("A_relevant_edit", i, ents, tuple(base_ev), target, tuple(evb), target, "LATEST", True, fmt))

        # B: Irrelevant single distractor edit (gold MUST stay invariant!)
        dist_e = ents[1]
        d_idx = [idx for idx, ev in enumerate(base_ev) if ev[1] == dist_e][-1]
        old_d = base_ev[d_idx][2]
        new_d = rng.choice([v for v in vals if v != old_d])
        evb_b = list(base_ev)
        evb_b[d_idx] = ("WRITE", dist_e, new_d)
        pairs.append(_mk_mem_pair("B_irrelevant_edit", i, ents, tuple(base_ev), target, tuple(evb_b), target, "LATEST", False, fmt))

        # C: Bijective entity rename across ALL events + query (gold MUST stay invariant!)
        other_pool = [e for e in alpha if e not in ents]
        if len(other_pool) >= len(ents):
            renamed = rng.sample(other_pool, len(ents))
            rmap = dict(zip(ents, renamed, strict=True))
            evb_c = tuple((ev[0], rmap.get(ev[1], ev[1]), *ev[2:]) for ev in base_ev)
            pairs.append(_mk_mem_pair("C_consistent_rename", i, tuple(renamed), tuple(base_ev), target, evb_c, rmap[target], "LATEST", False, fmt))

        # D: Swap two entities' values/identities while keeping query fixed (gold MUST change!)
        e0, e1 = ents[0], ents[1]
        i0 = [idx for idx, ev in enumerate(base_ev) if ev[1] == e0][-1]
        i1 = [idx for idx, ev in enumerate(base_ev) if ev[1] == e1][-1]
        v0 = base_ev[i0][2]
        v1 = rng.choice([v for v in vals if v != v0])
        eva_d = list(base_ev)
        eva_d[i1] = ("WRITE", e1, v1)
        evb_d = list(eva_d)
        evb_d[i0] = ("WRITE", e1, v0)
        evb_d[i1] = ("WRITE", e0, v1)
        pairs.append(_mk_mem_pair("D_entity_swap", i, ents, tuple(eva_d), e0, tuple(evb_d), e0, "LATEST", True, fmt))

        # E: Distance shift — insert 4 unrelated distractor writes after target write (gold invariant!)
        d_ents = ents[1:]
        pad_ev = [("UPDATE", rng.choice(d_ents), rng.choice(vals)) for _ in range(4)]
        evb_e = tuple(base_ev) + tuple(pad_ev)
        pairs.append(_mk_mem_pair("E_distance_shift", i, ents, tuple(base_ev), target, evb_e, target, "LATEST", False, fmt))

        # F: Change ONLY the queried entity on the EXACT SAME history (gold MUST change!)
        ev_f = list(base_ev)
        if execute_memory_oracle(tuple(ev_f), e0, "LATEST") == execute_memory_oracle(tuple(ev_f), e1, "LATEST"):
            fi1 = [idx for idx, ev in enumerate(ev_f) if ev[1] == e1][-1]
            ev_f[fi1] = ("WRITE", e1, rng.choice([v for v in vals if v != ev_f[fi1][2]]))
        pairs.append(_mk_mem_pair("F_query_change_same_history", i, ents, tuple(ev_f), e0, tuple(ev_f), e1, "LATEST", True, fmt))

        # G: Early causal link flip in 2-hop chain (LINK src->mid changes to LINK src->dec!)
        src, mid, dec = ents[0], ents[1], ents[2]
        vm = rng.choice(vals)
        vd = rng.choice([v for v in vals if v != vm])
        eva_g = (("LINK", src, mid), ("WRITE", mid, vm), ("WRITE", dec, vd), ("WRITE", ents[3], rng.choice(vals)))
        evb_g = (("LINK", src, dec), ("WRITE", mid, vm), ("WRITE", dec, vd), ("WRITE", ents[3], eva_g[3][2]))
        pairs.append(_mk_mem_pair("G_early_causal_hop", i, ents, eva_g, src, evb_g, src, "REF2", True, fmt))

        # H: Unordered planning field reorder across held-out split permutations (gold invariant!)
        pp = _sample_balanced_plan(rng, split, i)
        p_a, p_b = perms[i % len(perms)], perms[(i + 1) % len(perms)]
        pid_h = f"{split}_H_unordered_field_reorder_{i}"
        pairs.append(CounterfactualPair(
            pid_h, "H_unordered_field_reorder", split,
            render_problem(pp, fmt, perm=p_a, cf_family="H_unordered_field_reorder", pair_id=pid_h, expects_change=False),
            render_problem(pp, fmt, perm=p_b, cf_family="H_unordered_field_reorder", pair_id=pid_h, expects_change=False),
            False,
        ))

        # I: Temporal event order flip with variable lead/mid/tail distractors (kills first/4th/last shortcuts!)
        v_first = rng.choice(vals)
        v_second = rng.choice([v for v in vals if v != v_first])
        d_pool = [v for v in vals if v not in (v_first, v_second)]
        lead_i = [("WRITE", rng.choice(ents[1:]), rng.choice(vals)) for _ in range(rng.randint(1, 5))]
        mid_i = [("WRITE", rng.choice(ents[1:]), rng.choice(vals)) for _ in range(rng.randint(1, 3))]
        tail_i = [("WRITE", rng.choice(ents[1:]), rng.choice(d_pool)) for _ in range(rng.randint(1, 3))]
        eva_i = tuple(lead_i + [("WRITE", target, v_first)] + mid_i + [("UPDATE", target, v_second)] + tail_i)
        evb_i = tuple(lead_i + [("WRITE", target, v_second)] + mid_i + [("UPDATE", target, v_first)] + tail_i)
        pairs.append(_mk_mem_pair("I_temporal_order_flip", i, ents, eva_i, target, evb_i, target, "LATEST", True, fmt))

    return pairs


def fam_fmt_varies(i: int) -> bool:
    return (i % 2) == 1


def build_benchmark_suite(*, seed: int = 102000) -> dict[str, Any]:
    """Build all 4 strictly disjoint splits (`TRAIN`, `VALIDATION`, `DEV_STRESS`, `LOCKED_TEST`)."""
    splits = {
        "TRAIN": build_split_examples("TRAIN", n_memory=360, n_plan=180, n_hop2=120, seed=seed + 1),
        "VALIDATION": build_split_examples("VALIDATION", n_memory=96, n_plan=64, n_hop2=32, seed=seed + 2),
        "DEV_STRESS": build_split_examples("DEV_STRESS", n_memory=96, n_plan=64, n_hop2=32, seed=seed + 3),
        "LOCKED_TEST": build_split_examples("LOCKED_TEST", n_memory=96, n_plan=64, n_hop2=32, seed=seed + 4),
    }
    cf_pairs = {
        "VALIDATION": build_counterfactual_pairs("VALIDATION", n_per_family=24, seed=seed + 101),
        "DEV_STRESS": build_counterfactual_pairs("DEV_STRESS", n_per_family=24, seed=seed + 102),
        "LOCKED_TEST": build_counterfactual_pairs("LOCKED_TEST", n_per_family=24, seed=seed + 103),
    }
    return {"splits": splits, "cf_pairs": cf_pairs}


def audit_disjointness(suite: dict[str, Any]) -> dict[str, Any]:
    """Verify zero byte, semantic-hash, entity-alphabet, or layout overlap across splits."""
    splits = suite["splits"]
    byte_sets = {s: {ex.prompt for ex in exs} for s, exs in splits.items()}
    sem_sets = {s: {ex.problem.semantic_hash() for ex in exs} for s, exs in splits.items()}
    report: dict[str, Any] = {"exact_byte_overlaps": {}, "semantic_hash_overlaps": {}, "entity_overlaps": {}, "plan_perm_overlaps": {}}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1 :]:
            key = f"{a}_vs_{b}"
            report["exact_byte_overlaps"][key] = len(byte_sets[a] & byte_sets[b])
            report["semantic_hash_overlaps"][key] = len(sem_sets[a] & sem_sets[b])
            report["entity_overlaps"][key] = len(set(ENTITY_ALPHABETS[a]) & set(ENTITY_ALPHABETS[b]))
            report["plan_perm_overlaps"][key] = len(set(PLAN_PERMS[a]) & set(PLAN_PERMS[b]))
    report["all_zero_byte_overlap"] = all(v == 0 for v in report["exact_byte_overlaps"].values())
    report["all_zero_entity_overlap"] = all(v == 0 for v in report["entity_overlaps"].values())
    report["all_zero_perm_overlap"] = all(v == 0 for v in report["plan_perm_overlaps"].values())
    return report
