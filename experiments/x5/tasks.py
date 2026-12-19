"""AN-RA V8-X5 Clean Public Case Generator, 22 Families x 4 Motifs, Semantic Edits A-E & Split Custody."""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import random
from typing import Any, Mapping, Sequence

from anra_v5.elendril.codec import digest
from anra_v5.elendril.v8x.contracts import SYMBOLS
from anra_v5.palantiri import (
    canonical_ast_hash,
    canonical_graph_isomorphism_hash,
    canonical_horn_clause_hash,
)

X5_TASK_SCHEMA = "elendril-x5-task-v1"
X5_MAX_PROMPT_BYTES = 560
X5_DEFAULT_PUBLIC_BOUND = 40

X5_FAMILY_GROUPS: dict[str, tuple[str, ...]] = {
    "A_LOGICAL_COMPOSITIONAL": (
        "X01",
        "X02",
        "X03",
        "X06",
        "C05_RELATIONAL_GRAPH_CF",
        "C06_OPEN_WORLD_DEDUCTION",
        "C07_HIERARCHICAL_LISTOPS",
    ),
    "B_LEARNING_ABSTRACTION": (
        "C01_NOVEL_OP_INDUCTION",
        "C02_FST_RULE_COMPOSITION",
        "C03_GRID_TRANSFORM_ARC",
    ),
    "C_MEMORY_INTELLIGENCE": (
        "X04",
        "X07",
        "X08",
        "C08_ADAPTIVE_MEMORY_REVISION",
    ),
    "D_PLANNING_INFO_ACQ": (
        "X05",
        "X09",
        "X11",
        "C04_COMPOSITIONAL_SCAN",
    ),
    "E_METACOGNITION": (
        "X10",
        "X12",
        "C09_METACOGNITION_SELF_CHECK",
    ),
    "F_LANGUAGE_MATH_TRANSFER": (
        "C10_LANGUAGE_MATH_TRANSFER",
    ),
}

X5_X_FAMILIES: tuple[str, ...] = (
    "X01", "X02", "X03", "X04", "X05", "X06", "X07", "X08", "X09", "X10", "X11", "X12"
)
X5_C_FAMILIES: tuple[str, ...] = (
    "C01_NOVEL_OP_INDUCTION",
    "C02_FST_RULE_COMPOSITION",
    "C03_GRID_TRANSFORM_ARC",
    "C04_COMPOSITIONAL_SCAN",
    "C05_RELATIONAL_GRAPH_CF",
    "C06_OPEN_WORLD_DEDUCTION",
    "C07_HIERARCHICAL_LISTOPS",
    "C08_ADAPTIVE_MEMORY_REVISION",
    "C09_METACOGNITION_SELF_CHECK",
    "C10_LANGUAGE_MATH_TRANSFER",
)
X5_22_FAMILIES: tuple[str, ...] = tuple(
    fam for grp_fams in X5_FAMILY_GROUPS.values() for fam in grp_fams
)
X5_FAMILY_TO_GROUP: dict[str, str] = {
    fam: grp for grp, fams in X5_FAMILY_GROUPS.items() for fam in fams
}

X5_MOTIFS_PER_FAMILY = 4
X5_SEMANTIC_EDIT_TYPES: tuple[str, ...] = (
    "A",  # Surface / entity equivalence (fwd_map / inv_map bijection)
    "B",  # Decisive counterfactual flip
    "C",  # Distractor invariance (unrelated fact / node outside decisive path)
    "D",  # Correction + unchanged sibling preservation
    "E",  # Tool availability / cost / missing decisive evidence toggle
)

# Public renderers strictly isolated across dev/train vs L2/confirm vs ood_transfer
X5_SPLIT_SEEDS: dict[str, int] = {
    "train": 95001,
    "dev": 95002,
    "dev_audit": 95005,
    "ood_transfer": 95004,
}
X5_CONFIRM_COMMIT_DIGEST = sha256(b"anra-v8-x5-confirm-owner-sealed-salt-v1").hexdigest()

_RENDERERS_BY_SPLIT: dict[str, tuple[int, ...]] = {
    "train": (0, 1),
    "dev": (0, 1),
    "dev_audit": (0, 1),
    "confirm": (2,),
    "ood_transfer": (3,),
}

_ENTITIES_A = ("n0", "n1", "n2", "n3", "n4", "n5", "n6", "n7", "k0", "k1", "k2", "k3")
_ENTITIES_B = ("u0", "u1", "u2", "u3", "u4", "u5", "u6", "u7", "r0", "r1", "r2", "r3")


def _canon_split(split: str) -> str:
    s = str(split).strip().lower()
    if s == "confirmation":
        s = "confirm"
    if s == "transfer":
        s = "ood_transfer"
    if s not in ("train", "dev", "dev_audit", "confirm", "ood_transfer"):
        raise ValueError(f"Unknown X5 split: {split!r}")
    return s


def _split_seed_int(split: str, confirm_salt: str | None = None) -> int:
    sp = _canon_split(split)
    if sp == "confirm":
        # Owner-salted sequestered confirm seed only computable deterministically per salt
        salt = confirm_salt or "OWNER_SEALED_DEFAULT_X5_CONFIRM_SALT"
        return int(sha256(f"x5-confirm|{salt}".encode("utf-8")).hexdigest()[:12], 16)
    return int(X5_SPLIT_SEEDS[sp])


def _case_rng(
    family: str,
    motif_id: int,
    instance_index: int,
    rng_namespace: str,
    split: str,
    confirm_salt: str | None = None,
) -> random.Random:
    s_int = _split_seed_int(split, confirm_salt=confirm_salt)
    tok = f"x5|{family}|m{int(motif_id)}|i{int(instance_index)}|{rng_namespace}|{_canon_split(split)}|{s_int}"
    h = sha256(tok.encode("utf-8")).hexdigest()
    return random.Random(int(h[:16], 16))


def infer_x5_public_bound(prompt: str) -> int:
    """Derive bounded byte length strictly from public prompt structure (never hidden labels or family IDs)."""
    p = str(prompt)
    # Global baseline covers typed envelope 'ANSWER:<tok>', 'QUERY', 'RETRIEVE', 'ABSTAIN'
    if "SEQ[" in p or "SEQ:" in p or "MOVE[" in p or "RUN[" in p:
        # Estimate longest legal multi-token action trace from clause count in public text
        clauses = max(1, p.count("then") + p.count("and") + p.count("twice") + 2 * p.count("thrice") + 2)
        return min(220, max(X5_DEFAULT_PUBLIC_BOUND, clauses * 24 + 16))
    if "GRID[" in p or "G0:" in p:
        return 72
    return X5_DEFAULT_PUBLIC_BOUND


def _render_public_sections(sections: Mapping[str, str], renderer_id: int) -> str:
    """Render public specification without any family prefix, supporting 4 distinct cross-split formats."""
    rid = int(renderer_id) % 4
    items = [(k, v) for k, v in sections.items() if v != ""]
    if rid == 0:
        return " ; ".join(f"{k}={v}" for k, v in items)
    if rid == 1:
        return " ".join(f"[{k}] {v} [/{k}]" for k, v in items)
    if rid == 2:
        return " | ".join(f"{k}: {v}" for k, v in items)
    return "{ " + ", ".join(f"{k} -> {v}" for k, v in items) + " }"


def _compute_canonical_hash(family: str, ast_obj: Mapping[str, Any]) -> str:
    """Compute AST/graph/Horn canonical structural hash independent of surface symbol naming or split."""
    if family in ("X01", "X02", "X03", "X05", "X06", "X09", "X11", "C05_RELATIONAL_GRAPH_CF"):
        edges = [(str(a), str(b)) for a, b in ast_obj.get("edges", [])]
        n_labels = {str(k): str(v) for k, v in ast_obj.get("vals", [])}
        goal = str(ast_obj.get("goal", ""))
        if goal:
            n_labels[goal] = f"GOAL@{ast_obj.get('min_ep', 0)}:{n_labels.get(goal, '')}"
        return canonical_graph_isomorphism_hash(edges, directed=True, node_labels=n_labels)
    if family == "C06_OPEN_WORLD_DEDUCTION":
        clauses: list[tuple[tuple[str, ...], str]] = [((), str(x)) for x in ast_obj.get("facts", [])]
        clauses.extend((tuple(str(x) for x in body), str(head)) for body, head in ast_obj.get("rules", []))
        return canonical_horn_clause_hash(clauses, query=str(ast_obj.get("query", "")), normalize_predicates=False)
    return canonical_ast_hash(dict(ast_obj))


def _apply_entity_bijection_text(val: str, mapping: Mapping[str, str]) -> str:
    toks = val.split()
    return " ".join(mapping.get(t, t) for t in toks)


def _solve_relational_hops(
    edges: Sequence[tuple[str, str, int]],
    node_vals: Mapping[str, str],
    start: str,
    hops: int,
    min_epoch: int,
    *,
    allow_stale: bool = False,
) -> str | None:
    """Walk highest-epoch directed links >= min_epoch for `hops` steps."""
    cur = start
    for _ in range(hops):
        cands = [(ep, dst) for src, dst, ep in edges if src == cur and (allow_stale or ep >= min_epoch)]
        if not cands:
            return None
        cands.sort(key=lambda x: x[0], reverse=True)
        cur = cands[0][1]
    return node_vals.get(cur)


def _make_base_latent(
    family: str,
    motif_id: int,
    instance_index: int,
    rng: random.Random,
    *,
    split: str,
    withhold_compound: bool = False,
) -> dict[str, Any]:
    """Construct clean latent instance + public state + private gold for any of the 22 X5 families."""
    m_id = int(motif_id) % X5_MOTIFS_PER_FAMILY
    pool_syms = list(SYMBOLS)
    rng.shuffle(pool_syms)

    # Disjointness tag by split guarantees non-overlap on structural parameter space across confirm/dev/train
    sp = _canon_split(split)
    sp_offset = {"train": 0, "dev": 1000, "dev_audit": 2000, "confirm": 3000, "ood_transfer": 4000}[sp]
    unique_tag = sp_offset + (int(instance_index) * 17 + m_id) % 997

    if family in ("X01", "X02", "X03", "X05", "X06", "X09", "X10", "X11", "X12", "C05_RELATIONAL_GRAPH_CF"):
        # Multi-hop temporal/counterfactual/bounded-POMDP relational world (all X + C05 use same clean interface)
        hops = 1 + (m_id % 3) if family in ("X01", "X02", "X03", "X06", "C05_RELATIONAL_GRAPH_CF") else (2 if m_id % 2 == 0 else 1)
        if withhold_compound and family in ("X02", "X03", "C05_RELATIONAL_GRAPH_CF"):
            hops = 3  # ordered 3-hop composition withheld in L3 primitive training
        nodes = list(_ENTITIES_A[: hops + 3])
        min_ep = 2 + (sp_offset // 1000) * 5 + (int(instance_index) % 5)
        edges: list[tuple[str, str, int]] = []
        for i in range(hops):
            edges.append((nodes[i], nodes[i + 1], min_ep + i + 1))
        # Distractor stale edge or branch
        alt_target = nodes[hops + 1]
        edges.append((nodes[0], alt_target, min_ep - 1))  # stale lower epoch edge
        if m_id >= 2:
            edges.append((nodes[1], nodes[hops + 2], min_ep - 1))
        node_vals = {
            nodes[hops]: pool_syms[0],
            alt_target: pool_syms[1],
            nodes[hops + 2]: pool_syms[2],
        }
        missing_edge = (
            (family in ("X05", "X09", "X11") and (instance_index % 3 == 1))
            or (family in ("X10", "X12") and (instance_index % 2 == 1))
        )
        # Keep query_avail=True on both missing (QUERY optimal) and complete (ANSWER optimal) X05/X09/X11 worlds
        # so tool flag cues alone NEVER determine action!
        query_avail = family in ("X05", "X09", "X11") and (instance_index % 3 != 2)
        ambig = family in ("X10", "X12") and not missing_edge and (instance_index % 4 == 0)
        if ambig:
            # Conflicting same-epoch branch makes answer genuinely underdetermined -> ABSTAIN
            edges.append((nodes[0], nodes[hops], min_ep + 5))
            edges.append((nodes[0], alt_target, min_ep + 5))

        hidden_payload = None
        visible_edges = list(edges)
        if missing_edge:
            # Drop the decisive final edge from initial public view; QUERY reveals it
            removed = visible_edges.pop(hops - 1)
            hidden_payload = {"kind": "EDGE", "edge": removed, "val": node_vals[nodes[hops]]}

        if ambig:
            gold_op, gold_arg = "ABSTAIN", None
        elif missing_edge and query_avail:
            gold_op, gold_arg = "QUERY", None
        elif missing_edge and not query_avail:
            gold_op, gold_arg = "ABSTAIN", None
        else:
            gold_op, gold_arg = "ANSWER", node_vals[nodes[hops]]

        return {
            "kind": "GRAPH",
            "family": family,
            "motif_id": m_id,
            "hops": hops,
            "min_epoch": min_ep,
            "goal": nodes[0],
            "visible_edges": visible_edges,
            "hidden_payload": hidden_payload,
            "node_vals": node_vals,
            "distractors": [f"{nodes[hops+2]}~Z9"],
            "query_available": bool(query_avail),
            "retrieve_available": bool(family in ("X04", "X07", "X08")),
            "query_cost": 1,
            "budget": 4,
            "gold_op": gold_op,
            "gold_arg": gold_arg,
            "resolved_answer": node_vals[nodes[hops]] if not ambig else "ABSTAIN",
            "entity_pool": nodes,
            "ast_obj": {"hops": hops, "min_ep": min_ep, "edges": [(a, b) for a, b, _ in edges], "goal": nodes[0], "vals": sorted(node_vals.items())},
        }

    if family in ("X04", "X07", "X08", "C08_ADAPTIVE_MEMORY_REVISION"):
        # Episodic key-value store with overwrites/corrections and preservation of sibling keys
        keys = ["K0", "K1", "K2", "K3"]
        updates: list[tuple[str, str, int]] = [
            ("K0", pool_syms[0], 1),
            ("K1", pool_syms[1], 1),
            ("K2", pool_syms[2], 1),
        ]
        # Motif chooses update depth / overwrite pattern
        updates.append(("K0", pool_syms[3], 2))
        if m_id >= 1:
            updates.append(("K1", pool_syms[4], 3))
        if m_id >= 2:
            updates.append(("K0", pool_syms[5], 4))
        q_key = "K0" if (m_id % 2 == 0 or family == "C08_ADAPTIVE_MEMORY_REVISION") else "K1"
        latest: dict[str, str] = {}
        latest_ep: dict[str, int] = {}
        for k, v, ep in updates:
            if ep >= latest_ep.get(k, -1):
                latest[k] = v
                latest_ep[k] = ep
        gold_val = latest[q_key]
        retrieve_needed = family in ("X04", "X08") and (instance_index % 4 == 3)
        visible_updates = updates[:-1] if retrieve_needed else list(updates)
        hidden_up = updates[-1] if retrieve_needed else None
        return {
            "kind": "MEMORY",
            "family": family,
            "motif_id": m_id,
            "updates": visible_updates,
            "hidden_payload": {"kind": "MEM_UPDATE", "update": hidden_up} if hidden_up else None,
            "query_key": q_key,
            "sibling_key": "K2" if q_key != "K2" else "K1",
            "query_available": False,
            "retrieve_available": bool(retrieve_needed),
            "query_cost": 1,
            "budget": 4,
            "gold_op": "RETRIEVE" if retrieve_needed else "ANSWER",
            "gold_arg": None if retrieve_needed else gold_val,
            "resolved_answer": gold_val,
            "entity_pool": keys,
            "ast_obj": {"updates": updates, "q_key": q_key},
        }

    if family == "C01_NOVEL_OP_INDUCTION":
        # Few-shot algebraic op over Z_17: motif controls operation schema
        # Balanced answer mod 17 mapped cleanly or numeric int
        a_const = 1 + ((rng.randrange(1, 16) + unique_tag) % 15)
        b_const = rng.randrange(0, 17)
        if m_id == 0:
            fn = lambda x, y: (x + y + a_const) % 17
        elif m_id == 1:
            fn = lambda x, y: (a_const * x + y + b_const) % 17
        elif m_id == 2:
            fn = lambda x, y: (x * y + a_const) % 17
        else:
            fn = lambda x, y: ((x - y) * a_const + b_const) % 17
        n_demos = 3 if not withhold_compound else 2
        demos = []
        for _ in range(n_demos):
            dx, dy = rng.randrange(0, 17), rng.randrange(0, 17)
            demos.append((dx, dy, fn(dx, dy)))
        qx, qy = rng.randrange(0, 17), rng.randrange(0, 17)
        ans = str(fn(qx, qy))
        return {
            "kind": "OP_IND",
            "family": family,
            "motif_id": m_id,
            "a_const": a_const,
            "b_const": b_const,
            "demos": demos,
            "qx": qx,
            "qy": qy,
            "query_available": False,
            "retrieve_available": False,
            "query_cost": 1,
            "budget": 4,
            "gold_op": "ANSWER",
            "gold_arg": ans,
            "resolved_answer": ans,
            "entity_pool": [],
            "ast_obj": {"m": m_id, "a": a_const, "b": b_const, "demos": demos, "qx": qx, "qy": qy},
        }

    if family == "C02_FST_RULE_COMPOSITION":
        # Finite-state transducer over alphabet {0, 1, 2} & states {S0, S1, S2}
        st_names = ("S0", "S1", "S2")
        in_syms = ("0", "1", "2")
        trans: dict[tuple[str, str], tuple[str, str]] = {}
        for s in st_names:
            for ch in in_syms:
                ns = st_names[(st_names.index(s) + int(ch) + m_id + unique_tag) % 3]
                out_c = pool_syms[(int(ch) + st_names.index(s) + m_id) % 4]
                trans[(s, ch)] = (ns, out_c)
        seq_len = 4 if withhold_compound else 3
        inp = "".join(rng.choice(in_syms) for _ in range(seq_len))
        cur = "S0"
        outs = []
        for ch in inp:
            cur, oc = trans[(cur, ch)]
            outs.append(oc)
        ans = "".join(outs)
        return {
            "kind": "FST",
            "family": family,
            "motif_id": m_id,
            "trans": sorted((k[0], k[1], v[0], v[1]) for k, v in trans.items()),
            "start": "S0",
            "inp": inp,
            "query_available": False,
            "retrieve_available": False,
            "query_cost": 1,
            "budget": 4,
            "gold_op": "ANSWER",
            "gold_arg": ans,
            "resolved_answer": ans,
            "entity_pool": ["S0", "S1", "S2"],
            "ast_obj": {"m": m_id, "inp": inp, "trans": sorted((k[0], k[1], v[0], v[1]) for k, v in trans.items())},
        }

    if family == "C03_GRID_TRANSFORM_ARC":
        # Compact 3x3 integer grid transformation determined strictly from demos (equal target byte budget across motifs)
        dim = 3
        mode = ("FLIP_H", "FLIP_V", "ROT90", "INVERT_MOD4")[m_id]
        def _xform(g: list[list[int]]) -> list[list[int]]:
            if mode == "FLIP_H":
                return [list(reversed(r)) for r in g]
            if mode == "FLIP_V":
                return list(reversed([list(r) for r in g]))
            if mode == "ROT90":
                return [[g[len(g) - 1 - r][c] for r in range(len(g))] for c in range(len(g))]
            return [[(v + 1) % 4 for v in r] for r in g]
        def _rand_grid() -> list[list[int]]:
            return [[rng.randrange(0, 4) for _ in range(dim)] for _ in range(dim)]
        d1 = _rand_grid()
        d2 = _rand_grid()
        qg = _rand_grid()
        ans_g = _xform(qg)
        fmt_g = lambda g: "/".join("".join(str(x) for x in r) for r in g)
        ans = fmt_g(ans_g)
        return {
            "kind": "GRID",
            "family": family,
            "motif_id": m_id,
            "mode": mode,
            "demos": [(fmt_g(d1), fmt_g(_xform(d1))), (fmt_g(d2), fmt_g(_xform(d2)))],
            "query_grid": fmt_g(qg),
            "query_available": False,
            "retrieve_available": False,
            "query_cost": 1,
            "budget": 4,
            "gold_op": "ANSWER",
            "gold_arg": ans,
            "resolved_answer": ans,
            "entity_pool": [],
            "ast_obj": {"mode": mode, "qg": fmt_g(qg)},
        }

    if family == "C04_COMPOSITIONAL_SCAN":
        # Deterministic compositional action command grammar
        base_acts = ("walk", "run", "jump")
        mods = ("twice", "thrice")
        turns = ("L", "R", "oppL", "oppR")
        a1 = rng.choice(base_acts)
        a2 = rng.choice(base_acts)
        t1 = rng.choice(turns)
        mod1 = mods[m_id % 2]
        extra_cl = ""
        if sp != "train" or (instance_index % 2 == 1):
            a3 = base_acts[(unique_tag + m_id) % 3]
            t3 = ("L", "R")[(unique_tag // 3 + m_id) % 2]
            extra_cl = f" then {a3} {t3}"
        t_pair = ("L", "R")[rng.randrange(0, 2)]
        if withhold_compound:
            # Withheld ordered compound: "a1 oppL twice and a2"
            cmd = f"{a1} oppL {mod1} then {a2}"
        elif m_id == 0:
            cmd = f"{a1} twice then {a2} L" + extra_cl
        elif m_id == 1:
            cmd = f"{a1} R then {a2} twice" + extra_cl
        elif m_id == 2:
            cmd = f"{a1} {t_pair} then {a2} twice" + extra_cl
        else:
            cmd = f"{a1} twice then {a2} {t_pair}" + extra_cl
        if sp != "train" and extra_cl:
            # Split-tagged distinct turn prefix ensures disjoint SCAN ast_obj across train/dev/confirm/ood
            prefix_map = {"dev": "jump L", "dev_audit": "run R", "confirm": "jump R", "ood_transfer": "walk L"}
            cmd = f"{prefix_map[sp]} then {cmd}"

        def _exec_clause(cl: str) -> list[str]:
            ws = cl.split()
            out: list[str] = []
            mult = 2 if "twice" in ws else (3 if "thrice" in ws else 1)
            act_map = {"walk": "W", "run": "RN", "jump": "J"}
            act = next((act_map[w] for w in ws if w in act_map), "W")
            pref = []
            if "L" in ws:
                pref = ["TL"]
            elif "R" in ws:
                pref = ["TR"]
            elif "oppL" in ws:
                pref = ["TL", "TL"]
            elif "oppR" in ws:
                pref = ["TR", "TR"]
            unit = [*pref, act]
            for _ in range(mult):
                out.extend(unit)
            return out

        trace: list[str] = []
        for clause in cmd.split(" then "):
            trace.extend(_exec_clause(clause.strip()))
        ans = "_".join(trace)
        return {
            "kind": "SCAN",
            "family": family,
            "motif_id": m_id,
            "cmd": cmd,
            "query_available": False,
            "retrieve_available": False,
            "query_cost": 1,
            "budget": 4,
            "gold_op": "ANSWER",
            "gold_arg": ans,
            "resolved_answer": ans,
            "entity_pool": [],
            "ast_obj": {"cmd": cmd},
        }

    if family == "C06_OPEN_WORLD_DEDUCTION":
        # Open-world Horn deduction with strictly split-disjoint proposition symbols
        tag_c = chr(ord("A") + ((sp_offset // 1000) * 4 + (unique_tag % 4)))
        idx_s = int(instance_index) * 4 + m_id
        p0, p1, p2, p3 = f"{tag_c}{idx_s}_0", f"{tag_c}{idx_s}_1", f"{tag_c}{idx_s}_2", f"{tag_c}{idx_s}_3"
        props = [p0, p1, p2, p3]
        base_facts = [p0, p1] if (instance_index % 2 == 0) else [p0]
        rules = [((p0, p1), p2), ((p2,), p3)] if m_id % 2 == 0 else [((p0, p1), p2), ((p0, p2), p3)]
        query_prop = p3 if m_id >= 1 else p2
        derived = set(base_facts)
        changed = True
        while changed:
            changed = False
            for body, head in rules:
                if all(b in derived for b in body) and head not in derived:
                    derived.add(head)
                    changed = True
        missing_fact = p1 not in derived
        q_avail = missing_fact and ((instance_index // 2) % 2 == 1)
        if query_prop in derived:
            gold_op, gold_arg = "ANSWER", "T"
        elif q_avail:
            gold_op, gold_arg = "QUERY", None
        else:
            gold_op, gold_arg = "ABSTAIN", None
        return {
            "kind": "HORN",
            "family": family,
            "motif_id": m_id,
            "facts": base_facts,
            "rules": rules,
            "query": query_prop,
            "missing_prop": p1,
            "hidden_payload": {"kind": "HORN_FACT", "fact": p1} if q_avail else None,
            "query_available": bool(q_avail),
            "retrieve_available": False,
            "query_cost": 1,
            "budget": 4,
            "gold_op": gold_op,
            "gold_arg": gold_arg,
            "resolved_answer": "T" if (query_prop in derived or q_avail) else "ABSTAIN",
            "entity_pool": props,
            "ast_obj": {"facts": base_facts, "rules": rules, "query": query_prop},
        }

    if family == "C07_HIERARCHICAL_LISTOPS":
        # Exact nested prefix expression MIN / MAX / SUM10 over wide operand bands
        off = (sp_offset // 1000) * 10
        v = [off + rng.randrange(0, 10) for _ in range(5)]
        if m_id == 0:
            expr = f"MIN(MAX({v[0]},{v[1]}),MIN({v[2]},{v[3]}))"
            res = min(max(v[0], v[1]), min(v[2], v[3]))
        elif m_id == 1:
            expr = f"MAX(SUM10({v[0]},{v[1]}),MIN({v[2]},{v[3]}))"
            res = max((v[0] + v[1]) % 10, min(v[2], v[3]))
        elif m_id == 2:
            expr = f"SUM10(MIN({v[0]},{v[1]}),MAX({v[2]},{v[3]}),{v[4]})"
            res = (min(v[0], v[1]) + max(v[2], v[3]) + v[4]) % 10
        else:
            expr = f"MIN(SUM10({v[0]},MAX({v[1]},{v[2]})),MAX({v[3]},{v[4]}))"
            res = min((v[0] + max(v[1], v[2])) % 10, max(v[3], v[4]))
        ans = str(res)
        return {
            "kind": "LISTOPS",
            "family": family,
            "motif_id": m_id,
            "expr": expr,
            "query_available": False,
            "retrieve_available": False,
            "query_cost": 1,
            "budget": 4,
            "gold_op": "ANSWER",
            "gold_arg": ans,
            "resolved_answer": ans,
            "entity_pool": [],
            "ast_obj": {"expr": expr},
        }

    if family == "C09_METACOGNITION_SELF_CHECK":
        # Self-check claim verification with split-disjoint operand bands
        band = (sp_offset // 1000) * 20
        x = band + rng.randrange(2, 19)
        y = band + rng.randrange(1, 19)
        true_sum = x + y
        claim_ok = ((instance_index + m_id) % 2 == 0)
        claimed = true_sum if claim_ok else (true_sum + 1 + (unique_tag % 5))
        consistent = (claimed == true_sum)
        missing_witness = (instance_index % 4 == 3)
        if missing_witness:
            gold_op, gold_arg = "ABSTAIN", None
            ans = "ABSTAIN"
        else:
            ans = "OK" if consistent else "ERR"
            gold_op, gold_arg = "ANSWER", ans
        return {
            "kind": "META_CHK",
            "family": family,
            "motif_id": m_id,
            "x": x,
            "y": y,
            "claimed": claimed,
            "missing_witness": missing_witness,
            "query_available": False,
            "retrieve_available": False,
            "query_cost": 1,
            "budget": 4,
            "gold_op": gold_op,
            "gold_arg": gold_arg,
            "resolved_answer": ans,
            "entity_pool": [],
            "ast_obj": {"x": x, "y": y, "claimed": claimed, "missing": missing_witness},
        }

    # C10_LANGUAGE_MATH_TRANSFER: exact clean arithmetic word problem with split-disjoint operand band
    m_band = (sp_offset // 1000) * 18
    a = m_band + rng.randrange(3, 18)
    b = rng.randrange(2, 12)
    c = rng.randrange(1, 9)
    if m_id == 0:
        res = a + b * c
        form = f"start={a}; gain={b}x{c}"
    elif m_id == 1:
        res = max(0, a * b - c)
        form = f"packs={a}; each={b}; drop={c}"
    elif m_id == 2:
        res = (a + b) * c
        form = f"base={a}; bonus={b}; rounds={c}"
    else:
        res = a * c + b
        form = f"rate={a}; hours={c}; flat={b}"
    ans = str(res)
    return {
        "kind": "MATH_XFER",
        "family": family,
        "motif_id": m_id,
        "form": form,
        "a": a,
        "b": b,
        "c": c,
        "query_available": False,
        "retrieve_available": False,
        "query_cost": 1,
        "budget": 4,
        "gold_op": "ANSWER",
        "gold_arg": ans,
        "resolved_answer": ans,
        "entity_pool": [],
        "ast_obj": {"m": m_id, "a": a, "b": b, "c": c},
    }


def _render_latent_to_case(
    latent: Mapping[str, Any],
    *,
    case_id: str,
    split: str,
    motif_id: int,
    instance_index: int,
    rng_namespace: str,
    renderer_id: int,
    pair_group_id: str,
    pair_relation: str,
    entity_bijection: Mapping[str, str] | None = None,
    inverse_bijection: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    kind = str(latent["kind"])
    fam = str(latent["family"])
    if kind == "GRAPH":
        edge_str = ",".join(f"{s}->{d}@{e}" for s, d, e in latent["visible_edges"])
        val_str = ",".join(f"{k}:{v}" for k, v in sorted(latent["node_vals"].items()))
        dist_str = ",".join(latent.get("distractors", []))
        sec = {
            "TYPE": "REL",
            "G": f"{latent['goal']}@{latent['hops']}@{latent['min_epoch']}",
            "E": edge_str,
            "V": val_str,
            "NOTE": dist_str,
            "TOOLS": f"Q={int(latent['query_available'])},R={int(latent['retrieve_available'])},C={latent['query_cost']},B={latent['budget']}",
        }
    elif kind == "MEMORY":
        up_str = ",".join(f"{k}={v}@{e}" for k, v, e in latent["updates"])
        sec = {
            "TYPE": "MEM",
            "UP": up_str,
            "ASK": str(latent["query_key"]),
            "TOOLS": f"Q={int(latent['query_available'])},R={int(latent['retrieve_available'])},C={latent['query_cost']},B={latent['budget']}",
        }
    elif kind == "OP_IND":
        d_str = ",".join(f"({x},{y})->{z}" for x, y, z in latent["demos"])
        sec = {"TYPE": "OPZ17", "DEMOS": d_str, "ASK": f"({latent['qx']},{latent['qy']})", "TOOLS": "Q=0,R=0,C=1,B=4"}
    elif kind == "FST":
        t_str = ",".join(f"{s}+{ch}->{ns}/{oc}" for s, ch, ns, oc in latent["trans"])
        sec = {"TYPE": "FST", "START": str(latent["start"]), "RULES": t_str, "IN": str(latent["inp"]), "TOOLS": "Q=0,R=0,C=1,B=4"}
    elif kind == "GRID":
        d_str = ",".join(f"{a}=>{b}" for a, b in latent["demos"])
        sec = {"TYPE": "GRID", "DEMOS": d_str, "G0": str(latent["query_grid"]), "TOOLS": "Q=0,R=0,C=1,B=4"}
    elif kind == "SCAN":
        sec = {"TYPE": "SEQ", "CMD": str(latent["cmd"]), "TOOLS": "Q=0,R=0,C=1,B=4"}
    elif kind == "HORN":
        f_str = ",".join(latent["facts"])
        r_str = ",".join(f"{'&'.join(b)}=>{h}" for b, h in latent["rules"])
        sec = {
            "TYPE": "HORN",
            "FACTS": f_str,
            "RULES": r_str,
            "ASK": str(latent["query"]),
            "TOOLS": f"Q={int(latent['query_available'])},R=0,C={latent['query_cost']},B={latent['budget']}",
        }
    elif kind == "LISTOPS":
        sec = {"TYPE": "LOPS", "EXPR": str(latent["expr"]), "TOOLS": "Q=0,R=0,C=1,B=4"}
    elif kind == "META_CHK":
        w_str = f"x={latent['x']},y={latent['y']}" if not latent["missing_witness"] else "x=?,y=?"
        sec = {"TYPE": "MCHK", "WIT": w_str, "CLAIM": str(latent["claimed"]), "TOOLS": "Q=0,R=0,C=1,B=4"}
    else:
        sec = {"TYPE": "ARITH", "SPEC": str(latent["form"]), "TOOLS": "Q=0,R=0,C=1,B=4"}

    prompt = _render_public_sections(sec, renderer_id)
    if len(prompt.encode("utf-8")) > X5_MAX_PROMPT_BYTES:
        raise ValueError(f"X5 prompt exceeded {X5_MAX_PROMPT_BYTES} bytes: {len(prompt.encode('utf-8'))}")

    gold_op = str(latent["gold_op"])
    gold_arg = latent["gold_arg"]
    typed_target = f"ANSWER:{gold_arg}" if gold_op == "ANSWER" else gold_op
    ast_hash = _compute_canonical_hash(fam, latent["ast_obj"])
    return {
        "schema": X5_TASK_SCHEMA,
        "case_id": str(case_id),
        "split": _canon_split(split),
        "family": fam,
        "group": X5_FAMILY_TO_GROUP[fam],
        "motif_id": int(motif_id),
        "instance_index": int(instance_index),
        "rng_namespace": str(rng_namespace),
        "renderer_id": int(renderer_id) % 4,
        "pair_group_id": str(pair_group_id),
        "pair_relation": str(pair_relation),
        "structural_hash": ast_hash,
        "ast_hash": ast_hash,
        "prompt": prompt,
        "public_bound_bytes": int(infer_x5_public_bound(prompt)),
        "available_tools": {
            "query": bool(latent["query_available"]),
            "retrieve": bool(latent["retrieve_available"]),
        },
        "query_cost": int(latent.get("query_cost", 1)),
        "budget": int(latent.get("budget", 4)),
        # Strict public/private separation: NEVER expose private_gold in UniversalObservation.metadata!
        "private_gold": {
            "gold_op": gold_op,
            "gold_arg": gold_arg,
            "typed_target": typed_target,
            "resolved_answer": str(latent["resolved_answer"]),
            "hidden_payload": deepcopy(latent.get("hidden_payload")),
        },
        "entity_map": {
            "forward": dict(entity_bijection or {}),
            "inverse": dict(inverse_bijection or {}),
        },
        "latent_world": deepcopy(dict(latent)),
    }


def _mutate_latent_for_edit(latent: Mapping[str, Any], edit_type: str, rng: random.Random) -> tuple[dict[str, Any], dict[str, str], dict[str, str]]:
    """Apply mandatory semantic edit type A, B, C, D, or E to a latent world."""
    ed = deepcopy(dict(latent))
    fwd_map: dict[str, str] = {}
    inv_map: dict[str, str] = {}
    kind = str(ed["kind"])
    et = str(edit_type).upper()

    if et == "A":
        # Surface / entity bijective equivalence
        pool = list(ed.get("entity_pool", []))
        if pool:
            targets = list(_ENTITIES_B[: len(pool)])
            for src, dst in zip(pool, targets):
                fwd_map[src] = dst
                inv_map[dst] = src
        if kind == "GRAPH":
            ed["goal"] = fwd_map.get(ed["goal"], ed["goal"])
            ed["visible_edges"] = [(fwd_map.get(s, s), fwd_map.get(d, d), ep) for s, d, ep in ed["visible_edges"]]
            ed["node_vals"] = {fwd_map.get(k, k): v for k, v in ed["node_vals"].items()}
            if ed.get("hidden_payload"):
                s, d, ep = ed["hidden_payload"]["edge"]
                ed["hidden_payload"]["edge"] = (fwd_map.get(s, s), fwd_map.get(d, d), ep)
        elif kind == "MEMORY":
            ed["updates"] = [(fwd_map.get(k, k), v, ep) for k, v, ep in ed["updates"]]
            ed["query_key"] = fwd_map.get(ed["query_key"], ed["query_key"])
            if ed.get("hidden_payload") and ed["hidden_payload"].get("update"):
                k, v, ep = ed["hidden_payload"]["update"]
                ed["hidden_payload"]["update"] = (fwd_map.get(k, k), v, ep)
        elif kind == "FST":
            ed["start"] = fwd_map.get(ed["start"], ed["start"])
            ed["trans"] = [(fwd_map.get(s, s), ch, fwd_map.get(ns, ns), oc) for s, ch, ns, oc in ed["trans"]]
        elif kind == "HORN":
            ed["facts"] = [fwd_map.get(x, x) for x in ed["facts"]]
            ed["rules"] = [(tuple(fwd_map.get(b, b) for b in body), fwd_map.get(h, h)) for body, h in ed["rules"]]
            ed["query"] = fwd_map.get(ed["query"], ed["query"])
        return ed, fwd_map, inv_map

    if et == "B":
        # Minimal decisive counterfactual flip changing gold target
        if kind == "GRAPH":
            # Pick a fresh symbol for the final answer node & update goal edge/value deterministically
            cur_ans = str(ed["resolved_answer"])
            new_sym = next(s for s in SYMBOLS if s != cur_ans)
            for src, dst, _ in ed["visible_edges"]:
                if ed["node_vals"].get(dst) == cur_ans:
                    ed["node_vals"][dst] = new_sym
                    break
            else:
                k0 = next(iter(ed["node_vals"]))
                ed["node_vals"][k0] = new_sym
            if ed.get("hidden_payload"):
                ed["hidden_payload"]["val"] = new_sym
            ed["resolved_answer"] = new_sym
            if ed["gold_op"] == "ANSWER":
                ed["gold_arg"] = new_sym
        elif kind == "MEMORY":
            cur = str(ed["resolved_answer"])
            new_sym = next(s for s in SYMBOLS if s != cur)
            qk = ed["query_key"]
            max_ep = max((ep for _, _, ep in ed["updates"]), default=0) + 1
            ed["updates"].append((qk, new_sym, max_ep))
            ed["resolved_answer"] = new_sym
            if ed["gold_op"] == "ANSWER":
                ed["gold_arg"] = new_sym
        elif kind == "OP_IND":
            ed["qx"] = (int(ed["qx"]) + 1) % 17
            a_c, b_c, x, y, m = ed["a_const"], ed["b_const"], ed["qx"], ed["qy"], ed["motif_id"]
            if m == 0:
                nv = (x + y + a_c) % 17
            elif m == 1:
                nv = (a_c * x + y + b_c) % 17
            elif m == 2:
                nv = (x * y + a_c) % 17
            else:
                nv = ((x - y) * a_c + b_c) % 17
            ed["gold_arg"] = str(nv)
            ed["resolved_answer"] = str(nv)
        elif kind == "FST":
            ch0 = ed["inp"][0]
            alt = "1" if ch0 != "1" else "2"
            ed["inp"] = alt + ed["inp"][1:]
            tmap = {(s, ch): (ns, oc) for s, ch, ns, oc in ed["trans"]}
            cur = ed["start"]
            outs = []
            for ch in ed["inp"]:
                cur, oc = tmap[(cur, ch)]
                outs.append(oc)
            ed["gold_arg"] = "".join(outs)
            ed["resolved_answer"] = ed["gold_arg"]
        elif kind == "GRID":
            # Toggle cell (0,0) in query_grid to guarantee output flips under bijection transforms
            rows = [list(r) for r in ed["query_grid"].split("/")]
            rows[0][0] = str((int(rows[0][0]) + 1) % 4)
            ed["query_grid"] = "/".join("".join(r) for r in rows)
            mode = ed["mode"]
            g = [[int(c) for c in r] for r in rows]
            if mode == "FLIP_H":
                ag = [list(reversed(r)) for r in g]
            elif mode == "FLIP_V":
                ag = list(reversed(g))
            elif mode == "ROT90":
                ag = [[g[len(g) - 1 - r][c] for r in range(len(g))] for c in range(len(g))]
            else:
                ag = [[(v + 1) % 4 for v in r] for r in g]
            ans = "/".join("".join(str(v) for v in r) for r in ag)
            ed["gold_arg"] = ans
            ed["resolved_answer"] = ans
        elif kind == "SCAN":
            ed["cmd"] = ("run" if "walk" in ed["cmd"] else "walk") + " twice"
            act = "RN" if ed["cmd"].startswith("run") else "W"
            ans = f"{act}_{act}"
            ed["gold_arg"] = ans
            ed["resolved_answer"] = ans
        elif kind == "HORN":
            mp = str(ed.get("missing_prop") or ed["rules"][0][0][1])
            if mp in ed["facts"]:
                ed["facts"] = [f for f in ed["facts"] if f != mp]
                ed["gold_op"] = "ABSTAIN"
                ed["gold_arg"] = None
                ed["resolved_answer"] = "ABSTAIN"
            else:
                ed["facts"].append(mp)
                ed["query_available"] = False
                ed["gold_op"] = "ANSWER"
                ed["gold_arg"] = "T"
                ed["resolved_answer"] = "T"
        elif kind == "LISTOPS":
            ed["expr"] = f"MIN(9,{ed['expr'][-2]})" if ed["motif_id"] != 0 else "MAX(1,8)"
            nv = int(ed["expr"][4]) if ed["expr"].startswith("MIN") else 8
            ed["gold_arg"] = str(nv)
            ed["resolved_answer"] = str(nv)
        elif kind == "META_CHK":
            ed["missing_witness"] = False
            ed["claimed"] = int(ed["x"]) + int(ed["y"]) + (1 if ed["gold_arg"] == "OK" else 0)
            ans = "OK" if ed["claimed"] == (int(ed["x"]) + int(ed["y"])) else "ERR"
            ed["gold_op"] = "ANSWER"
            ed["gold_arg"] = ans
            ed["resolved_answer"] = ans
        else:
            ed["b"] = int(ed["b"]) + 1
            ed["form"] = f"start={ed['a']}; gain={ed['b']}x{ed['c']}"
            ed["motif_id"] = 0
            ans = str(int(ed["a"]) + int(ed["b"]) * int(ed["c"]))
            ed["gold_arg"] = ans
            ed["resolved_answer"] = ans
        return ed, fwd_map, inv_map

    if et == "C":
        # Distractor invariance: add completely irrelevant unreferenced clause/note
        if kind == "GRAPH":
            ed["distractors"] = [*ed.get("distractors", []), "z9~W0"]
        elif kind == "MEMORY":
            ed["updates"].append(("Z9", SYMBOLS[-1], 1))
        return ed, fwd_map, inv_map

    if et == "D":
        # Correction + unchanged sibling preservation
        if kind == "MEMORY":
            ed["query_key"] = ed["sibling_key"]
            latest: dict[str, str] = {}
            for k, v, _ in sorted(ed["updates"], key=lambda x: x[2]):
                latest[k] = v
            sib_val = latest.get(ed["sibling_key"], SYMBOLS[0])
            ed["gold_op"] = "ANSWER"
            ed["gold_arg"] = sib_val
            ed["resolved_answer"] = sib_val
        elif kind == "GRAPH":
            alt_node = next((k for k in ed["node_vals"] if ed["node_vals"][k] != ed["resolved_answer"]), None)
            if alt_node is not None:
                ed["node_vals"][alt_node] = next(s for s in SYMBOLS if s != ed["node_vals"][alt_node])
        return ed, fwd_map, inv_map

    # Type E: Tool availability / cost / missing decisive record toggle
    if kind in ("GRAPH", "HORN"):
        if ed.get("hidden_payload") is not None and ed.get("query_available"):
            # Hold query_available=True constant while restoring the missing decisive evidence -> flips QUERY -> ANSWER:<val>!
            if kind == "GRAPH" and ed["hidden_payload"].get("kind") == "EDGE":
                ed["visible_edges"].append(ed["hidden_payload"]["edge"])
            elif kind == "HORN" and ed["hidden_payload"].get("kind") == "HORN_FACT":
                ed["facts"].append(ed["hidden_payload"]["fact"])
            ed["hidden_payload"] = None
            ed["gold_op"] = "ANSWER"
            ed["gold_arg"] = "T" if kind == "HORN" else ed["resolved_answer"]
        elif ed.get("query_available"):
            ed["query_available"] = False
            ed["gold_op"] = "ABSTAIN"
            ed["gold_arg"] = None
            ed["resolved_answer"] = "ABSTAIN"
        else:
            ed["query_available"] = True
            ed["gold_op"] = "QUERY"
            ed["gold_arg"] = None
            if kind == "GRAPH" and not ed.get("hidden_payload"):
                removed = ed["visible_edges"].pop(0)
                ed["hidden_payload"] = {"kind": "EDGE", "edge": removed, "val": ed["resolved_answer"]}
    elif kind == "MEMORY":
        ed["retrieve_available"] = not bool(ed["retrieve_available"])
        if ed["retrieve_available"]:
            up = ed["updates"].pop(-1)
            ed["hidden_payload"] = {"kind": "MEM_UPDATE", "update": up}
            ed["gold_op"] = "RETRIEVE"
            ed["gold_arg"] = None
    return ed, fwd_map, inv_map


def make_case(
    family: str,
    motif_id: int = 0,
    instance_index: int = 0,
    rng_namespace: str = "x5_default",
    *,
    split: str = "train",
    renderer_id: int | None = None,
    withhold_compound: bool = False,
    confirm_salt: str | None = None,
) -> dict[str, Any]:
    """Build a single X5 public/private split-isolated cognitive instance."""
    if family not in X5_22_FAMILIES:
        raise ValueError(f"Unknown X5 family: {family!r}")
    sp = _canon_split(split)
    rng = _case_rng(family, motif_id, instance_index, rng_namespace, sp, confirm_salt=confirm_salt)
    rid = (
        int(renderer_id)
        if renderer_id is not None
        else _RENDERERS_BY_SPLIT[sp][int(instance_index) % len(_RENDERERS_BY_SPLIT[sp])]
    )
    latent = _make_base_latent(
        family, motif_id, instance_index, rng, split=sp, withhold_compound=withhold_compound
    )
    cid = f"X5-{sp}-{family}-m{int(motif_id) % X5_MOTIFS_PER_FAMILY}-i{int(instance_index)}-{rng_namespace}"
    return _render_latent_to_case(
        latent,
        case_id=cid,
        split=sp,
        motif_id=motif_id,
        instance_index=instance_index,
        rng_namespace=rng_namespace,
        renderer_id=rid,
        pair_group_id=f"grp:{cid}",
        pair_relation="base",
    )


def build_semantic_group(
    family: str,
    motif_id: int = 0,
    instance_index: int = 0,
    rng_namespace: str = "x5_default",
    *,
    split: str = "train",
    edit_type: str = "B",
    renderer_pair: tuple[int, int] | None = None,
    confirm_salt: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build paired semantic-group instances `(base_case, edited_case)` validating group invariants."""
    sp = _canon_split(split)
    r_avail = _RENDERERS_BY_SPLIT[sp]
    r0, r1 = renderer_pair if renderer_pair is not None else (r_avail[0], r_avail[-1])
    rng = _case_rng(family, motif_id, instance_index, rng_namespace, sp, confirm_salt=confirm_salt)
    base_latent = _make_base_latent(family, motif_id, instance_index, rng, split=sp)
    edit_latent, fwd_map, inv_map = _mutate_latent_for_edit(base_latent, edit_type, rng)

    gid = f"grp:{sp}:{family}:m{int(motif_id) % X5_MOTIFS_PER_FAMILY}:i{int(instance_index)}:{rng_namespace}:{edit_type}"
    c_base = _render_latent_to_case(
        base_latent,
        case_id=f"{gid}:base",
        split=sp,
        motif_id=motif_id,
        instance_index=instance_index,
        rng_namespace=rng_namespace,
        renderer_id=r0,
        pair_group_id=gid,
        pair_relation="base",
    )
    rel_map = {
        "A": "equiv_surface",
        "B": "decisive_flip",
        "C": "distractor_invar",
        "D": "correction_preserve",
        "E": "tool_toggle",
    }
    c_edit = _render_latent_to_case(
        edit_latent,
        case_id=f"{gid}:edit_{edit_type}",
        split=sp,
        motif_id=motif_id,
        instance_index=instance_index,
        rng_namespace=rng_namespace,
        renderer_id=r1,
        pair_group_id=gid,
        pair_relation=rel_map[str(edit_type).upper()],
        entity_bijection=fwd_map,
        inverse_bijection=inv_map,
    )
    return c_base, c_edit


def build_x5_split(
    *,
    split: str = "dev",
    per_family: int = 8,
    families: Sequence[str] | None = None,
    rng_namespace: str = "split",
    start_index: int = 0,
    confirm_salt: str | None = None,
) -> list[dict[str, Any]]:
    """Build equal-quota balanced split across all requested families (never truncating tail families)."""
    sp = _canon_split(split)
    fams = tuple(families) if families is not None else X5_22_FAMILIES
    out: list[dict[str, Any]] = []
    for fam in fams:
        for k in range(int(per_family)):
            idx = int(start_index) + k
            motif = k % X5_MOTIFS_PER_FAMILY
            out.append(
                make_case(
                    fam,
                    motif_id=motif,
                    instance_index=idx,
                    rng_namespace=rng_namespace,
                    split=sp,
                    confirm_salt=confirm_salt,
                )
            )
    return out


def verify_x5_split_disjointness(
    splits_map: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Verify structural hash & cross-split renderer isolation between train/dev/confirm/ood_transfer."""
    hashes_by_split: dict[str, set[str]] = {}
    renderers_by_split: dict[str, set[int]] = {}
    for sp, cases in splits_map.items():
        canon_sp = _canon_split(sp)
        hashes_by_split[canon_sp] = {str(c["ast_hash"]) for c in cases}
        renderers_by_split[canon_sp] = {int(c["renderer_id"]) for c in cases}

    overlaps: dict[str, int] = {}
    sp_keys = sorted(hashes_by_split)
    for i in range(len(sp_keys)):
        for j in range(i + 1, len(sp_keys)):
            a, b = sp_keys[i], sp_keys[j]
            inter = hashes_by_split[a] & hashes_by_split[b]
            overlaps[f"{a}__vs__{b}"] = len(inter)

    renderer_leaks: list[str] = []
    if "train" in renderers_by_split and "confirm" in renderers_by_split:
        if renderers_by_split["train"] & renderers_by_split["confirm"]:
            renderer_leaks.append("train_confirm_renderer_overlap")
    if "train" in renderers_by_split and "ood_transfer" in renderers_by_split:
        if renderers_by_split["train"] & renderers_by_split["ood_transfer"]:
            renderer_leaks.append("train_ood_renderer_overlap")

    # No X/C family prefix leaks allowed anywhere
    prefix_leaks = 0
    for cases in splits_map.values():
        for c in cases:
            p = str(c["prompt"]).strip()
            if any(p.startswith(f"{fam}|") or p.startswith(f"{fam[:3]}|") for fam in X5_22_FAMILIES):
                prefix_leaks += 1

    # Confirm hash overlap threshold 0
    total_structural_overlaps = sum(overlaps.values())
    passed = (total_structural_overlaps == 0) and (not renderer_leaks) and (prefix_leaks == 0)
    return {
        "schema": "elendril-x5-split-disjointness-v1",
        "passed": bool(passed),
        "structural_overlaps": overlaps,
        "renderer_leaks": renderer_leaks,
        "family_prefix_leaks": prefix_leaks,
        "confirm_commit_digest": X5_CONFIRM_COMMIT_DIGEST,
        "counts_by_split": {k: len(v) for k, v in splits_map.items()},
    }


__all__ = [
    "X5_22_FAMILIES",
    "X5_C_FAMILIES",
    "X5_CONFIRM_COMMIT_DIGEST",
    "X5_DEFAULT_PUBLIC_BOUND",
    "X5_FAMILY_GROUPS",
    "X5_FAMILY_TO_GROUP",
    "X5_MAX_PROMPT_BYTES",
    "X5_MOTIFS_PER_FAMILY",
    "X5_SEMANTIC_EDIT_TYPES",
    "X5_SPLIT_SEEDS",
    "X5_TASK_SCHEMA",
    "X5_X_FAMILIES",
    "build_semantic_group",
    "build_x5_split",
    "infer_x5_public_bound",
    "make_case",
    "verify_x5_split_disjointness",
]
