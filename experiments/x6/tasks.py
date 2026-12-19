"""AN-RA V8-X6 Repaired Public Case Generator: Fixes D1 (C07), D2 (Tool-E), D3 (Counterbalanced Renderers), D4 (Zero Prompt Overlap)."""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import random
import re
from typing import Any, Mapping, Sequence

from anra_v5.elendril.codec import digest
from anra_v5.elendril.v8x.contracts import SYMBOLS
from anra_v5.palantiri import (
    canonical_ast_hash,
    canonical_graph_isomorphism_hash,
    canonical_horn_clause_hash,
)

X6_TASK_SCHEMA = "elendril-x6-task-v1"
X6_MAX_PROMPT_BYTES = 560
X6_DEFAULT_PUBLIC_BOUND = 40

X6_FAMILY_GROUPS: dict[str, tuple[str, ...]] = {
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

X6_X_FAMILIES: tuple[str, ...] = (
    "X01", "X02", "X03", "X04", "X05", "X06", "X07", "X08", "X09", "X10", "X11", "X12"
)
X6_C_FAMILIES: tuple[str, ...] = (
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
X6_22_FAMILIES: tuple[str, ...] = tuple(
    fam for grp_fams in X6_FAMILY_GROUPS.values() for fam in grp_fams
)
X6_FAMILY_TO_GROUP: dict[str, str] = {
    fam: grp for grp, fams in X6_FAMILY_GROUPS.items() for fam in fams
}

X6_MOTIFS_PER_FAMILY = 4
X6_SEMANTIC_EDIT_TYPES: tuple[str, ...] = ("A", "B", "C", "D", "E")

X6_SPLIT_SEEDS: dict[str, int] = {
    "train": 96001,
    "dev": 96002,
    "dev_audit": 96005,
    "ood_transfer": 96004,
}
X6_CONFIRM_COMMIT_DIGEST = sha256(b"anra-v8-x6-confirm-owner-sealed-salt-v1").hexdigest()

_RENDERERS_BY_SPLIT: dict[str, tuple[int, ...]] = {
    "train": (0, 1),
    "dev": (0, 1),
    "dev_audit": (0, 1),
    "confirm": (2,),
    "ood_transfer": (3,),
}

_ENTITIES_A = ("n0", "n1", "n2", "n3", "n4", "n5", "n6", "n7", "k0", "k1", "k2", "k3")
_ENTITIES_B = ("u0", "u1", "u2", "u3", "u4", "u5", "u6", "u7", "r0", "r1", "r2", "r3")


def counterbalanced_renderer_pair(group_ordinal: int, split: str = "train") -> tuple[int, int]:
    """Alternate `(0, 1)` and `(1, 0)` cleanly within balanced blocks so renderer never cues intervention (Fix D3)."""
    r_avail = _RENDERERS_BY_SPLIT[_canon_split(split)]
    if len(r_avail) == 1:
        return (r_avail[0], r_avail[0])
    return (r_avail[0], r_avail[1]) if (int(group_ordinal) % 2 == 0) else (r_avail[1], r_avail[0])


def _canon_split(split: str) -> str:
    s = str(split).strip().lower()
    if s == "confirmation":
        s = "confirm"
    if s == "transfer":
        s = "ood_transfer"
    if s not in ("train", "dev", "dev_audit", "confirm", "ood_transfer"):
        raise ValueError(f"Unknown X6 split: {split!r}")
    return s


def _split_offset(split: str) -> int:
    return {"train": 0, "dev": 1000, "dev_audit": 2000, "confirm": 3000, "ood_transfer": 4000}[_canon_split(split)]


def _split_seed_int(split: str, confirm_salt: str | None = None) -> int:
    sp = _canon_split(split)
    if sp == "confirm":
        salt = confirm_salt or "OWNER_SEALED_DEFAULT_X6_CONFIRM_SALT"
        return int(sha256(f"x6-confirm|{salt}".encode("utf-8")).hexdigest()[:12], 16)
    return int(X6_SPLIT_SEEDS[sp])


def _case_rng(
    family: str,
    motif_id: int,
    instance_index: int,
    rng_namespace: str,
    split: str,
    confirm_salt: str | None = None,
) -> random.Random:
    s_int = _split_seed_int(split, confirm_salt=confirm_salt)
    tok = f"x6|{family}|m{int(motif_id)}|i{int(instance_index)}|{rng_namespace}|{_canon_split(split)}|{s_int}"
    h = sha256(tok.encode("utf-8")).hexdigest()
    return random.Random(int(h[:16], 16))


def infer_x6_public_bound(prompt: str) -> int:
    """Derive bounded byte length strictly from public prompt structure."""
    p = str(prompt)
    if "TYPE=SEQ" in p or "TYPE: SEQ" in p or "TYPE -> SEQ" in p or "[TYPE] SEQ" in p:
        clauses = max(1, p.count("then") + p.count("and") + p.count("twice") + 2 * p.count("thrice") + 2)
        return min(220, max(X6_DEFAULT_PUBLIC_BOUND, clauses * 24 + 16))
    if "TYPE=GRID" in p or "TYPE: GRID" in p or "TYPE -> GRID" in p or "[TYPE] GRID" in p:
        return 72
    return X6_DEFAULT_PUBLIC_BOUND


def _render_public_sections(sections: Mapping[str, str], renderer_id: int) -> str:
    """Render public specification without family prefixes across 4 cross-split formats."""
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
    if family in ("X01", "X02", "X03", "X05", "X06", "X09", "X10", "X11", "X12", "C05_RELATIONAL_GRAPH_CF"):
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


def _solve_listops_local(expr: str) -> int:
    s = expr.strip()
    if s.isdigit() or (s.startswith("-") and s[1:].isdigit()):
        return int(s)
    m = re.match(r"^(MIN|MAX|SUM10)\((.*)\)$", s)
    if not m:
        raise ValueError(f"Unsupported LOPS expression: {expr!r}")
    op, body = m.group(1), m.group(2)
    args: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in body:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            args.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        args.append("".join(cur).strip())
    vals = [_solve_listops_local(a) for a in args]
    if op == "MIN":
        return min(vals)
    if op == "MAX":
        return max(vals)
    return sum(vals) % 10


def _build_listops_expr(v: Sequence[int], m_id: int) -> tuple[str, int]:
    if m_id == 0:
        expr = f"MIN(MAX({v[0]},{v[1]}),MIN({v[2]},{v[3]}))"
    elif m_id == 1:
        expr = f"MAX(SUM10({v[0]},{v[1]}),MIN({v[2]},{v[3]}))"
    elif m_id == 2:
        expr = f"SUM10(MIN({v[0]},{v[1]}),MAX({v[2]},{v[3]}),{v[4]})"
    else:
        expr = f"MIN(SUM10({v[0]},MAX({v[1]},{v[2]})),MAX({v[3]},{v[4]}))"
    return expr, _solve_listops_local(expr)


def _exec_scan_cmd(cmd: str) -> str:
    act_map = {"walk": "W", "run": "RN", "jump": "J"}
    trace: list[str] = []
    for clause in cmd.split(" then "):
        ws = clause.strip().split()
        mult = 2 if "twice" in ws else (3 if "thrice" in ws else 1)
        act = next((act_map[w] for w in ws if w in act_map), "W")
        pref: list[str] = []
        if "L" in ws:
            pref = ["TL"]
        elif "R" in ws:
            pref = ["TR"]
        elif "oppL" in ws:
            pref = ["TL", "TL"]
        elif "oppR" in ws:
            pref = ["TR", "TR"]
        for _ in range(mult):
            trace.extend([*pref, act])
    return "_".join(trace)


def _sync_graph_gold(ed: dict[str, Any]) -> None:
    """Recompute exact GRAPH gold_op, gold_arg, resolved_answer & ast_obj from visible_edges/node_vals/tools (Fix D2)."""
    goal = str(ed["goal"])
    hops = int(ed["hops"])
    min_ep = int(ed["min_epoch"])
    edges = ed["visible_edges"]
    node_vals = ed["node_vals"]
    cur = goal
    resolvable = True
    ambig = False
    for _ in range(hops):
        cands = [(ep, dst) for s, dst, ep in edges if s == cur and ep >= min_ep]
        if not cands:
            resolvable = False
            break
        max_ep = max(ep for ep, _ in cands)
        best_dsts = sorted({dst for ep, dst in cands if ep == max_ep})
        if len(best_dsts) > 1:
            ambig = True
            break
        cur = best_dsts[0]

    if ambig:
        ed["gold_op"], ed["gold_arg"], ed["resolved_answer"] = "ABSTAIN", None, "ABSTAIN"
    elif not resolvable or cur not in node_vals:
        if ed.get("query_available"):
            ed["gold_op"], ed["gold_arg"] = "QUERY", None
            # Keep resolved_answer synced with hidden_payload if present
            if ed.get("hidden_payload") and ed["hidden_payload"].get("val"):
                ed["resolved_answer"] = str(ed["hidden_payload"]["val"])
        else:
            ed["gold_op"], ed["gold_arg"], ed["resolved_answer"] = "ABSTAIN", None, "ABSTAIN"
    else:
        val = str(node_vals[cur])
        ed["gold_op"], ed["gold_arg"], ed["resolved_answer"] = "ANSWER", val, val

    all_edges = [(a, b) for a, b, _ in ed["visible_edges"]]
    if ed.get("hidden_payload") and ed["hidden_payload"].get("kind") == "EDGE":
        s, d, _ = ed["hidden_payload"]["edge"]
        all_edges.append((s, d))
    ed["ast_obj"] = {
        "hops": hops,
        "min_ep": min_ep,
        "edges": sorted(set(all_edges)),
        "goal": goal,
        "vals": sorted(node_vals.items()),
        "q_avail": bool(ed.get("query_available")),
        "ambig": ambig,
    }


def _sync_memory_gold(ed: dict[str, Any]) -> None:
    """Recompute exact MEMORY gold_op, gold_arg, resolved_answer & ast_obj (Fix D2)."""
    latest: dict[str, str] = {}
    latest_ep: dict[str, int] = {}
    for k, v, ep in ed["updates"]:
        if ep >= latest_ep.get(k, -1):
            latest[k] = v
            latest_ep[k] = ep
    qk = str(ed["query_key"])
    if ed.get("retrieve_available"):
        ed["gold_op"], ed["gold_arg"] = "RETRIEVE", None
        if ed.get("hidden_payload") and ed["hidden_payload"].get("update"):
            _, hv, _ = ed["hidden_payload"]["update"]
            ed["resolved_answer"] = str(hv)
        elif qk in latest:
            ed["resolved_answer"] = str(latest[qk])
    elif qk not in latest:
        ed["gold_op"], ed["gold_arg"], ed["resolved_answer"] = "ABSTAIN", None, "ABSTAIN"
    else:
        val = str(latest[qk])
        ed["gold_op"], ed["gold_arg"], ed["resolved_answer"] = "ANSWER", val, val
    ed["ast_obj"] = {
        "updates": list(ed["updates"]),
        "q_key": qk,
        "r_avail": bool(ed.get("retrieve_available")),
    }


def _sync_horn_gold(ed: dict[str, Any]) -> None:
    derived = set(ed["facts"])
    changed = True
    while changed:
        changed = False
        for body, head in ed["rules"]:
            if all(b in derived for b in body) and head not in derived:
                derived.add(head)
                changed = True
    q = str(ed["query"])
    if q in derived:
        ed["gold_op"], ed["gold_arg"], ed["resolved_answer"] = "ANSWER", "T", "T"
    elif ed.get("query_available"):
        ed["gold_op"], ed["gold_arg"], ed["resolved_answer"] = "QUERY", None, "T"
    else:
        ed["gold_op"], ed["gold_arg"], ed["resolved_answer"] = "ABSTAIN", None, "ABSTAIN"
    ed["ast_obj"] = {
        "facts": sorted(ed["facts"]),
        "rules": list(ed["rules"]),
        "query": q,
        "q_avail": bool(ed.get("query_available")),
    }


def _make_base_latent(
    family: str,
    motif_id: int,
    instance_index: int,
    rng: random.Random,
    *,
    split: str,
    withhold_compound: bool = False,
) -> dict[str, Any]:
    m_id = int(motif_id) % X6_MOTIFS_PER_FAMILY
    pool_syms = list(SYMBOLS)
    rng.shuffle(pool_syms)
    sp = _canon_split(split)
    sp_offset = _split_offset(sp)
    unique_tag = sp_offset + (int(instance_index) * 17 + m_id) % 997

    if family in ("X01", "X02", "X03", "X05", "X06", "X09", "X10", "X11", "X12", "C05_RELATIONAL_GRAPH_CF"):
        hops = 1 + (m_id % 3) if family in ("X01", "X02", "X03", "X06", "C05_RELATIONAL_GRAPH_CF") else (2 if m_id % 2 == 0 else 1)
        if withhold_compound and family in ("X02", "X03", "C05_RELATIONAL_GRAPH_CF"):
            hops = 3
        nodes = list(_ENTITIES_A[: hops + 3])
        min_ep = 2 + (sp_offset // 1000) * 5 + (int(instance_index) % 5)
        edges: list[tuple[str, str, int]] = []
        for i in range(hops):
            edges.append((nodes[i], nodes[i + 1], min_ep + i + 1))
        alt_target = nodes[hops + 1]
        edges.append((nodes[0], alt_target, min_ep - 1))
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
        query_avail = family in ("X05", "X09", "X11") and (instance_index % 3 != 2)
        ambig = family in ("X10", "X12") and not missing_edge and (instance_index % 4 == 0)
        if ambig:
            edges.append((nodes[0], nodes[hops], min_ep + 5))
            edges.append((nodes[0], alt_target, min_ep + 5))

        hidden_payload = None
        visible_edges = list(edges)
        if missing_edge:
            removed = visible_edges.pop(hops - 1)
            hidden_payload = {"kind": "EDGE", "edge": removed, "val": node_vals[nodes[hops]]}

        ed = {
            "kind": "GRAPH",
            "family": family,
            "motif_id": m_id,
            "split": sp,
            "hops": hops,
            "min_epoch": min_ep,
            "goal": nodes[0],
            "visible_edges": visible_edges,
            "hidden_payload": hidden_payload,
            "node_vals": node_vals,
            "alt_target": alt_target,
            "distractors": [f"{nodes[hops+2]}~Z9"],
            "query_available": bool(query_avail),
            "retrieve_available": False,
            "query_cost": 1,
            "budget": 4,
            "entity_pool": nodes,
        }
        _sync_graph_gold(ed)
        return ed

    if family in ("X04", "X07", "X08", "C08_ADAPTIVE_MEMORY_REVISION"):
        keys = ["K0", "K1", "K2", "K3"]
        updates: list[tuple[str, str, int]] = [
            ("K0", pool_syms[0], 1),
            ("K1", pool_syms[1], 1),
            ("K2", pool_syms[2], 1),
            ("K0", pool_syms[3], 2),
        ]
        if m_id >= 1:
            updates.append(("K1", pool_syms[4], 3))
        if m_id >= 2:
            updates.append(("K0", pool_syms[5], 4))
        q_key = "K0" if (m_id % 2 == 0 or family == "C08_ADAPTIVE_MEMORY_REVISION") else "K1"
        retrieve_needed = family in ("X04", "X08") and (instance_index % 4 == 3)
        # Ensure hidden update exists specifically for q_key when retrieve_needed=True
        if retrieve_needed:
            up_val = pool_syms[6]
            hidden_up = (q_key, up_val, 5)
            visible_updates = list(updates)
        else:
            hidden_up = None
            visible_updates = list(updates)
        ed = {
            "kind": "MEMORY",
            "family": family,
            "motif_id": m_id,
            "split": sp,
            "updates": visible_updates,
            "hidden_payload": {"kind": "MEM_UPDATE", "update": hidden_up} if hidden_up else None,
            "query_key": q_key,
            "sibling_key": "K2" if q_key != "K2" else "K1",
            "query_available": False,
            "retrieve_available": bool(retrieve_needed),
            "query_cost": 1,
            "budget": 4,
            "entity_pool": keys,
        }
        _sync_memory_gold(ed)
        return ed

    if family == "C01_NOVEL_OP_INDUCTION":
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

        def _uniquely_identifies(cand_demos: list[tuple[int, int, int]]) -> bool:
            (dx0, dy0, dz0), (dx1, dy1, dz1), (dx2, dy2, dz2) = cand_demos
            if dx0 == dx1 or ((dx0 - dy0) % 17 == (dx1 - dy1) % 17):
                return False
            matches: list[tuple[Any, ...]] = []
            a0 = (dz0 - dx0 - dy0) % 17
            if 1 <= a0 <= 15 and (dx1 + dy1 + a0) % 17 == dz1 and (dx2 + dy2 + a0) % 17 == dz2:
                matches.append((0, a0))
            a2 = (dz0 - dx0 * dy0) % 17
            if 1 <= a2 <= 15 and (dx1 * dy1 + a2) % 17 == dz1 and (dx2 * dy2 + a2) % 17 == dz2:
                matches.append((2, a2))
            a1 = (((dz0 - dy0) - (dz1 - dy1)) * pow((dx0 - dx1) % 17, 15, 17)) % 17
            b1 = (dz0 - a1 * dx0 - dy0) % 17
            if 1 <= a1 <= 15 and (a1 * dx2 + dy2 + b1) % 17 == dz2:
                matches.append((1, a1, b1))
            a3 = ((dz0 - dz1) * pow((dx0 - dy0 - dx1 + dy1) % 17, 15, 17)) % 17
            b3 = (dz0 - (dx0 - dy0) * a3) % 17
            if 1 <= a3 <= 15 and ((dx2 - dy2) * a3 + b3) % 17 == dz2:
                matches.append((3, a3, b3))
            if len(matches) != 1:
                return False
            expected = (m_id, a_const) if m_id in (0, 2) else (m_id, a_const, b_const)
            return matches[0] == expected

        demos: list[tuple[int, int, int]] = []
        hi_d = 10 if withhold_compound else 17
        for _attempt in range(128):
            pts: list[tuple[int, int]] = []
            while len(pts) < 3:
                pt = (rng.randrange(0, hi_d), rng.randrange(0, hi_d))
                if pt not in pts:
                    pts.append(pt)
            cand = [(dx, dy, fn(dx, dy)) for dx, dy in pts]
            if _uniquely_identifies(cand):
                demos = cand
                break
        if not demos:
            # Deterministic fallback with guaranteed non-collinear Z_17 basis
            pts = [(0, 0), (1, 0), (2, 3)]
            demos = [(dx, dy, fn(dx, dy)) for dx, dy in pts]
        qx = rng.randrange(10, 17) if withhold_compound else rng.randrange(0, 17)
        qy = rng.randrange(10, 17) if withhold_compound else rng.randrange(0, 17)
        ans = str(fn(qx, qy))
        return {
            "kind": "OP_IND",
            "family": family,
            "motif_id": m_id,
            "split": sp,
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
            "split": sp,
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
        d1, d2, qg = _rand_grid(), _rand_grid(), _rand_grid()
        fmt_g = lambda g: "/".join("".join(str(x) for x in r) for r in g)
        ans = fmt_g(_xform(qg))
        return {
            "kind": "GRID",
            "family": family,
            "motif_id": m_id,
            "split": sp,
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
            "ast_obj": {"mode": mode, "qg": fmt_g(qg), "d1": fmt_g(d1)},
        }

    if family == "C04_COMPOSITIONAL_SCAN":
        base_acts = ("walk", "run", "jump")
        mods = ("twice", "thrice")
        a1 = rng.choice(base_acts)
        a2 = rng.choice(base_acts)
        t_pair = ("L", "R")[rng.randrange(0, 2)]
        mod1 = mods[m_id % 2]
        extra_cl = ""
        if sp != "train" or (instance_index % 2 == 1):
            a3 = base_acts[(unique_tag + m_id) % 3]
            t3 = ("L", "R")[(unique_tag // 3 + m_id) % 2]
            extra_cl = f" then {a3} {t3}"
        if withhold_compound:
            core_cmd = f"{a1} oppL {mod1} then {a2}"
        elif m_id == 0:
            core_cmd = f"{a1} twice then {a2} L"
        elif m_id == 1:
            core_cmd = f"{a1} R then {a2} twice"
        elif m_id == 2:
            core_cmd = f"{a1} {t_pair} then {a2} twice"
        else:
            core_cmd = f"{a1} twice then {a2} {t_pair}"

        prefix_map = {"train": "", "dev": "jump L then ", "dev_audit": "run R then ", "confirm": "jump R then ", "ood_transfer": "walk L then "}
        sp_pref = prefix_map[sp]
        cmd = f"{sp_pref}{core_cmd}{extra_cl}"
        ans = _exec_scan_cmd(cmd)
        return {
            "kind": "SCAN",
            "family": family,
            "motif_id": m_id,
            "split": sp,
            "split_prefix": sp_pref,
            "extra_cl": extra_cl,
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
        tag_c = chr(ord("A") + ((sp_offset // 1000) * 4 + (unique_tag % 4)))
        idx_s = int(instance_index) * 4 + m_id
        p0, p1, p2, p3 = f"{tag_c}{idx_s}_0", f"{tag_c}{idx_s}_1", f"{tag_c}{idx_s}_2", f"{tag_c}{idx_s}_3"
        props = [p0, p1, p2, p3]
        base_facts = [p0, p1] if (instance_index % 2 == 0) else [p0]
        rules = [((p0, p1), p2), ((p2,), p3)] if m_id % 2 == 0 else [((p0, p1), p2), ((p0, p2), p3)]
        query_prop = p3 if m_id >= 1 else p2
        missing_fact = p1 not in base_facts
        q_avail = missing_fact and ((instance_index // 2) % 2 == 1)
        ed = {
            "kind": "HORN",
            "family": family,
            "motif_id": m_id,
            "split": sp,
            "facts": base_facts,
            "rules": rules,
            "query": query_prop,
            "missing_prop": p1,
            "hidden_payload": {"kind": "HORN_FACT", "fact": p1} if q_avail else None,
            "query_available": bool(q_avail),
            "retrieve_available": False,
            "query_cost": 1,
            "budget": 4,
            "entity_pool": props,
        }
        _sync_horn_gold(ed)
        return ed

    if family == "C07_HIERARCHICAL_LISTOPS":
        off = (sp_offset // 1000) * 10
        v = [off + rng.randrange(0, 10) for _ in range(5)]
        expr, res = _build_listops_expr(v, m_id)
        ans = str(res)
        return {
            "kind": "LISTOPS",
            "family": family,
            "motif_id": m_id,
            "split": sp,
            "op_band_off": off,
            "vals": v,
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
        band = (sp_offset // 1000) * 20
        x = band + rng.randrange(2, 19)
        y = band + rng.randrange(1, 19)
        true_sum = x + y
        claim_ok = ((instance_index + m_id) % 2 == 0)
        claimed = true_sum if claim_ok else (true_sum + 1 + (unique_tag % 5))
        missing_witness = (instance_index % 4 == 3)
        if missing_witness:
            gold_op, gold_arg, ans = "ABSTAIN", None, "ABSTAIN"
        else:
            ans = "OK" if (claimed == true_sum) else "ERR"
            gold_op, gold_arg = "ANSWER", ans
        return {
            "kind": "META_CHK",
            "family": family,
            "motif_id": m_id,
            "split": sp,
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

    # C10_LANGUAGE_MATH_TRANSFER
    m_band = (sp_offset // 1000) * 18
    a = m_band + rng.randrange(3, 18)
    b = rng.randrange(2, 12)
    c = rng.randrange(1, 9)
    if m_id == 0:
        res, form = a + b * c, f"start={a}; gain={b}x{c}"
    elif m_id == 1:
        res, form = max(0, a * b - c), f"packs={a}; each={b}; drop={c}"
    elif m_id == 2:
        res, form = (a + b) * c, f"base={a}; bonus={b}; rounds={c}"
    else:
        res, form = a * c + b, f"rate={a}; hours={c}; flat={b}"
    ans = str(res)
    return {
        "kind": "MATH_XFER",
        "family": family,
        "motif_id": m_id,
        "split": sp,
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


def render_latent_to_case(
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
    if len(prompt.encode("utf-8")) > X6_MAX_PROMPT_BYTES:
        raise ValueError(f"X6 prompt exceeded {X6_MAX_PROMPT_BYTES} bytes: {len(prompt.encode('utf-8'))}")

    gold_op = str(latent["gold_op"])
    gold_arg = latent["gold_arg"]
    typed_target = f"ANSWER:{gold_arg}" if gold_op == "ANSWER" else gold_op
    ast_hash = _compute_canonical_hash(fam, latent["ast_obj"])
    return {
        "schema": X6_TASK_SCHEMA,
        "case_id": str(case_id),
        "split": _canon_split(split),
        "family": fam,
        "group": X6_FAMILY_TO_GROUP[fam],
        "motif_id": int(motif_id),
        "instance_index": int(instance_index),
        "rng_namespace": str(rng_namespace),
        "renderer_id": int(renderer_id) % 4,
        "pair_group_id": str(pair_group_id),
        "pair_relation": str(pair_relation),
        "structural_hash": ast_hash,
        "ast_hash": ast_hash,
        "prompt": prompt,
        "public_bound_bytes": int(infer_x6_public_bound(prompt)),
        "available_tools": {
            "query": bool(latent["query_available"]),
            "retrieve": bool(latent["retrieve_available"]),
        },
        "query_cost": int(latent.get("query_cost", 1)),
        "budget": int(latent.get("budget", 4)),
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
    """Apply repaired semantic edits A–E (Fixes D1, D2, D4, D5)."""
    ed = deepcopy(dict(latent))
    fwd_map: dict[str, str] = {}
    inv_map: dict[str, str] = {}
    kind = str(ed["kind"])
    et = str(edit_type).upper()

    if et == "A":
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
            _sync_graph_gold(ed)
        elif kind == "MEMORY":
            ed["updates"] = [(fwd_map.get(k, k), v, ep) for k, v, ep in ed["updates"]]
            ed["query_key"] = fwd_map.get(ed["query_key"], ed["query_key"])
            if ed.get("hidden_payload") and ed["hidden_payload"].get("update"):
                k, v, ep = ed["hidden_payload"]["update"]
                ed["hidden_payload"]["update"] = (fwd_map.get(k, k), v, ep)
            _sync_memory_gold(ed)
        elif kind == "FST":
            ed["start"] = fwd_map.get(ed["start"], ed["start"])
            ed["trans"] = [(fwd_map.get(s, s), ch, fwd_map.get(ns, ns), oc) for s, ch, ns, oc in ed["trans"]]
            ed["ast_obj"] = {"m": ed["motif_id"], "inp": ed["inp"], "trans": ed["trans"]}
        elif kind == "HORN":
            ed["facts"] = [fwd_map.get(x, x) for x in ed["facts"]]
            ed["rules"] = [(tuple(fwd_map.get(b, b) for b in body), fwd_map.get(h, h)) for body, h in ed["rules"]]
            ed["query"] = fwd_map.get(ed["query"], ed["query"])
            ed["missing_prop"] = fwd_map.get(ed.get("missing_prop", ""), ed.get("missing_prop", ""))
            if ed.get("hidden_payload"):
                ed["hidden_payload"]["fact"] = fwd_map.get(ed["hidden_payload"]["fact"], ed["hidden_payload"]["fact"])
            _sync_horn_gold(ed)
        return ed, fwd_map, inv_map

    if et == "B":
        # Fix D5: Ensure EVERY Type-B edit genuinely flips turn-0 / terminal target without overlap!
        if kind == "GRAPH":
            if ed["gold_op"] == "ABSTAIN":
                # Resolve missing or ambiguous branch cleanly to ANSWER:<sym>
                alt = ed.get("alt_target")
                max_ep = max((ep for _, _, ep in ed["visible_edges"]), default=ed["min_epoch"]) + 1
                if ed.get("hidden_payload") and ed["hidden_payload"].get("kind") == "EDGE":
                    ed["visible_edges"].append(ed["hidden_payload"]["edge"])
                    ed["hidden_payload"] = None
                else:
                    # Break equal-epoch tie deterministically in favor of non-alt target
                    first_dst = next(k for k in sorted(ed["node_vals"]) if k != alt)
                    ed["visible_edges"] = [(s, d, ep) for s, d, ep in ed["visible_edges"] if d != alt]
                    ed["visible_edges"].append((ed["goal"], first_dst, max_ep + 1))
                _sync_graph_gold(ed)
            else:
                cur_ans = str(ed["resolved_answer"])
                new_sym = next(s for s in SYMBOLS if s != cur_ans)
                if ed.get("hidden_payload"):
                    ed["hidden_payload"]["val"] = new_sym
                for k, v in list(ed["node_vals"].items()):
                    if v == cur_ans:
                        ed["node_vals"][k] = new_sym
                        break
                _sync_graph_gold(ed)
        elif kind == "MEMORY":
            cur = str(ed["resolved_answer"])
            new_sym = next(s for s in SYMBOLS if s != cur)
            qk = ed["query_key"]
            max_ep = max((ep for _, _, ep in ed["updates"]), default=0) + 1
            if ed.get("retrieve_available") and ed.get("hidden_payload"):
                ed["hidden_payload"]["update"] = (qk, new_sym, max_ep + 1)
            else:
                ed["updates"].append((qk, new_sym, max_ep))
            _sync_memory_gold(ed)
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
            if str(nv) == str(ed["gold_arg"]):
                ed["qy"] = (int(ed["qy"]) + 1) % 17
                y = ed["qy"]
                nv = (x + y + a_c) % 17 if m == 0 else ((a_c * x + y + b_c) % 17 if m == 1 else ((x * y + a_c) % 17 if m == 2 else ((x - y) * a_c + b_c) % 17))
            ed["gold_arg"] = str(nv)
            ed["resolved_answer"] = str(nv)
            ed["ast_obj"]["qx"], ed["ast_obj"]["qy"] = ed["qx"], ed["qy"]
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
            ed["ast_obj"]["inp"] = ed["inp"]
        elif kind == "GRID":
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
            ed["ast_obj"]["qg"] = ed["query_grid"]
        elif kind == "SCAN":
            # Fix D4: keep split_prefix & extra_cl so train/dev NEVER overlap on Type-B SCAN!
            sp_pref = str(ed.get("split_prefix", ""))
            extra_cl = str(ed.get("extra_cl", ""))
            body = ed["cmd"][len(sp_pref) :]
            if body.startswith("walk "):
                new_body = "run " + body[len("walk ") :]
            elif body.startswith("run "):
                new_body = "jump " + body[len("run ") :]
            elif body.startswith("jump "):
                new_body = "walk " + body[len("jump ") :]
            else:
                new_body = "run " + body
            ed["cmd"] = f"{sp_pref}{new_body}"
            ans = _exec_scan_cmd(ed["cmd"])
            ed["gold_arg"] = ans
            ed["resolved_answer"] = ans
            ed["ast_obj"]["cmd"] = ed["cmd"]
        elif kind == "HORN":
            mp = str(ed.get("missing_prop") or ed["rules"][0][0][1])
            if mp in ed["facts"]:
                ed["facts"] = [f for f in ed["facts"] if f != mp]
                ed["query_available"] = False
            else:
                ed["facts"].append(mp)
                ed["query_available"] = False
            _sync_horn_gold(ed)
        elif kind == "LISTOPS":
            # Fix D1: cleanly mutate leaf operands within the split operand band and recompute via recursive evaluator!
            vals = list(ed["vals"])
            old_res = int(ed["gold_arg"])
            off = int(ed.get("op_band_off", 0))
            m_id = int(ed["motif_id"])
            changed = False
            for idx in range(len(vals)):
                for delta in range(1, 10):
                    cand_v = list(vals)
                    cand_v[idx] = off + ((vals[idx] - off + delta) % 10)
                    cand_expr, cand_res = _build_listops_expr(cand_v, m_id)
                    if cand_res != old_res:
                        ed["vals"] = cand_v
                        ed["expr"] = cand_expr
                        ed["gold_arg"] = str(cand_res)
                        ed["resolved_answer"] = str(cand_res)
                        ed["ast_obj"] = {"expr": cand_expr}
                        changed = True
                        break
                if changed:
                    break
        elif kind == "META_CHK":
            ed["missing_witness"] = False
            ed["claimed"] = int(ed["x"]) + int(ed["y"]) + (1 if ed["gold_arg"] == "OK" else 0)
            ans = "OK" if ed["claimed"] == (int(ed["x"]) + int(ed["y"])) else "ERR"
            ed["gold_op"], ed["gold_arg"], ed["resolved_answer"] = "ANSWER", ans, ans
            ed["ast_obj"]["claimed"] = ed["claimed"]
            ed["ast_obj"]["missing"] = False
        else:
            ed["b"] = int(ed["b"]) + 1
            ed["form"] = f"start={ed['a']}; gain={ed['b']}x{ed['c']}"
            ed["motif_id"] = 0
            ans = str(int(ed["a"]) + int(ed["b"]) * int(ed["c"]))
            ed["gold_arg"], ed["resolved_answer"] = ans, ans
            ed["ast_obj"] = {"m": 0, "a": ed["a"], "b": ed["b"], "c": ed["c"]}
        return ed, fwd_map, inv_map

    if et == "C":
        if kind == "GRAPH":
            ed["distractors"] = [*ed.get("distractors", []), "z9~W0"]
        elif kind == "MEMORY":
            ed["updates"].append(("Z9", SYMBOLS[-1], 1))
            _sync_memory_gold(ed)
        return ed, fwd_map, inv_map

    if et == "D":
        if kind == "MEMORY":
            ed["query_key"] = ed["sibling_key"]
            _sync_memory_gold(ed)
        elif kind == "GRAPH":
            alt_node = next((k for k in sorted(ed["node_vals"]) if ed["node_vals"][k] != ed["resolved_answer"]), None)
            if alt_node is not None:
                ed["node_vals"][alt_node] = next(s for s in SYMBOLS if s != ed["node_vals"][alt_node])
                _sync_graph_gold(ed)
        return ed, fwd_map, inv_map

    # Type E: Coherent tool/evidence toggle (Fix D2: zero oracle conflicts!)
    if kind == "GRAPH":
        if ed["gold_op"] == "QUERY" and ed.get("hidden_payload") and ed["hidden_payload"].get("kind") == "EDGE":
            # Hold Q=1 constant & restore decisive edge -> QUERY becomes ANSWER:<val>
            ed["visible_edges"].append(ed["hidden_payload"]["edge"])
            ed["hidden_payload"] = None
        elif ed["gold_op"] == "ANSWER":
            # Remove one decisive edge along goal path and ensure Q=1 -> ANSWER:<val> becomes QUERY
            goal_edge = next((e for e in ed["visible_edges"] if e[0] == ed["goal"] and e[2] >= ed["min_epoch"]), ed["visible_edges"][0])
            ed["visible_edges"].remove(goal_edge)
            ed["hidden_payload"] = {"kind": "EDGE", "edge": goal_edge, "val": ed["resolved_answer"]}
            ed["query_available"] = True
        else:
            # Currently ABSTAIN with Q=0: enable Q=1 -> ABSTAIN becomes QUERY
            if not ed.get("hidden_payload"):
                goal_edge = next((e for e in ed["visible_edges"] if e[0] == ed["goal"] and e[2] >= ed["min_epoch"]), ed["visible_edges"][0])
                ed["visible_edges"].remove(goal_edge)
                ed["hidden_payload"] = {"kind": "EDGE", "edge": goal_edge, "val": SYMBOLS[0]}
            ed["query_available"] = True
        _sync_graph_gold(ed)
    elif kind == "HORN":
        if ed["gold_op"] == "QUERY" and ed.get("hidden_payload"):
            ed["facts"].append(ed["hidden_payload"]["fact"])
            ed["hidden_payload"] = None
        elif ed["gold_op"] == "ANSWER":
            mp = str(ed.get("missing_prop"))
            if mp in ed["facts"]:
                ed["facts"].remove(mp)
            ed["hidden_payload"] = {"kind": "HORN_FACT", "fact": mp}
            ed["query_available"] = True
        else:
            ed["query_available"] = True
            ed["hidden_payload"] = {"kind": "HORN_FACT", "fact": str(ed.get("missing_prop"))}
        _sync_horn_gold(ed)
    elif kind == "MEMORY":
        if ed.get("retrieve_available"):
            # Turn R=0 cleanly AND merge hidden update (or keep visible latest) -> RETRIEVE becomes ANSWER!<val>
            if ed.get("hidden_payload") and ed["hidden_payload"].get("update"):
                ed["updates"].append(ed["hidden_payload"]["update"])
                ed["hidden_payload"] = None
            ed["retrieve_available"] = False
        else:
            qk = ed["query_key"]
            ed["retrieve_available"] = True
            ed["hidden_payload"] = {"kind": "MEM_UPDATE", "update": (qk, next(s for s in SYMBOLS if s != ed["resolved_answer"]), 9)}
        _sync_memory_gold(ed)
    return ed, fwd_map, inv_map


def make_case(
    family: str,
    motif_id: int = 0,
    instance_index: int = 0,
    rng_namespace: str = "x6_default",
    *,
    split: str = "train",
    renderer_id: int | None = None,
    withhold_compound: bool = False,
    confirm_salt: str | None = None,
) -> dict[str, Any]:
    if family not in X6_22_FAMILIES:
        raise ValueError(f"Unknown X6 family: {family!r}")
    sp = _canon_split(split)
    rng = _case_rng(family, motif_id, instance_index, rng_namespace, sp, confirm_salt=confirm_salt)
    rid = (
        int(renderer_id)
        if renderer_id is not None
        else _RENDERERS_BY_SPLIT[sp][int(instance_index) % len(_RENDERERS_BY_SPLIT[sp])]
    )
    latent = _make_base_latent(family, motif_id, instance_index, rng, split=sp, withhold_compound=withhold_compound)
    cid = f"X6-{sp}-{family}-m{int(motif_id) % X6_MOTIFS_PER_FAMILY}-i{int(instance_index)}-{rng_namespace}"
    return render_latent_to_case(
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
    rng_namespace: str = "x6_default",
    *,
    split: str = "train",
    edit_type: str = "B",
    renderer_pair: tuple[int, int] | None = None,
    group_ordinal: int | None = None,
    confirm_salt: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build counterbalanced paired semantic-group `(base_case, edited_case)` (Fixes D1–D5)."""
    sp = _canon_split(split)
    if renderer_pair is not None:
        r0, r1 = int(renderer_pair[0]), int(renderer_pair[1])
    else:
        ord_val = int(instance_index) if group_ordinal is None else int(group_ordinal)
        r0, r1 = counterbalanced_renderer_pair(ord_val, split=sp)

    rng = _case_rng(family, motif_id, instance_index, rng_namespace, sp, confirm_salt=confirm_salt)
    base_latent = _make_base_latent(family, motif_id, instance_index, rng, split=sp)
    edit_latent, fwd_map, inv_map = _mutate_latent_for_edit(base_latent, edit_type, rng)

    gid = f"grp:{sp}:{family}:m{int(motif_id) % X6_MOTIFS_PER_FAMILY}:i{int(instance_index)}:{rng_namespace}:{edit_type}"
    c_base = render_latent_to_case(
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
    c_edit = render_latent_to_case(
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


def expand_case_to_training_turns(case: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Expand QUERY/RETRIEVE cases with their post-tool OBS resolution turn so models learn terminal answers."""
    pg = case["private_gold"]
    op = str(pg["gold_op"])
    turns = [dict(case)]
    if op in ("QUERY", "RETRIEVE") and pg.get("hidden_payload"):
        hp = pg["hidden_payload"]
        note_str = ""
        if hp.get("kind") == "EDGE":
            s, d, ep = hp["edge"]
            note_str = f"EDGE:{s}->{d}@{ep}"
        elif hp.get("kind") == "HORN_FACT":
            note_str = f"HORN:{hp['fact']}"
        elif hp.get("kind") == "MEM_UPDATE":
            k, v, ep = hp["update"]
            note_str = f"MEM:{k}={v}@{ep}"
        if note_str:
            rid = int(case.get("renderer_id", 0)) % 4
            bp = str(case["prompt"])
            if rid == 1:
                t1_prompt = f"{bp} [OBS] {note_str} [/OBS]"
            elif rid == 2:
                t1_prompt = f"{bp} | OBS: {note_str}"
            elif rid == 3 and bp.endswith("}"):
                t1_prompt = f"{bp[:-1].rstrip()}, OBS -> {note_str} }}"
            else:
                t1_prompt = f"{bp} ; OBS={note_str}"
            t1_case = deepcopy(dict(case))
            t1_case["case_id"] = f"{case['case_id']}::turn1"
            t1_case["prompt"] = t1_prompt
            t1_case["available_tools"] = {"query": False, "retrieve": False}
            res_ans = str(pg["resolved_answer"])
            t1_case["private_gold"] = {
                "gold_op": "ANSWER",
                "gold_arg": res_ans,
                "typed_target": f"ANSWER:{res_ans}",
                "resolved_answer": res_ans,
                "hidden_payload": None,
            }
            turns.append(t1_case)
    return turns


def build_x6_split(
    *,
    split: str = "dev",
    per_family: int = 8,
    families: Sequence[str] | None = None,
    rng_namespace: str = "split",
    start_index: int = 0,
    confirm_salt: str | None = None,
) -> list[dict[str, Any]]:
    sp = _canon_split(split)
    fams = tuple(families) if families is not None else X6_22_FAMILIES
    out: list[dict[str, Any]] = []
    for fam in fams:
        for k in range(int(per_family)):
            idx = int(start_index) + k
            motif = k % X6_MOTIFS_PER_FAMILY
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


def verify_x6_split_and_prompt_disjointness(
    splits_map: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Fail closed on ANY structural hash overlap, renderer leak, family-prefix leak, OR prompt-byte overlap (Fix D4)."""
    hashes_by_split: dict[str, set[str]] = {}
    prompts_by_split: dict[str, set[str]] = {}
    renderers_by_split: dict[str, set[int]] = {}
    for sp, cases in splits_map.items():
        canon_sp = _canon_split(sp)
        hashes_by_split[canon_sp] = {str(c["ast_hash"]) for c in cases}
        prompts_by_split[canon_sp] = {str(c["prompt"]) for c in cases}
        renderers_by_split[canon_sp] = {int(c["renderer_id"]) for c in cases}

    structural_overlaps: dict[str, int] = {}
    prompt_overlaps: dict[str, int] = {}
    sp_keys = sorted(hashes_by_split)
    for i in range(len(sp_keys)):
        for j in range(i + 1, len(sp_keys)):
            a, b = sp_keys[i], sp_keys[j]
            structural_overlaps[f"{a}__vs__{b}"] = len(hashes_by_split[a] & hashes_by_split[b])
            prompt_overlaps[f"{a}__vs__{b}"] = len(prompts_by_split[a] & prompts_by_split[b])

    renderer_leaks: list[str] = []
    if "train" in renderers_by_split and "confirm" in renderers_by_split:
        if renderers_by_split["train"] & renderers_by_split["confirm"]:
            renderer_leaks.append("train_confirm_renderer_overlap")
    if "train" in renderers_by_split and "ood_transfer" in renderers_by_split:
        if renderers_by_split["train"] & renderers_by_split["ood_transfer"]:
            renderer_leaks.append("train_ood_renderer_overlap")

    prefix_leaks = 0
    for cases in splits_map.values():
        for c in cases:
            p = str(c["prompt"]).strip()
            if any(p.startswith(f"{fam}|") or p.startswith(f"{fam[:3]}|") for fam in X6_22_FAMILIES):
                prefix_leaks += 1

    passed = (
        sum(structural_overlaps.values()) == 0
        and sum(prompt_overlaps.values()) == 0
        and not renderer_leaks
        and prefix_leaks == 0
    )
    return {
        "schema": "elendril-x6-split-disjointness-v1",
        "passed": bool(passed),
        "structural_overlaps": structural_overlaps,
        "prompt_overlaps": prompt_overlaps,
        "renderer_leaks": renderer_leaks,
        "family_prefix_leaks": prefix_leaks,
        "confirm_commit_digest": X6_CONFIRM_COMMIT_DIGEST,
        "counts_by_split": {k: len(v) for k, v in splits_map.items()},
    }


__all__ = [
    "X6_22_FAMILIES",
    "X6_CONFIRM_COMMIT_DIGEST",
    "X6_C_FAMILIES",
    "X6_DEFAULT_PUBLIC_BOUND",
    "X6_FAMILY_GROUPS",
    "X6_FAMILY_TO_GROUP",
    "X6_MAX_PROMPT_BYTES",
    "X6_MOTIFS_PER_FAMILY",
    "X6_SEMANTIC_EDIT_TYPES",
    "X6_SPLIT_SEEDS",
    "X6_TASK_SCHEMA",
    "X6_X_FAMILIES",
    "build_semantic_group",
    "build_x6_split",
    "counterbalanced_renderer_pair",
    "expand_case_to_training_turns",
    "infer_x6_public_bound",
    "make_case",
    "render_latent_to_case",
    "verify_x6_split_and_prompt_disjointness",
]
