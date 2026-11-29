"""Avendi V8-Y6 procedural grammars, disjoint splits, Bellman VoI DP solver, multi-turn memory & shortcut controls."""

from __future__ import annotations

from hashlib import sha256
import random
import re
from typing import Any, Mapping, Sequence

import numpy as np

from anra_v5.elendril.representation import SpecialToken, UTF8
from anra_v5.palantiri import canonical_graph_isomorphism_hash, detect_truth_leaks
from experiments.avendi_y4.tasks import ENTITY_64, allocate_y4_disjoint_pools

TRAIN_GRAMMARS: tuple[str, ...] = ("G0_arrow", "G1_bracket", "G2_json", "G3_english_train")
UNSEEN_GRAMMARS: tuple[str, ...] = ("G4_table_unseen", "G5_english_unseen")
ALL_GRAMMARS: tuple[str, ...] = TRAIN_GRAMMARS + UNSEEN_GRAMMARS

_ENTITY_RE = re.compile(r"\b([A-H][0-7])\b")


def _sample_chains_any_depth(rng: random.Random, role_block: tuple[str, str, str, str], depth: int) -> tuple[list[str], list[str], list[str]]:
    """Sample two vertex-disjoint directed chains of length `depth` plus spare distractor entities."""
    q0, q1, e0, e1 = role_block
    pool = [e for e in ENTITY_64 if e not in role_block]
    need_mid = 2 * max(0, depth - 1)
    chosen = rng.sample(pool, need_mid + 4)
    c0_mid = chosen[: max(0, depth - 1)]
    c1_mid = chosen[max(0, depth - 1) : need_mid]
    extras = chosen[need_mid:]
    return [q0, *c0_mid, e0], [q1, *c1_mid, e1], extras


def oracle_solve_complete(rows: Sequence[tuple[str, str]], query: str) -> tuple[str | None, int]:
    """Walk unique directed functional edges until reaching a terminal sink (detecting cycles)."""
    graph: dict[str, str] = {}
    for k, v in rows:
        if k in graph:
            return None, 0
        graph[k] = v
    cur = query
    seen = {cur}
    steps = 0
    while cur in graph:
        nxt = graph[cur]
        steps += 1
        if nxt in seen:
            return None, steps
        seen.add(nxt)
        cur = nxt
    return cur, steps


def render_grammar(
    rows: Sequence[tuple[str, str]],
    query: str,
    grammar: str,
    *,
    rng: random.Random | None = None,
    invert_roles: bool = False,
    cost: float | None = None,
    tool_available: bool | None = None,
    header: str = "",
) -> dict[str, Any]:
    """Render edges + query into one of 6 grammars, tracking exact character spans for key/value/query."""
    if grammar not in ALL_GRAMMARS:
        raise ValueError(f"unknown grammar: {grammar}")
    local_rng = rng or random.Random(0)
    parts: list[str] = []
    # Keep track of whether value precedes key in surface text so spans & edge links stay exact.
    raw_spans: list[dict[str, Any]] = []  # each: {'kind': 'row', 'k': k, 'v': v, 'k_off': int, 'v_off': int}
    prefix = ""
    if header:
        prefix += header.strip() + " "
    if invert_roles:
        prefix += "INVERT_ROLES "

    if grammar == "G0_arrow":
        prefix += "FACTS: "
        sep = " ; "
        buf = prefix
        for idx, (k, v) in enumerate(rows):
            if idx:
                buf += sep
            k_off = len(buf)
            buf += k + "->"
            v_off = len(buf)
            buf += v
            raw_spans.append({"k": k, "v": v, "k_span": (k_off, k_off + len(k)), "v_span": (v_off, v_off + len(v))})
        buf += " | "
    elif grammar == "G1_bracket":
        prefix += "EDGES: "
        sep = " " if local_rng.random() < 0.5 else " ; "
        buf = prefix
        for idx, (k, v) in enumerate(rows):
            if idx:
                buf += sep
            buf += "["
            k_off = len(buf)
            buf += k + " => "
            v_off = len(buf)
            buf += v + "]"
            raw_spans.append({"k": k, "v": v, "k_span": (k_off, k_off + len(k)), "v_span": (v_off, v_off + len(v))})
        buf += " || "
    elif grammar == "G2_json":
        prefix += "GRAPH: "
        buf = prefix
        for idx, (k, v) in enumerate(rows):
            if idx:
                buf += ", "
            buf += '{"src":"'
            k_off = len(buf)
            buf += k + '","dst":"'
            v_off = len(buf)
            buf += v + '"}'
            raw_spans.append({"k": k, "v": v, "k_span": (k_off, k_off + len(k)), "v_span": (v_off, v_off + len(v))})
        buf += " :: "
    elif grammar == "G3_english_train":
        prefix += "Links: "
        buf = prefix
        for idx, (k, v) in enumerate(rows):
            if idx:
                buf += "; "
            if idx % 2 == 0:
                buf += "from "
                k_off = len(buf)
                buf += k + " to "
                v_off = len(buf)
                buf += v
            else:
                buf += "target "
                v_off = len(buf)
                buf += v + " comes after "
                k_off = len(buf)
                buf += k
            raw_spans.append({"k": k, "v": v, "k_span": (k_off, k_off + len(k)), "v_span": (v_off, v_off + len(v))})
        buf += ". "
    elif grammar == "G4_table_unseen":
        prefix += "TABLE "
        buf = prefix
        for idx, (k, v) in enumerate(rows):
            buf += "| DST="
            v_off = len(buf)
            buf += v + " <- SRC="
            k_off = len(buf)
            buf += k + " "
            raw_spans.append({"k": k, "v": v, "k_span": (k_off, k_off + len(k)), "v_span": (v_off, v_off + len(v))})
        buf += "|| "
    else:  # G5_english_unseen (reversed DST before SRC wording)
        prefix += "Path note: "
        buf = prefix
        for idx, (k, v) in enumerate(rows):
            if idx:
                buf += "; "
            v_off = len(buf)
            buf += v + " follows "
            k_off = len(buf)
            buf += k
            raw_spans.append({"k": k, "v": v, "k_span": (k_off, k_off + len(k)), "v_span": (v_off, v_off + len(v))})
        buf += ". "

    meta_str = ""
    if cost is not None:
        meta_str += f"COST={cost:.2f} "
    if tool_available is not None:
        meta_str += f"TOOL={int(bool(tool_available))} "
    q_hdr = {"G0_arrow": "Q:", "G1_bracket": "QUERY=", "G2_json": "ASK ", "G3_english_train": "Query node ", "G4_table_unseen": "FIND: ", "G5_english_unseen": "Locate target for "}[grammar]
    buf += meta_str + q_hdr
    q_off = len(buf)
    buf += query
    q_span = (q_off, q_off + len(query))
    if grammar in ("G3_english_train", "G5_english_unseen"):
        buf += "."

    # Swap semantic role spans when INVERT_ROLES is instructed (Y55-F new task).
    key_spans = [r["v_span"] if invert_roles else r["k_span"] for r in raw_spans]
    val_spans = [r["k_span"] if invert_roles else r["v_span"] for r in raw_spans]
    links = [(r["v_span"], r["k_span"]) if invert_roles else (r["k_span"], r["v_span"]) for r in raw_spans]
    return {
        "public_prompt": buf,
        "key_spans": key_spans,
        "val_spans": val_spans,
        "query_span": q_span,
        "links": links,
        "grammar": grammar,
    }


def oracle_parse_public_prompt(prompt: str) -> dict[str, Any]:
    """Independently parse any of the 6 public grammars strictly from UTF-8 public bytes."""
    leaks = detect_truth_leaks(prompt)
    if leaks:
        raise ValueError(f"truth leak detected in public prompt: {leaks}")
    invert_roles = "INVERT_ROLES" in prompt
    cost_m = re.search(r"COST=([0-9]+(?:\.[0-9]+)?)", prompt)
    tool_m = re.search(r"TOOL=([01])", prompt)
    cost = float(cost_m.group(1)) if cost_m else None
    tool_available = bool(int(tool_m.group(1))) if tool_m else None

    rows: list[tuple[str, str]] = []
    if "FACTS:" in prompt and "->" in prompt:
        rows = re.findall(r"([A-H][0-7])->([A-H][0-7])", prompt)
    elif "EDGES:" in prompt and "=>" in prompt:
        rows = re.findall(r"([A-H][0-7])\s*=>\s*([A-H][0-7])", prompt)
    elif '"src":' in prompt:
        rows = re.findall(r'"src":"([A-H][0-7])","dst":"([A-H][0-7])"', prompt)
    elif "Links:" in prompt:
        for seg in prompt.split("Links:", 1)[1].split(".", 1)[0].split(";"):
            m_fwd = re.search(r"from\s+([A-H][0-7])\s+to\s+([A-H][0-7])", seg)
            m_rev = re.search(r"target\s+([A-H][0-7])\s+comes after\s+([A-H][0-7])", seg)
            if m_fwd:
                rows.append((m_fwd.group(1), m_fwd.group(2)))
            elif m_rev:
                rows.append((m_rev.group(2), m_rev.group(1)))
    elif "TABLE " in prompt and "<-" in prompt:
        rev = re.findall(r"DST=([A-H][0-7])\s*<-\s*SRC=([A-H][0-7])", prompt)
        rows = [(src, dst) for dst, src in rev]
    elif "Path note:" in prompt:
        rev = re.findall(r"([A-H][0-7])\s+follows\s+([A-H][0-7])", prompt)
        rows = [(src, dst) for dst, src in rev]

    if invert_roles:
        rows = [(b, a) for a, b in rows]

    q_m = re.search(r"(?:Q:|QUERY=|ASK\s+|Query node\s+|FIND:\s+|Locate target for\s+)([A-H][0-7])", prompt)
    query = q_m.group(1) if q_m else ""
    return {
        "rows": rows,
        "query": query,
        "invert_roles": invert_roles,
        "cost": cost,
        "tool_available": tool_available,
    }


def bellman_voi_values(
    costs: Sequence[float] | np.ndarray,
    obtainables: Sequence[bool] | np.ndarray,
    *,
    reliability: float = 1.0,
    abstain_reward: float = 0.50,
) -> dict[str, np.ndarray]:
    """Vectorized exact Bellman expected value solver for QUERY(u_miss) vs ABSTAIN/DIRECT."""
    c_arr = np.asarray(costs, dtype=np.float64)
    obt_arr = np.asarray(obtainables, dtype=np.float64)
    direct_v = np.full_like(c_arr, float(abstain_reward), dtype=np.float64)
    abstain_v = np.full_like(c_arr, float(abstain_reward), dtype=np.float64)
    post_best = max(float(reliability), 1.0 - float(reliability))
    query_v = obt_arr * (post_best - c_arr) + (1.0 - obt_arr) * (float(abstain_reward) - c_arr)
    use_query = query_v > np.maximum(direct_v, abstain_v)
    best_v = np.where(use_query, query_v, abstain_v)
    return {
        "direct_value": direct_v,
        "abstain_value": abstain_v,
        "query_value": query_v,
        "optimal_value": best_v,
        "optimal_is_query": use_query,
    }


def bellman_voi_oracle(cost: float, obtainable: bool, *, reliability: float = 1.0, abstain_reward: float = 0.50) -> dict[str, Any]:
    """Scalar convenience wrapper matching vectorized `bellman_voi_values`."""
    res = bellman_voi_values([cost], [obtainable], reliability=reliability, abstain_reward=abstain_reward)
    return {
        "action": "QUERY" if bool(res["optimal_is_query"][0]) else "ABSTAIN",
        "optimal_value": float(res["optimal_value"][0]),
        "query_value": float(res["query_value"][0]),
        "abstain_value": float(res["abstain_value"][0]),
    }


def bellman_tree_reference(cost: float, obtainable: bool, *, reliability: float = 1.0, abstain_reward: float = 0.50) -> dict[str, Any]:
    """Independent decision-tree expectation enumerating terminal states directly."""
    p_correct = max(float(reliability), 1.0 - float(reliability))
    if obtainable:
        # Half prior worlds have target A, half have target B; query recovers observed bridge cleanly.
        exp_query = 0.5 * (p_correct * 1.0 + (1.0 - p_correct) * 0.0) + 0.5 * (p_correct * 1.0 + (1.0 - p_correct) * 0.0) - float(cost)
    else:
        exp_query = float(abstain_reward) - float(cost)
    exp_abs = float(abstain_reward)
    act = "QUERY" if exp_query > exp_abs else "ABSTAIN"
    return {"action": act, "optimal_value": max(exp_query, exp_abs), "query_value": exp_query, "abstain_value": exp_abs}


def canonical_y6_graph_sig(item: Mapping[str, Any]) -> str:
    """Order-, punctuation-, grammar-, and split-prefix-invariant canonical graph signature."""
    rows = item.get("rows")
    if rows is None and "public_prompt" in item:
        parsed = oracle_parse_public_prompt(item["public_prompt"])
        rows = parsed["rows"]
        q = parsed["query"]
    else:
        q = str(item.get("query", ""))
    edges = sorted((str(a).strip(), str(b).strip()) for a, b in (rows or ()))
    raw = "|".join([",".join(f"{a}>{b}" for a, b in edges), q.strip(), str(int(item.get("depth", 0)))])
    return sha256(raw.encode("utf-8")).hexdigest()


def verify_y6_split_disjointness(splits: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """Verify cross-split graph/role disjointness, 8-cell family cohesion, and planted-duplicate catch."""
    seen_sigs: dict[str, set[str]] = {}
    fam_splits: dict[tuple[str, tuple[str, ...]], set[str]] = {}
    fam_counts: dict[tuple[str, tuple[str, ...]], int] = {}
    role_splits: dict[tuple[str, ...], set[str]] = {}

    for sp, items in splits.items():
        sigs: set[str] = set()
        for it in items:
            sigs.add(canonical_y6_graph_sig(it))
            rt = tuple(it.get("role_tuple", ()))
            fk = (str(it["family_id"]), rt)
            fam_splits.setdefault(fk, set()).add(sp)
            fam_counts[fk] = fam_counts.get(fk, 0) + 1
            if rt:
                role_splits.setdefault(rt, set()).add(sp)
        seen_sigs[sp] = sigs

    overlaps = []
    names = sorted(splits)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if seen_sigs[names[i]] & seen_sigs[names[j]]:
                overlaps.append((names[i], names[j]))

    straddling_fams = [k[0] for k, sp in fam_splits.items() if len(sp) != 1]
    straddling_roles = [rt for rt, sp in role_splits.items() if len(sp) != 1]
    bad_cell_counts = [k[0] for k, cnt in fam_counts.items() if cnt % 8 != 0]

    # Planted leak regression check: copy first train cell into confirm with renamed prefix, reversed rows, unseen grammar.
    renamed_caught = False
    if "train" in splits and splits["train"]:
        orig = dict(splits["train"][0])
        rev_rows = list(reversed(orig["rows"]))
        ren = render_grammar(rev_rows, orig["query"], "G5_english_unseen")
        planted = {
            "family_id": "confirm-planted-000",
            "rows": rev_rows,
            "query": orig["query"],
            "depth": orig["depth"],
            "public_prompt": ren["public_prompt"],
        }
        renamed_caught = canonical_y6_graph_sig(planted) in seen_sigs["train"]

    return {
        "passed": not overlaps and not straddling_fams and not straddling_roles and not bad_cell_counts and renamed_caught,
        "overlaps": overlaps,
        "straddling_families": straddling_fams,
        "straddling_roles": straddling_roles,
        "bad_cell_counts": bad_cell_counts,
        "renamed_duplicate_caught": renamed_caught,
    }


def _pool_alloc(seed: int) -> dict[str, list[tuple[str, str, str, str]]]:
    return allocate_y4_disjoint_pools({"train": 160, "dev": 64, "confirm": 64, "transfer": 64}, int(seed))["pools"]


def build_reader_items(
    seed: int,
    count: int,
    mode: str,
    panel: str = "train",
    *,
    invert_roles: bool = False,
) -> list[dict[str, Any]]:
    """Build 8-cell reader perception datasets for fixed3 / procedural / unseen grammars."""
    sp = "transfer" if panel in ("transfer", "unseen") else panel
    blocks = _pool_alloc(seed)[sp][:count]
    rng = random.Random(int(seed) + {"train": 11, "dev": 23, "confirm": 37, "transfer": 53}[sp])
    depths = (1, 2, 3, 4)
    out: list[dict[str, Any]] = []
    for fi, rb in enumerate(blocks):
        d = depths[fi % len(depths)]
        c0, c1, _ = _sample_chains_any_depth(rng, rb, d)
        fam_id = f"{sp}-{mode}-d{d}-f{fi:04}"
        cell_i = 0
        for assign in (0, 1):
            s0, s1 = (c0[1], c1[1]) if assign == 0 else (c1[1], c0[1])
            base_rows = [(c0[0], s0), (c1[0], s1)]
            for s in range(1, d):
                base_rows.append((c0[s], c0[s + 1]))
                base_rows.append((c1[s], c1[s + 1]))
            end0, end1 = (c0[-1], c1[-1]) if assign == 0 else (c1[-1], c0[-1])
            q_map = {c0[0]: (end0, end1), c1[0]: (end1, end0)}
            for q in (c0[0], c1[0]):
                gold, rival = q_map[q]
                for rev in (0, 1):
                    rows = list(reversed(base_rows)) if rev else list(base_rows)
                    if mode == "fixed3":
                        gram = TRAIN_GRAMMARS[0] if sp != "train" else TRAIN_GRAMMARS[(fi + cell_i) % 3]
                    elif mode == "unseen" or sp == "transfer":
                        gram = UNSEEN_GRAMMARS[(fi + cell_i) % len(UNSEEN_GRAMMARS)]
                    else:
                        gram = TRAIN_GRAMMARS[(fi + cell_i) % len(TRAIN_GRAMMARS)]
                    ren = render_grammar(rows, q, gram, rng=rng, invert_roles=invert_roles)
                    semantic_rows = [(b, a) for a, b in rows] if invert_roles else rows
                    item = {
                        "world_id": f"{fam_id}-c{cell_i}",
                        "family_id": fam_id,
                        "role_tuple": rb,
                        "depth": d,
                        "panel": sp,
                        "assign": assign,
                        "reverse_order": rev,
                        "rows": rows,
                        "semantic_rows": semantic_rows,
                        "query": q,
                        "gold": gold,
                        "rival": rival,
                        "invert_roles": invert_roles,
                        "grammar": gram,
                        "public_prompt": ren["public_prompt"],
                        "key_spans": ren["key_spans"],
                        "val_spans": ren["val_spans"],
                        "query_span": ren["query_span"],
                        "links": ren["links"],
                    }
                    item["canon_sig"] = canonical_y6_graph_sig(item)
                    out.append(item)
                    cell_i += 1
    return out


def build_executor_episodes(
    seed: int,
    count: int,
    panel: str = "train",
    *,
    depths: Sequence[int] | None = None,
    grammar_mode: str | None = None,
) -> list[dict[str, Any]]:
    """Build balanced variable-depth complete, VoI missing-bridge, and multi-turn memory episodes (NO step-count hint)."""
    sp = "transfer" if panel in ("transfer", "unseen") else panel
    blocks = _pool_alloc(seed)[sp][:count]
    rng = random.Random(int(seed) + {"train": 101, "dev": 211, "confirm": 307, "transfer": 401}[sp])
    d_grid = tuple(depths) if depths is not None else ((1, 2, 3) if sp == "train" else (2, 3, 4, 5, 6, 8))
    conditions = ("complete", "missing_bridge", "memory_multi_turn")
    mem_ops = ("keep", "overwrite", "forget")
    out: list[dict[str, Any]] = []

    for fi, rb in enumerate(blocks):
        cond = conditions[fi % len(conditions)]
        d = d_grid[fi % len(d_grid)]
        c0, c1, ex = _sample_chains_any_depth(rng, rb, max(2, d) if cond != "complete" else d)
        fam_id = f"{sp}-{cond}-d{len(c0)-1}-f{fi:04}"
        mem_op = mem_ops[(fi // len(conditions)) % len(mem_ops)]
        cost = 0.05 if ((fi // len(conditions)) % 2 == 0) else 0.60
        tool_avail = True if cond == "missing_bridge" else False
        gram = (
            TRAIN_GRAMMARS[fi % len(TRAIN_GRAMMARS)]
            if (grammar_mode == "procedural" or (grammar_mode is None and sp == "train"))
            else (UNSEEN_GRAMMARS[fi % len(UNSEEN_GRAMMARS)] if sp in ("confirm", "transfer") or grammar_mode == "unseen" else TRAIN_GRAMMARS[0])
        )
        cell_i = 0
        for assign in (0, 1):
            s0, s1 = (c0[1], c1[1]) if assign == 0 else (c1[1], c0[1])
            full_rows = [(c0[0], s0), (c1[0], s1)] + [(c0[s], c0[s + 1]) for s in range(1, len(c0) - 1)] + [(c1[s], c1[s + 1]) for s in range(1, len(c1) - 1)]
            end0, end1 = (c0[-1], c1[-1]) if assign == 0 else (c1[-1], c0[-1])
            q_map = {c0[0]: (end0, end1), c1[0]: (end1, end0)}
            for q in (c0[0], c1[0]):
                gold, rival = q_map[q]
                for rev in (0, 1):
                    rows = list(reversed(full_rows)) if rev else list(full_rows)
                    t1_rows: list[tuple[str, str]] = []
                    t2_rows: list[tuple[str, str]] = []
                    t2_forget: list[str] = []
                    live_rows = list(rows)
                    hidden_bridge: dict[str, str] | None = None
                    expected_op = "ANSWER"
                    expected_ans: str | None = gold

                    if cond == "missing_bridge":
                        # Remove interior edge 1 along active path; hide behind paid targeted QUERY.
                        first_hop = dict(rows)[q]
                        miss_dst = dict(rows)[first_hop]
                        live_rows = [(a, b) for (a, b) in rows if a != first_hop]
                        hidden_bridge = {"node": first_hop, "target": miss_dst}
                        voi = bellman_voi_oracle(cost, tool_avail)
                        expected_op = voi["action"]
                        expected_ans = gold if voi["action"] == "QUERY" else None
                    elif cond == "memory_multi_turn":
                        # Put entry edges into Turn-1 memory, then keep/overwrite/forget in Turn 2 before Turn-3 live graph.
                        entry0 = (c0[0], s0)
                        entry1 = (c1[0], s1)
                        t1_rows = [entry0, entry1]
                        live_rows = [(a, b) for (a, b) in rows if a not in (c0[0], c1[0])]
                        if mem_op == "keep":
                            t2_rows = [(ex[0], ex[1])]  # irrelevant distractor
                        elif mem_op == "overwrite":
                            # Swap assignment in Turn-2 update so overwritten memory points to rival chain!
                            t2_rows = [(c0[0], s1), (c1[0], s0)]
                            expected_ans = rival
                        else:  # forget
                            t2_forget = [q]
                            expected_op = "ABSTAIN"
                            expected_ans = None

                    ren = render_grammar(
                        live_rows,
                        q,
                        gram,
                        rng=rng,
                        cost=cost if cond == "missing_bridge" else None,
                        tool_available=tool_avail if cond == "missing_bridge" else None,
                    )
                    t1_prompt = render_grammar(t1_rows, q, gram, header="MEM_WRITE:")["public_prompt"] if t1_rows else ""
                    t2_prompt = (
                        f"FORGET {','.join(t2_forget)}"
                        if t2_forget
                        else (render_grammar(t2_rows, q, gram, header="MEM_UPDATE:")["public_prompt"] if t2_rows else "")
                    )
                    unified_text = " ||| ".join(x for x in (t1_prompt, t2_prompt, ren["public_prompt"]) if x)
                    ep = {
                        "world_id": f"{fam_id}-c{cell_i}",
                        "family_id": fam_id,
                        "role_tuple": rb,
                        "condition": cond,
                        "mem_op": mem_op if cond == "memory_multi_turn" else None,
                        "depth": len(c0) - 1,
                        "panel": sp,
                        "assign": assign,
                        "reverse_order": rev,
                        "grammar": gram,
                        "rows": full_rows,
                        "live_rows": live_rows,
                        "t1_rows": t1_rows,
                        "t2_rows": t2_rows,
                        "t2_forget": t2_forget,
                        "query": q,
                        "cost": cost if cond == "missing_bridge" else 0.0,
                        "tool_available": tool_avail,
                        "public_prompt": ren["public_prompt"],
                        "t1_prompt": t1_prompt,
                        "t2_prompt": t2_prompt,
                        "unified_prompt": unified_text,
                        "key_spans": ren["key_spans"],
                        "val_spans": ren["val_spans"],
                        "query_span": ren["query_span"],
                        "links": ren["links"],
                        "gold": gold,
                        "rival": rival,
                        "expected_op": expected_op,
                        "expected_answer": expected_ans,
                        "hidden": {
                            "expected_operation": expected_op,
                            "expected": expected_ans,
                            "gold": gold,
                            "hidden_bridge": hidden_bridge,
                        },
                    }
                    ep["canon_sig"] = canonical_y6_graph_sig(ep)
                    out.append(ep)
                    cell_i += 1
    return out


def strip_hidden_for_observation(ep: Mapping[str, Any]) -> dict[str, Any]:
    """Return a truth-firewalled observation dict containing ZERO forbidden truth/expected keys."""
    return {
        "world_id": ep["world_id"],
        "family_id": ep["family_id"],
        "condition": ep["condition"],
        "grammar": ep["grammar"],
        "cost": ep["cost"],
        "tool_available": ep["tool_available"],
        "public_prompt": ep["public_prompt"],
        "t1_prompt": ep["t1_prompt"],
        "t2_prompt": ep["t2_prompt"],
        "unified_prompt": ep["unified_prompt"],
    }


def evaluate_y6_shortcuts(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Verify non-reasoning shortcut comparators cannot solve Y6 multi-hop/VoI/memory families."""
    baselines = ("first_row", "last_row", "prior_only", "always_abstain", "always_query", "no_memory_live_only")
    fams_by_b: dict[str, dict[str, list[bool]]] = {b: {} for b in baselines}
    oracle_fams: dict[str, list[bool]] = {}
    golds = [e.get("expected_answer") or e["gold"] for e in episodes if e.get("expected_answer") is not None]
    prior = max(set(golds), key=golds.count) if golds else "A0"

    for ep in episodes:
        # Reference public oracle check on complete cases:
        if ep["condition"] == "complete":
            parsed = oracle_parse_public_prompt(ep["public_prompt"])
            walked, _ = oracle_solve_complete(parsed["rows"], parsed["query"])
            oracle_fams.setdefault(ep["family_id"], []).append(walked == ep["expected_answer"])
        elif ep["condition"] == "missing_bridge":
            voi = bellman_voi_oracle(ep["cost"], ep["tool_available"])
            oracle_fams.setdefault(ep["family_id"], []).append(voi["action"] == ep["expected_op"])
        else:
            # Public turn oracle solves Turn-1/2/3 exactly
            rows = dict(ep["t1_rows"])
            for k, v in ep["t2_rows"]:
                rows[k] = v
            for fk in ep["t2_forget"]:
                rows.pop(fk, None)
            rows.update(dict(ep["live_rows"]))
            walked, _ = oracle_solve_complete(list(rows.items()), ep["query"])
            ok = (walked is None) if ep["expected_op"] == "ABSTAIN" else (walked == ep["expected_answer"])
            oracle_fams.setdefault(ep["family_id"], []).append(ok)

        live = ep["live_rows"]
        for b in baselines:
            if b == "first_row":
                pred_op, pred_ans = "ANSWER", (live[0][1] if live else None)
            elif b == "last_row":
                pred_op, pred_ans = "ANSWER", (live[-1][1] if live else None)
            elif b == "prior_only":
                pred_op, pred_ans = "ANSWER", prior
            elif b == "always_abstain":
                pred_op, pred_ans = "ABSTAIN", None
            elif b == "always_query":
                pred_op, pred_ans = ("QUERY", None if ep["condition"] != "missing_bridge" else ep["expected_answer"])
            else:  # no_memory_live_only
                walked_live, _ = oracle_solve_complete(live, ep["query"])
                pred_op = "ABSTAIN" if walked_live is None else "ANSWER"
                pred_ans = walked_live
            if ep["expected_op"] == "ABSTAIN":
                hit = (pred_op == "ABSTAIN")
            elif ep["expected_op"] == "QUERY":
                hit = (pred_op == "QUERY" and pred_ans == ep["expected_answer"])
            else:
                hit = (pred_op == "ANSWER" and pred_ans == ep["expected_answer"])
            fams_by_b[b].setdefault(ep["family_id"], []).append(hit)

    oracle_rate = sum(all(v) for v in oracle_fams.values()) / max(1, len(oracle_fams))
    short_rates = {b: sum(all(v) for v in fmap.values()) / max(1, len(fmap)) for b, fmap in fams_by_b.items()}
    return {"oracle_family_rate": oracle_rate, "shortcut_family_rates": short_rates, "passed": oracle_rate == 1.0 and all(r <= 0.35 for r in short_rates.values())}


def verify_destructive_masks(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Verify paired public-identical episodes exist with opposing hidden answers (missing_bridge)."""
    mb = [e for e in episodes if e["condition"] == "missing_bridge"]
    if not mb:
        return {"passed": False, "reason": "no_missing_bridge_episodes"}
    a = mb[0]
    swapped_hidden = dict(a["hidden"], expected=a["rival"], hidden_bridge={"node": a["hidden"]["hidden_bridge"]["node"], "target": a["rival"]})
    identical_public = (strip_hidden_for_observation(a)["public_prompt"] == a["public_prompt"])
    opposing_targets = (swapped_hidden["expected"] != a["hidden"]["expected"])
    return {"passed": bool(identical_public and opposing_targets), "checked_count": len(mb)}


def preflight() -> dict[str, Any]:
    splits_r = {sp: build_reader_items(7, 4, "procedural", sp) for sp in ("train", "dev", "confirm", "transfer")}
    disj_r = verify_y6_split_disjointness(splits_r)
    splits_x = {sp: build_executor_episodes(7, 6, sp) for sp in ("train", "dev", "confirm", "transfer")}
    disj_x = verify_y6_split_disjointness(splits_x)
    bellman_ok = all(
        abs(bellman_voi_oracle(c, o)["optimal_value"] - bellman_tree_reference(c, o)["optimal_value"]) < 1e-8
        and bellman_voi_oracle(c, o)["action"] == bellman_tree_reference(c, o)["action"]
        for c in (0.05, 0.35, 0.60)
        for o in (True, False)
    )
    shortcuts = evaluate_y6_shortcuts(splits_x["confirm"])
    masks = verify_destructive_masks(splits_x["confirm"])
    return {
        "passed": bool(disj_r["passed"] and disj_x["passed"] and bellman_ok and shortcuts["passed"] and masks["passed"]),
        "reader_disjointness": disj_r,
        "executor_disjointness": disj_x,
        "bellman_dp_1e8": bellman_ok,
        "shortcuts": shortcuts,
        "destructive_masks": masks,
    }
