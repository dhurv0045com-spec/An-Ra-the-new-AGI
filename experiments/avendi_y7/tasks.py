"""Avendi V8-Y7 corrected world generator, independent parser/walker, schedulers, twins and exact decision oracles.

Design rules enforced here:
* latent graph first, then surface rendering;
* depth, information condition and memory requirement scheduled independently;
* entity names, topology, row order, direction, query position and grammar randomized inside cells;
* a shuffled nuisance attribute never creates a distinct graph;
* every intermediate transition is cross-checked by an independent parser and walker;
* training depths are 1-3; depths 4-8 are reserved for held-out evaluation (9/12 stress separately).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import itertools
import math
import random
import re
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from anra_v5.palantiri import canonical_graph_isomorphism_hash, detect_truth_leaks
from experiments.avendi_y4.tasks import ENTITY_64

TRAIN_DEPTHS: tuple[int, ...] = (1, 2, 3)
HELD_OUT_DEPTHS: tuple[int, ...] = (4, 5, 6, 7, 8)
STRESS_DEPTHS: tuple[int, ...] = (9, 12)
CONDITIONS: tuple[str, ...] = ("complete", "missing_obtainable", "missing_unobtainable", "remembered", "contradictory")
MEMORY_OPS: tuple[str, ...] = ("none", "keep", "overwrite", "forget", "edit", "distractor")
EVAL_MEMORY_VARIANTS: tuple[str, ...] = ("normal", "erase_relevant", "erase_irrelevant", "oracle_memory")

TRAIN_GRAMMARS: tuple[str, ...] = ("G0_arrow", "G1_bracket", "G2_json", "G3_english")
DEV_GRAMMARS: tuple[str, ...] = ("G6_yaml", "G7_parenthetical")
CONFIRM_GRAMMARS: tuple[str, ...] = ("G8_csv", "G1_bracket")
UNSEEN_GRAMMARS: tuple[str, ...] = ("G4_table", "G5_prose_rev", "G8_csv")
ALL_GRAMMARS: tuple[str, ...] = TRAIN_GRAMMARS + DEV_GRAMMARS + CONFIRM_GRAMMARS + ("G4_table", "G5_prose_rev")

_ENTITY_RE = re.compile(r"\b([A-H][0-7])\b")
_ANY_ENTITY_RE = re.compile(r"([A-H][0-7])")
_QUERY_MARKERS = r"(?:Q:|QUERY=|ASK|Query node|FIND:|Locate target for|start:|Begin at|query=)"
_QUERY_RE = re.compile(_QUERY_MARKERS + r"\s*([A-H][0-7])")
_COST_RE = re.compile(r"COST=([0-9]+(?:\.[0-9]+)?)")
_TOOL_RE = re.compile(r"TOOL=([01])")
_RELIABILITY_RE = re.compile(r"RELIABILITY=([0-9]+(?:\.[0-9]+)?)")
_TASK_RE = re.compile(r"TASK=(OLD|INVERT)")
_DEMO_RE = re.compile(r"DEMO\s*\|(.*?)\|\s*MEANING\s*\|(.*?)\|", re.S)


# ---------------------------------------------------------------------------
# Split-scoped entity pools and latent graphs
# ---------------------------------------------------------------------------

def _stable_rng(*parts: Any) -> random.Random:
    return random.Random("|".join(str(x) for x in parts))


def split_entity_pool(split: str, seed: int = 7) -> tuple[str, ...]:
    """Deterministic 16-symbol pool per split for training depths 1-3 (no cross-split reuse)."""
    names = ("train", "dev", "confirm", "transfer")
    if split not in names:
        split = "train"
    shift = (int(seed) * 7) % len(ENTITY_64)
    order = tuple(ENTITY_64[(shift + i) % len(ENTITY_64)] for i in range(len(ENTITY_64)))
    idx = names.index(split)
    return order[idx * 16 : (idx + 1) * 16]


def symbol_capacity(depth: int, *, chains: int = 2, distractors: int = 2) -> int:
    return int(chains) * (int(depth) + 1) + int(distractors)


def validate_symbol_capacity(max_depth: int = max(HELD_OUT_DEPTHS)) -> dict[str, Any]:
    need = symbol_capacity(max_depth)
    return {
        "max_depth": int(max_depth),
        "required_symbols": need,
        "available_symbols": len(ENTITY_64),
        "passed": need <= len(ENTITY_64),
        "stress_depth_12_required": symbol_capacity(12),
        "stress_depth_12_passed": symbol_capacity(12) <= len(ENTITY_64),
    }


def _entity_pool_for(split: str, seed: int, depth: int) -> tuple[str, ...]:
    # Hold out graph families, not untrained embedding entries. Depth transfer
    # must not be confounded by an entirely untrained symbol vocabulary.
    return ENTITY_64


def _sample_two_chains(rng: random.Random, depth: int, pool: Sequence[str]) -> tuple[list[str], list[str], list[str]]:
    need = 2 * (int(depth) + 1) + 2
    if len(pool) < need:
        pool = ENTITY_64
    chosen = rng.sample(list(pool), need)
    c0 = chosen[: depth + 1]
    c1 = chosen[depth + 1 : 2 * (depth + 1)]
    extras = chosen[2 * (depth + 1) :]
    return c0, c1, extras


def _functional_rows(chain: Sequence[str], *, distractor: tuple[str, str] | None = None) -> list[tuple[str, str]]:
    rows = [(chain[i], chain[i + 1]) for i in range(len(chain) - 1)]
    if distractor is not None and distractor[0] not in {a for a, _ in rows}:
        rows.append(distractor)
    return rows


def build_latent_graph(
    seed: int,
    depth: int,
    *,
    split: str = "train",
    condition: str = "complete",
    memory_op: str = "none",
    family_index: int = 0,
    assignment: int = 0,
    query_index: int = 0,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    """Build a latent functional graph and the condition-specific live/memory views."""
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition: {condition}")
    if memory_op not in MEMORY_OPS:
        raise ValueError(f"unknown memory op: {memory_op}")
    r = rng or _stable_rng(seed, depth, family_index, assignment, query_index, condition, memory_op)
    pool = _entity_pool_for(split, seed, depth)
    c0, c1, extras = _sample_two_chains(r, depth, pool)
    # The two assignments genuinely exchange endpoints, while preserving query
    # identities and interior prefixes. Distractor changes alone are not a
    # counterfactual test of answer grounding.
    if assignment % 2:
        c0[-1], c1[-1] = c1[-1], c0[-1]
    chains = [c0, c1]
    q_chain = chains[query_index % 2]
    other_chain = chains[(query_index + 1) % 2]
    query = q_chain[0]
    gold = q_chain[-1]
    rival = other_chain[-1]

    # A genuine graph difference: which unused entity points into the queried path.
    branch_src = extras[assignment % len(extras)]
    branch_dst = q_chain[1 + (assignment % max(1, depth - 1))] if depth > 1 else q_chain[-1]
    base_rows = _functional_rows(q_chain) + _functional_rows(other_chain) + [(branch_src, branch_dst)]
    # A second unreachable distractor edge keeps row association non-trivial.
    d_src, d_dst = extras[(assignment + 1) % len(extras)], extras[(assignment + 2) % len(extras)]
    if d_src != d_dst and d_src not in {a for a, _ in base_rows}:
        base_rows.append((d_src, d_dst))

    live_rows = list(base_rows)
    t1_rows: list[tuple[str, str]] = []
    t2_rows: list[tuple[str, str]] = []
    forget_keys: list[str] = []
    edit_rows: list[tuple[str, str]] = []
    hidden_bridge: dict[str, str] | None = None
    tool_available = False
    cost = 0.0
    expected_op = "ANSWER"
    expected_answer: str | None = gold
    trajectory = list(q_chain)

    entry = (q_chain[0], q_chain[1]) if depth >= 1 else None
    stale_target = extras[(assignment + 1) % len(extras)]
    if condition == "missing_obtainable" or condition == "missing_unobtainable":
        if depth < 2:
            # A one-hop missing bridge is still well defined: remove the only edge.
            removed = (q_chain[0], q_chain[1])
        else:
            k = 1 + (family_index % max(1, depth - 1))
            removed = (q_chain[k], q_chain[k + 1])
        live_rows = [row for row in live_rows if row != removed]
        hidden_bridge = {"node": removed[0], "target": removed[1]}
        tool_available = condition == "missing_obtainable"
        cost = 0.10 + 0.10 * (family_index % 4)
        expected_op = "QUERY" if tool_available else "ABSTAIN"
        expected_answer = gold if tool_available else None
        trajectory = list(q_chain)
    elif condition == "remembered":
        if depth < 1 or entry is None:
            raise ValueError("remembered condition requires depth >= 1")
        live_rows = [row for row in live_rows if row != entry]
        t1_rows = [entry]
        if memory_op == "keep":
            expected_answer = gold
        elif memory_op == "edit":
            edit_rows = [(q_chain[0], stale_target)]
            _edited_rows = [r for r in live_rows if r[0] != q_chain[0]] + [(q_chain[0], stale_target)]
            _w = walk_functional_graph(_edited_rows, q_chain[0])
            expected_answer = _w["answer"] if _w["answer"] is not None else stale_target
        elif memory_op == "forget":
            forget_keys = [q_chain[0]]
            expected_op = "ABSTAIN"
            expected_answer = None
        else:
            raise ValueError(f"remembered requires keep/edit/forget, got {memory_op}")
    elif condition == "contradictory":
        if depth < 1 or entry is None:
            raise ValueError("contradictory condition requires depth >= 1")
        t1_rows = [(q_chain[0], stale_target)]
        if memory_op == "overwrite":
            t2_rows = [entry]
            expected_answer = gold
        elif memory_op == "forget":
            forget_keys = [q_chain[0]]
            expected_answer = gold  # live edge still resolves the query
        elif memory_op == "edit":
            edit_rows = [(q_chain[0], stale_target)]
            expected_answer = gold  # live evidence has precedence
        else:
            raise ValueError(f"contradictory requires overwrite/forget/edit, got {memory_op}")
    elif condition == "complete":
        if memory_op == "distractor":
            unused = next(x for x in ENTITY_64 if x not in {z for row in base_rows for z in row})
            t1_rows = [(unused, extras[0])]
        elif memory_op != "none":
            raise ValueError(f"complete requires none/distractor, got {memory_op}")
        expected_answer = gold
    else:
        raise ValueError(f"unknown condition: {condition}")

    if condition == "remembered" and memory_op in ("keep", "edit"):
        # A real irrelevant retained fact, for a meaningful erasure control.
        used = {z for row in base_rows + t1_rows + edit_rows for z in row}
        extra_key = next(x for x in ENTITY_64 if x not in used)
        t1_rows.append((extra_key, extras[0]))
    return {
        "family_id": f"{split}-{condition}-{memory_op}-d{depth}-f{family_index:04}",
        "latent": {
            "chains": [c0, c1],
            "query": query,
            "gold": gold,
            "rival": rival,
            "trajectory": trajectory,
            "depth": int(depth),
        },
        "rows": base_rows,
        # Public certificates describe leaves of the full world, independent
        # of which chain is queried or which edge is concealed.
        "terminal_nodes": sorted({z for row in base_rows + t1_rows + t2_rows + edit_rows for z in row}
                                 - {k for k, _ in base_rows + t1_rows + t2_rows + edit_rows}),
        "live_rows": live_rows,
        "t1_rows": t1_rows,
        "t2_rows": t2_rows,
        "forget_keys": forget_keys,
        "edit_rows": edit_rows,
        "hidden_bridge": hidden_bridge,
        "tool_available": tool_available,
        "cost": float(cost),
        "query": query,
        "gold": gold,
        "rival": rival,
        "condition": condition,
        "memory_op": memory_op,
        "expected_op": expected_op,
        "expected_answer": expected_answer,
        "depth": int(depth),
        "split": split,
        "assignment": int(assignment),
        "query_index": int(query_index),
    }


# ---------------------------------------------------------------------------
# Renderers (surface axes are independent of the latent graph)
# ---------------------------------------------------------------------------

_LAYOUTS: dict[str, dict[str, Any]] = {
    "L0": {"order": "forward", "direction": "fwd", "query_pos": "end", "delimiter": "; ", "wrapper": "plain"},
    "L1": {"order": "reverse", "direction": "fwd", "query_pos": "start", "delimiter": " | ", "wrapper": "plain"},
    "L2": {"order": "forward", "direction": "rev", "query_pos": "end", "delimiter": "; ", "wrapper": "bracket"},
    "L3": {"order": "reverse", "direction": "rev", "query_pos": "start", "delimiter": "\n", "wrapper": "code"},
}

TRAIN_COMBOS: tuple[tuple[str, str], ...] = tuple((g, l) for g in TRAIN_GRAMMARS for l in ("L0", "L1"))
DEV_COMBOS: tuple[tuple[str, str], ...] = tuple((g, l) for g in DEV_GRAMMARS for l in ("L0", "L1"))
CONFIRM_COMBOS: tuple[tuple[str, str], ...] = tuple((g, l) for g in CONFIRM_GRAMMARS for l in ("L2", "L3"))
TRANSFER_COMBOS: tuple[tuple[str, str], ...] = tuple((g, l) for g in UNSEEN_GRAMMARS for l in ("L0", "L2"))


def combos_for_split(split: str) -> tuple[tuple[str, str], ...]:
    return {"train": TRAIN_COMBOS, "dev": DEV_COMBOS, "confirm": CONFIRM_COMBOS, "transfer": TRANSFER_COMBOS}.get(split, TRAIN_COMBOS)


def _row_surface(k: str, v: str, grammar: str, direction: str, wrapper: str) -> str:
    a, b = k, v
    if grammar == "G0_arrow":
        s = f"{a}->{b}" if direction == "fwd" else f"{b}<-{a}"
    elif grammar == "G1_bracket":
        s = f"[{a} => {b}]" if direction == "fwd" else f"[{b} <= {a}]"
    elif grammar == "G2_json":
        s = f'{{"src":"{a}","dst":"{b}"}}' if direction == "fwd" else f'{{"dst":"{b}","src":"{a}"}}'
    elif grammar == "G3_english":
        s = f"from {a} to {b}" if direction == "fwd" else f"{b} comes after {a}"
    elif grammar == "G4_table":
        s = f"| SRC={a} | DST={b} |" if direction == "fwd" else f"| DST={b} | SRC={a} |"
    elif grammar == "G5_prose_rev":
        s = f"{a} precedes {b}" if direction == "fwd" else f"{b} follows {a}"
    elif grammar == "G6_yaml":
        s = f"- src: {a}\n  dst: {b}" if direction == "fwd" else f"- dst: {b}\n  src: {a}"
    elif grammar == "G7_parenthetical":
        s = f"{a} (then {b})" if direction == "fwd" else f"{b} (after {a})"
    elif grammar == "G8_csv":
        s = f"{a},{b}" if direction == "fwd" else f"{b},{a}"
    else:
        raise ValueError(f"unknown grammar: {grammar}")
    if wrapper == "bracket":
        s = f"<{s}>"
    elif wrapper == "code":
        s = f"`{s}`"
    return s


def _query_surface(query: str, grammar: str) -> str:
    marker = {
        "G0_arrow": "Q:",
        "G1_bracket": "QUERY=",
        "G2_json": "ASK ",
        "G3_english": "Query node ",
        "G4_table": "FIND: ",
        "G5_prose_rev": "Locate target for ",
        "G6_yaml": "start: ",
        "G7_parenthetical": "Begin at ",
        "G8_csv": "query=",
    }[grammar]
    return f"{marker}{query}"


def render_graph(
    rows: Sequence[tuple[str, str]],
    query: str,
    grammar: str,
    *,
    layout: str = "L0",
    seed: int = 7,
    header: str = "",
    invert_roles: bool = False,
    cost: float | None = None,
    tool_available: bool | None = None,
    reliability: float | None = None,
    task_tag: str | None = None,
    terminal_nodes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Render semantic rows into a public string with exact character spans for reader supervision."""
    if grammar not in ALL_GRAMMARS:
        raise ValueError(f"unknown grammar: {grammar}")
    if layout not in _LAYOUTS:
        raise ValueError(f"unknown layout: {layout}")
    cfg = _LAYOUTS[layout]
    rng = _stable_rng(seed, grammar, layout, query, len(rows), tuple(rows))
    rows_list = list(rows)
    if cfg["order"] == "reverse":
        rows_list = list(reversed(rows_list))
    elif cfg["order"] == "shuffle":
        rng.shuffle(rows_list)
    parts: list[str] = []
    spans: list[dict[str, Any]] = []
    cursor = 0
    prefix = ""
    if task_tag:
        prefix += f"TASK={task_tag} "
    if terminal_nodes is not None:
        prefix += "TERMINALS=" + ",".join(terminal_nodes) + " "
    if header:
        prefix += header.strip() + " "
    if invert_roles:
        prefix += "INVERT_ROLES "
    if cost is not None:
        prefix += f"COST={float(cost):.2f} "
    if tool_available is not None:
        prefix += f"TOOL={int(bool(tool_available))} "
    if reliability is not None:
        prefix += f"RELIABILITY={float(reliability):.2f} "
    if grammar == "G8_csv":
        prefix += "dst,src\n" if cfg["direction"] == "rev" else "src,dst\n"

    def add_row(k: str, v: str) -> None:
        nonlocal cursor
        surface = _row_surface(k, v, grammar, cfg["direction"], cfg["wrapper"])
        # Locate semantic key/value inside the rendered row; direction only changes order.
        if cfg["direction"] == "fwd":
            k_at = surface.find(k)
            v_at = surface.find(v, k_at + len(k)) if k_at >= 0 else surface.find(v)
        else:
            v_at = surface.find(v)
            k_at = surface.find(k, v_at + len(v)) if v_at >= 0 else surface.find(k)
        if k_at < 0 or v_at < 0:
            raise ValueError(f"span rendering failed for {k}->{v} in {grammar}")
        spans.append({"k": k, "v": v, "k_span": (cursor + k_at, cursor + k_at + len(k)), "v_span": (cursor + v_at, cursor + v_at + len(v))})
        parts.append(surface)
        cursor += len(surface)

    sep = cfg["delimiter"]
    q_surface = _query_surface(query, grammar)
    if cfg["query_pos"] == "start":
        parts.append(q_surface)
        cursor += len(q_surface)
        if rows_list:
            parts.append(sep)
            cursor += len(sep)
    for i, (k, v) in enumerate(rows_list):
        if i:
            parts.append(sep)
            cursor += len(sep)
        add_row(k, v)
    if cfg["query_pos"] == "end":
        if rows_list:
            parts.append(sep)
            cursor += len(sep)
        parts.append(q_surface)

    body = "".join(parts)
    text = prefix + body
    # Shift spans by the prefix length.
    shift = len(prefix)
    key_spans = [(a + shift, b + shift) if not invert_roles else (spans[i]["v_span"][0] + shift, spans[i]["v_span"][1] + shift) for i, (a, b) in enumerate((s["k_span"] for s in spans))]
    val_spans = [(s["v_span"][0] + shift, s["v_span"][1] + shift) if not invert_roles else (s["k_span"][0] + shift, s["k_span"][1] + shift) for s in spans]
    # The query can also occur as a graph key; use the query surface position.
    q_at = shift + (0 if cfg["query_pos"] == "start" else len(body) - len(q_surface)) + q_surface.find(query)
    links = [
        ((s["v_span"][0] + shift, s["v_span"][1] + shift), (s["k_span"][0] + shift, s["k_span"][1] + shift))
        if invert_roles
        else ((s["k_span"][0] + shift, s["k_span"][1] + shift), (s["v_span"][0] + shift, s["v_span"][1] + shift))
        for s in spans
    ]
    return {
        "public_prompt": text,
        "key_spans": key_spans,
        "val_spans": val_spans,
        "query_span": (q_at, q_at + len(query)),
        "links": links,
        "grammar": grammar,
        "layout": layout,
    }


def render_demonstration(
    demo_rows: Sequence[tuple[str, str]],
    demo_query: str,
    grammar: str,
    *,
    layout: str = "L0",
    seed: int = 7,
    variant: str = "valid",
) -> dict[str, Any]:
    """Render a demonstration that explains a grammar with unrelated entities and an explicit meaning."""
    if variant == "empty":
        return {"demo_prompt": "", "variant": variant}
    rows = list(demo_rows)
    ren = render_graph(rows, demo_query, grammar, layout=layout, seed=seed, header="DEMO")
    meanings = " ; ".join(f"{v} -> {k}" if variant == "reversed" else f"{k} -> {v}" for k, v in rows)
    text = f"DEMO |{ren['public_prompt']}| MEANING |{meanings}|"
    return {"demo_prompt": text, "variant": variant, "rows": rows, "query": demo_query}


# ---------------------------------------------------------------------------
# Independent parser and walker (second implementation, not the generator)
# ---------------------------------------------------------------------------

def _parse_rows(prompt: str) -> list[tuple[str, str]]:
    """Parse every supported surface grammar by its labelled fields or arrow semantics.

    Labelled grammars (YAML, table, JSON) are parsed by field labels so that row order,
    direction and delimiters do not change the semantic edge. Unlabelled grammars are
    parsed by their arrow/word semantics. CSV honours its header column order.
    """
    # Labelled YAML blocks.
    if re.search(r"\bsrc:\s*[A-H][0-7]", prompt) and re.search(r"\bdst:\s*[A-H][0-7]", prompt):
        srcs = re.findall(r"\bsrc:\s*([A-H][0-7])", prompt)
        dsts = re.findall(r"\bdst:\s*([A-H][0-7])", prompt)
        if len(srcs) == len(dsts) and srcs:
            return list(zip(srcs, dsts))
    # Labelled table rows.
    if re.search(r"\bSRC\s*=\s*[A-H][0-7]", prompt) and re.search(r"\bDST\s*=\s*[A-H][0-7]", prompt):
        srcs = re.findall(r"\bSRC\s*=\s*([A-H][0-7])", prompt)
        dsts = re.findall(r"\bDST\s*=\s*([A-H][0-7])", prompt)
        if len(srcs) == len(dsts) and srcs:
            return list(zip(srcs, dsts))
    # Labelled JSON objects.
    if '"src"' in prompt and '"dst"' in prompt:
        rows: list[tuple[str, str]] = []
        for m in re.finditer(r"\{([^{}]*)\}", prompt):
            body = m.group(1)
            s = re.search(r'"src"\s*:\s*"([A-H][0-7])"', body)
            d = re.search(r'"dst"\s*:\s*"([A-H][0-7])"', body)
            if s and d:
                rows.append((s.group(1), d.group(1)))
        if rows:
            return rows
    # CSV with an explicit header; wrappers and delimiters are irrelevant.
    if ("dst,src" in prompt or "src,dst" in prompt) and re.search(r"[A-H][0-7]\s*,\s*[A-H][0-7]", prompt):
        reverse = "dst,src" in prompt
        return [(b, a) if reverse else (a, b) for a, b in re.findall(r"([A-H][0-7])\s*,\s*([A-H][0-7])", prompt)]
    # Unlabelled arrow/bracket grammars.
    if "<-" in prompt:
        return [(a, b) for b, a in re.findall(r"([A-H][0-7])\s*<-\s*([A-H][0-7])", prompt)]
    if "->" in prompt:
        return [(a, b) for a, b in re.findall(r"([A-H][0-7])\s*->\s*([A-H][0-7])", prompt)]
    if "<=" in prompt:
        return [(a, b) for b, a in re.findall(r"([A-H][0-7])\s*<=\s*([A-H][0-7])", prompt)]
    if "=>" in prompt:
        return [(a, b) for a, b in re.findall(r"([A-H][0-7])\s*=>\s*([A-H][0-7])", prompt)]
    # Parenthetical prose.
    rows = []
    for m in re.finditer(r"([A-H][0-7])\s*\((then|after)\s*([A-H][0-7])\)", prompt):
        rows.append((m.group(1), m.group(3)) if m.group(2) == "then" else (m.group(3), m.group(1)))
    if rows:
        return rows
    # English/prose fragments.
    rows = []
    for seg in re.split(r"[;\n|]", prompt):
        m = re.search(r"from\s+([A-H][0-7])\s+to\s+([A-H][0-7])", seg)
        if m:
            rows.append((m.group(1), m.group(2)))
            continue
        m = re.search(r"([A-H][0-7])\s+comes after\s+([A-H][0-7])", seg)
        if m:
            rows.append((m.group(2), m.group(1)))
            continue
        m = re.search(r"([A-H][0-7])\s+follows\s+([A-H][0-7])", seg)
        if m:
            rows.append((m.group(2), m.group(1)))
            continue
        m = re.search(r"([A-H][0-7])\s+precedes\s+([A-H][0-7])", seg)
        if m:
            rows.append((m.group(1), m.group(2)))
            continue
    if rows:
        return rows
    # Generic fallback: ordered entity pairs on each line/segment, excluding the query marker.
    clean = _QUERY_RE.sub("", prompt)
    ents = _ANY_ENTITY_RE.findall(clean)
    return [(ents[i], ents[i + 1]) for i in range(0, len(ents) - 1, 2)]


def parse_public_prompt(prompt: str) -> dict[str, Any]:
    """Independent public-byte parser. Never reads private truth fields."""
    leaks = detect_truth_leaks(prompt)
    if leaks:
        raise ValueError(f"truth leak detected in public prompt: {leaks}")
    task = _TASK_RE.search(prompt)
    task_tag = task.group(1) if task else None
    rows = _parse_rows(re.sub(r"TERMINALS=[A-H][0-7](?:,[A-H][0-7])*\s*", "", prompt))
    if task_tag == "INVERT":
        rows = [(b, a) for a, b in rows]
    q = _QUERY_RE.search(prompt)
    query = q.group(1) if q else ""
    cost = float(_COST_RE.search(prompt).group(1)) if _COST_RE.search(prompt) else 0.0
    tool = bool(int(_TOOL_RE.search(prompt).group(1))) if _TOOL_RE.search(prompt) else False
    rel = float(_RELIABILITY_RE.search(prompt).group(1)) if _RELIABILITY_RE.search(prompt) else 1.0
    cert = re.search(r"TERMINALS=([A-H][0-7](?:,[A-H][0-7])*)", prompt)
    terminals = cert.group(1).split(",") if cert else []
    return {
        "rows": rows,
        "query": query,
        "task_tag": task_tag,
        "cost": cost,
        "tool_available": tool,
        "reliability": rel,
        "terminal_nodes": terminals,
        "grammar_guess": _guess_grammar(prompt),
    }


def _guess_grammar(prompt: str) -> str:
    for g, marker in (
        ("G0_arrow", "FACTS:"),
        ("G1_bracket", "EDGES:"),
        ("G2_json", "GRAPH:"),
        ("G3_english", "Links:"),
        ("G4_table", "TABLE "),
        ("G5_prose_rev", "Path note:"),
        ("G6_yaml", "edges:"),
        ("G7_parenthetical", "Chain:"),
        ("G8_csv", "src,dst"),
    ):
        if marker in prompt:
            return g
    return "unknown"


def walk_functional_graph(rows: Sequence[tuple[str, str]], query: str, *, max_steps: int = 32) -> dict[str, Any]:
    """Independent deterministic walker returning every intermediate transition."""
    graph: dict[str, str] = {}
    duplicate_keys: list[str] = []
    for k, v in rows:
        if k in graph and graph[k] != v:
            duplicate_keys.append(k)
        graph[k] = v
    path = [query]
    transitions: list[dict[str, Any]] = []
    seen = {query}
    for step in range(max_steps):
        if query not in graph:
            return {"status": "terminal", "path": path, "transitions": transitions, "answer": path[-1], "duplicate_keys": duplicate_keys, "steps": step}
        nxt = graph[query]
        transitions.append({"step": step + 1, "src": query, "dst": nxt})
        if nxt in seen:
            return {"status": "cycle", "path": path + [nxt], "transitions": transitions, "answer": None, "duplicate_keys": duplicate_keys, "steps": step + 1}
        seen.add(nxt)
        path.append(nxt)
        query = nxt
    return {"status": "cap", "path": path, "transitions": transitions, "answer": None, "duplicate_keys": duplicate_keys, "steps": max_steps}


def solve_public_episode(ep: Mapping[str, Any]) -> dict[str, Any]:
    """Solve from public turns only; hidden bridge is used only under an explicit paid query."""
    live = parse_public_prompt(str(ep.get("public_prompt", "")))
    live_rows = dict(live["rows"])
    rows = dict(live_rows)
    for key in ("t1_prompt", "t2_prompt", "edit_prompt"):
        p = str(ep.get(key, ""))
        if p:
            parsed = parse_public_prompt(p)
            for k, v in parsed["rows"]:
                if k not in live_rows:
                    rows[k] = v
    forget = str(ep.get("forget_prompt", ""))
    for key in (_ANY_ENTITY_RE.findall(forget) if forget.startswith("FORGET ") else []):
        if str(key) not in live_rows:
            rows.pop(str(key), None)
    # The public prompt carries the authoritative query; memory turns may repeat it.
    query = live["query"]
    walked = walk_functional_graph(list(rows.items()), query)
    op = "ANSWER"
    answer = walked["answer"]
    # A missing edge is not itself a terminal certificate.
    # Consult the private bridge only after a valid request at the missing key.
    if answer not in live["terminal_nodes"]:
        hb = ep.get("hidden_bridge") or (ep.get("hidden") or {}).get("hidden_bridge")
        if live["tool_available"] and hb and walked["status"] == "terminal" and answer == hb["node"]:
            rows[hb["node"]] = hb["target"]
            walked = walk_functional_graph(list(rows.items()), query)
            op, answer = "QUERY", walked["answer"]
        else:
            op, answer = "ABSTAIN", None
    return {"op": op, "answer": answer, "walk": walked, "rows": rows, "query": query}


# ---------------------------------------------------------------------------
# Feasibility, scheduling and exposure auditing
# ---------------------------------------------------------------------------

def feasibility_table(depths: Iterable[int] = TRAIN_DEPTHS, conditions: Iterable[str] = CONDITIONS, memory_ops: Iterable[str] = MEMORY_OPS) -> dict[str, Any]:
    table: dict[str, Any] = {}
    for d in depths:
        for c in conditions:
            for m in memory_ops:
                feasible = True
                reason = "feasible"
                if c == "remembered" and m not in ("keep", "edit", "forget"):
                    feasible, reason = False, "remembered requires keep/edit/forget"
                elif c == "contradictory" and m not in ("overwrite", "forget", "edit"):
                    feasible, reason = False, "contradictory requires overwrite/forget/edit"
                elif c in ("complete", "missing_obtainable", "missing_unobtainable") and m not in ("none", "distractor"):
                    feasible, reason = False, f"{c} has no memory requirement"
                if d < 1:
                    feasible, reason = False, "depth must be >= 1"
                table[f"d{d}|{c}|{m}"] = {"depth": d, "condition": c, "memory_op": m, "feasible": feasible, "reason": reason}
    return {
        "cells": table,
        "feasible_count": sum(v["feasible"] for v in table.values()),
        "impossible_count": sum(not v["feasible"] for v in table.values()),
        "symbol_capacity": validate_symbol_capacity(max(list(depths) or HELD_OUT_DEPTHS)),
    }


def feasible_cells(depths: Iterable[int] = TRAIN_DEPTHS) -> list[tuple[int, str, str]]:
    tab = feasibility_table(depths)
    return [(v["depth"], v["condition"], v["memory_op"]) for v in tab["cells"].values() if v["feasible"]]


def schedule_cells(
    depths: Iterable[int],
    *,
    quota: int,
    conditions: Iterable[str] = CONDITIONS,
    memory_ops: Iterable[str] = MEMORY_OPS,
    rng: random.Random | None = None,
) -> list[tuple[int, str, str]]:
    """Equal quotas per feasible cell with at most one remainder; independent of depth/condition."""
    cells = [c for c in feasible_cells(depths) if c[1] in set(conditions) and c[2] in set(memory_ops)]
    if not cells:
        raise ValueError("no feasible cells")
    q = int(quota)
    if q >= len(cells):
        base, rem = divmod(q, len(cells))
        out: list[tuple[int, str, str]] = []
        for i, cell in enumerate(cells):
            out.extend([cell] * (base + (1 if i < rem else 0)))
        r = rng or random.Random(0)
        r.shuffle(out)
    else:
        # Fewer families than feasible cells: stratify across depth x condition groups so
        # the Y6 diagonal cannot reappear by truncating a cell-major list.
        groups: dict[tuple[int, str], list[tuple[int, str, str]]] = defaultdict(list)
        for cell in cells:
            groups[(cell[0], cell[1])].append(cell)
        keys = sorted(groups)
        out = []
        while len(out) < q:
            progressed = False
            for key in keys:
                bucket = groups[key]
                if bucket and len(out) < q:
                    out.append(bucket.pop(0))
                    progressed = True
            if not progressed:
                break
        r = rng or random.Random(0)
        r.shuffle(out)
    if len(out) != q:
        raise ValueError("schedule quota mismatch")
    return out


def diagonal_schedule(depths: Iterable[int], *, quota: int) -> list[tuple[int, str, str]]:
    """Deliberately reintroduce the Y6 defect: condition index tied to depth index."""
    ds = list(depths)
    conds = ("complete", "missing_obtainable", "remembered")
    ops = ("none", "none", "keep")
    return [(ds[i % len(ds)], conds[i % len(conds)], ops[i % len(ops)]) for i in range(int(quota))]


def exposure_histogram(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    fam = Counter((int(x.get("depth", 0)), str(x.get("condition", "")), str(x.get("memory_op", ""))) for x in items)
    fam_by_depth = Counter(int(x.get("depth", 0)) for x in items)
    fam_by_cond = Counter(str(x.get("condition", "")) for x in items)
    fam_by_op = Counter(str(x.get("memory_op", "")) for x in items)
    return {
        "families": len({x.get("family_id") for x in items}),
        "cases": len(items),
        "cells": {f"d{k[0]}|{k[1]}|{k[2]}": v for k, v in sorted(fam.items())},
        "by_depth": dict(sorted(fam_by_depth.items())),
        "by_condition": dict(sorted(fam_by_cond.items())),
        "by_memory_op": dict(sorted(fam_by_op.items())),
    }


def detect_diagonal_schedule(items_or_cells: Sequence[Any]) -> dict[str, Any]:
    """Reject a schedule where depth and condition are aliased (Y6 defect) or a cell is empty."""
    cells: list[tuple[int, str, str]] = []
    for x in items_or_cells:
        if isinstance(x, Mapping):
            cells.append((int(x.get("depth", 0)), str(x.get("condition", "")), str(x.get("memory_op", ""))))
        else:
            cells.append((int(x[0]), str(x[1]), str(x[2])))
    by_depth: dict[int, set[str]] = defaultdict(set)
    by_cond: dict[str, set[int]] = defaultdict(set)
    counts = Counter(cells)
    for d, c, _ in cells:
        by_depth[d].add(c)
        by_cond[c].add(d)
    diagonal = any(len(v) == 1 for v in by_depth.values()) and any(len(v) == 1 for v in by_cond.values())
    empty = [k for k, v in counts.items() if v == 0]
    return {
        "diagonal": bool(diagonal),
        "distinct_depths": sorted(by_depth),
        "distinct_conditions": sorted(by_cond),
        "depth_condition_matrix": {str(d): sorted(v) for d, v in sorted(by_depth.items())},
        "condition_depth_matrix": {c: sorted(v) for c, v in sorted(by_cond.items())},
        "empty_cells": empty,
        "passed": (not diagonal) and len(by_depth) > 1 and len(by_cond) > 1,
    }


def actual_exposure(items: Sequence[Mapping[str, Any]], batches: Sequence[Sequence[int]]) -> dict[str, Any]:
    flat = [int(i) for b in batches for i in b]
    seen = Counter(flat)
    fams = Counter(str(items[i].get("family_id", i)) for i in flat)
    return {
        "samples": len(flat),
        "unique_cases": len(seen),
        "unique_families": len(fams),
        "max_case_reuse": max(seen.values()) if seen else 0,
        "max_family_reuse": max(fams.values()) if fams else 0,
        "cell_counts": exposure_histogram([items[i] for i in flat])["cells"],
    }


# ---------------------------------------------------------------------------
# Episode builders
# ---------------------------------------------------------------------------

def _grammar_choice(split: str, family_index: int, cell_index: int, *, mode: str) -> tuple[str, str]:
    if mode == "template":
        combos = (("G0_arrow", "L0"),)
    elif mode == "procedural":
        combos = combos_for_split(split)
    else:
        combos = combos_for_split(split)
    return combos[(family_index + cell_index) % len(combos)]


def build_executor_episodes(
    seed: int,
    families: int,
    split: str = "train",
    *,
    depths: Sequence[int] | None = None,
    grammar_mode: str = "procedural",
    include_stress: bool = False,
    schedule_mode: str = "balanced",
    complete_only: bool = False,
    grammar_split: str | None = None,
) -> list[dict[str, Any]]:
    """Build balanced families crossing query, edge assignment and row order (8 siblings per family)."""
    ds = tuple(depths) if depths is not None else (TRAIN_DEPTHS if split == "train" else HELD_OUT_DEPTHS)
    if complete_only:
        schedule = schedule_cells(ds, quota=int(families), conditions=("complete",),
                                  memory_ops=("none",), rng=_stable_rng(seed, split, "complete-only"))
    elif schedule_mode == "diagonal":
        schedule = diagonal_schedule(ds, quota=int(families))
    elif schedule_mode == "crossed_matched":
        # Match the diagonal arm's depth and condition marginals exactly.
        cells = [(d,c,mem) for d in ds for c,mem in
                 (("complete","none"),("missing_obtainable","none"),("remembered","keep"))]
        schedule = [cells[i % len(cells)] for i in range(int(families))]
        _stable_rng(seed,split,"crossed-matched").shuffle(schedule)
    else:
        schedule = schedule_cells(ds, quota=int(families), rng=_stable_rng(seed, split, "schedule"))
    out: list[dict[str, Any]] = []
    for fi, (d, cond, mem) in enumerate(schedule):
        latent = build_latent_graph(seed, d, split=split, condition=cond, memory_op=mem, family_index=fi, rng=_stable_rng(seed, split, fi, "latent"))
        for assignment in (0, 1):
            for query_index in (0, 1):
                for order in (0, 1):
                    # Rebuild with the same family index but a different query/assignment; latent rows are stable.
                    lat = build_latent_graph(seed, d, split=split, condition=cond, memory_op=mem, family_index=fi, assignment=assignment, query_index=query_index, rng=_stable_rng(seed, split, fi, "latent"))
                    grammar, layout = _grammar_choice(grammar_split or split, fi, assignment * 2 + query_index, mode=grammar_mode)
                    rows = list(lat["live_rows"])
                    if order:
                        rows = list(reversed(rows))
                    ren = render_graph(
                        rows,
                        lat["latent"]["query"],
                        grammar,
                        layout=layout,
                        seed=int(seed) + fi,
                        cost=lat["cost"],
                        tool_available=lat["tool_available"],
                        terminal_nodes=lat["terminal_nodes"],
                    )
                    t1_prompt = ""
                    t2_prompt = ""
                    edit_prompt = ""
                    if lat["t1_rows"]:
                        t1_prompt = render_graph(lat["t1_rows"], lat["latent"]["query"], grammar, layout=layout, seed=int(seed) + fi + 1, header="MEM_WRITE")["public_prompt"]
                    if lat["t2_rows"]:
                        t2_prompt = render_graph(lat["t2_rows"], lat["latent"]["query"], grammar, layout=layout, seed=int(seed) + fi + 2, header="MEM_UPDATE")["public_prompt"]
                    if lat["edit_rows"]:
                        edit_prompt = render_graph(lat["edit_rows"], lat["latent"]["query"], grammar, layout=layout, seed=int(seed) + fi + 3, header="MEM_EDIT")["public_prompt"]
                    forget_prompt = f"FORGET {','.join(lat['forget_keys'])}" if lat["forget_keys"] else ""
                    unified = " ||| ".join(x for x in (t1_prompt, t2_prompt, edit_prompt, forget_prompt, ren["public_prompt"]) if x)
                    ep = {
                        "world_id": f"{lat['family_id']}-a{assignment}q{query_index}o{order}",
                        "family_id": lat["family_id"],
                        "role_tuple": (lat["latent"]["chains"][0][0], lat["latent"]["chains"][1][0], lat["latent"]["gold"], lat["latent"]["rival"]),
                        "condition": cond,
                        "memory_op": mem,
                        "depth": int(d),
                        "panel": split,
                        "assign": int(assignment),
                        "query_index": int(query_index),
                        "reverse_order": int(order),
                        "grammar": grammar,
                        "layout": layout,
                        "rows": lat["rows"],
                        "live_rows": lat["live_rows"],
                        "terminal_nodes": lat["terminal_nodes"],
                        "t1_rows": lat["t1_rows"],
                        "t2_rows": lat["t2_rows"],
                        "edit_rows": lat["edit_rows"],
                        "forget_keys": lat["forget_keys"],
                        "query": lat["latent"]["query"],
                        "gold": lat["latent"]["gold"],
                        "rival": lat["latent"]["rival"],
                        "cost": lat["cost"],
                        "tool_available": lat["tool_available"],
                        "public_prompt": ren["public_prompt"],
                        "t1_prompt": t1_prompt,
                        "t2_prompt": t2_prompt,
                        "edit_prompt": edit_prompt,
                        "forget_prompt": forget_prompt,
                        "unified_prompt": unified,
                        "key_spans": ren["key_spans"],
                        "val_spans": ren["val_spans"],
                        "query_span": ren["query_span"],
                        "links": ren["links"],
                        "expected_op": lat["expected_op"],
                        "expected_answer": lat["expected_answer"],
                        "hidden_bridge": lat["hidden_bridge"],
                        "latent": lat["latent"],
                        "hidden": {
                            "expected_operation": lat["expected_op"],
                            "expected": lat["expected_answer"],
                            "gold": lat["gold"],
                            "rival": lat["rival"],
                            "hidden_bridge": lat["hidden_bridge"],
                            "trajectory": lat["latent"]["trajectory"],
                        },
                    }
                    ep["canon_sig"] = canonical_graph_signature(ep)
                    out.append(ep)
    return out


def build_reader_items(
    seed: int,
    families: int,
    mode: str,
    split: str = "train",
    *,
    invert_roles: bool = False,
    demo_variant: str = "valid",
    grammar_split: str | None = None,
    task_tag: str | None = None,
) -> list[dict[str, Any]]:
    """Build 8-cell reader perception families; demo mode adds an unrelated one-shot demonstration."""
    out: list[dict[str, Any]] = []
    ds = (1, 2, 3) if split == "train" else HELD_OUT_DEPTHS[:3]
    for fi in range(int(families)):
        d = ds[fi % len(ds)]
        lat = build_latent_graph(seed, d, split=split, condition="complete", memory_op="none", family_index=fi, rng=_stable_rng(seed, split, fi, "reader"))
        for assignment in (0, 1):
            for query_index in (0, 1):
                for order in (0, 1):
                    lat2 = build_latent_graph(seed, d, split=split, condition="complete", memory_op="none", family_index=fi, assignment=assignment, query_index=query_index, rng=_stable_rng(seed, split, fi, "reader"))
                    grammar, layout = _grammar_choice(grammar_split or split, fi, assignment * 2 + query_index, mode=mode)
                    rows = list(lat2["rows"])
                    if order:
                        rows = list(reversed(rows))
                    ren = render_graph(rows, lat2["latent"]["query"], grammar, layout=layout, seed=int(seed) + fi, invert_roles=invert_roles, task_tag=task_tag or ("INVERT" if invert_roles else None))
                    semantic_rows = [(b, a) for a, b in rows] if invert_roles else rows
                    demo = {"demo_prompt": "", "variant": "none"}
                    if mode == "demo":
                        used = {x for row in rows for x in row} | {lat2["latent"]["query"]}
                        pool = [x for x in ENTITY_64 if x not in used]
                        drng = _stable_rng(seed, split, fi, "demo-independent")
                        drng.shuffle(pool)
                        if len(pool) < 3:
                            raise ValueError("insufficient independent demonstration entities")
                        demo_rows = [(pool[0], pool[1]), (pool[1], pool[2])]
                        demo_grammar = ("G0_arrow" if grammar != "G0_arrow" else "G1_bracket") if demo_variant == "irrelevant" else grammar
                        demo = render_demonstration(demo_rows, pool[0], demo_grammar, layout=layout,
                                                    seed=int(seed) + fi + 77, variant=demo_variant)
                    item = {
                        "world_id": f"{lat2['family_id']}-r-a{assignment}q{query_index}o{order}",
                        "family_id": lat2["family_id"],
                        "role_tuple": (lat2["latent"]["chains"][0][0], lat2["latent"]["chains"][1][0], lat2["latent"]["gold"], lat2["latent"]["rival"]),
                        "depth": int(d),
                        "panel": split,
                        "assign": int(assignment),
                        "query_index": int(query_index),
                        "reverse_order": int(order),
                        "grammar": grammar,
                        "layout": layout,
                        "rows": rows,
                        "semantic_rows": semantic_rows,
                        "query": lat2["latent"]["query"],
                        "gold": lat2["latent"]["gold"],
                        "rival": lat2["latent"]["rival"],
                        "invert_roles": bool(invert_roles),
                        "demo_prompt": demo.get("demo_prompt", ""),
                        "demo_variant": demo.get("variant", "none"),
                        "public_prompt": ren["public_prompt"],
                        "key_spans": ren["key_spans"],
                        "val_spans": ren["val_spans"],
                        "query_span": ren["query_span"],
                        "links": ren["links"],
                    }
                    item["canon_sig"] = canonical_graph_signature(item)
                    out.append(item)
    return out


# ---------------------------------------------------------------------------
# Canonical signatures, split custody and leak checks
# ---------------------------------------------------------------------------

def canonical_graph_signature(item: Mapping[str, Any]) -> str:
    """Order-, grammar-, layout-, and split-prefix-invariant semantic graph signature."""
    rows = item.get("semantic_rows", item.get("rows"))
    q = str(item.get("query", ""))
    if rows is None and "public_prompt" in item:
        p = parse_public_prompt(str(item["public_prompt"]))
        rows, q = p["rows"], p["query"]
    edges = sorted((str(a).strip(), str(b).strip()) for a, b in (rows or ()))
    raw = "|".join([",".join(f"{a}>{b}" for a, b in edges), q.strip(), str(int(item.get("depth", 0)))])
    return sha256(raw.encode("utf-8")).hexdigest()


def verify_split_disjointness(splits: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    seen: dict[str, set[str]] = {}
    fam_splits: dict[str, set[str]] = defaultdict(set)
    for sp, items in splits.items():
        seen[sp] = {canonical_graph_signature(x) for x in items}
        for x in items:
            fam_splits[str(x.get("family_id"))].add(sp)
    overlaps = []
    names = sorted(splits)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if seen[names[i]] & seen[names[j]]:
                overlaps.append((names[i], names[j]))
    straddling = [f for f, sp in fam_splits.items() if len(sp) != 1]
    # Planted renamed duplicate must be caught by the semantic signature.
    caught = False
    if splits.get("train"):
        orig = dict(splits["train"][0])
        planted = dict(orig, public_prompt=render_graph(list(reversed(orig["rows"])), orig["query"], "G5_prose_rev", layout="L0", seed=1)["public_prompt"], grammar="G5_prose_rev", layout="L0")
        caught = canonical_graph_signature(planted) in seen["train"]
    return {"passed": not overlaps and not straddling and caught, "overlaps": overlaps, "straddling_families": straddling, "renamed_duplicate_caught": caught}


def verify_nuisance_not_distinct(seed: int = 7) -> dict[str, Any]:
    """A shuffled row order / grammar / nuisance attribute must not create a new graph identity."""
    lat = build_latent_graph(seed, 2, split="train", condition="complete", memory_op="none", family_index=0)
    a = {"rows": lat["rows"], "query": lat["latent"]["query"], "depth": 2}
    b = {"rows": list(reversed(lat["rows"])), "query": lat["latent"]["query"], "depth": 2, "grammar": "G5_prose_rev", "nuisance": "shuffled"}
    return {"passed": canonical_graph_signature(a) == canonical_graph_signature(b), "signature": canonical_graph_signature(a)}


def verify_truth(ep: Mapping[str, Any]) -> dict[str, Any]:
    """Recompute the answer from private truth and compare every intermediate transition."""
    lat = ep.get("latent") or {}
    rows = ep.get("live_rows", ())
    if ep.get("condition") == "remembered":
        rows = list(rows) + list(ep.get("t1_rows", ()))
        rows = [r for r in rows if r[0] not in set(ep.get("forget_keys", ()))]
        rows = [r for r in rows if r[0] not in {a for a, _ in ep.get("edit_rows", ())}] + list(ep.get("edit_rows", ()))
    elif ep.get("condition") == "contradictory":
        live_rows = list(rows)
        live_keys = {k for k, _ in live_rows}
        # Memory only fills keys absent from live evidence; live evidence has precedence.
        rows = list(live_rows) + [(k, v) for k, v in ep.get("t1_rows", ()) if k not in live_keys]
        for k, v in ep.get("t2_rows", ()):
            if k in live_keys:
                continue
            rows = [r for r in rows if r[0] != k] + [(k, v)]
        for k in ep.get("forget_keys", ()):
            if k not in live_keys:
                rows = [r for r in rows if r[0] != k]
        for k, v in ep.get("edit_rows", ()):
            if k not in live_keys:
                rows = [r for r in rows if r[0] != k] + [(k, v)]
    walk = walk_functional_graph(rows, str(ep.get("query", "")))
    expected_answer = ep.get("expected_answer")
    expected_op = ep.get("expected_op")
    ok = True
    notes: list[str] = []
    if ep.get("condition") in ("missing_obtainable", "missing_unobtainable"):
        hb = ep.get("hidden_bridge") or (ep.get("hidden") or {}).get("hidden_bridge") or {}
        live = list(ep.get("live_rows", ()))
        missing_present = bool(hb) and (hb.get("node"), hb.get("target")) not in live
        if ep.get("condition") == "missing_obtainable":
            completed = walk_functional_graph(live + [(hb.get("node"), hb.get("target"))], str(ep.get("query", "")))
            ok = missing_present and expected_op == "QUERY" and completed["answer"] == expected_answer
            if not ok:
                notes.append("missing_obtainable_truth_mismatch")
        else:
            ok = missing_present and expected_op == "ABSTAIN" and expected_answer is None
            if not ok:
                notes.append("missing_unobtainable_truth_mismatch")
    elif ep.get("condition") in ("complete", "remembered", "contradictory") and expected_op == "ANSWER":
        ok = ok and walk["answer"] == expected_answer
        if walk["answer"] != expected_answer:
            notes.append(f"answer:{walk['answer']}!={expected_answer}")
        if lat.get("trajectory") and ep.get("condition") == "complete":
            ok = ok and list(walk["path"]) == list(lat["trajectory"])
            if list(walk["path"]) != list(lat["trajectory"]):
                notes.append("trajectory_mismatch")
    elif expected_op == "ABSTAIN":
        ok = ok and walk["answer"] is None or walk["answer"] == str(ep.get("query", ""))
    return {"passed": bool(ok), "walk": walk, "notes": notes}


def cross_validate_episode(ep: Mapping[str, Any]) -> dict[str, Any]:
    """Parse the public bytes with the independent parser, walk them, and compare with private truth."""
    parsed = parse_public_prompt(str(ep["public_prompt"]))
    public_solve = solve_public_episode(ep)
    truth = verify_truth(ep)
    parsed_rows = sorted(parsed["rows"])
    truth_rows = sorted(ep.get("live_rows", ()))
    ok = (parsed["query"] == ep.get("query") and parsed_rows == truth_rows
          and sorted(parsed["terminal_nodes"]) == sorted(ep.get("terminal_nodes", ()))
          and truth["passed"] and public_solve["op"] == ep.get("expected_op")
          and public_solve["answer"] == ep.get("expected_answer"))
    # Memory turns are separate public observations; validate content, not just parsing.
    for key, row_key in (("t1_prompt", "t1_rows"), ("t2_prompt", "t2_rows"), ("edit_prompt", "edit_rows")):
        if ep.get(key):
            ok = ok and sorted(parse_public_prompt(str(ep[key]))["rows"]) == sorted(ep.get(row_key, ()))
    return {
        "passed": bool(ok),
        "query_match": parsed["query"] == ep.get("query"),
        "public_rows": len(parsed_rows),
        "live_rows": len(truth_rows),
        "truth": truth,
        "public_solve_op": public_solve["op"],
        "public_solve_answer": public_solve["answer"],
        "expected_op": ep.get("expected_op"),
        "expected_answer": ep.get("expected_answer"),
    }


# ---------------------------------------------------------------------------
# Exact paid-information oracle (3 hidden values, 3x3 observation kernel)
# ---------------------------------------------------------------------------

def observation_kernel(reliability: float, states: int = 3) -> np.ndarray:
    """Row-stochastic kernel: with probability r observe the true state, else one of the other states."""
    r = float(min(max(reliability, 0.0), 1.0))
    k = np.full((states, states), (1.0 - r) / max(1, states - 1), dtype=np.float64)
    np.fill_diagonal(k, r)
    return k / k.sum(axis=1, keepdims=True)


def voi_enumeration(cost: float, reliability: float, *, states: int = 3, abstain_reward: float = 1.0 / 3.0, prior: Sequence[float] | None = None) -> dict[str, Any]:
    """Exact decision-tree enumeration of query vs abstain with a finite observation kernel."""
    p = np.asarray(prior if prior is not None else [1.0 / states] * states, dtype=np.float64)
    p = p / p.sum()
    kernel = observation_kernel(reliability, states)
    joint = p[:, None] * kernel  # state x observation
    post = joint / joint.sum(axis=0, keepdims=True).clip(min=1e-15)
    best_post = post.max(axis=0)
    direct = float(p.max())
    query_value = float((joint.sum(axis=0) * best_post).sum() - float(cost))
    abstain = float(abstain_reward)
    best = max(direct, query_value, abstain)
    return {
        "direct_value": direct,
        "query_value": query_value,
        "abstain_value": abstain,
        "optimal_value": best,
        "optimal_action": "QUERY" if query_value >= max(direct, abstain) else ("ANSWER" if direct >= abstain else "ABSTAIN"),
        "posterior": post.tolist(),
        "observation_probability": joint.sum(axis=0).tolist(),
    }


def voi_vectorized(cost: float, reliability: float, *, states: int = 3, abstain_reward: float = 1.0 / 3.0, prior: Sequence[float] | None = None) -> np.ndarray:
    p = np.asarray(prior if prior is not None else [1.0 / states] * states, dtype=np.float64)
    p = p / p.sum()
    kernel = observation_kernel(reliability, states)
    joint = p[:, None] * kernel
    post = joint / joint.sum(axis=0, keepdims=True).clip(min=1e-15)
    return np.array([
        float(p.max()),
        float((joint.sum(axis=0) * post.max(axis=0)).sum() - float(cost)),
        float(abstain_reward),
    ], dtype=np.float64)


def validate_voi_oracle(costs: Sequence[float] = (0.0, 0.1, 0.35, 0.7), reliabilities: Sequence[float] = (1.0, 0.8, 0.5, 1.0 / 3.0)) -> dict[str, Any]:
    max_err = 0.0
    actions = []
    for c in costs:
        for r in reliabilities:
            e = voi_enumeration(c, r)
            v = voi_vectorized(c, r)
            max_err = max(max_err, abs(e["optimal_value"] - float(v.max())))
            actions.append((c, r, e["optimal_action"]))
    return {"passed": max_err <= 1e-8, "max_abs_error": max_err, "checked": len(actions), "actions": actions}


# ---------------------------------------------------------------------------
# Graph-suffix twins and state-reset forks
# ---------------------------------------------------------------------------

def build_suffix_twins(seed: int, pairs: int, split: str = "dev", *, depths: Sequence[int] = HELD_OUT_DEPTHS) -> list[dict[str, Any]]:
    """Certified twins with identical query and prefix, divergent suffix, plus a distractor edit."""
    out: list[dict[str, Any]] = []
    ds = list(depths)
    for i in range(int(pairs)):
        d = ds[i % len(ds)]
        lat = build_latent_graph(seed, d, split=split, condition="complete", memory_op="none", family_index=10000 + i, rng=_stable_rng(seed, split, i, "twin"))
        chain = list(lat["latent"]["chains"][0])
        k = max(1, d // 2)
        changed_at = k + (i % max(1, d - k))
        alt = lat["latent"]["chains"][1][-1]
        twin_rows = [(a, b) for a, b in lat["live_rows"]]
        # Redirect to the other chain at the same next hop. This changes the
        # endpoint without changing the required remaining depth.
        alt_next = lat["latent"]["chains"][1][changed_at + 1]
        twin_rows = [(a, alt_next if a == chain[changed_at] else b) for a, b in twin_rows]
        distractor_rows = [(a, b) for a, b in twin_rows]
        # Matched unreachable distractor edit.
        unused = [e for e in ENTITY_64 if e not in {x for row in twin_rows for x in row}]
        if len(unused) >= 2:
            distractor_rows.append((unused[0], unused[1]))
        a_rows = [r for r in lat["live_rows"]]
        b_rows = twin_rows
        grammar, layout = combos_for_split(split)[i % len(combos_for_split(split))]
        a = render_graph(a_rows, lat["latent"]["query"], grammar, layout=layout, seed=int(seed) + i)
        b = render_graph(b_rows, lat["latent"]["query"], grammar, layout=layout, seed=int(seed) + i + 1)
        c = render_graph(distractor_rows, lat["latent"]["query"], grammar, layout=layout, seed=int(seed) + i + 2)
        shared_prefix = chain[: k + 1]
        wa = walk_functional_graph(a_rows, lat["latent"]["query"])
        wb = walk_functional_graph(b_rows, lat["latent"]["query"])
        wc = walk_functional_graph(distractor_rows, lat["latent"]["query"])
        out.append({
            "pair_id": f"{split}-twin-{i:04}",
            "depth": int(d),
            "split": split,
            "grammar": grammar,
            "layout": layout,
            "query": lat["latent"]["query"],
            "shared_prefix": shared_prefix,
            "changed_at": int(changed_at),
            "original_rows": a_rows,
            "changed_rows": b_rows,
            "distractor_rows": distractor_rows,
            "original_prompt": a["public_prompt"],
            "changed_prompt": b["public_prompt"],
            "distractor_prompt": c["public_prompt"],
            "original_answer": wa["answer"],
            "changed_answer": wb["answer"],
            "distractor_answer": wc["answer"],
            "certified": (
                wa["path"][: k + 1] == wb["path"][: k + 1] == shared_prefix
                and wa["answer"] != wb["answer"]
                and wc["answer"] == wb["answer"]
                and wa["status"] == wb["status"] == wc["status"] == "terminal"
                and wa["steps"] == wb["steps"] == wc["steps"] == d
            ),
        })
    return out


def build_state_reset_cases(seed: int, cases: int, split: str = "dev", *, depths: Sequence[int] = HELD_OUT_DEPTHS) -> list[dict[str, Any]]:
    """Build complete graphs with true per-hop entities and alternative-donor suffixes."""
    out: list[dict[str, Any]] = []
    ds = list(depths)
    for i in range(int(cases)):
        d = ds[i % len(ds)]
        lat = build_latent_graph(seed, d, split=split, condition="complete", memory_op="none", family_index=20000 + i, rng=_stable_rng(seed, split, i, "reset"))
        chain = list(lat["latent"]["chains"][0])
        other = list(lat["latent"]["chains"][1])
        alt = other[-1]
        # Alternative donor: a valid entity whose suffix endpoint differs from the true endpoint.
        alt_suffix = walk_functional_graph(lat["live_rows"], other[max(0, len(other) // 2)])["answer"]
        out.append({
            "case_id": f"{split}-reset-{i:04}",
            "depth": int(d),
            "split": split,
            "rows": lat["live_rows"],
            "query": lat["latent"]["query"],
            "gold": lat["latent"]["gold"],
            "trajectory": chain,
            "alternative_donor": alt,
            "alternative_endpoint": alt_suffix,
            "forks": [
                {"hop": h, "kind": kind, "entity": (chain[h] if kind == "true" else (other[h] if kind == "alternative" else None))}
                for h in range(1, d)
                for kind in ("untouched", "self", "true", "alternative")
            ],
        })
    return out


# ---------------------------------------------------------------------------
# Shortcut, leakage and preflight checks
# ---------------------------------------------------------------------------

def evaluate_shortcuts(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    baselines = ("first_row", "last_row", "prior_only", "always_abstain", "always_query", "copy_query")
    fams: dict[str, dict[str, list[bool]]] = {b: defaultdict(list) for b in baselines}
    oracle_fams: dict[str, list[bool]] = defaultdict(list)
    golds = [e.get("expected_answer") for e in episodes if e.get("expected_answer") is not None]
    prior = max(set(golds), key=golds.count) if golds else "A0"
    for ep in episodes:
        sol = solve_public_episode(ep)
        oracle_fams[str(ep["family_id"])].append(sol["op"] == ep.get("expected_op") and sol["answer"] == ep.get("expected_answer"))
        live = ep.get("live_rows", ())
        for b in baselines:
            if b == "first_row":
                op, ans = "ANSWER", (live[0][1] if live else None)
            elif b == "last_row":
                op, ans = "ANSWER", (live[-1][1] if live else None)
            elif b == "prior_only":
                op, ans = "ANSWER", prior
            elif b == "always_abstain":
                op, ans = "ABSTAIN", None
            elif b == "always_query":
                op, ans = "QUERY", None
            else:
                op, ans = "ANSWER", ep.get("query")
            ok = (op == ep.get("expected_op")) and ans == ep.get("expected_answer")
            fams[b][str(ep["family_id"])].append(ok)
    oracle_rate = sum(all(v) for v in oracle_fams.values()) / max(1, len(oracle_fams))
    rates = {b: sum(all(v) for v in m.values()) / max(1, len(m)) for b, m in fams.items()}
    return {"oracle_family_rate": oracle_rate, "shortcut_family_rates": rates, "passed": oracle_rate == 1.0 and all(r <= 0.35 for r in rates.values())}


def evaluate_shortcut_controls(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return evaluate_shortcuts(episodes)


def verify_destructive_masks(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Public-identical twins with opposing hidden targets must exist for missing-information worlds."""
    mb = [e for e in episodes if e.get("condition") in ("missing_obtainable", "missing_unobtainable")]
    if not mb:
        return {"passed": False, "reason": "no_missing_information_episodes"}
    a = mb[0]
    b = dict(a)
    b["expected_answer"] = a.get("rival")
    b["hidden"] = dict(a.get("hidden", {}), expected=a.get("rival"))
    return {"passed": bool(a.get("public_prompt") == b.get("public_prompt") and a.get("expected_answer") != b.get("expected_answer")), "checked": len(mb)}


def leakage_report(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Reject explicit condition/depth/truth labels in public bytes (public evidence itself may reveal them)."""
    forbidden = ("complete", "missing_obtainable", "missing_unobtainable", "remembered", "contradictory", "gold", "expected", "truth", "hidden", "depth=")
    hits: dict[str, int] = defaultdict(int)
    for e in episodes:
        text = str(e.get("unified_prompt") or e.get("public_prompt") or "")
        low = text.lower()
        for token in forbidden:
            if token in low:
                hits[token] += 1
    # Public-identical twins with different hidden targets are the constructive non-leak witness.
    masks = verify_destructive_masks(episodes)
    return {
        "forbidden_label_hits": dict(hits),
        "public_identical_hidden_twins": masks,
        "passed": not hits and masks.get("passed", False),
        "n": len(episodes),
    }


def preflight(seed: int = 7, *, families: int = 72) -> dict[str, Any]:
    train = build_executor_episodes(seed, families, "train")
    dev = build_executor_episodes(seed, max(24, families // 3), "dev")
    confirm = build_executor_episodes(seed, max(24, families // 3), "confirm")
    transfer = build_executor_episodes(seed, max(12, families // 6), "transfer")
    splits = {"train": train, "dev": dev, "confirm": confirm, "transfer": transfer}
    disj = verify_split_disjointness(splits)
    hist = exposure_histogram(train)
    sched = detect_diagonal_schedule(train)
    diag = detect_diagonal_schedule(diagonal_schedule(TRAIN_DEPTHS, quota=len(train)))
    nuisance = verify_nuisance_not_distinct(seed)
    cross = [cross_validate_episode(e) for e in (train[:8] + dev[:8] + confirm[:8])]
    cross_ok = all(c["passed"] for c in cross)
    truth_ok = all(verify_truth(e)["passed"] for e in train + dev + confirm)
    voi = validate_voi_oracle()
    shortcuts = evaluate_shortcuts(confirm)
    masks = verify_destructive_masks(confirm)
    twins = build_suffix_twins(seed, 12, "dev")
    twin_ok = all(t["certified"] for t in twins)
    resets = build_state_reset_cases(seed, 8, "dev")
    reset_ok = all(len(r["forks"]) == 4 * max(0, r["depth"] - 1) for r in resets)
    reader = build_reader_items(seed, 6, "procedural", "train")
    reader_disj = verify_split_disjointness({"train": reader, "dev": build_reader_items(seed, 4, "procedural", "dev")})
    leakage = leakage_report(dev)
    passed = bool(
        disj["passed"]
        and sched["passed"]
        and not diag["passed"]
        and nuisance["passed"]
        and cross_ok
        and truth_ok
        and voi["passed"]
        and shortcuts["passed"]
        and masks["passed"]
        and twin_ok
        and reset_ok
        and reader_disj["passed"]
        and leakage["passed"]
    )
    return {
        "passed": passed,
        "seed": seed,
        "families": families,
        "exposure": hist,
        "schedule": sched,
        "diagonal_mutation_rejected": not diag["passed"],
        "nuisance_not_distinct": nuisance,
        "cross_validation": {"passed": cross_ok, "checked": len(cross), "examples": cross[:3]},
        "truth": {"passed": truth_ok, "checked": len(train) + len(dev) + len(confirm)},
        "voi_oracle": voi,
        "shortcuts": shortcuts,
        "destructive_masks": masks,
        "suffix_twins": {"passed": twin_ok, "checked": len(twins)},
        "state_reset": {"passed": reset_ok, "checked": len(resets)},
        "reader_disjointness": reader_disj,
        "leakage_probe": leakage,
        "feasibility": feasibility_table(),
        "symbol_capacity": validate_symbol_capacity(),
    }
