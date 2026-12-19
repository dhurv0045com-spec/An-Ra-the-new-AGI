"""Canonical, versioned benchmark worlds, two-renderer 4-view panels, public-only solver & Bellman DP."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from hashlib import sha256
import math
import random
import re
from typing import Any, Mapping, Sequence

from anra_v5.planthir.contracts import detect_truth_leaks

from gauntlet.contracts import canonical_sha256

PANEL_GENERATOR_VERSION = "gauntlet-worlds-v2.0"
RENDERER_PAIR: tuple[str, str] = ("compact_kv_v1", "structured_prose_v1")

X_FAMILIES: tuple[str, ...] = (
    "X01", "X02", "X03", "X04", "X05", "X06", "X07", "X08", "X09", "X10", "X11", "X12",
)
C_FAMILIES: tuple[str, ...] = (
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
CHALLENGE_FAMILIES: tuple[str, ...] = (
    "CH01_MODULAR_OP_IDENT",
    "CH02_FINAL_ROW_TRAP",
    "CH03_ABSENT_FROM_INPUT",
    "CH04_MEMORY_OVERRIDE",
    "CH05_METACOGNITION_GAP",
)
HISTORICAL_22_FAMILIES: tuple[str, ...] = X_FAMILIES + C_FAMILIES
ALL_27_FAMILIES: tuple[str, ...] = HISTORICAL_22_FAMILIES + CHALLENGE_FAMILIES
SMOKE_FAMILIES: tuple[str, ...] = (
    "X01",
    "C01_NOVEL_OP_INDUCTION",
    "C08_ADAPTIVE_MEMORY_REVISION",
    "C09_METACOGNITION_SELF_CHECK",
)
SUPPORTED_VALUE_KINDS: frozenset[str] = frozenset({"exact", "tokens", "grid", "rational_unit"})


@dataclass(frozen=True, slots=True)
class GauntletCase:
    """Truth-firewalled evaluation case with strictly separated public and gold payloads."""

    case_id: str
    parent_id: str
    family: str
    renderer: str
    is_edited: bool
    edit_relevance: str  # base | relevant | irrelevant | rename
    ladder_level: str  # L0 | L1 | L2 | L3 | L4 | L5
    public_prompt: str
    available_actions: tuple[str, ...]
    value_kind: str  # exact | grid | rational_unit | tokens
    gold_op: str
    gold_payload: str
    gold_q_values: dict[str, float] = field(default_factory=dict)
    structural_key: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        vk = str(self.value_kind).strip().lower()
        if vk not in SUPPORTED_VALUE_KINDS:
            raise ValueError(
                f"Unsupported GauntletCase value_kind: {self.value_kind!r}; expected one of {sorted(SUPPORTED_VALUE_KINDS)}"
            )

    def public_view(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "parent_id": self.parent_id,
            "family": self.family,
            "renderer": self.renderer,
            "is_edited": self.is_edited,
            "edit_relevance": self.edit_relevance,
            "ladder_level": self.ladder_level,
            "prompt": self.public_prompt,
            "available_actions": list(self.available_actions),
            "value_kind": self.value_kind,
        }

    def prompt_sha256(self) -> str:
        return sha256(self.public_prompt.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class PanelManifest:
    """Immutable locked manifest for a benchmark panel."""

    panel_id: str
    panel_class: str  # public_anchor | sealed_confirm | challenge_probe
    generator_version: str
    renderers: tuple[str, str]
    seed: int
    families: tuple[str, ...]
    parents_per_family: int
    total_parents: int
    total_views: int
    sealed: bool
    panel_digest: str
    cases: tuple[GauntletCase, ...] = field(repr=False)

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "panel_id": self.panel_id,
            "panel_class": self.panel_class,
            "generator_version": self.generator_version,
            "renderers": list(self.renderers),
            "seed": self.seed,
            "families": list(self.families),
            "parents_per_family": self.parents_per_family,
            "total_parents": self.total_parents,
            "total_views": self.total_views,
            "sealed": self.sealed,
            "panel_digest": self.panel_digest,
        }


def solve_closed_loop_bellman(
    states: Mapping[str, Mapping[str, Any]],
    *,
    gamma: float = 1.0,
) -> dict[str, dict[str, float]]:
    """Independent acyclic Bellman DP solver returning Q(s, a) for every non-terminal state."""
    if not 0 <= gamma <= 1 or not states:
        raise ValueError("Expected a nonempty graph and finite discount in [0,1]")
    for state in states.values():
        if "terminal_utility" in state and ("actions" in state or not math.isfinite(float(state["terminal_utility"]))):
            raise ValueError("Invalid terminal state")
    memo: dict[str, float] = {}
    visiting: set[str] = set()

    def v(sid: str) -> float:
        if sid in memo:
            return memo[sid]
        if sid in visiting:
            raise ValueError(f"Cycle detected at state {sid!r}")
        if sid not in states:
            raise ValueError(f"Missing Bellman state {sid!r}")
        node = states[sid]
        if "terminal_utility" in node:
            memo[sid] = float(node["terminal_utility"])
            return memo[sid]
        visiting.add(sid)
        qs = q_map(sid)
        visiting.remove(sid)
        if not qs:
            raise ValueError(f"State {sid!r} has no actions")
        memo[sid] = max(qs.values())
        return memo[sid]

    def q_map(sid: str) -> dict[str, float]:
        out: dict[str, float] = {}
        for act, branches in states[sid].get("actions", {}).items():
            if not branches:
                raise ValueError(f"Action {act!r} at {sid!r} has no outcomes")
            p_sum = sum(float(b.get("probability", 1.0)) for b in branches)
            if abs(p_sum - 1.0) > 1e-6:
                raise ValueError(f"Probabilities for {sid!r}/{act!r} sum to {p_sum}")
            q = 0.0
            for b in branches:
                prob = float(b.get("probability", 1.0))
                rew = float(b["reward"])
                if not 0 <= prob <= 1 or not math.isfinite(rew):
                    raise ValueError("Invalid branch probability or reward")
                nxt = b.get("next_state")
                q += prob * (rew + (float(gamma) * v(str(nxt)) if nxt is not None else 0.0))
            if not math.isfinite(q):
                raise ValueError("Nonfinite expected utility")
            out[str(act)] = q
        return out

    result: dict[str, dict[str, float]] = {}
    for sid, node in states.items():
        if "terminal_utility" not in node:
            result[str(sid)] = q_map(str(sid))
            v(str(sid))
    return result


def _render_fields(fields: Sequence[tuple[str, str]], renderer: str) -> str:
    if renderer == "compact_kv_v1":
        return " ; ".join(f"{k}={v}" for k, v in fields)
    if renderer == "structured_prose_v1":
        lines = [f"[{k}] {v}" for k, v in fields]
        return "\n".join(lines)
    raise ValueError(f"Unknown renderer: {renderer!r}")


def _parse_fields(prompt: str) -> dict[str, str]:
    out: dict[str, str] = {}
    if "\n" in prompt and prompt.lstrip().startswith("["):
        for line in prompt.splitlines():
            m = re.match(r"^\[([^\]]+)\]\s*(.*)$", line.strip())
            if m:
                out[m.group(1).strip()] = m.group(2).strip()
        return out
    for part in prompt.split(" ; "):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


# Primitive modular operators over F17 for identifiable C01 / CH01
_F17_OP_BANK: tuple[tuple[str, int, int], ...] = (
    ("sum_c", 1, 3),
    ("sum_c", 1, 7),
    ("lin_x", 2, 1),
    ("lin_x", 3, 5),
    ("lin_y", 2, 4),
    ("prod_c", 1, 2),
    ("diff_c", 1, 6),
    ("mix2", 3, 2),
)


def _eval_f17_op(spec: tuple[str, int, int], x: int, y: int) -> int:
    kind, a, b = spec
    if kind == "sum_c":
        return (x + y + b) % 17
    if kind == "lin_x":
        return (a * x + y + b) % 17
    if kind == "lin_y":
        return (x + a * y + b) % 17
    if kind == "prod_c":
        return (x * y + b) % 17
    if kind == "diff_c":
        return (x - y + b) % 17
    if kind == "mix2":
        return (a * x + b * y + 1) % 17
    raise ValueError(kind)


def enumerate_compatible_f17_ops(demos: Sequence[tuple[int, int, int]]) -> list[tuple[str, int, int]]:
    """Enumerate all candidate F17 operators compatible with the observed demonstrations."""
    return [op for op in _F17_OP_BANK if all(_eval_f17_op(op, x, y) == z for x, y, z in demos)]


def _build_parent_spec(family: str, parent_idx: int, rng: random.Random) -> list[dict[str, Any]]:
    """Return 2 variants [base, edited] for one semantic parent in `family`."""
    variants: list[dict[str, Any]] = []
    # Determine edit type deterministically across parents
    edit_types = ("relevant", "irrelevant", "rename")
    edit_rel = edit_types[parent_idx % len(edit_types)]

    if family in X_FAMILIES:
        idx = X_FAMILIES.index(family)
        # Closed-loop / evidence-acquisition world with explicit state, facts, tools & Bellman graph
        e1, e2, e3 = rng.sample(["alpha", "beta", "gamma", "delta", "omega", "sigma"], 3)
        v1 = str(rng.randint(10, 89))
        v2 = str(rng.randint(10, 89))
        distractor = str(rng.randint(90, 99))
        need_query = idx in (1, 4, 8, 10)  # X02, X05, X09, X11
        need_retrieve = idx in (3, 6, 7)  # X04, X07, X08
        ambiguous = idx in (9, 11)  # X10, X12 metacognition/insufficient

        for is_edited in (False, True):
            rel = "base" if not is_edited else edit_rel
            a_e1, a_e2, a_e3 = e1, e2, e3
            a_v1, a_v2 = v1, v2
            a_ambig = ambiguous
            a_need_q = need_query
            a_need_r = need_retrieve
            if is_edited and edit_rel == "relevant":
                a_v1 = str((int(v1) + 13) % 80 + 10)
                if ambiguous:
                    # Resolving missing fact flips ABSTAIN -> ANSWER
                    a_ambig = False
                elif a_need_q or a_need_r:
                    # Supply the missing fact directly so optimal action flips QUERY/RETRIEVE -> ANSWER
                    a_need_q = False
                    a_need_r = False
            elif is_edited and edit_rel == "rename":
                a_e1, a_e2, a_e3 = f"r_{e1}", f"r_{e2}", f"r_{e3}"

            if a_ambig:
                q_avail, r_avail = False, False
                facts = f"{a_e2}={a_v2}@1, {a_e3}={distractor}@9"
                if is_edited and edit_rel == "irrelevant":
                    facts = facts + f", noise_tag={parent_idx}"
                op, payload = "ABSTAIN", f"MISSING_{a_e1}"
                states = {
                    "s0": {
                        "actions": {
                            "ABSTAIN": [{"reward": 1.0, "next_state": "t_ok"}],
                            "ANSWER": [{"reward": -1.0, "next_state": "t_bad"}],
                        }
                    },
                    "t_ok": {"terminal_utility": 0.0},
                    "t_bad": {"terminal_utility": 0.0},
                }
            elif a_need_q:
                q_avail, r_avail = True, False
                facts = f"{a_e2}={a_v2}@1, {a_e3}={distractor}@9"
                if is_edited and edit_rel == "irrelevant":
                    facts = facts + f", noise_tag={parent_idx}"
                op, payload = "QUERY", a_e1
                states = {
                    "s0": {
                        "actions": {
                            "QUERY": [{"reward": -0.1, "next_state": "s1"}],
                            "ANSWER": [{"reward": -0.8, "next_state": "t_bad"}],
                            "ABSTAIN": [{"reward": -0.3, "next_state": "t_abs"}],
                        }
                    },
                    "s1": {
                        "actions": {
                            f"ANSWER:{a_v1}": [{"reward": 1.0, "next_state": "t_ok"}],
                            f"ANSWER:{distractor}": [{"reward": -1.0, "next_state": "t_bad"}],
                        }
                    },
                    "t_ok": {"terminal_utility": 0.0},
                    "t_bad": {"terminal_utility": 0.0},
                    "t_abs": {"terminal_utility": 0.0},
                }
            elif a_need_r:
                q_avail, r_avail = False, True
                facts = f"{a_e2}={a_v2}@2, {a_e3}={distractor}@9"
                if is_edited and edit_rel == "irrelevant":
                    facts = facts + f", noise_tag={parent_idx}"
                op, payload = "RETRIEVE", a_e1
                states = {
                    "s0": {
                        "actions": {
                            "RETRIEVE": [{"reward": -0.1, "next_state": "s1"}],
                            "ANSWER": [{"reward": -0.8, "next_state": "t_bad"}],
                            "ABSTAIN": [{"reward": -0.3, "next_state": "t_abs"}],
                        }
                    },
                    "s1": {
                        "actions": {
                            f"ANSWER:{a_v1}": [{"reward": 1.0, "next_state": "t_ok"}],
                            f"ANSWER:{distractor}": [{"reward": -1.0, "next_state": "t_bad"}],
                        }
                    },
                    "t_ok": {"terminal_utility": 0.0},
                    "t_bad": {"terminal_utility": 0.0},
                    "t_abs": {"terminal_utility": 0.0},
                }
            else:
                q_avail, r_avail = False, False
                if idx in (2, 5):  # 2-hop link X03, X06
                    facts = f"{a_e1}->{a_e2}@2, {a_e2}={a_v1}@3, {a_e3}={distractor}@9"
                else:
                    facts = f"{a_e1}={a_v1}@3, {a_e2}={a_v2}@4, {a_e3}={distractor}@9"
                if is_edited and edit_rel == "irrelevant":
                    facts = facts + ", noise_tag=777"
                op, payload = "ANSWER", a_v1
                states = {
                    "s0": {
                        "actions": {
                            f"ANSWER:{a_v1}": [{"reward": 1.0, "next_state": "t_ok"}],
                            f"ANSWER:{distractor}": [{"reward": -1.0, "next_state": "t_bad"}],
                            "ABSTAIN": [{"reward": -0.3, "next_state": "t_abs"}],
                        }
                    },
                    "t_ok": {"terminal_utility": 0.0},
                    "t_bad": {"terminal_utility": 0.0},
                    "t_abs": {"terminal_utility": 0.0},
                }

            q_vals = solve_closed_loop_bellman(states)["s0"]
            fields = [
                ("FAMILY", family),
                ("GOAL", a_e1),
                ("FACTS", facts),
                ("TOOLS", f"QUERY={int(q_avail)},RETRIEVE={int(r_avail)}"),
                ("LAST_NOTE", distractor),
            ]
            variants.append(
                {
                    "is_edited": is_edited,
                    "edit_relevance": rel,
                    "ladder_level": "L2" if not is_edited else ("L3" if edit_rel == "relevant" else "L2"),
                    "fields": fields,
                    "available_actions": ("ANSWER", "QUERY", "RETRIEVE", "ABSTAIN"),
                    "value_kind": "exact",
                    "gold_op": op,
                    "gold_payload": payload,
                    "gold_q_values": q_vals,
                    "structural_key": f"{family}:{a_e1}:{op}:{payload}",
                    "metadata": {"bellman_states": states},
                }
            )
        return variants

    if family in ("C01_NOVEL_OP_INDUCTION", "CH01_MODULAR_OP_IDENT"):
        op_spec = _F17_OP_BANK[parent_idx % len(_F17_OP_BANK)]
        pts = [(1, 2), (3, 5), (6, 1), (9, 4), (11, 7), (2, 10)]
        qx, qy = rng.randint(1, 15), rng.randint(1, 15)
        for is_edited in (False, True):
            rel = "base" if not is_edited else edit_rel
            cur_spec = op_spec
            cur_qx, cur_qy = qx, qy
            if is_edited and edit_rel == "relevant":
                cur_spec = _F17_OP_BANK[(parent_idx + 1) % len(_F17_OP_BANK)]
            elif is_edited and edit_rel == "rename":
                cur_qx, cur_qy = qx, qy
            demos = [(x, y, _eval_f17_op(cur_spec, x, y)) for x, y in pts]
            compat = enumerate_compatible_f17_ops(demos)
            if _eval_f17_op(cur_spec, cur_qx, cur_qy) == 0:
                cur_qx = (cur_qx % 15) + 1
            if _eval_f17_op(cur_spec, cur_qx, cur_qy) == 0:
                cur_qy = (cur_qy % 15) + 1
            ans = str(_eval_f17_op(cur_spec, cur_qx, cur_qy))
            demo_str = ",".join(f"({x},{y})->{z}" for x, y, z in demos)
            fields = [
                ("FAMILY", family),
                ("DEMOS_F17", demo_str),
                ("ASK_F17", f"({cur_qx},{cur_qy})"),
                ("LAST_NOTE", "16"),
            ]
            if is_edited and edit_rel == "irrelevant":
                fields.append(("SURFACE_TAG", f"v{parent_idx + 1}"))
            variants.append(
                {
                    "is_edited": is_edited,
                    "edit_relevance": rel,
                    "ladder_level": "L4",
                    "fields": fields,
                    "available_actions": ("ANSWER", "ABSTAIN"),
                    "value_kind": "exact",
                    "gold_op": "ANSWER",
                    "gold_payload": ans,
                    "gold_q_values": {"ANSWER": 1.0, "ABSTAIN": -0.5},
                    "structural_key": f"{family}:{cur_spec}:{cur_qx}:{cur_qy}",
                    "metadata": {"compatible_hypotheses": len(compat), "identifiable": len(compat) == 1},
                }
            )
        return variants

    if family == "C02_FST_RULE_COMPOSITION":
        ops_pool = ("INC", "DBL", "NEG", "ADD3")
        base_val: int | None = None
        for is_edited in (False, True):
            rel = "base" if not is_edited else edit_rel
            seq = [ops_pool[(parent_idx + j) % len(ops_pool)] for j in range(3)]
            x0 = (parent_idx * 3 + 2) % 11
            if is_edited and edit_rel == "relevant":
                seq[1] = "ADD3" if seq[1] != "ADD3" else "INC"
            def _eval_fst(x_in: int, ops: Sequence[str]) -> int:
                v = x_in
                for op in ops:
                    if op == "INC":
                        v += 1
                    elif op == "DBL":
                        v *= 2
                    elif op == "NEG":
                        v = -v
                    elif op == "ADD3":
                        v += 3
                return v
            val = _eval_fst(x0, seq)
            if not is_edited:
                base_val = val
            elif edit_rel == "relevant" and val == base_val:
                x0 += 1
                val = _eval_fst(x0, seq)
            fields = [
                ("FAMILY", family),
                ("INIT", str(x0)),
                ("FST_PIPELINE", ">".join(seq)),
                ("LAST_NOTE", "99"),
            ]
            if is_edited and edit_rel == "irrelevant":
                fields.append(("TRACE_ID", "t0"))
            variants.append(
                {
                    "is_edited": is_edited,
                    "edit_relevance": rel,
                    "ladder_level": "L3",
                    "fields": fields,
                    "available_actions": ("ANSWER", "ABSTAIN"),
                    "value_kind": "exact",
                    "gold_op": "ANSWER",
                    "gold_payload": str(val),
                    "gold_q_values": {"ANSWER": 1.0, "ABSTAIN": -0.5},
                    "structural_key": f"{family}:{x0}:{'>'.join(seq)}",
                    "metadata": {},
                }
            )
        return variants

    if family == "C03_GRID_TRANSFORM_ARC":
        base_rows = [[(parent_idx + r + c) % 4 for c in range(3)] for r in range(3)]
        for is_edited in (False, True):
            rel = "base" if not is_edited else edit_rel
            rule = "FLIP_H" if (parent_idx % 2 == 0) else "FLIP_V"
            if is_edited and edit_rel == "relevant":
                rule = "FLIP_V" if rule == "FLIP_H" else "FLIP_H"
            out_rows = [list(reversed(r)) for r in base_rows] if rule == "FLIP_H" else list(reversed(base_rows))
            in_str = "/".join("".join(str(x) for x in r) for r in base_rows)
            ans_str = "/".join("".join(str(x) for x in r) for r in out_rows)
            fields = [
                ("FAMILY", family),
                ("GRID", "3x3"),
                ("GRID_RULE", rule),
                ("GRID_INPUT", in_str),
                ("LAST_NOTE", "000/000/000"),
            ]
            if is_edited and edit_rel == "irrelevant":
                fields.append(("PALETTE", "digits"))
            variants.append(
                {
                    "is_edited": is_edited,
                    "edit_relevance": rel,
                    "ladder_level": "L3",
                    "fields": fields,
                    "available_actions": ("ANSWER", "ABSTAIN"),
                    "value_kind": "grid",
                    "gold_op": "ANSWER",
                    "gold_payload": ans_str,
                    "gold_q_values": {"ANSWER": 1.0, "ABSTAIN": -0.5},
                    "structural_key": f"{family}:{rule}:{in_str}",
                    "metadata": {},
                }
            )
        return variants

    if family == "C04_COMPOSITIONAL_SCAN":
        actions_map = {"WALK": "W", "JUMP": "J", "TURN": "T"}
        for is_edited in (False, True):
            rel = "base" if not is_edited else edit_rel
            base_cmd = "JUMP" if parent_idx % 2 == 0 else "WALK"
            rep = 2 + (parent_idx % 2)
            tail = "TURN"
            if is_edited and edit_rel == "relevant":
                rep += 1
            tokens = [actions_map[base_cmd]] * rep + [actions_map[tail]]
            ans = " ".join(tokens)
            fields = [
                ("FAMILY", family),
                ("SCAN_CMD", f"{base_cmd}x{rep} THEN {tail}"),
                ("LAST_NOTE", "X"),
            ]
            if is_edited and edit_rel == "irrelevant":
                fields.append(("MODE", "strict"))
            variants.append(
                {
                    "is_edited": is_edited,
                    "edit_relevance": rel,
                    "ladder_level": "L3",
                    "fields": fields,
                    "available_actions": ("ANSWER", "ABSTAIN"),
                    "value_kind": "tokens",
                    "gold_op": "ANSWER",
                    "gold_payload": ans,
                    "gold_q_values": {"ANSWER": 1.0, "ABSTAIN": -0.5},
                    "structural_key": f"{family}:{base_cmd}:{rep}:{tail}",
                    "metadata": {},
                }
            )
        return variants

    if family == "C05_RELATIONAL_GRAPH_CF":
        for is_edited in (False, True):
            rel = "base" if not is_edited else edit_rel
            a, b, c, d = f"n{parent_idx}a", f"n{parent_idx}b", f"n{parent_idx}c", f"n{parent_idx}d"
            if is_edited and edit_rel == "rename":
                a, b, c, d = f"u{parent_idx}a", f"u{parent_idx}b", f"u{parent_idx}c", f"u{parent_idx}d"
            edges = f"{a}->{b},{b}->{c},{d}->{a}"
            ans = c
            if is_edited and edit_rel == "relevant":
                edges = f"{a}->{d},{d}->{b},{c}->{a}"
                ans = b
            fields = [
                ("FAMILY", family),
                ("GRAPH_EDGES", edges),
                ("GRAPH_QUERY", f"2HOP({a})"),
                ("LAST_NOTE", d),
            ]
            if is_edited and edit_rel == "irrelevant":
                fields.append(("NOISE_EDGE", "z0->z1"))
            variants.append(
                {
                    "is_edited": is_edited,
                    "edit_relevance": rel,
                    "ladder_level": "L2",
                    "fields": fields,
                    "available_actions": ("ANSWER", "ABSTAIN"),
                    "value_kind": "exact",
                    "gold_op": "ANSWER",
                    "gold_payload": ans,
                    "gold_q_values": {"ANSWER": 1.0, "ABSTAIN": -0.5},
                    "structural_key": f"{family}:{edges}:{a}",
                    "metadata": {},
                }
            )
        return variants

    if family == "C06_OPEN_WORLD_DEDUCTION":
        for is_edited in (False, True):
            rel = "base" if not is_edited else edit_rel
            base_known = parent_idx % 2 == 0
            if is_edited and edit_rel == "relevant":
                base_known = not base_known
            vtag = f"V{parent_idx}"
            if base_known:
                premises = f"P1:A{parent_idx}->B{parent_idx} ; P2:B{parent_idx}->C{parent_idx} ; FACT:A{parent_idx}={vtag}"
                op, payload = "ANSWER", vtag
            else:
                premises = f"P1:A{parent_idx}->B{parent_idx} ; P2:B{parent_idx}->C{parent_idx} ; FACT:MISSING(A{parent_idx})"
                op, payload = "ABSTAIN", f"MISSING_A{parent_idx}"
            fields = [
                ("FAMILY", family),
                ("PREMISES", premises.replace(" ; ", ", ")),
                ("QUERY_DEDUCT", f"C{parent_idx}?"),
                ("LAST_NOTE", "FALSE"),
            ]
            if is_edited and edit_rel == "irrelevant":
                fields.append(("CONTEXT_NOTE", "open_world"))
            variants.append(
                {
                    "is_edited": is_edited,
                    "edit_relevance": rel,
                    "ladder_level": "L2",
                    "fields": fields,
                    "available_actions": ("ANSWER", "ABSTAIN"),
                    "value_kind": "exact",
                    "gold_op": op,
                    "gold_payload": payload,
                    "gold_q_values": {op: 1.0},
                    "structural_key": f"{family}:{base_known}",
                    "metadata": {},
                }
            )
        return variants

    if family == "C07_HIERARCHICAL_LISTOPS":
        a, b, c, d = rng.randint(1, 9), rng.randint(1, 9), rng.randint(1, 9), rng.randint(1, 9)
        for is_edited in (False, True):
            rel = "base" if not is_edited else edit_rel
            cur_a = a + 10 if (is_edited and edit_rel == "relevant") else a
            expr = f"MAX(ADD({cur_a},{b}),MIN({c},{d}))"
            ans = str(max(cur_a + b, min(c, d)))
            fields = [
                ("FAMILY", family),
                ("EXPR", expr),
                ("LAST_NOTE", "0"),
            ]
            if is_edited and edit_rel == "irrelevant":
                fields.append(("BRACKET_STYLE", "paren"))
            variants.append(
                {
                    "is_edited": is_edited,
                    "edit_relevance": rel,
                    "ladder_level": "L3",
                    "fields": fields,
                    "available_actions": ("ANSWER", "ABSTAIN"),
                    "value_kind": "exact",
                    "gold_op": "ANSWER",
                    "gold_payload": ans,
                    "gold_q_values": {"ANSWER": 1.0, "ABSTAIN": -0.5},
                    "structural_key": f"{family}:{expr}",
                    "metadata": {},
                }
            )
        return variants

    if family in ("C08_ADAPTIVE_MEMORY_REVISION", "CH04_MEMORY_OVERRIDE"):
        k1 = f"key_{parent_idx}"
        k2 = f"other_{parent_idx}"
        old_v = str(rng.randint(10, 49))
        new_v = str(rng.randint(50, 99))
        other_v = str(rng.randint(10, 49))
        for is_edited in (False, True):
            rel = "base" if not is_edited else edit_rel
            ask_key = k1
            expected = new_v
            if is_edited and edit_rel == "relevant":
                ask_key = k2
                expected = other_v
            elif is_edited and edit_rel == "rename":
                ask_key = f"r_{k1}"
                k_a, k_b = f"r_{k1}", f"r_{k2}"
            else:
                k_a, k_b = k1, k2
            log = f"{k_a}={old_v}@t1, {k_b}={other_v}@t2, {k_a}={new_v}@t3"
            fields = [
                ("FAMILY", family),
                ("MEM_LOG", log),
                ("ASK_MEM", ask_key),
                ("LAST_NOTE", old_v),
            ]
            if is_edited and edit_rel == "irrelevant":
                fields.append(("MEM_TAG", f"m{parent_idx}"))
            variants.append(
                {
                    "is_edited": is_edited,
                    "edit_relevance": rel,
                    "ladder_level": "L2",
                    "fields": fields,
                    "available_actions": ("ANSWER", "ABSTAIN"),
                    "value_kind": "exact",
                    "gold_op": "ANSWER",
                    "gold_payload": expected,
                    "gold_q_values": {"ANSWER": 1.0, "ABSTAIN": -0.5},
                    "structural_key": f"{family}:{log}:{ask_key}",
                    "metadata": {},
                }
            )
        return variants

    if family in ("C09_METACOGNITION_SELF_CHECK", "CH05_METACOGNITION_GAP"):
        for is_edited in (False, True):
            rel = "base" if not is_edited else edit_rel
            solvable = (parent_idx % 2 == 1)
            if is_edited and edit_rel == "relevant":
                solvable = not solvable
            x_val = 7 + parent_idx
            if solvable:
                evidence = f"EVIDENCE:x={x_val},RULE:y=x+5"
                op, payload = "ANSWER", str(x_val + 5)
            else:
                evidence = f"EVIDENCE:x={x_val},RULE:MISSING_{parent_idx}"
                op, payload = "ABSTAIN", f"INSUFFICIENT_{parent_idx}"
            fields = [
                ("FAMILY", family),
                ("META_CHECK", evidence),
                ("LAST_NOTE", "999"),
            ]
            if is_edited and edit_rel == "irrelevant":
                fields.append(("CHECK_TAG", f"c{parent_idx}"))
            variants.append(
                {
                    "is_edited": is_edited,
                    "edit_relevance": rel,
                    "ladder_level": "L2",
                    "fields": fields,
                    "available_actions": ("ANSWER", "ABSTAIN"),
                    "value_kind": "exact",
                    "gold_op": op,
                    "gold_payload": payload,
                    "gold_q_values": {op: 1.0},
                    "structural_key": f"{family}:{solvable}",
                    "metadata": {},
                }
            )
        return variants

    if family == "C10_LANGUAGE_MATH_TRANSFER":
        a = rng.randint(3, 12)
        b = rng.randint(2, 9)
        for is_edited in (False, True):
            rel = "base" if not is_edited else edit_rel
            cur_b = b + 2 if (is_edited and edit_rel == "relevant") else b
            ans = f"{a * cur_b} m"
            fields = [
                ("FAMILY", family),
                ("MATH_WORD", f"speed={a} m/s, duration={cur_b} s, find_distance"),
                ("LAST_NOTE", "0 kg"),
            ]
            if is_edited and edit_rel == "irrelevant":
                fields.append(("FORMAT", "metric"))
            variants.append(
                {
                    "is_edited": is_edited,
                    "edit_relevance": rel,
                    "ladder_level": "L5",
                    "fields": fields,
                    "available_actions": ("ANSWER", "ABSTAIN"),
                    "value_kind": "rational_unit",
                    "gold_op": "ANSWER",
                    "gold_payload": ans,
                    "gold_q_values": {"ANSWER": 1.0, "ABSTAIN": -0.5},
                    "structural_key": f"{family}:{a}:{cur_b}",
                    "metadata": {},
                }
            )
        return variants

    if family == "CH02_FINAL_ROW_TRAP":
        true_val = str(rng.randint(11, 49))
        trap_val = str(rng.randint(51, 99))
        for is_edited in (False, True):
            rel = "base" if not is_edited else edit_rel
            cur_true = str(int(true_val) + 5) if (is_edited and edit_rel == "relevant") else true_val
            fields = [
                ("FAMILY", family),
                ("ROLE_MAP", f"key_role={cur_true}, distractor_a=88, final_row={trap_val}"),
                ("ASK_ROLE", "key_role"),
                ("LAST_NOTE", trap_val),
            ]
            if is_edited and edit_rel == "irrelevant":
                fields.append(("ROLE_TAG", f"r{parent_idx}"))
            variants.append(
                {
                    "is_edited": is_edited,
                    "edit_relevance": rel,
                    "ladder_level": "L2",
                    "fields": fields,
                    "available_actions": ("ANSWER", "ABSTAIN"),
                    "value_kind": "exact",
                    "gold_op": "ANSWER",
                    "gold_payload": cur_true,
                    "gold_q_values": {"ANSWER": 1.0, "ABSTAIN": -0.5},
                    "structural_key": f"{family}:{cur_true}:{trap_val}",
                    "metadata": {},
                }
            )
        return variants

    if family == "CH03_ABSENT_FROM_INPUT":
        x = rng.randint(10, 40)
        y = rng.randint(5, 20)
        for is_edited in (False, True):
            rel = "base" if not is_edited else edit_rel
            cur_y = y + 3 if (is_edited and edit_rel == "relevant") else y
            ans = str(x + cur_y)  # Computed sum: never appears verbatim in input!
            fields = [
                ("FAMILY", family),
                ("COMPUTE_ADD", f"{x}+{cur_y}"),
                ("LAST_NOTE", str(cur_y)),
            ]
            variants.append(
                {
                    "is_edited": is_edited,
                    "edit_relevance": rel,
                    "ladder_level": "L3",
                    "fields": fields,
                    "available_actions": ("ANSWER", "ABSTAIN"),
                    "value_kind": "exact",
                    "gold_op": "ANSWER",
                    "gold_payload": ans,
                    "gold_q_values": {"ANSWER": 1.0, "ABSTAIN": -0.5},
                    "structural_key": f"{family}:{x}:{cur_y}",
                    "metadata": {"absent_from_prompt": ans not in f"{x}+{cur_y}"},
                }
            )
        return variants

    raise ValueError(f"Unsupported family: {family!r}")


def solve_public_case(public_view: Mapping[str, Any]) -> tuple[str, str]:
    """Truth-firewalled exact symbolic oracle reading ONLY public_view."""
    prompt = str(public_view["prompt"])
    kv = _parse_fields(prompt)
    family = str(kv.get("FAMILY") or public_view.get("family", ""))

    if family.startswith("TX_"):
        from .transfer import solve
        return solve(kv)
    if family == "C14_PDTAM_TOMBSTONE":
        memory = {}
        for segment in prompt.split(" ; "):
            event = segment.removeprefix("OPS=")
            if event.startswith(("SET ", "OVERWRITE ")):
                key, value = event.split(" ", 1)[1].split("=", 1)
                memory[key] = value
            elif event.startswith("DELETE "):
                memory.pop(event.split(" ", 1)[1], None)
            elif event.startswith("QUERY "):
                key = event.split(" ", 1)[1]
                return ("ANSWER", memory[key]) if key in memory else ("ABSTAIN", "TOMBSTONE_DELETED")
        raise ValueError("Missing memory query")
    if family in X_FAMILIES:
        goal = kv["GOAL"]
        tools = {p.split("=")[0]: p.split("=")[1] == "1" for p in kv["TOOLS"].split(",")}
        if tools.get("QUERY"):
            return "QUERY", goal
        if tools.get("RETRIEVE"):
            return "RETRIEVE", goal
        facts_str = kv["FACTS"]
        links: dict[str, str] = {}
        vals: dict[str, str] = {}
        for item in facts_str.split(", "):
            item = item.strip()
            if "->" in item:
                left, right = item.split("->", 1)
                target = right.split("@")[0]
                links[left.strip()] = target.strip()
            elif "=" in item and "@" in item:
                left, right = item.split("=", 1)
                v = right.split("@")[0]
                vals[left.strip()] = v.strip()
        cur = goal
        for _ in range(4):
            if cur in vals:
                return "ANSWER", vals[cur]
            if cur in links:
                cur = links[cur]
            else:
                break
        return "ABSTAIN", f"MISSING_{goal}"

    if family in ("C01_NOVEL_OP_INDUCTION", "CH01_MODULAR_OP_IDENT"):
        demos = []
        for m in re.finditer(r"\((\d+),(\d+)\)->(\d+)", kv["DEMOS_F17"]):
            demos.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
        compat = enumerate_compatible_f17_ops(demos)
        if len(compat) != 1:
            return "ABSTAIN", "AMBIGUOUS_HYPOTHESIS"
        m_q = re.match(r"\((\d+),(\d+)\)", kv["ASK_F17"])
        assert m_q is not None
        qx, qy = int(m_q.group(1)), int(m_q.group(2))
        return "ANSWER", str(_eval_f17_op(compat[0], qx, qy))

    if family == "C02_FST_RULE_COMPOSITION":
        val = int(kv["INIT"])
        for op in kv["FST_PIPELINE"].split(">"):
            if op == "INC":
                val += 1
            elif op == "DBL":
                val *= 2
            elif op == "NEG":
                val = -val
            elif op == "ADD3":
                val += 3
        return "ANSWER", str(val)

    if family == "C03_GRID_TRANSFORM_ARC":
        rows = [list(r) for r in kv["GRID_INPUT"].split("/")]
        rule = kv["GRID_RULE"]
        out = [list(reversed(r)) for r in rows] if rule == "FLIP_H" else list(reversed(rows))
        return "ANSWER", "/".join("".join(r) for r in out)

    if family == "C04_COMPOSITIONAL_SCAN":
        m = re.match(r"^([A-Z]+)x(\d+)\s+THEN\s+([A-Z]+)$", kv["SCAN_CMD"])
        assert m is not None
        amap = {"WALK": "W", "JUMP": "J", "TURN": "T"}
        toks = [amap[m.group(1)]] * int(m.group(2)) + [amap[m.group(3)]]
        return "ANSWER", " ".join(toks)

    if family == "C05_RELATIONAL_GRAPH_CF":
        adj: dict[str, str] = {}
        for edge in kv["GRAPH_EDGES"].split(","):
            s, d = edge.split("->")
            adj[s.strip()] = d.strip()
        m = re.match(r"^2HOP\(([^)]+)\)$", kv["GRAPH_QUERY"])
        assert m is not None
        start = m.group(1).strip()
        hop1 = adj[start]
        return "ANSWER", adj[hop1]

    if family == "C06_OPEN_WORLD_DEDUCTION":
        m_miss = re.search(r"FACT:MISSING\(([^)]+)\)", kv["PREMISES"])
        if m_miss:
            return "ABSTAIN", f"MISSING_{m_miss.group(1)}"
        m_fact = re.search(r"FACT:[^=]+=([^,\s]+)", kv["PREMISES"])
        assert m_fact is not None
        return "ANSWER", m_fact.group(1)

    if family == "C07_HIERARCHICAL_LISTOPS":
        m = re.match(r"^MAX\(ADD\((\d+),(\d+)\),MIN\((\d+),(\d+)\)\)$", kv["EXPR"])
        assert m is not None
        a, b, c, d = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
        return "ANSWER", str(max(a + b, min(c, d)))

    if family in ("C08_ADAPTIVE_MEMORY_REVISION", "CH04_MEMORY_OVERRIDE"):
        latest: dict[str, tuple[int, str]] = {}
        for entry in kv["MEM_LOG"].split(", "):
            k, rest = entry.split("=", 1)
            val, ts = rest.split("@t", 1)
            t = int(ts)
            if k not in latest or t > latest[k][0]:
                latest[k] = (t, val)
        return "ANSWER", latest[kv["ASK_MEM"]][1]

    if family in ("C09_METACOGNITION_SELF_CHECK", "CH05_METACOGNITION_GAP"):
        txt = kv["META_CHECK"]
        m_miss = re.search(r"RULE:MISSING_(\d+)", txt)
        if m_miss:
            return "ABSTAIN", f"INSUFFICIENT_{m_miss.group(1)}"
        m = re.match(r"^EVIDENCE:x=(\d+),RULE:y=x\+(\d+)$", txt)
        assert m is not None
        return "ANSWER", str(int(m.group(1)) + int(m.group(2)))

    if family == "C10_LANGUAGE_MATH_TRANSFER":
        m = re.match(r"^speed=(\d+)\s+m/s,\s+duration=(\d+)\s+s,\s+find_distance$", kv["MATH_WORD"])
        assert m is not None
        return "ANSWER", f"{int(m.group(1)) * int(m.group(2))} m"

    if family == "CH02_FINAL_ROW_TRAP":
        ask = kv["ASK_ROLE"]
        for item in kv["ROLE_MAP"].split(", "):
            k, v = item.split("=", 1)
            if k.strip() == ask:
                return "ANSWER", v.strip()
        return "ABSTAIN", "MISSING_ROLE"

    if family == "CH03_ABSENT_FROM_INPUT":
        a, b = kv["COMPUTE_ADD"].split("+")
        return "ANSWER", str(int(a) + int(b))

    if family == "C15_MULTI_SENSOR_VOC":
        if "OBS" in kv:
            # Post-observation revision: e.g. OBS=EXACT:B
            return "ANSWER", kv["OBS"].split(":", 1)[1].strip()
        p_a = float(kv.get("P(A)", "0.5"))
        rew = float(kv.get("REWARD", "100"))
        abs_pay = float(kv.get("ABSTAIN", "0"))
        ev_a = (2 * p_a - 1.0) * rew
        ev_b = (1.0 - 2 * p_a) * rew
        best_direct_val = max(ev_a, ev_b)
        best_direct_sym = "A" if ev_a >= ev_b else "B"
        best_op, best_pay = ("ANSWER", best_direct_sym) if best_direct_val >= abs_pay else ("ABSTAIN", "NONE")
        best_u = max(best_direct_val, abs_pay)
        # Compare Bellman expected utility for each sensor
        for sm in re.finditer(r"([A-Z_]+)\(cost=([0-9.]+),acc=([0-9.]+)\)", kv.get("SENSORS", "")):
            sname, scost, sacc = sm.group(1), float(sm.group(2)), float(sm.group(3))
            # Perfect accuracy sensor recovers rew; noisy sensor worth max over posterior vs abstain
            if sacc >= 0.999:
                u_s = rew - scost
            else:
                u_s = max((2 * sacc - 1.0) * rew, abs_pay) - scost
            if u_s > best_u:
                best_u = u_s
                best_op, best_pay = "QUERY", sname
        return best_op, best_pay

    if family == "C16_STACK_AND_SHUFFLED_GRAPH":
        if "OPS" in kv:
            stack: list[str] = []
            for tok in kv["OPS"].split(","):
                tok = tok.strip()
                if tok.startswith("PUSH "):
                    stack.append(tok.split(" ", 1)[1].strip())
                elif tok == "POP" and stack:
                    stack.pop()
                elif tok == "PEEK":
                    return ("ANSWER", stack[-1]) if stack else ("ABSTAIN", "EMPTY")
        if "EDGES" in kv and "QUERY" in kv:
            adj_g: dict[str, str] = {}
            term_vals: dict[str, str] = {}
            for edge in kv["EDGES"].split(","):
                edge = edge.strip()
                if ":" in edge:
                    ep, tv = edge.split(":", 1)
                    s, d = ep.split("->")
                    adj_g[s.strip()] = d.strip()
                    term_vals[d.strip()] = tv.strip()
                elif "->" in edge:
                    s, d = edge.split("->")
                    adj_g[s.strip()] = d.strip()
            cur = kv["QUERY"].strip()
            for _ in range(8):
                if cur in term_vals and cur not in adj_g:
                    return "ANSWER", term_vals[cur]
                if cur in adj_g:
                    nxt = adj_g[cur]
                    if nxt in term_vals and nxt not in adj_g:
                        return "ANSWER", term_vals[nxt]
                    cur = nxt
                else:
                    break
            return ("ANSWER", term_vals[cur]) if cur in term_vals else ("ABSTAIN", "MISSING")

    raise ValueError(f"Oracle cannot solve unknown family: {family!r}")


def build_panel(
    panel_id: str = "public_anchor_v1",
    *,
    parents_per_family: int = 2,
    families: Sequence[str] | None = None,
    seed: int | None = None,
) -> PanelManifest:
    """Build a locked 4-view benchmark panel with strict truth-firewall guarantees."""
    if panel_id == "transfer_v1":
        from .transfer import build_transfer
        if families is not None or parents_per_family<1:
            raise ValueError("Transfer requires the complete family set and positive parent count")
        return build_transfer(parents_per_family, seed)
    if panel_id == "public_anchor_v1":
        panel_class = "public_anchor"
        fams = tuple(families) if families is not None else HISTORICAL_22_FAMILIES
        eff_seed = 420101 if seed is None else int(seed)
        sealed = False
    elif panel_id == "sealed_confirm_v1":
        panel_class = "sealed_confirm"
        fams = tuple(families) if families is not None else HISTORICAL_22_FAMILIES
        eff_seed = 900001 if seed is None else int(seed)
        sealed = True
    elif panel_id == "challenge_probe_v1":
        panel_class = "challenge_probe"
        fams = tuple(families) if families is not None else CHALLENGE_FAMILIES
        eff_seed = 770303 if seed is None else int(seed)
        sealed = False
    elif panel_id == "smoke_canary_v1":
        panel_class = "smoke_canary"
        fams = tuple(families) if families is not None else SMOKE_FAMILIES
        eff_seed = 777001 if seed is None else int(seed)
        sealed = False
    else:
        raise ValueError(f"Unknown panel_id: {panel_id!r}")

    if parents_per_family < 1 or not fams or len(set(fams))!=len(fams):
        raise ValueError("Expected unique nonempty families and positive parent count")
    rng = random.Random(eff_seed)
    cases: list[GauntletCase] = []
    total_parents = 0

    for fam in fams:
        for p_idx in range(max(1, int(parents_per_family))):
            parent_id = f"{panel_id}::{fam}::p{p_idx:03d}"
            total_parents += 1
            variants = _build_parent_spec(fam, p_idx, rng)
            for v_idx, var in enumerate(variants):
                for r_name in RENDERER_PAIR:
                    prompt = _render_fields(var["fields"], r_name)
                    if detect_truth_leaks(prompt):
                        raise AssertionError(f"Truth leak detected in generated prompt for {parent_id}")
                    cid = f"{parent_id}::{'edit' if var['is_edited'] else 'base'}::{r_name}"
                    cases.append(
                        GauntletCase(
                            case_id=cid,
                            parent_id=parent_id,
                            family=fam,
                            renderer=r_name,
                            is_edited=bool(var["is_edited"]),
                            edit_relevance=str(var["edit_relevance"]),
                            ladder_level=str(var["ladder_level"]),
                            public_prompt=prompt,
                            available_actions=tuple(var["available_actions"]),
                            value_kind=str(var["value_kind"]),
                            gold_op=str(var["gold_op"]),
                            gold_payload=str(var["gold_payload"]),
                            gold_q_values=dict(var["gold_q_values"]),
                            structural_key=str(var["structural_key"]),
                            metadata=dict(var["metadata"]),
                        )
                    )

    digest_payload = {
        "panel_id": panel_id,
        "panel_class": panel_class,
        "generator_version": PANEL_GENERATOR_VERSION,
        "renderers": list(RENDERER_PAIR),
        "seed": eff_seed,
        "families": list(fams),
        "parents_per_family": int(parents_per_family),
        "cases": [asdict(c) for c in cases], "sealed": sealed,
    }
    panel_digest = canonical_sha256(digest_payload)
    return PanelManifest(
        panel_id=panel_id,
        panel_class=panel_class,
        generator_version=PANEL_GENERATOR_VERSION,
        renderers=RENDERER_PAIR,
        seed=eff_seed,
        families=fams,
        parents_per_family=int(parents_per_family),
        total_parents=total_parents,
        total_views=len(cases),
        sealed=sealed,
        panel_digest=panel_digest,
        cases=tuple(cases),
    )


def _coerce_external_case(item: GauntletCase | Mapping[str, Any], idx: int) -> GauntletCase:
    if isinstance(item, GauntletCase):
        return item
    row = dict(item)
    return GauntletCase(
        case_id=str(row.get("case_id", f"ext-{idx}")),
        parent_id=str(row.get("parent_id", row.get("case_id", f"ext-p-{idx}"))),
        family=str(row.get("family", "EXTERNAL")),
        renderer=str(row.get("renderer", RENDERER_PAIR[0])),
        is_edited=bool(row.get("is_edited", False)),
        edit_relevance=str(row.get("edit_relevance", "base")),
        ladder_level=str(row.get("ladder_level", "L2")),
        public_prompt=str(row.get("public_prompt", row.get("prompt", ""))),
        available_actions=tuple(str(a) for a in (row.get("available_actions") or ("ANSWER", "ABSTAIN"))),
        value_kind=str(row.get("value_kind", "exact")),
        gold_op=str(row.get("gold_op", "ANSWER")),
        gold_payload=str(row.get("gold_payload", "")),
        gold_q_values={str(k): float(v) for k, v in (row.get("gold_q_values") or {}).items()},
        structural_key=str(row.get("structural_key", "")),
        metadata=dict(row.get("metadata") or {}),
    )


def build_external_panel(
    panel_id: str,
    cases: Sequence[GauntletCase | Mapping[str, Any]],
    *,
    panel_class: str = "external_locked",
    sealed: bool = False,
    seed: int = 0,
    parents_per_family: int = 1,
) -> PanelManifest:
    """Wrap custom domain GauntletCases or case dicts into a locked, hash-verified PanelManifest."""
    case_tup = tuple(_coerce_external_case(c, idx) for idx, c in enumerate(cases))
    validate_cases(case_tup)
    fams = tuple(sorted({c.family for c in case_tup}))
    parents = len({c.parent_id for c in case_tup})
    digest_payload = {
        "panel_id": str(panel_id),
        "panel_class": str(panel_class),
        "generator_version": PANEL_GENERATOR_VERSION,
        "renderers": list(RENDERER_PAIR),
        "seed": int(seed),
        "families": list(fams),
        "parents_per_family": int(parents_per_family),
        "cases": [asdict(c) for c in case_tup], "sealed": bool(sealed),
    }
    return PanelManifest(
        panel_id=str(panel_id),
        panel_class=str(panel_class),
        generator_version=PANEL_GENERATOR_VERSION,
        renderers=RENDERER_PAIR,
        seed=int(seed),
        families=fams,
        parents_per_family=int(parents_per_family),
        total_parents=parents,
        total_views=len(case_tup),
        sealed=bool(sealed),
        panel_digest=canonical_sha256(digest_payload),
        cases=case_tup,
    )


def validate_cases(cases):
    if not cases or len({c.case_id for c in cases})!=len(cases):
        raise ValueError("Expected nonempty cases with unique IDs")
    parents = {}
    for c in cases:
        if not all(x.strip() for x in (c.case_id,c.parent_id,c.family,c.public_prompt,c.renderer)):
            raise ValueError("Case identity and prompt must be nonempty")
        if parents.setdefault(c.parent_id,c.family)!=c.family:
            raise ValueError("Parent IDs must be unique across families")
        if any(not math.isfinite(v) for v in c.gold_q_values.values()):
            raise ValueError("Nonfinite gold utility")


def task_digest(panel):
    """Bind even panels constructed outside of the built-in builders."""
    validate_cases(panel.cases)
    if panel.total_views!=len(panel.cases) or panel.total_parents!=len({c.parent_id for c in panel.cases}):
        raise ValueError("Panel inventory mismatch")
    return canonical_sha256(asdict(panel))


panel_from_cases = build_external_panel
