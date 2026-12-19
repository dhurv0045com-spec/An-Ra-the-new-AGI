"""Level-8 exact typed grammar scoring, batched generation, candidate batching, caching & sharded eval."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from fractions import Fraction
from hashlib import sha256
import json
import operator
from pathlib import Path
import re
import time
from typing import Any, Callable, Mapping, Sequence

import torch

from anra_v5.elendril.representation import SpecialToken, UTF8

from .archives import win_long_path
from .contracts import UniversalAction, UniversalObservation
from .execution import write_json_safe

_ALLOWED_DEFAULT_OPS: tuple[str, ...] = ("ANSWER", "ABSTAIN", "QUERY", "RETRIEVE")
_RATIONAL_UNIT_RE = re.compile(
    r"^\s*([+-]?(?:\d+/\d+|\d*\.\d+|\d+\.\d*|\d+))(?:\s+(.*)|\s*([A-Za-z%°µμ$€£].*))?\s*$"
)
_MAX_BYTES_RE = re.compile(r"\bMAX_BYTES\s*[:=]\s*(\d+)\b", re.IGNORECASE)
_GRID_DIM_RE = re.compile(r"\bGRID\s*[:=]\s*(\d+)\s*[xX×]\s*(\d+)\b")
_ARC_QUERY_RE = re.compile(r"Q:([0-9/]+)->\?")


def _strip_eos_markers(text: str) -> str:
    s = str(text).strip()
    changed = True
    while changed:
        changed = False
        for marker in ("<EOS>", "\x02", "\x00"):
            if s.endswith(marker):
                s = s[: -len(marker)].rstrip()
                changed = True
    return s


def parse_typed_output_envelope(
    raw_output: str,
    *,
    allowed_ops: Sequence[str] = _ALLOWED_DEFAULT_OPS,
    require_explicit_op: bool = True,
) -> dict[str, Any]:
    """Parse strict `OP:PAYLOAD` typed envelopes (`ANSWER:...`, `ABSTAIN[:reason]`, `QUERY`, `RETRIEVE`)."""

    allowed_set = {str(op).strip().upper() for op in allowed_ops if str(op).strip()}
    clean = _strip_eos_markers(raw_output)
    if not clean:
        return {
            "valid": False,
            "op": None,
            "payload": "",
            "has_explicit_op": False,
            "clean_text": "",
            "error_code": "EMPTY_OUTPUT",
        }

    if ":" in clean:
        raw_op, raw_payload = clean.split(":", 1)
        op = raw_op.strip().upper()
        payload = raw_payload.strip()
        if op not in allowed_set:
            return {
                "valid": False,
                "op": op or None,
                "payload": payload,
                "has_explicit_op": True,
                "clean_text": clean,
                "error_code": f"UNKNOWN_OP:{op or 'EMPTY'}",
            }
        if op == "ANSWER" and not payload:
            return {
                "valid": False,
                "op": op,
                "payload": "",
                "has_explicit_op": True,
                "clean_text": clean,
                "error_code": "EMPTY_ANSWER_PAYLOAD",
            }
        return {
            "valid": True,
            "op": op,
            "payload": payload,
            "has_explicit_op": True,
            "clean_text": clean,
            "error_code": None,
        }

    cand_op = clean.upper()
    if cand_op in allowed_set and cand_op in ("ABSTAIN", "QUERY", "RETRIEVE"):
        return {
            "valid": True,
            "op": cand_op,
            "payload": "",
            "has_explicit_op": True,
            "clean_text": clean,
            "error_code": None,
        }

    if require_explicit_op:
        return {
            "valid": False,
            "op": None,
            "payload": clean,
            "has_explicit_op": False,
            "clean_text": clean,
            "error_code": "MISSING_TYPED_OP_ENVELOPE",
        }

    if "ANSWER" not in allowed_set:
        return {
            "valid": False,
            "op": None,
            "payload": clean,
            "has_explicit_op": False,
            "clean_text": clean,
            "error_code": "ANSWER_OP_NOT_ALLOWED",
        }

    return {
        "valid": True,
        "op": "ANSWER",
        "payload": clean,
        "has_explicit_op": False,
        "clean_text": clean,
        "error_code": None,
    }


def infer_public_byte_bound(
    prompt: str,
    *,
    custom_bound_fn: Callable[[str], int] | None = None,
    default_bound: int = 64,
    min_bound: int = 16,
    max_bound: int = 512,
) -> int:
    """Compute a deterministic UTF-8 byte generation ceiling strictly from public prompt structure."""

    lo = int(min_bound)
    hi = max(lo, int(max_bound))
    p = str(prompt)
    if custom_bound_fn is not None:
        val = int(custom_bound_fn(p))
        return max(lo, min(hi, val))

    m_max = _MAX_BYTES_RE.search(p)
    if m_max:
        return max(lo, min(hi, int(m_max.group(1))))

    m_grid = _GRID_DIM_RE.search(p)
    if m_grid:
        rows = max(1, int(m_grid.group(1)))
        cols = max(1, int(m_grid.group(2)))
        return max(lo, min(hi, rows * (cols + 1) + 16))

    m_arc = _ARC_QUERY_RE.search(p)
    if m_arc:
        rows = m_arc.group(1).split("/")
        r_cnt = len(rows)
        c_cnt = max((len(r) for r in rows), default=3)
        dim = max(r_cnt, c_cnt, 3)
        return max(lo, min(hi, dim * (dim + 1) + 20))

    return max(lo, min(hi, int(default_bound)))


def normalize_typed_value(
    text: str,
    *,
    value_kind: str = "exact",
    require_unit_match: bool = True,
) -> dict[str, Any]:
    """Normalize exact string, grid, rational+unit, or token-sequence outputs without lossy mod-16 hashing."""

    vk = str(value_kind).strip().lower()
    raw = str(text).strip()
    if not raw:
        return {
            "valid": False,
            "value_kind": vk,
            "canonical": "",
            "fraction": None,
            "unit": None,
            "shape": None,
            "error_code": "EMPTY_VALUE",
        }

    if vk == "exact":
        return {
            "valid": True,
            "value_kind": "exact",
            "canonical": raw,
            "fraction": None,
            "unit": None,
            "shape": None,
            "error_code": None,
        }

    if vk == "tokens":
        canon = " ".join(raw.split())
        return {
            "valid": bool(canon),
            "value_kind": "tokens",
            "canonical": canon,
            "fraction": None,
            "unit": None,
            "shape": (len(canon.split()),),
            "error_code": None,
        }

    if vk == "grid":
        raw_rows = [part.strip() for part in raw.split("/")]
        if not raw_rows or any(not r for r in raw_rows):
            return {
                "valid": False,
                "value_kind": "grid",
                "canonical": raw,
                "fraction": None,
                "unit": None,
                "shape": None,
                "error_code": "EMPTY_GRID_ROW",
            }
        norm_rows: list[str] = []
        col_counts: set[int] = set()
        for r in raw_rows:
            if any(ch.isspace() for ch in r):
                cells = r.split()
                norm_rows.append(" ".join(cells))
                col_counts.add(len(cells))
            else:
                norm_rows.append(r)
                col_counts.add(len(r))
        if len(col_counts) != 1:
            return {
                "valid": False,
                "value_kind": "grid",
                "canonical": "/".join(norm_rows),
                "fraction": None,
                "unit": None,
                "shape": None,
                "error_code": "JAGGED_GRID",
            }
        cols = next(iter(col_counts))
        return {
            "valid": True,
            "value_kind": "grid",
            "canonical": "/".join(norm_rows),
            "fraction": None,
            "unit": None,
            "shape": (len(norm_rows), cols),
            "error_code": None,
        }

    if vk == "rational_unit":
        m = _RATIONAL_UNIT_RE.fullmatch(raw)
        if not m:
            return {
                "valid": False,
                "value_kind": "rational_unit",
                "canonical": raw,
                "fraction": None,
                "unit": None,
                "shape": None,
                "error_code": "INVALID_RATIONAL_UNIT",
            }
        num_str = m.group(1)
        unit_str = " ".join((m.group(2) or m.group(3) or "").strip().lower().split())
        try:
            frac = Fraction(num_str)
        except (ValueError, ZeroDivisionError):
            return {
                "valid": False,
                "value_kind": "rational_unit",
                "canonical": raw,
                "fraction": None,
                "unit": None,
                "shape": None,
                "error_code": "INVALID_RATIONAL_UNIT",
            }
        if require_unit_match is False and not unit_str:
            unit_str = ""
        val_str = f"{frac.numerator}" if frac.denominator == 1 else f"{frac.numerator}/{frac.denominator}"
        canon = f"{val_str} {unit_str}".strip()
        return {
            "valid": True,
            "value_kind": "rational_unit",
            "canonical": canon,
            "fraction": frac,
            "unit": unit_str,
            "shape": None,
            "error_code": None,
        }

    raise ValueError(f"unsupported value_kind: {value_kind!r}")


def score_typed_output(
    prompt: str,
    raw_output: str,
    *,
    expected_op: str = "ANSWER",
    expected_payload: str | None = None,
    value_kind: str = "exact",
    max_new_bytes: int | None = None,
    bound_fn: Callable[[str], int] | None = None,
    terminated_by_eos: bool = True,
    allowed_ops: Sequence[str] = _ALLOWED_DEFAULT_OPS,
    syntax_validator: Callable[[str, str, str], tuple[bool, str]] | None = None,
    require_explicit_op: bool = True,
    require_unit_match: bool = True,
) -> dict[str, Any]:
    """Score exact UTF-8 typed outputs against public shape bounds and typed normalization without mod-16 collapse."""

    bound = (
        int(max_new_bytes)
        if max_new_bytes is not None
        else infer_public_byte_bound(prompt, custom_bound_fn=bound_fn)
    )
    raw_str = str(raw_output)
    byte_len = len(raw_str.encode("utf-8"))
    overflow = byte_len > bound
    unterminated = not bool(terminated_by_eos)
    truncated = bool(overflow or unterminated)

    env = parse_typed_output_envelope(
        raw_str,
        allowed_ops=allowed_ops,
        require_explicit_op=require_explicit_op,
    )

    syntax_ok = True
    syntax_reason = ""
    if env["valid"] and syntax_validator is not None:
        syntax_ok, syntax_reason = syntax_validator(str(prompt), str(env["op"]), str(env["payload"]))

    exp_op = str(expected_op).strip().upper()
    op_match = bool(env["valid"] and syntax_ok and env["op"] == exp_op)

    pred_norm: dict[str, Any] | None = None
    exp_norm: dict[str, Any] | None = None
    payload_match = False
    value_err: str | None = None

    if env["valid"] and syntax_ok and op_match:
        if exp_op in ("ABSTAIN", "QUERY", "RETRIEVE"):
            if expected_payload is None or str(expected_payload).strip() == "":
                payload_match = True
            else:
                payload_match = env["payload"].strip() == str(expected_payload).strip()
                if not payload_match:
                    value_err = "NON_ANSWER_PAYLOAD_MISMATCH"
        else:
            if expected_payload is None:
                payload_match = False
                value_err = "MISSING_EXPECTED_PAYLOAD"
            else:
                pred_norm = normalize_typed_value(
                    env["payload"],
                    value_kind=value_kind,
                    require_unit_match=require_unit_match,
                )
                exp_norm = normalize_typed_value(
                    str(expected_payload),
                    value_kind=value_kind,
                    require_unit_match=require_unit_match,
                )
                if not pred_norm["valid"]:
                    value_err = str(pred_norm["error_code"] or "INVALID_PREDICTED_VALUE")
                elif not exp_norm["valid"]:
                    value_err = str(exp_norm["error_code"] or "INVALID_EXPECTED_VALUE")
                elif value_kind.strip().lower() == "rational_unit":
                    frac_ok = pred_norm["fraction"] == exp_norm["fraction"]
                    unit_ok = (not require_unit_match) or (pred_norm["unit"] == exp_norm["unit"])
                    payload_match = bool(frac_ok and unit_ok)
                    if frac_ok and not unit_ok:
                        value_err = "UNIT_MISMATCH"
                    elif not frac_ok:
                        value_err = "VALUE_MISMATCH"
                else:
                    payload_match = pred_norm["canonical"] == exp_norm["canonical"]
                    if not payload_match:
                        if (
                            value_kind.strip().lower() == "grid"
                            and pred_norm.get("shape") != exp_norm.get("shape")
                        ):
                            value_err = "GRID_SHAPE_MISMATCH"
                        else:
                            value_err = "VALUE_MISMATCH"

    exact_match = bool((not overflow) and (not unterminated) and env["valid"] and syntax_ok and op_match and payload_match)

    failure_reason: str | None = None
    if not exact_match:
        if overflow:
            failure_reason = "BYTE_BOUND_OVERFLOW"
        elif unterminated:
            failure_reason = "UNTERMINATED_NO_EOS"
        elif not env["valid"]:
            failure_reason = str(env["error_code"] or "INVALID_ENVELOPE")
        elif not syntax_ok:
            failure_reason = str(syntax_reason or "SYNTAX_VALIDATION_FAILED")
        elif not op_match:
            failure_reason = "OP_MISMATCH"
        else:
            failure_reason = str(value_err or "VALUE_MISMATCH")

    return {
        "schema": "anra-planthir-typed-score-v1",
        "exact_match": exact_match,
        "valid_syntax": bool(env["valid"] and syntax_ok and not overflow and not unterminated),
        "op_match": op_match,
        "payload_match": payload_match,
        "predicted_op": env["op"],
        "predicted_payload": env["payload"],
        "predicted_canonical": pred_norm["canonical"] if pred_norm is not None else env["payload"],
        "expected_op": exp_op,
        "expected_payload": expected_payload,
        "expected_canonical": exp_norm["canonical"] if exp_norm is not None else expected_payload,
        "value_kind": str(value_kind).strip().lower(),
        "has_explicit_op": env["has_explicit_op"],
        "byte_length": byte_len,
        "public_byte_bound": bound,
        "overflow": overflow,
        "unterminated": unterminated,
        "truncated": truncated,
        "failure_reason": failure_reason,
    }


@dataclass(frozen=True, slots=True)
class _TypedByteState:
    world_id: str
    public_prompt: str
    rendered_text: str
    available_tools: dict[str, bool]
    consumed_tools: frozenset[str]
    step: int = 0
    terminal: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


class TypedByteSequenceKernel:
    """Truth-firewalled EnvironmentKernel for exact typed multi-byte generation without mod-16 collapse."""

    kernel_id = "planthir-typed-byte-sequence-kernel-v1"

    def __init__(
        self,
        *,
        bound_fn: Callable[[str], int] | None = None,
        default_value_kind: str = "exact",
        syntax_validator: Callable[[str, str, str], tuple[bool, str]] | None = None,
        require_explicit_op: bool = True,
        require_unit_match: bool = True,
        structural_hash_fn: Callable[[Mapping[str, Any]], str | None] | None = None,
    ) -> None:
        self.bound_fn = bound_fn
        self.default_value_kind = str(default_value_kind)
        self.syntax_validator = syntax_validator
        self.require_explicit_op = bool(require_explicit_op)
        self.require_unit_match = bool(require_unit_match)
        self.structural_hash_fn = structural_hash_fn
        self._expected_by_wid: dict[str, tuple[str, str | None]] = {}

    @staticmethod
    def _world_id(world: Mapping[str, Any]) -> str:
        return str(world.get("world_id") or world.get("case_id") or world.get("task_id") or world.get("id") or "w0")

    @staticmethod
    def _public_prompt(world: Mapping[str, Any]) -> str:
        for key in ("public_prompt", "rendered_text", "prompt"):
            if world.get(key) is not None:
                return str(world[key])
        wid = TypedByteSequenceKernel._world_id(world)
        sig = world.get("sig", wid)
        feat = world.get("feat")
        return f"PROMPT sig={sig}" + (f" feat={json.dumps(list(feat))}" if feat is not None else "")

    def _extract_expected(self, world: Mapping[str, Any]) -> tuple[str, str | None]:
        hidden = world.get("hidden") if isinstance(world.get("hidden"), Mapping) else {}
        raw_op = hidden.get("expected_operation", world.get("expected_operation"))
        raw_arg = None
        for key in ("expected", "expected_answer", "gold_text", "target", "label"):
            if key in hidden and hidden[key] is not None:
                raw_arg = hidden[key]
                break
            if key in world and world[key] is not None:
                raw_arg = world[key]
                break
        if raw_op is not None:
            op_s = str(raw_op).strip().upper()
            return (op_s, None if raw_arg is None else str(raw_arg))
        if raw_arg is None:
            return ("ABSTAIN", None)
        arg_s = str(raw_arg).strip()
        if arg_s.upper().startswith(("ABSTAIN", "QUERY", "RETRIEVE", "ANSWER:")):
            env = parse_typed_output_envelope(arg_s, require_explicit_op=True)
            if env["valid"] and env["op"] is not None:
                return (str(env["op"]), env["payload"] or None)
        return ("ANSWER", arg_s)

    def structural_signature(self, world: Mapping[str, Any]) -> str:
        from .design import canonical_structural_hash

        sh = canonical_structural_hash(world, custom_hash_fn=self.structural_hash_fn)
        if sh is not None:
            return sh
        return str(
            world.get("canonical_family_key")
            or world.get("sig")
            or world.get("family_id")
            or self._world_id(world)
        )

    def initial_state(self, world: Mapping[str, Any]) -> _TypedByteState:
        wid = self._world_id(world)
        self._expected_by_wid[wid] = self._extract_expected(world)
        prompt = self._public_prompt(world)
        if isinstance(world.get("available_tools"), Mapping):
            avail = {str(k): bool(v) for k, v in world["available_tools"].items()}
        else:
            avail = {
                "query": bool(world.get("query_available", False)),
                "memory": bool(world.get("memory_available", False)),
            }
        pub_bound = infer_public_byte_bound(prompt, custom_bound_fn=self.bound_fn)
        vk = str(world.get("value_kind") or self.default_value_kind)
        meta: dict[str, Any] = {
            "world_id": wid,
            "public_byte_bound": pub_bound,
            "value_kind": vk,
        }
        if world.get("feat") is not None:
            meta["feat"] = list(world["feat"])
        if world.get("prompt_tokens") is not None:
            meta["prompt_tokens"] = [int(t) for t in world["prompt_tokens"]]
        return _TypedByteState(
            world_id=wid,
            public_prompt=prompt,
            rendered_text=prompt,
            available_tools=avail,
            consumed_tools=frozenset(),
            step=0,
            terminal=False,
            metadata=meta,
        )

    def observe(self, state: _TypedByteState) -> UniversalObservation:
        obs = UniversalObservation(
            obs_id=f"{state.world_id}:s{state.step}",
            rendered_text=state.rendered_text,
            available_tools=dict(state.available_tools),
            consumed_tools=state.consumed_tools,
            decision_index=int(state.step),
            budget_remaining=max(1, 1 - int(state.step)),
            metadata=dict(state.metadata),
        )
        violations = obs.validate_invariants()
        if violations:
            raise ValueError(f"UniversalObservation invariant violation: {violations}")
        return obs

    def ideal_action(self, state: _TypedByteState | Mapping[str, Any]) -> tuple[str, str | None]:
        if isinstance(state, _TypedByteState):
            if state.world_id in self._expected_by_wid:
                return self._expected_by_wid[state.world_id]
            return ("ABSTAIN", None)
        return self._extract_expected(state)

    def step(self, state: _TypedByteState, operation: str, argument: str | None) -> _TypedByteState:
        consumed = set(state.consumed_tools)
        avail = dict(state.available_tools)
        if operation == "QUERY":
            consumed.add("query")
            avail["query"] = False
        elif operation == "RETRIEVE":
            consumed.add("retrieve")
            avail["retrieve"] = False
        return _TypedByteState(
            world_id=state.world_id,
            public_prompt=state.public_prompt,
            rendered_text=state.rendered_text,
            available_tools=avail,
            consumed_tools=frozenset(consumed),
            step=state.step + 1,
            terminal=True,
            metadata=dict(state.metadata),
        )

    def score_actions(
        self,
        world: Mapping[str, Any],
        actions: Sequence[UniversalAction | tuple[str, str | None]],
    ) -> dict[str, Any]:
        prompt = self._public_prompt(world)
        exp_op, exp_payload = self._extract_expected(world)
        vk = str(world.get("value_kind") or self.default_value_kind)
        if not actions:
            return score_typed_output(
                prompt,
                "",
                expected_op=exp_op,
                expected_payload=exp_payload,
                value_kind=vk,
                bound_fn=self.bound_fn,
                terminated_by_eos=False,
                syntax_validator=self.syntax_validator,
                require_explicit_op=self.require_explicit_op,
                require_unit_match=self.require_unit_match,
            )

        act = actions[0]
        if isinstance(act, UniversalAction):
            meta = act.metadata or {}
            raw_out = str(
                meta["raw_output"]
                if "raw_output" in meta
                else (f"{act.operation}:{act.argument}" if act.argument is not None else act.operation)
            )
            term_eos = bool(meta.get("terminated_by_eos", True))
            max_b = int(meta["max_new_bytes"]) if meta.get("max_new_bytes") is not None else None
        else:
            op_s, arg_s = act
            raw_out = f"{op_s}:{arg_s}" if arg_s is not None else str(op_s)
            term_eos = True
            max_b = None

        return score_typed_output(
            prompt,
            raw_out,
            expected_op=exp_op,
            expected_payload=exp_payload,
            value_kind=vk,
            max_new_bytes=max_b,
            bound_fn=self.bound_fn,
            terminated_by_eos=term_eos,
            syntax_validator=self.syntax_validator,
            require_explicit_op=self.require_explicit_op,
            require_unit_match=self.require_unit_match,
        )

    def verify(
        self,
        world: Mapping[str, Any],
        actions: Sequence[UniversalAction | tuple[str, str | None]],
    ) -> dict[str, Any]:
        score = self.score_actions(world, actions)
        exp_pair = (score["expected_op"], score["expected_payload"])
        obs_pair = (score["predicted_op"], score["predicted_payload"] or None)
        return {
            "correct": bool(score["exact_match"]),
            "terminal_status": "abstained" if score["expected_op"] == "ABSTAIN" and score["exact_match"] else "answered",
            "expected": exp_pair,
            "observed": obs_pair,
            "typed_score": score,
        }

    def decompose_subgoals(self, world: Mapping[str, Any]) -> tuple[Any, ...]:
        return ()


def decode_generated_bytes(
    token_ids: Iterable[Any],
    *,
    stop_chars: Sequence[str] = ("\n",),
    strip_whitespace: bool = True,
    stop_on_special_answer: bool = True,
) -> dict[str, Any]:
    """Decode unconstrained autoregressive UTF-8 byte token emissions without crashing on non-UTF-8 bytes."""

    ans_id = UTF8.special(SpecialToken.ANSWER)
    collected: list[Any] = []
    valid_byte_ids: list[int] = []
    terminated_by_eos = False

    for raw_tok in token_ids:
        if isinstance(raw_tok, bool):
            collected.append(raw_tok)
            continue
        try:
            tok = operator.index(raw_tok)
        except TypeError:
            collected.append(raw_tok)
            continue
        if tok == UTF8.eos_id or (stop_on_special_answer and tok == ans_id):
            terminated_by_eos = True
            break
        if tok in (UTF8.pad_id, UTF8.bos_id):
            continue
        if UTF8.is_ascii_stop_token(tok, stop_chars):
            terminated_by_eos = True
            break
        collected.append(tok)
        if 4 <= tok < UTF8.vocabulary_size:
            valid_byte_ids.append(tok)

    raw_text, valid_utf8 = UTF8.decode_lossy(collected, strip_special=True)
    return {
        "text": raw_text.strip() if strip_whitespace else raw_text,
        "raw_text": raw_text,
        "valid_utf8": bool(valid_utf8),
        "terminated_by_eos": bool(terminated_by_eos),
        "generated_bytes": len(valid_byte_ids),
    }


def decode_bytes_safe(
    token_ids: Iterable[Any],
    *,
    strip_special: bool = True,
    errors: str = "replace",
) -> str:
    """Decode byte/symbol token IDs lossily into a typed `str` (discarding the cleanliness bool)."""

    return UTF8.decode_bytes_safe(token_ids, strip_special=strip_special, errors=errors)


def solve_bellman_dp(
    states: Sequence[Any],
    actions: Sequence[Any] | Callable[[Any], Sequence[Any]],
    transition_fn: Callable[[Any, Any], Any],
    reward_fn: Callable[[Any, Any, Any], float],
    *,
    terminal_fn: Callable[[Any], bool] | None = None,
    horizon: int = 4,
    gamma: float = 1.0,
    initial_state: Any = None,
) -> dict[str, Any]:
    """Solve finite-horizon deterministic or stochastic Bellman optimality by exact backward induction."""

    if isinstance(horizon, bool) or int(horizon) < 0:
        raise ValueError(f"horizon must be a non-negative integer, got {horizon!r}")
    h = int(horizon)
    state_list = list(states)
    if not state_list:
        raise ValueError("solve_bellman_dp requires at least one state")
    state_set = set(state_list)

    def _actions_for(s: Any) -> list[Any]:
        return list(actions(s)) if callable(actions) else list(actions)

    def _transitions(res: Any) -> list[tuple[Any, float]]:
        if isinstance(res, Mapping):
            return [(ns, float(p)) for ns, p in res.items()]
        if (
            isinstance(res, (list, tuple))
            and len(res) > 0
            and all(
                isinstance(item, (list, tuple))
                and len(item) == 2
                and isinstance(item[1], (int, float))
                and not isinstance(item[1], bool)
                and item[0] in state_set
                for item in res
            )
        ):
            return [(item[0], float(item[1])) for item in res]
        return [(res, 1.0)]

    values_by_step: list[dict[Any, float]] = [{} for _ in range(h + 1)]
    policy_by_step: list[dict[Any, Any]] = [{} for _ in range(h)]
    for s in state_list:
        values_by_step[h][s] = 0.0

    for t in range(h - 1, -1, -1):
        for s in state_list:
            if terminal_fn is not None and bool(terminal_fn(s)):
                values_by_step[t][s] = 0.0
                policy_by_step[t][s] = None
                continue
            avail = _actions_for(s)
            if not avail:
                raise ValueError(f"solve_bellman_dp: empty action set for non-terminal state {s!r}")
            best_q: float | None = None
            best_a: Any = None
            for act in avail:
                dist = _transitions(transition_fn(s, act))
                q_val = 0.0
                for next_s, prob in dist:
                    rew = float(reward_fn(s, act, next_s))
                    next_v = float(values_by_step[t + 1][next_s]) if next_s in values_by_step[t + 1] else 0.0
                    q_val += float(prob) * (rew + float(gamma) * next_v)
                if best_q is None or q_val > best_q:
                    best_q = q_val
                    best_a = act
            assert best_q is not None
            values_by_step[t][s] = float(best_q)
            policy_by_step[t][s] = best_a

    if initial_state is not None and initial_state not in values_by_step[0]:
        raise KeyError(f"initial_state {initial_state!r} not present in states")

    return {
        "schema": "anra-planthir-bellman-dp-v1",
        "horizon": h,
        "gamma": float(gamma),
        "values_by_step": values_by_step,
        "policy_by_step": policy_by_step,
        "initial_state": initial_state,
        "optimal_value": float(values_by_step[0][initial_state]) if initial_state is not None else None,
        "optimal_first_action": (
            policy_by_step[0].get(initial_state) if (initial_state is not None and h > 0) else None
        ),
    }


class MultiTurnBellmanKernelEvaluator:
    """Evaluate stateful multi-turn EnvironmentKernels against Bellman optimal values and joint group endpoints."""

    def __init__(
        self,
        kernel: Any,
        *,
        max_turns: int = 6,
        bellman_value_fn: Callable[[Mapping[str, Any]], float | Mapping[str, Any]] | None = None,
        reward_fn: Callable[[Mapping[str, Any], Sequence[tuple[str, str | None]], Mapping[str, Any]], float] | None = None,
        group_key_fn: Callable[[Mapping[str, Any], int], str] | None = None,
        render_key_fn: Callable[[Mapping[str, Any]], str] | None = None,
        world_key_fn: Callable[[Mapping[str, Any], int], str] | None = None,
        enforce_observation_invariants: bool = True,
        regret_tolerance: float = 1e-8,
    ) -> None:
        if int(max_turns) < 1:
            raise ValueError(f"max_turns must be >= 1, got {max_turns!r}")
        self.kernel = kernel
        self.max_turns = int(max_turns)
        self.bellman_value_fn = bellman_value_fn
        self.reward_fn = reward_fn
        self.group_key_fn = group_key_fn
        self.render_key_fn = render_key_fn
        self.world_key_fn = world_key_fn
        self.enforce_observation_invariants = bool(enforce_observation_invariants)
        self.regret_tolerance = float(regret_tolerance)

    @staticmethod
    def _is_terminal(state: Any) -> bool:
        if isinstance(state, Mapping):
            return bool(state.get("terminal", False))
        return bool(getattr(state, "terminal", False))

    @staticmethod
    def _normalize_action(raw: Any) -> tuple[str, str | None]:
        if isinstance(raw, UniversalAction):
            return str(raw.operation), raw.argument
        if isinstance(raw, (tuple, list)) and len(raw) >= 2:
            return str(raw[0]), (None if raw[1] is None else str(raw[1]))
        return str(raw), None

    def evaluate_episode(
        self,
        policy: Any,
        world: Mapping[str, Any],
        *,
        index: int = 0,
    ) -> dict[str, Any]:
        if callable(getattr(policy, "reset_episode", None)):
            policy.reset_episode()
        state = self.kernel.initial_state(world)
        actions: list[tuple[str, str | None]] = []
        turns: list[dict[str, Any]] = []

        for turn_idx in range(self.max_turns):
            if self._is_terminal(state):
                break
            obs = self.kernel.observe(state)
            if self.enforce_observation_invariants and isinstance(obs, UniversalObservation):
                violations = obs.validate_invariants()
                if violations:
                    raise ValueError(f"OBSERVATION_INVARIANT_VIOLATION:{violations}")
            raw_act = policy.propose_with_telemetry(obs) if hasattr(policy, "propose_with_telemetry") else policy(obs)
            op, arg = self._normalize_action(raw_act)
            actions.append((op, arg))
            turns.append(
                {
                    "turn": turn_idx,
                    "operation": op,
                    "argument": arg,
                    "obs_id": getattr(obs, "obs_id", f"{index}:s{turn_idx}"),
                }
            )
            state = self.kernel.step(state, op, arg)

        verification = dict(self.kernel.verify(world, actions))
        correct = bool(verification.get("correct", False))
        if self.reward_fn is not None:
            realized_return = float(self.reward_fn(world, actions, verification))
        elif verification.get("reward") is not None:
            realized_return = float(verification["reward"])
        elif verification.get("return") is not None:
            realized_return = float(verification["return"])
        else:
            realized_return = 1.0 if correct else 0.0

        optimal_value: float | None = None
        if self.bellman_value_fn is not None:
            bv = self.bellman_value_fn(world)
            if isinstance(bv, Mapping):
                optimal_value = float(bv["optimal_value"]) if bv.get("optimal_value") is not None else None
            else:
                optimal_value = float(bv)
        elif verification.get("optimal_value") is not None:
            optimal_value = float(verification["optimal_value"])

        bellman_regret: float | None = None
        if optimal_value is not None:
            raw_regret = optimal_value - realized_return
            bellman_regret = 0.0 if abs(raw_regret) <= self.regret_tolerance else max(0.0, raw_regret)

        group_key = (
            str(self.group_key_fn(world, index))
            if self.group_key_fn is not None
            else str(
                world.get("joint_group_id")
                or world.get("pair_group_id")
                or world.get("group_id")
                or world.get("cohort_id")
                or world.get("world_id")
                or f"g_{index}"
            )
        )
        world_key = (
            str(self.world_key_fn(world, index))
            if self.world_key_fn is not None
            else str(world.get("base_world_id") or world.get("world_id") or f"w_{index}")
        )
        render_key = (
            str(self.render_key_fn(world))
            if self.render_key_fn is not None
            else str(world.get("render_id") or world.get("render_mode") or world.get("representation") or "default")
        )

        return {
            "world_id": str(world.get("world_id") or world.get("task_id") or f"w_{index}"),
            "group_key": group_key,
            "world_key": world_key,
            "render_key": render_key,
            "correct": correct,
            "actions": actions,
            "turns": turns,
            "turn_count": len(actions),
            "terminal": self._is_terminal(state),
            "realized_return": realized_return,
            "optimal_value": optimal_value,
            "bellman_regret": bellman_regret,
            "verification": verification,
        }

    def evaluate(
        self,
        policy: Any,
        worlds: Sequence[Mapping[str, Any]],
        *,
        expected_group_size: int | None = None,
    ) -> dict[str, Any]:
        world_list = list(worlds)
        episodes = [self.evaluate_episode(policy, w, index=i) for i, w in enumerate(world_list)]

        groups_map: dict[str, list[dict[str, Any]]] = {}
        for ep in episodes:
            groups_map.setdefault(ep["group_key"], []).append(ep)

        groups: dict[str, dict[str, Any]] = {}
        incomplete_groups: list[str] = []
        joint_correct_count = 0
        for gkey, members in sorted(groups_map.items()):
            size_ok = expected_group_size is None or len(members) == int(expected_group_size)
            if not size_ok:
                incomplete_groups.append(gkey)
            all_correct = all(bool(m["correct"]) for m in members) and size_ok
            if all_correct:
                joint_correct_count += 1
            distinct_w = sorted({m["world_key"] for m in members})
            distinct_r = sorted({m["render_key"] for m in members})
            regrets_g = [float(m["bellman_regret"]) for m in members if m["bellman_regret"] is not None]
            groups[gkey] = {
                "group_key": gkey,
                "size": len(members),
                "size_ok": size_ok,
                "joint_correct": all_correct,
                "episode_accuracy": (sum(1 for m in members if m["correct"]) / float(len(members))) if members else 0.0,
                "distinct_worlds": distinct_w,
                "distinct_renders": distinct_r,
                "mean_return": (sum(float(m["realized_return"]) for m in members) / float(len(members))) if members else 0.0,
                "max_bellman_regret": max(regrets_g) if regrets_g else None,
            }

        n_ep = len(episodes)
        n_grp = len(groups)
        regrets = [float(ep["bellman_regret"]) for ep in episodes if ep["bellman_regret"] is not None]
        return {
            "schema": "anra-planthir-multiturn-bellman-eval-v1",
            "episode_count": n_ep,
            "group_count": n_grp,
            "expected_group_size": expected_group_size,
            "incomplete_groups": incomplete_groups,
            "episode_accuracy": (sum(1 for ep in episodes if ep["correct"]) / float(n_ep)) if n_ep else 0.0,
            "joint_endpoint_rate": (joint_correct_count / float(n_grp)) if n_grp else 0.0,
            "mean_return": (sum(float(ep["realized_return"]) for ep in episodes) / float(n_ep)) if n_ep else 0.0,
            "mean_bellman_regret": (sum(regrets) / float(len(regrets))) if regrets else None,
            "max_bellman_regret": max(regrets) if regrets else None,
            "zero_regret_rate": (sum(1 for r in regrets if r <= self.regret_tolerance) / float(len(regrets))) if regrets else None,
            "mean_turns": (sum(int(ep["turn_count"]) for ep in episodes) / float(n_ep)) if n_ep else 0.0,
            "distinct_worlds": sorted({ep["world_key"] for ep in episodes}),
            "distinct_renders": sorted({ep["render_key"] for ep in episodes}),
            "groups": groups,
            "episodes": episodes,
        }


class LengthAwareBatcher:
    """Group variable-length prompts/items by descending length and restore exact original order."""

    def __init__(
        self,
        items: Sequence[Any],
        *,
        length_fn: Callable[[Any], int] | None = None,
        batch_size: int = 32,
        length_aware: bool = True,
    ) -> None:
        self.items = list(items)
        self.batch_size = max(1, int(batch_size))
        self.length_aware = bool(length_aware)
        self.length_fn = length_fn or (lambda x: len(x) if hasattr(x, "__len__") else 0)

    def iter_batches(self) -> Iterable[tuple[list[int], list[Any]]]:
        n = len(self.items)
        if n == 0:
            return
        indices = list(range(n))
        if self.length_aware:
            indices.sort(key=lambda idx: (-int(self.length_fn(self.items[idx])), idx))
        for start in range(0, n, self.batch_size):
            b_idx = indices[start : start + self.batch_size]
            yield b_idx, [self.items[i] for i in b_idx]

    @staticmethod
    def scatter_results(total: int, batch_pairs: Sequence[tuple[list[int], Sequence[Any]]]) -> list[Any]:
        out: list[Any] = [None] * int(total)
        for b_idx, b_vals in batch_pairs:
            if len(b_idx) != len(b_vals):
                raise ValueError(f"batch output length mismatch: {len(b_idx)} != {len(b_vals)}")
            for orig_i, val in zip(b_idx, b_vals):
                out[orig_i] = val
        return out


def batched_greedy_generate(
    step_logits_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    prompt_token_ids: Sequence[Sequence[int]],
    *,
    max_new_tokens: int,
    eos_token_id: int,
    pad_token_id: int = 0,
    batch_size: int = 32,
    length_aware: bool = True,
    verify_parity_n: int = 0,
    parity_atol: float = 1e-4,
    semantic_normalizer: Callable[[Sequence[int]], str] | None = None,
) -> dict[str, Any]:
    """Genuine vectorized batched autoregressive greedy generation with early EOS stopping & parity guard."""

    t0 = time.perf_counter()
    prompts = [[int(t) for t in p] for p in prompt_token_ids]
    max_steps = max(1, int(max_new_tokens))
    norm_fn = semantic_normalizer or (lambda seq: str(decode_generated_bytes(seq, strip_whitespace=False)["raw_text"]))

    if not prompts:
        return {
            "schema": "anra-planthir-batched-generation-v1",
            "generated_ids": [],
            "decoded_texts": [],
            "batch_size": max(1, int(batch_size)),
            "length_aware": bool(length_aware),
            "num_batches": 0,
            "eval_seconds": 0.0,
            "parity_report": None,
        }

    batcher = LengthAwareBatcher(prompts, length_fn=len, batch_size=batch_size, length_aware=length_aware)
    scattered_ids: list[tuple[list[int], list[list[int]]]] = []
    scattered_logits: list[tuple[list[int], list[torch.Tensor]]] = []
    num_batches = 0

    def _run_batch(batch_seqs: Sequence[Sequence[int]]) -> tuple[list[list[int]], list[torch.Tensor]]:
        bsz = len(batch_seqs)
        lens = [len(s) for s in batch_seqs]
        max_len = max(lens)
        cur = torch.full((bsz, max_len), int(pad_token_id), dtype=torch.long)
        mask = torch.zeros((bsz, max_len), dtype=torch.long)
        for i, seq in enumerate(batch_seqs):
            L = len(seq)
            cur[i, :L] = torch.tensor(seq, dtype=torch.long)
            mask[i, :L] = 1

        next_pos = torch.tensor(lens, dtype=torch.long)
        finished = torch.zeros((bsz,), dtype=torch.bool)
        emitted_rows: list[list[int]] = [[] for _ in range(bsz)]
        first_step_logits: torch.Tensor | None = None

        with torch.no_grad():
            for step in range(max_steps):
                logits_all = step_logits_fn(cur, mask)
                if logits_all.ndim != 3 or logits_all.shape[0] != bsz:
                    raise ValueError(
                        f"step_logits_fn must return [B, T, V] for B={bsz}, got shape={tuple(logits_all.shape)}"
                    )
                last_idx = (next_pos - 1).clamp(min=0)
                step_l = logits_all[torch.arange(bsz, device=logits_all.device), last_idx, :].detach().cpu().float()
                if step == 0:
                    first_step_logits = step_l.clone()
                next_tok = torch.argmax(step_l, dim=-1)
                for i in range(bsz):
                    if not finished[i]:
                        emitted_rows[i].append(int(next_tok[i].item()))
                newly_finished = finished | (next_tok == int(eos_token_id))
                if bool(newly_finished.all().item()) or step + 1 >= max_steps:
                    break
                finished = newly_finished
                # Expand padded buffer by 1 token only when at capacity
                need_cols = int(next_pos.max().item()) + 1
                if need_cols > cur.shape[1]:
                    cur = torch.cat([cur, torch.full((bsz, 1), int(pad_token_id), dtype=torch.long, device=cur.device)], dim=1)
                    mask = torch.cat([mask, torch.zeros((bsz, 1), dtype=torch.long, device=mask.device)], dim=1)
                for i in range(bsz):
                    if not finished[i]:
                        pos_i = int(next_pos[i].item())
                        cur[i, pos_i] = int(next_tok[i].item())
                        mask[i, pos_i] = 1
                        next_pos[i] = pos_i + 1
        assert first_step_logits is not None
        return emitted_rows, [first_step_logits[i] for i in range(bsz)]

    for b_idx, b_prompts in batcher.iter_batches():
        num_batches += 1
        b_gen, b_log = _run_batch(b_prompts)
        scattered_ids.append((b_idx, b_gen))
        scattered_logits.append((b_idx, b_log))

    generated_ids = LengthAwareBatcher.scatter_results(len(prompts), scattered_ids)
    batched_logits = LengthAwareBatcher.scatter_results(len(prompts), scattered_logits)
    decoded_texts = [norm_fn(seq) for seq in generated_ids]

    parity_report: dict[str, Any] | None = None
    if int(verify_parity_n) > 0:
        n_check = min(int(verify_parity_n), len(prompts))
        max_abs_diff = 0.0
        semantic_mismatches = 0
        for idx_c in range(n_check):
            s_gen, s_log = _run_batch([prompts[idx_c]])
            diff = float(torch.max(torch.abs(batched_logits[idx_c] - s_log[0])).item())
            max_abs_diff = max(max_abs_diff, diff)
            if norm_fn(s_gen[0]) != decoded_texts[idx_c]:
                semantic_mismatches += 1
        parity_report = {
            "checked": n_check,
            "max_abs_diff": max_abs_diff,
            "parity_atol": float(parity_atol),
            "semantic_mismatches": semantic_mismatches,
            "passed": bool(max_abs_diff <= float(parity_atol) and semantic_mismatches == 0),
        }
        if not parity_report["passed"]:
            raise ValueError(
                f"BATCHED_GENERATION_PARITY_FAILED: max_abs_diff={max_abs_diff:.6g} (atol={parity_atol}), "
                f"semantic_mismatches={semantic_mismatches}"
            )

    return {
        "schema": "anra-planthir-batched-generation-v1",
        "generated_ids": generated_ids,
        "decoded_texts": decoded_texts,
        "batch_size": max(1, int(batch_size)),
        "length_aware": bool(length_aware),
        "num_batches": num_batches,
        "eval_seconds": round(float(time.perf_counter() - t0), 6),
        "parity_report": parity_report,
    }


def batched_candidate_score(
    batch_score_fn: Callable[[Sequence[tuple[Any, Any]]], Sequence[float]],
    prompts: Sequence[Any],
    candidates_per_prompt: Sequence[Sequence[Any]],
    *,
    batch_size: int = 32,
    length_aware: bool = True,
) -> dict[str, Any]:
    """Flatten `(prompt, candidate)` pairs into length-sorted batches and reconstruct argmax winners."""

    if len(prompts) != len(candidates_per_prompt):
        raise ValueError(f"prompts and candidates_per_prompt length mismatch: {len(prompts)} != {len(candidates_per_prompt)}")
    t0 = time.perf_counter()
    flat_pairs: list[tuple[Any, Any]] = []
    owners: list[tuple[int, int]] = []
    for p_idx, (prompt, cands) in enumerate(zip(prompts, candidates_per_prompt)):
        for c_idx, cand in enumerate(cands):
            flat_pairs.append((prompt, cand))
            owners.append((p_idx, c_idx))

    batcher = LengthAwareBatcher(
        flat_pairs,
        length_fn=lambda pair: (len(pair[0]) if hasattr(pair[0], "__len__") else 0)
        + (len(pair[1]) if hasattr(pair[1], "__len__") else 0),
        batch_size=batch_size,
        length_aware=length_aware,
    )
    batch_outputs: list[tuple[list[int], list[float]]] = []
    num_batches = 0
    for b_idx, b_pairs in batcher.iter_batches():
        num_batches += 1
        scores = [float(s) for s in batch_score_fn(b_pairs)]
        batch_outputs.append((b_idx, scores))

    flat_scores = LengthAwareBatcher.scatter_results(len(flat_pairs), batch_outputs)
    per_prompt_scores: list[list[float]] = [[] for _ in prompts]
    for (p_idx, _c_idx), sc in zip(owners, flat_scores):
        per_prompt_scores[p_idx].append(float(sc))

    best_indices: list[int] = []
    best_candidates: list[Any] = []
    for cands, scs in zip(candidates_per_prompt, per_prompt_scores):
        if not cands:
            best_indices.append(-1)
            best_candidates.append(None)
        else:
            b_i = max(range(len(scs)), key=lambda i: scs[i])
            best_indices.append(b_i)
            best_candidates.append(cands[b_i])

    return {
        "schema": "anra-planthir-candidate-batch-score-v1",
        "scores": per_prompt_scores,
        "best_indices": best_indices,
        "best_candidates": best_candidates,
        "total_pairs": len(flat_pairs),
        "num_batches": num_batches,
        "eval_seconds": round(float(time.perf_counter() - t0), 6),
    }


class EvaluationCache:
    """Content-addressed disk cache keyed on `(subject_digest, panel_digest, scorer_version, shard_id)`."""

    def __init__(self, cache_dir: Path | str) -> None:
        self.cache_dir = Path(cache_dir)
        win_long_path(self.cache_dir).mkdir(parents=True, exist_ok=True)

    @staticmethod
    def make_key(
        *,
        subject_digest: str,
        panel_digest: str,
        scorer_version: str,
        shard_id: str,
    ) -> str:
        raw = json.dumps(
            {
                "subject_digest": str(subject_digest),
                "panel_digest": str(panel_digest),
                "scorer_version": str(scorer_version),
                "shard_id": str(shard_id),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return sha256(raw.encode("utf-8")).hexdigest()

    @staticmethod
    def make_observation_key(
        *,
        checkpoint_digest: str,
        precision: str,
        decoder_id: str,
        transformed_observation_digest: str,
    ) -> str:
        """Content-addressed cache key on `(checkpoint_digest, precision, decoder_id, transformed_observation_digest)`."""

        raw = json.dumps(
            {
                "checkpoint_digest": str(checkpoint_digest),
                "precision": str(precision),
                "decoder_id": str(decoder_id),
                "transformed_observation_digest": str(transformed_observation_digest),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return sha256(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Any | None:
        p = win_long_path(self.cache_dir / f"{key}.json")
        if not p.is_file():
            return None
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(doc, Mapping) and doc.get("cache_key") == key:
                return doc.get("payload")
        except Exception:
            return None
        return None

    def put(self, key: str, payload: Any) -> Path:
        return write_json_safe(
            self.cache_dir / f"{key}.json",
            {"schema": "anra-planthir-eval-cache-v1", "cache_key": key, "payload": payload},
            indent=2,
            atomic=True,
        )


class ShardedEvaluationRunner:
    """Resumable length-aware sharded evaluator with disk caching and singleton anti-bypass guard."""

    @staticmethod
    def run(
        items: Sequence[Any],
        *,
        evaluate_batch_fn: Callable[[Sequence[Any]], Sequence[Any]],
        out_dir: Path | str,
        subject_digest: str,
        panel_digest: str,
        scorer_version: str = "v1",
        shard_size: int = 32,
        batch_size: int = 16,
        length_fn: Callable[[Any], int] | None = None,
        resume: bool = True,
        cache: EvaluationCache | None = None,
        max_shards: int | None = None,
        forbid_singleton_fallback: bool = True,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        if forbid_singleton_fallback and int(batch_size) <= 1 and len(items) > 1:
            raise ValueError(
                "SINGLETON_FALLBACK_FORBIDDEN: batch_size<=1 on multi-item evaluation is prohibited when forbid_singleton_fallback=True"
            )
        out_root = Path(out_dir)
        win_long_path(out_root).mkdir(parents=True, exist_ok=True)
        sh_size = max(1, int(shard_size))
        b_size = max(1, int(batch_size))
        total = len(items)
        shard_slices = [list(items[s : s + sh_size]) for s in range(0, total, sh_size)]
        total_shards = len(shard_slices)

        index_path = out_root / "SHARD_INDEX.json"
        lp_index = win_long_path(index_path)
        completed_shards: dict[str, dict[str, Any]] = {}
        if resume and lp_index.is_file():
            try:
                old_idx = json.loads(lp_index.read_text(encoding="utf-8"))
                if (
                    old_idx.get("subject_digest") == str(subject_digest)
                    and old_idx.get("panel_digest") == str(panel_digest)
                    and old_idx.get("scorer_version") == str(scorer_version)
                ):
                    completed_shards = dict(old_idx.get("shards", {}))
            except Exception:
                completed_shards = {}

        cache_hits = 0
        cache_misses = 0
        shards_processed_now = 0
        all_results: list[Any] = []

        for s_idx, shard_items in enumerate(shard_slices):
            sid = f"shard_{s_idx:04d}"
            shard_file = out_root / f"{sid}.json"
            lp_sf = win_long_path(shard_file)
            loaded_payload: list[Any] | None = None

            if resume and sid in completed_shards and lp_sf.is_file():
                expected_sha = completed_shards[sid].get("sha256")
                raw_txt = lp_sf.read_text(encoding="utf-8")
                if sha256(raw_txt.encode("utf-8")).hexdigest() == expected_sha:
                    loaded_payload = json.loads(raw_txt).get("results")
                    cache_hits += 1

            if loaded_payload is None and cache is not None:
                ck = cache.make_key(
                    subject_digest=subject_digest,
                    panel_digest=panel_digest,
                    scorer_version=scorer_version,
                    shard_id=sid,
                )
                cached_val = cache.get(ck)
                if isinstance(cached_val, list) and len(cached_val) == len(shard_items):
                    loaded_payload = cached_val
                    cache_hits += 1
                    write_json_safe(shard_file, {"shard_id": sid, "results": loaded_payload}, indent=2, atomic=True)
                    sh_sha = sha256(win_long_path(shard_file).read_text(encoding="utf-8").encode("utf-8")).hexdigest()
                    completed_shards[sid] = {"sha256": sh_sha, "count": len(loaded_payload), "from_cache": True}

            if loaded_payload is None:
                if max_shards is not None and shards_processed_now >= int(max_shards):
                    break
                shards_processed_now += 1
                cache_misses += 1
                batcher = LengthAwareBatcher(shard_items, length_fn=length_fn, batch_size=b_size, length_aware=True)
                b_out: list[tuple[list[int], list[Any]]] = []
                for b_idx, b_items in batcher.iter_batches():
                    b_res = list(evaluate_batch_fn(b_items))
                    b_out.append((b_idx, b_res))
                loaded_payload = LengthAwareBatcher.scatter_results(len(shard_items), b_out)
                write_json_safe(shard_file, {"shard_id": sid, "results": loaded_payload}, indent=2, atomic=True)
                sh_sha = sha256(win_long_path(shard_file).read_text(encoding="utf-8").encode("utf-8")).hexdigest()
                completed_shards[sid] = {"sha256": sh_sha, "count": len(loaded_payload), "from_cache": False}
                if cache is not None:
                    ck = cache.make_key(
                        subject_digest=subject_digest,
                        panel_digest=panel_digest,
                        scorer_version=scorer_version,
                        shard_id=sid,
                    )
                    cache.put(ck, loaded_payload)

            all_results.extend(loaded_payload)

        done_count = len(completed_shards)
        complete = done_count == total_shards
        write_json_safe(
            index_path,
            {
                "schema": "anra-planthir-shard-index-v1",
                "subject_digest": str(subject_digest),
                "panel_digest": str(panel_digest),
                "scorer_version": str(scorer_version),
                "total_items": total,
                "total_shards": total_shards,
                "completed_shards": done_count,
                "complete": complete,
                "shards": completed_shards,
            },
            indent=2,
            atomic=True,
        )
        return {
            "schema": "anra-planthir-sharded-eval-v1",
            "complete": complete,
            "completed_shards": done_count,
            "total_shards": total_shards,
            "cache_hits": cache_hits,
            "cache_misses": cache_misses,
            "eval_seconds": round(float(time.perf_counter() - t0), 6),
            "results": all_results,
            "index_path": str(index_path),
        }


@dataclass(frozen=True, slots=True)
class GenerationTelemetryRecord:
    """Typed generation & log-probability telemetry record eliminating str-vs-dict ambiguity."""

    text: str
    mean_token_prob: float | None = None
    seq_log_prob: float | None = None
    valid_utf8: bool = True
    terminated_by_eos: bool = True
    generated_bytes: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "mean_token_prob": self.mean_token_prob,
            "seq_log_prob": self.seq_log_prob,
            "valid_utf8": bool(self.valid_utf8),
            "terminated_by_eos": bool(self.terminated_by_eos),
            "generated_bytes": (
                int(self.generated_bytes)
                if self.generated_bytes is not None
                else len(self.text.encode("utf-8", errors="replace"))
            ),
            "metadata": dict(self.metadata),
        }


def normalize_generation_output(raw: Any) -> GenerationTelemetryRecord:
    """Normalize `str`, `bytes`, `PredictionOutput`, `GenerationTelemetryRecord`, or legacy `dict` into a typed record."""

    if isinstance(raw, GenerationTelemetryRecord):
        return raw
    if isinstance(raw, str):
        return GenerationTelemetryRecord(text=raw, generated_bytes=len(raw.encode("utf-8", errors="replace")))
    if isinstance(raw, (bytes, bytearray)):
        txt = bytes(raw).decode("utf-8", errors="replace")
        return GenerationTelemetryRecord(text=txt, valid_utf8=(b"\xef\xbf\xbd" not in txt.encode("utf-8")), generated_bytes=len(raw))
    if isinstance(raw, Mapping):
        if "text" in raw:
            txt = str(raw["text"])
        elif "raw_text" in raw:
            txt = str(raw["raw_text"])
        else:
            raise KeyError("generation mapping must contain 'text' or 'raw_text'")
        mtp = raw.get("mean_token_prob")
        slp = raw.get("seq_log_prob")
        gb = raw.get("generated_bytes")
        return GenerationTelemetryRecord(
            text=txt,
            mean_token_prob=(float(mtp) if mtp is not None else None),
            seq_log_prob=(float(slp) if slp is not None else None),
            valid_utf8=bool(raw.get("valid_utf8", True)),
            terminated_by_eos=bool(raw.get("terminated_by_eos", True)),
            generated_bytes=(int(gb) if gb is not None else len(txt.encode("utf-8", errors="replace"))),
            metadata={str(k): v for k, v in raw.items() if k not in {"text", "raw_text", "mean_token_prob", "seq_log_prob", "valid_utf8", "terminated_by_eos", "generated_bytes"}},
        )
    if hasattr(raw, "raw_text"):
        txt = str(getattr(raw, "raw_text"))
        conf = getattr(raw, "confidence", None)
        return GenerationTelemetryRecord(
            text=txt,
            mean_token_prob=(float(conf) if conf is not None else None),
            valid_utf8=bool(getattr(raw, "valid_utf8", True)),
            terminated_by_eos=bool(getattr(raw, "terminated_by_eos", True)),
            generated_bytes=int(getattr(raw, "generated_bytes", len(txt.encode("utf-8", errors="replace")))),
        )
    if hasattr(raw, "text"):
        txt = str(getattr(raw, "text"))
        return GenerationTelemetryRecord(text=txt, generated_bytes=len(txt.encode("utf-8", errors="replace")))
    txt = str(raw)
    return GenerationTelemetryRecord(text=txt, generated_bytes=len(txt.encode("utf-8", errors="replace")))


def extract_generation_text(raw: Any) -> str:
    """Safely extract clean `str` text from any generation output (`str`, `GenerationTelemetryRecord`, `Mapping`, etc.)."""

    return normalize_generation_output(raw).text


def generate_telemetry_batch(
    model: Any,
    prompts: Sequence[str],
    **kwargs: Any,
) -> list[GenerationTelemetryRecord]:
    """Call `model.generate_telemetry_batch` if present, else normalize `model.generate_bytes_batch` cleanly."""

    if hasattr(model, "generate_telemetry_batch") and callable(model.generate_telemetry_batch):
        rows = model.generate_telemetry_batch(list(prompts), **kwargs)
    elif hasattr(model, "generate_bytes_batch") and callable(model.generate_bytes_batch):
        rows = model.generate_bytes_batch(list(prompts), **kwargs)
    else:
        raise TypeError(f"{type(model).__name__} must implement generate_telemetry_batch() or generate_bytes_batch()")
    return [normalize_generation_output(r) for r in rows]


def derive_effective_support(
    rows: Sequence[Mapping[str, Any]],
    *,
    text_key: str = "transformed_text",
    parent_key: str = "parent_id",
    charge_key: str = "charge",
) -> dict[str, Any]:
    """Derive unique transformed-observation support while preserving every raw row's parent & charge for scoring."""

    unique_obs: list[dict[str, Any]] = []
    seen_digest_to_idx: dict[str, int] = {}
    row_to_unique_index: list[int] = []
    preserved_rows: list[dict[str, Any]] = []

    for row_idx, r in enumerate(rows):
        txt = str(r.get(text_key, ""))
        obs_digest = sha256(txt.encode("utf-8", errors="replace")).hexdigest()
        u_idx = seen_digest_to_idx.get(obs_digest)
        if u_idx is None:
            u_idx = len(unique_obs)
            seen_digest_to_idx[obs_digest] = u_idx
            unique_obs.append(
                {
                    "unique_index": u_idx,
                    "transformed_observation_digest": obs_digest,
                    text_key: txt,
                    "raw_row_indices": [row_idx],
                }
            )
        else:
            unique_obs[u_idx]["raw_row_indices"].append(row_idx)
        row_to_unique_index.append(u_idx)
        preserved_rows.append(
            {
                "row_index": row_idx,
                "unique_index": u_idx,
                "transformed_observation_digest": obs_digest,
                parent_key: r.get(parent_key),
                charge_key: r.get(charge_key),
            }
        )

    return {
        "schema": "anra-planthir-effective-support-v1",
        "raw_case_count": len(rows),
        "effective_unique_count": len(unique_obs),
        "unique_observations": unique_obs,
        "row_to_unique_index": row_to_unique_index,
        "preserved_rows": preserved_rows,
        "cache_size_is_not_sample_size": True,
    }


__all__ = [
    "EvaluationCache",
    "GenerationTelemetryRecord",
    "LengthAwareBatcher",
    "MultiTurnBellmanKernelEvaluator",
    "ShardedEvaluationRunner",
    "TypedByteSequenceKernel",
    "batched_candidate_score",
    "batched_greedy_generate",
    "decode_bytes_safe",
    "decode_generated_bytes",
    "derive_effective_support",
    "extract_generation_text",
    "generate_telemetry_batch",
    "infer_public_byte_bound",
    "normalize_generation_output",
    "normalize_typed_value",
    "parse_typed_output_envelope",
    "score_typed_output",
    "solve_bellman_dp",
]
