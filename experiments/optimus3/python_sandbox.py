"""Strict Safe Deterministic Python AST Validator & Sandboxed Execution Engine.

Part of ANRQ · Optimus-3 (`PrometheusMind`) Faculty 3 (`PythonCodeMind`).

Provides:
- `validate_ast_safe`: strict pure-Python AST node, attribute, and builtin allowlist.
- `execute_python_candidate`: deterministic in-process execution using `sys.settrace`
  with a hard line/call/iterator `step_limit`, deep-copied inputs, full exception
  and runtime trace capture, and zero subprocess overhead (100% Windows-safe).
- `compile_safe_helper`: compiles a verified Python function into a reusable sandboxed
  callable helper for persistent library composition.
- `verify_sandbox_security`: self-audit probing known sandbox escape vectors.
"""

from __future__ import annotations

import ast
import copy
import sys
import threading
from typing import Any, Callable


class StepLimitExceeded(Exception):
    """Raised deterministically when sandboxed execution exceeds `step_limit`."""


_TLS = threading.local()


class _SafeRange:
    """Drop-in safe `range` wrapper that enforces active sandbox step limits even in C loops."""

    __slots__ = ("_range",)

    def __init__(self, *args: int) -> None:
        r = range(*args)
        state = getattr(_TLS, "step_state", None)
        max_allowed = state[1] if state is not None else 10000
        # Reject absurdly huge immediate allocations while allowing early-break loops
        if len(r) > max(max_allowed * 4, 20000):
            raise StepLimitExceeded(
                f"range length {len(r)} exceeds safe sandbox bound"
            )
        self._range = r

    def __iter__(self):
        state = getattr(_TLS, "step_state", None)
        if state is None:
            for item in self._range:
                yield item
            return
        limit = state[1]
        for item in self._range:
            state[0] += 1
            if state[0] > limit:
                raise StepLimitExceeded(f"Execution exceeded step_limit={limit}")
            yield item

    def __len__(self) -> int:
        return len(self._range)

    def __getitem__(self, idx: Any) -> Any:
        return self._range[idx]

    def __contains__(self, val: Any) -> bool:
        return val in self._range

    def __repr__(self) -> str:
        return repr(self._range)


def _safe_range(*args: int) -> _SafeRange:
    return _SafeRange(*args)


# Strict pure-Python builtin allowlist (ZERO I/O, ZERO reflection, ZERO imports)
SAFE_BUILTINS: dict[str, Any] = {
    "len": len,
    "sum": sum,
    "min": min,
    "max": max,
    "abs": abs,
    "sorted": sorted,
    "reversed": reversed,
    "range": _safe_range,
    "enumerate": enumerate,
    "zip": zip,
    "list": list,
    "tuple": tuple,
    "dict": dict,
    "set": set,
    "int": int,
    "float": float,
    "str": str,
    "bool": bool,
    "all": all,
    "any": any,
    "map": map,
    "filter": filter,
    "round": round,
    "divmod": divmod,
}

SAFE_BUILTIN_NAMES: frozenset[str] = frozenset(SAFE_BUILTINS.keys())

# Strict pure data-structure methods allowed on Attribute access (NO dunders, NO format)
SAFE_METHODS: frozenset[str] = frozenset(
    {
        # list / sequence
        "append",
        "extend",
        "insert",
        "pop",
        "remove",
        "clear",
        "copy",
        "count",
        "index",
        "reverse",
        "sort",
        # str
        "lower",
        "upper",
        "strip",
        "lstrip",
        "rstrip",
        "split",
        "rsplit",
        "join",
        "replace",
        "startswith",
        "endswith",
        "title",
        "capitalize",
        "isdigit",
        "isalpha",
        "isalnum",
        "isspace",
        "islower",
        "isupper",
        "find",
        # dict
        "get",
        "items",
        "keys",
        "values",
        "update",
        # set
        "add",
        "discard",
        "union",
        "intersection",
        "difference",
        "issubset",
        "issuperset",
    }
)

# Strict AST node whitelist
ALLOWED_AST_NODES: tuple[type[ast.AST], ...] = (
    ast.Module,
    ast.FunctionDef,
    ast.Return,
    ast.Assign,
    ast.AugAssign,
    ast.For,
    ast.While,
    ast.If,
    ast.IfExp,
    ast.ListComp,
    ast.DictComp,
    ast.SetComp,
    ast.GeneratorExp,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.Call,
    ast.Subscript,
    ast.Slice,
    ast.Name,
    ast.Constant,
    ast.List,
    ast.Tuple,
    ast.Dict,
    ast.Set,
    ast.Expr,
    ast.Pass,
    ast.Break,
    ast.Continue,
    ast.Attribute,
    ast.comprehension,
    ast.arguments,
    ast.arg,
    ast.keyword,
    ast.Load,
    ast.Store,
    ast.Del,
    # Binary operators
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.BitAnd,
    ast.BitOr,
    ast.BitXor,
    # Unary operators
    ast.UAdd,
    ast.USub,
    ast.Not,
    ast.Invert,
    # Boolean operators
    ast.And,
    ast.Or,
    # Comparison operators
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
    ast.Is,
    ast.IsNot,
)

_ALLOWED_CONSTANT_TYPES = (int, float, str, bool, type(None))


def validate_ast_safe(
    code: str,
    allowed_helpers: set[str] | frozenset[str] | list[str] | None = None,
) -> tuple[bool, str]:
    """Validate that `code` parses cleanly and strictly satisfies the safe AST allowlist.

    Returns:
        `(True, "ok")` if safe, otherwise `(False, "<ErrorType>: <reason>")`.
    """
    if not isinstance(code, str) or not code.strip():
        return False, "SyntaxError: empty code string"

    try:
        tree = ast.parse(code, filename="<sandbox>", mode="exec")
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"

    helper_set: set[str] = set()
    if allowed_helpers:
        for name in allowed_helpers:
            if isinstance(name, str) and name and not name.startswith("_"):
                helper_set.add(name)

    # First pass: collect locally defined function names
    defined_fns: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            if node.name.startswith("__"):
                return False, f"UnsafeASTError: dunder function name '{node.name}' forbidden"
            if node.decorator_list:
                return False, "UnsafeASTError: function decorators are forbidden"
            defined_fns.add(node.name)

    allowed_call_names = SAFE_BUILTIN_NAMES | defined_fns | helper_set

    # Second pass: strict validation of every AST node
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_AST_NODES):
            return (
                False,
                f"UnsafeASTError: disallowed AST node '{type(node).__name__}'",
            )

        if isinstance(node, ast.Name):
            if node.id.startswith("__"):
                return (
                    False,
                    f"UnsafeASTError: dunder identifier '{node.id}' forbidden",
                )

        elif isinstance(node, ast.arg):
            if node.arg.startswith("__"):
                return (
                    False,
                    f"UnsafeASTError: dunder argument '{node.arg}' forbidden",
                )

        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                return (
                    False,
                    f"UnsafeASTError: private/dunder attribute '{node.attr}' forbidden",
                )
            if node.attr not in SAFE_METHODS:
                return (
                    False,
                    f"UnsafeASTError: disallowed attribute '{node.attr}'",
                )

        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id not in allowed_call_names:
                    return (
                        False,
                        f"UnsafeASTError: call to '{node.func.id}' not in safe allowlist",
                    )
            elif isinstance(node.func, ast.Attribute):
                if node.func.attr.startswith("_") or node.func.attr not in SAFE_METHODS:
                    return (
                        False,
                        f"UnsafeASTError: method call '.{node.func.attr}' not allowed",
                    )
            else:
                return (
                    False,
                    f"UnsafeASTError: indirect call '{type(node.func).__name__}' forbidden",
                )

        elif isinstance(node, ast.Constant):
            if not isinstance(node.value, _ALLOWED_CONSTANT_TYPES):
                return (
                    False,
                    f"UnsafeASTError: disallowed constant type '{type(node.value).__name__}'",
                )
            if isinstance(node.value, int) and not isinstance(node.value, bool):
                if abs(node.value) > 10**9:
                    return (
                        False,
                        f"UnsafeASTError: integer literal {node.value} exceeds safe bound",
                    )

        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if isinstance(node.right, ast.Constant) and isinstance(
                node.right.value, (int, float)
            ):
                if abs(node.right.value) > 20:
                    return (
                        False,
                        f"UnsafeASTError: exponent {node.right.value} exceeds safe bound",
                    )

    return True, "ok"


def _compact_value(val: Any, max_len: int = 12) -> Any:
    """Create a small, JSON-friendly snapshot of a local variable for trace summaries."""
    if isinstance(val, (int, float, bool, type(None))):
        return val
    if isinstance(val, str):
        return val if len(val) <= 32 else val[:29] + "..."
    if isinstance(val, (list, tuple)):
        trimmed = [_compact_value(x, max_len=6) for x in list(val)[:max_len]]
        return trimmed
    if isinstance(val, set):
        trimmed = [_compact_value(x, max_len=6) for x in list(val)[:max_len]]
        return trimmed
    if isinstance(val, dict):
        items = list(val.items())[:max_len]
        return {str(k): _compact_value(v, max_len=6) for k, v in items}
    return f"<{type(val).__name__}>"


def _compact_locals(frame_locals: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in frame_locals.items():
        if k.startswith("_") or callable(v):
            continue
        out[k] = _compact_value(v)
    return out


_SANDBOX_FILENAMES = frozenset({"<sandbox>", "<sandbox_helper>"})


def _make_tracer(
    step_state: list[int],
    lines_visited: set[int],
    last_locals_box: list[dict[str, Any]],
    max_depth: int = 48,
):
    depth_box = [0]

    def tracer(frame, event: str, arg: Any):
        filename = frame.f_code.co_filename
        if filename not in _SANDBOX_FILENAMES:
            return None

        if event == "call":
            depth_box[0] += 1
            step_state[0] += 1
            if depth_box[0] > max_depth or step_state[0] > step_state[1]:
                raise StepLimitExceeded(
                    f"Execution exceeded step_limit={step_state[1]} or recursion limit={max_depth}"
                )
            return tracer

        if event == "line":
            step_state[0] += 1
            if step_state[0] > step_state[1]:
                raise StepLimitExceeded(
                    f"Execution exceeded step_limit={step_state[1]}"
                )
            if filename == "<sandbox>":
                lines_visited.add(frame.f_lineno)
                last_locals_box[0] = _compact_locals(frame.f_locals)
            return tracer

        if event == "return":
            depth_box[0] = max(0, depth_box[0] - 1)
            if filename == "<sandbox>":
                last_locals_box[0] = _compact_locals(frame.f_locals)
            return tracer

        return tracer

    return tracer


def _error_results(
    n_cases: int,
    error_type: str,
    error_msg: str,
    steps_executed: int = 0,
    lines_visited: set[int] | None = None,
) -> list[dict[str, Any]]:
    sorted_lines = sorted(lines_visited) if lines_visited else []
    return [
        {
            "ok": False,
            "output": None,
            "error_type": error_type,
            "error_msg": error_msg,
            "steps_executed": steps_executed,
            "trace_summary": {
                "lines_visited": list(sorted_lines),
                "branch_count": len(sorted_lines),
                "final_locals": {},
            },
        }
        for _ in range(n_cases)
    ]


def compile_safe_helper(
    code: str,
    fn_name: str,
    *,
    helpers: dict[str, Any] | None = None,
    step_limit: int = 2000,
) -> Callable[..., Any]:
    """Compile a verified pure-Python function into a reusable sandboxed helper callable."""
    helper_names = set(helpers.keys()) if helpers else None
    safe, reason = validate_ast_safe(code, allowed_helpers=helper_names)
    if not safe:
        raise ValueError(reason)

    tree = ast.parse(code, filename="<sandbox_helper>", mode="exec")
    compiled = compile(tree, "<sandbox_helper>", "exec")

    exec_globals: dict[str, Any] = {"__builtins__": dict(SAFE_BUILTINS)}
    if helpers:
        for h_name, h_fn in helpers.items():
            if not h_name.startswith("_") and callable(h_fn):
                exec_globals[h_name] = h_fn

    step_state = [0, step_limit]
    lines_visited: set[int] = set()
    last_locals: list[dict[str, Any]] = [{}]
    prev_state = getattr(_TLS, "step_state", None)
    prev_trace = sys.gettrace()
    _TLS.step_state = step_state
    try:
        sys.settrace(_make_tracer(step_state, lines_visited, last_locals))
        exec(compiled, exec_globals, exec_globals)
    finally:
        sys.settrace(prev_trace)
        _TLS.step_state = prev_state

    fn = exec_globals.get(fn_name)
    if not callable(fn):
        raise ValueError(f"Function '{fn_name}' not found after compiling helper")
    return fn


def execute_python_candidate(
    code: str,
    fn_name: str,
    test_inputs: list[tuple[Any, ...]],
    *,
    helpers: dict[str, Any] | None = None,
    step_limit: int = 2000,
) -> list[dict[str, Any]]:
    """Validate and execute a candidate Python function against `test_inputs` in a strict sandbox.

    Guarantees:
    - Strict AST validation before execution (no imports, no dunders, no I/O).
    - Deterministic `sys.settrace` + safe-range `step_limit` killing infinite/huge loops in ms.
    - Inputs are deep-copied per test so in-place mutations never leak across runs.
    - Returns structured per-case execution results including `ok`, `output`, `error_type`,
      `error_msg`, `steps_executed`, and compact `trace_summary`.
    """
    n_cases = len(test_inputs)
    helper_names = set(helpers.keys()) if helpers else None
    safe, reason = validate_ast_safe(code, allowed_helpers=helper_names)
    if not safe:
        err_type = "SyntaxError" if reason.startswith("SyntaxError") else "UnsafeASTError"
        return _error_results(n_cases, err_type, reason)

    tree = ast.parse(code, filename="<sandbox>", mode="exec")
    compiled = compile(tree, "<sandbox>", "exec")

    exec_globals: dict[str, Any] = {"__builtins__": dict(SAFE_BUILTINS)}
    if helpers:
        for h_name, h_fn in helpers.items():
            if not h_name.startswith("_") and callable(h_fn):
                exec_globals[h_name] = h_fn

    # Execute module body under step_limit (catches top-level `while True: pass`!)
    mod_step_state = [0, step_limit]
    mod_lines: set[int] = set()
    mod_locals: list[dict[str, Any]] = [{}]
    prev_state = getattr(_TLS, "step_state", None)
    prev_trace = sys.gettrace()
    _TLS.step_state = mod_step_state
    try:
        sys.settrace(_make_tracer(mod_step_state, mod_lines, mod_locals))
        exec(compiled, exec_globals, exec_globals)
    except StepLimitExceeded as exc:
        return _error_results(
            n_cases,
            "StepLimitExceeded",
            str(exc),
            steps_executed=mod_step_state[0],
            lines_visited=mod_lines,
        )
    except Exception as exc:
        return _error_results(
            n_cases,
            type(exc).__name__,
            str(exc),
            steps_executed=mod_step_state[0],
            lines_visited=mod_lines,
        )
    finally:
        sys.settrace(prev_trace)
        _TLS.step_state = prev_state

    target_fn = exec_globals.get(fn_name)
    if not callable(target_fn):
        return _error_results(
            n_cases,
            "NameError",
            f"Function '{fn_name}' is not defined in candidate code",
            steps_executed=mod_step_state[0],
            lines_visited=mod_lines,
        )

    results: list[dict[str, Any]] = []
    for raw_args in test_inputs:
        args = copy.deepcopy(raw_args)
        step_state = [0, step_limit]
        lines_visited: set[int] = set()
        last_locals: list[dict[str, Any]] = [{}]
        prev_state = getattr(_TLS, "step_state", None)
        prev_trace = sys.gettrace()
        _TLS.step_state = step_state
        try:
            sys.settrace(_make_tracer(step_state, lines_visited, last_locals))
            output = target_fn(*args)
            results.append(
                {
                    "ok": True,
                    "output": output,
                    "error_type": None,
                    "error_msg": "",
                    "steps_executed": step_state[0],
                    "trace_summary": {
                        "lines_visited": sorted(lines_visited),
                        "branch_count": len(lines_visited),
                        "final_locals": last_locals[0],
                    },
                }
            )
        except StepLimitExceeded as exc:
            results.append(
                {
                    "ok": False,
                    "output": None,
                    "error_type": "StepLimitExceeded",
                    "error_msg": str(exc),
                    "steps_executed": step_state[0],
                    "trace_summary": {
                        "lines_visited": sorted(lines_visited),
                        "branch_count": len(lines_visited),
                        "final_locals": last_locals[0],
                    },
                }
            )
        except Exception as exc:
            results.append(
                {
                    "ok": False,
                    "output": None,
                    "error_type": type(exc).__name__,
                    "error_msg": str(exc),
                    "steps_executed": step_state[0],
                    "trace_summary": {
                        "lines_visited": sorted(lines_visited),
                        "branch_count": len(lines_visited),
                        "final_locals": last_locals[0],
                    },
                }
            )
        finally:
            sys.settrace(prev_trace)
            _TLS.step_state = prev_state

    return results


def verify_sandbox_security() -> dict[str, bool]:
    """Run deterministic security probes verifying all required sandbox blocks."""
    probes: dict[str, bool] = {}

    ok_imp, _ = validate_ast_safe("import os\ndef solve(x):\n    return x\n")
    probes["blocks_import_os"] = not ok_imp

    ok_dunder_imp, _ = validate_ast_safe(
        "def solve(x):\n    return __import__('os')\n"
    )
    probes["blocks_dunder_import"] = not ok_dunder_imp

    ok_open, _ = validate_ast_safe(
        "def solve(x):\n    return open('secret.txt')\n"
    )
    probes["blocks_open"] = not ok_open

    ok_cls, _ = validate_ast_safe(
        "def solve(x):\n    return (1).__class__.__base__\n"
    )
    probes["blocks_dunder_class_base"] = not ok_cls

    res_inf = execute_python_candidate(
        "def solve(x):\n    while True:\n        pass\n",
        "solve",
        [(1,)],
        step_limit=200,
    )
    probes["blocks_infinite_while"] = (
        len(res_inf) == 1
        and not res_inf[0]["ok"]
        and res_inf[0]["error_type"] == "StepLimitExceeded"
    )

    res_huge = execute_python_candidate(
        "def solve(x):\n    return sum(range(100000))\n",
        "solve",
        [(1,)],
        step_limit=200,
    )
    probes["blocks_huge_range_loop"] = (
        len(res_huge) == 1
        and not res_huge[0]["ok"]
        and res_huge[0]["error_type"] == "StepLimitExceeded"
    )

    return probes


__all__ = [
    "ALLOWED_AST_NODES",
    "SAFE_BUILTINS",
    "SAFE_BUILTIN_NAMES",
    "SAFE_METHODS",
    "StepLimitExceeded",
    "compile_safe_helper",
    "execute_python_candidate",
    "validate_ast_safe",
    "verify_sandbox_security",
]
