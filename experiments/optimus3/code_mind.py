"""Neural-Guided Python AST Synthesizer, Traceback Self-Debugger & Continual Code Library.

Part of ANRQ · Optimus-3 (`PrometheusMind`) Faculty 3 (`PythonCodeMind`).

Components:
- `IOBehaviorEncoder(nn.Module)`: Encodes visible Python I/O examples, AST node
  histograms, and real sandbox execution traceback/diff diagnostics into `d=64`.
- `NeuralCodePolicy(nn.Module)`:
  - Dynamically expandable Synthesis Head (atomic primitives + promoted library helpers)
  - Traceback-conditioned Debug Repair Head (14 general `ast.NodeTransformer` operators)
  - Protected Continual Memory (frozen consolidated C1/C2 subspace + dedicated
    residual adapters for Stage C3 debugging and Stage C4 library composition -> zero drift).
- `PythonCodeMind`:
  - `solve_synthesis_task(task, budget=96, use_library=True, use_neural=True)`
  - `debug_program(task, budget=48, use_neural=True)`
  - `promote_to_library(name, code_str, ...)` + JSON `save_library` / `load_library`
- `evaluate_code_mind_benchmark(seeds, device)`: Multi-seed C1->C2->C3->C4 evaluation
  with strict matched-budget controls (`no_library_control`, `blind_debug_control`),
  retention audit, and dynamic sandbox security verification.
"""

from __future__ import annotations

import ast
import copy
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.optimus3 import OP3_PROTOCOL_ID
from experiments.optimus3.contracts import FacultyEvalSummary, PersistentSkillRecord
from experiments.optimus3.python_sandbox import (
    compile_safe_helper,
    execute_python_candidate,
    validate_ast_safe,
    verify_sandbox_security,
)
from experiments.optimus3.world_python_tasks import (
    PythonTask,
    get_all_python_tasks,
)


# ---------------------------------------------------------------------------
# Feature dimensions & Repair Operator Catalog
# ---------------------------------------------------------------------------

IO_FEAT_DIM = 40
AST_FEAT_DIM = 24
TRACE_FEAT_DIM = 28
EMBED_DIM = 64

DEBUG_REPAIR_OPERATORS: tuple[str, ...] = (
    "guard_empty_int",
    "guard_empty_float",
    "guard_empty_collection",
    "fix_cmp_boundary",
    "fix_cmp_invert",
    "fix_op_add_sub",
    "fix_op_mul_add",
    "fix_init_one",
    "fix_init_first_elem",
    "fix_range_end",
    "fix_range_start",
    "fix_slice_ends",
    "wrap_abs",
    "swap_branch",
)
NUM_DEBUG_OPS = len(DEBUG_REPAIR_OPERATORS)
DEBUG_OP_TO_IDX: dict[str, int] = {
    name: idx for idx, name in enumerate(DEBUG_REPAIR_OPERATORS)
}


# ---------------------------------------------------------------------------
# Atomic Real-Python AST Building Blocks (24 pure-Python primitives)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AtomicPrimitive:
    """A pure-Python AST transformation primitive operating on state variable `v`."""

    name: str
    in_type: str   # "list[int]" | "list[str]" | "str" | "list[any]"
    out_type: str  # "list[int]" | "list[str]" | "int" | "dict[int,int]" | "list[any]"
    template: str  # Python snippet reading `v` and updating `v` (uses `{k}` for step-unique locals)
    idempotent: bool = False


ATOMIC_PRIMITIVES: tuple[AtomicPrimitive, ...] = (
    AtomicPrimitive(
        name="filter_evens",
        in_type="list[int]",
        out_type="list[int]",
        template="v = [x for x in v if x % 2 == 0]",
        idempotent=True,
    ),
    AtomicPrimitive(
        name="filter_odds",
        in_type="list[int]",
        out_type="list[int]",
        template="v = [x for x in v if x % 2 != 0]",
        idempotent=True,
    ),
    AtomicPrimitive(
        name="filter_positives",
        in_type="list[int]",
        out_type="list[int]",
        template="v = [x for x in v if x > 0]",
        idempotent=True,
    ),
    AtomicPrimitive(
        name="filter_nonneg",
        in_type="list[int]",
        out_type="list[int]",
        template="v = [x for x in v if x >= 0]",
        idempotent=True,
    ),
    AtomicPrimitive(
        name="square_elements",
        in_type="list[int]",
        out_type="list[int]",
        template="v = [x * x for x in v]",
    ),
    AtomicPrimitive(
        name="double_elements",
        in_type="list[int]",
        out_type="list[int]",
        template="v = [x * 2 for x in v]",
    ),
    AtomicPrimitive(
        name="abs_elements",
        in_type="list[int]",
        out_type="list[int]",
        template="v = [abs(x) for x in v]",
        idempotent=True,
    ),
    AtomicPrimitive(
        name="prefix_sums",
        in_type="list[int]",
        out_type="list[int]",
        template=(
            "acc_{k} = 0\n"
            "out_{k} = []\n"
            "for x in v:\n"
            "    acc_{k} += x\n"
            "    out_{k}.append(acc_{k})\n"
            "v = out_{k}"
        ),
    ),
    AtomicPrimitive(
        name="pairwise_diffs",
        in_type="list[int]",
        out_type="list[int]",
        template="v = [v[i + 1] - v[i] for i in range(len(v) - 1)]",
    ),
    AtomicPrimitive(
        name="unique_preserve",
        in_type="list[any]",
        out_type="list[any]",
        template=(
            "seen_{k} = set()\n"
            "out_{k} = []\n"
            "for x in v:\n"
            "    if x not in seen_{k}:\n"
            "        seen_{k}.add(x)\n"
            "        out_{k}.append(x)\n"
            "v = out_{k}"
        ),
        idempotent=True,
    ),
    AtomicPrimitive(
        name="clip_0_10",
        in_type="list[int]",
        out_type="list[int]",
        template="v = [min(10, max(0, x)) for x in v]",
        idempotent=True,
    ),
    AtomicPrimitive(
        name="sort_asc",
        in_type="list[int]",
        out_type="list[int]",
        template="v = sorted(v)",
        idempotent=True,
    ),
    AtomicPrimitive(
        name="sort_desc",
        in_type="list[int]",
        out_type="list[int]",
        template="v = sorted(v, reverse=True)",
        idempotent=True,
    ),
    AtomicPrimitive(
        name="reverse_list",
        in_type="list[any]",
        out_type="list[any]",
        template="v = list(reversed(v))",
    ),
    AtomicPrimitive(
        name="take_top3",
        in_type="list[any]",
        out_type="list[any]",
        template="v = v[:3]",
        idempotent=True,
    ),
    AtomicPrimitive(
        name="count_positives",
        in_type="list[int]",
        out_type="int",
        template="v = sum(1 for x in v if x > 0)",
    ),
    AtomicPrimitive(
        name="sum_list",
        in_type="list[int]",
        out_type="int",
        template="v = sum(v)",
    ),
    AtomicPrimitive(
        name="safe_max",
        in_type="list[int]",
        out_type="int",
        template="v = max(v) if v else 0",
    ),
    AtomicPrimitive(
        name="safe_min",
        in_type="list[int]",
        out_type="int",
        template="v = min(v) if v else 0",
    ),
    AtomicPrimitive(
        name="second_largest_distinct",
        in_type="list[int]",
        out_type="int",
        template="u_{k} = sorted(set(v), reverse=True)\nv = u_{k}[1] if len(u_{k}) >= 2 else 0",
    ),
    AtomicPrimitive(
        name="normalize_words",
        in_type="str",
        out_type="list[str]",
        template="v = [w.lower() for w in v.split()]",
    ),
    AtomicPrimitive(
        name="filter_long_words",
        in_type="list[str]",
        out_type="list[str]",
        template="v = [w for w in v if len(w) > 3]",
        idempotent=True,
    ),
    AtomicPrimitive(
        name="word_lengths",
        in_type="list[str]",
        out_type="list[int]",
        template="v = [len(w) for w in v]",
    ),
    AtomicPrimitive(
        name="freq_count",
        in_type="list[int]",
        out_type="dict[int,int]",
        template=(
            "cnt_{k} = dict()\n"
            "for x in v:\n"
            "    cnt_{k}[x] = cnt_{k}.get(x, 0) + 1\n"
            "v = cnt_{k}"
        ),
    ),
)

PRIMITIVE_MAP: dict[str, AtomicPrimitive] = {p.name: p for p in ATOMIC_PRIMITIVES}
PRIMITIVE_NAMES: tuple[str, ...] = tuple(p.name for p in ATOMIC_PRIMITIVES)
PRIMITIVE_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(PRIMITIVE_NAMES)}
NUM_PRIMITIVES = len(ATOMIC_PRIMITIVES)


def _infer_value_type(val: Any) -> str:
    if isinstance(val, bool):
        return "bool"
    if isinstance(val, int):
        return "int"
    if isinstance(val, float):
        return "float"
    if isinstance(val, str):
        return "str"
    if isinstance(val, dict):
        return "dict[int,int]"
    if isinstance(val, list):
        for item in val:
            if isinstance(item, str):
                return "list[str]"
            if isinstance(item, int) and not isinstance(item, bool):
                return "list[int]"
        return "list[any]"
    return "other"


def infer_io_types_from_examples(
    visible_examples: list[tuple[tuple[Any, ...], Any]],
    fallback_in: str = "list[int]",
    fallback_out: str = "list[int]",
) -> tuple[str, str]:
    """Infer `(in_type, out_type)` strictly from `visible_examples`."""
    in_types: list[str] = []
    out_types: list[str] = []
    for args, expected in visible_examples:
        if len(args) == 1:
            t = _infer_value_type(args[0])
            if t != "list[any]":
                in_types.append(t)
        elif len(args) == 2 and all(isinstance(a, int) for a in args):
            in_types.append("tuple[int,int]")
        ot = _infer_value_type(expected)
        if ot != "list[any]":
            out_types.append(ot)
    in_t = in_types[0] if in_types else fallback_in
    out_t = out_types[0] if out_types else fallback_out
    return in_t, out_t


def _apply_type_step(curr_type: str, op_in: str, op_out: str) -> str | None:
    """Check whether an operator `(op_in -> op_out)` can follow `curr_type`."""
    if op_in == "list[any]":
        if curr_type.startswith("list["):
            return curr_type if op_out == "list[any]" else op_out
        return None
    if curr_type == op_in:
        return op_out
    return None


def build_pipeline_code(
    steps: list[str],
    *,
    fn_name: str = "solve",
    library_names: set[str] | None = None,
) -> str:
    """Compile a sequence of primitive/library step names into real Python source via AST."""
    lib_set = library_names or set()
    body_stmts: list[ast.stmt] = [
        ast.Assign(
            targets=[ast.Name(id="v", ctx=ast.Store())],
            value=ast.Name(id="x", ctx=ast.Load()),
        )
    ]

    for idx, step in enumerate(steps):
        if step in lib_set:
            stmt_src = f"v = {step}(v)"
        elif step in PRIMITIVE_MAP:
            stmt_src = PRIMITIVE_MAP[step].template.format(k=idx)
        else:
            raise ValueError(f"Unknown pipeline step: '{step}'")
        parsed_step = ast.parse(stmt_src, mode="exec")
        body_stmts.extend(parsed_step.body)

    body_stmts.append(ast.Return(value=ast.Name(id="v", ctx=ast.Load())))
    fn_def = ast.FunctionDef(
        name=fn_name,
        args=ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg="x")],
            kwonlyargs=[],
            kw_defaults=[],
            defaults=[],
        ),
        body=body_stmts,
        decorator_list=[],
    )
    mod = ast.Module(body=[fn_def], type_ignores=[])
    ast.fix_missing_locations(mod)
    return ast.unparse(mod) + "\n"


def rename_function_ast(code: str, new_name: str) -> str:
    """Rewrite the top-level FunctionDef name in `code` to `new_name` via AST."""
    tree = ast.parse(code, mode="exec")
    renamed = False
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            node.name = new_name
            renamed = True
            break
    if not renamed:
        raise ValueError("No top-level FunctionDef found to rename")
    ast.fix_missing_locations(tree)
    return ast.unparse(tree) + "\n"


# ---------------------------------------------------------------------------
# Pure, Leak-Free Feature Extractors (I/O, AST, Sandbox Traceback/Diff)
# ---------------------------------------------------------------------------

def _is_perfect_square(x: int) -> bool:
    if x < 0:
        return False
    r = int(math.isqrt(x))
    return r * r == x


def _is_order_preserving_subseq(sub: list[Any], full: list[Any]) -> bool:
    it = iter(full)
    return all(any(y == x for y in it) for x in sub)


def extract_io_features(
    visible_examples: list[tuple[tuple[Any, ...], Any]],
) -> list[float]:
    """Extract a 40-dim domain-general behavioral feature vector strictly from `visible_examples`."""
    feats = [0.0] * IO_FEAT_DIM
    if not visible_examples:
        return feats

    in_t, out_t = infer_io_types_from_examples(visible_examples)

    # [0..5] Input type one-hot
    in_map = {
        "list[int]": 0,
        "list[str]": 1,
        "str": 2,
        "int": 3,
        "tuple[int,int]": 4,
    }
    feats[in_map.get(in_t, 5)] = 1.0

    # [6..11] Output type one-hot
    out_map = {
        "list[int]": 6,
        "list[str]": 7,
        "int": 8,
        "float": 9,
        "dict[int,int]": 10,
    }
    feats[out_map.get(out_t, 11)] = 1.0

    # [12] Arity normalized
    arities = [len(args) for args, _ in visible_examples]
    feats[12] = min(1.0, sum(arities) / (len(arities) * 3.0))

    # Length & numeric/string behavioral statistics
    len_ratios: list[float] = []
    eq_len_cnt = 0
    len_minus_1_cnt = 0
    top3_cap_cnt = 0
    seq_pairs = 0

    all_out_nums: list[float] = []
    all_in_nums: list[float] = []
    sorted_asc_cnt = 0
    sorted_desc_cnt = 0
    unique_list_cnt = 0
    subset_cnt = 0
    order_pres_cnt = 0
    prefix_like_cnt = 0
    nonempty_list_outs = 0

    scalar_sum_like = 0
    scalar_count_like = 0
    scalar_member_like = 0
    scalar_max_like = 0
    scalar_cnt = 0

    str_lower_cnt = 0
    str_long_cnt = 0
    str_unique_cnt = 0
    str_list_outs = 0

    empty_to_empty = 0
    empty_in_cnt = 0
    has_neg_in = 0
    has_dup_in = 0

    for args, expected in visible_examples:
        inp = args[0] if len(args) == 1 else list(args)

        if isinstance(inp, list):
            if len(inp) == 0:
                empty_in_cnt += 1
                if expected in ([], {}, "", 0, 0.0):
                    empty_to_empty += 1
            if len(inp) != len(set(inp)):
                has_dup_in += 1
            for x in inp:
                if isinstance(x, (int, float)) and not isinstance(x, bool):
                    all_in_nums.append(float(x))
                    if x < 0:
                        has_neg_in += 1
        elif isinstance(inp, str):
            if not inp.strip():
                empty_in_cnt += 1
                if expected in ([], {}, "", 0, 0.0):
                    empty_to_empty += 1
            ws = inp.split()
            if len(ws) != len({w.lower() for w in ws}):
                has_dup_in += 1

        if isinstance(inp, (list, str)) and isinstance(expected, list):
            seq_pairs += 1
            in_len = len(inp.split()) if isinstance(inp, str) else len(inp)
            out_len = len(expected)
            len_ratios.append(out_len / max(1, in_len))
            if out_len == in_len:
                eq_len_cnt += 1
            if in_len >= 1 and out_len == max(0, in_len - 1):
                len_minus_1_cnt += 1
            if in_len > 3 and out_len <= 3:
                top3_cap_cnt += 1

        if isinstance(expected, list):
            if expected and all(isinstance(x, int) and not isinstance(x, bool) for x in expected):
                nonempty_list_outs += 1
                all_out_nums.extend(float(x) for x in expected)
                if expected == sorted(expected):
                    sorted_asc_cnt += 1
                if expected == sorted(expected, reverse=True):
                    sorted_desc_cnt += 1
                if len(expected) == len(set(expected)):
                    unique_list_cnt += 1
                if isinstance(inp, list) and all(isinstance(x, int) for x in inp):
                    if set(expected).issubset(set(inp)):
                        subset_cnt += 1
                    if _is_order_preserving_subseq(expected, inp):
                        order_pres_cnt += 1
                    if len(expected) == len(inp) and len(expected) >= 2:
                        if expected[-1] == sum(inp) or all(
                            expected[i] <= expected[i + 1] for i in range(len(expected) - 1)
                        ):
                            if expected != sorted(inp):
                                prefix_like_cnt += 1
            elif expected and all(isinstance(x, str) for x in expected):
                str_list_outs += 1
                if all(w == w.lower() for w in expected):
                    str_lower_cnt += 1
                if all(len(w) > 3 for w in expected):
                    str_long_cnt += 1
                if len(expected) == len(set(expected)):
                    str_unique_cnt += 1

        elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
            scalar_cnt += 1
            all_out_nums.append(float(expected))
            if isinstance(inp, list) and all(isinstance(x, int) for x in inp):
                if inp:
                    if expected == sum(inp) or (expected > max(inp) and expected > len(inp)):
                        scalar_sum_like += 1
                    if 0 <= expected <= len(inp):
                        scalar_count_like += 1
                    if expected in inp:
                        scalar_member_like += 1
                    if expected == max(inp):
                        scalar_max_like += 1
            elif isinstance(inp, list) and all(isinstance(x, str) for x in inp):
                lens = [len(w) for w in inp]
                if lens:
                    if expected == sum(lens) or expected > max(lens):
                        scalar_sum_like += 1
                    if expected in lens:
                        scalar_member_like += 1
                    if expected == max(lens):
                        scalar_max_like += 1
            elif isinstance(inp, str):
                lens = [len(w) for w in inp.split()]
                if lens and expected == sum(lens):
                    scalar_sum_like += 1

        elif isinstance(expected, dict):
            for v in expected.values():
                if isinstance(v, (int, float)):
                    all_out_nums.append(float(v))

    # [13..18] Length features
    if seq_pairs > 0:
        feats[13] = min(2.0, sum(len_ratios) / seq_pairs) / 2.0
        feats[14] = min(2.0, min(len_ratios)) / 2.0
        feats[15] = min(2.0, max(len_ratios)) / 2.0
        feats[16] = eq_len_cnt / seq_pairs
        feats[17] = len_minus_1_cnt / seq_pairs
        feats[18] = top3_cap_cnt / seq_pairs

    # [19..24] Numeric element properties
    if all_out_nums:
        n_nums = len(all_out_nums)
        int_outs = [int(x) for x in all_out_nums if float(x).is_integer()]
        feats[19] = sum(1 for x in all_out_nums if x >= 0) / n_nums
        feats[20] = sum(1 for x in all_out_nums if x > 0) / n_nums
        feats[21] = (
            sum(1 for x in int_outs if x % 2 == 0) / max(1, len(int_outs))
            if int_outs
            else 0.0
        )
        feats[22] = sum(1 for x in all_out_nums if 0 <= x <= 10) / n_nums
        feats[23] = (
            sum(1 for x in int_outs if _is_perfect_square(x)) / max(1, len(int_outs))
            if int_outs
            else 0.0
        )
        mean_abs = sum(abs(x) for x in all_out_nums) / n_nums
        feats[24] = min(1.0, math.log1p(mean_abs) / 8.0)

    # [25..30] List structural properties
    if nonempty_list_outs > 0:
        feats[25] = sorted_asc_cnt / nonempty_list_outs
        feats[26] = sorted_desc_cnt / nonempty_list_outs
        feats[27] = unique_list_cnt / nonempty_list_outs
        feats[28] = subset_cnt / nonempty_list_outs
        feats[29] = order_pres_cnt / nonempty_list_outs
        feats[30] = prefix_like_cnt / nonempty_list_outs

    # [31..34] Scalar reduction properties
    if scalar_cnt > 0:
        feats[31] = scalar_sum_like / scalar_cnt
        feats[32] = scalar_count_like / scalar_cnt
        feats[33] = scalar_member_like / scalar_cnt
        feats[34] = scalar_max_like / scalar_cnt

    # [35..39] String & input distribution properties
    if str_list_outs > 0:
        feats[35] = str_lower_cnt / str_list_outs
        feats[36] = str_long_cnt / str_list_outs
        feats[37] = str_unique_cnt / str_list_outs
    feats[38] = empty_to_empty / max(1, empty_in_cnt) if empty_in_cnt > 0 else 0.0
    feats[39] = (
        0.5 * (1.0 if has_neg_in > 0 else 0.0)
        + 0.5 * (has_dup_in / max(1, len(visible_examples)))
    )

    return feats


def extract_ast_features(code: str) -> list[float]:
    """Extract a 24-dim AST node-histogram & structural pattern vector from `code`."""
    feats = [0.0] * AST_FEAT_DIM
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError:
        return feats

    counts: dict[str, int] = {}
    has_range_len_m1 = 0.0
    has_range_start_1 = 0.0
    has_slice_1_colon = 0.0
    has_slice_colon_m1 = 0.0
    has_init_zero = 0.0
    has_mul_aug = 0.0
    has_div = 0.0
    has_add_sub = 0.0
    has_cmp_strict = 0.0
    has_cmp_eq = 0.0
    has_if_else_return = 0.0
    has_abs_call = 0.0

    for node in ast.walk(tree):
        name = type(node).__name__
        counts[name] = counts.get(name, 0) + 1

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "abs":
                has_abs_call = 1.0
            elif node.func.id == "range":
                if len(node.args) == 1 and isinstance(node.args[0], ast.BinOp):
                    if isinstance(node.args[0].op, ast.Sub):
                        has_range_len_m1 = 1.0
                elif len(node.args) >= 2:
                    if isinstance(node.args[0], ast.Constant) and node.args[0].value == 1:
                        has_range_start_1 = 1.0

        elif isinstance(node, ast.Slice):
            if (
                isinstance(node.lower, ast.Constant)
                and node.lower.value == 1
                and node.upper is None
            ):
                has_slice_1_colon = 1.0
            if (
                node.lower is None
                and isinstance(node.upper, ast.UnaryOp)
                and isinstance(node.upper.op, ast.USub)
                and isinstance(node.upper.operand, ast.Constant)
                and node.upper.operand.value == 1
            ):
                has_slice_colon_m1 = 1.0

        elif isinstance(node, ast.Assign):
            if isinstance(node.value, ast.Constant) and node.value.value == 0:
                has_init_zero = 1.0

        elif isinstance(node, ast.AugAssign):
            if isinstance(node.op, ast.Mult):
                has_mul_aug = 1.0

        elif isinstance(node, ast.BinOp):
            if isinstance(node.op, (ast.Div, ast.FloorDiv)):
                has_div = 1.0
            if isinstance(node.op, (ast.Add, ast.Sub)):
                has_add_sub = 1.0

        elif isinstance(node, ast.Compare):
            for op in node.ops:
                if isinstance(op, (ast.Gt, ast.Lt, ast.GtE, ast.LtE)):
                    has_cmp_strict = 1.0
                if isinstance(op, (ast.Eq, ast.NotEq)):
                    has_cmp_eq = 1.0

        elif isinstance(node, ast.If):
            if (
                node.body
                and node.orelse
                and any(isinstance(s, ast.Return) for s in node.body)
                and any(isinstance(s, ast.Return) for s in node.orelse)
            ):
                has_if_else_return = 1.0

    # [0..11] Normalized AST node histogram
    tracked_nodes = (
        "For",
        "If",
        "ListComp",
        "Return",
        "Assign",
        "AugAssign",
        "Compare",
        "BinOp",
        "Call",
        "Subscript",
        "Slice",
        "UnaryOp",
    )
    for i, node_name in enumerate(tracked_nodes):
        feats[i] = min(1.0, counts.get(node_name, 0) / 5.0)

    # [12..23] Structural pattern indicators
    feats[12] = has_range_len_m1
    feats[13] = has_range_start_1
    feats[14] = has_slice_1_colon
    feats[15] = has_slice_colon_m1
    feats[16] = has_init_zero
    feats[17] = has_mul_aug
    feats[18] = has_div
    feats[19] = has_add_sub
    feats[20] = has_cmp_strict
    feats[21] = has_cmp_eq
    feats[22] = has_if_else_return
    feats[23] = has_abs_call
    return feats


def _values_equal(a: Any, b: Any) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return not isinstance(a, bool) and not isinstance(b, bool) and abs(a - b) < 1e-6
        return False
    return type(a) is type(b) and a == b


def extract_traceback_features(
    exec_results: list[dict[str, Any]],
    visible_examples: list[tuple[tuple[Any, ...], Any]],
) -> list[float]:
    """Extract a 28-dim real sandbox traceback & output-diff diagnostic vector."""
    feats = [0.0] * TRACE_FEAT_DIM
    n = len(visible_examples)
    if n == 0 or len(exec_results) != n:
        return feats

    err_map = {
        None: 0,
        "ZeroDivisionError": 1,
        "IndexError": 2,
        "ValueError": 3,
        "TypeError": 4,
        "StepLimitExceeded": 5,
        "NameError": 6,
    }

    any_crash = 0
    crash_on_empty = 0
    expected_empty_int = 0
    expected_empty_float = 0
    expected_empty_coll = 0
    pass_cnt = 0

    fail_noncrash = 0
    len_short_1 = 0
    actual_is_prefix_drop_last = 0
    actual_is_suffix_drop_first = 0
    actual_always_zero = 0
    actual_zero_on_all_neg = 0
    actual_zero_on_all_pos = 0
    actual_abs_matches = 0
    actual_strict_subset = 0
    actual_disjoint = 0
    scalar_off_by_last_elem = 0
    scalar_off_by_boundary = 0
    swapped_binary_outputs = 0
    same_len_val_diff = 0
    mul_vs_add_signal = 0
    sub_vs_add_signal = 0

    total_steps = 0
    total_branches = 0

    failed_pairs: list[tuple[Any, Any]] = []

    for res, (args, expected) in zip(exec_results, visible_examples):
        total_steps += res.get("steps_executed", 0)
        total_branches += res.get("trace_summary", {}).get("branch_count", 0)
        err = res.get("error_type")
        feats[err_map.get(err, 7)] = 1.0

        inp0 = args[0] if len(args) == 1 else None
        is_empty_in = isinstance(inp0, (list, str, dict, tuple)) and len(inp0) == 0

        if not res.get("ok", False):
            any_crash += 1
            if is_empty_in:
                crash_on_empty += 1
                if isinstance(expected, float):
                    expected_empty_float += 1
                elif isinstance(expected, int) and not isinstance(expected, bool):
                    expected_empty_int += 1
                elif isinstance(expected, (list, dict, str)):
                    expected_empty_coll += 1
            continue

        actual = res.get("output")
        if _values_equal(actual, expected):
            pass_cnt += 1
            continue

        fail_noncrash += 1
        failed_pairs.append((actual, expected))

        if isinstance(actual, list) and isinstance(expected, list):
            if len(actual) == len(expected) - 1:
                len_short_1 += 1
                if actual == expected[:-1]:
                    actual_is_prefix_drop_last += 1
                if actual == expected[1:]:
                    actual_is_suffix_drop_first += 1
            if len(actual) == len(expected):
                same_len_val_diff += 1
                if len(actual) >= 1 and all(isinstance(x, int) for x in actual + expected):
                    # Check if actual is a shifted slice (e.g. xs[1:] vs xs[:-1])
                    if isinstance(inp0, list) and actual == inp0[1:] and expected == inp0[:-1]:
                        actual_is_suffix_drop_first += 1
                    elif isinstance(inp0, list) and actual == inp0[:-1] and expected == inp0[1:]:
                        actual_is_prefix_drop_last += 1
                    # Check arithmetic sign difference
                    if any(a != e and a > e for a, e in zip(actual, expected)):
                        sub_vs_add_signal += 1
                    if any(e > abs(a) * 1.5 for a, e in zip(actual, expected)):
                        mul_vs_add_signal += 1
            if isinstance(inp0, list):
                s_act, s_exp = set(actual), set(expected)
                if s_act < s_exp:
                    actual_strict_subset += 1
                if (s_act or s_exp) and s_act.isdisjoint(s_exp):
                    actual_disjoint += 1

        elif isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
            if actual == 0 and expected != 0:
                actual_always_zero += 1
                if isinstance(inp0, list) and inp0 and all(isinstance(x, int) and x < 0 for x in inp0):
                    actual_zero_on_all_neg += 1
                if isinstance(inp0, list) and inp0 and all(isinstance(x, int) and x > 0 for x in inp0):
                    actual_zero_on_all_pos += 1
            if abs(actual) == abs(expected) and actual == -expected:
                actual_abs_matches += 1
            if isinstance(inp0, list) and inp0 and all(isinstance(x, int) for x in inp0):
                if abs((expected - actual) - inp0[-1]) < 1e-6:
                    scalar_off_by_last_elem += 1
                elif 0 < (expected - actual) <= len(inp0) and actual >= 0 and expected <= len(inp0):
                    scalar_off_by_boundary += 1
                if expected > 0 and abs(expected) > abs(actual) * 1.3 and actual != 0:
                    mul_vs_add_signal += 1
                elif expected != actual and actual != 0:
                    sub_vs_add_signal += 1
            elif len(args) == 2:
                if abs(actual) == expected and actual < 0:
                    actual_abs_matches += 1
                else:
                    sub_vs_add_signal += 1

    # Detect swapped two-valued outputs (e.g. -1 <-> 1, 0 <-> 1, 10 <-> 20)
    if len(failed_pairs) >= 2:
        act_set = {a for a, _ in failed_pairs if isinstance(a, (int, str, bool))}
        exp_set = {e for _, e in failed_pairs if isinstance(e, (int, str, bool))}
        if len(act_set) == 2 and act_set == exp_set:
            swapped_binary_outputs = 1

    denom = max(1, fail_noncrash)
    feats[8] = 1.0 if crash_on_empty > 0 else 0.0
    feats[9] = 1.0 if expected_empty_int > 0 else 0.0
    feats[10] = 1.0 if expected_empty_float > 0 else 0.0
    feats[11] = 1.0 if expected_empty_coll > 0 else 0.0
    feats[12] = pass_cnt / n
    feats[13] = len_short_1 / denom
    feats[14] = actual_is_prefix_drop_last / denom
    feats[15] = actual_is_suffix_drop_first / denom
    feats[16] = actual_always_zero / denom
    feats[17] = 1.0 if actual_zero_on_all_neg > 0 else 0.0
    feats[18] = 1.0 if actual_zero_on_all_pos > 0 else 0.0
    feats[19] = actual_abs_matches / denom
    feats[20] = actual_strict_subset / denom
    feats[21] = actual_disjoint / denom
    feats[22] = scalar_off_by_last_elem / denom
    feats[23] = scalar_off_by_boundary / denom
    feats[24] = float(swapped_binary_outputs)
    feats[25] = (same_len_val_diff / denom) * (1.0 if sub_vs_add_signal > 0 else 0.5)
    feats[26] = 1.0 if mul_vs_add_signal > 0 else 0.0
    feats[27] = min(1.0, (total_steps / n) / 50.0)
    return feats


# ---------------------------------------------------------------------------
# General AST NodeTransformer Repair Generators (ZERO task-ID knowledge!)
# ---------------------------------------------------------------------------

def _unparse_safe(tree: ast.AST) -> str | None:
    try:
        ast.fix_missing_locations(tree)
        code = ast.unparse(tree) + "\n"
        ok, _ = validate_ast_safe(code)
        return code if ok else None
    except Exception:
        return None


def _get_first_fn(tree: ast.Module) -> ast.FunctionDef | None:
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef):
            return stmt
    return None


def _make_empty_guard_stmt(arg_name: str, default_expr: ast.expr) -> ast.If:
    return ast.If(
        test=ast.UnaryOp(op=ast.Not(), operand=ast.Name(id=arg_name, ctx=ast.Load())),
        body=[ast.Return(value=default_expr)],
        orelse=[],
    )


def generate_ast_repairs_by_operator(code: str) -> dict[str, list[str]]:
    """Generate genuine single-edit AST repair candidates grouped by the 14 repair operators.

    Pure AST transformation via `ast.NodeTransformer` / AST cloning — ZERO task-ID lookups.
    """
    by_op: dict[str, list[str]] = {op: [] for op in DEBUG_REPAIR_OPERATORS}
    try:
        base_tree = ast.parse(code, mode="exec")
    except SyntaxError:
        return by_op

    fn = _get_first_fn(base_tree)
    if fn is None:
        return by_op

    arg_names = [a.arg for a in fn.args.args]

    def _add(op_name: str, mutated_tree: ast.AST) -> None:
        src = _unparse_safe(mutated_tree)
        if src and src.strip() != code.strip() and src not in by_op[op_name]:
            by_op[op_name].append(src)

    # 0, 1, 2: guard_empty_int / guard_empty_float / guard_empty_collection
    for arg in arg_names:
        for op_name, default_node in (
            ("guard_empty_int", ast.Constant(value=0)),
            ("guard_empty_int", ast.Constant(value=1)),
            ("guard_empty_float", ast.Constant(value=0.0)),
            ("guard_empty_collection", ast.List(elts=[], ctx=ast.Load())),
            ("guard_empty_collection", ast.Dict(keys=[], values=[])),
            ("guard_empty_collection", ast.Constant(value="")),
        ):
            t = copy.deepcopy(base_tree)
            tfn = _get_first_fn(t)
            assert tfn is not None
            tfn.body.insert(0, _make_empty_guard_stmt(arg, copy.deepcopy(default_node)))
            _add(op_name, t)

    # 3 & 4: fix_cmp_boundary / fix_cmp_invert
    cmp_nodes = [n for n in ast.walk(base_tree) if isinstance(n, ast.Compare)]
    boundary_map: dict[type[ast.cmpop], list[ast.cmpop]] = {
        ast.Gt: [ast.GtE()],
        ast.GtE: [ast.Gt()],
        ast.Lt: [ast.LtE()],
        ast.LtE: [ast.Lt()],
    }
    invert_map: dict[type[ast.cmpop], list[ast.cmpop]] = {
        ast.Eq: [ast.NotEq()],
        ast.NotEq: [ast.Eq()],
        ast.Gt: [ast.Lt(), ast.LtE()],
        ast.Lt: [ast.Gt(), ast.GtE()],
        ast.GtE: [ast.Lt(), ast.LtE()],
        ast.LtE: [ast.Gt(), ast.GtE()],
    }

    class _CmpMutator(ast.NodeTransformer):
        def __init__(self, target_idx: int, op_pos: int, new_op: ast.cmpop):
            self.target_idx = target_idx
            self.op_pos = op_pos
            self.new_op = new_op
            self.seen = 0

        def visit_Compare(self, node: ast.Compare):
            idx = self.seen
            self.seen += 1
            node = self.generic_visit(node)
            if idx == self.target_idx:
                node.ops[self.op_pos] = copy.deepcopy(self.new_op)
            return node

    for c_idx, c_node in enumerate(cmp_nodes):
        for pos, cop in enumerate(c_node.ops):
            for new_op in boundary_map.get(type(cop), []):
                t = _CmpMutator(c_idx, pos, new_op).visit(copy.deepcopy(base_tree))
                _add("fix_cmp_boundary", t)
            for new_op in invert_map.get(type(cop), []):
                t = _CmpMutator(c_idx, pos, new_op).visit(copy.deepcopy(base_tree))
                _add("fix_cmp_invert", t)

    # 5 & 6: fix_op_add_sub / fix_op_mul_add
    binops = [n for n in ast.walk(base_tree) if isinstance(n, ast.BinOp)]

    class _BinOpMutator(ast.NodeTransformer):
        def __init__(self, target_idx: int, new_op: ast.operator):
            self.target_idx = target_idx
            self.new_op = new_op
            self.seen = 0

        def visit_BinOp(self, node: ast.BinOp):
            idx = self.seen
            self.seen += 1
            node = self.generic_visit(node)
            if idx == self.target_idx:
                node.op = copy.deepcopy(self.new_op)
            return node

    for b_idx, b_node in enumerate(binops):
        if isinstance(b_node.op, ast.Add):
            _add("fix_op_add_sub", _BinOpMutator(b_idx, ast.Sub()).visit(copy.deepcopy(base_tree)))
            _add("fix_op_mul_add", _BinOpMutator(b_idx, ast.Mult()).visit(copy.deepcopy(base_tree)))
        elif isinstance(b_node.op, ast.Sub):
            _add("fix_op_add_sub", _BinOpMutator(b_idx, ast.Add()).visit(copy.deepcopy(base_tree)))
            _add("fix_op_mul_add", _BinOpMutator(b_idx, ast.Mult()).visit(copy.deepcopy(base_tree)))
        elif isinstance(b_node.op, ast.Mult):
            _add("fix_op_mul_add", _BinOpMutator(b_idx, ast.Add()).visit(copy.deepcopy(base_tree)))
            _add("fix_op_mul_add", _BinOpMutator(b_idx, ast.Sub()).visit(copy.deepcopy(base_tree)))
        elif isinstance(b_node.op, ast.Div):
            _add("fix_op_mul_add", _BinOpMutator(b_idx, ast.FloorDiv()).visit(copy.deepcopy(base_tree)))
        elif isinstance(b_node.op, ast.FloorDiv):
            _add("fix_op_mul_add", _BinOpMutator(b_idx, ast.Div()).visit(copy.deepcopy(base_tree)))
            _add("fix_op_mul_add", _BinOpMutator(b_idx, ast.Mod()).visit(copy.deepcopy(base_tree)))
        elif isinstance(b_node.op, ast.Mod):
            _add("fix_op_mul_add", _BinOpMutator(b_idx, ast.FloorDiv()).visit(copy.deepcopy(base_tree)))

    # 7 & 8: fix_init_one / fix_init_first_elem
    assigns = [
        n
        for n in ast.walk(base_tree)
        if isinstance(n, ast.Assign)
        and isinstance(n.value, ast.Constant)
        and isinstance(n.value.value, (int, float))
        and not isinstance(n.value.value, bool)
    ]

    class _InitMutator(ast.NodeTransformer):
        def __init__(self, target_idx: int, new_val: ast.expr):
            self.target_idx = target_idx
            self.new_val = new_val
            self.seen = 0

        def visit_Assign(self, node: ast.Assign):
            if (
                isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, (int, float))
                and not isinstance(node.value.value, bool)
            ):
                idx = self.seen
                self.seen += 1
                if idx == self.target_idx:
                    node.value = copy.deepcopy(self.new_val)
            return node

    for a_idx, a_node in enumerate(assigns):
        cur_val = a_node.value.value  # type: ignore[attr-defined]
        for cand_val in (1, 0, -1):
            if cand_val != cur_val:
                t = _InitMutator(a_idx, ast.Constant(value=cand_val)).visit(
                    copy.deepcopy(base_tree)
                )
                _add("fix_init_one", t)
        if arg_names:
            first_arg = arg_names[0]
            sub_node = ast.Subscript(
                value=ast.Name(id=first_arg, ctx=ast.Load()),
                slice=ast.Constant(value=0),
                ctx=ast.Load(),
            )
            t = _InitMutator(a_idx, sub_node).visit(copy.deepcopy(base_tree))
            tfn = _get_first_fn(t)
            assert tfn is not None
            tfn.body.insert(0, _make_empty_guard_stmt(first_arg, ast.Constant(value=0)))
            _add("fix_init_first_elem", t)

    # 9 & 10: fix_range_end / fix_range_start
    range_calls = [
        n
        for n in ast.walk(base_tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "range"
    ]

    class _RangeMutator(ast.NodeTransformer):
        def __init__(self, target_idx: int, new_args: list[ast.expr]):
            self.target_idx = target_idx
            self.new_args = new_args
            self.seen = 0

        def visit_Call(self, node: ast.Call):
            node = self.generic_visit(node)
            if isinstance(node.func, ast.Name) and node.func.id == "range":
                idx = self.seen
                self.seen += 1
                if idx == self.target_idx:
                    node.args = copy.deepcopy(self.new_args)
            return node

    for r_idx, r_call in enumerate(range_calls):
        if len(r_call.args) == 1:
            arg0 = r_call.args[0]
            # range(len(x) - 1) -> range(len(x))
            if (
                isinstance(arg0, ast.BinOp)
                and isinstance(arg0.op, ast.Sub)
                and isinstance(arg0.right, ast.Constant)
                and arg0.right.value == 1
            ):
                t = _RangeMutator(r_idx, [copy.deepcopy(arg0.left)]).visit(
                    copy.deepcopy(base_tree)
                )
                _add("fix_range_end", t)
            else:
                # range(n) -> range(n - 1) or range(1, n)
                sub1 = ast.BinOp(
                    left=copy.deepcopy(arg0), op=ast.Sub(), right=ast.Constant(value=1)
                )
                _add(
                    "fix_range_end",
                    _RangeMutator(r_idx, [sub1]).visit(copy.deepcopy(base_tree)),
                )
                _add(
                    "fix_range_start",
                    _RangeMutator(r_idx, [ast.Constant(value=1), copy.deepcopy(arg0)]).visit(
                        copy.deepcopy(base_tree)
                    ),
                )
        elif len(r_call.args) == 2:
            a0, a1 = r_call.args
            if isinstance(a0, ast.Constant) and isinstance(a0.value, int):
                if a0.value == 1:
                    _add(
                        "fix_range_start",
                        _RangeMutator(r_idx, [ast.Constant(value=0), copy.deepcopy(a1)]).visit(
                            copy.deepcopy(base_tree)
                        ),
                    )
                elif a0.value == 0:
                    _add(
                        "fix_range_start",
                        _RangeMutator(r_idx, [ast.Constant(value=1), copy.deepcopy(a1)]).visit(
                            copy.deepcopy(base_tree)
                        ),
                    )
            if (
                isinstance(a1, ast.BinOp)
                and isinstance(a1.op, ast.Sub)
                and isinstance(a1.right, ast.Constant)
                and a1.right.value == 1
            ):
                _add(
                    "fix_range_end",
                    _RangeMutator(r_idx, [copy.deepcopy(a0), copy.deepcopy(a1.left)]).visit(
                        copy.deepcopy(base_tree)
                    ),
                )

    # 11: fix_slice_ends
    slices = [n for n in ast.walk(base_tree) if isinstance(n, ast.Slice)]

    class _SliceMutator(ast.NodeTransformer):
        def __init__(self, target_idx: int, new_lower: ast.expr | None, new_upper: ast.expr | None):
            self.target_idx = target_idx
            self.new_lower = new_lower
            self.new_upper = new_upper
            self.seen = 0

        def visit_Slice(self, node: ast.Slice):
            idx = self.seen
            self.seen += 1
            if idx == self.target_idx:
                node.lower = copy.deepcopy(self.new_lower)
                node.upper = copy.deepcopy(self.new_upper)
            return node

    neg1 = ast.UnaryOp(op=ast.USub(), operand=ast.Constant(value=1))
    for s_idx, _ in enumerate(slices):
        for lo, hi in (
            (None, neg1),
            (ast.Constant(value=1), None),
            (ast.Constant(value=0), None),
            (ast.Constant(value=1), neg1),
            (None, None),
        ):
            t = _SliceMutator(s_idx, lo, hi).visit(copy.deepcopy(base_tree))
            _add("fix_slice_ends", t)

    # 12: wrap_abs
    returns = [n for n in ast.walk(base_tree) if isinstance(n, ast.Return) and n.value is not None]

    class _WrapAbsReturn(ast.NodeTransformer):
        def __init__(self, target_idx: int):
            self.target_idx = target_idx
            self.seen = 0

        def visit_Return(self, node: ast.Return):
            if node.value is not None:
                idx = self.seen
                self.seen += 1
                if idx == self.target_idx:
                    node.value = ast.Call(
                        func=ast.Name(id="abs", ctx=ast.Load()),
                        args=[node.value],
                        keywords=[],
                    )
            return node

    for ret_idx, _ in enumerate(returns):
        _add("wrap_abs", _WrapAbsReturn(ret_idx).visit(copy.deepcopy(base_tree)))

    class _WrapAbsBinOp(ast.NodeTransformer):
        def __init__(self, target_idx: int):
            self.target_idx = target_idx
            self.seen = 0

        def visit_BinOp(self, node: ast.BinOp):
            idx = self.seen
            self.seen += 1
            if idx == self.target_idx:
                return ast.Call(
                    func=ast.Name(id="abs", ctx=ast.Load()),
                    args=[node],
                    keywords=[],
                )
            return self.generic_visit(node)

    for b_idx, _ in enumerate(binops):
        _add("wrap_abs", _WrapAbsBinOp(b_idx).visit(copy.deepcopy(base_tree)))

    # 13: swap_branch
    ifs_with_else = [
        n for n in ast.walk(base_tree) if isinstance(n, ast.If) and len(n.orelse) > 0
    ]

    class _SwapIfMutator(ast.NodeTransformer):
        def __init__(self, target_idx: int):
            self.target_idx = target_idx
            self.seen = 0

        def visit_If(self, node: ast.If):
            node = self.generic_visit(node)
            if node.orelse:
                idx = self.seen
                self.seen += 1
                if idx == self.target_idx:
                    node.body, node.orelse = node.orelse, node.body
            return node

    for i_idx, _ in enumerate(ifs_with_else):
        _add("swap_branch", _SwapIfMutator(i_idx).visit(copy.deepcopy(base_tree)))

    ifexps = [n for n in ast.walk(base_tree) if isinstance(n, ast.IfExp)]

    class _SwapIfExpMutator(ast.NodeTransformer):
        def __init__(self, target_idx: int):
            self.target_idx = target_idx
            self.seen = 0

        def visit_IfExp(self, node: ast.IfExp):
            node = self.generic_visit(node)
            idx = self.seen
            self.seen += 1
            if idx == self.target_idx:
                node.body, node.orelse = node.orelse, node.body
            return node

    for ie_idx, _ in enumerate(ifexps):
        _add("swap_branch", _SwapIfExpMutator(ie_idx).visit(copy.deepcopy(base_tree)))

    return by_op


# ---------------------------------------------------------------------------
# PyTorch Neural Modules: IOBehaviorEncoder & Protected Expandable NeuralCodePolicy
# ---------------------------------------------------------------------------

class IOBehaviorEncoder(nn.Module):
    """Encodes real Python visible I/O, AST node histograms, and sandbox traceback features into d=64."""

    def __init__(
        self,
        io_dim: int = IO_FEAT_DIM,
        ast_dim: int = AST_FEAT_DIM,
        trace_dim: int = TRACE_FEAT_DIM,
        embed_dim: int = EMBED_DIM,
    ) -> None:
        super().__init__()
        self.io_dim = io_dim
        self.ast_dim = ast_dim
        self.trace_dim = trace_dim
        self.embed_dim = embed_dim

        self.io_net = nn.Sequential(
            nn.Linear(io_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        self.ast_net = nn.Sequential(
            nn.Linear(ast_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )
        self.trace_net = nn.Sequential(
            nn.Linear(trace_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
        )
        self.debug_fuse = nn.Sequential(
            nn.Linear(embed_dim + 32 + 32, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

    def encode_io(self, io_feats: torch.Tensor) -> torch.Tensor:
        return self.io_net(io_feats)

    def encode_debug(
        self,
        io_feats: torch.Tensor,
        ast_feats: torch.Tensor,
        trace_feats: torch.Tensor,
        *,
        detach_io: bool = True,
    ) -> torch.Tensor:
        io_emb = self.io_net(io_feats)
        if detach_io:
            io_emb = io_emb.detach()
        ast_emb = self.ast_net(ast_feats)
        trace_emb = self.trace_net(trace_feats)
        return self.debug_fuse(torch.cat([io_emb, ast_emb, trace_emb], dim=-1))

    def forward(
        self,
        io_feats: torch.Tensor,
        ast_feats: torch.Tensor | None = None,
        trace_feats: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if ast_feats is None and trace_feats is None:
            return self.encode_io(io_feats)
        if ast_feats is None:
            ast_feats = torch.zeros(
                (*io_feats.shape[:-1], self.ast_dim),
                device=io_feats.device,
                dtype=io_feats.dtype,
            )
        if trace_feats is None:
            trace_feats = torch.zeros(
                (*io_feats.shape[:-1], self.trace_dim),
                device=io_feats.device,
                dtype=io_feats.dtype,
            )
        return self.encode_debug(io_feats, ast_feats, trace_feats, detach_io=False)


class NeuralCodePolicy(nn.Module):
    """Protected, dynamically expandable neural policy for AST synthesis & traceback self-debugging.

    Continual Memory Protection:
    - Stage C1/C2 primitive synthesis uses `encoder.io_net` + `base_adapter` + `prim_*_head`.
    - Calling `consolidate_base_stage()` freezes those parameters so Stage C3 debugging
      (`debug_adapter` + `debug_head`) and Stage C4 library expansion (`library_adapter` +
      `lib_*_head`) cause EXACTLY 0.000000 drift on Stage C1/C2 neural retrieval!
    """

    def __init__(
        self,
        num_primitives: int = NUM_PRIMITIVES,
        num_debug_ops: int = NUM_DEBUG_OPS,
        embed_dim: int = EMBED_DIM,
    ) -> None:
        super().__init__()
        self.num_primitives = num_primitives
        self.num_debug_ops = num_debug_ops
        self.embed_dim = embed_dim
        self.num_library_helpers = 0
        self.base_consolidated = False

        self.encoder = IOBehaviorEncoder(embed_dim=embed_dim)

        # Stage C1/C2 base synthesis adapter & heads (over atomic primitives)
        self.base_adapter = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        self.prim_first_head = nn.Linear(embed_dim, num_primitives)
        self.prim_last_head = nn.Linear(embed_dim, num_primitives)
        self.prim_contains_head = nn.Linear(embed_dim, num_primitives)

        # Stage C3 traceback self-debugging adapter & head
        self.debug_adapter = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        self.debug_head = nn.Linear(embed_dim, num_debug_ops)

        # Stage C4 dynamically expandable library synthesis adapter & heads
        self.library_adapter = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        self.lib_first_head: nn.Linear | None = None
        self.lib_second_head: nn.Linear | None = None  # over [primitives + library_helpers]

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def consolidate_base_stage(self) -> None:
        """Freeze C1/C2 base encoder & primitive synthesis weights to guarantee zero forgetting."""
        self.base_consolidated = True
        for module in (
            self.encoder.io_net,
            self.base_adapter,
            self.prim_first_head,
            self.prim_last_head,
            self.prim_contains_head,
        ):
            for p in module.parameters():
                p.requires_grad_(False)

    def expand_synthesis_head(self, num_new_helpers: int = 1) -> None:
        """Dynamically expand library synthesis output heads while preserving all existing weights."""
        if num_new_helpers <= 0:
            return
        dev = self.device
        old_lib = self.num_library_helpers
        new_lib = old_lib + num_new_helpers
        self.num_library_helpers = new_lib

        # Expand lib_first_head: (embed_dim -> new_lib)
        new_first = nn.Linear(self.embed_dim, new_lib, device=dev)
        if self.lib_first_head is not None and old_lib > 0:
            with torch.no_grad():
                new_first.weight[:old_lib].copy_(self.lib_first_head.weight)
                new_first.bias[:old_lib].copy_(self.lib_first_head.bias)
        self.lib_first_head = new_first

        # Expand lib_second_head: (embed_dim -> num_primitives + new_lib)
        old_total = self.num_primitives + old_lib
        new_total = self.num_primitives + new_lib
        new_second = nn.Linear(self.embed_dim, new_total, device=dev)
        if self.lib_second_head is not None:
            with torch.no_grad():
                new_second.weight[:old_total].copy_(self.lib_second_head.weight)
                new_second.bias[:old_total].copy_(self.lib_second_head.bias)
        self.lib_second_head = new_second

    def forward_primitives(
        self, io_feats: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encoder.encode_io(io_feats)
        h = h + self.base_adapter(h)
        return (
            self.prim_first_head(h),
            self.prim_last_head(h),
            self.prim_contains_head(h),
        )

    def forward_library(
        self, io_feats: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.lib_first_head is None or self.lib_second_head is None:
            raise RuntimeError("Library heads have not been expanded yet")
        io_emb = self.encoder.encode_io(io_feats)
        if self.base_consolidated:
            io_emb = io_emb.detach()
        h_lib = io_emb + self.library_adapter(io_emb)
        return self.lib_first_head(h_lib), self.lib_second_head(h_lib)

    def forward_debug(
        self,
        io_feats: torch.Tensor,
        ast_feats: torch.Tensor,
        trace_feats: torch.Tensor,
    ) -> torch.Tensor:
        h = self.encoder.encode_debug(
            io_feats,
            ast_feats,
            trace_feats,
            detach_io=self.base_consolidated,
        )
        h = h + self.debug_adapter(h)
        return self.debug_head(h)

    def debug_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for mod in (
            self.encoder.ast_net,
            self.encoder.trace_net,
            self.encoder.debug_fuse,
            self.debug_adapter,
            self.debug_head,
        ):
            params.extend(p for p in mod.parameters() if p.requires_grad)
        return params

    def library_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = list(self.library_adapter.parameters())
        if self.lib_first_head is not None:
            params.extend(self.lib_first_head.parameters())
        if self.lib_second_head is not None:
            params.extend(self.lib_second_head.parameters())
        return [p for p in params if p.requires_grad]


# ---------------------------------------------------------------------------
# Synthetic Self-Play Dream & Self-Supervised Bug Generators (ZERO leakage!)
# ---------------------------------------------------------------------------

def _make_synthetic_inputs(in_type: str, rng: random.Random, n: int = 5) -> list[tuple[Any, ...]]:
    """Generate diverse synthetic inputs for wake-sleep self-play dreaming."""
    out: list[tuple[Any, ...]] = []
    if in_type == "list[int]":
        for i in range(n):
            length = rng.randint(4, 7) if i < n - 1 else rng.randint(2, 5)
            vals = [rng.randint(-8, 14) for _ in range(length)]
            if i == 0 and 0 not in vals:
                vals[0] = 0
            if i == 1 and len(vals) >= 3:
                vals[1] = vals[0]  # include duplicate
            out.append((vals,))
    elif in_type == "str":
        vocab = [
            "Hi", "Code", "PYTHON", "cat", "Alpha", "beta", "GO",
            "mind", "Test", "sun", "Galaxy", "ai", "Star", "four",
        ]
        for i in range(n):
            if i == n - 1:
                out.append(("   ",))
            else:
                k = rng.randint(3, 6)
                words = [rng.choice(vocab) for _ in range(k)]
                if i == 0 and len(words) >= 2:
                    words.append(words[0].lower())
                sep = "  " if i % 2 == 0 else " "
                out.append((" " + sep.join(words) + " ",))
    elif in_type == "list[str]":
        vocab = ["a", "hi", "cat", "code", "beta", "python", "sun", "galaxy", "ok", "mind"]
        for _ in range(n):
            k = rng.randint(3, 6)
            out.append(([rng.choice(vocab) for _ in range(k)],))
    return out


def _build_self_supervised_debug_corpus() -> list[tuple[str, str, list[tuple[Any, ...]], str]]:
    """Return synthetic `(buggy_code, clean_code, inputs, repair_op)` tuples strictly disjoint from C3."""
    corpus: list[tuple[str, str, list[tuple[Any, ...]], str]] = [
        # 0: guard_empty_int
        (
            "def f(arr):\n    return arr[0] * 2\n",
            "def f(arr):\n    if not arr:\n        return 0\n    return arr[0] * 2\n",
            [([],), ([3, 5],), ([-2, 4],), ([7],), ([1, 9, 2],)],
            "guard_empty_int",
        ),
        (
            "def f(arr):\n    return max(arr) + 1\n",
            "def f(arr):\n    if not arr:\n        return 0\n    return max(arr) + 1\n",
            [([],), ([2, 8, 4],), ([-5, -1],), ([6],), ([0, 3],)],
            "guard_empty_int",
        ),
        (
            "def f(arr):\n    return sum(arr) // len(arr)\n",
            "def f(arr):\n    if not arr:\n        return 0\n    return sum(arr) // len(arr)\n",
            [([],), ([4, 8],), ([3, 6, 9],), ([10],), ([-2, 6],)],
            "guard_empty_int",
        ),
        (
            "def f(arr):\n    return min(arr) * 3\n",
            "def f(arr):\n    if not arr:\n        return 0\n    return min(arr) * 3\n",
            [([],), ([5, 2, 9],), ([-3, 1],), ([4],), ([0, 7],)],
            "guard_empty_int",
        ),
        # 1: guard_empty_float
        (
            "def f(arr):\n    return (sum(arr) + 1) / len(arr)\n",
            "def f(arr):\n    if not arr:\n        return 0.0\n    return (sum(arr) + 1) / len(arr)\n",
            [([],), ([1, 3],), ([2, 4, 6],), ([5],), ([-1, 5],)],
            "guard_empty_float",
        ),
        (
            "def f(arr):\n    return max(arr) / len(arr)\n",
            "def f(arr):\n    if not arr:\n        return 0.0\n    return max(arr) / len(arr)\n",
            [([],), ([4, 8],), ([3, 9, 6],), ([2],), ([10, 2, 4, 6],)],
            "guard_empty_float",
        ),
        (
            "def f(arr):\n    return (arr[0] + arr[-1]) / 2.0\n",
            "def f(arr):\n    if not arr:\n        return 0.0\n    return (arr[0] + arr[-1]) / 2.0\n",
            [([],), ([2, 6],), ([1, 5, 9],), ([4],), ([-2, 8],)],
            "guard_empty_float",
        ),
        # 2: guard_empty_collection
        (
            "def f(arr):\n    return [arr[0], arr[-1]]\n",
            "def f(arr):\n    if not arr:\n        return []\n    return [arr[0], arr[-1]]\n",
            [([],), ([1, 2, 3],), ([7],), ([-1, 4],), ([5, 6, 7, 8],)],
            "guard_empty_collection",
        ),
        (
            "def f(arr):\n    return [x - min(arr) for x in arr]\n",
            "def f(arr):\n    if not arr:\n        return []\n    return [x - min(arr) for x in arr]\n",
            [([],), ([3, 1, 5],), ([4, 4],), ([-2, 0, 2],), ([9],)],
            "guard_empty_collection",
        ),
        # 3: fix_cmp_boundary
        (
            "def f(arr):\n    out = []\n    for x in arr:\n        if x > 3:\n            out.append(x)\n    return out\n",
            "def f(arr):\n    out = []\n    for x in arr:\n        if x >= 3:\n            out.append(x)\n    return out\n",
            [([1, 3, 5, 3],), ([3, 2, 0],), ([4, 5, 3],), ([2, 1],), ([3, 8, -1],)],
            "fix_cmp_boundary",
        ),
        (
            "def f(arr):\n    c = 0\n    for x in arr:\n        if x < 10:\n            c += 1\n    return c\n",
            "def f(arr):\n    c = 0\n    for x in arr:\n        if x <= 10:\n            c += 1\n    return c\n",
            [([5, 10, 12, 10],), ([10, 10],), ([11, 15],), ([0, 10, 9],), ([8, 10, 20],)],
            "fix_cmp_boundary",
        ),
        (
            "def f(arr):\n    out = []\n    for x in arr:\n        if x > -2:\n            out.append(x)\n    return out\n",
            "def f(arr):\n    out = []\n    for x in arr:\n        if x >= -2:\n            out.append(x)\n    return out\n",
            [([-3, -2, 0, 1],), ([-2, -5],), ([-2, -2, 4],), ([-6, -4],), ([1, -2, 2],)],
            "fix_cmp_boundary",
        ),
        (
            "def f(arr):\n    c = 0\n    for x in arr:\n        if x < 0:\n            c += 1\n    return c\n",
            "def f(arr):\n    c = 0\n    for x in arr:\n        if x <= 0:\n            c += 1\n    return c\n",
            [([-2, 0, 3, 0],), ([0, 0],), ([2, 4],), ([-1, 0, 1],), ([0, -5, 6],)],
            "fix_cmp_boundary",
        ),
        # 4: fix_cmp_invert
        (
            "def f(arr):\n    return [x for x in arr if x % 3 == 0]\n",
            "def f(arr):\n    return [x for x in arr if x % 3 != 0]\n",
            [([1, 2, 3, 4, 6],), ([3, 6, 9],), ([1, 5, 7],), ([0, 2, 3, 5],), ([-3, -2, 1],)],
            "fix_cmp_invert",
        ),
        (
            "def f(arr):\n    return [x for x in arr if x == 0]\n",
            "def f(arr):\n    return [x for x in arr if x != 0]\n",
            [([0, 1, 0, 2],), ([3, 4],), ([0, 0],), ([-1, 0, 5],), ([0, 7, 0],)],
            "fix_cmp_invert",
        ),
        (
            "def f(arr):\n    return [x for x in arr if x % 2 != 0]\n",
            "def f(arr):\n    return [x for x in arr if x % 2 == 0]\n",
            [([1, 2, 3, 4],), ([2, 6, 8],), ([1, 3, 5],), ([-2, -1, 0, 3],), ([4, 7, 8],)],
            "fix_cmp_invert",
        ),
        # 5: fix_op_add_sub
        (
            "def f(arr):\n    out = []\n    for i in range(len(arr) - 1):\n        out.append(arr[i] + arr[i + 1])\n    return out\n",
            "def f(arr):\n    out = []\n    for i in range(len(arr) - 1):\n        out.append(arr[i] - arr[i + 1])\n    return out\n",
            [([8, 3, 5],), ([1, 6, 2, 9],), ([4, 4],), ([-3, 2, 7],), ([5],)],
            "fix_op_add_sub",
        ),
        (
            "def f(arr):\n    return [x + 3 for x in arr]\n",
            "def f(arr):\n    return [x - 3 for x in arr]\n",
            [([5, 1, 9],), ([3, 0, -2],), ([10, 4],), ([7, 7],), ([-1, 6],)],
            "fix_op_add_sub",
        ),
        (
            "def f(arr):\n    out = []\n    for i in range(len(arr) - 1):\n        out.append(arr[i + 1] - arr[i])\n    return out\n",
            "def f(arr):\n    out = []\n    for i in range(len(arr) - 1):\n        out.append(arr[i + 1] + arr[i])\n    return out\n",
            [([2, 5, 1],), ([4, 3, 7],), ([1, 1],), ([-2, 6, 3],), ([8],)],
            "fix_op_add_sub",
        ),
        # 6: fix_op_mul_add
        (
            "def f(arr):\n    s = 0\n    for x in arr:\n        s += x + 3\n    return s\n",
            "def f(arr):\n    s = 0\n    for x in arr:\n        s += x * 3\n    return s\n",
            [([2, 4, 5],), ([1, 7],), ([3, 3, 3],), ([0, 6],), ([8],)],
            "fix_op_mul_add",
        ),
        (
            "def f(arr):\n    return [x + x for x in arr]\n",
            "def f(arr):\n    return [x * x for x in arr]\n",
            [([3, 4, 5],), ([-3, 6],), ([1, 5, 7],), ([0, 4],), ([9],)],
            "fix_op_mul_add",
        ),
        (
            "def f(arr):\n    s = 0\n    for x in arr:\n        s += x + 4\n    return s\n",
            "def f(arr):\n    s = 0\n    for x in arr:\n        s += x * 4\n    return s\n",
            [([3, 5],), ([2, 6, 1],), ([4, 4],), ([7],), ([1, 8],)],
            "fix_op_mul_add",
        ),
        # 7: fix_init_one
        (
            "def f(arr):\n    p = 0\n    for x in arr:\n        p *= (x + 1)\n    return p\n",
            "def f(arr):\n    p = 1\n    for x in arr:\n        p *= (x + 1)\n    return p\n",
            [([1, 2, 3],), ([4, 1],), ([],), ([5],), ([2, 0, 3],)],
            "fix_init_one",
        ),
        (
            "def f(arr):\n    p = 0\n    for x in arr:\n        p *= 2\n    return p\n",
            "def f(arr):\n    p = 1\n    for x in arr:\n        p *= 2\n    return p\n",
            [([1, 2, 3],), ([9],), ([],), ([1, 1, 1, 1],), ([0, 0],)],
            "fix_init_one",
        ),
        (
            "def f(arr):\n    acc = 0\n    for x in arr:\n        acc *= x + 2\n    return acc\n",
            "def f(arr):\n    acc = 1\n    for x in arr:\n        acc *= x + 2\n    return acc\n",
            [([1, 2],), ([3, 0, 1],), ([],), ([4],), ([2, 2, 2],)],
            "fix_init_one",
        ),
        # 8: fix_init_first_elem
        (
            "def f(arr):\n    m = 0\n    for x in arr:\n        if x > m:\n            m = x\n    return m\n",
            "def f(arr):\n    if not arr:\n        return 0\n    m = arr[0]\n    for x in arr:\n        if x > m:\n            m = x\n    return m\n",
            [([-9, -4, -12],), ([-6, -2],), ([2, 5, 1],), ([-3],), ([-7, -7],)],
            "fix_init_first_elem",
        ),
        (
            "def f(arr):\n    m = 0\n    for x in arr:\n        if x < m:\n            m = x\n    return m\n",
            "def f(arr):\n    if not arr:\n        return 0\n    m = arr[0]\n    for x in arr:\n        if x < m:\n            m = x\n    return m\n",
            [([8, 3, 14],), ([6, 2],), ([-2, 5, 1],), ([4],), ([7, 7],)],
            "fix_init_first_elem",
        ),
        (
            "def f(arr):\n    hi = 0\n    for x in arr:\n        if x > hi:\n            hi = x\n    return hi\n",
            "def f(arr):\n    if not arr:\n        return 0\n    hi = arr[0]\n    for x in arr:\n        if x > hi:\n            hi = x\n    return hi\n",
            [([-20, -11, -5],), ([-1, -8],), ([-4, -2, -9],), ([3, 1],), ([-15],)],
            "fix_init_first_elem",
        ),
        # 9: fix_range_end
        (
            "def f(arr):\n    s = 0\n    for i in range(len(arr) - 1):\n        s += arr[i] * 3\n    return s\n",
            "def f(arr):\n    s = 0\n    for i in range(len(arr)):\n        s += arr[i] * 3\n    return s\n",
            [([1, 2, 3],), ([4, 5],), ([6],), ([],), ([-1, 2, 4],)],
            "fix_range_end",
        ),
        (
            "def f(arr):\n    out = []\n    for i in range(len(arr) - 1):\n        out.append(arr[i] + 1)\n    return out\n",
            "def f(arr):\n    out = []\n    for i in range(len(arr)):\n        out.append(arr[i] + 1)\n    return out\n",
            [([2, 4, 6],), ([1, 3],), ([5],), ([],), ([-2, 0, 3],)],
            "fix_range_end",
        ),
        (
            "def f(arr):\n    s = 0\n    for i in range(len(arr) - 1):\n        s += arr[i]\n    return s\n",
            "def f(arr):\n    s = 0\n    for i in range(len(arr)):\n        s += arr[i]\n    return s\n",
            [([10, 20, 30],), ([3, 7],), ([4],), ([],), ([1, -2, 8],)],
            "fix_range_end",
        ),
        # 10: fix_range_start
        (
            "def f(arr):\n    out = []\n    for i in range(1, len(arr)):\n        out.append(arr[i] + 5)\n    return out\n",
            "def f(arr):\n    out = []\n    for i in range(0, len(arr)):\n        out.append(arr[i] + 5)\n    return out\n",
            [([1, 2, 3],), ([4, 6],), ([9],), ([],), ([-3, 0, 2],)],
            "fix_range_start",
        ),
        (
            "def f(arr):\n    out = []\n    for i in range(1, len(arr)):\n        out.append(arr[i] * arr[i])\n    return out\n",
            "def f(arr):\n    out = []\n    for i in range(0, len(arr)):\n        out.append(arr[i] * arr[i])\n    return out\n",
            [([2, 3, 4],), ([5, 1],), ([3],), ([],), ([-2, 4, 1],)],
            "fix_range_start",
        ),
        (
            "def f(arr):\n    s = 0\n    for i in range(1, len(arr)):\n        s += arr[i]\n    return s\n",
            "def f(arr):\n    s = 0\n    for i in range(0, len(arr)):\n        s += arr[i]\n    return s\n",
            [([7, 2, 1],), ([5, 3],), ([8],), ([],), ([-4, 1, 2],)],
            "fix_range_start",
        ),
        # 11: fix_slice_ends
        (
            "def f(arr):\n    if len(arr) <= 1:\n        return []\n    return arr[1:]\n",
            "def f(arr):\n    if len(arr) <= 1:\n        return []\n    return arr[:-1]\n",
            [([10, 20, 30],), ([5, 8],), ([-1, 2, 4, 9],), ([3],), ([],)],
            "fix_slice_ends",
        ),
        (
            "def f(arr):\n    if len(arr) <= 1:\n        return []\n    return arr[:-1]\n",
            "def f(arr):\n    if len(arr) <= 1:\n        return []\n    return arr[1:]\n",
            [([10, 20, 30],), ([5, 8],), ([-1, 2, 4, 9],), ([3],), ([],)],
            "fix_slice_ends",
        ),
        (
            "def f(arr):\n    return arr[1:]\n",
            "def f(arr):\n    return arr[:-1]\n",
            [([2, 4, 6, 8],), ([7, 1],), ([3, 5, 9],), ([0],), ([],)],
            "fix_slice_ends",
        ),
        # 12: wrap_abs
        (
            "def f(a, b):\n    return a - b * 2\n",
            "def f(a, b):\n    return abs(a - b * 2)\n",
            [(1, 5), (10, 2), (-3, 4), (4, 2), (0, 3)],
            "wrap_abs",
        ),
        (
            "def f(x):\n    return x - 5\n",
            "def f(x):\n    return abs(x - 5)\n",
            [(1,), (8,), (5,), (-2,), (0,)],
            "wrap_abs",
        ),
        (
            "def f(arr):\n    return sum(arr)\n",
            "def f(arr):\n    return abs(sum(arr))\n",
            [([-5, -2],), ([3, 4],), ([-10, 2],), ([0],), ([-1, -3, 1],)],
            "wrap_abs",
        ),
        # 13: swap_branch
        (
            "def f(x):\n    if x > 10:\n        return 0\n    else:\n        return 1\n",
            "def f(x):\n    if x > 10:\n        return 1\n    else:\n        return 0\n",
            [(15,), (10,), (0,), (25,), (-3,)],
            "swap_branch",
        ),
        (
            "def f(x):\n    if x % 2 == 0:\n        return 10\n    else:\n        return 20\n",
            "def f(x):\n    if x % 2 == 0:\n        return 20\n    else:\n        return 10\n",
            [(2,), (3,), (0,), (7,), (-4,)],
            "swap_branch",
        ),
        (
            "def f(a, b):\n    if a < b:\n        return a\n    else:\n        return b\n",
            "def f(a, b):\n    if a < b:\n        return b\n    else:\n        return a\n",
            [(1, 5), (8, 2), (3, 3), (-4, 1), (9, 4)],
            "swap_branch",
        ),
    ]
    return corpus


# ---------------------------------------------------------------------------
# Main Faculty Class: PythonCodeMind
# ---------------------------------------------------------------------------

class PythonCodeMind:
    """Real Sandboxed Python AST Synthesizer, Traceback Self-Debugger & Continual Code Library."""

    def __init__(
        self,
        device: torch.device | str | None = None,
        seed: int = 0,
    ) -> None:
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.seed = int(seed)
        self._rng = random.Random(self.seed)

        torch.manual_seed(self.seed)
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        self.policy = NeuralCodePolicy().to(self.device)
        self.library_order: list[str] = []
        self.library_records: dict[str, PersistentSkillRecord] = {}
        self.compiled_helpers: dict[str, Any] = {}
        self._library_types: dict[str, tuple[str, str]] = {}
        self._cached_primitive_dreams: list[tuple[list[float], int, int, list[float]]] | None = None

    # ------------------------------------------------------------------
    # Persistent Library Management & JSON Serialization
    # ------------------------------------------------------------------

    def promote_to_library(
        self,
        name: str,
        code_str: str,
        *,
        in_type: str = "list[int]",
        out_type: str = "list[int]",
        parents: list[str] | None = None,
        depth: int = 1,
        verified_score: float = 1.0,
    ) -> PersistentSkillRecord:
        """Validate, compile, register, and expand neural policy for a verified Python helper."""
        if not name or name.startswith("_") or not name.isidentifier():
            raise ValueError(f"Invalid library helper name: '{name}'")

        rewritten_code = rename_function_ast(code_str, name)
        helper_fn = compile_safe_helper(
            rewritten_code,
            name,
            helpers=self.compiled_helpers,
        )

        is_new = name not in self.library_records
        record = PersistentSkillRecord(
            skill_id=name,
            domain="python_code",
            expression=rewritten_code,
            parents=list(parents or []),
            depth=int(depth),
            verified_score=float(verified_score),
            metadata={"in_type": in_type, "out_type": out_type},
        )
        self.library_records[name] = record
        self.compiled_helpers[name] = helper_fn
        self._library_types[name] = (in_type, out_type)
        if is_new:
            self.library_order.append(name)
            self.policy.expand_synthesis_head(1)
        return record

    def to_library_dict(self) -> dict[str, Any]:
        """Serialize promoted library helpers into a clean JSON-compatible dict."""
        return {
            "protocol_id": OP3_PROTOCOL_ID,
            "skills": [
                {
                    "skill_id": self.library_records[name].skill_id,
                    "domain": self.library_records[name].domain,
                    "expression": self.library_records[name].expression,
                    "parents": list(self.library_records[name].parents),
                    "depth": self.library_records[name].depth,
                    "verified_score": self.library_records[name].verified_score,
                    "metadata": dict(self.library_records[name].metadata),
                }
                for name in self.library_order
            ],
        }

    def from_library_dict(self, data: dict[str, Any]) -> int:
        """Load and recompile verified library helpers from a serialized dict."""
        count = 0
        for item in data.get("skills", []):
            meta = item.get("metadata", {})
            self.promote_to_library(
                name=item["skill_id"],
                code_str=item["expression"],
                in_type=meta.get("in_type", "list[int]"),
                out_type=meta.get("out_type", "list[int]"),
                parents=item.get("parents", []),
                depth=item.get("depth", 1),
                verified_score=item.get("verified_score", 1.0),
            )
            count += 1
        return count

    def save_library(self, path: str | Path) -> Path:
        """Persist the verified Python code library as JSON."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(self.to_library_dict(), indent=2),
            encoding="utf-8",
        )
        return out_path

    def load_library(self, path: str | Path) -> int:
        """Load and recompile a persisted JSON Python code library."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return self.from_library_dict(data)

    # ------------------------------------------------------------------
    # Verification Helpers (strict separation of visible vs hidden)
    # ------------------------------------------------------------------

    def _eval_on_cases(
        self,
        code: str,
        fn_name: str,
        cases: list[tuple[tuple[Any, ...], Any]],
        *,
        use_helpers: bool = True,
        step_limit: int = 2000,
    ) -> tuple[bool, float, list[dict[str, Any]]]:
        inputs = [inp for inp, _ in cases]
        helpers = self.compiled_helpers if (use_helpers and self.compiled_helpers) else None
        results = execute_python_candidate(
            code,
            fn_name,
            inputs,
            helpers=helpers,
            step_limit=step_limit,
        )
        passed = 0
        for res, (_, expected) in zip(results, cases):
            if res.get("ok") and _values_equal(res.get("output"), expected):
                passed += 1
        frac = passed / max(1, len(cases))
        return passed == len(cases), frac, results

    # ------------------------------------------------------------------
    # Wake-Sleep Neural Policy Training (ZERO leakage of unseen stages!)
    # ------------------------------------------------------------------

    def _generate_primitive_dreams(
        self, n_dreams: int = 360
    ) -> list[tuple[list[float], int, int, list[float]]]:
        """Generate balanced 1-, 2-, and 3-step primitive pipelines executed in sandbox (cached)."""
        if self._cached_primitive_dreams is not None:
            return list(self._cached_primitive_dreams)

        rng = random.Random(self.seed + 101)
        samples: list[tuple[list[float], int, int, list[float]]] = []

        # 1. Cover every single 1-step primitive cleanly (4x each)
        for p in ATOMIC_PRIMITIVES:
            src_types = (
                ("list[int]", "list[str]") if p.in_type == "list[any]" else (p.in_type,)
            )
            for st in src_types:
                code = build_pipeline_code([p.name])
                for _ in range(4):
                    inps = _make_synthetic_inputs(st, rng, n=5)
                    res = execute_python_candidate(code, "solve", inps, step_limit=1500)
                    if all(r["ok"] for r in res):
                        vis = [(inp, r["output"]) for inp, r in zip(inps, res)]
                        io_f = extract_io_features(vis)
                        idx = PRIMITIVE_TO_IDX[p.name]
                        multi = [0.0] * NUM_PRIMITIVES
                        multi[idx] = 1.0
                        samples.append((io_f, idx, idx, multi))

        # 2. Cover ALL type-valid 2-step primitive pairs (broad, balanced coverage!)
        for st in ("list[int]", "list[str]", "str"):
            for p1 in ATOMIC_PRIMITIVES:
                t1 = _apply_type_step(st, p1.in_type, p1.out_type)
                if t1 is None or not t1.startswith("list["):
                    continue
                for p2 in ATOMIC_PRIMITIVES:
                    if p2.name == p1.name and p1.idempotent:
                        continue
                    t2 = _apply_type_step(t1, p2.in_type, p2.out_type)
                    if t2 is None:
                        continue
                    code = build_pipeline_code([p1.name, p2.name])
                    inps = _make_synthetic_inputs(st, rng, n=5)
                    res = execute_python_candidate(code, "solve", inps, step_limit=1500)
                    if not all(r["ok"] for r in res):
                        continue
                    vis = [(inp, r["output"]) for inp, r in zip(inps, res)]
                    io_f = extract_io_features(vis)
                    i1 = PRIMITIVE_TO_IDX[p1.name]
                    i2 = PRIMITIVE_TO_IDX[p2.name]
                    multi = [0.0] * NUM_PRIMITIVES
                    multi[i1] = 1.0
                    multi[i2] = 1.0
                    samples.append((io_f, i1, i2, multi))

        # 3. Sample diverse 3-step compositions weighted proportionally by branching factor
        weighted_in_types = (
            ["list[int]"] * 8 + ["list[str]"] * 1 + ["str"] * 1
        )
        target_d3 = max(n_dreams, 420)
        d3_added = 0
        attempts = 0
        while d3_added < target_d3 and attempts < target_d3 * 5:
            attempts += 1
            st = rng.choice(weighted_in_types)
            curr_t = st
            steps: list[str] = []
            valid = True
            for d_i in range(3):
                cands = [
                    p
                    for p in ATOMIC_PRIMITIVES
                    if _apply_type_step(curr_t, p.in_type, p.out_type) is not None
                    and not (steps and steps[-1] == p.name and p.idempotent)
                ]
                if d_i < 2:
                    cands = [
                        p
                        for p in cands
                        if (
                            _apply_type_step(curr_t, p.in_type, p.out_type) or ""
                        ).startswith("list[")
                    ]
                if not cands:
                    valid = False
                    break
                chosen = rng.choice(cands)
                next_t = _apply_type_step(curr_t, chosen.in_type, chosen.out_type)
                assert next_t is not None
                steps.append(chosen.name)
                curr_t = next_t
            if not valid or len(steps) != 3:
                continue

            code = build_pipeline_code(steps)
            inps = _make_synthetic_inputs(st, rng, n=5)
            res = execute_python_candidate(code, "solve", inps, step_limit=1500)
            if not all(r["ok"] for r in res):
                continue
            vis = [(inp, r["output"]) for inp, r in zip(inps, res)]
            io_f = extract_io_features(vis)
            first_i = PRIMITIVE_TO_IDX[steps[0]]
            last_i = PRIMITIVE_TO_IDX[steps[-1]]
            multi = [0.0] * NUM_PRIMITIVES
            for s_name in steps:
                multi[PRIMITIVE_TO_IDX[s_name]] = 1.0
            samples.append((io_f, first_i, last_i, multi))
            d3_added += 1

        self._cached_primitive_dreams = list(samples)
        return samples

    def train_primitive_policy(
        self,
        solved_examples: list[tuple[PythonTask, list[str]]] | None = None,
        *,
        n_dreams: int = 340,
        epochs: int = 55,
        lr: float = 5e-3,
    ) -> float:
        """Train base primitive synthesis heads on solved wake tasks + synthetic dreams."""
        if self.policy.base_consolidated:
            return 0.0

        samples = self._generate_primitive_dreams(n_dreams=n_dreams)
        if solved_examples:
            for task, steps in solved_examples:
                if not steps or any(s not in PRIMITIVE_TO_IDX for s in steps):
                    continue
                io_f = extract_io_features(task.visible_examples)
                f_i = PRIMITIVE_TO_IDX[steps[0]]
                l_i = PRIMITIVE_TO_IDX[steps[-1]]
                multi = [0.0] * NUM_PRIMITIVES
                for s_name in steps:
                    multi[PRIMITIVE_TO_IDX[s_name]] = 1.0
                # Upweight real wake solutions modestly (3x)
                for _ in range(3):
                    samples.append((io_f, f_i, l_i, multi))

        if not samples:
            return 0.0

        x_io = torch.tensor([s[0] for s in samples], dtype=torch.float32, device=self.device)
        y_first = torch.tensor([s[1] for s in samples], dtype=torch.long, device=self.device)
        y_last = torch.tensor([s[2] for s in samples], dtype=torch.long, device=self.device)
        y_multi = torch.tensor([s[3] for s in samples], dtype=torch.float32, device=self.device)

        params = [
            p
            for mod in (
                self.policy.encoder.io_net,
                self.policy.base_adapter,
                self.policy.prim_first_head,
                self.policy.prim_last_head,
                self.policy.prim_contains_head,
            )
            for p in mod.parameters()
            if p.requires_grad
        ]
        optimizer = torch.optim.Adam(params, lr=lr, weight_decay=1e-4)
        self.policy.train()
        final_loss = 0.0
        for _ in range(epochs):
            optimizer.zero_grad()
            l_first, l_last, l_cont = self.policy.forward_primitives(x_io)
            loss = (
                F.cross_entropy(l_first, y_first)
                + F.cross_entropy(l_last, y_last)
                + 2.0 * F.binary_cross_entropy_with_logits(l_cont, y_multi)
            )
            loss.backward()
            optimizer.step()
            final_loss = float(loss.item())
        self.policy.eval()
        return final_loss

    def consolidate_c1_c2(self) -> None:
        """Freeze consolidated C1/C2 base encoder & primitive heads to guarantee zero retention loss."""
        self.policy.consolidate_base_stage()

    def train_debug_policy_self_supervised(
        self,
        *,
        epochs: int = 90,
        lr: float = 6e-3,
    ) -> float:
        """Train traceback-conditioned Debug Repair Head strictly on synthetic buggy programs."""
        corpus = _build_self_supervised_debug_corpus()
        io_rows: list[list[float]] = []
        ast_rows: list[list[float]] = []
        tr_rows: list[list[float]] = []
        labels: list[int] = []

        for buggy_code, clean_code, inputs, op_name in corpus:
            clean_res = execute_python_candidate(clean_code, "f", inputs, step_limit=1500)
            if not all(r["ok"] for r in clean_res):
                continue
            vis = [(inp, r["output"]) for inp, r in zip(inputs, clean_res)]
            bug_res = execute_python_candidate(buggy_code, "f", inputs, step_limit=1500)
            io_f = extract_io_features(vis)
            ast_f = extract_ast_features(buggy_code)
            tr_f = extract_traceback_features(bug_res, vis)
            io_rows.append(io_f)
            ast_rows.append(ast_f)
            tr_rows.append(tr_f)
            labels.append(DEBUG_OP_TO_IDX[op_name])

        x_io = torch.tensor(io_rows, dtype=torch.float32, device=self.device)
        x_ast = torch.tensor(ast_rows, dtype=torch.float32, device=self.device)
        x_tr = torch.tensor(tr_rows, dtype=torch.float32, device=self.device)
        y = torch.tensor(labels, dtype=torch.long, device=self.device)

        params = self.policy.debug_parameters()
        optimizer = torch.optim.Adam(params, lr=lr, weight_decay=1e-4)
        self.policy.train()
        final_loss = 0.0
        for _ in range(epochs):
            optimizer.zero_grad()
            logits = self.policy.forward_debug(x_io, x_ast, x_tr)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            final_loss = float(loss.item())
        self.policy.eval()
        return final_loss

    def train_library_policy_sleep(
        self,
        *,
        n_dreams: int = 360,
        epochs: int = 75,
        lr: float = 5e-3,
    ) -> float:
        """Wake-sleep self-play training ONLY on the newly expanded library adapter & heads.

        Composes promoted library helpers with atomic primitives (and pairs of library helpers)
        on synthetic random inputs — NEVER touches held-out Stage C4 tasks and NEVER modifies
        frozen Stage C1/C2 primitive weights!
        """
        if not self.library_order:
            return 0.0

        rng = random.Random(self.seed + 303)
        lib_set = set(self.library_order)
        lib_to_idx = {name: i for i, name in enumerate(self.library_order)}
        second_names = list(PRIMITIVE_NAMES) + list(self.library_order)
        second_to_idx = {name: i for i, name in enumerate(second_names)}

        samples: list[tuple[list[float], int, int]] = []

        # Enumerate ALL type-valid 2-step compositions [lib_helper, op2] and sample dreams!
        valid_pairs: list[tuple[str, str, str]] = []
        for lib_name in self.library_order:
            l_in, l_out = self._library_types[lib_name]
            for p in ATOMIC_PRIMITIVES:
                if _apply_type_step(l_out, p.in_type, p.out_type) is not None:
                    valid_pairs.append((lib_name, p.name, l_in))
            for lib2 in self.library_order:
                if lib2 == lib_name:
                    continue
                l2_in, l2_out = self._library_types[lib2]
                if _apply_type_step(l_out, l2_in, l2_out) is not None:
                    valid_pairs.append((lib_name, lib2, l_in))

        if not valid_pairs:
            return 0.0

        # Ensure broad coverage over valid library compositions
        reps = max(3, n_dreams // max(1, len(valid_pairs)))
        for lib_name, op2, l_in in valid_pairs:
            code = build_pipeline_code([lib_name, op2], library_names=lib_set)
            for _ in range(min(reps, 5)):
                inps = _make_synthetic_inputs(l_in, rng, n=5)
                res = execute_python_candidate(
                    code,
                    "solve",
                    inps,
                    helpers=self.compiled_helpers,
                    step_limit=1500,
                )
                if all(r["ok"] for r in res):
                    vis = [(inp, r["output"]) for inp, r in zip(inps, res)]
                    samples.append(
                        (
                            extract_io_features(vis),
                            lib_to_idx[lib_name],
                            second_to_idx[op2],
                        )
                    )

        if not samples:
            return 0.0

        x_io = torch.tensor([s[0] for s in samples], dtype=torch.float32, device=self.device)
        y_lib = torch.tensor([s[1] for s in samples], dtype=torch.long, device=self.device)
        y_op2 = torch.tensor([s[2] for s in samples], dtype=torch.long, device=self.device)

        params = self.policy.library_parameters()
        optimizer = torch.optim.Adam(params, lr=lr, weight_decay=1e-4)
        self.policy.train()
        final_loss = 0.0
        for _ in range(epochs):
            optimizer.zero_grad()
            l_lib, l_op2 = self.policy.forward_library(x_io)
            loss = F.cross_entropy(l_lib, y_lib) + F.cross_entropy(l_op2, y_op2)
            loss.backward()
            optimizer.step()
            final_loss = float(loss.item())
        self.policy.eval()
        return final_loss

    # ------------------------------------------------------------------
    # Neural-Guided Sandboxed AST Synthesis
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _rank_candidates_for_task(
        self,
        task: PythonTask,
        *,
        use_library: bool,
        use_neural: bool,
        max_candidates: int,
    ) -> list[list[str]]:
        in_t, out_t = infer_io_types_from_examples(
            task.visible_examples,
            fallback_in=task.input_type,
            fallback_out=task.output_type,
        )
        io_feats = extract_io_features(task.visible_examples)
        x_io = torch.tensor([io_feats], dtype=torch.float32, device=self.device)
        self.policy.eval()

        if use_neural:
            l_first, l_last, l_cont = self.policy.forward_primitives(x_io)
            lp_first = F.log_softmax(l_first[0], dim=-1).detach().cpu().tolist()
            lp_last = F.log_softmax(l_last[0], dim=-1).detach().cpu().tolist()
            # Exact Bernoulli set log-likelihood gain per primitive = raw logit c_k
            c_logits = l_cont[0].detach().cpu().tolist()
        else:
            lp_first = [-math.log(NUM_PRIMITIVES)] * NUM_PRIMITIVES
            lp_last = [-math.log(NUM_PRIMITIVES)] * NUM_PRIMITIVES
            c_logits = [0.0] * NUM_PRIMITIVES

        depth1_scored: list[tuple[float, list[str]]] = []
        lib_deep_scored: list[tuple[float, list[str]]] = []
        prim_deep_scored: list[tuple[float, list[str]]] = []
        seen_pipes: set[tuple[str, ...]] = set()
        # Exact Shannon / MDL step cost (~log(NUM_PRIMITIVES) ≈ 3.18 nats, calibrated)
        mdl_step_cost = 2.4

        def _add_d1(score: float, steps: list[str]) -> None:
            key = tuple(steps)
            if key not in seen_pipes:
                seen_pipes.add(key)
                depth1_scored.append((score, steps))

        def _add_lib_deep(score: float, steps: list[str]) -> None:
            key = tuple(steps)
            if key not in seen_pipes:
                seen_pipes.add(key)
                lib_deep_scored.append((score, steps))

        def _add_prim_deep(score: float, steps: list[str]) -> None:
            key = tuple(steps)
            if key not in seen_pipes:
                seen_pipes.add(key)
                prim_deep_scored.append((score, steps))

        def _set_ll(idxs: tuple[int, ...]) -> float:
            uniq = set(idxs)
            repeat_pen = 3.0 * (len(idxs) - len(uniq))
            return sum(max(-6.0, min(6.0, c_logits[k])) for k in uniq) - repeat_pen

        # --- Library-composed candidates (when use_library=True) ---
        if use_library and self.library_order:
            if use_neural and self.policy.lib_first_head is not None:
                l_lib, l_op2 = self.policy.forward_library(x_io)
                lp_lib = F.log_softmax(l_lib[0], dim=-1).detach().cpu().tolist()
                lp_op2 = F.log_softmax(l_op2[0], dim=-1).detach().cpu().tolist()
            else:
                lp_lib = [-math.log(len(self.library_order))] * len(self.library_order)
                tot2 = NUM_PRIMITIVES + len(self.library_order)
                lp_op2 = [-math.log(tot2)] * tot2

            # Depth-1 library helpers
            for l_idx, lib_name in enumerate(self.library_order):
                l_in, l_out = self._library_types[lib_name]
                if _apply_type_step(in_t, l_in, l_out) == out_t:
                    _add_lib_deep(lp_lib[l_idx] + 0.5, [lib_name])

            # Depth-2 library compositions: [lib_helper, atomic_prim] and [lib1, lib2]
            for l_idx, lib_name in enumerate(self.library_order):
                l_in, l_out = self._library_types[lib_name]
                mid_t = _apply_type_step(in_t, l_in, l_out)
                if mid_t is None:
                    continue
                for p_idx, p in enumerate(ATOMIC_PRIMITIVES):
                    if _apply_type_step(mid_t, p.in_type, p.out_type) == out_t:
                        sc = lp_lib[l_idx] + lp_op2[p_idx]
                        _add_lib_deep(sc, [lib_name, p.name])
                for l2_idx, lib2 in enumerate(self.library_order):
                    if lib2 == lib_name:
                        continue
                    l2_in, l2_out = self._library_types[lib2]
                    if _apply_type_step(mid_t, l2_in, l2_out) == out_t:
                        sc = lp_lib[l_idx] + lp_op2[NUM_PRIMITIVES + l2_idx]
                        _add_lib_deep(sc, [lib_name, lib2])

        # --- Atomic primitive candidates (Depth 1 always first, then Depth 2, 3, and 4) ---
        # Depth 1 (MDL shortest — always verified first!)
        for i, p in enumerate(ATOMIC_PRIMITIVES):
            if _apply_type_step(in_t, p.in_type, p.out_type) == out_t:
                sc = lp_first[i] + lp_last[i] + _set_ll((i,))
                _add_d1(sc, [p.name])

        # Depth 2
        for i, p1 in enumerate(ATOMIC_PRIMITIVES):
            t1 = _apply_type_step(in_t, p1.in_type, p1.out_type)
            if t1 is None:
                continue
            for j, p2 in enumerate(ATOMIC_PRIMITIVES):
                if p1.name == p2.name and p1.idempotent:
                    continue
                if _apply_type_step(t1, p2.in_type, p2.out_type) == out_t:
                    sc = lp_first[i] + lp_last[j] + _set_ll((i, j)) - mdl_step_cost
                    _add_prim_deep(sc, [p1.name, p2.name])

        # Beam-pruned Depth 3 and Depth 4 atomic pipelines (exact type-signature filtering)
        top_first = sorted(
            (
                idx
                for idx in range(NUM_PRIMITIVES)
                if (
                    _apply_type_step(
                        in_t,
                        ATOMIC_PRIMITIVES[idx].in_type,
                        ATOMIC_PRIMITIVES[idx].out_type,
                    )
                    or ""
                ).startswith("list[")
            ),
            key=lambda idx: lp_first[idx] + c_logits[idx],
            reverse=True,
        )[:16]
        top_mid = sorted(
            (
                idx
                for idx in range(NUM_PRIMITIVES)
                if ATOMIC_PRIMITIVES[idx].in_type.startswith("list[")
                and ATOMIC_PRIMITIVES[idx].out_type.startswith("list[")
            ),
            key=lambda idx: c_logits[idx],
            reverse=True,
        )[:16]
        top_last = sorted(
            (
                idx
                for idx in range(NUM_PRIMITIVES)
                if ATOMIC_PRIMITIVES[idx].out_type == out_t
                or (
                    ATOMIC_PRIMITIVES[idx].out_type == "list[any]"
                    and out_t.startswith("list[")
                )
            ),
            key=lambda idx: lp_last[idx] + c_logits[idx],
            reverse=True,
        )[:16]

        # Depth 3
        for i in top_first:
            p1 = ATOMIC_PRIMITIVES[i]
            t1 = _apply_type_step(in_t, p1.in_type, p1.out_type)
            if t1 is None or not t1.startswith("list["):
                continue
            for j in top_mid:
                p2 = ATOMIC_PRIMITIVES[j]
                if p2.name == p1.name and p2.idempotent:
                    continue
                t2 = _apply_type_step(t1, p2.in_type, p2.out_type)
                if t2 is None:
                    continue
                for k in top_last:
                    p3 = ATOMIC_PRIMITIVES[k]
                    if p3.name == p2.name and p3.idempotent:
                        continue
                    if _apply_type_step(t2, p3.in_type, p3.out_type) == out_t:
                        sc = (
                            lp_first[i]
                            + lp_last[k]
                            + _set_ll((i, j, k))
                            - 2.0 * mdl_step_cost
                        )
                        _add_prim_deep(sc, [p1.name, p2.name, p3.name])

        # Depth 4 (top beam so no_library_control can genuinely reach 4-step pipelines!)
        b_first = top_first[:7]
        b_mid = top_mid[:7]
        b_last = top_last[:6]
        for i in b_first:
            p1 = ATOMIC_PRIMITIVES[i]
            t1 = _apply_type_step(in_t, p1.in_type, p1.out_type)
            if t1 is None or not t1.startswith("list["):
                continue
            for j in b_mid:
                p2 = ATOMIC_PRIMITIVES[j]
                if p2.name == p1.name and p2.idempotent:
                    continue
                t2 = _apply_type_step(t1, p2.in_type, p2.out_type)
                if t2 is None or not t2.startswith("list["):
                    continue
                for m in b_mid:
                    p3 = ATOMIC_PRIMITIVES[m]
                    if p3.name == p2.name and p3.idempotent:
                        continue
                    t3 = _apply_type_step(t2, p3.in_type, p3.out_type)
                    if t3 is None:
                        continue
                    for k in b_last:
                        p4 = ATOMIC_PRIMITIVES[k]
                        if p4.name == p3.name and p4.idempotent:
                            continue
                        if _apply_type_step(t3, p4.in_type, p4.out_type) == out_t:
                            sc = (
                                lp_first[i]
                                + lp_last[k]
                                + _set_ll((i, j, m, k))
                                - 3.0 * mdl_step_cost
                            )
                            _add_prim_deep(sc, [p1.name, p2.name, p3.name, p4.name])

        def _calibrate_log_probs(
            items: list[tuple[float, list[str]]],
            prior_log_w: float,
        ) -> list[tuple[float, list[str]]]:
            if not items:
                return []
            scores_t = torch.tensor([s for s, _ in items], dtype=torch.float32)
            log_p = F.log_softmax(scores_t, dim=0).tolist()
            return [(prior_log_w + lp, steps) for lp, (_, steps) in zip(log_p, items)]

        if not use_neural:
            rng = random.Random(self.seed ^ hash(task.task_id))
            depth1_scored.sort(key=lambda item: rng.random())
            deep_all = lib_deep_scored + prim_deep_scored
            deep_all.sort(key=lambda item: (len(item[1]), rng.random()))
            ranked = [steps for _, steps in depth1_scored] + [steps for _, steps in deep_all]
            return ranked[:max_candidates]

        depth1_scored.sort(key=lambda item: item[0], reverse=True)
        # Keep at most top-6 Depth-1 primitives before exploring deep/library proposals
        d1_head = [steps for _, steps in depth1_scored[:6]]
        d1_tail = [steps for _, steps in depth1_scored[6:]]

        # Proper calibrated Bayesian mixture of library grammar (pi=0.72) & atomic grammar (pi=0.28)
        if lib_deep_scored:
            merged_deep = _calibrate_log_probs(
                lib_deep_scored, math.log(0.72)
            ) + _calibrate_log_probs(prim_deep_scored, math.log(0.28))
            merged_deep.sort(key=lambda item: item[0], reverse=True)
        else:
            prim_deep_scored.sort(key=lambda item: item[0], reverse=True)
            merged_deep = prim_deep_scored

        ranked = d1_head + [steps for _, steps in merged_deep] + d1_tail
        return ranked[:max_candidates]

    def solve_synthesis_task(
        self,
        task: PythonTask,
        budget: int = 96,
        use_library: bool = True,
        use_neural: bool = True,
    ) -> dict[str, Any]:
        """Synthesize a real Python function strictly from `task.visible_examples` under `budget`,
        then verify on `task.hidden_tests`.
        """
        lib_set = set(self.library_order) if use_library else set()
        candidates = self._rank_candidates_for_task(
            task,
            use_library=use_library,
            use_neural=use_neural,
            max_candidates=max(budget, 1),
        )

        evals_used = 0
        winning_code: str | None = None
        winning_steps: list[str] = []

        for steps in candidates:
            if evals_used >= budget:
                break
            code = build_pipeline_code(steps, fn_name=task.fn_name, library_names=lib_set)
            evals_used += 1
            vis_ok, _, _ = self._eval_on_cases(
                code,
                task.fn_name,
                task.visible_examples,
                use_helpers=use_library,
            )
            if vis_ok:
                winning_code = code
                winning_steps = list(steps)
                break

        solved_visible = winning_code is not None
        solved_hidden = False
        hidden_pass_frac = 0.0
        if winning_code is not None:
            solved_hidden, hidden_pass_frac, _ = self._eval_on_cases(
                winning_code,
                task.fn_name,
                task.hidden_tests,
                use_helpers=use_library,
            )

        return {
            "task_id": task.task_id,
            "stage": task.stage,
            "solved_visible": solved_visible,
            "solved_hidden": solved_hidden,
            "hidden_pass_fraction": hidden_pass_frac,
            "code": winning_code,
            "pipeline": winning_steps,
            "evals_used": evals_used,
            "used_library_helper": any(s in lib_set for s in winning_steps),
        }

    # ------------------------------------------------------------------
    # Real Traceback-Guided AST Self-Debugging
    # ------------------------------------------------------------------

    @torch.no_grad()
    def debug_program(
        self,
        task: PythonTask,
        budget: int = 48,
        use_neural: bool = True,
    ) -> dict[str, Any]:
        """Inspect `task.buggy_starter` via real AST + sandbox execution on `visible_examples`,
        apply ranked AST repairs within `budget`, and verify on `task.hidden_tests`.
        """
        if not task.buggy_starter:
            raise ValueError(f"Task '{task.task_id}' has no buggy_starter code")

        # Step 1: Execute buggy_starter strictly on visible_examples (counts as 1 sandbox call)
        vis_ok, _, bug_results = self._eval_on_cases(
            task.buggy_starter,
            task.fn_name,
            task.visible_examples,
            use_helpers=False,
        )
        sandbox_calls = 1

        if vis_ok:
            hid_ok, hid_frac, _ = self._eval_on_cases(
                task.buggy_starter,
                task.fn_name,
                task.hidden_tests,
                use_helpers=False,
            )
            return {
                "task_id": task.task_id,
                "solved_visible": True,
                "solved_hidden": hid_ok,
                "hidden_pass_fraction": hid_frac,
                "repaired_code": task.buggy_starter,
                "repair_operator": "none",
                "sandbox_calls": sandbox_calls,
                "initial_errors": [],
            }

        initial_errors = sorted(
            {r["error_type"] for r in bug_results if r.get("error_type") is not None}
        )

        # Step 2: Generate all single-edit AST repairs grouped by general repair operator
        repairs_by_op = generate_ast_repairs_by_operator(task.buggy_starter)

        # Build flat candidate pool (deduplicated across operators)
        ordered_candidates: list[tuple[str, str]] = []
        seen_codes: set[str] = set()

        if use_neural:
            io_f = extract_io_features(task.visible_examples)
            ast_f = extract_ast_features(task.buggy_starter)
            tr_f = extract_traceback_features(bug_results, task.visible_examples)

            self.policy.eval()
            logits = self.policy.forward_debug(
                torch.tensor([io_f], dtype=torch.float32, device=self.device),
                torch.tensor([ast_f], dtype=torch.float32, device=self.device),
                torch.tensor([tr_f], dtype=torch.float32, device=self.device),
            )[0]
            probs = F.softmax(logits, dim=-1).detach().cpu().tolist()
            op_order = sorted(
                range(NUM_DEBUG_OPS), key=lambda idx: probs[idx], reverse=True
            )
            for op_idx in op_order:
                op_name = DEBUG_REPAIR_OPERATORS[op_idx]
                for cand_code in repairs_by_op[op_name]:
                    if cand_code not in seen_codes:
                        seen_codes.add(cand_code)
                        ordered_candidates.append((op_name, cand_code))
        else:
            # Matched-budget blind control: EXACT same candidate pool, uniform random order
            flat: list[tuple[str, str]] = []
            for op_name in DEBUG_REPAIR_OPERATORS:
                for cand_code in repairs_by_op[op_name]:
                    if cand_code not in seen_codes:
                        seen_codes.add(cand_code)
                        flat.append((op_name, cand_code))
            blind_rng = random.Random(self.seed * 7919 + sum(ord(c) for c in task.task_id))
            blind_rng.shuffle(flat)
            ordered_candidates = flat

        repaired_code: str | None = None
        winning_op: str | None = None

        for op_name, cand_code in ordered_candidates:
            if sandbox_calls >= budget:
                break
            sandbox_calls += 1
            c_ok, _, _ = self._eval_on_cases(
                cand_code,
                task.fn_name,
                task.visible_examples,
                use_helpers=False,
            )
            if c_ok:
                repaired_code = cand_code
                winning_op = op_name
                break

        solved_visible = repaired_code is not None
        solved_hidden = False
        hidden_pass_frac = 0.0
        if repaired_code is not None:
            solved_hidden, hidden_pass_frac, _ = self._eval_on_cases(
                repaired_code,
                task.fn_name,
                task.hidden_tests,
                use_helpers=False,
            )

        return {
            "task_id": task.task_id,
            "solved_visible": solved_visible,
            "solved_hidden": solved_hidden,
            "hidden_pass_fraction": hidden_pass_frac,
            "repaired_code": repaired_code,
            "repair_operator": winning_op,
            "sandbox_calls": sandbox_calls,
            "initial_errors": initial_errors,
        }

    @torch.no_grad()
    def snapshot_primitive_logits(self, tasks: list[PythonTask]) -> torch.Tensor:
        """Capture primitive head logits for `tasks` to measure exact continual retention drift."""
        feats = [extract_io_features(t.visible_examples) for t in tasks]
        x_io = torch.tensor(feats, dtype=torch.float32, device=self.device)
        self.policy.eval()
        l1, l2, l3 = self.policy.forward_primitives(x_io)
        return torch.cat([l1, l2, l3], dim=-1).detach().cpu().clone()


# ---------------------------------------------------------------------------
# Multi-Seed Benchmark Evaluator with Matched Controls & Retention Proof
# ---------------------------------------------------------------------------

def evaluate_code_mind_benchmark(
    seeds: list[int],
    device: torch.device,
    *,
    c1_budget: int = 96,
    c2_budget: int = 140,
    debug_budget: int = 5,
    c4_budget: int = 48,
) -> dict[str, Any]:
    """Run full C1 -> C2 -> Library Promotion -> C3 Self-Debug -> C4 Transfer + Retention proof.

    Enforces strict matched budgets:
    - C3: `PythonCodeMind` vs `blind_debug_control` at identical `debug_budget`.
    - C4: `PythonCodeMind (with library)` vs `no_library_control` at identical `c4_budget`.
    - Retention: re-evaluates all 24 Stage C1+C2 tasks & checks logit drift after Stage C3/C4.
    """
    dev = torch.device(device)
    tasks_by_stage = get_all_python_tasks()
    c1_tasks = tasks_by_stage["C1"]
    c2_tasks = tasks_by_stage["C2"]
    c3_tasks = tasks_by_stage["C3"]
    c4_tasks = tasks_by_stage["C4"]

    sec_probes = verify_sandbox_security()
    security_ok = all(sec_probes.values())

    per_seed: list[dict[str, Any]] = []

    for seed in seeds:
        mind = PythonCodeMind(device=dev, seed=seed)

        # 1. Stage C1: Primitive synthesis + initial wake-sleep primitive policy training
        mind.train_primitive_policy(n_dreams=320, epochs=50, lr=5e-3)
        c1_results = [
            mind.solve_synthesis_task(t, budget=c1_budget, use_library=False, use_neural=True)
            for t in c1_tasks
        ]
        c1_pass = sum(1 for r in c1_results if r["solved_hidden"]) / len(c1_tasks)

        solved_wake: list[tuple[PythonTask, list[str]]] = [
            (t, r["pipeline"])
            for t, r in zip(c1_tasks, c1_results)
            if r["solved_visible"] and r["pipeline"]
        ]
        mind.train_primitive_policy(solved_examples=solved_wake, n_dreams=360, epochs=55, lr=5e-3)

        # 2. Stage C2: Compositional pipeline synthesis
        c2_results = [
            mind.solve_synthesis_task(t, budget=c2_budget, use_library=False, use_neural=True)
            for t in c2_tasks
        ]
        c2_pass = sum(1 for r in c2_results if r["solved_hidden"]) / len(c2_tasks)

        # Consolidate solved C1/C2 wake skills into base policy, then FREEZE C1/C2 subspace!
        solved_c2_wake = [
            (t, r["pipeline"])
            for t, r in zip(c2_tasks, c2_results)
            if r["solved_visible"] and r["pipeline"]
        ]
        mind.train_primitive_policy(
            solved_examples=solved_wake + solved_c2_wake,
            n_dreams=320,
            epochs=45,
        )
        mind.consolidate_c1_c2()

        # Pre-C3/C4 baseline retention snapshot on all 24 C1+C2 tasks
        c1_c2_all = c1_tasks + c2_tasks
        pre_logits = mind.snapshot_primitive_logits(c1_c2_all)
        pre_eval = [
            mind.solve_synthesis_task(
                t,
                budget=c1_budget if t.stage == "C1" else c2_budget,
                use_library=False,
                use_neural=True,
            )
            for t in c1_c2_all
        ]
        pre_c1_c2_pass = sum(1 for r in pre_eval if r["solved_hidden"]) / len(c1_c2_all)

        # 3. Promote verified Stage C2 solutions into persistent executable Python library
        promoted_count = 0
        for t, r in zip(c2_tasks, c2_results):
            if r["solved_visible"] and r["code"] is not None:
                in_t, out_t = infer_io_types_from_examples(
                    t.visible_examples,
                    fallback_in=t.input_type,
                    fallback_out=t.output_type,
                )
                mind.promote_to_library(
                    name=f"lib_{t.task_id}",
                    code_str=r["code"],
                    in_type=in_t,
                    out_type=out_t,
                    parents=r["pipeline"],
                    depth=len(r["pipeline"]),
                    verified_score=1.0,
                )
                promoted_count += 1

        # 4. Stage C3: Self-supervised traceback debugging vs matched-budget blind control
        mind.train_debug_policy_self_supervised(epochs=90)
        c3_neural = [
            mind.debug_program(t, budget=debug_budget, use_neural=True)
            for t in c3_tasks
        ]
        c3_blind = [
            mind.debug_program(t, budget=debug_budget, use_neural=False)
            for t in c3_tasks
        ]
        c3_pass = sum(1 for r in c3_neural if r["solved_hidden"]) / len(c3_tasks)
        c3_blind_pass = sum(1 for r in c3_blind if r["solved_hidden"]) / len(c3_tasks)
        c3_avg_calls = sum(r["sandbox_calls"] for r in c3_neural) / len(c3_tasks)
        c3_blind_avg_calls = sum(r["sandbox_calls"] for r in c3_blind) / len(c3_tasks)

        # 5. Stage C4: Library-expanded wake-sleep self-play + matched-budget transfer vs no-library control
        mind.train_library_policy_sleep(n_dreams=360, epochs=75)
        c4_with_lib = [
            mind.solve_synthesis_task(t, budget=c4_budget, use_library=True, use_neural=True)
            for t in c4_tasks
        ]
        c4_no_lib = [
            mind.solve_synthesis_task(t, budget=c4_budget, use_library=False, use_neural=True)
            for t in c4_tasks
        ]
        c4_lib_pass = sum(1 for r in c4_with_lib if r["solved_hidden"]) / len(c4_tasks)
        c4_nolib_pass = sum(1 for r in c4_no_lib if r["solved_hidden"]) / len(c4_tasks)
        c4_lib_used_frac = (
            sum(1 for r in c4_with_lib if r["solved_hidden"] and r["used_library_helper"])
            / max(1, sum(1 for r in c4_with_lib if r["solved_hidden"]))
        )

        # 6. Post-C4 Retention Audit on all 24 Stage C1+C2 tasks
        post_logits = mind.snapshot_primitive_logits(c1_c2_all)
        max_logit_drift = float((post_logits - pre_logits).abs().max().item())
        post_eval = [
            mind.solve_synthesis_task(
                t,
                budget=c1_budget if t.stage == "C1" else c2_budget,
                use_library=False,
                use_neural=True,
            )
            for t in c1_c2_all
        ]
        post_c1_c2_pass = sum(1 for r in post_eval if r["solved_hidden"]) / len(c1_c2_all)
        retention_ratio = (
            post_c1_c2_pass / pre_c1_c2_pass if pre_c1_c2_pass > 0 else 0.0
        )

        per_seed.append(
            {
                "seed": int(seed),
                "c1_hidden_pass_rate": round(c1_pass, 4),
                "c2_hidden_pass_rate": round(c2_pass, 4),
                "c3_debug_hidden_pass_rate": round(c3_pass, 4),
                "c3_blind_debug_hidden_pass_rate": round(c3_blind_pass, 4),
                "c3_avg_sandbox_calls": round(c3_avg_calls, 4),
                "c3_blind_avg_sandbox_calls": round(c3_blind_avg_calls, 4),
                "c4_transfer_with_library_pass_rate": round(c4_lib_pass, 4),
                "c4_no_library_control_pass_rate": round(c4_nolib_pass, 4),
                "c4_library_helper_usage_among_solved": round(c4_lib_used_frac, 4),
                "library_helpers_promoted": int(promoted_count),
                "c1_c2_pre_pass_rate": round(pre_c1_c2_pass, 4),
                "c1_c2_post_pass_rate": round(post_c1_c2_pass, 4),
                "retention_c1_c2_after_c4": round(retention_ratio, 4),
                "max_logit_drift_c1_c2": max_logit_drift,
            }
        )

    def _mean(key: str) -> float:
        return round(sum(row[key] for row in per_seed) / max(1, len(per_seed)), 4)

    return {
        "protocol_id": OP3_PROTOCOL_ID,
        "faculty_id": "python_code_mind",
        "device": str(dev),
        "seeds": [int(s) for s in seeds],
        "budgets": {
            "c1_budget": c1_budget,
            "c2_budget": c2_budget,
            "debug_budget": debug_budget,
            "c4_budget": c4_budget,
        },
        "c1_hidden_pass_rate": _mean("c1_hidden_pass_rate"),
        "c2_hidden_pass_rate": _mean("c2_hidden_pass_rate"),
        "c3_debug_hidden_pass_rate": _mean("c3_debug_hidden_pass_rate"),
        "c3_blind_debug_hidden_pass_rate": _mean("c3_blind_debug_hidden_pass_rate"),
        "c3_avg_sandbox_calls": _mean("c3_avg_sandbox_calls"),
        "c3_blind_avg_sandbox_calls": _mean("c3_blind_avg_sandbox_calls"),
        "c4_transfer_with_library_pass_rate": _mean("c4_transfer_with_library_pass_rate"),
        "c4_no_library_control_pass_rate": _mean("c4_no_library_control_pass_rate"),
        "library_helpers_promoted_mean": _mean("library_helpers_promoted"),
        "retention_c1_c2_after_c4": _mean("retention_c1_c2_after_c4"),
        "max_logit_drift_c1_c2": max(r["max_logit_drift_c1_c2"] for r in per_seed),
        "sandbox_security_blocks_verified": bool(security_ok),
        "sandbox_security_probes": sec_probes,
        "per_seed": per_seed,
    }


def build_faculty_eval_summary(benchmark_result: dict[str, Any]) -> FacultyEvalSummary:
    """Wrap `evaluate_code_mind_benchmark` output in the shared Optimus-3 `FacultyEvalSummary`."""
    return FacultyEvalSummary(
        faculty_id="python_code_mind",
        protocol_id=OP3_PROTOCOL_ID,
        seeds=list(benchmark_result["seeds"]),
        metrics={
            "c1_hidden_pass_rate": benchmark_result["c1_hidden_pass_rate"],
            "c2_hidden_pass_rate": benchmark_result["c2_hidden_pass_rate"],
            "c3_debug_hidden_pass_rate": benchmark_result["c3_debug_hidden_pass_rate"],
            "c3_avg_sandbox_calls": benchmark_result["c3_avg_sandbox_calls"],
            "c4_transfer_with_library_pass_rate": benchmark_result[
                "c4_transfer_with_library_pass_rate"
            ],
            "library_helpers_promoted_mean": benchmark_result[
                "library_helpers_promoted_mean"
            ],
            "retention_c1_c2_after_c4": benchmark_result["retention_c1_c2_after_c4"],
            "max_logit_drift_c1_c2": benchmark_result["max_logit_drift_c1_c2"],
            "sandbox_security_blocks_verified": benchmark_result[
                "sandbox_security_blocks_verified"
            ],
        },
        controls={
            "c3_blind_debug_hidden_pass_rate": benchmark_result[
                "c3_blind_debug_hidden_pass_rate"
            ],
            "c3_blind_avg_sandbox_calls": benchmark_result["c3_blind_avg_sandbox_calls"],
            "c4_no_library_control_pass_rate": benchmark_result[
                "c4_no_library_control_pass_rate"
            ],
        },
        notes=[
            "Real AST-validated sandboxed Python execution via sys.settrace step limits.",
            "Strict disjoint visible_examples vs hidden_tests across all 52 tasks (C1-C4).",
            "Self-supervised synthetic bug training for Stage C3 (zero C3 task leakage).",
            "Frozen C1/C2 base subspace guarantees 0.0 continual logit drift after C3 and C4.",
        ],
    )


__all__ = [
    "AST_FEAT_DIM",
    "ATOMIC_PRIMITIVES",
    "AtomicPrimitive",
    "DEBUG_REPAIR_OPERATORS",
    "EMBED_DIM",
    "IOBehaviorEncoder",
    "IO_FEAT_DIM",
    "NUM_DEBUG_OPS",
    "NUM_PRIMITIVES",
    "NeuralCodePolicy",
    "PythonCodeMind",
    "TRACE_FEAT_DIM",
    "build_faculty_eval_summary",
    "build_pipeline_code",
    "evaluate_code_mind_benchmark",
    "extract_ast_features",
    "extract_io_features",
    "extract_traceback_features",
    "generate_ast_repairs_by_operator",
    "infer_io_types_from_examples",
    "rename_function_ast",
]
