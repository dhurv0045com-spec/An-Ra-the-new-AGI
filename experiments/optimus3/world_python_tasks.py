"""4-Stage Real Python Developmental Curriculum (`C1`, `C2`, `C3`, `C4`).

Part of ANRQ · Optimus-3 (`PrometheusMind`) Faculty 3 (`PythonCodeMind`).

Every task is a `PythonTask` with strictly disjoint `visible_examples` (4-6 I/O pairs
provided to the learner) and `hidden_tests` (6-10 diverse edge cases including empty
collections, negative numbers, ties, duplicates, and boundary inputs — NEVER exposed
during synthesis, debugging, or neural training).

Stages:
- Stage C1 (12 tasks): Primitive real Python operations.
- Stage C2 (12 tasks): 2-to-3 step compositional real Python pipelines.
- Stage C3 (16 tasks): Authentic buggy Python programs requiring AST + traceback repair.
- Stage C4 (12 tasks): Unseen harder 3-to-4 step transfer tasks built from C1/C2 patterns.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class PythonTask:
    """A real Python synthesis or self-debugging task with strictly disjoint test splits."""

    task_id: str
    stage: str  # "C1" | "C2" | "C3" | "C4"
    description: str
    visible_examples: list[tuple[tuple[Any, ...], Any]]
    hidden_tests: list[tuple[tuple[Any, ...], Any]]
    input_type: str
    output_type: str
    buggy_starter: str | None = None
    fn_name: str = "solve"


def _make_task(
    *,
    task_id: str,
    stage: str,
    description: str,
    input_type: str,
    output_type: str,
    ref_fn: Callable[..., Any],
    visible_inputs: list[tuple[Any, ...]],
    hidden_inputs: list[tuple[Any, ...]],
    buggy_starter: str | None = None,
    fn_name: str = "solve",
) -> PythonTask:
    """Construct a `PythonTask` without retaining any reference code on the object."""
    vis_reprs = {repr(inp) for inp in visible_inputs}
    hid_reprs = {repr(inp) for inp in hidden_inputs}
    overlap = vis_reprs & hid_reprs
    if overlap:
        raise ValueError(f"Task '{task_id}' has overlapping visible/hidden inputs: {overlap}")
    if not (4 <= len(visible_inputs) <= 6):
        raise ValueError(
            f"Task '{task_id}' must have 4-6 visible_examples, got {len(visible_inputs)}"
        )
    if not (6 <= len(hidden_inputs) <= 10):
        raise ValueError(
            f"Task '{task_id}' must have 6-10 hidden_tests, got {len(hidden_inputs)}"
        )

    visible_examples = [(inp, ref_fn(*inp)) for inp in visible_inputs]
    hidden_tests = [(inp, ref_fn(*inp)) for inp in hidden_inputs]
    return PythonTask(
        task_id=task_id,
        stage=stage,
        description=description,
        visible_examples=visible_examples,
        hidden_tests=hidden_tests,
        input_type=input_type,
        output_type=output_type,
        buggy_starter=buggy_starter,
        fn_name=fn_name,
    )


# ---------------------------------------------------------------------------
# Private local reference helpers (used ONLY to generate ground-truth test I/O;
# NEVER exported and NEVER stored on PythonTask objects).
# ---------------------------------------------------------------------------

def _ref_unique_preserve(xs: list[Any]) -> list[Any]:
    seen: set[Any] = set()
    out: list[Any] = []
    for x in xs:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _ref_prefix_sums(xs: list[int]) -> list[int]:
    acc = 0
    out: list[int] = []
    for x in xs:
        acc += x
        out.append(acc)
    return out


def _ref_pairwise_diffs(xs: list[int]) -> list[int]:
    return [xs[i + 1] - xs[i] for i in range(len(xs) - 1)]


def _ref_clip_0_10(xs: list[int]) -> list[int]:
    return [min(10, max(0, x)) for x in xs]


def _ref_second_largest_distinct(xs: list[int]) -> int:
    uniq = sorted(set(xs), reverse=True)
    return uniq[1] if len(uniq) >= 2 else 0


def _ref_normalize_words(s: str) -> list[str]:
    return [w.lower() for w in s.split()]


def _ref_freq_count(xs: list[int]) -> dict[int, int]:
    counts: dict[int, int] = {}
    for x in xs:
        counts[x] = counts.get(x, 0) + 1
    return counts


def _ref_safe_max(xs: list[int]) -> int:
    return max(xs) if xs else 0


def _ref_product(xs: list[int]) -> int:
    prod = 1
    for x in xs:
        prod *= x
    return prod


# ---------------------------------------------------------------------------
# Stage C1: 12 Primitive Real Python Tasks
# ---------------------------------------------------------------------------

def get_stage_c1_tasks() -> list[PythonTask]:
    """Return the 12 primitive Stage C1 real Python tasks."""
    return [
        _make_task(
            task_id="c1_filter_evens",
            stage="C1",
            description="Return all even integers from xs preserving order.",
            input_type="list[int]",
            output_type="list[int]",
            ref_fn=lambda xs: [x for x in xs if x % 2 == 0],
            visible_inputs=[
                ([1, 2, 3, 4, 5, 6, 8],),
                ([-4, -3, 0, 7, 12],),
                ([1, 3, 5],),
                ([2, 2, -6, 9],),
                ([0, -2, 11],),
            ],
            hidden_inputs=[
                ([],),
                ([0],),
                ([-1, -5, -7],),
                ([-10, -8, -4, 0, 4, 8],),
                ([13, 14, 15, 16, 14],),
                ([99, -100, 101, -102],),
                ([2],),
            ],
        ),
        _make_task(
            task_id="c1_filter_positives",
            stage="C1",
            description="Return all strictly positive integers (x > 0) preserving order.",
            input_type="list[int]",
            output_type="list[int]",
            ref_fn=lambda xs: [x for x in xs if x > 0],
            visible_inputs=[
                ([-3, 0, 2, 14, -1],),
                ([0, -5, -2],),
                ([4, 1, 4, 0, 12],),
                ([-1, 1, -2, 2],),
                ([7, 0, 3, 15, 2],),
            ],
            hidden_inputs=[
                ([],),
                ([0],),
                ([0, 0, 0],),
                ([-10, -20, -1],),
                ([1, 2, 3, 4, 5],),
                ([100, -100, 1, 0, 1],),
                ([9],),
            ],
        ),
        _make_task(
            task_id="c1_square_elements",
            stage="C1",
            description="Return the square of each integer in xs.",
            input_type="list[int]",
            output_type="list[int]",
            ref_fn=lambda xs: [x * x for x in xs],
            visible_inputs=[
                ([1, 2, 3, 4],),
                ([-3, 0, 5],),
                ([-1, -2, 2],),
                ([6, -4, 1],),
                ([0, 3, 7],),
            ],
            hidden_inputs=[
                ([],),
                ([0],),
                ([-10, 10],),
                ([5, 5, -5],),
                ([-7, -8, -9],),
                ([1, 0, -1, 12],),
                ([11],),
            ],
        ),
        _make_task(
            task_id="c1_prefix_sums",
            stage="C1",
            description="Return running cumulative prefix sums of xs.",
            input_type="list[int]",
            output_type="list[int]",
            ref_fn=_ref_prefix_sums,
            visible_inputs=[
                ([1, 2, 3, 4],),
                ([2, -5, 4, 1],),
                ([0, 3, -1, 2],),
                ([5, -5, 5],),
                ([-2, -3, 10],),
            ],
            hidden_inputs=[
                ([],),
                ([0],),
                ([7],),
                ([-4, -4, -4],),
                ([1, 1, 1, 1, 1],),
                ([10, -3, -7, 8, 2],),
                ([0, 0, 0, 1],),
            ],
        ),
        _make_task(
            task_id="c1_pairwise_diffs",
            stage="C1",
            description="Return adjacent pairwise differences [xs[i+1] - xs[i]].",
            input_type="list[int]",
            output_type="list[int]",
            ref_fn=_ref_pairwise_diffs,
            visible_inputs=[
                ([1, 4, 18, 2, 15],),
                ([5, 5, 2, 7],),
                ([-3, 0, -4, 1],),
                ([10, 3],),
                ([7],),
            ],
            hidden_inputs=[
                ([],),
                ([0],),
                ([2, 2, 2, 2],),
                ([10, 8, 6, 4, 2],),
                ([-10, -5, 0, 5, 10],),
                ([3, -7, 12, -1],),
                ([100, 101],),
            ],
        ),
        _make_task(
            task_id="c1_unique_preserve",
            stage="C1",
            description="Return unique elements preserving first-seen order.",
            input_type="list[int]",
            output_type="list[int]",
            ref_fn=_ref_unique_preserve,
            visible_inputs=[
                ([3, 1, 3, 2, 1],),
                ([5, 5, 5],),
                ([-2, 4, -2, 0, 4],),
                ([9, 1, 8, 2],),
                ([0, 1, 0, 2, 0],),
            ],
            hidden_inputs=[
                ([],),
                ([7],),
                ([-1, -1, -2, -2, -1],),
                ([4, 3, 2, 1, 4, 3, 2, 1],),
                ([0, 0, 0, 0],),
                ([10, 20, 10, 30, 20, 40],),
                ([-5, 5, -5],),
            ],
        ),
        _make_task(
            task_id="c1_count_positives",
            stage="C1",
            description="Count how many integers in xs are strictly positive (x > 0).",
            input_type="list[int]",
            output_type="int",
            ref_fn=lambda xs: sum(1 for x in xs if x > 0),
            visible_inputs=[
                ([-2, 0, 3, 5, -1],),
                ([0, -4, -1],),
                ([1, 2, 3, 4],),
                ([7, 0, 0, -3, 2],),
                ([-5, 10, -2, 1, 0],),
            ],
            hidden_inputs=[
                ([],),
                ([0],),
                ([0, 0, 0],),
                ([1],),
                ([-1, -2, -3, -4],),
                ([2, 2, 2, -1, 5, 6],),
                ([100, 200, 0, -50],),
            ],
        ),
        _make_task(
            task_id="c1_clip_0_10",
            stage="C1",
            description="Clip each integer in xs into the closed interval [0, 10].",
            input_type="list[int]",
            output_type="list[int]",
            ref_fn=_ref_clip_0_10,
            visible_inputs=[
                ([-5, 0, 4, 10, 15],),
                ([-1, 11, 5],),
                ([12, 20, -3, 8],),
                ([0, 10, 1, 9],),
                ([-100, 50, 3],),
            ],
            hidden_inputs=[
                ([],),
                ([0],),
                ([10],),
                ([-1, -2, -3],),
                ([11, 12, 13],),
                ([2, 4, 6, 8, 10, 12],),
                ([-50, 0, 5, 10, 50],),
            ],
        ),
        _make_task(
            task_id="c1_second_largest_distinct",
            stage="C1",
            description="Return the second largest distinct integer in xs, or 0 if fewer than 2 distinct values.",
            input_type="list[int]",
            output_type="int",
            ref_fn=_ref_second_largest_distinct,
            visible_inputs=[
                ([5, 5, 2, 4],),
                ([1, 9, 3, 7],),
                ([-1, -4, -2, -1],),
                ([7],),
                ([3, 3, 3],),
            ],
            hidden_inputs=[
                ([],),
                ([0],),
                ([0, 0],),
                ([10, 20],),
                ([20, 10, 20, 10],),
                ([-10, -20, -30, -5],),
                ([4, 8, 15, 16, 23, 42],),
            ],
        ),
        _make_task(
            task_id="c1_normalize_words",
            stage="C1",
            description="Split whitespace and lowercase all words from string s.",
            input_type="str",
            output_type="list[str]",
            ref_fn=_ref_normalize_words,
            visible_inputs=[
                ("  Hello   WORLD hello Code ",),
                ("Python Code MIND Lab",),
                ("  One\tTwo\nThree  ",),
                ("   ",),
                ("Alpha BETA alpha",),
            ],
            hidden_inputs=[
                ("",),
                ("SINGLE",),
                ("a  B  c  D",),
                ("  MiXeD   CaSe  TeSt  ",),
                ("foo\t\tbar\nbaz",),
                ("x y z x y",),
                ("  123 ABC def ",),
            ],
        ),
        _make_task(
            task_id="c1_word_lengths",
            stage="C1",
            description="Return the character length of each word in list words.",
            input_type="list[str]",
            output_type="list[int]",
            ref_fn=lambda ws: [len(w) for w in ws],
            visible_inputs=[
                (["hi", "code", "python"],),
                (["a", "bb", "ccc", "dddd"],),
                (["", "ok", "test"],),
                (["alpha", "go"],),
                (["sun", "moon", "stars"],),
            ],
            hidden_inputs=[
                ([],),
                ([""],),
                (["", "", ""],),
                (["supernova"],),
                (["x", "xy", "xyz", "xyzw", "xyz"],),
                (["hello", "world", "!"],),
                (["one", "three", "seven"],),
            ],
        ),
        _make_task(
            task_id="c1_freq_count",
            stage="C1",
            description="Return a frequency dict mapping each integer in xs to its count.",
            input_type="list[int]",
            output_type="dict[int,int]",
            ref_fn=_ref_freq_count,
            visible_inputs=[
                ([2, -1, 2, 3, -1, 2],),
                ([5, 5, 5],),
                ([1, 2, 3],),
                ([0, 0, 4, 0],),
                ([-3, 7, -3, 7, 1],),
            ],
            hidden_inputs=[
                ([],),
                ([9],),
                ([0],),
                ([-2, -2, -2, -2],),
                ([1, 2, 1, 3, 1, 4, 2],),
                ([10, 20, 30, 10],),
                ([-1, 0, 1, -1, 0, 1],),
            ],
        ),
    ]


# ---------------------------------------------------------------------------
# Stage C2: 12 Compositional Pipeline Tasks (2-to-3 step real Python pipelines)
# ---------------------------------------------------------------------------

def get_stage_c2_tasks() -> list[PythonTask]:
    """Return the 12 Stage C2 compositional pipeline tasks."""
    return [
        _make_task(
            task_id="c2_pos_evens_squared",
            stage="C2",
            description="Keep strictly positive even integers and square them.",
            input_type="list[int]",
            output_type="list[int]",
            ref_fn=lambda xs: [x * x for x in xs if x > 0 and x % 2 == 0],
            visible_inputs=[
                ([-4, -2, 0, 1, 2, 3, 4, 6, 8],),
                ([6, -6, 5, 2],),
                ([-8, 0, 3, 7],),
                ([2, 4, 6, 1],),
                ([0, 8, -2, 9, 2],),
            ],
            hidden_inputs=[
                ([],),
                ([0],),
                ([-4, -2, -6],),
                ([1, 3, 5, 7],),
                ([10, 2, 10, -10, 0],),
                ([4, 3, 8, -4, 6],),
                ([12],),
            ],
        ),
        _make_task(
            task_id="c2_prefix_of_clipped",
            stage="C2",
            description="Clip values to [0, 10] and return their running prefix sums.",
            input_type="list[int]",
            output_type="list[int]",
            ref_fn=lambda xs: _ref_prefix_sums(_ref_clip_0_10(xs)),
            visible_inputs=[
                ([-5, 3, 12, 4],),
                ([15, -2, 0, 8],),
                ([2, 5, 10, 20],),
                ([-10, -3, 1],),
                ([6, 11, -1, 3],),
            ],
            hidden_inputs=[
                ([],),
                ([0],),
                ([-5, -10, -1],),
                ([20, 30, 40],),
                ([1, 2, 3, 4],),
                ([10, 0, 10, 0],),
                ([-2, 9, 15, -4, 2],),
            ],
        ),
        _make_task(
            task_id="c2_diffs_of_sorted_unique",
            stage="C2",
            description="Deduplicate xs, sort ascending, and return adjacent pairwise differences.",
            input_type="list[int]",
            output_type="list[int]",
            ref_fn=lambda xs: _ref_pairwise_diffs(sorted(_ref_unique_preserve(xs))),
            visible_inputs=[
                ([5, 1, 5, 19, 2, 32],),
                ([3, 3, 3],),
                ([-4, 2, -4, 0, 7],),
                ([10, 4, 1, 10],),
                ([8, 2, 5, 5, 11],),
            ],
            hidden_inputs=[
                ([],),
                ([4],),
                ([6, 6, 6, 6],),
                ([-10, -5, -10, -1],),
                ([1, 2, 3, 4, 5],),
                ([20, 10, 30, 10, 20],),
                ([0, 100, 50],),
            ],
        ),
        _make_task(
            task_id="c2_long_word_lengths",
            stage="C2",
            description="Filter words with len(w) > 3 and return their lengths.",
            input_type="list[str]",
            output_type="list[int]",
            ref_fn=lambda ws: [len(w) for w in ws if len(w) > 3],
            visible_inputs=[
                (["hi", "code", "cat", "python", "ai", "supercomputer"],),
                (["a", "bb", "ccc", "dddd", "eeeee"],),
                (["one", "two", "six"],),
                (["alpha", "beta", "gamma", "go", "delta"],),
                (["tree", "sun", "galaxy"],),
            ],
            hidden_inputs=[
                ([],),
                ([""],),
                (["a", "ab", "abc"],),
                (["abcd"],),
                (["four", "five", "seven", "two", "eight"],),
                (["prometheus", "agi", "code", "mind"],),
                (["", "123", "1234", "12345"],),
            ],
        ),
        _make_task(
            task_id="c2_sum_pos_squares",
            stage="C2",
            description="Filter strictly positive integers, square them, and return their sum.",
            input_type="list[int]",
            output_type="int",
            ref_fn=lambda xs: sum(x * x for x in xs if x > 0),
            visible_inputs=[
                ([-3, 0, 2, 3],),
                ([-5, -2, 0],),
                ([1, 4, -4, 2],),
                ([5, -1, 1, 0],),
                ([-2, 3, 3, -7],),
            ],
            hidden_inputs=[
                ([],),
                ([0],),
                ([-1, -2, -3],),
                ([6],),
                ([2, 2, 2, 2],),
                ([10, -10, 5, 0, 1],),
                ([3, 4, 5],),
            ],
        ),
        _make_task(
            task_id="c2_top3_unique_desc",
            stage="C2",
            description="Deduplicate xs, sort descending, and return up to the first 3 elements.",
            input_type="list[int]",
            output_type="list[int]",
            ref_fn=lambda xs: sorted(_ref_unique_preserve(xs), reverse=True)[:3],
            visible_inputs=[
                ([4, 9, 9, 1, 7, 2, -3],),
                ([5, 5, 2],),
                ([-1, -5, -2, -9, -1],),
                ([10, 20, 30, 40],),
                ([3, 8, 8, 8, 1, 6],),
            ],
            hidden_inputs=[
                ([],),
                ([7],),
                ([4, 4, 4],),
                ([1, 2],),
                ([9, 8, 7, 6, 5, 4],),
                ([0, -1, 0, 2, -3, 5, 5],),
                ([100, 50, 75, 100, 25],),
            ],
        ),
        _make_task(
            task_id="c2_clean_word_lengths",
            stage="C2",
            description="Normalize whitespace/lowercase words from string s and return their lengths.",
            input_type="str",
            output_type="list[int]",
            ref_fn=lambda s: [len(w) for w in _ref_normalize_words(s)],
            visible_inputs=[
                ("  Hello   WORLD ",),
                ("a  BB  ccc  DDDD",),
                ("   ",),
                ("Python\tCode\nMind",),
                ("Hi  there  friend",),
            ],
            hidden_inputs=[
                ("",),
                ("X",),
                ("  one   two   three  ",),
                ("ALPHA beta GAMMA delta",),
                ("   \t\n  ",),
                ("go fast now",),
                ("Optimus Three Rocks",),
            ],
        ),
        _make_task(
            task_id="c2_abs_pairwise_diffs",
            stage="C2",
            description="Compute adjacent pairwise differences and take absolute values.",
            input_type="list[int]",
            output_type="list[int]",
            ref_fn=lambda xs: [abs(d) for d in _ref_pairwise_diffs(xs)],
            visible_inputs=[
                ([15, 2, 18, 1, 9],),
                ([2, 2, 5, 0],),
                ([-4, 2, -1],),
                ([9, 4],),
                ([6],),
            ],
            hidden_inputs=[
                ([],),
                ([0],),
                ([5, 5, 5, 5],),
                ([1, 2, 3, 4],),
                ([4, 3, 2, 1],),
                ([-10, -2, -15, 5],),
                ([0, 100, 0],),
            ],
        ),
        _make_task(
            task_id="c2_clipped_evens",
            stage="C2",
            description="Clip values to [0, 10] and then keep only even integers.",
            input_type="list[int]",
            output_type="list[int]",
            ref_fn=lambda xs: [x for x in _ref_clip_0_10(xs) if x % 2 == 0],
            visible_inputs=[
                ([-5, 3, 4, 13, 7],),
                ([-1, 0, 1, 9, 10, 11],),
                ([2, 5, 8, 15, -3],),
                ([3, 5, 7, 9],),
                ([-2, 6, 12, 1],),
            ],
            hidden_inputs=[
                ([],),
                ([0],),
                ([5],),
                ([-7, -3, -1],),
                ([11, 13, 15],),
                ([1, 2, 3, 4, 5, 6],),
                ([-10, 2, 7, 8, 20],),
            ],
        ),
        _make_task(
            task_id="c2_sorted_unique_pos",
            stage="C2",
            description="Keep strictly positive integers, deduplicate, and sort ascending.",
            input_type="list[int]",
            output_type="list[int]",
            ref_fn=lambda xs: sorted(_ref_unique_preserve([x for x in xs if x > 0])),
            visible_inputs=[
                ([12, -2, 0, 2, 5, 1, 12],),
                ([-4, 0, -1],),
                ([9, 3, 3, 7, 0, -5],),
                ([4, 2, 4, 2],),
                ([15, 1, 5, -3, 1, 8],),
            ],
            hidden_inputs=[
                ([],),
                ([0],),
                ([0, 0, -1, -2],),
                ([8],),
                ([3, 2, 1, 3, 2, 1],),
                ([100, 50, 75, -25, 0, 50],),
                ([1, 1, 1],),
            ],
        ),
        _make_task(
            task_id="c2_count_pos_diffs",
            stage="C2",
            description="Count how many adjacent pairwise differences are strictly positive.",
            input_type="list[int]",
            output_type="int",
            ref_fn=lambda xs: sum(1 for d in _ref_pairwise_diffs(xs) if d > 0),
            visible_inputs=[
                ([1, 3, 2, 5, 5, 8],),
                ([5, 4, 3, 1],),
                ([-5, -2, 0, 4],),
                ([3, 3, 3],),
                ([7, 9, 2, 4],),
            ],
            hidden_inputs=[
                ([],),
                ([4],),
                ([1, 2],),
                ([2, 1],),
                ([1, 2, 3, 4, 5],),
                ([-10, -20, -15, -15, -5],),
                ([0, 1, 0, 1, 0, 1],),
            ],
        ),
        _make_task(
            task_id="c2_norm_unique_words",
            stage="C2",
            description="Normalize words (split + lowercase) and deduplicate preserving first-seen order.",
            input_type="str",
            output_type="list[str]",
            ref_fn=lambda s: _ref_unique_preserve(_ref_normalize_words(s)),
            visible_inputs=[
                ("Cat cat DOG dog cat",),
                ("  Hello  world  HELLO  code  mind ",),
                ("One Two Three",),
                ("   ",),
                ("Red BLUE red green BLUE yellow",),
            ],
            hidden_inputs=[
                ("",),
                ("ONLY",),
                ("a A a A",),
                ("Sun\tMoon\nSUN\tStar",),
                ("x y z y x w",),
                ("  Alpha BETA gamma ALPHA ",),
                ("foo bar baz bar",),
            ],
        ),
    ]


# ---------------------------------------------------------------------------
# Stage C3: 16 Authentic Real Self-Debugging Tasks
# ---------------------------------------------------------------------------

def get_stage_c3_tasks() -> list[PythonTask]:
    """Return 16 real Python self-debugging tasks with authentic bugs across 6 defect families."""
    return [
        # --- Family A: Off-by-one loop / slice bounds (3 tasks) ---
        _make_task(
            task_id="c3_dbg_sum_all_offbyone",
            stage="C3",
            description="Return the sum of all integers in xs (buggy loop drops the last element).",
            input_type="list[int]",
            output_type="int",
            ref_fn=lambda xs: sum(xs),
            buggy_starter=(
                "def solve(xs):\n"
                "    total = 0\n"
                "    for i in range(len(xs) - 1):\n"
                "        total += xs[i]\n"
                "    return total\n"
            ),
            visible_inputs=[
                ([1, 2, 3, 4],),
                ([5, -2, 7],),
                ([9],),
                ([],),
                ([-3, -4, 2],),
            ],
            hidden_inputs=[
                ([0],),
                ([10, 20, 30, 40],),
                ([-5, -5, -5],),
                ([1, -1, 1, -1, 5],),
                ([100],),
                ([2, 4, 6, 8, 10, 12],),
                ([-10, 0, 10],),
            ],
        ),
        _make_task(
            task_id="c3_dbg_double_skip_first",
            stage="C3",
            description="Return a list with every element doubled (buggy loop starts at index 1).",
            input_type="list[int]",
            output_type="list[int]",
            ref_fn=lambda nums: [x * 2 for x in nums],
            buggy_starter=(
                "def solve(nums):\n"
                "    out = []\n"
                "    for i in range(1, len(nums)):\n"
                "        out.append(nums[i] * 2)\n"
                "    return out\n"
            ),
            visible_inputs=[
                ([3, 1, 4],),
                ([-2, 5, 0],),
                ([7],),
                ([],),
                ([1, 2, 3, 4],),
            ],
            hidden_inputs=[
                ([0],),
                ([-5, -3, -1],),
                ([10, 20],),
                ([0, 0, 0],),
                ([9, -9, 9],),
                ([2, 4, 6, 8, 10],),
                ([-100],),
            ],
        ),
        _make_task(
            task_id="c3_dbg_drop_last_slice",
            stage="C3",
            description="Return all elements except the last (empty if len <= 1; buggy slice uses xs[1:]).",
            input_type="list[int]",
            output_type="list[int]",
            ref_fn=lambda xs: [] if len(xs) <= 1 else xs[:-1],
            buggy_starter=(
                "def solve(xs):\n"
                "    if len(xs) <= 1:\n"
                "        return []\n"
                "    return xs[1:]\n"
            ),
            visible_inputs=[
                ([1, 2, 3, 4],),
                ([9, 5],),
                ([-3, 0, 7],),
                ([4],),
                ([],),
            ],
            hidden_inputs=[
                ([0],),
                ([10, 20, 30],),
                ([-1, -2, -3, -4],),
                ([5, 5, 6],),
                ([8, 2],),
                ([1, 2, 3, 4, 5, 6],),
                ([0, 1, 0],),
            ],
        ),
        # --- Family B: Unguarded empty list / ZeroDivisionError / IndexError / ValueError (3 tasks) ---
        _make_task(
            task_id="c3_dbg_safe_mean",
            stage="C3",
            description="Return the float mean of xs, or 0.0 if xs is empty (crashes with ZeroDivisionError).",
            input_type="list[int]",
            output_type="float",
            ref_fn=lambda xs: 0.0 if not xs else sum(xs) / len(xs),
            buggy_starter=(
                "def solve(xs):\n"
                "    return sum(xs) / len(xs)\n"
            ),
            visible_inputs=[
                ([],),
                ([2, 4, 6],),
                ([1, 2],),
                ([-4, 4],),
                ([5],),
            ],
            hidden_inputs=[
                ([0],),
                ([10, 20, 30, 40],),
                ([-6, -2],),
                ([3, 3, 3, 3],),
                ([1, 2, 3, 4, 5],),
                ([-10, 0, 5, 5],),
                ([7, 8],),
            ],
        ),
        _make_task(
            task_id="c3_dbg_first_plus_last",
            stage="C3",
            description="Return xs[0] + xs[-1], or 0 if xs is empty (crashes with IndexError).",
            input_type="list[int]",
            output_type="int",
            ref_fn=lambda xs: 0 if not xs else xs[0] + xs[-1],
            buggy_starter=(
                "def solve(xs):\n"
                "    return xs[0] + xs[-1]\n"
            ),
            visible_inputs=[
                ([],),
                ([3, 1, 7],),
                ([5],),
                ([-4, 2, 9],),
                ([0, 8],),
            ],
            hidden_inputs=[
                ([0],),
                ([-3],),
                ([10, 20, 30, 40],),
                ([-5, -2, -8],),
                ([4, -4],),
                ([1, 1, 1, 1],),
                ([100, 0, -50],),
            ],
        ),
        _make_task(
            task_id="c3_dbg_span_range",
            stage="C3",
            description="Return max(vals) - min(vals), or 0 if vals is empty (crashes with ValueError).",
            input_type="list[int]",
            output_type="int",
            ref_fn=lambda vals: 0 if not vals else max(vals) - min(vals),
            buggy_starter=(
                "def solve(vals):\n"
                "    return max(vals) - min(vals)\n"
            ),
            visible_inputs=[
                ([],),
                ([2, 9, 4],),
                ([-5, 3, 1],),
                ([7],),
                ([4, 4, 4],),
            ],
            hidden_inputs=[
                ([0],),
                ([-10, -2, -8],),
                ([1, 100],),
                ([5, 5, 5, 5],),
                ([-3, -3],),
                ([12, 4, 9, 20, 1],),
                ([0, -1, 1],),
            ],
        ),
        # --- Family C: Wrong comparison operator (> vs >=, < vs <=, == vs !=) (3 tasks) ---
        _make_task(
            task_id="c3_dbg_filter_nonneg",
            stage="C3",
            description="Return all non-negative integers (x >= 0); buggy code uses x > 0.",
            input_type="list[int]",
            output_type="list[int]",
            ref_fn=lambda xs: [x for x in xs if x >= 0],
            buggy_starter=(
                "def solve(xs):\n"
                "    out = []\n"
                "    for x in xs:\n"
                "        if x > 0:\n"
                "            out.append(x)\n"
                "    return out\n"
            ),
            visible_inputs=[
                ([-2, 0, 3, -1, 0],),
                ([0, -5, -3],),
                ([1, 2, 0, 4],),
                ([-4, -1],),
                ([0, 7, -8, 2],),
            ],
            hidden_inputs=[
                ([],),
                ([0],),
                ([0, 0, 0],),
                ([-10, -20],),
                ([5, 10, 15],),
                ([-1, 0, 1, -2, 0, 2],),
                ([99, -99, 0],),
            ],
        ),
        _make_task(
            task_id="c3_dbg_count_at_most_five",
            stage="C3",
            description="Count integers <= 5; buggy code uses x < 5.",
            input_type="list[int]",
            output_type="int",
            ref_fn=lambda nums: sum(1 for x in nums if x <= 5),
            buggy_starter=(
                "def solve(nums):\n"
                "    c = 0\n"
                "    for x in nums:\n"
                "        if x < 5:\n"
                "            c += 1\n"
                "    return c\n"
            ),
            visible_inputs=[
                ([1, 5, 6, 3, 5],),
                ([5, 5, 5],),
                ([6, 7, 8],),
                ([-2, 0, 5, 10],),
                ([4, 5, 6],),
            ],
            hidden_inputs=[
                ([],),
                ([5],),
                ([6],),
                ([0, 1, 2, 3, 4, 5],),
                ([-10, -5, 5, 15],),
                ([7, 8, 9, 10],),
                ([5, 6, 5, 7, 4],),
            ],
        ),
        _make_task(
            task_id="c3_dbg_filter_odds",
            stage="C3",
            description="Return all odd integers; buggy code checks x % 2 == 0.",
            input_type="list[int]",
            output_type="list[int]",
            ref_fn=lambda xs: [x for x in xs if x % 2 != 0],
            buggy_starter=(
                "def solve(xs):\n"
                "    return [x for x in xs if x % 2 == 0]\n"
            ),
            visible_inputs=[
                ([1, 2, 3, 4, 5],),
                ([-3, -2, 0, 7],),
                ([2, 4, 6],),
                ([9, 1, -5, 8],),
                ([0, 1, 2],),
            ],
            hidden_inputs=[
                ([],),
                ([0],),
                ([1],),
                ([-7, -5, -3, -1],),
                ([10, 12, 14, 16],),
                ([3, 3, 4, 5, 6, 7],),
                ([-11, 22, -33, 44],),
            ],
        ),
        # --- Family D: Wrong accumulator init (0 vs 1, 0 vs xs[0]) (3 tasks) ---
        _make_task(
            task_id="c3_dbg_product_list",
            stage="C3",
            description="Return the product of all integers in xs (1 if empty); buggy code sets prod = 0.",
            input_type="list[int]",
            output_type="int",
            ref_fn=_ref_product,
            buggy_starter=(
                "def solve(xs):\n"
                "    prod = 0\n"
                "    for x in xs:\n"
                "        prod *= x\n"
                "    return prod\n"
            ),
            visible_inputs=[
                ([2, 3, 4],),
                ([5, -2],),
                ([],),
                ([7],),
                ([1, 0, 9],),
            ],
            hidden_inputs=[
                ([1],),
                ([-3, -4],),
                ([2, 2, 2, 2],),
                ([-1, -1, -1],),
                ([3, 5, 0, 2],),
                ([10, 10],),
                ([1, 2, 3, 4, 5],),
            ],
        ),
        _make_task(
            task_id="c3_dbg_max_with_negatives",
            stage="C3",
            description="Return the maximum integer in xs (0 if empty); buggy code initializes best = 0.",
            input_type="list[int]",
            output_type="int",
            ref_fn=lambda xs: max(xs) if xs else 0,
            buggy_starter=(
                "def solve(xs):\n"
                "    best = 0\n"
                "    for x in xs:\n"
                "        if x > best:\n"
                "            best = x\n"
                "    return best\n"
            ),
            visible_inputs=[
                ([-5, -2, -9],),
                ([-10, -3],),
                ([1, 7, 3],),
                ([-4, 0, -1],),
                ([-8],),
            ],
            hidden_inputs=[
                ([],),
                ([0],),
                ([-1, -1, -1],),
                ([-100, -50, -75],),
                ([5, 5, 2],),
                ([-3, 4, -9, 12],),
                ([-20, -2, -30, -2],),
            ],
        ),
        _make_task(
            task_id="c3_dbg_min_with_positives",
            stage="C3",
            description="Return the minimum integer in vals (0 if empty); buggy code initializes best = 0.",
            input_type="list[int]",
            output_type="int",
            ref_fn=lambda vals: min(vals) if vals else 0,
            buggy_starter=(
                "def solve(vals):\n"
                "    best = 0\n"
                "    for x in vals:\n"
                "        if x < best:\n"
                "            best = x\n"
                "    return best\n"
            ),
            visible_inputs=[
                ([5, 2, 9],),
                ([10, 3],),
                ([-4, 1, 7],),
                ([8],),
                ([4, 4, 6],),
            ],
            hidden_inputs=[
                ([],),
                ([0],),
                ([1, 1, 1],),
                ([100, 50, 75],),
                ([-5, -2, -9],),
                ([3, -4, 9, -12],),
                ([20, 2, 30, 2],),
            ],
        ),
        # --- Family E: Wrong arithmetic operator (+ vs -, + vs *) (2 tasks) ---
        _make_task(
            task_id="c3_dbg_pairwise_diffs_op",
            stage="C3",
            description="Return adjacent differences xs[i+1] - xs[i]; buggy code uses + instead of -.",
            input_type="list[int]",
            output_type="list[int]",
            ref_fn=_ref_pairwise_diffs,
            buggy_starter=(
                "def solve(xs):\n"
                "    out = []\n"
                "    for i in range(len(xs) - 1):\n"
                "        out.append(xs[i + 1] + xs[i])\n"
                "    return out\n"
            ),
            visible_inputs=[
                ([5, 2, 8],),
                ([1, 4, 9, 3],),
                ([-2, 3, -1],),
                ([6, 6],),
                ([4],),
            ],
            hidden_inputs=[
                ([],),
                ([0],),
                ([10, 7, 4, 1],),
                ([-5, -5, -5],),
                ([0, 10, 0, -10],),
                ([2, 5, 11, 20],),
                ([100, 50],),
            ],
        ),
        _make_task(
            task_id="c3_dbg_sum_of_squares_op",
            stage="C3",
            description="Return sum of squares of elements in xs; buggy code adds x + x instead of x * x.",
            input_type="list[int]",
            output_type="int",
            ref_fn=lambda xs: sum(x * x for x in xs),
            buggy_starter=(
                "def solve(xs):\n"
                "    total = 0\n"
                "    for x in xs:\n"
                "        total += x + x\n"
                "    return total\n"
            ),
            visible_inputs=[
                ([3, 4],),
                ([-2, 5],),
                ([1, 2, 3],),
                ([0, -4, 1],),
                ([5],),
            ],
            hidden_inputs=[
                ([],),
                ([0],),
                ([-3, -3, -3],),
                ([2, 2, 2],),
                ([6, 0, -1],),
                ([1, 2, 3, 4, 5],),
                ([10, -10],),
            ],
        ),
        # --- Family F: Missing abs() / Swapped return/branch order (2 tasks) ---
        _make_task(
            task_id="c3_dbg_manhattan_dist",
            stage="C3",
            description="Return the absolute distance abs(a - b) between integers a and b; buggy code omits abs().",
            input_type="tuple[int,int]",
            output_type="int",
            ref_fn=lambda a, b: abs(a - b),
            buggy_starter=(
                "def solve(a, b):\n"
                "    return a - b\n"
            ),
            visible_inputs=[
                (2, 9),
                (8, 3),
                (-3, 4),
                (5, 5),
                (-7, -2),
            ],
            hidden_inputs=[
                (0, 0),
                (0, 10),
                (10, 0),
                (-10, -10),
                (-15, -3),
                (4, -6),
                (100, 250),
            ],
        ),
        _make_task(
            task_id="c3_dbg_clamp_sign_branch",
            stage="C3",
            description="Return 1 if x >= 0 else -1; buggy code has swapped if/else return branches.",
            input_type="int",
            output_type="int",
            ref_fn=lambda x: 1 if x >= 0 else -1,
            buggy_starter=(
                "def solve(x):\n"
                "    if x >= 0:\n"
                "        return -1\n"
                "    else:\n"
                "        return 1\n"
            ),
            visible_inputs=[
                (0,),
                (5,),
                (-1,),
                (-10,),
                (42,),
            ],
            hidden_inputs=[
                (1,),
                (-2,),
                (100,),
                (-100,),
                (7,),
                (-999,),
                (3,),
            ],
        ),
    ]


# ---------------------------------------------------------------------------
# Stage C4: 12 Unseen Multi-Stage Transfer Tasks (3-to-4 step pipelines)
# ---------------------------------------------------------------------------

def get_stage_c4_tasks() -> list[PythonTask]:
    """Return 12 harder unseen 3-to-4 step Stage C4 tasks built from reusable C1/C2 patterns."""
    return [
        _make_task(
            task_id="c4_sum_pos_evens_squared",
            stage="C4",
            description="Sum the squares of strictly positive even integers in xs (4-step pipeline).",
            input_type="list[int]",
            output_type="int",
            ref_fn=lambda xs: sum(x * x for x in xs if x > 0 and x % 2 == 0),
            visible_inputs=[
                ([-4, 0, 1, 2, 3, 4],),
                ([6, -6, 5, 2],),
                ([-2, 0, 3, 7],),
                ([2, 2, 4, -8, 1],),
                ([8, 3, -4, 0, 2],),
            ],
            hidden_inputs=[
                ([],),
                ([0],),
                ([-4, -2, -8],),
                ([1, 3, 5, 7],),
                ([10, 4, -10, 1, 2],),
                ([6, 6, 0, -2],),
                ([12],),
            ],
        ),
        _make_task(
            task_id="c4_max_prefix_of_clipped",
            stage="C4",
            description="Clip values to [0, 10], take prefix sums, and return safe_max (3-step pipeline).",
            input_type="list[int]",
            output_type="int",
            ref_fn=lambda xs: _ref_safe_max(_ref_prefix_sums(_ref_clip_0_10(xs))),
            visible_inputs=[
                ([-5, 3, 12, 4],),
                ([15, -2, 0, 8],),
                ([-10, -3, -1],),
                ([2, 5, 10, 20],),
                ([6, 11, -1, 3],),
            ],
            hidden_inputs=[
                ([],),
                ([0],),
                ([-7, -2],),
                ([25, 30, 40],),
                ([1, 2, 3, 4, 5],),
                ([10, 0, 10, -5, 2],),
                ([9],),
            ],
        ),
        _make_task(
            task_id="c4_sum_diffs_sorted_unique",
            stage="C4",
            description="Deduplicate xs, sort ascending, take pairwise diffs, and sum them (4-step pipeline).",
            input_type="list[int]",
            output_type="int",
            ref_fn=lambda xs: sum(_ref_pairwise_diffs(sorted(_ref_unique_preserve(xs)))),
            visible_inputs=[
                ([5, 1, 5, 19, 2, 32],),
                ([3, 3, 3],),
                ([-4, 2, -4, 0, 7],),
                ([10, 4, 1, 10],),
                ([8, 2, 5, 5, 11],),
            ],
            hidden_inputs=[
                ([],),
                ([4],),
                ([6, 6, 6],),
                ([-10, -5, -10, -1],),
                ([1, 2, 3, 4, 5],),
                ([20, 10, 30, 10],),
                ([0, 100, 50],),
            ],
        ),
        _make_task(
            task_id="c4_max_long_word_length",
            stage="C4",
            description="Filter words with len > 3, compute lengths, and return safe_max (3-step pipeline).",
            input_type="list[str]",
            output_type="int",
            ref_fn=lambda ws: _ref_safe_max([len(w) for w in ws if len(w) > 3]),
            visible_inputs=[
                (["hi", "code", "cat", "python", "ai"],),
                (["one", "two", "six"],),
                (["alpha", "beta", "go", "delta"],),
                (["tree", "sun", "galaxy"],),
                (["a", "bb", "ccc", "dddd"],),
            ],
            hidden_inputs=[
                ([],),
                ([""],),
                (["a", "ab", "abc"],),
                (["abcd"],),
                (["four", "five", "seven", "two", "eight"],),
                (["prometheus", "agi", "code", "mind"],),
                (["", "123", "1234", "1234567"],),
            ],
        ),
        _make_task(
            task_id="c4_prefix_pos_evens_squared",
            stage="C4",
            description="Filter positive evens, square them, and return running prefix sums (4-step pipeline).",
            input_type="list[int]",
            output_type="list[int]",
            ref_fn=lambda xs: _ref_prefix_sums([x * x for x in xs if x > 0 and x % 2 == 0]),
            visible_inputs=[
                ([-4, 0, 1, 2, 3, 4, 6, 8],),
                ([6, -6, 5, 2],),
                ([-2, 0, 3, 7],),
                ([2, 4, 6, 1],),
                ([0, 8, -2, 2],),
            ],
            hidden_inputs=[
                ([],),
                ([0],),
                ([-4, -2, -6],),
                ([1, 3, 5],),
                ([2, 2, 2],),
                ([10, -2, 4, 3, 6],),
                ([12],),
            ],
        ),
        _make_task(
            task_id="c4_sum_top3_unique_desc",
            stage="C4",
            description="Deduplicate xs, sort descending, take top 3, and return their sum (4-step pipeline).",
            input_type="list[int]",
            output_type="int",
            ref_fn=lambda xs: sum(sorted(_ref_unique_preserve(xs), reverse=True)[:3]),
            visible_inputs=[
                ([4, 9, 9, 1, 7, 2, -3],),
                ([5, 5, 2],),
                ([-1, -5, -2, -9, -1],),
                ([10, 20, 30, 40],),
                ([3, 8, 8, 1, 6],),
            ],
            hidden_inputs=[
                ([],),
                ([7],),
                ([4, 4, 4],),
                ([1, 2],),
                ([9, 8, 7, 6, 5, 4],),
                ([0, -1, 0, 2, -3, 5, 5],),
                ([100, 50, 75, 100, 25],),
            ],
        ),
        _make_task(
            task_id="c4_sum_clean_word_lengths",
            stage="C4",
            description="Normalize words from string s, get word lengths, and return total character count (3-step pipeline).",
            input_type="str",
            output_type="int",
            ref_fn=lambda s: sum(len(w) for w in _ref_normalize_words(s)),
            visible_inputs=[
                ("  Hello   WORLD ",),
                ("a  BB  ccc  DDDD",),
                ("   ",),
                ("Python\tCode\nMind",),
                ("Hi  there  friend",),
            ],
            hidden_inputs=[
                ("",),
                ("X",),
                ("  one   two   three  ",),
                ("ALPHA beta GAMMA delta",),
                ("   \t\n  ",),
                ("go fast now",),
                ("Optimus Three Rocks",),
            ],
        ),
        _make_task(
            task_id="c4_sum_abs_pairwise_diffs",
            stage="C4",
            description="Return total variation: sum of absolute adjacent pairwise differences (3-step pipeline).",
            input_type="list[int]",
            output_type="int",
            ref_fn=lambda xs: sum(abs(d) for d in _ref_pairwise_diffs(xs)),
            visible_inputs=[
                ([15, 2, 18, 1, 9],),
                ([2, 2, 5, 0],),
                ([-4, 2, -1],),
                ([9, 4],),
                ([6],),
            ],
            hidden_inputs=[
                ([],),
                ([0],),
                ([5, 5, 5, 5],),
                ([1, 2, 3, 4],),
                ([4, 3, 2, 1],),
                ([-10, -2, -15, 5],),
                ([0, 100, 0],),
            ],
        ),
        _make_task(
            task_id="c4_square_clipped_evens",
            stage="C4",
            description="Clip values to [0, 10], keep even integers, and square them (3-step pipeline).",
            input_type="list[int]",
            output_type="list[int]",
            ref_fn=lambda xs: [x * x for x in _ref_clip_0_10(xs) if x % 2 == 0],
            visible_inputs=[
                ([-5, 3, 4, 13, 7],),
                ([-1, 0, 1, 9, 10, 11],),
                ([2, 5, 8, 15, -3],),
                ([3, 5, 7, 9],),
                ([-2, 6, 12, 1],),
            ],
            hidden_inputs=[
                ([],),
                ([0],),
                ([5],),
                ([-7, -3, -1],),
                ([11, 13, 15],),
                ([1, 2, 3, 4, 5, 6],),
                ([-10, 2, 7, 8, 20],),
            ],
        ),
        _make_task(
            task_id="c4_diffs_sorted_unique_pos",
            stage="C4",
            description="Keep positives, deduplicate, sort ascending, and return adjacent diffs (4-step pipeline).",
            input_type="list[int]",
            output_type="list[int]",
            ref_fn=lambda xs: _ref_pairwise_diffs(
                sorted(_ref_unique_preserve([x for x in xs if x > 0]))
            ),
            visible_inputs=[
                ([5, -2, 0, 2, 5, 1, 15, 30],),
                ([-4, 0, -1],),
                ([9, 3, 3, 7, 0, -5],),
                ([4, 2, 4, 2],),
                ([14, 1, 5, -3, 1, 8],),
            ],
            hidden_inputs=[
                ([],),
                ([0],),
                ([0, 0, -1, -2],),
                ([8],),
                ([3, 2, 1, 3, 2, 1],),
                ([100, 50, 75, -25, 0, 50],),
                ([1, 1, 1],),
            ],
        ),
        _make_task(
            task_id="c4_freq_clean_word_lengths",
            stage="C4",
            description="Normalize words from string s, get lengths, and return length frequency dict (3-step pipeline).",
            input_type="str",
            output_type="dict[int,int]",
            ref_fn=lambda s: _ref_freq_count([len(w) for w in _ref_normalize_words(s)]),
            visible_inputs=[
                ("  Hi   cat  dog  code ",),
                ("a BB c DD eee",),
                ("   ",),
                ("Python Code Mind Test",),
                ("one two six four five",),
            ],
            hidden_inputs=[
                ("",),
                ("X",),
                ("aa bb cc dd",),
                ("ALPHA beta GAMMA delta",),
                ("   \t\n  ",),
                ("go to the moon now",),
                ("Optimus Three Code Mind",),
            ],
        ),
        _make_task(
            task_id="c4_norm_unique_long_word_lengths",
            stage="C4",
            description="Normalize words, deduplicate preserving order, keep len > 3, and return lengths (4-step pipeline).",
            input_type="str",
            output_type="list[int]",
            ref_fn=lambda s: [
                len(w)
                for w in _ref_unique_preserve(_ref_normalize_words(s))
                if len(w) > 3
            ],
            visible_inputs=[
                ("Cat python CODE code cat alpha",),
                ("  Hello  hi  HELLO  world  to  supernova ",),
                ("a bb ccc",),
                ("Red BLUE red green BLUE star yellow",),
                ("Mind CODE mind prometheus ai",),
            ],
            hidden_inputs=[
                ("",),
                ("   ",),
                ("ONE two SIX",),
                ("Alpha ALPHA alpha",),
                ("Sun\tMoon\nSUN\tGalaxy\tmoon",),
                ("four five FOUR seven six eight",),
                ("  optimus  code  OPT  optimus  three ",),
            ],
        ),
    ]


def get_all_python_tasks() -> dict[str, list[PythonTask]]:
    """Return all 4 stages (`C1`, `C2`, `C3`, `C4`) as a keyed dictionary."""
    return {
        "C1": get_stage_c1_tasks(),
        "C2": get_stage_c2_tasks(),
        "C3": get_stage_c3_tasks(),
        "C4": get_stage_c4_tasks(),
    }


def assert_strict_task_integrity(tasks: list[PythonTask]) -> None:
    """Validate strict disjointness, split sizes, and stage contracts across `tasks`."""
    seen_ids: set[str] = set()
    for task in tasks:
        if task.task_id in seen_ids:
            raise AssertionError(f"Duplicate task_id: {task.task_id}")
        seen_ids.add(task.task_id)
        if not (4 <= len(task.visible_examples) <= 6):
            raise AssertionError(f"{task.task_id}: invalid visible_examples count")
        if not (6 <= len(task.hidden_tests) <= 10):
            raise AssertionError(f"{task.task_id}: invalid hidden_tests count")
        vis = {repr(inp) for inp, _ in task.visible_examples}
        hid = {repr(inp) for inp, _ in task.hidden_tests}
        if vis & hid:
            raise AssertionError(
                f"{task.task_id}: visible_examples and hidden_tests overlap: {vis & hid}"
            )
        if task.stage == "C3" and not task.buggy_starter:
            raise AssertionError(f"{task.task_id}: Stage C3 task missing buggy_starter")


__all__ = [
    "PythonTask",
    "assert_strict_task_integrity",
    "get_all_python_tasks",
    "get_stage_c1_tasks",
    "get_stage_c2_tasks",
    "get_stage_c3_tasks",
    "get_stage_c4_tasks",
]
