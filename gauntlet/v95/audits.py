"""Split deduplication, answerability audit, shortcut controls, and panel rejection gatekeeper."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any

from gauntlet.v95.schema import CanonicalCase, EvalTrack
from gauntlet.v95.worlds import enumerate_affine_mod_p_world, solve_case_oracle_b


def audit_split_deduplication(cases: Sequence[CanonicalCase]) -> dict[str, Any]:
    """Enforce exact & semantic deduplication across splits AND keep related variants together."""
    exact_splits: dict[str, set[str]] = {}
    exact_counts: Counter[tuple[str, str]] = Counter()
    sem_splits: dict[str, set[str]] = {}
    parent_splits: dict[str, set[str]] = {}
    for c in cases:
        efp = c.exact_input_fingerprint()
        exact_splits.setdefault(efp, set()).add(c.split)
        exact_counts[(c.split, efp)] += 1
        sem_splits.setdefault(c.semantic_fingerprint(), set()).add(c.split)
        parent_splits.setdefault(c.parent_id, set()).add(c.split)

    exact_leaks = [fp for fp, s in exact_splits.items() if len(s) > 1]
    intra_dups = sum(cnt - 1 for cnt in exact_counts.values() if cnt > 1)
    sem_leaks = [fp for fp, s in sem_splits.items() if len(s) > 1]
    split_parents = {pid: sorted(s) for pid, s in parent_splits.items() if len(s) > 1}

    return {
        "passed": not exact_leaks and not sem_leaks and not split_parents,
        "exact_cross_split_leaks": len(exact_leaks),
        "intra_split_exact_duplicates": intra_dups,
        "semantic_cross_split_leaks": len(sem_leaks),
        "fragmented_parents": split_parents,
        "total_cases": len(cases),
        "distinct_parents": len(parent_splits),
    }


def audit_answerability(cases: Sequence[CanonicalCase]) -> dict[str, Any]:
    """Audit whether every case is answerable and matches the independent oracle before scoring."""
    unanswerable_marked_base: list[str] = []
    oracle_mismatches: list[dict[str, Any]] = []
    ambiguous_cases: list[str] = []
    for c in cases:
        o_ans, o_tr = solve_case_oracle_b(c)
        if c.expected_relation == "unidentifiable":
            ambiguous_cases.append(c.case_id)
            if c.semantic_program.get("kind") == "affine_infer":
                enum = enumerate_affine_mod_p_world(
                    [tuple(d) for d in c.semantic_program["demos"]],
                    int(c.semantic_program["query_x"]),
                    p=int(c.semantic_program["mod"]),
                )
                if enum["identifiable"]:
                    oracle_mismatches.append({"case_id": c.case_id, "reason": "Marked unidentifiable but unique affine rule exists"})
            continue
        if o_ans != c.gold_answer or o_tr != c.gold_trace:
            oracle_mismatches.append({"case_id": c.case_id, "oracle": o_ans, "gold": c.gold_answer})
        if c.semantic_program.get("kind") == "affine_infer":
            enum = enumerate_affine_mod_p_world(
                [tuple(d) for d in c.semantic_program["demos"]],
                int(c.semantic_program["query_x"]),
                p=int(c.semantic_program["mod"]),
            )
            if not enum["identifiable"]:
                unanswerable_marked_base.append(c.case_id)
    return {
        "passed": not oracle_mismatches and not unanswerable_marked_base,
        "total_cases": len(cases),
        "ambiguous_cases": ambiguous_cases,
        "unanswerable_marked_base": unanswerable_marked_base,
        "oracle_mismatches": oracle_mismatches,
    }


def _acc(cases: Sequence[CanonicalCase], preds: Sequence[str]) -> float:
    if not cases:
        return 0.0
    hits = 0
    for c, p in zip(cases, preds):
        if c.allowed_answers:
            hits += int(p in c.allowed_answers)
        else:
            hits += int(p == c.gold_answer)
    return hits / len(cases)


def run_label_prior_control(cases: Sequence[CanonicalCase]) -> float:
    """Always predict the single most frequent gold label."""
    if not cases:
        return 0.0
    top = Counter(c.gold_answer for c in cases).most_common(1)[0][0]
    return _acc(cases, [top] * len(cases))


def run_length_only_control(cases: Sequence[CanonicalCase]) -> float:
    """Lookup majority gold answer keyed solely by input depth/length."""
    by_len: dict[int, list[str]] = {}
    for c in cases:
        by_len.setdefault(c.depth, []).append(c.gold_answer)
    mode_by_len = {k: Counter(v).most_common(1)[0][0] for k, v in by_len.items()}
    return _acc(cases, [mode_by_len[c.depth] for c in cases])


def run_position_only_control(cases: Sequence[CanonicalCase]) -> float:
    """Lookup majority gold answer by variant position/index within its parent."""
    by_pos: dict[int, list[str]] = {}
    seen_p: dict[str, int] = {}
    positions: list[int] = []
    for c in cases:
        pos = seen_p.get(c.parent_id, 0)
        seen_p[c.parent_id] = pos + 1
        positions.append(pos)
        by_pos.setdefault(pos, []).append(c.gold_answer)
    mode_pos = {k: Counter(v).most_common(1)[0][0] for k, v in by_pos.items()}
    return _acc(cases, [mode_pos[p] for p in positions])


def run_nearest_example_control(cases: Sequence[CanonicalCase], reference_cases: Sequence[CanonicalCase] | None = None) -> float:
    """Leave-one-out (or train-ref) nearest-example lookup by (track, family, depth)."""
    pool = list(reference_cases) if reference_cases is not None else list(cases)
    preds: list[str] = []
    for c in cases:
        candidates = [r for r in pool if r.case_id != c.case_id and r.track == c.track]
        if not candidates:
            preds.append("")
            continue
        best = min(candidates, key=lambda r: (0 if r.family == c.family else 1, abs(r.depth - c.depth)))
        preds.append(best.gold_answer)
    return _acc(cases, preds)


def run_shuffled_demo_control(
    cases: Sequence[CanonicalCase],
    predict_fn: Callable[[dict[str, Any]], str] | None = None,
) -> dict[str, Any]:
    """Shuffle demonstration order on remapped-symbol cases to check order invariance."""
    demo_cases = [c for c in cases if c.track == EvalTrack.REMAPPED_SYMBOLS_SUFFICIENT and c.public_input.get("demos")]
    if not demo_cases:
        return {"n": 0, "invariance_rate": None}
    fn = predict_fn or (lambda view: solve_case_oracle_b(next(c for c in demo_cases if c.case_id == view["case_id"]))[0])
    consistent = 0
    for c in demo_cases:
        orig = fn(c.model_view())
        shuf_view = c.model_view()
        shuf_in = dict(shuf_view["public_input"])
        shuf_in["demos"] = list(reversed(shuf_in["demos"]))
        shuf_view["public_input"] = shuf_in
        alt = fn(shuf_view)
        if orig == alt:
            consistent += 1
    return {"n": len(demo_cases), "invariance_rate": consistent / len(demo_cases)}


def run_exact_oracle_control(cases: Sequence[CanonicalCase]) -> float:
    """Verify the independent Interpreter-B oracle solves 100% of answerable cases."""
    preds = [solve_case_oracle_b(c)[0] for c in cases]
    return _acc(cases, preds)


def validate_panel_health(
    cases: Sequence[CanonicalCase],
    *,
    shortcut_threshold: float = 0.80,
) -> dict[str, Any]:
    """Reject a broken panel if any shortcut solves it, oracle fails, or splits leak."""
    dedup = audit_split_deduplication(cases)
    ans = audit_answerability(cases)
    # Run shortcut checks on identifiable multi-answer cases (excluding degenerate single-case tracks)
    non_trivial = [c for c in cases if c.track not in (EvalTrack.AMBIGUOUS_DEMOS, EvalTrack.ADAPTIVE_INFERENCE)]
    oracle_acc = run_exact_oracle_control(cases)
    shortcuts = {
        "label_prior": round(run_label_prior_control(non_trivial), 4),
        "length_only": round(run_length_only_control(non_trivial), 4),
        "position_only": round(run_position_only_control(non_trivial), 4),
        "nearest_example": round(run_nearest_example_control(non_trivial), 4),
    }
    broken_reasons: list[str] = []
    if not dedup["passed"]:
        broken_reasons.append("CROSS_SPLIT_LEAKAGE_OR_FRAGMENTED_PARENT")
    if not ans["passed"]:
        broken_reasons.append("ORACLE_OR_ANSWERABILITY_FAILURE")
    if oracle_acc < 1.0:
        broken_reasons.append(f"ORACLE_BELOW_100:{oracle_acc:.4f}")
    for sname, sscore in shortcuts.items():
        if sscore >= shortcut_threshold:
            broken_reasons.append(f"SHORTCUT_SOLVED:{sname}={sscore:.4f}")
    return {
        "accepted": len(broken_reasons) == 0,
        "broken_reasons": broken_reasons,
        "dedup": dedup,
        "answerability": ans,
        "oracle_accuracy": round(oracle_acc, 4),
        "shortcuts": shortcuts,
    }
