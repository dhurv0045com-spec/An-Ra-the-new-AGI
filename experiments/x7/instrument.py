"""Validate public endpoints without consulting neural predictions or sealed study worlds."""

from .tasks import build_x7_paired_panel, training_batch, audit_x7_split_independence
from .evaluation import _prompt_at
from experiments.x6.oracle import (
    parse_public_prompt,
    _solve_from_parsed_fields,
    run_x6_stage_a_shortcut_audit,
)


def qualify():
    shortcut = run_x6_stage_a_shortcut_audit()
    if not shortcut["passed"]:
        raise ValueError("Inherited public-oracle or shortcut audit failed")
    checked = 0
    groups = build_x7_paired_panel("dev", 82071, 64)
    for group in groups:
        for case in group:
            rendered = [_prompt_at(case, r) for r in (0, 1)]
            if rendered[0] == rendered[1]:
                raise ValueError("Identical evaluation views")
            for prompt in rendered:
                act = _solve_from_parsed_fields(parse_public_prompt(prompt))
                expected = case["private_gold"]
                if (act.operation, act.argument) != (
                    expected["gold_op"],
                    expected["gold_arg"],
                ):
                    raise ValueError(f"Public oracle mismatch: {case['case_id']}")
                checked += 1
    train = [c for i in range(32) for c in training_batch(7, i, "broad_fresh", 16)]
    dev = [c for g in groups for c in g]
    audit = audit_x7_split_independence(dict(train=train, dev=dev))
    if (
        not audit["passed"]
        or audit_x7_split_independence(dict(train=train, dev=train[:1]))["passed"]
    ):
        raise ValueError("Train/development split audit failed")
    return dict(
        checked_public_views=checked,
        matched_gold=checked,
        shortcut_audit=shortcut,
        split_audit=audit,
    )
