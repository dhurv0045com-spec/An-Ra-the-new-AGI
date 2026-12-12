"""Keep delivery integrity, test coverage and scientific interpretation separate."""

from collections import Counter, defaultdict

from gauntlet.contracts import TestStatus

from .stats import cluster_bootstrap_ci, wilson_ci

MEASURED = {TestStatus.OBSERVED, TestStatus.PASS, TestStatus.FAIL}
INCOMPLETE = {
    TestStatus.UNQUALIFIED,
    TestStatus.NOT_RUN_BUDGET,
    TestStatus.BLOCKED_MISSING_ARTIFACT,
    TestStatus.NOT_RUN_TIER_CAP,
    TestStatus.NOT_RUN_UNSUPPORTED,
    TestStatus.PENDING_CONFIRMATION,
    TestStatus.SEALED_REPEATED_ACCESS,
}


def disposition(plan, results, scorecard, mutated, verified):
    blockers = [
        f"{r.test_id}:{r.status.value}"
        for r in results
        if r.status in {TestStatus.FAIL, TestStatus.ERROR, TestStatus.INVALID_INSTRUMENT, *INCOMPLETE}
    ]
    if mutated:
        blockers.append("WEIGHTS_CHANGED")
    if not verified:
        blockers.append("EVIDENCE_VERIFICATION_FAILED")
    if not any(r.status in MEASURED for r in results):
        blockers.append("NO_MEASUREMENTS")
    if not scorecard.integrity_gate_passed:
        verdict = "INVALID_INSTRUMENT"
    elif (
        mutated
        or not verified
        or any(
            r.status in {TestStatus.FAIL, TestStatus.ERROR, TestStatus.INVALID_INSTRUMENT}
            for r in results
        )
    ):
        verdict = "REJECTED"
    elif blockers:
        verdict = "INCOMPLETE"
    else:
        verdict = "QUALIFIED"
    return verdict, tuple(blockers)


def panel_health(panel):
    seen = Counter(c.prompt_sha256() for c in panel.cases)
    groups = defaultdict(list)
    for c in panel.cases:
        groups[c.parent_id].append(c)
    repeated, ineffective, drift, incomplete = [], [], [], []
    for parent, cases in groups.items():
        if {c.renderer for c in cases} != set(panel.renderers):
            incomplete.append(parent)
        for renderer in {c.renderer for c in cases}:
            group = [c for c in cases if c.renderer == renderer]
            base = [c for c in group if not c.is_edited]
            edited = [c for c in group if c.is_edited]
            if len(base) != 1 or len(edited) != 1:
                incomplete.append(parent)
                continue
            a, b = base[0], edited[0]
            if a.public_prompt == b.public_prompt:
                repeated.append(parent)
            same = (a.gold_op, a.gold_payload) == (b.gold_op, b.gold_payload)
            if b.edit_relevance == "relevant" and same:
                ineffective.append(parent)
            if b.edit_relevance == "irrelevant" and not same:
                drift.append(parent)
    return {
        "views": len(panel.cases),
        "parents": len(groups),
        "unique_prompts": len(seen),
        "duplicate_views": len(panel.cases) - len(seen),
        "identical_twins": sorted(set(repeated)),
        "relevant_label_unchanged": sorted(set(ineffective)),
        "irrelevant_label_changed": sorted(set(drift)),
        "unpaired_parents": sorted(set(incomplete)),
    }


def paired_changes(rows):
    """Matched by parent and renderer. Identify what broke after changing one fact."""
    paired = defaultdict(dict)
    for r in rows:
        paired[(r.parent_id, r.renderer)][r.is_edited] = r
    counts = {kind: Counter() for kind in ("relevant", "irrelevant")}
    for pair in paired.values():
        if len(pair) != 2:
            continue
        before, after = pair[False], pair[True]
        if after.edit_relevance not in counts:
            continue
        group = counts[after.edit_relevance]
        group["pairs"] += 1
        if before.exact_correct:
            group["base_correct"] += 1
            if after.exact_correct:
                group["both_correct"] += 1
            elif (after.parsed_op, after.parsed_payload) == (before.parsed_op, before.parsed_payload):
                group["unchanged_wrong_after_edit"] += 1
            else:
                group["changed_wrong_after_edit"] += 1
        elif after.exact_correct:
            group["recovered"] += 1
        else:
            group["both_wrong"] += 1
    fields = (
        "pairs",
        "base_correct",
        "both_correct",
        "unchanged_wrong_after_edit",
        "changed_wrong_after_edit",
        "recovered",
        "both_wrong",
    )
    return {
        kind: {
            **{f: group[f] for f in fields},
            "correct_after_given_correct_before": group["both_correct"] / group["base_correct"]
            if group["base_correct"]
            else None,
        }
        for kind, group in counts.items()
    }


def summarize(plan, results, card, panel, evidence):
    primary_ids = {c.case_id for c in panel.cases}
    primary = [r for r in evidence if r.case_id in primary_ids]
    groups = defaultdict(list)
    for r in primary:
        groups[r.parent_id].append(r)
    health = panel_health(panel)
    complete = len(primary) == len(primary_ids) and {r.case_id for r in primary} == primary_ids
    rates = [int(all(r.exact_correct for r in group)) for group in groups.values()]
    statuses = {r.test_id: r.status.value for r in results}
    missing = sorted({dep for r in results for dep in r.metadata.get("missing_prerequisites", [])})
    unpassed = [k for k in ("I01", "I02", "I03", "I04", "I05") if statuses.get(k) != "PASS"]
    issues = [f"{k}={v}" for k, v in statuses.items() if v not in ("PASS", "OBSERVED", "NOT_APPLICABLE")]
    warnings = []
    exclusions = [x if isinstance(x, dict) else x.to_dict() for x in plan.excluded_tests]
    targeted = any(e["reason_code"] == "NOT_REQUESTED" for e in exclusions)
    unavailable = {
        e["test_id"]: e["reason_code"]
        for e in exclusions
        if targeted and e["reason_code"] in ("NOT_RUN_TIER_CAP", "NOT_RUN_UNSUPPORTED")
    }
    if unavailable:
        warnings.append("Requested checks outside available scope: " + ", ".join(sorted(unavailable)))
    if targeted:
        warnings.append("Targeted subset. Interpret only the scheduled tests.")
    if plan.subject.is_fixture:
        warnings.append("Fixture or control. Exclude from trained-model rankings.")
    if not plan.budget.rankable:
        warnings.append("Triage profile.")
    if unpassed:
        warnings.append("Missing or unsuccessful instrument checks: " + ", ".join(unpassed))
    if missing:
        warnings.append("Unscheduled prerequisites: " + ", ".join(missing))
    if not complete:
        warnings.append("No complete primary prediction panel.")
    if any(
        health[k]
        for k in (
            "duplicate_views",
            "unpaired_parents",
            "relevant_label_unchanged",
            "irrelevant_label_changed",
        )
    ):
        warnings.append("Panel contains repeated, incomplete or non-discriminating contrasts.")
    if issues:
        warnings.append("Unresolved tests: " + ", ".join(issues))
    if plan.subject.unknown_reasons or not (plan.subject.training_exposure or {}).get("verified"):
        warnings.append("Provenance or training exposure is unverified.")
    if panel.panel_class not in ("public_anchor", "public_transfer", "sealed_confirm"):
        warnings.append("Custom or diagnostic panel. Independent task validation required.")
    if not plan.subject.checkpoint_sha256:
        warnings.append("No checkpoint digest in the subject manifest.")
    if any(r.test_id == "I03" and r.submetrics.get("typed_gold_self_checks") for r in results):
        warnings.append("Some reference labels have only been checked for syntax.")
    if panel.panel_class == "public_transfer":
        warnings.append(
            "Public diagnostic contrasts. No evidence of training transfer without a matched baseline."
        )
    family = {}
    for name in sorted({r.family for r in primary}):
        rows = [r for r in primary if r.family == name]
        ids = {r.parent_id for r in rows}
        family[name] = {
            "views": len(rows),
            "parents": len(ids),
            "correct": sum(r.exact_correct for r in rows),
            "all_views_correct": sum(all(r.exact_correct for r in groups[p]) for p in ids)
            if complete
            else None,
            "changes": paired_changes(rows) if complete else None,
            "right_action_wrong_payload": sum(r.action_correct and not r.payload_correct for r in rows),
        }
    return {
        "schema": "gauntlet-review-v1",
        "subject": plan.subject.subject_id,
        "fixture": plan.subject.is_fixture,
        "profile": plan.budget.profile,
        "panel": panel.panel_id,
        "health": health,
        "complete_panel": complete,
        "evidence_rows": len(primary),
        "joint_parent_ci": cluster_bootstrap_ci(rates, n_resamples=2000) if complete else None,
        "joint_parent_wilson": wilson_ci(sum(rates), len(rates)) if complete else None,
        "joint_parents_correct": sum(rates) if complete else None,
        "family": family,
        "unavailable_requests": unavailable,
        "status_counts": dict(Counter(statuses.values())),
        "warnings": warnings,
        "eligible_for_review": not warnings and card.integrity_gate_passed,
        "causal_claim": False,
        "promotion": False,
    }
