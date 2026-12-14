"""Data testers (D01 - D09): T0/T1 static, structural, counterfactual & shortcut audits (zero training)."""

from __future__ import annotations

from collections import Counter, defaultdict
import math
import time
from typing import Any, Mapping, Sequence

from anra_v5.planthir.design import canonical_structural_hash, verify_split_disjointness
from anra_v5.planthir.scoring import parse_typed_output_envelope

from gauntlet.adapters.base import EvaluatedContext
from gauntlet.adapters.models import DatasetAdapter
from gauntlet.adapters.oracles import FamilyShortcutPolicy, LastRowCopyPolicy
from gauntlet.contracts import BudgetSpec, TestContract, TestResult, TestStatus, TestTier
from gauntlet.protocols.panels import build_panel, enumerate_compatible_f17_ops, solve_public_case


def _extract_splits(ctx: EvaluatedContext) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    if isinstance(ctx.adapter, DatasetAdapter):
        return ctx.adapter.get_splits(), ctx.adapter.intended_recipe
    panel = ctx.get_panel("public_anchor_v1")
    rows = [
        {
            "case_id": c.case_id,
            "parent_id": c.parent_id,
            "family": c.family,
            "renderer": c.renderer,
            "is_edited": c.is_edited,
            "edit_relevance": c.edit_relevance,
            "ladder_level": c.ladder_level,
            "prompt": c.public_prompt,
            "available_actions": list(c.available_actions),
            "value_kind": c.value_kind,
            "gold_op": c.gold_op,
            "gold_payload": c.gold_payload,
            "structural_key": c.structural_key,
            "metadata": dict(c.metadata),
        }
        for c in panel.cases
    ]
    return {"public_anchor": rows}, {"source": panel.panel_id, "expected_unique_parents": panel.total_parents}


def _flat_rows(splits: Mapping[str, Sequence[Mapping[str, Any]]]) -> list[dict[str, Any]]:
    return [dict(r) for rows in splits.values() for r in rows]


def _make_d_result(
    contract: TestContract,
    *,
    status: TestStatus,
    primary_value: float | None,
    score_0_100: float | None = None,
    numerator: int | None = None,
    denominator: int | None = None,
    submetrics: dict[str, Any] | None = None,
    failure_reason: str | None = None,
    hints: Sequence[str] = (),
    is_fixture: bool = False,
) -> TestResult:
    return TestResult(
        test_id=contract.test_id,
        version=contract.version,
        category=contract.category,
        tier=contract.tier,
        status=status,
        primary_metric_name=contract.primary_metric,
        primary_value=primary_value,
        unit=contract.metric_unit,
        direction=contract.direction,
        score_0_100=score_0_100,
        numerator=numerator,
        denominator=denominator,
        panel_denominator=denominator,
        submetrics=dict(submetrics or {}),
        failure_reason=failure_reason,
        diagnostics_hints=tuple(hints),
        is_fixture=is_fixture,
    )


def run_d01(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """D01: Schema, serialization, oracle consistency, solvability & answer validity."""
    splits, _ = _extract_splits(ctx)
    rows = _flat_rows(splits)[: budget.max_examples]
    defects: list[str] = []
    valid = 0
    required = ("case_id", "family", "prompt", "gold_op")
    for i, r in enumerate(rows):
        cid = str(r.get("case_id", f"row-{i}"))
        missing = [k for k in required if k not in r or not str(r[k]).strip()]
        if missing:
            defects.append(f"{cid}:missing_fields:{missing}")
            continue
        op = str(r["gold_op"]).upper()
        payload = str(r.get("gold_payload", ""))
        raw_gold = f"{op}:{payload}" if payload else op
        env = parse_typed_output_envelope(raw_gold)
        if not env["valid"]:
            defects.append(f"{cid}:invalid_gold_envelope:{env['error_code']}")
            continue
        try:
            o_op, o_pay = solve_public_case({"prompt": r["prompt"], "family": r["family"]})
            if (o_op, o_pay) != (op, payload):
                defects.append(f"{cid}:oracle_mismatch:({o_op},{o_pay})!=({op},{payload})")
                continue
        except ValueError:
            pass  # External custom family without built-in oracle
        valid += 1
    n = len(rows)
    passed = len(defects) == 0 and n > 0
    return _make_d_result(
        contract,
        status=TestStatus.PASS if passed else TestStatus.FAIL,
        primary_value=valid / max(1, n),
        score_0_100=100.0 * valid / max(1, n),
        numerator=valid,
        denominator=n,
        submetrics={"defect_sample": defects[:10], "defect_count": len(defects)},
        failure_reason="; ".join(defects[:4]) if defects else None,
        hints=("data_schema_or_oracle_defect",) if defects else (),
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_d02(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """D02: Exact, structural (Palantiri canonical hash) & cross-split leakage duplicates + near-dup check."""
    splits, _ = _extract_splits(ctx)
    exact_seen: dict[str, str] = {}
    within_split_dups: list[str] = []
    for sname, rows in splits.items():
        for i, r in enumerate(rows):
            cid = str(r.get("case_id", f"{sname}-{i}"))
            prompt = str(r.get("prompt", ""))
            if prompt in exact_seen:
                within_split_dups.append(f"{cid}=={exact_seen[prompt]}")
            else:
                exact_seen[prompt] = cid

    # Cross-split overlap via Palantiri verify_split_disjointness
    cross_split_report: dict[str, Any] = {"disjoint": True, "overlap_count": 0}
    if len(splits) >= 2:
        def _struct_hash(rec: Mapping[str, Any]) -> str:
            key = rec.get("structural_key") or f"{rec.get('family')}|{rec.get('gold_op')}|{rec.get('gold_payload')}|{rec.get('prompt')}"
            return canonical_structural_hash({"structural_key": str(key)})

        cross_split_report = verify_split_disjointness(
            splits,
            structural_hash_fn=_struct_hash,
            check_structural_isomorphism=True,
            check_prompt_exact=True,
            fail_closed=False,
        )

    # Near-duplicate token Jaccard within same family & edit flag (verified false-positive policy:
    # ignore intentional 2-renderer views of the SAME parent_id).
    near_dups: list[str] = []
    rows_all = _flat_rows(splits)[:300]
    toks = [set(str(r.get("prompt", "")).lower().split()) for r in rows_all]
    for i in range(len(rows_all)):
        for j in range(i + 1, len(rows_all)):
            if rows_all[i].get("parent_id") and rows_all[i].get("parent_id") == rows_all[j].get("parent_id"):
                continue  # Intentional 4-view siblings of same parent
            if rows_all[i].get("family") != rows_all[j].get("family"):
                continue
            a, b = toks[i], toks[j]
            if not a or not b:
                continue
            jacc = len(a & b) / len(a | b)
            if jacc >= 0.96 and rows_all[i].get("gold_payload") == rows_all[j].get("gold_payload"):
                near_dups.append(f"{rows_all[i].get('case_id')}~{rows_all[j].get('case_id')}:{jacc:.2f}")

    cross_ok = bool(cross_split_report.get("disjoint", True))
    passed = len(within_split_dups) == 0 and cross_ok
    total_dups = len(within_split_dups) + (0 if cross_ok else int(cross_split_report.get("overlap_count", 1)))
    return _make_d_result(
        contract,
        status=TestStatus.PASS if passed else TestStatus.FAIL,
        primary_value=float(total_dups),
        score_0_100=100.0 if passed else 0.0,
        numerator=max(0, len(_flat_rows(splits)) - total_dups),
        denominator=max(1, len(_flat_rows(splits))),
        submetrics={
            "exact_duplicates": within_split_dups[:10],
            "cross_split_report": cross_split_report,
            "near_duplicate_candidates": near_dups[:10],
        },
        failure_reason=f"duplicates={len(within_split_dups)}, cross_split_disjoint={cross_ok}" if not passed else None,
        hints=("dataset_duplicates_or_split_leakage",) if not passed else (),
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_d03(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """D03: Distribution & coverage diagnostics (entropy reported as diagnostic, never generalization proof)."""
    splits, _ = _extract_splits(ctx)
    rows = _flat_rows(splits)
    fam_counts = Counter(str(r.get("family", "unknown")) for r in rows)
    op_counts = Counter(str(r.get("gold_op", "unknown")) for r in rows)
    rend_counts = Counter(str(r.get("renderer", "unknown")) for r in rows)
    ladder_counts = Counter(str(r.get("ladder_level", "unknown")) for r in rows)
    n = max(1, len(rows))
    probs = [c / n for c in fam_counts.values()]
    entropy = -sum(p * math.log2(p) for p in probs if p > 0)
    eff_support = 2.0 ** entropy if fam_counts else 0.0
    lengths = [len(str(r.get("gold_payload", "")).encode("utf-8")) for r in rows]
    avg_len = sum(lengths) / max(1, len(lengths))
    return _make_d_result(
        contract,
        status=TestStatus.OBSERVED,
        primary_value=entropy,
        score_0_100=None,  # Entropy is a diagnostic, never mapped to a 0-100 quality score!
        numerator=len(fam_counts),
        denominator=len(rows),
        submetrics={
            "family_entropy_bits": entropy,
            "effective_family_support": eff_support,
            "num_families": len(fam_counts),
            "family_counts": dict(fam_counts),
            "operation_counts": dict(op_counts),
            "renderer_counts": dict(rend_counts),
            "ladder_counts": dict(ladder_counts),
            "mean_payload_bytes": avg_len,
            "epistemic_note": "Distribution coverage does NOT prove learned model generalization.",
        },
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_d04(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """D04: Realized training exposure vs intended recipe audit."""
    splits, intended = _extract_splits(ctx)
    rows = _flat_rows(splits)
    parents = {str(r.get("parent_id", r.get("case_id", i))) for i, r in enumerate(rows)}
    prompt_hashes = [str(r.get("prompt", "")) for r in rows]
    unique_prompts = len(set(prompt_hashes))
    total_target_bytes = sum(len(str(r.get("gold_payload", "")).encode("utf-8")) for r in rows)
    mean_seq_len = sum(len(str(r.get("prompt", "")).encode("utf-8")) for r in rows) / max(1, len(rows))
    expected_parents = intended.get("expected_unique_parents")
    mismatch = expected_parents is not None and int(expected_parents) != len(parents)
    status = TestStatus.FAIL if mismatch else TestStatus.PASS
    return _make_d_result(
        contract,
        status=status,
        primary_value=float(len(parents)),
        score_0_100=None,
        numerator=len(parents),
        denominator=max(1, len(rows)),
        submetrics={
            "intended_recipe": intended,
            "realized_unique_parents": len(parents),
            "realized_unique_prompts": unique_prompts,
            "total_examples": len(rows),
            "repeat_factor": len(rows) / max(1, unique_prompts),
            "total_target_bytes": total_target_bytes,
            "mean_prompt_bytes": mean_seq_len,
        },
        failure_reason=f"Expected {expected_parents} unique parents, realized {len(parents)}" if mismatch else None,
        hints=("intended_vs_realized_exposure_mismatch",) if mismatch else (),
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_d05(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """D05: Counterfactual validity (relevant edits change gold, irrelevant preserve, rename transforms)."""
    splits, _ = _extract_splits(ctx)
    rows = _flat_rows(splits)
    by_parent: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r.get("parent_id"):
            by_parent[str(r["parent_id"])].append(r)

    if not by_parent:
        return _make_d_result(
            contract,
            status=TestStatus.NOT_APPLICABLE,
            primary_value=None,
            failure_reason="Dataset has no parent_id groupings for counterfactual pair audit",
        )

    violations: list[str] = []
    checked_groups = 0
    for pid, grp in by_parent.items():
        base = [r for r in grp if not r.get("is_edited")]
        edited = [r for r in grp if r.get("is_edited")]
        if not base or not edited:
            continue
        checked_groups += 1
        b0 = base[0]
        e0 = edited[0]
        rel = str(e0.get("edit_relevance", "relevant"))
        b_ans = (b0.get("gold_op"), b0.get("gold_payload"))
        e_ans = (e0.get("gold_op"), e0.get("gold_payload"))
        if rel == "relevant" and b_ans == e_ans:
            violations.append(f"{pid}:relevant_edit_did_not_change_gold")
        elif rel == "irrelevant" and b_ans != e_ans:
            violations.append(f"{pid}:irrelevant_edit_changed_gold")

    passed = len(violations) == 0 and checked_groups > 0
    ok = max(0, checked_groups - len(violations))
    return _make_d_result(
        contract,
        status=TestStatus.PASS if passed else TestStatus.FAIL,
        primary_value=ok / max(1, checked_groups),
        score_0_100=100.0 * ok / max(1, checked_groups),
        numerator=ok,
        denominator=max(1, checked_groups),
        submetrics={"checked_groups": checked_groups, "violations": violations[:10]},
        failure_reason="; ".join(violations[:4]) if violations else None,
        hints=("invalid_counterfactual_pairs",) if violations else (),
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_d06(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """D06: Shortcut susceptibility against 5 independent blind/shortcut baselines."""
    splits, _ = _extract_splits(ctx)
    rows = _flat_rows(splits)[: budget.max_examples]
    if not rows:
        return _make_d_result(contract, status=TestStatus.BLOCKED_MISSING_ARTIFACT, primary_value=None)

    # 1. Global majority class; 2. Family-only modal answer; 3. Format/length-only; 4. LastRowCopy; 5. FamilyShortcutPolicy
    golds = [f"{r.get('gold_op')}:{r.get('gold_payload', '')}" for r in rows]
    global_mode = Counter(golds).most_common(1)[0][0]
    fam_modes: dict[str, str] = {}
    by_fam: dict[str, list[str]] = defaultdict(list)
    for r, g in zip(rows, golds):
        by_fam[str(r.get("family", ""))].append(g)
    for fam, vals in by_fam.items():
        fam_modes[fam] = Counter(vals).most_common(1)[0][0]

    # Format/length bucket mode
    len_modes: dict[int, str] = {}
    by_len: dict[int, list[str]] = defaultdict(list)
    for r, g in zip(rows, golds):
        by_len[len(str(r.get("prompt", ""))) // 32].append(g)
    for k, vals in by_len.items():
        len_modes[k] = Counter(vals).most_common(1)[0][0]

    last_row_pol = LastRowCopyPolicy()
    fam_pol = FamilyShortcutPolicy()
    prompts = [str(r.get("prompt", "")) for r in rows]
    lr_preds = last_row_pol.generate_batch(prompts)
    fp_preds = fam_pol.generate_batch(prompts)

    n = len(rows)
    acc_global = sum(1 for g in golds if g == global_mode) / n
    acc_fam_oracle_modal = sum(1 for r, g in zip(rows, golds) if g == fam_modes[str(r.get("family", ""))]) / n
    acc_len = sum(1 for r, g in zip(rows, golds) if g == len_modes[len(str(r.get("prompt", ""))) // 32]) / n
    acc_last_row = sum(1 for p, g in zip(lr_preds, golds) if p.raw_text == g) / n
    acc_fam_policy = sum(1 for p, g in zip(fp_preds, golds) if p.raw_text == g) / n

    max_shortcut = max(acc_global, acc_fam_oracle_modal, acc_len, acc_last_row, acc_fam_policy)
    ceiling = float(contract.thresholds.get("max_shortcut_accuracy", 0.55))
    passed = max_shortcut <= ceiling
    return _make_d_result(
        contract,
        status=TestStatus.PASS if passed else TestStatus.FAIL,
        primary_value=max_shortcut,
        score_0_100=100.0 * (1.0 - max_shortcut),
        numerator=int(round(max_shortcut * n)),
        denominator=n,
        submetrics={
            "majority_class_acc": acc_global,
            "family_modal_acc": acc_fam_oracle_modal,
            "length_bucket_acc": acc_len,
            "last_row_copy_acc": acc_last_row,
            "family_policy_acc": acc_fam_policy,
            "threshold": ceiling,
        },
        failure_reason=f"Shortcut baseline reached {max_shortcut:.3f} > {ceiling:.3f}" if not passed else None,
        hints=("shortcut_susceptible_dataset",) if not passed else (),
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_d07(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """D07: Novel rule identifiability over candidate hypothesis space (separates ambiguous demos)."""
    splits, _ = _extract_splits(ctx)
    rows = _flat_rows(splits)
    ind_rows = [
        r for r in rows if str(r.get("family", "")) in ("C01_NOVEL_OP_INDUCTION", "CH01_MODULAR_OP_IDENT")
    ]
    if not ind_rows:
        return _make_d_result(
            contract,
            status=TestStatus.NOT_APPLICABLE,
            primary_value=None,
            failure_reason="No novel operator induction rows in dataset",
        )
    import re

    identifiable = 0
    ambiguous: list[str] = []
    for r in ind_rows:
        demos = [
            (int(m.group(1)), int(m.group(2)), int(m.group(3)))
            for m in re.finditer(r"\((\d+),(\d+)\)->(\d+)", str(r.get("prompt", "")))
        ]
        compat = enumerate_compatible_f17_ops(demos)
        if len(compat) == 1:
            identifiable += 1
        else:
            ambiguous.append(f"{r.get('case_id')}:compat={len(compat)}")
    # Check optional exact integer/rational incidence matrices (HEXCORE CE-17/CE-24)
    intended = getattr(ctx.adapter, "intended_recipe", None) or ctx.adapter.manifest.metadata.get("intended_recipe") or {}
    mat_rows = intended.get("operator_incidence")
    mat_rank = None
    mat_ok = True
    if isinstance(mat_rows, Sequence) and mat_rows and isinstance(mat_rows[0], (list, tuple)):
        from fractions import Fraction

        grid = [[Fraction(x) for x in row] for row in mat_rows]
        rank = 0
        ncols = len(grid[0])
        piv = 0
        for col in range(ncols):
            if piv >= len(grid):
                break
            sel = next((r for r in range(piv, len(grid)) if grid[r][col] != 0), None)
            if sel is None:
                continue
            grid[piv], grid[sel] = grid[sel], grid[piv]
            val = grid[piv][col]
            grid[piv] = [v / val for v in grid[piv]]
            for r in range(len(grid)):
                if r != piv and grid[r][col] != 0:
                    fac = grid[r][col]
                    grid[r] = [grid[r][c] - fac * grid[piv][c] for c in range(ncols)]
            piv += 1
            rank += 1
        mat_rank = rank
        min_req = int(intended.get("min_hankel_rank", min(len(grid), ncols)))
        mat_ok = rank >= min_req
    rate = identifiable / len(ind_rows)
    passed = (rate >= float(contract.thresholds.get("min_identifiable_rate", 1.0))) and mat_ok
    if not mat_ok:
        ambiguous.append(f"matrix_rank_deficient:{mat_rank}")
    return _make_d_result(
        contract,
        status=TestStatus.PASS if passed else TestStatus.FAIL,
        primary_value=rate if mat_ok else 0.0,
        score_0_100=100.0 * rate if mat_ok else 0.0,
        numerator=identifiable,
        denominator=len(ind_rows),
        submetrics={"ambiguous_cases": ambiguous[:10], "total_induction_rows": len(ind_rows), "hankel_rank_q": mat_rank},
        failure_reason=f"{len(ambiguous)} ambiguous induction demos / rank issue" if not passed else None,
        hints=("ambiguous_induction_demonstrations",) if not passed else (),
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_d08(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """D08: Curriculum integrity (ladder progression, primitive & held-out coverage)."""
    splits, intended = _extract_splits(ctx)
    rows = _flat_rows(splits)
    ladders = Counter(str(r.get("ladder_level", "unknown")) for r in rows)
    families = {str(r.get("family", "")) for r in rows}
    required_ladders = {"L2", "L3"}
    missing_ladders = sorted(required_ladders - set(ladders))
    matched = True
    if "expected_families" in intended:
        missing_fams = set(intended["expected_families"]) - families
        matched = len(missing_fams) == 0
    else:
        missing_fams = set()
    passed = (len(rows) > 0) and (len(missing_ladders) == 0) and matched
    return _make_d_result(
        contract,
        status=TestStatus.PASS if passed else TestStatus.FAIL,
        primary_value=1.0 if passed else 0.0,
        score_0_100=100.0 if passed else 0.0,
        numerator=len(ladders),
        denominator=max(1, len(required_ladders)),
        submetrics={
            "ladder_counts": dict(ladders),
            "missing_ladders": missing_ladders,
            "missing_intended_families": sorted(missing_fams),
            "family_count": len(families),
        },
        failure_reason=f"missing_ladders={missing_ladders}" if not passed else None,
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_d09(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """D09: Data efficiency and cost (generation throughput, storage bytes per unique structural world)."""
    t0 = time.perf_counter()
    probe_panel = build_panel("public_anchor_v1", parents_per_family=1)
    gen_ms = max(1e-3, (time.perf_counter() - t0) * 1000.0)
    throughput = len(probe_panel.cases) / (gen_ms / 1000.0)
    splits, _ = _extract_splits(ctx)
    rows = _flat_rows(splits)
    total_bytes = sum(len(str(r.get("prompt", "")).encode("utf-8")) + len(str(r.get("gold_payload", "")).encode("utf-8")) for r in rows)
    unique_parents = max(1, len({str(r.get("parent_id", r.get("case_id", i))) for i, r in enumerate(rows)}))
    bytes_per_parent = total_bytes / unique_parents
    return _make_d_result(
        contract,
        status=TestStatus.OBSERVED,
        primary_value=bytes_per_parent,
        score_0_100=None,
        numerator=total_bytes,
        denominator=unique_parents,
        submetrics={
            "anchor_generation_ms": gen_ms,
            "generation_items_per_sec": throughput,
            "total_bytes": total_bytes,
            "unique_parents": unique_parents,
            "bytes_per_unique_parent": bytes_per_parent,
        },
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def _canonical_key(row: Mapping[str, Any]) -> str:
    if row.get("canonical_key"):
        return str(row["canonical_key"])
    if row.get("structural_key"):
        return str(row["structural_key"])
    text = str(row.get("prompt") or row.get("public_prompt") or "").strip()
    text = text.replace("Output trajectory then ANSWER:value.", "Output ANSWER:value.")
    text = text.replace("Output trajectory then ANSWER:", "Output ANSWER:")
    return " ".join(text.split())


def run_d10(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """D10: Audit ACTUAL sampled training exposure stream vs held-out evaluation splits (X8 leakage fix)."""
    splits, _ = _extract_splits(ctx)
    stream = ctx.adapter.get_training_stream()
    if stream is None:
        if "training_stream" in splits:
            stream = splits["training_stream"]
        elif "train" in splits:
            stream = splits["train"]
    eval_split_names = [s for s in splits if s.lower() in ("dev", "val", "confirm", "confirmation", "transfer", "test", "eval")]
    if stream is None or not eval_split_names:
        return _make_d_result(
            contract,
            status=TestStatus.NOT_APPLICABLE,
            primary_value=None,
            failure_reason="Requires both training_stream/train and held-out evaluation splits",
            is_fixture=ctx.adapter.manifest.is_fixture,
        )

    eval_by_prompt: dict[str, str] = {}
    eval_by_key: dict[str, str] = {}
    for sname in eval_split_names:
        for row in splits[sname]:
            pr = str(row.get("prompt") or row.get("public_prompt") or "").strip()
            ck = _canonical_key(row).strip()
            if pr:
                eval_by_prompt[pr] = sname
            if ck:
                eval_by_key[ck] = sname

    train_prompts: list[str] = []
    train_keys: list[str] = []
    leaks: list[dict[str, Any]] = []
    for idx, trow in enumerate(stream):
        pr = str(trow.get("prompt") or trow.get("public_prompt") or "").strip()
        ck = _canonical_key(trow).strip()
        train_prompts.append(pr)
        train_keys.append(ck)
        if pr in eval_by_prompt:
            leaks.append({"index": idx, "kind": "exact_prompt", "eval_split": eval_by_prompt[pr]})
        elif ck and ck in eval_by_key:
            leaks.append({"index": idx, "kind": "canonical_key", "eval_split": eval_by_key[ck], "key": ck})

    n_pres = len(train_prompts)
    n_unique = len(set(train_prompts))
    dup_rate = (n_pres - n_unique) / max(1, n_pres)
    overlap_count = len(leaks)
    overlap_rate = overlap_count / max(1, n_pres)
    passed = overlap_count == 0 and n_pres > 0
    return _make_d_result(
        contract,
        status=TestStatus.PASS if passed else TestStatus.FAIL,
        primary_value=float(overlap_count),
        score_0_100=100.0 if passed else 0.0,
        numerator=max(0, n_pres - overlap_count),
        denominator=max(1, n_pres),
        submetrics={
            "total_presentations": n_pres,
            "unique_examples": n_unique,
            "duplicate_exposure_rate": dup_rate,
            "eval_splits_checked": eval_split_names,
            "overlap_count": overlap_count,
            "overlap_rate": overlap_rate,
            "leak_samples": leaks[:10],
        },
        failure_reason=f"{overlap_count}/{n_pres} training presentations overlap held-out splits ({eval_split_names})" if not passed else None,
        hints=("training_stream_leakage_despite_declared_splits",) if not passed else (),
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_d11(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """D11 (HX12): Coprime-depth Bezout-Transpose identifiability (Thm 49b) & CE-52 semigroup absorption."""
    import math

    intended = getattr(ctx.adapter, "intended_recipe", None) or ctx.adapter.manifest.metadata.get("intended_recipe") or {}
    meta = dict(ctx.adapter.manifest.metadata)
    transitions = intended.get("operator_transitions") or meta.get("operator_transitions")
    depths = intended.get("coprime_depths") or meta.get("coprime_depths")

    if transitions is None and depths is None:
        return _make_d_result(
            contract,
            status=TestStatus.NOT_APPLICABLE,
            primary_value=None,
            failure_reason="No operator_transitions or coprime_depths declared for Thm 49b/CE-52 audit",
            is_fixture=ctx.adapter.manifest.is_fixture,
        )

    non_bijective: list[str] = []
    if isinstance(transitions, Mapping):
        for op_name, table in transitions.items():
            if isinstance(table, Sequence) and not isinstance(table, (str, bytes)):
                dom_n = len(table)
                img_n = len(set(table))
                if dom_n > 0 and img_n < dom_n:
                    non_bijective.append(f"{op_name}:im={img_n}<dom={dom_n}")

    non_coprime: list[tuple[int, int]] = []
    if isinstance(depths, Sequence) and not isinstance(depths, (str, bytes)):
        d_ints = [int(x) for x in depths]
        for i in range(len(d_ints)):
            for j in range(i + 1, len(d_ints)):
                if math.gcd(d_ints[i], d_ints[j]) != 1:
                    non_coprime.append((d_ints[i], d_ints[j]))

    passed = (len(non_bijective) == 0) and (len(non_coprime) == 0)
    return _make_d_result(
        contract,
        status=TestStatus.PASS if passed else TestStatus.FAIL,
        primary_value=1.0 if passed else 0.0,
        score_0_100=100.0 if passed else 0.0,
        numerator=int(passed),
        denominator=1,
        submetrics={
            "non_bijective_operators": non_bijective,
            "non_coprime_depth_pairs": [list(p) for p in non_coprime],
            "semigroup_collapse_detected": len(non_bijective) > 0,
        },
        failure_reason=(
            f"CE-52/Thm49b failure: non_bijective={non_bijective}, non_coprime={non_coprime}"
            if not passed
            else None
        ),
        hints=(("ce52_semigroup_absorption",) if non_bijective else ())
        + (("non_coprime_depths",) if non_coprime else ()),
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_d12(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """D12 (HX17 / Thm 55 / CE-58): Group-catalyzed semigroup recovery & purely-singular alphabet barrier."""
    intended = getattr(ctx.adapter, "intended_recipe", None) or ctx.adapter.manifest.metadata.get("intended_recipe") or {}
    meta = dict(ctx.adapter.manifest.metadata)
    transitions = intended.get("semigroup_alphabet") or meta.get("semigroup_alphabet") or intended.get("operator_transitions") or meta.get("operator_transitions")
    if not isinstance(transitions, Mapping) or not transitions:
        return _make_d_result(
            contract,
            status=TestStatus.NOT_APPLICABLE,
            primary_value=None,
            failure_reason="No semigroup_alphabet or operator_transitions declared for Thm 55 / CE-58 audit",
            is_fixture=ctx.adapter.manifest.is_fixture,
        )

    invertible_ops: list[str] = []
    singular_ops: list[str] = []
    for op_name, table in transitions.items():
        if isinstance(table, Sequence) and not isinstance(table, (str, bytes)) and len(table) > 0:
            if len(set(table)) == len(table):
                invertible_ops.append(str(op_name))
            else:
                singular_ops.append(str(op_name))

    if not invertible_ops and not singular_ops:
        return _make_d_result(
            contract,
            status=TestStatus.NOT_APPLICABLE,
            primary_value=None,
            failure_reason="Operator transitions contain no finite transition tables",
            is_fixture=ctx.adapter.manifest.is_fixture,
        )

    purely_singular = bool(singular_ops) and (len(invertible_ops) == 0)
    has_catalyst = len(invertible_ops) > 0
    # Fails when singular operators exist without any invertible catalyst (CE-58 impossibility barrier)
    passed = not purely_singular
    return _make_d_result(
        contract,
        status=TestStatus.PASS if passed else TestStatus.FAIL,
        primary_value=1.0 if passed else 0.0,
        score_0_100=100.0 if passed else 0.0,
        numerator=int(passed),
        denominator=1,
        submetrics={
            "invertible_catalysts": invertible_ops,
            "singular_generators": singular_ops,
            "has_invertible_catalyst": has_catalyst,
            "purely_singular_barrier_detected": purely_singular,
        },
        failure_reason=(
            f"CE-58 purely-singular semigroup barrier: singular={singular_ops} with 0 invertible catalysts"
            if purely_singular
            else None
        ),
        hints=("ce58_purely_singular_barrier",) if purely_singular else (),
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def build_data_contracts() -> list[TestContract]:
    """Return all 10 immutable Data tester contracts (D01 - D10)."""
    subs = ("data", "recipe", "fixture")
    return [
        TestContract(
            test_id="D01",
            version="1.0.0",
            name="Dataset Schema & Oracle Solvability",
            category="data",
            tier=TestTier.T0,
            scientific_claim="Every dataset example satisfies typed schema and public-oracle validity.",
            applicable_subjects=subs,
            required_capabilities=(),
            primary_metric="schema_oracle_valid_rate",
            metric_unit="rate",
            direction="invariant",
            score_mapping_bounds=(0.0, 1.0),
            thresholds={"min_rate": 1.0},
            dependencies=("I02",),
            estimated_cost_ms=25,
            profiles=("smoke", "canary", "quick", "standard", "deep", "research"),
            description="Validates required fields, typed gold envelope, and public-only oracle consistency.",
            runner_fn=run_d01,
            known_controls=("malformed_dataset_fixture",),
        ),
        TestContract(
            test_id="D02",
            version="1.0.0",
            name="Duplicates & Cross-Split Leakage",
            category="data",
            tier=TestTier.T0,
            scientific_claim="Splits are disjoint under exact prompt and canonical structural hashing.",
            applicable_subjects=subs,
            required_capabilities=(),
            primary_metric="duplicate_and_overlap_count",
            metric_unit="count",
            direction="lower_is_better",
            score_mapping_bounds=None,
            thresholds={"max_duplicates": 0},
            dependencies=("D01",),
            estimated_cost_ms=35,
            profiles=("smoke", "canary", "quick", "standard", "deep", "research"),
            description="Checks exact, structural (Palantiri verify_split_disjointness), and near-duplicate overlaps.",
            runner_fn=run_d02,
            known_controls=("duplicated_leaked_dataset_fixture",),
        ),
        TestContract(
            test_id="D03",
            version="1.0.0",
            name="Distribution & Coverage Diagnostics",
            category="data",
            tier=TestTier.T0,
            scientific_claim="Reports family/operation/renderer support and entropy as non-causal diagnostics.",
            applicable_subjects=subs,
            required_capabilities=(),
            primary_metric="family_entropy_bits",
            metric_unit="bits",
            direction="diagnostic",
            score_mapping_bounds=None,
            thresholds={},
            dependencies=("D01",),
            estimated_cost_ms=15,
            profiles=("quick", "standard", "deep", "research"),
            description="Computes family, operation, renderer, ladder, and length distributions.",
            runner_fn=run_d03,
        ),
        TestContract(
            test_id="D04",
            version="1.0.0",
            name="Realized Exposure vs Intended Recipe",
            category="data",
            tier=TestTier.T0,
            scientific_claim="Realized unique worlds, repeats, and byte exposure match the intended recipe.",
            applicable_subjects=subs,
            required_capabilities=(),
            primary_metric="realized_unique_parents",
            metric_unit="count",
            direction="diagnostic",
            score_mapping_bounds=None,
            thresholds={},
            dependencies=("D01",),
            estimated_cost_ms=15,
            profiles=("standard", "deep", "research"),
            description="Audits unique semantic parents, repeat factor, target bytes, and intended parity.",
            runner_fn=run_d04,
        ),
        TestContract(
            test_id="D05",
            version="1.0.0",
            name="Counterfactual Pair Validity",
            category="data",
            tier=TestTier.T0,
            scientific_claim="Relevant edits alter gold targets while irrelevant edits preserve them.",
            applicable_subjects=subs,
            required_capabilities=(),
            primary_metric="counterfactual_pair_valid_rate",
            metric_unit="rate",
            direction="invariant",
            score_mapping_bounds=(0.0, 1.0),
            thresholds={"min_rate": 1.0},
            dependencies=("D01",),
            estimated_cost_ms=20,
            profiles=("quick", "standard", "deep", "research"),
            description="Audits every base/edit parent group for valid relevant/irrelevant behavior.",
            runner_fn=run_d05,
            known_controls=("broken_counterfactual_dataset_fixture",),
        ),
        TestContract(
            test_id="D06",
            version="1.0.0",
            name="Shortcut Susceptibility Audit",
            category="data",
            tier=TestTier.T1,
            scientific_claim="Blind majority, family-only, length, and last-row copy baselines fail to solve the data.",
            applicable_subjects=subs,
            required_capabilities=(),
            primary_metric="max_shortcut_accuracy",
            metric_unit="rate",
            direction="lower_is_better",
            score_mapping_bounds=(0.0, 1.0),
            thresholds={"max_shortcut_accuracy": 0.55},
            dependencies=("D01",),
            estimated_cost_ms=40,
            profiles=("quick", "standard", "deep", "research"),
            description="Evaluates 5 blind/shortcut baselines to enforce evidence necessity.",
            runner_fn=run_d06,
            known_controls=("shortcut_only_dataset_fixture",),
        ),
        TestContract(
            test_id="D07",
            version="1.0.0",
            name="Novel Rule Identifiability",
            category="data",
            tier=TestTier.T1,
            scientific_claim="In-context induction demonstrations uniquely identify a single hypothesis in bank.",
            applicable_subjects=subs,
            required_capabilities=(),
            primary_metric="unique_identifiability_rate",
            metric_unit="rate",
            direction="higher_is_better",
            score_mapping_bounds=(0.0, 1.0),
            thresholds={"min_identifiable_rate": 1.0},
            dependencies=("D01",),
            estimated_cost_ms=25,
            profiles=("standard", "deep", "research"),
            description="Enumerates compatible F17 operators per demonstration set and flags ambiguity.",
            runner_fn=run_d07,
            known_controls=("ambiguous_demos_fixture",),
        ),
        TestContract(
            test_id="D08",
            version="1.0.0",
            name="Curriculum Integrity",
            category="data",
            tier=TestTier.T0,
            scientific_claim="Curriculum covers required complexity ladders and intended primitives.",
            applicable_subjects=subs,
            required_capabilities=(),
            primary_metric="curriculum_integrity_pass",
            metric_unit="rate",
            direction="invariant",
            score_mapping_bounds=(0.0, 1.0),
            thresholds={"min_rate": 1.0},
            dependencies=("D01",),
            estimated_cost_ms=15,
            profiles=("standard", "deep", "research"),
            description="Verifies ladder progression (L2/L3+) and intended family coverage.",
            runner_fn=run_d08,
        ),
        TestContract(
            test_id="D09",
            version="1.0.0",
            name="Data Efficiency & Generation Cost",
            category="data",
            tier=TestTier.T1,
            scientific_claim="Measures generation throughput and structural coverage cost in bytes per unique parent.",
            applicable_subjects=subs,
            required_capabilities=(),
            primary_metric="bytes_per_unique_parent",
            metric_unit="bytes",
            direction="diagnostic",
            score_mapping_bounds=None,
            thresholds={},
            dependencies=("D01",),
            estimated_cost_ms=30,
            profiles=("deep", "research"),
            description="Benchmarks anchor generation throughput and bytes per unique semantic parent.",
            runner_fn=run_d09,
        ),
        TestContract(
            test_id="D10",
            version="2.0.0",
            name="Actual Training-Stream Leakage Audit",
            category="data",
            tier=TestTier.T0,
            scientific_claim="Actual sampled training stream has zero prompt/structural overlap with held-out splits.",
            applicable_subjects=subs,
            required_capabilities=(),
            primary_metric="training_stream_leak_count",
            metric_unit="count",
            direction="lower_is_better",
            score_mapping_bounds=None,
            thresholds={"max_leaks": 0},
            dependencies=("D01",),
            estimated_cost_ms=25,
            profiles=("smoke", "canary", "quick", "standard", "deep", "research"),
            description="Audits actual training presentations (not merely catalogs) against dev/confirm/transfer splits.",
            runner_fn=run_d10,
            known_controls=("leaked_training_stream_fixture",),
        ),
        TestContract(
            test_id="D11",
            version="2.0.0",
            name="Coprime-Depth & Semigroup Bijectivity (Thm 49b / CE-52)",
            category="data",
            tier=TestTier.T1,
            scientific_claim="Operator banks remain bijective (non-absorbing) across pairwise coprime depth schedules.",
            applicable_subjects=subs,
            required_capabilities=(),
            primary_metric="bijective_coprime_pass",
            metric_unit="rate",
            direction="invariant",
            score_mapping_bounds=(0.0, 1.0),
            thresholds={"min_rate": 1.0},
            dependencies=("D01",),
            estimated_cost_ms=20,
            profiles=("standard", "deep", "research"),
            description="Separates genuine bijective Mod-13 factorization from semigroup rank collapse (HX12).",
            runner_fn=run_d11,
            known_controls=("semigroup_collapse_dataset_fixture",),
        ),
        TestContract(
            test_id="D12",
            version="3.0.0",
            name="Group-Catalyzed Semigroup & CE-58 Barrier (Thm 55 / HX17)",
            category="data",
            tier=TestTier.T1,
            scientific_claim="Zero-label L>=2 semigroup recovery requires an invertible catalyst; purely singular alphabets hit CE-58.",
            applicable_subjects=subs,
            required_capabilities=(),
            primary_metric="group_catalyst_identifiable",
            metric_unit="rate",
            direction="invariant",
            score_mapping_bounds=(0.0, 1.0),
            thresholds={"min_rate": 1.0},
            dependencies=("D01",),
            estimated_cost_ms=20,
            profiles=("standard", "deep", "research"),
            description="Detects purely-singular generator alphabets lacking an invertible catalyst for Bezout recovery (HX17 / D22a).",
            runner_fn=run_d12,
            known_controls=("purely_singular_semigroup_fixture",),
        ),
    ]
