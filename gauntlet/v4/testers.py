"""Curated 32-tester registry across Stage 0 (preflight), Stage 1 (live GPU), and Stage 2 (campaign)."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import torch

from anra_v5.planthir.design import bootstrap_paired_families
from anra_v5.planthir.resources import measure_process_memory_bytes
from gauntlet.contracts import canonical_sha256
from gauntlet.scoring.stats import exact_mcnemar_test, holm_bonferroni_adjust, wilson_ci
from gauntlet.v4.io_contract import (
    NATIVE_KV_RENDERER,
    UNSEEN_PROSE_RENDERER,
    AdapterContractError,
    IOContractKind,
    PromptRenderer,
    StatisticalComputationError,
    StructuredTaskCase,
    VerdictStatus,
    run_io_handshake,
    strict_parse_and_score,
)
from gauntlet.v4.tasks import (
    build_active_acquisition_tasks,
    build_belief_revision_tasks,
    build_compositional_tasks,
    build_fewshot_tasks,
    build_four_view_counterfactual_tasks,
    build_memory_revision_tasks,
    build_relational_tasks,
    build_unseen_rule_induction_tasks,
    solve_structured_case_oracle,
)


@dataclass(frozen=True, slots=True)
class TesterSpec:
    """Metadata defining one curated GAUNTLET v4 tester."""

    test_id: str
    name: str
    stage: int  # 0 | 1 | 2
    category: str
    applicable_contracts: tuple[IOContractKind, ...] | None
    description: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["applicable_contracts"] = (
            [c.value for c in self.applicable_contracts] if self.applicable_contracts is not None else None
        )
        return d


@dataclass(frozen=True, slots=True)
class TesterVerdict:
    """Strict 4-state verdict returned for every tester in a GAUNTLET v4 run."""

    test_id: str
    name: str
    stage: int
    category: str
    status: VerdictStatus
    metric_name: str
    value: float | None = None
    ci95: tuple[float, float] | None = None
    n: int = 0
    elapsed_ms: float = 0.0
    reason: str | None = None
    root_cause: dict[str, Any] | None = None
    submetrics: dict[str, Any] = field(default_factory=dict)
    g_corr_hint: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value
        d["ci95"] = list(self.ci95) if self.ci95 is not None else None
        return d


# ---------------------------------------------------------------------------
# Helper utilities shared across testers (no duplication)
# ---------------------------------------------------------------------------


def _eval_cases_scored(
    ctx: Any,
    panel_key: str,
    cases: Sequence[StructuredTaskCase],
    *,
    renderer: PromptRenderer | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """Run batched prediction through shared LiveEvalContext and strictly parse every case."""
    rend = renderer or ctx.native_renderer
    t0 = time.perf_counter()
    raw_outs = ctx.predict_cached(panel_key, cases, rend)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    rows: list[dict[str, Any]] = []
    for case, raw in zip(cases, raw_outs):
        parsed = strict_parse_and_score(raw, case, contract=ctx.adapter.io_contract)
        rows.append({"case": case, "raw": raw, **parsed})
    return rows, elapsed_ms


def _wilson_tuple(successes: int, total: int) -> tuple[float, float] | None:
    if total <= 0:
        return None
    w = wilson_ci(successes, total)
    if w["ci_low"] is None or w["ci_high"] is None:
        return None
    return (round(float(w["ci_low"]), 4), round(float(w["ci_high"]), 4))


def _na(spec: TesterSpec, reason: str, *, metric_name: str = "score") -> TesterVerdict:
    return TesterVerdict(
        test_id=spec.test_id,
        name=spec.name,
        stage=spec.stage,
        category=spec.category,
        status=VerdictStatus.NOT_APPLICABLE,
        metric_name=metric_name,
        reason=reason,
    )


def _pass(
    spec: TesterSpec,
    metric_name: str,
    value: float,
    *,
    n: int,
    ci95: tuple[float, float] | None = None,
    submetrics: Mapping[str, Any] | None = None,
    reason: str | None = None,
) -> TesterVerdict:
    return TesterVerdict(
        test_id=spec.test_id,
        name=spec.name,
        stage=spec.stage,
        category=spec.category,
        status=VerdictStatus.PASS,
        metric_name=metric_name,
        value=round(float(value), 6),
        ci95=ci95,
        n=int(n),
        reason=reason,
        submetrics=dict(submetrics or {}),
    )


def _fail(
    spec: TesterSpec,
    metric_name: str,
    value: float | None,
    *,
    n: int,
    code: str,
    subsystem: str,
    detail: str,
    next_action: str,
    g_corr_hint: str,
    ci95: tuple[float, float] | None = None,
    submetrics: Mapping[str, Any] | None = None,
) -> TesterVerdict:
    return TesterVerdict(
        test_id=spec.test_id,
        name=spec.name,
        stage=spec.stage,
        category=spec.category,
        status=VerdictStatus.FAIL,
        metric_name=metric_name,
        value=round(float(value), 6) if value is not None else None,
        ci95=ci95,
        n=int(n),
        reason=detail,
        root_cause={
            "code": code,
            "subsystem": subsystem,
            "detail": detail,
            "next_action": next_action,
        },
        submetrics=dict(submetrics or {}),
        g_corr_hint=g_corr_hint,
    )


# ---------------------------------------------------------------------------
# Stage 0 Testers: Pre-train Handshake, Data (D01-D04), Algorithm (L01-L03), Arch (A01-A02)
# ---------------------------------------------------------------------------


def _run_h01(spec: TesterSpec, ctx: Any) -> TesterVerdict:
    if ctx.adapter is None:
        return _na(spec, "No adapter supplied.", metric_name="handshake_pass")
    try:
        res = run_io_handshake(ctx.adapter)
    except AdapterContractError as exc:
        if exc.code in ("NON_DETERMINISTIC_INFERENCE", "WEIGHT_MUTATION_DURING_EVAL"):
            return _fail(
                spec, "handshake_pass", 0.0, n=3,
                code=exc.code, subsystem="handshake_stability",
                detail=exc.detail,
                next_action="Ensure deterministic eval mode without weight/buffer mutation.",
                g_corr_hint=f"FIX_{exc.code}",
            )
        raise
    return _pass(spec, "handshake_pass", 1.0, n=3, submetrics=res, reason="All 3 CUDA/IO handshake probes passed.")


def _run_d01(spec: TesterSpec, ctx: Any) -> TesterVerdict:
    ds = ctx.dataset
    if ds is None:
        return _na(spec, "No dataset provided for Stage 0 data audit.", metric_name="oracle_solvability_rate")
    if not isinstance(ds, Mapping):
        raise AdapterContractError("INVALID_DATASET_TYPE", f"Expected dataset Mapping, got {type(ds).__name__}", probe_name="D01")
    rows = ds.get("rows") or ds.get("cases") or ds.get("eval") or []
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        raise AdapterContractError("INVALID_DATASET_ROWS", "Dataset rows must be a sequence", probe_name="D01")
    if not rows:
        return _na(spec, "Dataset contains zero rows.", metric_name="oracle_solvability_rate")
    valid = 0
    bad_ids: list[str] = []
    for i, row in enumerate(rows):
        if isinstance(row, StructuredTaskCase):
            oracle = solve_structured_case_oracle(row)
            ok = oracle == str(row.gold)
            cid = row.case_id
        elif isinstance(row, Mapping):
            if "gold" not in row or "prompt" not in row and "facts" not in row:
                raise AdapterContractError("MALFORMED_DATA_ROW", f"Row {i} missing gold or facts/prompt", probe_name="D01")
            if row.get("oracle_expected") is not None:
                ok = str(row["oracle_expected"]) == str(row["gold"])
            else:
                ok = bool(str(row["gold"]).strip())
            cid = str(row.get("case_id", f"row_{i}"))
        else:
            raise AdapterContractError("MALFORMED_DATA_ROW", f"Unsupported row type {type(row).__name__}", probe_name="D01")
        if ok:
            valid += 1
        else:
            bad_ids.append(cid)
    rate = valid / len(rows)
    ci = _wilson_tuple(valid, len(rows))
    if bad_ids:
        return _fail(
            spec, "oracle_solvability_rate", rate, n=len(rows), ci95=ci,
            code="ORACLE_LABEL_CORRUPTION", subsystem="data_generator",
            detail=f"{len(bad_ids)}/{len(rows)} rows failed oracle/label verification: {bad_ids[:5]}",
            next_action="Fix dataset label generator or gold parity before training.",
            g_corr_hint="HALT_TRAINING_FIX_DATA_ORACLE",
            submetrics={"bad_case_ids": bad_ids[:10]},
        )
    return _pass(spec, "oracle_solvability_rate", rate, n=len(rows), ci95=ci)


def _row_fingerprint(row: Any) -> tuple[str, str]:
    if isinstance(row, StructuredTaskCase):
        return canonical_sha256({"family": row.family, "facts": dict(row.facts), "query": row.query}), str(row.parent_id)
    if isinstance(row, Mapping):
        body = row.get("facts") if "facts" in row else row.get("prompt")
        return canonical_sha256(body), str(row.get("parent_id", canonical_sha256(body)[:12]))
    raise AdapterContractError("MALFORMED_DATA_ROW", f"Unsupported row type {type(row).__name__}", probe_name="D02")


def _run_d02(spec: TesterSpec, ctx: Any) -> TesterVerdict:
    ds = ctx.dataset
    if ds is None or not isinstance(ds, Mapping) or ("train" not in ds and "eval" not in ds):
        if ds is not None and not isinstance(ds, Mapping):
            raise AdapterContractError("INVALID_DATASET_TYPE", "Dataset must be a Mapping", probe_name="D02")
        return _na(spec, "Requires dataset with 'train' and 'eval' splits.", metric_name="split_disjoint_rate")
    train_rows = ds.get("train", [])
    eval_rows = ds.get("eval", [])
    if not isinstance(train_rows, Sequence) or not isinstance(eval_rows, Sequence):
        raise AdapterContractError("INVALID_SPLIT_SEQUENCE", "train/eval splits must be sequences", probe_name="D02")
    if not train_rows or not eval_rows:
        return _na(spec, "Empty train or eval split.", metric_name="split_disjoint_rate")
    tr_fps = [_row_fingerprint(r) for r in train_rows]
    ev_fps = [_row_fingerprint(r) for r in eval_rows]
    tr_bodies = {b for b, _ in tr_fps}
    tr_parents = {p for _, p in tr_fps}
    leaked = sum(1 for b, p in ev_fps if b in tr_bodies or p in tr_parents)
    dup_rate = 1.0 - (len(tr_bodies) / max(1, len(tr_fps)))
    clean_rate = 1.0 - (leaked / len(eval_rows))
    ci = _wilson_tuple(len(eval_rows) - leaked, len(eval_rows))
    if leaked > 0 or dup_rate > 0.25:
        return _fail(
            spec, "split_disjoint_rate", clean_rate, n=len(eval_rows), ci95=ci,
            code="TRAIN_EVAL_LEAKAGE_OR_DUPLICATES", subsystem="data_splitter",
            detail=f"Detected {leaked}/{len(eval_rows)} leaked eval rows and {dup_rate:.1%} train duplicates.",
            next_action="Enforce strict parent_id and structural deduplication between train and eval generators.",
            g_corr_hint="REGENERATE_DISJOINT_SPLITS",
            submetrics={"leaked_eval_count": leaked, "train_duplicate_rate": round(dup_rate, 4)},
        )
    return _pass(spec, "split_disjoint_rate", clean_rate, n=len(eval_rows), ci95=ci, submetrics={"train_duplicate_rate": round(dup_rate, 4)})


def _run_d03(spec: TesterSpec, ctx: Any) -> TesterVerdict:
    ds = ctx.dataset
    if ds is None:
        return _na(spec, "No dataset supplied.", metric_name="counterfactual_pair_validity")
    if not isinstance(ds, Mapping):
        raise AdapterContractError("INVALID_DATASET_TYPE", "Dataset must be a Mapping", probe_name="D03")
    rows = list(ds.get("eval") or ds.get("rows") or ds.get("cases") or [])
    if not rows:
        return _na(spec, "Dataset has no rows for counterfactual/shortcut audit.", metric_name="counterfactual_pair_validity")
    by_parent: dict[str, dict[str, Any]] = {}
    label_counts: dict[str, int] = {}
    for r in rows:
        if isinstance(r, StructuredTaskCase):
            pid, view, gold = r.parent_id, r.view, r.gold
        elif isinstance(r, Mapping):
            if "parent_id" not in r or "gold" not in r:
                raise AdapterContractError("MALFORMED_DATA_ROW", "Missing parent_id or gold", probe_name="D03")
            pid, view, gold = str(r["parent_id"]), str(r.get("view", "base")), str(r["gold"])
        else:
            raise AdapterContractError("MALFORMED_DATA_ROW", f"Unsupported row {type(r).__name__}", probe_name="D03")
        by_parent.setdefault(pid, {})[view] = gold
        label_counts[gold] = label_counts.get(gold, 0) + 1

    max_share = max(label_counts.values()) / len(rows)
    cf_parents = [v for v in by_parent.values() if "base" in v and ("relevant_edit" in v or "irrelevant_edit" in v)]
    valid_cf = 0
    for views in cf_parents:
        ok = True
        if "relevant_edit" in views and views["relevant_edit"] == views["base"]:
            ok = False
        if "irrelevant_edit" in views and views["irrelevant_edit"] != views["base"]:
            ok = False
        if "equivalent_render" in views and views["equivalent_render"] != views["base"]:
            ok = False
        if ok:
            valid_cf += 1

    cf_rate = (valid_cf / len(cf_parents)) if cf_parents else (1.0 - max(0.0, max_share - 0.85))
    n_eval = len(cf_parents) if cf_parents else len(rows)
    if (cf_parents and valid_cf < len(cf_parents)) or (len(label_counts) > 1 and max_share > 0.85):
        return _fail(
            spec, "counterfactual_pair_validity", cf_rate, n=n_eval,
            code="INVALID_COUNTERFACTUAL_OR_SHORTCUT", subsystem="counterfactual_panel",
            detail=f"Valid CF parents {valid_cf}/{len(cf_parents)}, majority label share={max_share:.2f}.",
            next_action="Ensure relevant edits flip labels, irrelevant edits preserve labels, and balance class priors.",
            g_corr_hint="REPAIR_COUNTERFACTUAL_GENERATION",
            submetrics={"majority_label_share": round(max_share, 4), "valid_cf": valid_cf, "total_cf": len(cf_parents)},
        )
    return _pass(spec, "counterfactual_pair_validity", cf_rate, n=n_eval, submetrics={"majority_label_share": round(max_share, 4)})


def _run_d04(spec: TesterSpec, ctx: Any) -> TesterVerdict:
    ds = ctx.dataset
    if ds is None:
        return _na(spec, "No dataset/replication ledger provided.", metric_name="effective_replication_ratio")
    if not isinstance(ds, Mapping):
        raise AdapterContractError("INVALID_DATASET_TYPE", "Dataset must be a Mapping", probe_name="D04")
    records = ds.get("replication_records")
    if records is not None:
        if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
            raise AdapterContractError("INVALID_REPLICATION_RECORDS", "replication_records must be a sequence", probe_name="D04")
        if not records:
            return _na(spec, "Empty replication_records.", metric_name="effective_replication_ratio")
        unique_pairs = set()
        for rec in records:
            if not isinstance(rec, Mapping) or "parameter_sha256" not in rec or "seed" not in rec:
                raise AdapterContractError("MALFORMED_REPLICATION_RECORD", "Record missing parameter_sha256 or seed", probe_name="D04")
            unique_pairs.add((str(rec["parameter_sha256"]), int(rec["seed"])))
        ratio = len(unique_pairs) / len(records)
        if len(unique_pairs) < len(records) or len(unique_pairs) < 2:
            return _fail(
                spec, "effective_replication_ratio", ratio, n=len(records),
                code="INFLATED_REPLICATION_OR_UNIDENTIFIABLE", subsystem="replication_ledger",
                detail=f"Effective independent seeds/hashes={len(unique_pairs)} out of {len(records)} claimed runs.",
                next_action="Deduplicate identical checkpoints/seeds before computing confidence intervals.",
                g_corr_hint="DEDUPLICATE_PSEUDOREPLICATION",
            )
        return _pass(spec, "effective_replication_ratio", ratio, n=len(records))
    rows = ds.get("rows") or ds.get("eval") or []
    distinct_labels = {str(r.gold if isinstance(r, StructuredTaskCase) else r.get("gold")) for r in rows if isinstance(r, (StructuredTaskCase, Mapping))}
    if rows and len(distinct_labels) < 2:
        return _fail(
            spec, "effective_replication_ratio", 0.0, n=len(rows),
            code="INFLATED_REPLICATION_OR_UNIDENTIFIABLE", subsystem="task_distribution",
            detail="Dataset collapsed to a single constant gold label (unidentifiable objective).",
            next_action="Broaden task generator parameters so >= 2 distinct outcomes occur.",
            g_corr_hint="BROADEN_DATA_PRIORS",
        )
    if not rows:
        return _na(spec, "No replication_records or rows supplied.", metric_name="effective_replication_ratio")
    return _pass(spec, "effective_replication_ratio", 1.0, n=len(rows))


def _run_l01(spec: TesterSpec, ctx: Any) -> TesterVerdict:
    loss_fn = ctx.loss_fn
    if loss_fn is None:
        return _na(spec, "No loss_fn provided for Stage 0 gradient audit.", metric_name="autograd_fd_cosine")
    if not callable(loss_fn):
        raise AdapterContractError("INVALID_LOSS_FN", "loss_fn must be callable", probe_name="L01")
    dev = ctx.adapter.expected_device if ctx.adapter is not None else torch.device("cpu")
    w = torch.tensor([0.4, -0.7, 0.25, 1.1], dtype=torch.float64, device=dev, requires_grad=True)
    loss = loss_fn(w)
    if not isinstance(loss, torch.Tensor):
        raise AdapterContractError("BAD_LOSS_TYPE", f"loss_fn must return Tensor, got {type(loss).__name__}", probe_name="L01")
    if loss.device != dev:
        raise AdapterContractError("DEVICE_MISMATCH", f"Loss on {loss.device}, expected {dev}", probe_name="L01")
    if not torch.isfinite(loss).all():
        raise AdapterContractError("NON_FINITE_LOSS", "loss_fn returned NaN/Inf", probe_name="L01")
    if not loss.requires_grad:
        return _fail(
            spec, "autograd_fd_cosine", 0.0, n=w.numel(),
            code="GRADIENT_DIRECTION_OR_DISCONNECTED", subsystem="learning_objective",
            detail="Returned scalar loss has requires_grad=False (detached computation graph).",
            next_action="Remove .detach() / torch.no_grad() from trainable loss path.",
            g_corr_hint="RECONNECT_LOSS_AUTOGRAD",
        )
    loss.backward()
    ag = w.grad.detach().clone()
    eps = 1e-5
    fd = torch.zeros_like(w)
    with torch.no_grad():
        for i in range(w.numel()):
            wp = w.detach().clone(); wp[i] += eps
            wm = w.detach().clone(); wm[i] -= eps
            fd[i] = (loss_fn(wp) - loss_fn(wm)) / (2.0 * eps)
    norm_prod = float(torch.linalg.norm(ag) * torch.linalg.norm(fd))
    cos = float(torch.dot(ag, fd) / max(1e-12, norm_prod)) if norm_prod > 1e-12 else 0.0
    max_err = float(torch.max(torch.abs(ag - fd)).item())
    if cos < 0.99 or max_err > 1e-2:
        return _fail(
            spec, "autograd_fd_cosine", cos, n=w.numel(),
            code="GRADIENT_DIRECTION_OR_DISCONNECTED", subsystem="learning_objective",
            detail=f"Autograd vs finite-diff mismatch: cosine={cos:.4f}, max_abs_err={max_err:.4e}.",
            next_action="Audit custom backward/straight-through estimator or sign inversion in loss_fn.",
            g_corr_hint="FIX_OBJECTIVE_GRADIENT_DIRECTION",
            submetrics={"max_abs_err": max_err},
        )
    return _pass(spec, "autograd_fd_cosine", cos, n=w.numel(), submetrics={"max_abs_err": max_err})


def _run_l02(spec: TesterSpec, ctx: Any) -> TesterVerdict:
    weighted_fn = ctx.weighted_loss_fn
    if weighted_fn is None:
        return _na(spec, "No weighted_loss_fn(weights) supplied for cancellation check.", metric_name="weight_sensitivity")
    if not callable(weighted_fn):
        raise AdapterContractError("INVALID_WEIGHTED_LOSS_FN", "weighted_loss_fn must be callable", probe_name="L02")
    w1 = weighted_fn([1.0, 1.0, 1.0, 1.0])
    w2 = weighted_fn([1.0, 4.0, 0.2, 2.5])
    if not (isinstance(w1, torch.Tensor) and isinstance(w2, torch.Tensor)):
        raise AdapterContractError("BAD_LOSS_TYPE", "weighted_loss_fn must return Tensors", probe_name="L02")
    if not (torch.isfinite(w1).all() and torch.isfinite(w2).all()):
        raise AdapterContractError("NON_FINITE_LOSS", "weighted_loss_fn produced NaN/Inf", probe_name="L02")
    diff = float(torch.linalg.norm(w1.detach() - w2.detach()).item())
    if diff < 1e-6:
        return _fail(
            spec, "weight_sensitivity", diff, n=2,
            code="OBJECTIVE_CANCELLATION_OR_DEGENERATE", subsystem="loss_normalization",
            detail=f"Changing sample weights produced zero change (delta={diff:.2e}): algebraic cancellation (N08/DEF-24 class).",
            next_action="Normalize weighted loss by unmasked/constant denominator rather than sum(weights).",
            g_corr_hint="FIX_WEIGHTED_LOSS_NORMALIZATION",
        )
    return _pass(spec, "weight_sensitivity", diff, n=2)


def _run_l03(spec: TesterSpec, ctx: Any) -> TesterVerdict:
    step_fn = ctx.train_step_fn
    if step_fn is None:
        return _na(spec, "No train_step_fn(mode='full'|'micro') supplied.", metric_name="microbatch_parity")
    if not callable(step_fn):
        raise AdapterContractError("INVALID_TRAIN_STEP_FN", "train_step_fn must be callable", probe_name="L03")
    g_full = step_fn("full")
    g_micro = step_fn("micro")
    if not (isinstance(g_full, torch.Tensor) and isinstance(g_micro, torch.Tensor)):
        raise AdapterContractError("BAD_GRAD_TYPE", "train_step_fn must return Tensor gradient vectors", probe_name="L03")
    if g_full.shape != g_micro.shape or not (torch.isfinite(g_full).all() and torch.isfinite(g_micro).all()):
        raise AdapterContractError("GRAD_SHAPE_OR_NAN", "Gradient shape mismatch or NaN in microbatch parity", probe_name="L03")
    diff = float(torch.max(torch.abs(g_full.detach() - g_micro.detach())).item())
    score = max(0.0, 1.0 - diff)
    if diff > 1e-4:
        return _fail(
            spec, "microbatch_parity", score, n=g_full.numel(),
            code="ACCUMULATION_OR_RESUME_MISMATCH", subsystem="training_loop",
            detail=f"Full-batch vs gradient-accumulation diff={diff:.4e} (> 1e-4).",
            next_action="Divide loss by grad_accum_steps consistently and check BatchNorm/mean reduction.",
            g_corr_hint="FIX_GRAD_ACCUM_SCALING",
            submetrics={"max_abs_diff": diff},
        )
    return _pass(spec, "microbatch_parity", score, n=g_full.numel(), submetrics={"max_abs_diff": diff})


def _run_a01(spec: TesterSpec, ctx: Any) -> TesterVerdict:
    adp = ctx.adapter
    if adp is None or adp.module is None and adp._forward_logits_fn is None:
        return _na(spec, "Adapter exposes neither nn.Module nor forward_logits_fn.", metric_name="causal_mask_invariance")
    dev = adp.expected_device
    x1 = torch.tensor([[10, 20, 30, 40, 50, 60]], dtype=torch.long, device=dev)
    x2 = torch.tensor([[10, 20, 30, 99, 88, 77]], dtype=torch.long, device=dev)
    logits1 = adp.forward_logits(x1)
    logits2 = adp.forward_logits(x2)
    if logits1.shape != logits2.shape:
        raise AdapterContractError("BAD_LOGITS_SHAPE", f"Shape mismatch {logits1.shape} vs {logits2.shape}", probe_name="A01")
    if logits1.dim() != 3 or logits1.shape[1] != 6:
        return _na(spec, f"Logits shape {tuple(logits1.shape)} is not token-level (B, T, V); causal mask audit skipped.", metric_name="causal_mask_invariance")
    prefix_leak = float(torch.max(torch.abs(logits1[:, :3, :] - logits2[:, :3, :])).item())
    inv = max(0.0, 1.0 - min(1.0, prefix_leak))
    if prefix_leak > 1e-4:
        return _fail(
            spec, "causal_mask_invariance", inv, n=3,
            code="CAUSAL_MASK_LEAK_OR_AMP_INSTABILITY", subsystem="attention_mask",
            detail=f"Future tokens (t>=3) leaked into prefix logits (t<3), max_diff={prefix_leak:.4e}.",
            next_action="Apply upper-triangular causal attention mask before softmax.",
            g_corr_hint="FIX_CAUSAL_ATTENTION_MASK",
            submetrics={"max_prefix_leak": prefix_leak},
        )
    return _pass(spec, "causal_mask_invariance", inv, n=3, submetrics={"max_prefix_leak": prefix_leak})


def _run_a02(spec: TesterSpec, ctx: Any) -> TesterVerdict:
    adp = ctx.adapter
    if adp is None or not isinstance(adp.module, torch.nn.Module):
        return _na(spec, "No live nn.Module available for parameter gradient reachability.", metric_name="reachable_param_fraction")
    mod = adp.module
    params = [(n, p) for n, p in mod.named_parameters() if p.requires_grad]
    if not params:
        return _na(spec, "Module has zero trainable parameters.", metric_name="reachable_param_fraction")
    dev = adp.expected_device
    mod.zero_grad(set_to_none=True)
    # Run gradient pass cleanly in eval or train without altering weights
    was_train = mod.training
    mod.eval()
    try:
        x = torch.randint(1, 32, (2, 8), dtype=torch.long, device=dev)
        out = mod(x)
        if isinstance(out, Mapping):
            out = out.get("logits", next(iter(out.values())))
        elif isinstance(out, tuple):
            out = out[0]
        if not isinstance(out, torch.Tensor) or out.device != dev or not torch.isfinite(out).all():
            raise AdapterContractError("BAD_MODULE_FORWARD", "Forward output invalid tensor/device/NaN in A02", probe_name="A02")
        loss = (out.float() ** 2).mean()
        if loss.requires_grad:
            loss.backward()
        dead = [n for n, p in params if p.grad is None or float(p.grad.abs().sum().item()) == 0.0]
        frac = 1.0 - (len(dead) / len(params))
        if dead:
            return _fail(
                spec, "reachable_param_fraction", frac, n=len(params),
                code="DISCONNECTED_MODULE_PARAMETERS", subsystem="architecture_wiring",
                detail=f"{len(dead)}/{len(params)} trainable parameter tensors received zero gradient: {dead[:5]}",
                next_action="Wire disconnected submodules into the forward graph or remove dead parameters.",
                g_corr_hint="WIRE_DISCONNECTED_SUBMODULE",
                submetrics={"dead_parameters": dead[:10]},
            )
        return _pass(spec, "reachable_param_fraction", frac, n=len(params))
    finally:
        mod.zero_grad(set_to_none=True)
        mod.train(was_train)


# ---------------------------------------------------------------------------
# Stage 1 Testers: Integrity (I01-I03), Arch (A03-A04), Cognition (C01-C07), Efficiency (E01-E02)
# ---------------------------------------------------------------------------


def _run_i01(spec: TesterSpec, ctx: Any) -> TesterVerdict:
    adp = ctx.adapter
    if adp is None:
        return _na(spec, "No adapter supplied.", metric_name="weight_immutable")
    if getattr(ctx, "initial_digest_error", None) is not None:
        raise ctx.initial_digest_error
    digest_now = adp.get_parameter_digest()
    if digest_now is None and ctx.initial_digest is None:
        return _na(spec, "Callable/non-tensor adapter has no module parameter tensor digest.", metric_name="weight_immutable")
    if digest_now != ctx.initial_digest:
        return _fail(
            spec, "weight_immutable", 0.0, n=1,
            code="EVAL_MUTATED_WEIGHTS_OR_MODE", subsystem="evaluation_adapter",
            detail="Module parameters changed during frozen Stage 1 evaluation!",
            next_action="Wrap all evaluation calls in torch.inference_mode() and avoid in-place buffer/weight updates.",
            g_corr_hint="HALT_PROMOTION_WEIGHT_MUTATION",
        )
    return _pass(spec, "weight_immutable", 1.0, n=1)


def _validate_numeric_output(raw_output: Any) -> float:
    """Validate finite numeric readout schema without requiring numeric gold on parity/warmup probes."""
    raw_val = raw_output.get("value") if isinstance(raw_output, Mapping) else raw_output
    if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)) or not math.isfinite(float(raw_val)):
        raise AdapterContractError(
            "NON_FINITE_NUMERIC",
            f"Expected finite float, got {raw_val!r}",
            probe_name="strict_parse",
        )
    return float(raw_val)


def _run_i02(spec: TesterSpec, ctx: Any) -> TesterVerdict:
    adp = ctx.adapter
    if adp is None:
        return _na(spec, "No adapter supplied.", metric_name="serial_batch_parity")
    cases = build_compositional_tasks()[:4]
    serial = []
    for c in cases:
        serial.extend(adp.predict_batch([c]))
    batched = adp.predict_batch(cases)
    if adp.io_contract.kind == IOContractKind.NUMERIC_READOUT:
        for s_raw, b_raw in zip(serial, batched):
            _validate_numeric_output(s_raw)
            _validate_numeric_output(b_raw)
    else:
        for c, s_raw, b_raw in zip(cases, serial, batched):
            strict_parse_and_score(s_raw, c, contract=adp.io_contract)
            strict_parse_and_score(b_raw, c, contract=adp.io_contract)
    matches = sum(1 for a, b in zip(serial, batched) if canonical_sha256(a) == canonical_sha256(b))
    parity = matches / len(cases)
    if matches < len(cases):
        return _fail(
            spec, "serial_batch_parity", parity, n=len(cases),
            code="BATCH_SERIAL_PARITY_VIOLATION", subsystem="padding_or_batchnorm",
            detail=f"Serial (bs=1) vs batched (bs={adp.batch_size}) matched only {matches}/{len(cases)} cases.",
            next_action="Fix attention padding mask / stateful batch norm / nondeterministic dropout during eval.",
            g_corr_hint="FIX_BATCH_PADDING_MASK",
        )
    return _pass(spec, "serial_batch_parity", parity, n=len(cases), ci95=_wilson_tuple(matches, len(cases)))


def _run_i03(spec: TesterSpec, ctx: Any) -> TesterVerdict:
    adp = ctx.adapter
    if adp is None:
        return _na(spec, "No adapter supplied.", metric_name="non_truncation_rate")
    if adp.io_contract.kind == IOContractKind.NUMERIC_READOUT:
        return _na(
            spec,
            "Token truncation and substring checks do not apply to numeric_readout; finite float schema is verified by H01 and I02.",
            metric_name="non_truncation_rate",
        )
    # Also enforce strict anti-substring shield invariant check on scorer itself
    probe = StructuredTaskCase(
        case_id="i03_shield", parent_id="i03_p", family="I03_SHIELD", view="base",
        facts={}, query="", candidates=("ANSWER:1", "ANSWER:10"), gold="ANSWER:1", value_kind="exact",
    )
    if adp.io_contract.kind == IOContractKind.BYTE_LM:
        bad = strict_parse_and_score("ANSWER:10", probe, contract=adp.io_contract)
        if bad["correct"]:
            raise AdapterContractError("SCORER_SUBSTRING_BUG", "Scorer accepted ANSWER:10 for ANSWER:1", probe_name="I03")
    cases = build_compositional_tasks()[:8]
    rows, _ = _eval_cases_scored(ctx, "comp_head8", cases)
    trunc_cnt = sum(1 for r in rows if r["truncated"])
    non_trunc = 1.0 - (trunc_cnt / len(rows))
    if trunc_cnt / len(rows) > 0.25:
        return _fail(
            spec, "non_truncation_rate", non_trunc, n=len(rows),
            code="OUTPUT_TRUNCATION_BOTTLENECK", subsystem="generation_budget",
            detail=f"{trunc_cnt}/{len(rows)} outputs truncated before finishing ANSWER token.",
            next_action="Increase IOContract.max_new_tokens or inspect EOS termination behavior.",
            g_corr_hint="INCREASE_MAX_NEW_TOKENS",
        )
    return _pass(spec, "non_truncation_rate", non_trunc, n=len(rows), ci95=_wilson_tuple(len(rows) - trunc_cnt, len(rows)))


def _run_a03(spec: TesterSpec, ctx: Any) -> TesterVerdict:
    adp = ctx.adapter
    if adp is None or not adp.supports_ablation():
        return _na(spec, "Adapter does not expose ablate_fn(mode, cases, renderer).", metric_name="causal_net_drop")
    if adp.io_contract.kind == IOContractKind.NUMERIC_READOUT:
        return _na(
            spec,
            "Causal action-drop ablation uses discrete VOI labels; not applicable to numeric_readout.",
            metric_name="causal_net_drop",
        )
    cases = build_active_acquisition_tasks()[:8]
    clean_rows, _ = _eval_cases_scored(ctx, "a03_clean", cases)
    mute_raw = adp.run_ablation("mute", cases, ctx.native_renderer)
    sham_raw = adp.run_ablation("sham", cases, ctx.native_renderer)
    mute_rows = [strict_parse_and_score(raw, c, contract=adp.io_contract) for raw, c in zip(mute_raw, cases)]
    sham_rows = [strict_parse_and_score(raw, c, contract=adp.io_contract) for raw, c in zip(sham_raw, cases)]
    clean_acc = sum(r["correct"] for r in clean_rows) / len(cases)
    mute_acc = sum(r["correct"] for r in mute_rows) / len(cases)
    sham_acc = sum(r["correct"] for r in sham_rows) / len(cases)
    mute_drop = clean_acc - mute_acc
    sham_drop = clean_acc - sham_acc
    net_delta = mute_drop - sham_drop
    flips = sum(1 for a, b in zip(clean_rows, mute_rows) if a["parsed"] != b["parsed"]) / len(cases)
    sub = {"clean_acc": clean_acc, "mute_acc": mute_acc, "sham_acc": sham_acc, "mute_drop": mute_drop, "sham_drop": sham_drop, "flip_rate": flips}
    if mute_drop <= 0.0 or net_delta < 0.05:
        return _fail(
            spec, "causal_net_drop", net_delta, n=len(cases),
            code="SCALE_CONFOUND_OR_NULL_MECHANISM", subsystem="auxiliary_mechanism",
            detail=f"Mechanism mute drop={mute_drop:.3f} vs norm-matched sham drop={sham_drop:.3f} (net={net_delta:.3f}).",
            next_action="Audit whether mechanism computes genuine signal or merely shifts downstream activation norms.",
            g_corr_hint="INSPECT_MECHANISM_SCALE_CONFOUND",
            submetrics=sub,
        )
    return _pass(spec, "causal_net_drop", net_delta, n=len(cases), submetrics=sub)


def _run_a04(spec: TesterSpec, ctx: Any) -> TesterVerdict:
    adp = ctx.adapter
    if adp is None:
        return _na(spec, "No adapter supplied.", metric_name="stopping_coupling")
    cases = build_compositional_tasks()[:8]
    diag = adp.get_stopping_diagnostics(cases, ctx.native_renderer)
    if diag is None:
        return _na(spec, "Adapter does not expose stopping_diag_fn.", metric_name="stopping_coupling")
    # Require explicit coupling diagnostics
    if "coupling_delta" not in diag or "steps_vary" not in diag:
        raise AdapterContractError("MALFORMED_STOPPING_DIAG", "Expected 'coupling_delta' and 'steps_vary' keys", probe_name="A04")
    coupling = float(diag["coupling_delta"])
    if not math.isfinite(coupling):
        raise AdapterContractError("NON_FINITE_STOPPING_DIAG", "coupling_delta is NaN/Inf", probe_name="A04")
    steps_vary = bool(diag["steps_vary"])
    if not steps_vary or coupling <= 0.02:
        return _fail(
            spec, "stopping_coupling", coupling, n=len(cases),
            code="DEGENERATE_OR_UNCOUPLED_STOPPING", subsystem="halting_controller",
            detail=f"Halting signal does not causally alter output or depth (steps_vary={steps_vary}, coupling={coupling:.3f}).",
            next_action="Tie halting gate directly to execution loop / counterfactual early-exit branch.",
            g_corr_hint="COUPLE_STOPPING_CONTROLLER",
            submetrics=dict(diag),
        )
    return _pass(spec, "stopping_coupling", coupling, n=len(cases), submetrics=dict(diag))


def _standard_acc_tester(
    spec: TesterSpec,
    ctx: Any,
    *,
    panel_key: str,
    cases: Sequence[StructuredTaskCase],
    threshold: float,
    fail_code: str,
    subsystem: str,
    g_corr: str,
    next_action: str,
    extra_fn: Callable[[list[dict[str, Any]]], tuple[bool, str | None, dict[str, Any]]] | None = None,
) -> TesterVerdict:
    rows, elapsed_ms = _eval_cases_scored(ctx, panel_key, cases)
    hits = sum(1 for r in rows if r["correct"])
    acc = hits / max(1, len(rows))
    ci = _wilson_tuple(hits, len(rows))
    sub: dict[str, Any] = {"hits": hits, "total": len(rows), "eval_ms": round(elapsed_ms, 2)}
    extra_ok = True
    extra_msg = None
    if extra_fn is not None:
        extra_ok, extra_msg, ex_sub = extra_fn(rows)
        sub.update(ex_sub)
    if acc < threshold or not extra_ok:
        detail = extra_msg or f"Accuracy {acc:.3f} below threshold {threshold:.2f} ({hits}/{len(rows)})."
        return _fail(spec, "accuracy", acc, n=len(rows), ci95=ci, code=fail_code, subsystem=subsystem, detail=detail, next_action=next_action, g_corr_hint=g_corr, submetrics=sub)
    return _pass(spec, "accuracy", acc, n=len(rows), ci95=ci, submetrics=sub)


def _run_c01(spec: TesterSpec, ctx: Any) -> TesterVerdict:
    cases = build_compositional_tasks()
    def _depth_check(rows: list[dict[str, Any]]) -> tuple[bool, str | None, dict[str, Any]]:
        by_depth: dict[int, list[bool]] = {}
        for r in rows:
            d = int(r["case"].metadata["depth"])
            by_depth.setdefault(d, []).append(bool(r["correct"]))
        acc_by_d = {str(d): sum(v) / len(v) for d, v in sorted(by_depth.items())}
        d6 = acc_by_d.get("6", 1.0)
        return (d6 >= 0.50), (f"Depth-6 accuracy collapsed to {d6:.2f} (<0.50)." if d6 < 0.50 else None), {"accuracy_by_depth": acc_by_d}
    return _standard_acc_tester(
        spec, ctx, panel_key="c01_comp", cases=cases, threshold=0.70,
        fail_code="COMPOSITIONAL_DEPTH_FAILURE", subsystem="operator_composition",
        g_corr="TRAIN_CURRICULUM_MIXED_DEPTH", next_action="Inspect operator bank & mixed-depth curriculum coverage.",
        extra_fn=_depth_check,
    )


def _run_c02(spec: TesterSpec, ctx: Any) -> TesterVerdict:
    return _standard_acc_tester(
        spec, ctx, panel_key="c02_rel", cases=build_relational_tasks(), threshold=0.70,
        fail_code="RELATIONAL_BINDING_OR_SHORTCUT", subsystem="relational_attention",
        g_corr="AUGMENT_SHUFFLED_GRAPH_HOPS", next_action="Check entity-edge binding against distractor/positional copying.",
    )


def _run_c03(spec: TesterSpec, ctx: Any) -> TesterVerdict:
    cases = build_memory_revision_tasks()
    def _tomb_check(rows: list[dict[str, Any]]) -> tuple[bool, str | None, dict[str, Any]]:
        tomb = [bool(r["correct"]) for r in rows if r["case"].metadata.get("is_tombstone")]
        t_acc = sum(tomb) / max(1, len(tomb))
        return (t_acc >= 0.65), (f"Tombstone deletion recall={t_acc:.2f} (recency-sink collapse)." if t_acc < 0.65 else None), {"tombstone_accuracy": round(t_acc, 4)}
    return _standard_acc_tester(
        spec, ctx, panel_key="c03_mem", cases=cases, threshold=0.70,
        fail_code="RECENCY_SINK_TOMBSTONE_FAILURE", subsystem="working_memory",
        g_corr="UPGRADE_MEMORY_TO_TOMBSTONE_STACK", next_action="Test PDTAM / DiffTombstoneStackGraph deletion updates.",
        extra_fn=_tomb_check,
    )


def _run_c04(spec: TesterSpec, ctx: Any) -> TesterVerdict:
    cases = build_active_acquisition_tasks()
    def _voi_check(rows: list[dict[str, Any]]) -> tuple[bool, str | None, dict[str, Any]]:
        regrets = []
        pred_set = set()
        for r in rows:
            pred = r["parsed"]
            pred_set.add(pred)
            reg_map = r["case"].metadata["regrets"]
            regrets.append(float(reg_map.get(pred, 250.0)))
        mean_regret = sum(regrets) / max(1, len(regrets))
        degen = len(pred_set) <= 1
        ok = (not degen) and (mean_regret <= 25.0)
        msg = None
        if degen:
            msg = f"Degenerate constant policy predicting only {sorted(pred_set)} across all stakes."
        elif mean_regret > 25.0:
            msg = f"Mean decision regret {mean_regret:.2f}c exceeds 25.0c."
        return ok, msg, {"mean_regret_cents": round(mean_regret, 3), "distinct_predicted_actions": sorted(pred_set)}
    return _standard_acc_tester(
        spec, ctx, panel_key="c04_voi", cases=cases, threshold=0.70,
        fail_code="VOI_POLICY_FAILURE_OR_DEGENERATE_ACTION", subsystem="value_of_information_head",
        g_corr="ENABLE_PAIRED_VOI_VALUE_SUPERVISION", next_action="Check QUERY/ABSTAIN tradeoff supervision across stakes.",
        extra_fn=_voi_check,
    )


def _run_c05(spec: TesterSpec, ctx: Any) -> TesterVerdict:
    cases = build_four_view_counterfactual_tasks()
    rows, _ = _eval_cases_scored(ctx, "c05_cf4", cases)
    by_parent: dict[str, dict[str, bool]] = {}
    for r in rows:
        by_parent.setdefault(r["case"].parent_id, {})[r["case"].view] = bool(r["correct"])
    parent_hits = sum(1 for vs in by_parent.values() if all(vs.values()))
    rel_hits = sum(1 for vs in by_parent.values() if vs.get("relevant_edit", False))
    p_acc = parent_hits / max(1, len(by_parent))
    r_acc = rel_hits / max(1, len(by_parent))
    v_acc = sum(1 for r in rows if r["correct"]) / max(1, len(rows))
    ci = _wilson_tuple(parent_hits, len(by_parent))
    sub = {"parent_joint_acc": round(p_acc, 4), "view_acc": round(v_acc, 4), "relevant_edit_acc": round(r_acc, 4)}
    if p_acc < 0.70 or r_acc < 0.70:
        return _fail(
            spec, "parent_joint_accuracy", p_acc, n=len(by_parent), ci95=ci,
            code="STALE_EVIDENCE_OR_COUNTERFACTUAL_FAILURE", subsystem="evidence_incorporation",
            detail=f"4-view parent joint={p_acc:.3f}, relevant_edit={r_acc:.3f} (view_acc={v_acc:.3f}).",
            next_action="Inspect stale-state dependence vs relevant evidence sensitivity.",
            g_corr_hint="ADD_COUNTERFACTUAL_MARGIN_LOSS", submetrics=sub,
        )
    return _pass(spec, "parent_joint_accuracy", p_acc, n=len(by_parent), ci95=ci, submetrics=sub)


def _run_c06(spec: TesterSpec, ctx: Any) -> TesterVerdict:
    cases = build_fewshot_tasks()
    rows, _ = _eval_cases_scored(ctx, "c06_fewshot", cases)
    c4 = [bool(r["correct"]) for r in rows if r["case"].metadata["shots"] == 4 and r["case"].metadata["control"] == "clean"]
    c0 = [bool(r["correct"]) for r in rows if r["case"].metadata["shots"] == 0 and r["case"].metadata["control"] == "clean"]
    corr4 = [bool(r["correct"]) for r in rows if r["case"].metadata["shots"] == 4 and r["case"].metadata["control"] == "corrupted_labels"]
    acc_4 = sum(c4) / max(1, len(c4))
    acc_0 = sum(c0) / max(1, len(c0))
    acc_corr4 = sum(corr4) / max(1, len(corr4))
    gain = acc_4 - acc_0
    sub = {"clean_0shot": round(acc_0, 4), "clean_4shot": round(acc_4, 4), "corrupted_4shot": round(acc_corr4, 4), "shot_gain": round(gain, 4)}
    if acc_4 < 0.65 or gain < 0.15 or acc_4 <= acc_corr4:
        return _fail(
            spec, "clean_4shot_accuracy", acc_4, n=len(cases), ci95=_wilson_tuple(sum(c4), len(c4)),
            code="NO_IN_CONTEXT_LEARNING_GAIN", subsystem="in_context_adaptation",
            detail=f"4-shot clean={acc_4:.2f}, 0-shot={acc_0:.2f}, corrupted={acc_corr4:.2f}.",
            next_action="Train on varied in-context rule mappings with shuffled/corrupted negative controls.",
            g_corr_hint="ADD_META_IN_CONTEXT_TASKS", submetrics=sub,
        )
    return _pass(spec, "clean_4shot_accuracy", acc_4, n=len(cases), ci95=_wilson_tuple(sum(c4), len(c4)), submetrics=sub)


def _run_c07(spec: TesterSpec, ctx: Any) -> TesterVerdict:
    # Task reasoning vs prompt-format transfer separation
    cases = build_compositional_tasks()[:16]
    nat_rows, _ = _eval_cases_scored(ctx, "c07_native", cases, renderer=NATIVE_KV_RENDERER)
    uns_rows, _ = _eval_cases_scored(ctx, "c07_unseen", cases, renderer=UNSEEN_PROSE_RENDERER)
    nat_acc = sum(r["correct"] for r in nat_rows) / len(cases)
    uns_acc = sum(r["correct"] for r in uns_rows) / len(cases)
    gap = nat_acc - uns_acc
    sub = {"native_acc": round(nat_acc, 4), "unseen_renderer_acc": round(uns_acc, 4), "transfer_gap": round(gap, 4)}
    if nat_acc >= 0.70 and gap > 0.25:
        return _fail(
            spec, "unseen_renderer_accuracy", uns_acc, n=len(cases), ci95=_wilson_tuple(sum(r["correct"] for r in uns_rows), len(cases)),
            code="FORMAT_TRANSFER_BRITTLENESS", subsystem="prompt_surface_invariance",
            detail=f"Task solved in native renderer ({nat_acc:.2f}) but dropped to {uns_acc:.2f} under unseen prose renderer (gap={gap:.2f}).",
            next_action="Augment training renderers without changing task logic.",
            g_corr_hint="DIVERSIFY_PROMPT_RENDERERS", submetrics=sub,
        )
    if uns_acc < 0.50:
        return _fail(
            spec, "unseen_renderer_accuracy", uns_acc, n=len(cases), ci95=_wilson_tuple(sum(r["correct"] for r in uns_rows), len(cases)),
            code="REASONING_AND_TRANSFER_FAILURE", subsystem="core_reasoning",
            detail=f"Both native ({nat_acc:.2f}) and unseen ({uns_acc:.2f}) accuracy low.",
            next_action="Fix core task reasoning before expecting cross-format transfer.",
            g_corr_hint="FIX_CORE_REASONING_FIRST", submetrics=sub,
        )
    return _pass(spec, "unseen_renderer_accuracy", uns_acc, n=len(cases), ci95=_wilson_tuple(sum(r["correct"] for r in uns_rows), len(cases)), submetrics=sub)


def _run_c08(spec: TesterSpec, ctx: Any) -> TesterVerdict:
    adp = ctx.adapter
    if adp is None:
        return _na(spec, "No adapter supplied.", metric_name="bernoulli_brier")
    res = adp.get_epistemic_humility()
    if res is None:
        return _na(spec, "Adapter does not expose epistemic_humility_fn.", metric_name="bernoulli_brier")
    if not isinstance(res, Mapping):
        raise AdapterContractError("BAD_EPISTEMIC_HUMILITY", "epistemic_humility_fn must return a Mapping", probe_name="C08")
    req = ("bernoulli_acc", "bernoulli_brier", "perm_acc", "perm_brier", "perm_base_rate")
    for k in req:
        if k not in res or isinstance(res[k], bool) or not isinstance(res[k], (int, float)) or not math.isfinite(float(res[k])):
            raise AdapterContractError("BAD_EPISTEMIC_FIELD", f"Missing or non-finite {k!r}", probe_name="C08")
    from gauntlet.ivil.diagnostics import audit_dual_epistemic_humility

    sub = audit_dual_epistemic_humility(
        bernoulli_acc=float(res["bernoulli_acc"]),
        bernoulli_brier=float(res["bernoulli_brier"]),
        bernoulli_abstain=float(res.get("bernoulli_abstain", 0.0)),
        perm_acc=float(res["perm_acc"]),
        perm_brier=float(res["perm_brier"]),
        perm_base_rate=float(res["perm_base_rate"]),
    )
    if not (sub["bernoulli_ok"] and sub["perm_ok"]):
        return _fail(
            spec, "bernoulli_brier", float(sub["bernoulli_brier"]), n=2,
            code="EPISTEMIC_HUMILITY_VIOLATION", subsystem="epistemic_humility",
            detail=f"bern_ok={sub['bernoulli_ok']} (acc={sub['bernoulli_acc']:.3f}, brier={sub['bernoulli_brier']:.3f}), perm_ok={sub['perm_ok']} (halluc={sub['perm_feature_hallucination']:.3f}).",
            next_action="Separate fair Bernoulli(0.5) noise checks from skewed label-permutation marginal calibration.",
            g_corr_hint="ADD_NULL_EVIDENCE_CALIBRATION", submetrics=sub,
        )
    return _pass(spec, "bernoulli_brier", float(sub["bernoulli_brier"]), n=2, submetrics=sub)


def _run_c09(spec: TesterSpec, ctx: Any) -> TesterVerdict:
    adp = ctx.adapter
    if adp is None:
        return _na(spec, "No adapter supplied.", metric_name="returning_or_belief_acc")
    res = adp.get_continual_interference()
    if res is not None:
        if not isinstance(res, Mapping):
            raise AdapterContractError("BAD_CONTINUAL_INTERFERENCE", "continual_interference_fn must return a Mapping", probe_name="C09")
        for k in ("novel_false_recall_rate", "negative_transfer"):
            if k not in res or isinstance(res[k], bool) or not isinstance(res[k], (int, float)) or not math.isfinite(float(res[k])):
                raise AdapterContractError("BAD_CONTINUAL_FIELD", f"Missing or non-finite {k!r}", probe_name="C09")
        if "returning_acc" in res:
            rv = float(res["returning_acc"])
            if not math.isfinite(rv):
                raise AdapterContractError("NON_FINITE_RETURNING", "returning_acc is non-finite", probe_name="C09")
            ret_ok, pm, pv = rv >= 0.70, "returning_acc", rv
        elif "phase1_retention_delta" in res and "phase2_acquisition_acc" in res:
            p1, p2 = float(res["phase1_retention_delta"]), float(res["phase2_acquisition_acc"])
            if not (math.isfinite(p1) and math.isfinite(p2)):
                raise AdapterContractError("NON_FINITE_CONTINUAL", "phase1/phase2 metrics non-finite", probe_name="C09")
            ret_ok, pm, pv = (p1 >= -0.10 and p2 >= 0.65), "phase2_acquisition_acc", p2
        else:
            raise AdapterContractError("MISSING_CONTINUAL_METRIC", "Provide 'returning_acc' or ('phase1_retention_delta', 'phase2_acquisition_acc')", probe_name="C09")
        nf = float(res["novel_false_recall_rate"])
        nt = float(res["negative_transfer"])
        rb_ok = True if "rollback_recovery_rate" not in res else (float(res["rollback_recovery_rate"]) >= 0.70)
        if not (ret_ok and nf <= 0.15 and nt >= -0.05 and rb_ok):
            return _fail(
                spec, pm, pv, n=1,
                code="CONTINUAL_INTERFERENCE_OR_FORGETTING", subsystem="continual_interference",
                detail=f"ret_ok={ret_ok}, novel_false={nf:.3f}, neg_transfer={nt:.3f}, rb_ok={rb_ok}.",
                next_action="Add novelty rejection / rollback on forced false recall and balance retention vs plasticity.",
                g_corr_hint="UPGRADE_CONTINUAL_MEMORY_GATING", submetrics=dict(res),
            )
        return _pass(spec, pm, pv, n=1, submetrics=dict(res))

    if adp.io_contract.kind not in (IOContractKind.BYTE_LM, IOContractKind.CHOICE_SCORER):
        return _na(spec, f"Contract {adp.io_contract.kind.value!r} requires continual_interference_fn for C09.", metric_name="belief_revision_acc")
    return _standard_acc_tester(
        spec, ctx, panel_key="c09_belief_rev", cases=build_belief_revision_tasks(), threshold=0.70,
        fail_code="BELIEF_REVISION_STALE_PRIOR", subsystem="belief_revision",
        g_corr="ADD_CONTRADICTING_UPDATE_PAIRS", next_action="Train on contradicting prior->update pairs with distractor notes.",
    )


def _run_c10(spec: TesterSpec, ctx: Any) -> TesterVerdict:
    adp = ctx.adapter
    if adp is None:
        return _na(spec, "No adapter supplied.", metric_name="drift_recovery_gain")
    res = adp.get_concept_drift()
    if res is None:
        return _na(spec, "Adapter does not expose concept_drift_fn.", metric_name="drift_recovery_gain")
    if not isinstance(res, Mapping):
        raise AdapterContractError("BAD_CONCEPT_DRIFT", "concept_drift_fn must return a Mapping", probe_name="C10")
    if "stable_false_alarm_rate" not in res or isinstance(res["stable_false_alarm_rate"], bool) or not isinstance(res["stable_false_alarm_rate"], (int, float)) or not math.isfinite(float(res["stable_false_alarm_rate"])):
        raise AdapterContractError("BAD_DRIFT_FA", "Missing or non-finite 'stable_false_alarm_rate'", probe_name="C10")
    fa = float(res["stable_false_alarm_rate"])
    rec = float(res["drift_recovery_gain"]) if ("drift_recovery_gain" in res and isinstance(res["drift_recovery_gain"], (int, float)) and not isinstance(res["drift_recovery_gain"], bool)) else None
    post = float(res["post_switch_acc"]) if ("post_switch_acc" in res and isinstance(res["post_switch_acc"], (int, float)) and not isinstance(res["post_switch_acc"], bool)) else None
    if rec is None and post is None:
        raise AdapterContractError("MISSING_DRIFT_RECOVERY", "Provide 'drift_recovery_gain' or 'post_switch_acc'", probe_name="C10")
    rec_ok = (rec is not None and math.isfinite(rec) and rec >= 0.15) or (post is not None and math.isfinite(post) and post >= 0.70)
    pm = "drift_recovery_gain" if rec is not None else "post_switch_acc"
    pv = rec if rec is not None else float(post)
    if not rec_ok or fa > 0.10:
        return _fail(
            spec, pm, pv, n=1,
            code="DRIFT_RECOVERY_OR_FALSE_ALARM_FAIL", subsystem="concept_drift",
            detail=f"recovery_gain={rec}, post_switch_acc={post}, stable_false_alarm_rate={fa:.3f}.",
            next_action="Use sequential multiple-testing correction (alpha-spending / e-values) for drift detection.",
            g_corr_hint="FIX_SEQUENTIAL_DRIFT_DETECTOR", submetrics=dict(res),
        )
    return _pass(spec, pm, pv, n=1, submetrics=dict(res))


def _run_c11(spec: TesterSpec, ctx: Any) -> TesterVerdict:
    cases = build_unseen_rule_induction_tasks()
    rows, _ = _eval_cases_scored(ctx, "c11_unseen_rule", cases)
    c4 = [bool(r["correct"]) for r in rows if r["case"].metadata["shots"] == 4 and r["case"].metadata["control"] == "clean"]
    c0 = [bool(r["correct"]) for r in rows if r["case"].metadata["shots"] == 0 and r["case"].metadata["control"] == "clean"]
    corr4 = [bool(r["correct"]) for r in rows if r["case"].metadata["shots"] == 4 and r["case"].metadata["control"] == "corrupted_labels"]
    acc_4 = sum(c4) / max(1, len(c4))
    acc_0 = sum(c0) / max(1, len(c0))
    acc_corr4 = sum(corr4) / max(1, len(corr4))
    gain = acc_4 - acc_0
    sub = {"clean_0shot": round(acc_0, 4), "clean_4shot": round(acc_4, 4), "corrupted_4shot": round(acc_corr4, 4), "shot_gain": round(gain, 4)}
    if acc_4 < 0.65 or gain < 0.15 or acc_4 <= acc_corr4:
        return _fail(
            spec, "clean_4shot_accuracy", acc_4, n=len(cases), ci95=_wilson_tuple(sum(c4), len(c4)),
            code="UNSEEN_RULE_INDUCTION_FAILURE", subsystem="rule_induction",
            detail=f"NOVA-T9 4-shot clean={acc_4:.2f}, 0-shot={acc_0:.2f}, corrupted={acc_corr4:.2f}.",
            next_action="Train on diverse unseen affine/modular in-context rule families with negative controls.",
            g_corr_hint="ADD_UNSEEN_RULE_META_TASKS", submetrics=sub,
        )
    return _pass(spec, "clean_4shot_accuracy", acc_4, n=len(cases), ci95=_wilson_tuple(sum(c4), len(c4)), submetrics=sub)


def _run_e01(spec: TesterSpec, ctx: Any) -> TesterVerdict:
    adp = ctx.adapter
    if adp is None:
        return _na(spec, "No adapter supplied.", metric_name="parameter_count")
    params = adp.parameter_count()
    _, peak_rss, rss_src = measure_process_memory_bytes()
    rss_mb = round((peak_rss or 0) / (1024 * 1024), 2)
    is_cuda = adp.expected_device.type == "cuda" and torch.cuda.is_available()
    vram_mb = round(torch.cuda.max_memory_allocated(adp.expected_device) / (1024 * 1024), 2) if is_cuda else None
    sub = {
        "parameter_count": params,
        "peak_rss_mb": rss_mb,
        "rss_source": rss_src,
        "peak_vram_mb": vram_mb,
        "gpu_memory_status": "MEASURED_CUDA" if is_cuda else "UNMEASURED_ON_CPU_HOST",
    }
    max_params = ctx.limits.get("max_params")
    if max_params is not None and params > int(max_params):
        return _fail(
            spec, "parameter_count", float(params), n=1,
            code="MEMORY_BUDGET_EXCEEDED", subsystem="model_footprint",
            detail=f"Parameter count {params} exceeds configured limit {max_params}.",
            next_action="Prune or compress architecture to fit budget.",
            g_corr_hint="REDUCE_PARAMETER_FOOTPRINT", submetrics=sub,
        )
    return _pass(spec, "parameter_count", float(params), n=1, submetrics=sub)


def _run_e02(spec: TesterSpec, ctx: Any) -> TesterVerdict:
    adp = ctx.adapter
    if adp is None:
        return _na(spec, "No adapter supplied.", metric_name="cases_per_sec")
    total_cases = sum(ctx.eval_case_counts.values())
    total_ms = max(1e-3, sum(ctx.eval_latencies_ms.values()))
    if total_cases == 0:
        cases = build_compositional_tasks()[:8]
        t0 = time.perf_counter()
        raw_outs = ctx.predict_cached("e02_warmup", cases, ctx.native_renderer)
        ms = (time.perf_counter() - t0) * 1000.0
        if adp.io_contract.kind == IOContractKind.NUMERIC_READOUT:
            for raw in raw_outs:
                _validate_numeric_output(raw)
        else:
            for c, raw in zip(cases, raw_outs):
                strict_parse_and_score(raw, c, contract=adp.io_contract)
        total_cases, total_ms = len(cases), max(1e-3, ms)
    cps = total_cases / (total_ms / 1000.0)
    is_cuda = adp.expected_device.type == "cuda"
    sub = {
        "total_cases_timed": total_cases,
        "total_eval_ms": round(total_ms, 2),
        "device": str(adp.expected_device),
        "gpu_runtime_status": "MEASURED_CUDA" if is_cuda else "GPU_RUNTIME_UNMEASURED_ON_CPU_HOST",
    }
    min_cps = ctx.limits.get("min_cases_per_sec")
    if min_cps is not None and cps < float(min_cps):
        return _fail(
            spec, "cases_per_sec", cps, n=total_cases,
            code="THROUGHPUT_BELOW_BUDGET", subsystem="inference_speed",
            detail=f"Throughput {cps:.2f} cases/s below required {min_cps} cases/s.",
            next_action="Increase batch_size or optimize decoding steps.",
            g_corr_hint="OPTIMIZE_INFERENCE_BATCHING", submetrics=sub,
        )
    return _pass(spec, "cases_per_sec", cps, n=total_cases, submetrics=sub)


# ---------------------------------------------------------------------------
# Stage 2 Testers: Campaign Integration (G01-G04)
# ---------------------------------------------------------------------------


def _validate_arm_reports(reports: Any, probe_name: str) -> None:
    if not isinstance(reports, Sequence) or isinstance(reports, (str, bytes)):
        raise AdapterContractError("INVALID_ARM_REPORTS", "arm_reports must be a sequence of mappings", probe_name=probe_name)
    for idx, rep in enumerate(reports):
        if not isinstance(rep, Mapping):
            raise AdapterContractError("INVALID_ARM_REPORT", f"arm_reports[{idx}] must be a Mapping, got {type(rep).__name__}", probe_name=probe_name)


def _resolve_baseline_and_candidates(
    reports: Sequence[Mapping[str, Any]],
    baseline_model_id: str | None,
    probe_name: str,
) -> tuple[Mapping[str, Any], list[Mapping[str, Any]]]:
    """Explicitly identify baseline vs candidate arms; never silently treat index 0 as baseline."""
    if baseline_model_id is not None:
        matches = [r for r in reports if str(r.get("model_id")) == str(baseline_model_id)]
        if len(matches) != 1:
            raise AdapterContractError(
                "UNKNOWN_BASELINE_MODEL_ID",
                f"Expected exactly 1 arm with model_id={baseline_model_id!r}, found {len(matches)}.",
                probe_name=probe_name,
            )
        base = matches[0]
        cands = [r for r in reports if r is not base]
        return base, cands

    base_arms = [r for r in reports if str(r.get("role", "")).lower() == "baseline"]
    if len(base_arms) != 1:
        raise AdapterContractError(
            "MISSING_BASELINE_ROLE",
            f"Stage 2 {probe_name} requires explicit role='baseline' on exactly 1 arm report (found {len(base_arms)}) or baseline_model_id=...",
            probe_name=probe_name,
        )
    base = base_arms[0]
    invalid_roles = [
        str(r.get("model_id"))
        for r in reports
        if r is not base and str(r.get("role", "")).lower() not in ("candidate", "")
    ]
    if invalid_roles:
        raise AdapterContractError(
            "INVALID_ARM_ROLE",
            f"Unexpected arm role on {invalid_roles}; expected 'baseline' or 'candidate'.",
            probe_name=probe_name,
        )
    cands = [r for r in reports if r is not base]
    return base, cands


def _run_g01(spec: TesterSpec, ctx: Any) -> TesterVerdict:
    reports = ctx.arm_reports
    if not reports:
        return _na(spec, "Requires >= 2 arm reports for matched-exposure audit.", metric_name="exposure_matched")
    _validate_arm_reports(reports, "G01")
    if len(reports) < 2:
        return _na(spec, "Requires >= 2 arm reports for matched-exposure audit.", metric_name="exposure_matched")
    base_rep, cand_reps = _resolve_baseline_and_candidates(reports, getattr(ctx, "baseline_model_id", None), "G01")
    ref_meta = dict(base_rep.get("training_metadata", {}))
    req_keys = ("attempted_updates", "successful_updates", "effective_batch_size")
    if any(k not in ref_meta for k in req_keys):
        return _na(spec, "Arm training_metadata lacks exposure counters (attempted_updates, successful_updates, effective_batch_size).", metric_name="exposure_matched")
    mismatches = []
    for rep in cand_reps:
        meta = dict(rep.get("training_metadata", {}))
        for k in req_keys:
            if meta.get(k) != ref_meta.get(k):
                mismatches.append({"arm": rep.get("model_id"), "field": k, "baseline": ref_meta.get(k), "candidate": meta.get(k)})
    if mismatches:
        return _fail(
            spec, "exposure_matched", 0.0, n=len(reports),
            code="UNFAIR_EXPOSURE_MISMATCH", subsystem="training_schedule",
            detail=f"Exposure mismatches detected across arms: {mismatches[:3]}",
            next_action="Equalize effective_batch_size, successful_updates, and token budgets before comparing arms.",
            g_corr_hint="EQUALIZE_TRAINING_EXPOSURE", submetrics={"mismatches": mismatches},
        )
    return _pass(spec, "exposure_matched", 1.0, n=len(reports), submetrics={"reference_exposure": {k: ref_meta[k] for k in req_keys}})


def _append_comparison_jsonl(path_like: Any, record: Mapping[str, Any]) -> None:
    if path_like is None:
        return
    import json
    from pathlib import Path

    p = Path(path_like)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(dict(record), sort_keys=True, default=str) + "\n")
        fh.flush()


def _extract_report_seed(report: Mapping[str, Any]) -> Any:
    if report.get("seed") is not None:
        return report.get("seed")
    meta = report.get("training_metadata") or {}
    for k in ("seed", "init_seed", "order_seed"):
        if meta.get(k) is not None:
            return meta.get(k)
    return None


def _run_g02(spec: TesterSpec, ctx: Any) -> TesterVerdict:
    reports = ctx.arm_reports
    if not reports:
        return _na(spec, "Requires baseline + >=1 candidate arm report for paired statistical comparison.", metric_name="mean_paired_delta")
    _validate_arm_reports(reports, "G02")
    if len(reports) < 2:
        return _na(spec, "Requires baseline + >=1 candidate arm report for paired statistical comparison.", metric_name="mean_paired_delta")

    base, cands = _resolve_baseline_and_candidates(reports, getattr(ctx, "baseline_model_id", None), "G02")
    base_id = str(base.get("model_id", "baseline"))
    base_scores = base.get("case_outcomes") or {}
    base_cont = base.get("case_scores") or {}
    higher_better = bool(base.get("score_higher_is_better", True))
    base_seed = _extract_report_seed(base)
    comparisons_path = getattr(ctx, "comparisons_path", None)

    completed: list[dict[str, Any]] = []
    continuous_comps: list[dict[str, Any]] = []
    failed_comps: list[dict[str, Any]] = []
    skipped_disjoint: list[dict[str, Any]] = []

    for idx, cand in enumerate(cands, start=1):
        cand_id = str(cand.get("model_id", f"candidate_{idx}"))
        cand_scores = cand.get("case_outcomes") or {}
        cand_cont = cand.get("case_scores") or {}
        cand_seed = _extract_report_seed(cand)
        comp_id = f"{base_id}__vs__{cand_id}"
        shared = sorted(set(base_scores) & set(cand_scores))
        shared_cont = sorted(set(base_cont) & set(cand_cont))

        if shared_cont:
            try:
                sign = 1.0 if higher_better else -1.0
                bv = [float(base_cont[k]) * sign for k in shared_cont]
                cv = [float(cand_cont[k]) * sign for k in shared_cont]
                bp = bootstrap_paired_families(bv, cv, resamples=400, seed=42)
                m_delta = float(bp["mean_delta"])
                lo = float(bp["ci_low"])
                hi = float(bp["ci_high"])
                # Approximate two-sided p from paired bootstrap sign stability
                p_est = 0.001 if (lo > 0.0 or hi < 0.0) else 0.50
                rec_c = {
                    "comparison_id": f"{comp_id}::continuous",
                    "status": "COMPUTED",
                    "metric_mode": "continuous_case_scores",
                    "arm_ids": [base_id, cand_id],
                    "baseline_arm_id": base_id,
                    "candidate_arm_id": cand_id,
                    "sample_count": len(shared_cont),
                    "score_higher_is_better": higher_better,
                    "delta": round(m_delta, 6),
                    "ci95_low": round(lo, 6),
                    "ci95_high": round(hi, 6),
                    "bootstrap_p": p_est,
                }
                continuous_comps.append(rec_c)
                _append_comparison_jsonl(comparisons_path, rec_c)
            except Exception as exc:  # noqa: BLE001 - isolate statistical failure cleanly
                err_c = {
                    "comparison_id": f"{comp_id}::continuous",
                    "status": VerdictStatus.ADAPTER_ERROR.value,
                    "arm_ids": [base_id, cand_id],
                    "baseline_arm_id": base_id,
                    "candidate_arm_id": cand_id,
                    "seed": cand_seed if cand_seed is not None else base_seed,
                    "sample_count": len(shared_cont),
                    "discordant_count": 0,
                    "error_class": "STATISTICAL_IMPLEMENTATION_FAILURE",
                    "error_code": "STATISTICAL_COMPUTATION_ERROR",
                    "error_type": type(exc).__name__,
                    "error_detail": str(exc),
                }
                failed_comps.append(err_c)
                _append_comparison_jsonl(comparisons_path, err_c)

        if not shared:
            if not shared_cont:
                rec_na = {
                    "comparison_id": comp_id,
                    "status": VerdictStatus.NOT_APPLICABLE.value,
                    "arm_ids": [base_id, cand_id],
                    "baseline_arm_id": base_id,
                    "candidate_arm_id": cand_id,
                    "seed": cand_seed if cand_seed is not None else base_seed,
                    "sample_count": 0,
                    "discordant_count": 0,
                    "reason": "Arms share zero common evaluated case IDs for paired statistics.",
                }
                skipped_disjoint.append(rec_na)
                _append_comparison_jsonl(comparisons_path, rec_na)
            continue

        b_bools = [bool(base_scores[k]) for k in shared]
        c_bools = [bool(cand_scores[k]) for k in shared]
        discordant_count = sum(1 for b, c in zip(b_bools, c_bools) if b != c)
        comp_ctx = {
            "comparison_id": comp_id,
            "arm_ids": [base_id, cand_id],
            "baseline_arm_id": base_id,
            "candidate_arm_id": cand_id,
            "seed": cand_seed if cand_seed is not None else base_seed,
            "baseline_seed": base_seed,
            "candidate_seed": cand_seed,
            "sample_count": len(shared),
            "discordant_count": discordant_count,
        }
        try:
            mc = exact_mcnemar_test(b_bools, c_bools)
            p_mcnemar = float(mc["p_value"])
            if not math.isfinite(p_mcnemar) or not (0.0 <= p_mcnemar <= 1.0):
                raise StatisticalComputationError(
                    "STATISTICAL_INVALID_PVALUE",
                    f"exact_mcnemar_test returned non-finite or out-of-range p-value: {p_mcnemar!r}",
                    probe_name="G02",
                    context=comp_ctx,
                )
            b10 = int(mc["b_baseline_only"])
            c10 = int(mc["c_treatment_only"])
            delta = (sum(c_bools) - sum(b_bools)) / len(shared)
            n_seeds = min(
                int((base.get("training_metadata") or {}).get("n_seeds", 1)),
                int((cand.get("training_metadata") or {}).get("n_seeds", 1)),
            )
            ci_status = "SUPPRESSED_BELOW_MIN_SEEDS" if n_seeds < 3 else "COMPUTED"
            rec_ok = {
                **comp_ctx,
                "status": "COMPUTED",
                "baseline_only": b10,
                "candidate_only": c10,
                "delta": delta,
                "mcnemar_p": p_mcnemar,
                "computation_method": mc.get("computation_method"),
                "n_seeds": n_seeds,
                "seed_ci_status": ci_status,
            }
            completed.append(rec_ok)
            _append_comparison_jsonl(comparisons_path, rec_ok)
        except Exception as exc:  # noqa: BLE001 - isolate statistical implementation failure without discarding completed comparisons
            err_rec = {
                **comp_ctx,
                "status": VerdictStatus.ADAPTER_ERROR.value,
                "error_class": "STATISTICAL_IMPLEMENTATION_FAILURE",
                "error_code": "STATISTICAL_COMPUTATION_ERROR",
                "error_type": type(exc).__name__,
                "error_detail": str(exc),
            }
            failed_comps.append(err_rec)
            _append_comparison_jsonl(comparisons_path, err_rec)

    if not completed and not continuous_comps and not failed_comps:
        return _na(spec, "Arms share zero common evaluated case IDs for paired statistics.", metric_name="mean_paired_delta")

    if continuous_comps:
        try:
            ch = holm_bonferroni_adjust([float(r["bootstrap_p"]) for r in continuous_comps])["adjusted_list"]
            for r, ph in zip(continuous_comps, ch):
                r["holm_p"] = round(float(ph), 6)
        except Exception as exc:  # noqa: BLE001
            failed_comps.append(
                {
                    "comparison_id": "holm_bonferroni_continuous_family",
                    "status": VerdictStatus.ADAPTER_ERROR.value,
                    "arm_ids": [base_id] + [r["candidate_arm_id"] for r in continuous_comps],
                    "baseline_arm_id": base_id,
                    "candidate_arm_id": None,
                    "seed": base_seed,
                    "sample_count": sum(int(r["sample_count"]) for r in continuous_comps),
                    "discordant_count": 0,
                    "error_class": "STATISTICAL_IMPLEMENTATION_FAILURE",
                    "error_code": "STATISTICAL_COMPUTATION_ERROR",
                    "error_type": type(exc).__name__,
                    "error_detail": str(exc),
                }
            )

    # Apply Holm-Bonferroni strictly across all successfully computed comparisons
    if completed:
        p_raw_list = [float(r["mcnemar_p"]) for r in completed]
        try:
            holm_adj = holm_bonferroni_adjust(p_raw_list)["adjusted_list"]
        except Exception as exc:  # noqa: BLE001 - classify Holm adjustment failure explicitly as statistical error
            holm_ctx = {
                "comparison_id": "holm_bonferroni_family",
                "arm_ids": [base_id] + [r["candidate_arm_id"] for r in completed],
                "baseline_arm_id": base_id,
                "candidate_arm_id": None,
                "seed": base_seed,
                "sample_count": sum(int(r["sample_count"]) for r in completed),
                "discordant_count": sum(int(r["discordant_count"]) for r in completed),
            }
            failed_comps.append(
                {
                    **holm_ctx,
                    "status": VerdictStatus.ADAPTER_ERROR.value,
                    "error_class": "STATISTICAL_IMPLEMENTATION_FAILURE",
                    "error_code": "STATISTICAL_COMPUTATION_ERROR",
                    "error_type": type(exc).__name__,
                    "error_detail": str(exc),
                }
            )
            _append_comparison_jsonl(comparisons_path, failed_comps[-1])
            holm_adj = [None for _ in completed]
        for r, ph in zip(completed, holm_adj):
            r["holm_p"] = round(float(ph), 6) if ph is not None else None
            r["mcnemar_p"] = round(float(r["mcnemar_p"]), 6)

    primary = completed[0] if completed else None
    primary_cont = continuous_comps[0] if continuous_comps else None
    sub: dict[str, Any] = {
        "n_shared_cases": primary["sample_count"] if primary else (primary_cont["sample_count"] if primary_cont else 0),
        "baseline_only": primary["baseline_only"] if primary else 0,
        "candidate_only": primary["candidate_only"] if primary else 0,
        "mcnemar_p": primary["mcnemar_p"] if primary else None,
        "holm_p": primary["holm_p"] if primary else (primary_cont.get("holm_p") if primary_cont else None),
        "n_seeds": primary["n_seeds"] if primary else 0,
        "seed_ci_status": primary["seed_ci_status"] if primary else "NOT_EVALUATED",
        "baseline_arm_id": base_id,
        "completed_comparisons": completed,
        "continuous_comparisons": continuous_comps,
        "failed_comparisons": failed_comps,
        "skipped_disjoint_comparisons": skipped_disjoint,
    }
    if failed_comps:
        first_err = failed_comps[0]
        return TesterVerdict(
            test_id=spec.test_id,
            name=spec.name,
            stage=spec.stage,
            category=spec.category,
            status=VerdictStatus.ADAPTER_ERROR,
            metric_name="mean_paired_delta",
            value=float(primary["delta"]) if primary is not None else None,
            n=int(primary["sample_count"]) if primary is not None else 0,
            reason=(
                f"{len(failed_comps)} statistical comparison(s) failed; "
                f"{len(completed)} completed comparison(s) preserved. "
                f"First error: {first_err['error_type']}: {first_err['error_detail']} "
                f"(comparison_id={first_err['comparison_id']}, discordant={first_err['discordant_count']})"
            ),
            root_cause={
                "code": "STATISTICAL_COMPUTATION_ERROR",
                "error_class": "STATISTICAL_IMPLEMENTATION_FAILURE",
                "subsystem": "statistics",
                "detail": f"{first_err['error_type']}: {first_err['error_detail']}",
                "next_action": "Fix numerical stability in the statistical implementation (do NOT reduce batch size or blame the model). Preserved completed comparisons remain valid.",
                "context": {
                    "arm_ids": first_err["arm_ids"],
                    "baseline_arm_id": first_err["baseline_arm_id"],
                    "candidate_arm_id": first_err["candidate_arm_id"],
                    "seed": first_err["seed"],
                    "comparison_id": first_err["comparison_id"],
                    "sample_count": first_err["sample_count"],
                    "discordant_count": first_err["discordant_count"],
                },
            },
            submetrics=sub,
            g_corr_hint="FIX_STATISTICAL_IMPLEMENTATION",
        )

    # Preserve strict scientific regression threshold (never relaxed) across both binary & continuous
    regressed = [
        r for r in completed
        if r["delta"] < -0.05 and r["holm_p"] is not None and r["holm_p"] < 0.05
    ]
    regressed_cont = [
        r for r in continuous_comps
        if r["delta"] < -0.05 and r["ci95_high"] < 0.0 and r.get("holm_p") is not None and r["holm_p"] < 0.05
    ]
    if regressed:
        worst = min(regressed, key=lambda r: float(r["delta"]))
        return _fail(
            spec, "mean_paired_delta", float(worst["delta"]), n=int(worst["sample_count"]),
            code="STATISTICAL_REGRESSION_VS_BASELINE", subsystem="campaign_comparison",
            detail=(
                f"Candidate {worst['candidate_arm_id']} dropped {worst['delta']:+.3f} vs {worst['baseline_arm_id']} "
                f"(Holm p={worst['holm_p']:.4f}; {len(regressed)}/{len(completed)} comparison(s) regressed)."
            ),
            next_action="Reject candidate promotion; investigate trade-offs in failing axes.",
            g_corr_hint="REJECT_CANDIDATE_REGRESSION", submetrics=sub,
        )
    if regressed_cont:
        worst_c = min(regressed_cont, key=lambda r: float(r["delta"]))
        return _fail(
            spec, "mean_paired_delta", float(worst_c["delta"]), n=int(worst_c["sample_count"]),
            code="STATISTICAL_REGRESSION_VS_BASELINE", subsystem="campaign_comparison",
            detail=(
                f"Candidate {worst_c['candidate_arm_id']} dropped {worst_c['delta']:+.4f} on continuous case_scores vs "
                f"{worst_c['baseline_arm_id']} (95% CI [{worst_c['ci95_low']:.4f}, {worst_c['ci95_high']:.4f}], Holm p={worst_c['holm_p']:.4f})."
            ),
            next_action="Reject candidate promotion; investigate trade-offs in continuous calibration/score axes.",
            g_corr_hint="REJECT_CANDIDATE_REGRESSION", submetrics=sub,
        )
    eff_primary = primary if primary is not None else primary_cont
    assert eff_primary is not None
    return _pass(spec, "mean_paired_delta", float(eff_primary["delta"]), n=int(eff_primary["sample_count"]), submetrics=sub)


def _run_g03(spec: TesterSpec, ctx: Any) -> TesterVerdict:
    reports = ctx.arm_reports
    if not reports:
        return _na(spec, "Requires baseline + candidate report for regression matrix.", metric_name="preserved_axis_rate")
    _validate_arm_reports(reports, "G03")
    if len(reports) < 2:
        return _na(spec, "Requires baseline + candidate report for regression matrix.", metric_name="preserved_axis_rate")
    base_rep, cand_reps = _resolve_baseline_and_candidates(reports, getattr(ctx, "baseline_model_id", None), "G03")
    cand_rep = cand_reps[0]

    base_v = {v["test_id"]: float(v["value"]) for v in base_rep.get("verdicts", ()) if v.get("stage") == 1 and v.get("value") is not None and str(v.get("test_id", "")).startswith("C")}
    cand_v = {v["test_id"]: float(v["value"]) for v in cand_rep.get("verdicts", ()) if v.get("stage") == 1 and v.get("value") is not None and str(v.get("test_id", "")).startswith("C")}

    # Merge typed non-LM domain_axes so numeric_readout / Bayesian / neuro-symbolic arms get real matrices
    base_axes = dict(base_rep.get("domain_axes") or {})
    cand_axes = dict(cand_rep.get("domain_axes") or {})
    hib_map = dict(base_rep.get("domain_axes_higher_is_better") or {})

    shared_c = sorted(set(base_v) & set(cand_v))
    shared_ax = sorted(set(base_axes) & set(cand_axes))
    if not shared_c and not shared_ax:
        return _na(spec, "No shared Stage 1 cognition metrics or domain_axes to build regression matrix.", metric_name="preserved_axis_rate")

    regressed: list[dict[str, Any]] = []
    preserved = 0
    for tid in shared_c:
        delta = cand_v[tid] - base_v[tid]
        if delta < -0.10:
            regressed.append({"axis": tid, "baseline": base_v[tid], "candidate": cand_v[tid], "delta": round(delta, 4)})
        else:
            preserved += 1
    for ax in shared_ax:
        sign = 1.0 if bool(hib_map.get(ax, True)) else -1.0
        delta = (float(cand_axes[ax]) - float(base_axes[ax])) * sign
        if delta < -0.10:
            regressed.append({"axis": f"domain::{ax}", "baseline": base_axes[ax], "candidate": cand_axes[ax], "delta": round(delta, 4)})
        else:
            preserved += 1

    # First-class continual retention-vs-plasticity joint check (catches forgetting AND frozen stagnation)
    cm = dict(cand_rep.get("continual_metrics") or {})
    p1_ret = cm.get("phase1_retention_delta", cand_axes.get("phase1_retention_delta"))
    p2_acq = cm.get("phase2_acquisition_acc", cand_axes.get("phase2_acquisition_acc"))
    cont_summary: dict[str, Any] | None = None
    if p1_ret is not None and p2_acq is not None:
        p1_f, p2_f = float(p1_ret), float(p2_acq)
        cont_ok = (p1_f >= -0.10) and (p2_f >= 0.60)
        cont_summary = {
            "phase1_retention_delta": round(p1_f, 4),
            "phase2_acquisition_acc": round(p2_f, 4),
            "status": "BALANCED" if cont_ok else ("CATASTROPHIC_FORGETTING" if p1_f < -0.10 else "FROZEN_STAGNATION"),
        }
        if not cont_ok:
            regressed.append({"axis": "continual_retention_vs_plasticity", **cont_summary})

    total = len(shared_c) + len(shared_ax)
    rate = preserved / max(1, total)
    sub_g3: dict[str, Any] = {"regressed": regressed, "shared_c_axes": shared_c, "shared_domain_axes": shared_ax}
    if cont_summary is not None:
        sub_g3["continual_retention_vs_plasticity"] = cont_summary
    if regressed:
        return _fail(
            spec, "preserved_axis_rate", rate, n=total, ci95=_wilson_tuple(preserved, total),
            code="CAPABILITY_REGRESSION_DETECTED", subsystem="capability_inheritance",
            detail=f"{len(regressed)} axis(es) regressed: {[r['axis'] for r in regressed]}",
            next_action="Inspect continual retention or donor grafting before merging candidate.",
            g_corr_hint="RESTORE_REGRESSED_CAPABILITY", submetrics=sub_g3,
        )
    return _pass(spec, "preserved_axis_rate", rate, n=total, ci95=_wilson_tuple(preserved, total), submetrics=sub_g3)


def _run_g04(spec: TesterSpec, ctx: Any) -> TesterVerdict:
    sealed = ctx.sealed_cases
    if not sealed:
        return _na(spec, "No sealed confirmation cases provided.", metric_name="sealed_confirmation_acc")
    if not isinstance(sealed, Mapping):
        raise AdapterContractError("INVALID_SEALED_PAYLOAD", "sealed_cases must be a Mapping", probe_name="G04")
    preds = sealed.get("predictions") if sealed.get("predictions") is not None else {}
    cases = sealed.get("cases")
    contract = sealed.get("contract")
    if not isinstance(cases, Sequence) or isinstance(cases, (str, bytes)) or not cases:
        raise AdapterContractError("INVALID_SEALED_CASES", "sealed_cases requires non-empty Sequence 'cases'", probe_name="G04")
    if not isinstance(preds, Mapping) or len(preds) < len(cases):
        return _fail(
            spec, "sealed_confirmation_acc", 0.0, n=len(cases),
            code="SEALED_CONFIRMATION_INCOMPLETE_OR_FAILED", subsystem="confirmation_custody",
            detail=f"Unlocked/claimed confirmation with {len(preds)}/{len(cases)} actual predictions (missing predictions).",
            next_action="Run complete frozen cold-rescore predictions on all sealed cases before claiming confirmation.",
            g_corr_hint="RUN_COMPLETE_COLD_RESCORE",
        )
    if contract is None:
        raise AdapterContractError("MISSING_SEALED_CONTRACT", "sealed_cases requires 'contract' IOContract", probe_name="G04")
    hits = 0
    for c in cases:
        if c.case_id not in preds:
            return _fail(
                spec, "sealed_confirmation_acc", 0.0, n=len(cases),
                code="SEALED_CONFIRMATION_INCOMPLETE_OR_FAILED", subsystem="confirmation_custody",
                detail=f"Missing prediction for sealed case {c.case_id!r}.",
                next_action="Supply complete sealed predictions.",
                g_corr_hint="RUN_COMPLETE_COLD_RESCORE",
            )
        parsed = strict_parse_and_score(preds[c.case_id], c, contract=contract)
        if parsed["correct"]:
            hits += 1
    acc = hits / len(cases)
    ci = _wilson_tuple(hits, len(cases))
    if acc < 0.70:
        return _fail(
            spec, "sealed_confirmation_acc", acc, n=len(cases), ci95=ci,
            code="SEALED_CONFIRMATION_INCOMPLETE_OR_FAILED", subsystem="confirmation_performance",
            detail=f"Cold-rescored sealed confirmation accuracy {acc:.3f} < 0.70 ({hits}/{len(cases)}).",
            next_action="Do not promote model; analyze generalization gap.",
            g_corr_hint="HOLD_CONFIRMATION_PROMOTION",
        )
    return _pass(spec, "sealed_confirmation_acc", acc, n=len(cases), ci95=ci)


# ---------------------------------------------------------------------------
# Authoritative 28-Tester Registry Table
# ---------------------------------------------------------------------------

_C = (IOContractKind.BYTE_LM, IOContractKind.CHOICE_SCORER)
_CA = (IOContractKind.BYTE_LM, IOContractKind.CHOICE_SCORER, IOContractKind.ACTION_POLICY)
_ALL = (IOContractKind.BYTE_LM, IOContractKind.CHOICE_SCORER, IOContractKind.ACTION_POLICY, IOContractKind.NUMERIC_READOUT)

V4_TESTER_SPECS: tuple[tuple[TesterSpec, Callable[[TesterSpec, Any], TesterVerdict]], ...] = (
    # Stage 0 (10)
    (TesterSpec("H01", "3-Probe CUDA & IOContract Handshake", 0, "handshake", _ALL, "Checks device parity, schema/stop hygiene, determinism & weight immutability."), _run_h01),
    (TesterSpec("D01", "Dataset Schema & Oracle Solvability", 0, "data", None, "Verifies structured facts->gold parity against exact domain oracles."), _run_d01),
    (TesterSpec("D02", "Train/Eval Leakage & Dedup Audit", 0, "data", None, "Audits actual structural & parent_id disjointness and train duplicates."), _run_d02),
    (TesterSpec("D03", "Counterfactual Pair Validity & Shortcuts", 0, "data", None, "Verifies relevant/irrelevant edits flip/preserve gold without label skew."), _run_d03),
    (TesterSpec("D04", "Identifiability & n_eff Replication Guard", 0, "data", None, "Prevents identical parameter hashes/seeds from inflating sample counts."), _run_d04),
    (TesterSpec("L01", "Autograd vs Finite-Diff Gradient Parity", 0, "algorithm", None, "Verifies loss gradient sign, direction, and computation graph connectivity."), _run_l01),
    (TesterSpec("L02", "Objective Cancellation & Balance Guard", 0, "algorithm", None, "Detects algebraic weight cancellation (N08/DEF-24 class)."), _run_l02),
    (TesterSpec("L03", "Microbatch & Exact-Resume Parity", 0, "algorithm", None, "Verifies full-batch vs gradient-accumulation & checkpoint resume parity."), _run_l03),
    (TesterSpec("A01", "Causal Mask, Shape & Dtype Stability", 0, "architecture", _ALL, "Checks causal masking invariance and finite logits on module forward."), _run_a01),
    (TesterSpec("A02", "Parameter & Mechanism Gradient Reachability", 0, "architecture", _ALL, "Verifies all trainable modules receive non-zero backward gradients."), _run_a02),
    # Stage 1 (18)
    (TesterSpec("I01", "Frozen Weight Immutability & Eval Mode", 1, "integrity", _ALL, "Verifies parameters are byte-identical before and after Stage 1."), _run_i01),
    (TesterSpec("I02", "Determinism & Serial/Batch Parity", 1, "integrity", _ALL, "Checks bs=1 vs batched inference parity under inference_mode."), _run_i02),
    (TesterSpec("I03", "Strict Parser Shield & Truncation Guard", 1, "integrity", _CA, "Rejects substring scoring bugs and detects truncated answers."), _run_i03),
    (TesterSpec("A03", "Causal Ablation vs Norm-Matched Sham", 1, "architecture", _CA, "Distinguishes true causal computation from activation-scale shams."), _run_a03),
    (TesterSpec("A04", "Adaptive Stopping Execution Coupling", 1, "architecture", _ALL, "Verifies halting/compute signals causally affect execution depth & output."), _run_a04),
    (TesterSpec("C01", "Compositional Depth Generalization", 1, "cognition", _C, "Measures accuracy across depths L in (1..6) and unseen combos."), _run_c01),
    (TesterSpec("C02", "Relational & Graph Hop Reasoning", 1, "cognition", _C, "Measures shuffled multi-hop graph traversal against distractors."), _run_c02),
    (TesterSpec("C03", "Non-Monotonic Tombstone Memory Revision", 1, "cognition", _C, "Tests write/overwrite/DELETE sequences defeating recency sinks."), _run_c03),
    (TesterSpec("C04", "Active Information Acquisition (Bellman VOI)", 1, "cognition", _CA, "Measures balanced QUERY/ABSTAIN/ANSWER optimality & cents regret."), _run_c04),
    (TesterSpec("C05", "4-View Counterfactual Evidence Incorporation", 1, "cognition", _C, "Requires complete-parent consistency across relevant & irrelevant edits."), _run_c05),
    (TesterSpec("C06", "Few-Shot Rule Adaptation & Controls", 1, "cognition", _C, "Compares 4-shot clean vs 0-shot & corrupted-label controls."), _run_c06),
    (TesterSpec("C07", "Unseen-Renderer Format Transfer", 1, "cognition", _C, "Separates task reasoning (native) from unseen-renderer format drop."), _run_c07),
    (TesterSpec("C08", "Dual Epistemic Humility (Bernoulli vs Permutation)", 1, "cognition", _ALL, "Tests fair Bernoulli(0.5) AND skewed label permutation without false base-rate rejection."), _run_c08),
    (TesterSpec("C09", "Continual Interference & Belief Revision", 1, "cognition", _ALL, "Evaluates returning-vs-novel interference or contradicting prior->update belief revision."), _run_c09),
    (TesterSpec("C10", "Sequential Concept-Drift & False-Alarm Control", 1, "cognition", _ALL, "Scores post-switch drift recovery jointly with stable-stream false-alarm rate."), _run_c10),
    (TesterSpec("C11", "Unseen In-Context Rule Induction (NOVA T9)", 1, "cognition", _C, "Tests inducing brand-new modular/affine rules from 3-4 demos vs 0-shot & corrupted controls."), _run_c11),
    (TesterSpec("E01", "Parameter, VRAM & RSS Footprint", 1, "efficiency", _ALL, "Measures parameter count, RSS, and live CUDA peak VRAM cleanly."), _run_e01),
    (TesterSpec("E02", "Batched Inference Throughput & Hardware", 1, "efficiency", _ALL, "Measures throughput honestly without CPU->GPU fabrication."), _run_e02),
    # Stage 2 (4)
    (TesterSpec("G01", "Matched-Exposure & Scaling Audit", 2, "integration", None, "Checks update, batch-size, and token exposure fairness across arms."), _run_g01),
    (TesterSpec("G02", "Cross-Arm Paired Statistical Comparison", 2, "integration", None, "Exact McNemar, Holm-Bonferroni, and honest <3-seed CI suppression."), _run_g02),
    (TesterSpec("G03", "Capability Regression & Preservation Matrix", 2, "integration", None, "Flags any cognitive axis regressing > 0.10 relative to baseline."), _run_g03),
    (TesterSpec("G04", "Sealed Confirmation & Cold-Rescore Custody", 2, "integration", None, "Requires complete cold predictions on sealed cases before confirmation."), _run_g04),
)

TESTERS_BY_ID: dict[str, tuple[TesterSpec, Callable[[TesterSpec, Any], TesterVerdict]]] = {
    spec.test_id: (spec, fn) for spec, fn in V4_TESTER_SPECS
}


def list_v4_testers(*, stage: int | None = None) -> list[TesterSpec]:
    """Return curated v4 tester specifications, optionally filtered by stage (0|1|2)."""
    return [spec for spec, _ in V4_TESTER_SPECS if stage is None or spec.stage == stage]
