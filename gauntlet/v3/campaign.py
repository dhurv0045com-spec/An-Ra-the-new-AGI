"""GAUNTLET v3.0 Knowledge Extraction Campaign Orchestrator, Caching & Multi-Level Reporting."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

from gauntlet.adapters.base import PredictionOutput, score_case_prediction
from gauntlet.contracts import (
    GAUNTLET_ENGINE_VERSION,
    GAUNTLET_VERSION,
    MeasurementStatus,
    SCORER_VERSION,
    canonical_sha256,
    serialize_json,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
from .adapters import qualify_and_hydrate_checkpoint
from .atlas import (
    ModelResearchAtlas,
    build_capability_inheritance_registry,
    build_cross_generation_matrix,
)
from .benchmarks import (
    V3_BENCHMARK_VERSION,
    build_compositional_depth_ladder,
    build_v3_fresh_decision_panel,
    evaluate_engineered_decision_baselines,
    score_decision_predictions,
)
from .causal import localize_earliest_failure, run_numeric_branch_intervention
from .custody import inspect_checkpoint_archive, merge_inventories
from .failures import ClaimLedger, detect_failure_signatures
from .knowledge import extract_campaign_knowledge
from .profiles import assemble_18_axis_profile, compute_pareto_frontier, make_axis_measurement


SUPPORTED_CAMPAIGN_MODES: tuple[str, ...] = (
    "full",
    "inventory",
    "qualify",
    "screen",
    "benchmark",
    "deep_diagnostics",
    "historical_compare",
    "report",
    "resume",
)


def _select_representative_cohort(
    unique_records: Sequence[Mapping[str, Any]],
    max_eval_models: int,
    model_selector: Callable[[Mapping[str, Any]], bool] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically select matched multi-generation cohorts (preserving paired seeds) up to max_eval_models."""
    eligible = [dict(r) for r in unique_records if model_selector is None or model_selector(r)]
    if max_eval_models <= 0 or len(eligible) <= max_eval_models:
        return eligible, []

    chosen_ids: list[str] = []
    chosen_map: dict[str, dict[str, Any]] = {}

    def _pick(rec: Mapping[str, Any]) -> None:
        cid = str(rec["checkpoint_id"])
        if cid not in chosen_map and len(chosen_ids) < max_eval_models:
            chosen_ids.append(cid)
            chosen_map[cid] = dict(rec)

    # 1) Match common seed across V9.1 core treatments so paired statistical tests always have shared seeds
    v91 = [r for r in eligible if r.get("generation") == "V9.1"]
    core_trts = ("core:raw", "core:byte_value", "core:value", "core:numeric", "core:sham", "core:paired")
    seed_sets = [
        {r.get("seed") for r in v91 if r.get("treatment") == t and r.get("seed") is not None}
        for t in ("core:raw", "core:byte_value", "core:value", "core:numeric")
    ]
    common_seeds = sorted(set.intersection(*seed_sets)) if all(seed_sets) else []
    anchor_seed = common_seeds[0] if common_seeds else None

    for t in core_trts:
        matches = [r for r in v91 if r.get("treatment") == t and (anchor_seed is None or r.get("seed") == anchor_seed)]
        if not matches:
            matches = [r for r in v91 if r.get("treatment") == t]
        if matches:
            matches.sort(key=lambda x: (str(x.get("seed")), str(x.get("checkpoint_id"))))
            _pick(matches[0])

    for t in ("rep1:value", "rep1:numeric"):
        matches = [r for r in v91 if r.get("treatment") == t]
        if matches:
            matches.sort(key=lambda x: (str(x.get("seed")), str(x.get("checkpoint_id"))))
            _pick(matches[0])

    # 2) V9 diverse stages/modes
    v9 = [r for r in eligible if r.get("generation") == "V9"]
    for prefix in ("A-full-S1", "A-free-S1", "B-full-S20", "A-legacy", "A-sham"):
        matches = [r for r in v9 if prefix in str(r.get("checkpoint_id", "")) or prefix in str(r.get("treatment", ""))]
        if matches:
            matches.sort(key=lambda x: str(x["checkpoint_id"]))
            _pick(matches[0])

    # 3) X9A high-value architectural cohorts
    x9a = [r for r in eligible if r.get("generation") == "X9A"]
    for tag in ("A01", "A02", "A05", "A13", "A15"):
        matches = [r for r in x9a if tag in str(r.get("checkpoint_id", ""))]
        if matches:
            matches.sort(key=lambda x: str(x["checkpoint_id"]))
            _pick(matches[0])
            shams = [m for m in matches if "sham" in str(m.get("checkpoint_id", "")).lower()]
            if shams:
                _pick(shams[0])

    # 4) Fill remaining slots round-robin across generations
    idx = 0
    pools = [v91, v9, x9a, [r for r in eligible if r.get("generation") not in ("V9.1", "V9", "X9A")]]
    while len(chosen_ids) < max_eval_models and any(pools):
        progressed = False
        for pool in pools:
            while pool and str(pool[0]["checkpoint_id"]) in chosen_map:
                pool.pop(0)
            if pool and len(chosen_ids) < max_eval_models:
                _pick(pool.pop(0))
                progressed = True
        if not progressed:
            break
        idx += 1

    deferred = [r for r in eligible if str(r["checkpoint_id"]) not in chosen_map]
    return [chosen_map[cid] for cid in chosen_ids], deferred


def _build_profile_from_eval(
    *,
    record: Mapping[str, Any],
    qual: Mapping[str, Any],
    decision_scores: Mapping[str, Any] | None,
    comp_scores: Mapping[str, Any] | None,
    causal_res: Mapping[str, Any] | None,
    elapsed_s: float,
) -> dict[str, Any]:
    """Assemble strict 18-axis profile preserving unsupported/unmeasured gaps cleanly."""
    measurements: dict[str, dict[str, Any]] = {}
    ver = V3_BENCHMARK_VERSION
    is_byte_lm = "byte_generation" in qual.get("supported_interfaces", ())

    if decision_scores and decision_scores.get("n", 0) > 0:
        n = int(decision_scores["n"])
        joint = float(decision_scores["joint_accuracy"])
        single = float(decision_scores["single_action_accuracy"])
        flip = decision_scores.get("format_flip_rate")
        q_rec = decision_scores.get("query_recall")
        a_rec = decision_scores.get("abstain_recall")
        mean_reg = float(decision_scores.get("mean_regret_cents", 0.0))

        measurements["evidence_incorporation"] = make_axis_measurement(
            "evidence_incorporation",
            status=MeasurementStatus.MEASURED,
            value=round(joint, 6),
            metric_definition="Paired counterfactual crossing-fee joint action accuracy on v3_decision_fresh_v1",
            evaluation_version=ver,
            sample_size=int(decision_scores.get("joint_parents", n // 2)),
            coverage=1.0,
            limitations=("Decision 4-action prompt sensitivity evaluated via zero-shot logit ranking.",),
        )
        measurements["metacognition"] = make_axis_measurement(
            "metacognition",
            status=MeasurementStatus.MEASURED,
            value=round(float(q_rec if q_rec is not None else single), 6),
            metric_definition="Step-1 optimal QUERY recall & abstention discrimination on v3_decision_fresh_v1 (note: single-step, not Step-2 revision)",
            evaluation_version=ver,
            sample_size=n,
            coverage=0.5,
            limitations=("Closed-loop Step-2 post-observation update evaluated separately on generative checkpoints.",),
        )
        cal_val = max(0.0, 1.0 - min(1.0, mean_reg / 200.0))
        measurements["calibration"] = make_axis_measurement(
            "calibration",
            status=MeasurementStatus.MEASURED,
            value=round(cal_val, 6),
            metric_definition="1 - min(1, mean_regret_cents / 200.0) relative to exact rational Bellman EV",
            evaluation_version=ver,
            sample_size=n,
            coverage=1.0,
        )
        if flip is not None:
            rob = max(0.0, 1.0 - float(flip))
            measurements["representation_invariance"] = make_axis_measurement(
                "representation_invariance",
                status=MeasurementStatus.MEASURED,
                value=round(rob, 6),
                metric_definition="1 - format_flip_rate across decimal padding and complement phrasing",
                evaluation_version=ver,
                sample_size=n,
                coverage=1.0,
            )
            measurements["robustness"] = make_axis_measurement(
                "robustness",
                status=MeasurementStatus.MEASURED,
                value=round(rob, 6),
                metric_definition="Surface invariant decision consistency rate",
                evaluation_version=ver,
                sample_size=n,
                coverage=1.0,
            )
        p_cnt = record.get("parameter_count") or qual.get("parameter_count")
        if p_cnt:
            pe = joint / max(1e-6, float(p_cnt) / 1e6)
            measurements["parameter_efficiency"] = make_axis_measurement(
                "parameter_efficiency",
                status=MeasurementStatus.MEASURED,
                value=round(pe, 6),
                metric_definition="v3_decision_fresh_v1 joint_accuracy per million parameters",
                evaluation_version=ver,
                sample_size=n,
                coverage=1.0,
            )
        measurements["computational_efficiency"] = make_axis_measurement(
            "computational_efficiency",
            status=MeasurementStatus.MEASURED,
            value=round(n / max(1e-4, elapsed_s), 3),
            metric_definition="Evaluated prompts per CPU second on fresh decision suite",
            evaluation_version=ver,
            sample_size=n,
            resource_budget={"elapsed_seconds": round(elapsed_s, 4)},
            coverage=1.0,
        )

    if comp_scores and comp_scores.get("total", 0) > 0:
        measurements["compositional_reasoning"] = make_axis_measurement(
            "compositional_reasoning",
            status=MeasurementStatus.MEASURED,
            value=round(float(comp_scores["overall_accuracy"]), 6),
            metric_definition="Strict typed exact-parse accuracy across v3_comp_reuse_ladder_v1 depths L1..L4",
            evaluation_version=ver,
            sample_size=int(comp_scores["total"]),
            coverage=1.0,
        )
        by_depth = comp_scores.get("by_depth", {})
        if "L1" in by_depth:
            measurements["primitive_computation"] = make_axis_measurement(
                "primitive_computation",
                status=MeasurementStatus.MEASURED,
                value=round(float(by_depth["L1"]), 6),
                metric_definition="Depth-1 single-operator exact execution accuracy",
                evaluation_version=ver,
                sample_size=int(comp_scores.get("cases_per_depth", 4)),
                coverage=1.0,
            )
    elif not is_byte_lm:
        for ax in ("primitive_computation", "compositional_reasoning"):
            measurements[ax] = make_axis_measurement(
                ax,
                status=MeasurementStatus.UNSUPPORTED,
                value=None,
                metric_definition="Requires open-ended byte generation head (checkpoint only exposes 4-action decision head)",
                evaluation_version=ver,
                limitations=("4-action decision head cannot emit open integer values.",),
            )

    if causal_res and causal_res.get("status") == "MEASURED":
        measurements["internal_computation"] = make_axis_measurement(
            "internal_computation",
            status=MeasurementStatus.MEASURED,
            value=round(abs(float(causal_res.get("joint_drop_under_mute", 0.0))), 6),
            metric_definition="Absolute joint accuracy drop under numeric branch muting intervention (with norm-matched sham control)",
            evaluation_version=ver,
            sample_size=int(decision_scores.get("joint_parents", 0)) if decision_scores else 0,
            coverage=1.0,
            limitations=(str(causal_res.get("caveat", "")),),
        )

    diff_curves = {}
    if comp_scores and comp_scores.get("by_depth"):
        diff_curves["compositional_depth_ladder"] = comp_scores["by_depth"]
        diff_curves["self_vs_mixed"] = comp_scores.get("by_mode", {})
    if decision_scores and decision_scores.get("seen_stake_accuracy") is not None:
        diff_curves["seen_vs_unseen_stakes"] = {
            "seen": decision_scores.get("seen_stake_accuracy"),
            "unseen": decision_scores.get("unseen_stake_accuracy"),
            "drop": decision_scores.get("seen_vs_unseen_stake_drop"),
        }

    return assemble_18_axis_profile(
        subject_id=str(record["checkpoint_id"]),
        generation=str(record.get("generation", "Unknown")),
        parameter_sha256=qual.get("parameter_sha256") or record.get("parameter_sha256"),
        measurements=measurements,
        difficulty_curves=diff_curves,
        resources={
            "parameter_count": qual.get("parameter_count") or record.get("parameter_count"),
            "cpu_seconds": round(elapsed_s, 4),
            "updates": record.get("updates"),
        },
        metadata={
            "treatment": record.get("treatment"),
            "scale": qual.get("scale") or record.get("scale"),
            "seed": qual.get("seed") if qual.get("seed") is not None else record.get("seed"),
            "adapter_class": qual.get("adapter_class"),
        },
    )


def _format_heatmap(evaluated_models: Sequence[Mapping[str, Any]]) -> str:
    hdr = f"{'Checkpoint ID':<42} | {'Gen':<5} | {'Joint':>6} | {'Single':>6} | {'Regret':>7} | {'Flip':>6} | {'Comp':>6} | {'Time(s)':>7}"
    lines = [hdr, "-" * len(hdr)]
    for m in evaluated_models:
        ds = m.get("decision_scores") or {}
        cs = m.get("comp_ladder_scores") or {}
        j = f"{ds['joint_accuracy']:.3f}" if ds.get("joint_accuracy") is not None else "  N/A "
        s = f"{ds['single_action_accuracy']:.3f}" if ds.get("single_action_accuracy") is not None else "  N/A "
        r = f"{ds['mean_regret_cents']:.2f}" if ds.get("mean_regret_cents") is not None else "   N/A "
        fl = f"{ds['format_flip_rate']:.3f}" if ds.get("format_flip_rate") is not None else "  N/A "
        cp = f"{cs['overall_accuracy']:.3f}" if cs.get("overall_accuracy") is not None else "  N/A "
        tm = f"{m.get('cpu_seconds', 0.0):.2f}"
        lines.append(f"{str(m['checkpoint_id'])[:42]:<42} | {str(m['generation'])[:5]:<5} | {j:>6} | {s:>6} | {r:>7} | {fl:>6} | {cp:>6} | {tm:>7}")
    return "\n".join(lines) + "\n"


def _render_owner_summary(
    *,
    campaign_id: str,
    inv: Mapping[str, Any],
    evaluated: Sequence[Mapping[str, Any]],
    baselines: Mapping[str, Any],
    findings_payload: Mapping[str, Any],
    obligations_cnt: int,
    elapsed_s: float,
) -> str:
    best_dec = max(
        (m for m in evaluated if m.get("decision_scores", {}).get("joint_accuracy") is not None),
        key=lambda x: (x["decision_scores"]["joint_accuracy"], -x["decision_scores"]["mean_regret_cents"]),
        default=None,
    )
    lines = [
        f"# GAUNTLET v{GAUNTLET_ENGINE_VERSION} Knowledge Extraction — Owner Summary",
        "",
        f"- **Campaign ID:** `{campaign_id}`",
        f"- **Total Artifacts Audited:** `{inv.get('total_checkpoints', 0)}` across `{list(inv.get('by_generation', {}).keys())}`",
        f"- **Distinct Parameter Hashes:** `{inv.get('distinct_parameter_hashes', 0)}` (`{inv.get('duplicate_weight_checkpoints', 0)}` exact duplicate artifacts deduplicated by canonical SHA-256)",
        f"- **Models Directly Hydrated & Benchmarked (Zero New Training):** `{len(evaluated)}` in `{elapsed_s:.2f}s`",
        f"- **Remaining Deferred Obligations Tracked Honestly:** `{obligations_cnt}` (never silently coerced to zero)",
        "",
        "## Engineered & Exact Baselines on `v3_decision_fresh_v1` (Disjoint Unseen Stakes)",
        "",
    ]
    for bname, bm in baselines.items():
        lines.append(
            f"- `{bname}`: joint=`{bm.get('joint_accuracy', 0.0):.3f}`, single=`{bm.get('single_action_accuracy', 0.0):.3f}`, mean_regret=`{bm.get('mean_regret_cents', 0.0):.2f}` cents"
        )
    lines.extend(["", "## Key Evaluated Checkpoint Highlights", ""])
    if best_dec:
        ds = best_dec["decision_scores"]
        lines.append(
            f"- **Top Fresh-Panel Decision Checkpoint in Cohort:** `{best_dec['checkpoint_id']}` (`{best_dec['generation']}` / `{best_dec['treatment']}`) -> joint=`{ds['joint_accuracy']:.3f}`, single=`{ds['single_action_accuracy']:.3f}`, regret=`{ds['mean_regret_cents']:.2f}` cents, format_flip=`{ds.get('format_flip_rate')}`"
        )
    lines.extend(["", "## Key Scientific Findings", ""])
    for f in findings_payload.get("findings", ()):
        lines.append(f"- **[{f['finding_id']} | {f['evidence_level']} | conf={f['confidence']}]** {f['claim']}")
        if f.get("tradeoffs"):
            for t in f["tradeoffs"]:
                lines.append(f"  - *Trade-off:* {t}")
    lines.extend(["", "## Next Recommended Action", ""])
    for rec in findings_payload.get("recommendations", {}).get("Elendril", ()):
        lines.append(f"- {rec}")
    return "\n".join(lines) + "\n"


def _render_scientific_report(
    *,
    campaign_id: str,
    inv: Mapping[str, Any],
    evaluated: Sequence[Mapping[str, Any]],
    pareto: Mapping[str, Any],
    cross_gen: Mapping[str, Any],
    findings_payload: Mapping[str, Any],
    claim_ledger: Sequence[Mapping[str, Any]],
    heatmap: str,
) -> str:
    lines = [
        f"# GAUNTLET v{GAUNTLET_ENGINE_VERSION} Scientific Extraction Report (`{campaign_id}`)",
        "",
        "## 1. Benchmark & Evaluation Independence Contract",
        f"- **Engine Version:** `{GAUNTLET_ENGINE_VERSION}` | **Core Interface Contract:** `{GAUNTLET_VERSION}` | **Scorer:** `{SCORER_VERSION}`",
        f"- **Anchor Benchmark:** `{V3_BENCHMARK_VERSION}` (`v3_decision_fresh_v1` unseen stakes `(70, 110, 165, 230, 380)` cents + 4-view format transformations + seen diagnostic contrast + `v3_comp_reuse_ladder_v1`).",
        f"- **Audited Generations:** `{serialize_json(inv.get('by_generation', {}))}`",
        "",
        "## 2. Capability & Decision Performance Table",
        "```text",
        heatmap.rstrip(),
        "```",
        "",
        "## 3. Resource-Capability Pareto Frontier",
        f"- Frontier checkpoints (`{len(pareto.get('pareto_frontier_ids', []))}`): `{pareto.get('pareto_frontier_ids', [])}`",
        f"- Dominated checkpoints (`{len(pareto.get('dominated_ids', []))}`): `{pareto.get('dominated_ids', [])}`",
        "",
        "## 4. Cross-Generation Matrix & Regressions",
        f"- Live matrix rows: `{len(cross_gen.get('live_generation_matrix', []))}`",
        f"- Regression checks computed: `{len(cross_gen.get('capability_regressions', []))}`",
        "",
        "## 5. Append-Only Claim & Revocation Ledger",
    ]
    for cl in claim_ledger:
        lines.append(f"- `{cl['claim_id']}` -> **{cl['state']}**: {cl['statement']}")
    lines.extend(["", "## 6. Findings & Evidence Levels"])
    for f in findings_payload.get("findings", ()):
        lines.append(f"### {f['finding_id']} ({f['evidence_level']}, confidence={f['confidence']})")
        lines.append(f"- **Claim:** {f['claim']}")
        lines.append(f"- **Control:** {f['relevant_control']}")
        lines.append(f"- **Falsification:** {'; '.join(f.get('falsification_conditions', ()))}")
        lines.append(f"- **Next:** {f['recommended_next_investigation']}")
    return "\n".join(lines) + "\n"


def _render_agent_handoffs(findings_payload: Mapping[str, Any], cap_reg: Mapping[str, Any]) -> str:
    recs = findings_payload.get("recommendations", {})
    lines = ["# GAUNTLET v3.0 Multi-Agent Scientific Handoffs", ""]
    for agent_name in ("Elendril", "HEXCORE", "Palantiri"):
        lines.append(f"## Handoff to {agent_name}")
        for item in recs.get(agent_name, ()):
            lines.append(f"- {item}")
        lines.append("")
    lines.append("## Transferable Capability Registry Summary")
    for entry in cap_reg.get("entries", ()):
        lines.append(f"- `{entry['capability_id']}` (**{entry['status']}**): {entry['mechanism']} — {entry['integration_recommendation']}")
    return "\n".join(lines) + "\n"


def run_knowledge_extraction_campaign(
    archives: Sequence[str | Path],
    *,
    out_dir: str | Path,
    mode: str = "full",
    max_eval_models: int = 16,
    model_selector: Callable[[Mapping[str, Any]], bool] | None = None,
    cache_dir: str | Path = ".gauntlet_cache/v3_extract",
    resume: bool = True,
    pairs_per_stake: int = 6,
    time_budget_s: float = 300.0,
    atlas_path: str | Path | None = None,
    campaign_id: str | None = None,
) -> dict[str, Any]:
    """Execute staged frozen Knowledge Extraction across archives/dirs and emit all 13 JSON deliverables + reports."""
    if mode not in SUPPORTED_CAMPAIGN_MODES:
        raise ValueError(f"Unsupported extraction mode {mode!r}; expected one of {SUPPORTED_CAMPAIGN_MODES}")

    t_start = time.perf_counter()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    cache_p = Path(cache_dir)
    cache_p.mkdir(parents=True, exist_ok=True)
    cid_str = campaign_id or f"gauntlet-v3-{canonical_sha256([str(a) for a in archives])[:10]}"

    # Stage 0: Inventory & Parameter Deduplication (cache per archive path+size+mtime when resume=True)
    inv_list: list[dict[str, Any]] = []
    for a in archives:
        ap = Path(a)
        inv_entry = None
        if resume and ap.exists():
            st = ap.stat()
            inv_key = canonical_sha256({"path": str(ap.resolve()), "size": st.st_size, "mtime_ns": st.st_mtime_ns})
            inv_cf = cache_p / f"inv_{inv_key}.json"
            if inv_cf.exists():
                try:
                    inv_entry = json.loads(inv_cf.read_text(encoding="utf-8"))
                except Exception:
                    inv_entry = None
            if inv_entry is None:
                inv_entry = inspect_checkpoint_archive(a, include_slot_states=False)
                inv_cf.write_text(serialize_json(inv_entry), encoding="utf-8")
        else:
            inv_entry = inspect_checkpoint_archive(a, include_slot_states=False)
        inv_list.append(inv_entry)
    merged_inv = merge_inventories(inv_list)
    all_records = merged_inv["records"]
    unique_records = [r for r in all_records if r.get("duplicate_of_checkpoint_id") is None]
    duplicate_records = [r for r in all_records if r.get("duplicate_of_checkpoint_id") is not None]

    (out_p / "MODEL_INVENTORY.json").write_text(serialize_json(merged_inv), encoding="utf-8")

    # Stage 1: Representative Selection & Obligations Tracking
    selected, deferred = _select_representative_cohort(
        unique_records,
        max_eval_models=0 if mode == "inventory" else max_eval_models,
        model_selector=model_selector,
    )
    if mode == "inventory":
        selected = []
        deferred = list(unique_records)

    # Benchmark Panels & Exact Engineered Baselines
    fresh_panel = build_v3_fresh_decision_panel(pairs_per_stake=pairs_per_stake)
    baselines = evaluate_engineered_decision_baselines(fresh_panel["cases"])
    comp_panel = build_compositional_depth_ladder(depths=(1, 2, 3, 4), cases_per_depth=4)
    bench_manifest = {
        "schema": "gauntlet-benchmark-manifest-v3",
        "engine_version": GAUNTLET_ENGINE_VERSION,
        "core_interface_version": GAUNTLET_VERSION,
        "scorer_version": SCORER_VERSION,
        "benchmark_version": V3_BENCHMARK_VERSION,
        "decision_panel": {
            "panel_id": fresh_panel["panel_id"],
            "digest": fresh_panel["digest"],
            "n_cases": len(fresh_panel["cases"]),
            "n_format_cases": len(fresh_panel["format_cases"]),
            "unseen_stakes_cents": fresh_panel["unseen_stakes_cents"],
        },
        "compositional_panel": {
            "panel_id": comp_panel.panel_id,
            "digest": comp_panel.panel_digest,
            "n_cases": len(comp_panel.cases),
        },
        "engineered_baselines": baselines,
    }
    (out_p / "BENCHMARK_MANIFEST.json").write_text(serialize_json(bench_manifest), encoding="utf-8")

    # Stage 2-4: Qualify, Cache-Aware Inference, Causal Intervention & Diagnostics
    qualifications: list[dict[str, Any]] = []
    evaluated_models: list[dict[str, Any]] = []
    profiles: list[dict[str, Any]] = []
    receipts: list[dict[str, Any]] = []
    causal_evidence: list[dict[str, Any]] = []
    failure_events: list[dict[str, Any]] = []
    obligations: list[dict[str, Any]] = []

    run_inference = mode in ("full", "screen", "benchmark", "deep_diagnostics", "historical_compare", "report", "resume")
    run_deep = mode in ("full", "deep_diagnostics", "historical_compare", "report", "resume")

    prompts = [str(c["prompt"]) for c in fresh_panel["cases"]]
    fmt_prompts = [str(fc["prompt"]) for fc in fresh_panel["format_cases"]]
    comp_prompts = [c.public_prompt for c in comp_panel.cases]

    for rec in selected:
        elapsed_total = time.perf_counter() - t_start
        if run_inference and elapsed_total > float(time_budget_s):
            obligations.append(
                {
                    "checkpoint_id": rec["checkpoint_id"],
                    "generation": rec["generation"],
                    "status": MeasurementStatus.NOT_EVALUATED.value,
                    "reason": "time_budget_exhausted",
                    "parameter_sha256": rec.get("parameter_sha256"),
                }
            )
            continue

        hydrate = bool(run_inference)
        t_m0 = time.perf_counter()
        qual_rec, adapter = qualify_and_hydrate_checkpoint(rec, hydrate_weights=hydrate)
        qdict = qual_rec.to_dict()
        qualifications.append(qdict)

        if not run_inference or adapter is None:
            if qual_rec.qualification_status in ("INCOMPATIBLE", "BLOCKED", "HISTORICAL_EVIDENCE_ONLY"):
                obligations.append(
                    {
                        "checkpoint_id": rec["checkpoint_id"],
                        "generation": rec["generation"],
                        "status": qual_rec.qualification_status,
                        "reason": qual_rec.load_error or "Not hydrated in current mode",
                        "parameter_sha256": qual_rec.parameter_sha256,
                    }
                )
            continue

        cache_key = canonical_sha256(
            {
                "parameter_sha256": qual_rec.parameter_sha256,
                "adapter_class": qual_rec.adapter_class,
                "decision_digest": fresh_panel["digest"],
                "comp_digest": comp_panel.panel_digest if hasattr(adapter, "generate_text_batch") else None,
                "run_deep": run_deep,
            }
        )
        cache_file = cache_p / f"{cache_key}.json"
        cached_payload: dict[str, Any] | None = None
        if resume and cache_file.exists():
            try:
                cached_payload = json.loads(cache_file.read_text(encoding="utf-8"))
            except Exception:
                cached_payload = None

        if cached_payload is not None:
            dec_scores = cached_payload["decision_scores"]
            comp_scores = cached_payload.get("comp_ladder_scores")
            causal_res = cached_payload.get("causal_intervention")
            cache_hit = True
            elapsed_m = max(1e-4, float(cached_payload.get("cpu_seconds", 0.01)))
        else:
            cache_hit = False
            dec_out = adapter.predict_decision_batch(prompts)
            fmt_out = adapter.predict_decision_batch(fmt_prompts)
            dec_scores = score_decision_predictions(
                fresh_panel["cases"],
                dec_out["actions"],
                format_cases=fresh_panel["format_cases"],
                format_predictions=fmt_out["actions"],
            )

            comp_scores = None
            if hasattr(adapter, "generate_text_batch") and "byte_generation" in qual_rec.supported_interfaces:
                raw_texts = adapter.generate_text_batch(comp_prompts, max_new_bytes=20)
                ok_cnt = 0
                by_depth_hits: dict[str, list[bool]] = {}
                by_mode_hits: dict[str, list[bool]] = {}
                for c_obj, txt in zip(comp_panel.cases, raw_texts):
                    sc_res = score_case_prediction(
                        c_obj,
                        PredictionOutput(
                            raw_text=txt,
                            generated_bytes=len(txt.encode("utf-8", errors="replace")),
                        ),
                        max_new_bytes=20,
                    )
                    hit = bool(sc_res.exact_correct)
                    ok_cnt += int(hit)
                    by_depth_hits.setdefault(str(c_obj.ladder_level), []).append(hit)
                    cm = str(c_obj.metadata.get("composition_mode", "unknown"))
                    by_mode_hits.setdefault(cm, []).append(hit)
                comp_scores = {
                    "total": len(comp_panel.cases),
                    "cases_per_depth": 4,
                    "overall_accuracy": ok_cnt / max(1, len(comp_panel.cases)),
                    "by_depth": {k: sum(v) / len(v) for k, v in sorted(by_depth_hits.items())},
                    "by_mode": {k: sum(v) / len(v) for k, v in sorted(by_mode_hits.items())},
                }

            causal_res = None
            if run_deep and hasattr(adapter, "supports_numeric_mute") and adapter.supports_numeric_mute():
                causal_res = run_numeric_branch_intervention(adapter, fresh_panel["cases"])

            elapsed_m = max(1e-4, time.perf_counter() - t_m0)
            cache_file.write_text(
                serialize_json(
                    {
                        "parameter_sha256": qual_rec.parameter_sha256,
                        "decision_scores": dec_scores,
                        "comp_ladder_scores": comp_scores,
                        "causal_intervention": causal_res,
                        "cpu_seconds": elapsed_m,
                    }
                ),
                encoding="utf-8",
            )

        sigs = detect_failure_signatures(
            subject_id=str(rec["checkpoint_id"]),
            decision_metrics=dec_scores,
            format_metrics={"format_flip_rate": dec_scores.get("format_flip_rate")},
        )
        failure_events.extend(sigs)

        stage_metrics = {
            "output_decoding": {
                "rate": 1.0 - float(dec_scores.get("invalid_syntax_rate", 0.0)),
                "min_rate": 0.95,
            },
            "decision_calibration": {
                "rate": float(dec_scores.get("joint_accuracy", 0.0)),
                "min_rate": 0.50,
            },
        }
        loc = localize_earliest_failure(stage_metrics)
        profile = _build_profile_from_eval(
            record=rec,
            qual=qdict,
            decision_scores=dec_scores,
            comp_scores=comp_scores,
            causal_res=causal_res,
            elapsed_s=elapsed_m,
        )
        profiles.append(profile)

        eval_entry = {
            "checkpoint_id": rec["checkpoint_id"],
            "generation": rec["generation"],
            "architecture_id": rec["architecture_id"],
            "treatment": rec["treatment"],
            "scale": qual_rec.scale,
            "seed": qual_rec.seed,
            "updates": rec.get("updates"),
            "parameter_sha256": qual_rec.parameter_sha256,
            "parameter_count": qual_rec.parameter_count,
            "cpu_seconds": round(elapsed_m, 4),
            "cache_hit": cache_hit,
            "decision_scores": dec_scores,
            "comp_ladder_scores": comp_scores,
            "causal_intervention": causal_res,
            "earliest_failure_localization": loc,
            "failure_signatures": [s["signature_id"] for s in sigs],
            "profile": profile,
        }
        evaluated_models.append(eval_entry)
        receipts.append(
            {
                "checkpoint_id": rec["checkpoint_id"],
                "artifact_sha256": rec["artifact_sha256"],
                "parameter_sha256": qual_rec.parameter_sha256,
                "adapter_class": qual_rec.adapter_class,
                "strict_state_dict_verified": qual_rec.strict_state_dict_verified,
                "benchmark_digest": fresh_panel["digest"],
                "cache_hit": cache_hit,
                "cpu_seconds": round(elapsed_m, 4),
                "statistical_independence": True,
            }
        )
        if causal_res:
            causal_evidence.append(
                {
                    "checkpoint_id": rec["checkpoint_id"],
                    "treatment": rec["treatment"],
                    **causal_res,
                }
            )

    # Defer unselected unique models + track duplicate records honestly in obligations
    for rec in deferred:
        obligations.append(
            {
                "checkpoint_id": rec["checkpoint_id"],
                "generation": rec["generation"],
                "treatment": rec.get("treatment"),
                "status": MeasurementStatus.NOT_EVALUATED.value,
                "reason": "deferred_to_gpu_queue",
                "parameter_sha256": rec.get("parameter_sha256"),
            }
        )
    for rec in duplicate_records:
        obligations.append(
            {
                "checkpoint_id": rec["checkpoint_id"],
                "generation": rec["generation"],
                "treatment": rec.get("treatment"),
                "status": "DEDUPLICATED_ALIAS",
                "reason": f"Canonical weights identical to {rec.get('duplicate_of_checkpoint_id')}; zero independent statistical weight (D23).",
                "parameter_sha256": rec.get("parameter_sha256"),
            }
        )

    # Pareto frontier
    pareto_points = []
    for m in evaluated_models:
        ds = m.get("decision_scores") or {}
        if m.get("parameter_count") and ds.get("joint_accuracy") is not None:
            pareto_points.append(
                {
                    "checkpoint_id": m["checkpoint_id"],
                    "generation": m["generation"],
                    "parameter_count": m["parameter_count"],
                    "fresh_joint_accuracy": ds["joint_accuracy"],
                    "mean_regret_cents": ds["mean_regret_cents"],
                }
            )
    frontier_pts = compute_pareto_frontier(pareto_points, cost_key="parameter_count", quality_key="fresh_joint_accuracy")
    frontier_id_set = {p["checkpoint_id"] for p in frontier_pts}
    pareto = {
        "pareto_frontier_ids": [p["checkpoint_id"] for p in frontier_pts],
        "dominated_ids": [p["checkpoint_id"] for p in pareto_points if p["checkpoint_id"] not in frontier_id_set],
        "frontier_points": frontier_pts,
    }

    # Stage 5: Scientific Knowledge Extraction, Historical Matrix & Research Atlas
    findings_payload = extract_campaign_knowledge(evaluated_models)
    cross_gen = build_cross_generation_matrix(evaluated_models)
    cap_registry = build_capability_inheritance_registry(findings_payload, evaluated_models)
    claim_ledger = ClaimLedger().to_list()

    atlas_p = Path(atlas_path) if atlas_path else (out_p / "RESEARCH_ATLAS.json")
    atlas = ModelResearchAtlas(atlas_p)
    atlas.update_from_campaign(
        campaign_id=cid_str,
        inventory=merged_inv,
        evaluated_models=evaluated_models,
        findings_payload=findings_payload,
        capability_registry=cap_registry,
    )

    elapsed_campaign = round(time.perf_counter() - t_start, 3)

    # Emit ALL 13 required JSON deliverables
    (out_p / "MODEL_QUALIFICATION.json").write_text(
        serialize_json({"schema": "gauntlet-qualification-batch-v3", "count": len(qualifications), "qualifications": qualifications}),
        encoding="utf-8",
    )
    (out_p / "CAPABILITY_PROFILES.json").write_text(
        serialize_json({"schema": "gauntlet-capability-profiles-v3", "count": len(profiles), "pareto_frontier": pareto, "profiles": profiles}),
        encoding="utf-8",
    )
    (out_p / "EVALUATION_RECEIPTS.json").write_text(
        serialize_json({"schema": "gauntlet-evaluation-receipts-v3", "count": len(receipts), "receipts": receipts}),
        encoding="utf-8",
    )
    (out_p / "CAUSAL_EVIDENCE.json").write_text(
        serialize_json({"schema": "gauntlet-causal-evidence-v3", "count": len(causal_evidence), "interventions": causal_evidence}),
        encoding="utf-8",
    )
    (out_p / "HISTORICAL_COMPARISONS.json").write_text(serialize_json(cross_gen), encoding="utf-8")
    (out_p / "SCIENTIFIC_FINDINGS.json").write_text(serialize_json(findings_payload), encoding="utf-8")
    (out_p / "FAILURE_REGISTRY.json").write_text(
        serialize_json(
            {
                "schema": "gauntlet-failure-registry-v3",
                "detected_count": len(failure_events),
                "events": failure_events,
                "claim_ledger": claim_ledger,
            }
        ),
        encoding="utf-8",
    )
    (out_p / "CAPABILITY_REGISTRY.json").write_text(serialize_json(cap_registry), encoding="utf-8")
    (out_p / "RESEARCH_RECOMMENDATIONS.json").write_text(
        serialize_json(findings_payload["recommendations"]),
        encoding="utf-8",
    )
    (out_p / "EVALUATION_OBLIGATIONS.json").write_text(
        serialize_json({"schema": "gauntlet-evaluation-obligations-v3", "count": len(obligations), "obligations": obligations}),
        encoding="utf-8",
    )
    final_status = {
        "schema": "gauntlet-final-status-v3",
        "campaign_id": cid_str,
        "engine_version": GAUNTLET_ENGINE_VERSION,
        "generated_at": _utc_now_iso(),
        "mode": mode,
        "total_checkpoints": merged_inv["total_checkpoints"],
        "distinct_parameter_hashes": merged_inv["distinct_parameter_hashes"],
        "duplicate_weight_checkpoints": merged_inv["duplicate_weight_checkpoints"],
        "evaluated_models_count": len(evaluated_models),
        "remaining_obligations_count": sum(1 for o in obligations if o.get("status") == MeasurementStatus.NOT_EVALUATED.value),
        "training_launched": False,
        "scientific_completion_status": "PARTIAL_COHORT_EXTRACTED" if obligations else "COMPLETE",
        "elapsed_seconds": elapsed_campaign,
        "deliverables": [
            "MODEL_INVENTORY.json",
            "MODEL_QUALIFICATION.json",
            "CAPABILITY_PROFILES.json",
            "BENCHMARK_MANIFEST.json",
            "EVALUATION_RECEIPTS.json",
            "CAUSAL_EVIDENCE.json",
            "HISTORICAL_COMPARISONS.json",
            "SCIENTIFIC_FINDINGS.json",
            "FAILURE_REGISTRY.json",
            "CAPABILITY_REGISTRY.json",
            "RESEARCH_RECOMMENDATIONS.json",
            "EVALUATION_OBLIGATIONS.json",
            "FINAL_STATUS.json",
        ],
    }
    (out_p / "FINAL_STATUS.json").write_text(serialize_json(final_status), encoding="utf-8")

    # Emit human-readable reports + ASCII heatmap
    heatmap = _format_heatmap(evaluated_models)
    (out_p / "CAPABILITY_HEATMAP.txt").write_text(heatmap, encoding="utf-8")
    (out_p / "OWNER_SUMMARY.md").write_text(
        _render_owner_summary(
            campaign_id=cid_str,
            inv=merged_inv,
            evaluated=evaluated_models,
            baselines=baselines,
            findings_payload=findings_payload,
            obligations_cnt=final_status["remaining_obligations_count"],
            elapsed_s=elapsed_campaign,
        ),
        encoding="utf-8",
    )
    (out_p / "SCIENTIFIC_REPORT.md").write_text(
        _render_scientific_report(
            campaign_id=cid_str,
            inv=merged_inv,
            evaluated=evaluated_models,
            pareto=pareto,
            cross_gen=cross_gen,
            findings_payload=findings_payload,
            claim_ledger=claim_ledger,
            heatmap=heatmap,
        ),
        encoding="utf-8",
    )
    (out_p / "AGENT_HANDOFFS.md").write_text(
        _render_agent_handoffs(findings_payload, cap_registry),
        encoding="utf-8",
    )
    return {
        "final_status": final_status,
        "evaluated_models": evaluated_models,
        "inventory": merged_inv,
        "findings": findings_payload,
        "pareto": pareto,
    }
