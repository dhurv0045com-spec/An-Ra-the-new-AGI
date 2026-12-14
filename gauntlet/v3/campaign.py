"""GAUNTLET v3.0 Knowledge Extraction Orchestrator, Dual-Device Scheduling, Native Suite & Caching."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn as nn

from gauntlet.contracts import (
    GAUNTLET_ENGINE_VERSION,
    GAUNTLET_VERSION,
    MeasurementStatus,
    SCORER_VERSION,
    TestTier,
    canonical_sha256,
    serialize_json,
)
from gauntlet.protocols import build_budget_spec
from gauntlet.runner import execute_gauntlet_run
from .adapters import available_compute_devices, qualify_and_hydrate_checkpoint
from .atlas import (
    ModelResearchAtlas,
    build_capability_inheritance_registry,
    build_cross_generation_matrix,
)
from .benchmarks import (
    V3_BENCHMARK_VERSION,
    build_compositional_depth_ladder,
    build_fewshot_adaptation_ladder,
    build_v3_fresh_decision_panel,
    evaluate_engineered_decision_baselines,
    evaluate_fewshot_adaptation,
    score_compositional_ladder,
    score_decision_predictions,
)
from .causal import localize_earliest_failure, run_numeric_branch_intervention
from .custody import inspect_checkpoint_archive, merge_inventories
from .failures import ClaimLedger, detect_failure_signatures
from .knowledge import extract_campaign_knowledge
from .profiles import assemble_18_axis_profile, compute_pareto_frontier, make_axis_measurement


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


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

_NATIVE_TESTS_SMOKE: tuple[str, ...] = (
    "I01", "I04", "I05",
    "A01", "A02", "A11",
    "C01", "C12", "C15", "C16",
    "E01", "E02",
)
_NATIVE_TESTS_GENERATIVE: tuple[str, ...] = (
    "I01", "I04", "I05",
    "A01", "A02", "A11",
    "C01", "C02", "C05", "C07", "C12", "C14", "C15", "C16",
    "E01", "E02",
)


def _select_representative_cohort(
    unique_records: Sequence[Mapping[str, Any]],
    max_eval_models: int,
    model_selector: Callable[[Mapping[str, Any]], bool] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select matched multi-seed (>=3 seeds when budget permits) cohorts across V9.1, V9, and X9A."""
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

    v91 = [r for r in eligible if r.get("generation") == "V9.1"]
    core_trts = ("core:numeric", "core:value", "core:byte_value", "core:raw", "core:sham", "core:paired")
    seed_sets = [
        {r.get("seed") for r in v91 if r.get("treatment") == t and r.get("seed") is not None}
        for t in ("core:numeric", "core:value", "core:byte_value", "core:raw", "core:sham")
    ]
    common_seeds = sorted(set.intersection(*seed_sets)) if all(seed_sets) else []
    target_seeds = common_seeds[:3] if len(common_seeds) >= 3 else common_seeds

    # Ensure X9A & V9 matched anchors are always represented if present
    v9 = [r for r in eligible if r.get("generation") == "V9"]
    x9a = [r for r in eligible if r.get("generation") == "X9A"]
    for tag in ("A01", "A02", "A05", "A05-Sham", "A13", "A15"):
        matches = [r for r in x9a if tag in str(r.get("checkpoint_id", ""))]
        if matches:
            matches.sort(key=lambda x: str(x["checkpoint_id"]))
            _pick(matches[0])

    for prefix in ("A-full-S1", "A-free-S1", "B-full-S20", "A-legacy"):
        matches = [r for r in v9 if prefix in str(r.get("checkpoint_id", "")) or prefix in str(r.get("treatment", ""))]
        if matches:
            matches.sort(key=lambda x: str(x["checkpoint_id"]))
            _pick(matches[0])

    # Multi-seed V9.1 matched core block
    for s in target_seeds:
        for t in core_trts[:5]:
            matches = [r for r in v91 if r.get("treatment") == t and r.get("seed") == s]
            if matches:
                matches.sort(key=lambda x: str(x["checkpoint_id"]))
                _pick(matches[0])

    for t in ("rep1:value", "rep1:numeric", "core:paired"):
        matches = sorted([r for r in v91 if r.get("treatment") == t], key=lambda x: str(x["checkpoint_id"]))
        if matches:
            _pick(matches[0])

    # Fill any remaining slots round-robin across generations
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

    deferred = [r for r in eligible if str(r["checkpoint_id"]) not in chosen_map]
    return [chosen_map[cid] for cid in chosen_ids], deferred


def _run_torch_module_audit(adapter: Any) -> dict[str, Any]:
    """Inspect real PyTorch module parameters, dead linear layers & finiteness directly."""
    mod = adapter.get_torch_module()
    total_params = 0
    nonzero_params = 0
    all_finite = True
    linear_layers = 0
    zero_norm_linear = 0
    for _name, p in mod.named_parameters():
        t = p.detach()
        total_params += int(t.numel())
        nonzero_params += int((t != 0).sum().item())
        if not bool(torch.isfinite(t).all().item()):
            all_finite = False
    for m in mod.modules():
        if isinstance(m, nn.Linear):
            linear_layers += 1
            if float(m.weight.detach().norm().item()) == 0.0:
                zero_norm_linear += 1
    return {
        "total_parameters": total_params,
        "nonzero_parameter_fraction": round(nonzero_params / max(1, total_params), 6),
        "all_parameters_finite": all_finite,
        "linear_layers": linear_layers,
        "zero_norm_linear_layers": zero_norm_linear,
    }


def _build_profile_from_eval(
    *,
    record: Mapping[str, Any],
    qual: Mapping[str, Any],
    decision_scores: Mapping[str, Any] | None,
    comp_scores: Mapping[str, Any] | None,
    fewshot_scores: Mapping[str, Any] | None,
    native_gauntlet: Mapping[str, Any] | None,
    torch_audit: Mapping[str, Any] | None,
    resource_profile: Mapping[str, Any],
    elapsed_s: float,
) -> dict[str, Any]:
    """Assemble strict 18-axis profile preserving unsupported interfaces & repaired internal_computation semantics."""
    measurements: dict[str, dict[str, Any]] = {}
    ver = V3_BENCHMARK_VERSION
    is_byte_lm = "byte_generation" in qual.get("supported_interfaces", ())

    if decision_scores and (decision_scores.get("fresh_unseen") or decision_scores).get("n", 0) > 0:
        df = decision_scores.get("fresh_unseen") or decision_scores
        n = int(df["n"])
        joint = float(df["joint_accuracy"])
        single = float(df["single_action_accuracy"])
        flip = df.get("format_flip_rate")
        q_rec = df.get("query_recall")
        mean_reg = float(df.get("mean_regret_cents", 0.0))

        measurements["evidence_incorporation"] = make_axis_measurement(
            "evidence_incorporation",
            status=MeasurementStatus.MEASURED,
            value=round(joint, 6),
            metric_definition="v3_decision_fresh_v2 [fresh_unseen split] paired crossing-fee joint action accuracy",
            evaluation_version=ver,
            sample_size=int(df.get("joint_parents", n // 2)),
            coverage=1.0,
        )
        measurements["metacognition"] = make_axis_measurement(
            "metacognition",
            status=MeasurementStatus.MEASURED,
            value=round(float(q_rec if q_rec is not None else single), 6),
            metric_definition="Step-1 optimal QUERY recall on v3_decision_fresh_v2 [fresh_unseen split]",
            evaluation_version=ver,
            sample_size=n,
            coverage=0.5,
            limitations=("Single-step Step-1 VOI query recall unless native C09/C15 closed-loop probes also run.",),
        )
        cal_val = max(0.0, 1.0 - min(1.0, mean_reg / 200.0))
        measurements["calibration"] = make_axis_measurement(
            "calibration",
            status=MeasurementStatus.MEASURED,
            value=round(cal_val, 6),
            metric_definition="1 - min(1, fresh_unseen mean_regret_cents / 200.0) vs exact rational Bellman EV",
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
                metric_definition="1 - stratified format_flip_rate across decimal padding & complement phrasing [fresh_unseen]",
                evaluation_version=ver,
                sample_size=n,
                coverage=1.0,
            )
            measurements["robustness"] = make_axis_measurement(
                "robustness",
                status=MeasurementStatus.MEASURED,
                value=round(rob, 6),
                metric_definition="Surface invariant decision consistency rate [fresh_unseen]",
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
                metric_definition="fresh_unseen joint_accuracy per million parameters",
                evaluation_version=ver,
                sample_size=n,
                coverage=1.0,
            )
        measurements["computational_efficiency"] = make_axis_measurement(
            "computational_efficiency",
            status=MeasurementStatus.MEASURED,
            value=round(float(resource_profile.get("throughput_prompts_per_sec", n / max(1e-4, elapsed_s))), 3),
            metric_definition="Measured inference throughput (prompts/sec) on actual compute device",
            evaluation_version=ver,
            sample_size=n,
            resource_budget=dict(resource_profile),
            coverage=1.0,
        )

    if comp_scores and comp_scores.get("total", 0) > 0:
        measurements["compositional_reasoning"] = make_axis_measurement(
            "compositional_reasoning",
            status=MeasurementStatus.MEASURED,
            value=round(float(comp_scores["overall_accuracy"]), 6),
            metric_definition="Exact score across v3_comp_reuse_ladder_v2 (4-view counterfactuals, L1..L6)",
            evaluation_version=ver,
            sample_size=int(comp_scores["total"]),
            coverage=1.0,
        )
        if comp_scores.get("operator_reuse_accuracy") is not None:
            measurements["operator_reuse"] = make_axis_measurement(
                "operator_reuse",
                status=MeasurementStatus.MEASURED,
                value=round(float(comp_scores["operator_reuse_accuracy"]), 6),
                metric_definition="In-context aliased operator reuse exact execution accuracy",
                evaluation_version=ver,
                sample_size=int(comp_scores.get("total_parents", 0)),
                coverage=1.0,
            )
        by_depth = comp_scores.get("by_depth", {})
        if "L1" in by_depth:
            measurements["primitive_computation"] = make_axis_measurement(
                "primitive_computation",
                status=MeasurementStatus.MEASURED,
                value=round(float(by_depth["L1"]), 6),
                metric_definition="Depth-1 single-operator 4-view exact execution accuracy",
                evaluation_version=ver,
                sample_size=int(comp_scores["total"]) // max(1, len(by_depth)),
                coverage=1.0,
            )

    if fewshot_scores and fewshot_scores.get("total", 0) > 0:
        measurements["novel_task_adaptation"] = make_axis_measurement(
            "novel_task_adaptation",
            status=MeasurementStatus.MEASURED,
            value=round(float(fewshot_scores["unrestricted_accuracy"]), 6),
            metric_definition="Multi-world 5-control few-shot unrestricted accuracy (see fewshot_scores for constrained & gap)",
            evaluation_version=ver,
            sample_size=int(fewshot_scores["total"]),
            coverage=1.0,
        )

    # Wire real native GAUNTLET suite scores (never fabricate when native suite didn't run)
    if native_gauntlet:
        by_id = native_gauntlet.get("test_scores", {})
        if by_id.get("C05") is not None:
            measurements["relational_reasoning"] = make_axis_measurement(
                "relational_reasoning",
                status=MeasurementStatus.MEASURED,
                value=round(float(by_id["C05"]), 6),
                metric_definition="Native GAUNTLET C05 relational graph counterfactual score",
                evaluation_version=GAUNTLET_VERSION,
                coverage=1.0,
            )
        mem_vals = [float(by_id[k]) for k in ("C07", "C14", "C16") if by_id.get(k) is not None]
        if mem_vals:
            measurements["working_memory"] = make_axis_measurement(
                "working_memory",
                status=MeasurementStatus.MEASURED,
                value=round(sum(mem_vals) / len(mem_vals), 6),
                metric_definition="Mean of measured native GAUNTLET memory testers (C07/C14/C16)",
                evaluation_version=GAUNTLET_VERSION,
                coverage=1.0,
            )
        comp_native = [float(by_id[k]) for k in ("A02", "C15", "C16") if by_id.get(k) is not None]
        if comp_native:
            measurements["internal_computation"] = make_axis_measurement(
                "internal_computation",
                status=MeasurementStatus.MEASURED,
                value=round(sum(comp_native) / len(comp_native), 6),
                metric_definition="Mean of native A02/C15/C16 internal execution & state probes",
                evaluation_version=GAUNTLET_VERSION,
                coverage=1.0,
            )

    # Enforce strict UNSUPPORTED semantics for 4-action heads rather than repurposing mute sensitivity
    if not is_byte_lm:
        for ax in ("primitive_computation", "compositional_reasoning", "operator_reuse", "novel_task_adaptation", "internal_computation"):
            if ax not in measurements:
                measurements[ax] = make_axis_measurement(
                    ax,
                    status=MeasurementStatus.UNSUPPORTED,
                    value=None,
                    metric_definition="Requires generative byte LM / internal intervention interface (4-action decision head unsupported)",
                    evaluation_version=ver,
                    limitations=("4-action head cannot execute open byte generation or white-box branch computation.",),
                )

    diff_curves: dict[str, Any] = {}
    if comp_scores and comp_scores.get("by_depth"):
        diff_curves["compositional_depth_ladder"] = comp_scores["by_depth"]
        diff_curves["compositional_by_mode"] = comp_scores.get("by_mode", {})
    if fewshot_scores:
        diff_curves["fewshot_by_shot"] = fewshot_scores.get("unrestricted_by_shot", {})
        diff_curves["fewshot_by_control"] = fewshot_scores.get("unrestricted_by_control", {})
    if decision_scores and decision_scores.get("seen_stake_accuracy") is not None:
        diff_curves["seen_vs_fresh_stakes"] = {
            "seen": decision_scores.get("seen_stake_accuracy"),
            "fresh_unseen": decision_scores.get("unseen_stake_accuracy"),
            "drop": decision_scores.get("seen_vs_unseen_stake_drop"),
        }

    return assemble_18_axis_profile(
        subject_id=str(record["checkpoint_id"]),
        generation=str(record.get("generation", "Unknown")),
        parameter_sha256=qual.get("parameter_sha256") or record.get("parameter_sha256"),
        measurements=measurements,
        difficulty_curves=diff_curves,
        resources=dict(resource_profile),
        metadata={
            "treatment": record.get("treatment"),
            "scale": qual.get("scale") or record.get("scale"),
            "seed": qual.get("seed") if qual.get("seed") is not None else record.get("seed"),
            "adapter_class": qual.get("adapter_class"),
            "provenance_status": qual.get("provenance_status"),
            "torch_module_audit": dict(torch_audit or {}),
        },
    )


def _format_heatmap(evaluated_models: Sequence[Mapping[str, Any]]) -> str:
    hdr = f"{'Checkpoint ID':<38} | {'Gen':<4} | {'Dev':<6} | {'FreshJ':>6} | {'SeenJ':>5} | {'Regret':>6} | {'Flip':>5} | {'Comp':>5} | {'FewU':>5} | {'s':>6}"
    lines = [hdr, "-" * len(hdr)]
    for m in evaluated_models:
        ds = m.get("decision_scores") or {}
        df = ds.get("fresh_unseen") or ds
        sc = ds.get("seen_contrast") or {}
        cs = m.get("comp_ladder_scores") or {}
        fs = m.get("fewshot_scores") or {}
        dev = str((m.get("resource_profile") or {}).get("device", "cpu"))
        fj = f"{df['joint_accuracy']:.3f}" if df.get("joint_accuracy") is not None else "  N/A "
        sj = f"{sc['joint_accuracy']:.3f}" if sc.get("joint_accuracy") is not None else " N/A "
        rg = f"{df['mean_regret_cents']:.2f}" if df.get("mean_regret_cents") is not None else "  N/A "
        fl = f"{df['format_flip_rate']:.3f}" if df.get("format_flip_rate") is not None else " N/A "
        cp = f"{cs['overall_accuracy']:.3f}" if cs.get("overall_accuracy") is not None else " N/A "
        fu = f"{fs['unrestricted_accuracy']:.3f}" if fs.get("unrestricted_accuracy") is not None else " N/A "
        tm = f"{m.get('cpu_seconds', 0.0):.2f}"
        lines.append(
            f"{str(m['checkpoint_id'])[:38]:<38} | {str(m['generation'])[:4]:<4} | {dev[:6]:<6} | {fj:>6} | {sj:>5} | {rg:>6} | {fl:>5} | {cp:>5} | {fu:>5} | {tm:>6}"
        )
    return "\n".join(lines) + "\n"


def _evaluate_single_record(
    rec: Mapping[str, Any],
    *,
    device_str: str,
    fresh_panel: Mapping[str, Any],
    comp_panel: Any,
    fewshot_panel: Any,
    prompts: Sequence[str],
    fmt_prompts: Sequence[str],
    comp_prompts: Sequence[str],
    cache_p: Path,
    resume: bool,
    run_inference: bool,
    run_deep: bool,
    native_profile: str,
) -> dict[str, Any]:
    """Qualify, hydrate, evaluate (with SHA-256 caching), and build profile for a single checkpoint."""
    t_m0 = time.perf_counter()
    qual_rec, adapter = qualify_and_hydrate_checkpoint(
        rec,
        hydrate_weights=run_inference,
        device=device_str,
        batch_size=32,
        verify_semantics=run_inference,
    )
    qdict = qual_rec.to_dict()
    if not run_inference or adapter is None or qual_rec.qualification_status in ("INCOMPATIBLE", "BLOCKED", "HISTORICAL_EVIDENCE_ONLY", "SEMANTIC_PROBE_FAILED"):
        return {"kind": "obligation", "qual": qdict, "record": dict(rec)}

    torch_audit = _run_torch_module_audit(adapter)
    is_generative = "byte_generation" in qual_rec.supported_interfaces
    eff_native_prof = ("quick" if device_str == "cpu" else "standard") if native_profile == "auto" else native_profile

    cache_key = canonical_sha256(
        {
            "parameter_sha256": qual_rec.parameter_sha256,
            "adapter_class": qual_rec.adapter_class,
            "decision_digest": fresh_panel["digest"],
            "comp_digest": comp_panel.panel_digest if is_generative else None,
            "fewshot_digest": fewshot_panel.panel_digest if is_generative else None,
            "native_profile": eff_native_prof if is_generative else None,
            "run_deep": run_deep,
            "v3_engine": GAUNTLET_ENGINE_VERSION,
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
        fewshot_scores = cached_payload.get("fewshot_scores")
        native_res = cached_payload.get("native_gauntlet")
        mech_audit = cached_payload.get("mechanism_dependence_audit")
        resource_profile = dict(cached_payload.get("resource_profile", {}))
        cache_hit = True
        elapsed_m = max(1e-4, float(cached_payload.get("wall_seconds", 0.01)))
    else:
        cache_hit = False
        t_inf0 = time.perf_counter()
        dec_out = adapter.predict_decision_batch(prompts)
        fmt_out = adapter.predict_decision_batch(fmt_prompts)
        t_inf = max(1e-4, time.perf_counter() - t_inf0)
        dec_scores = score_decision_predictions(
            fresh_panel["cases"],
            dec_out["actions"],
            format_cases=fresh_panel["format_cases"],
            format_predictions=fmt_out["actions"],
        )

        comp_scores = None
        fewshot_scores = None
        native_res = None
        if is_generative and hasattr(adapter, "generate_text_batch"):
            comp_texts = adapter.generate_text_batch(comp_prompts, max_new_bytes=16)
            comp_scores = score_compositional_ladder(comp_panel, comp_texts, max_new_bytes=16)
            fewshot_scores = evaluate_fewshot_adaptation(adapter, fewshot_panel, max_new_bytes=22)

            native_adp = adapter.as_native_gauntlet_adapter() if hasattr(adapter, "as_native_gauntlet_adapter") else None
            if native_adp is not None and eff_native_prof != "skip":
                nat_dir = cache_p / "native_runs" / cache_key[:16]
                nat_req = _NATIVE_TESTS_SMOKE if eff_native_prof == "smoke" else _NATIVE_TESTS_GENERATIVE
                nat_out = execute_gauntlet_run(
                    native_adp,
                    budget=build_budget_spec(
                        eff_native_prof,
                        max_tier=TestTier.T2,
                        max_wall_seconds=90.0 if device_str == "cpu" else 300.0,
                    ),
                    panel_id="smoke_canary_v1" if eff_native_prof == "smoke" else "public_anchor_v1",
                    requested_tests=nat_req,
                    out_dir=nat_dir,
                )
                native_res = {
                    "profile": eff_native_prof,
                    "verdict": nat_out["verdict"].verdict,
                    "verified": bool(nat_out["verdict"].verified),
                    "integrity_gate_passed": bool(nat_out["scorecard"].integrity_gate_passed),
                    "rating_profiles": dict(nat_out["scorecard"].rating_profiles),
                    "test_scores": {
                        r.test_id: r.primary_value
                        for r in nat_out["results"]
                        if r.primary_value is not None
                    },
                }

        mech_audit = None
        if run_deep and hasattr(adapter, "supports_numeric_mute") and adapter.supports_numeric_mute():
            fresh_only_cases = [c for c in fresh_panel["cases"] if c.get("is_unseen_stake", True)]
            raw_mute = run_numeric_branch_intervention(adapter, fresh_only_cases)
            if raw_mute.get("status") == "MEASURED":
                mech_audit = {
                    "status": "MEASURED",
                    "split_name": "fresh_unseen",
                    "action_flip_rate_under_mute": raw_mute["action_flip_rate_under_mute"],
                    "behavioral_contribution_joint_drop": raw_mute["joint_drop_under_mute"],
                    "regret_increase_under_mute": raw_mute["regret_increase_under_mute"],
                    "scale_confound_sham_flip_rate": (raw_mute.get("sham_control") or {}).get("action_flip_rate"),
                    "scale_confound_sham_joint_accuracy": (raw_mute.get("sham_control") or {}).get("joint_accuracy"),
                    "causal_evidence_level": raw_mute["evidence_level"],
                    "caveat": "Measures pathway dependence & scale sensitivity only, NOT general internal computation.",
                }
            else:
                mech_audit = raw_mute

        elapsed_m = max(1e-4, time.perf_counter() - t_m0)
        rt_prof = adapter.get_runtime_profile()
        n_total_prompts = len(prompts) + len(fmt_prompts)
        resource_profile = {
            **rt_prof,
            "gpu_profile_status": "MEASURED_CUDA" if rt_prof["cuda_available"] and rt_prof["device"].startswith("cuda") else "GPU_RUNTIME_UNMEASURED_ON_CPU_HOST",
            "wall_seconds": round(elapsed_m, 4),
            "decision_inference_seconds": round(t_inf, 4),
            "throughput_prompts_per_sec": round(n_total_prompts / max(1e-4, t_inf), 3),
        }
        cache_file.write_text(
            serialize_json(
                {
                    "cache_key": cache_key,
                    "parameter_sha256": qual_rec.parameter_sha256,
                    "decision_scores": dec_scores,
                    "comp_ladder_scores": comp_scores,
                    "fewshot_scores": fewshot_scores,
                    "native_gauntlet": native_res,
                    "mechanism_dependence_audit": mech_audit,
                    "resource_profile": resource_profile,
                    "wall_seconds": elapsed_m,
                }
            ),
            encoding="utf-8",
        )

    df = dec_scores.get("fresh_unseen") or dec_scores
    sigs = detect_failure_signatures(
        subject_id=str(rec["checkpoint_id"]),
        decision_metrics={**df, "seen_vs_unseen_stake_drop": dec_scores.get("seen_vs_unseen_stake_drop")},
        format_metrics={"format_flip_rate": df.get("format_flip_rate")},
    )
    loc = localize_earliest_failure(
        {
            "output_decoding": {"rate": 1.0 - float(df.get("invalid_syntax_rate", 0.0)), "min_rate": 0.95},
            "decision_calibration": {"rate": float(df.get("joint_accuracy", 0.0)), "min_rate": 0.50},
        }
    )
    profile = _build_profile_from_eval(
        record=rec,
        qual=qdict,
        decision_scores=dec_scores,
        comp_scores=comp_scores,
        fewshot_scores=fewshot_scores,
        native_gauntlet=native_res,
        torch_audit=torch_audit,
        resource_profile=resource_profile,
        elapsed_s=elapsed_m,
    )

    return {
        "kind": "evaluated",
        "qual": qdict,
        "sigs": sigs,
        "evaluated": {
            "checkpoint_id": rec["checkpoint_id"],
            "generation": rec["generation"],
            "architecture_id": rec["architecture_id"],
            "treatment": rec["treatment"],
            "scale": qual_rec.scale,
            "seed": qual_rec.seed,
            "updates": rec.get("updates"),
            "parameter_sha256": qual_rec.parameter_sha256,
            "parameter_count": qual_rec.parameter_count,
            "provenance_status": qual_rec.provenance_status,
            "cpu_seconds": round(elapsed_m, 4),
            "cache_hit": cache_hit,
            "cache_file": str(cache_file.name),
            "resource_profile": resource_profile,
            "torch_module_audit": torch_audit,
            "decision_scores": dec_scores,
            "comp_ladder_scores": comp_scores,
            "fewshot_scores": fewshot_scores,
            "native_gauntlet": native_res,
            "mechanism_dependence_audit": mech_audit,
            "earliest_failure_localization": loc,
            "failure_signatures": [s["signature_id"] for s in sigs],
            "profile": profile,
        },
        "receipt": {
            "checkpoint_id": rec["checkpoint_id"],
            "artifact_sha256": rec["artifact_sha256"],
            "parameter_sha256": qual_rec.parameter_sha256,
            "adapter_class": qual_rec.adapter_class,
            "provenance_status": qual_rec.provenance_status,
            "strict_state_dict_verified": qual_rec.strict_state_dict_verified,
            "benchmark_digest": fresh_panel["digest"],
            "split_name": "fresh_unseen",
            "cache_hit": cache_hit,
            "wall_seconds": round(elapsed_m, 4),
            "device": resource_profile.get("device"),
            "statistical_independence": True,
        },
        "profile": profile,
        "causal": ({"checkpoint_id": rec["checkpoint_id"], "treatment": rec["treatment"], **mech_audit} if mech_audit else None),
    }


def _compute_split_bound_pareto(evaluated_models: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute Pareto frontiers strictly within comparable (generation, adapter_class, fresh_unseen) cohorts."""
    cohorts: dict[str, list[dict[str, Any]]] = {}
    for m in evaluated_models:
        ds = (m.get("decision_scores") or {}).get("fresh_unseen") or (m.get("decision_scores") or {})
        if m.get("parameter_count") and ds.get("joint_accuracy") is not None:
            key = f"{m['generation']}::decision_fresh_unseen"
            cohorts.setdefault(key, []).append(
                {
                    "checkpoint_id": m["checkpoint_id"],
                    "generation": m["generation"],
                    "treatment": m["treatment"],
                    "parameter_count": m["parameter_count"],
                    "fresh_unseen_joint_accuracy": ds["joint_accuracy"],
                    "fresh_unseen_mean_regret_cents": ds["mean_regret_cents"],
                }
            )
    out: dict[str, Any] = {}
    for cohort_key, pts in sorted(cohorts.items()):
        front = compute_pareto_frontier(pts, cost_key="parameter_count", quality_key="fresh_unseen_joint_accuracy")
        f_ids = {p["checkpoint_id"] for p in front}
        out[cohort_key] = {
            "split_name": "fresh_unseen",
            "pareto_frontier_ids": [p["checkpoint_id"] for p in front],
            "dominated_ids": [p["checkpoint_id"] for p in pts if p["checkpoint_id"] not in f_ids],
            "frontier_points": front,
        }
    return out


def _render_owner_summary(
    *,
    campaign_id: str,
    inv: Mapping[str, Any],
    evaluated: Sequence[Mapping[str, Any]],
    baselines: Mapping[str, Any],
    findings_payload: Mapping[str, Any],
    obligations_cnt: int,
    elapsed_s: float,
    devices: Sequence[str],
) -> str:
    gpu_status = "MEASURED_CUDA" if any(str(d).startswith("cuda") for d in devices) else "GPU_RUNTIME_UNMEASURED_ON_CPU_HOST"
    lines = [
        f"# GAUNTLET v{GAUNTLET_ENGINE_VERSION} Knowledge Extraction — Owner Summary",
        "",
        f"- **Campaign ID:** `{campaign_id}` | **Devices Used:** `{list(devices)}` (`{gpu_status}`)",
        f"- **Total Artifacts Audited:** `{inv.get('total_checkpoints', 0)}` across `{list(inv.get('by_generation', {}).keys())}`",
        f"- **Distinct Parameter Hashes:** `{inv.get('distinct_parameter_hashes', 0)}` (`{inv.get('duplicate_weight_checkpoints', 0)}` exact duplicates deduplicated)",
        f"- **Models Directly Hydrated & Benchmarked (Zero New Training):** `{len(evaluated)}` in `{elapsed_s:.2f}s`",
        f"- **Remaining Obligations:** `{obligations_cnt}` | **Ranking Gate:** `{findings_payload.get('ranking_eligibility')}`",
        "",
        "## Engineered & Exact Baselines on `v3_decision_fresh_v2` (`fresh_unseen` split)",
        "",
    ]
    for bname, bm in baselines.items():
        bf = bm.get("fresh_unseen") or bm
        lines.append(
            f"- `{bname}`: fresh_joint=`{bf.get('joint_accuracy', 0.0):.3f}`, fresh_single=`{bf.get('single_action_accuracy', 0.0):.3f}`, regret=`{bf.get('mean_regret_cents', 0.0):.2f}c`"
        )
    lines.extend(["", "## Extracted Findings (Bound to Benchmark Split & Control)", ""])
    for f in findings_payload.get("findings", ()):
        lines.append(f"- **[{f['finding_id']} | {f['evidence_level']} | conf={f['confidence']}]** {f['claim']}")
        for t in f.get("tradeoffs", ()):
            lines.append(f"  - *Trade-off:* {t}")
    lines.extend(["", "## Next Recommended Action", ""])
    for rec in findings_payload.get("recommendations", {}).get("Elendril", ()):
        lines.append(f"- {rec}")
    return "\n".join(lines) + "\n"


def _render_scientific_report(
    *,
    campaign_id: str,
    inv: Mapping[str, Any],
    pareto_by_cohort: Mapping[str, Any],
    cross_gen: Mapping[str, Any],
    findings_payload: Mapping[str, Any],
    claim_ledger: Sequence[Mapping[str, Any]],
    heatmap: str,
) -> str:
    lines = [
        f"# GAUNTLET v{GAUNTLET_ENGINE_VERSION} Scientific Extraction Report (`{campaign_id}`)",
        "",
        "## 1. Benchmark & Evaluation Independence Contract",
        f"- **Engine:** `{GAUNTLET_ENGINE_VERSION}` | **Core Interface:** `{GAUNTLET_VERSION}` | **Scorer:** `{SCORER_VERSION}` | **Ranking Gate:** `{findings_payload.get('ranking_eligibility')}`",
        f"- **Decision Benchmark:** `{V3_BENCHMARK_VERSION}` (`v3_decision_fresh_v2`: `fresh_unseen` vs `seen_contrast` strictly separated)",
        f"- **Audited Generations:** `{serialize_json(inv.get('by_generation', {}))}`",
        "",
        "## 2. Capability & Decision Performance Table (`FreshJ` = `fresh_unseen` only, `SeenJ` = `seen_contrast`)",
        "```text",
        heatmap.rstrip(),
        "```",
        "",
        "## 3. Split-Bound Resource Pareto Frontiers (Within Comparable Interfaces)",
    ]
    for ckey, cval in pareto_by_cohort.items():
        lines.append(f"- **`{ckey}`**: frontier=`{cval['pareto_frontier_ids']}`, dominated=`{cval['dominated_ids']}`")
    lines.extend(["", "## 4. Cross-Generation Matrix Rows", f"- Rows measured: `{len(cross_gen.get('live_generation_matrix', []))}`", "", "## 5. Append-Only Claim & Revocation Ledger"])
    for cl in claim_ledger:
        lines.append(f"- `{cl['claim_id']}` -> **{cl['state']}**: {cl['statement']}")
    lines.extend(["", "## 6. Findings & Evidence Levels"])
    for f in findings_payload.get("findings", ()):
        lines.append(f"### {f['finding_id']} ({f['evidence_level']}, conf={f['confidence']}, split={f['split_name']})")
        lines.append(f"- **Claim:** {f['claim']}")
        lines.append(f"- **Control:** {f['relevant_control']}")
        lines.append(f"- **Falsification:** {'; '.join(f.get('falsification_conditions', ()))}")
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
        lines.append(f"- `{entry['capability_id']}` (**{entry['status']}**): n={entry['n_checkpoints_evaluated']}, seeds={entry['n_distinct_seeds']}, mean_fresh_joint=`{entry['mean_fresh_joint_accuracy']}`")
    return "\n".join(lines) + "\n"


def run_knowledge_extraction_campaign(
    archives: Sequence[str | Path],
    *,
    out_dir: str | Path,
    mode: str = "full",
    max_eval_models: int = 20,
    model_selector: Callable[[Mapping[str, Any]], bool] | None = None,
    cache_dir: str | Path = ".gauntlet_cache/v3_extract",
    resume: bool = True,
    pairs_per_stake: int = 8,
    time_budget_s: float = 600.0,
    devices: Sequence[str] | None = None,
    native_profile: str = "auto",
    atlas_path: str | Path | None = None,
    campaign_id: str | None = None,
) -> dict[str, Any]:
    """Execute staged frozen Knowledge Extraction across X9A, V9, V9.1 archives with CUDA/dual-device scheduling."""
    if mode not in SUPPORTED_CAMPAIGN_MODES:
        raise ValueError(f"Unsupported extraction mode {mode!r}; expected one of {SUPPORTED_CAMPAIGN_MODES}")

    t_start = time.perf_counter()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    cache_p = Path(cache_dir)
    cache_p.mkdir(parents=True, exist_ok=True)
    target_devices = list(devices) if devices else available_compute_devices()
    cid_str = campaign_id or f"gauntlet-v3-{canonical_sha256([str(a) for a in archives])[:10]}"

    # Stage 0: Inventory & Parameter Deduplication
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

    selected, deferred = _select_representative_cohort(
        unique_records,
        max_eval_models=0 if mode == "inventory" else max_eval_models,
        model_selector=model_selector,
    )
    if mode == "inventory":
        selected = []
        deferred = list(unique_records)

    # Expanded Permanent Benchmarks & Baselines
    fresh_panel = build_v3_fresh_decision_panel(pairs_per_stake=pairs_per_stake)
    baselines = evaluate_engineered_decision_baselines(fresh_panel["cases"])
    comp_panel = build_compositional_depth_ladder(depths=(1, 2, 3, 4, 6), cases_per_depth=5)  # 100 cases (4 views each)
    fewshot_panel = build_fewshot_adaptation_ladder(shots=(0, 1, 2, 4, 8), num_worlds=4)  # 100 cases (5 controls)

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
            "seen_stakes_cents": fresh_panel["seen_stakes_cents"],
        },
        "compositional_panel": {
            "panel_id": comp_panel.panel_id,
            "digest": comp_panel.panel_digest,
            "n_cases": len(comp_panel.cases),
        },
        "fewshot_panel": {
            "panel_id": fewshot_panel.panel_id,
            "digest": fewshot_panel.panel_digest,
            "n_cases": len(fewshot_panel.cases),
        },
        "engineered_baselines": baselines,
    }
    (out_p / "BENCHMARK_MANIFEST.json").write_text(serialize_json(bench_manifest), encoding="utf-8")

    run_inference = mode in ("full", "screen", "benchmark", "deep_diagnostics", "historical_compare", "report", "resume")
    run_deep = mode in ("full", "deep_diagnostics", "historical_compare", "report", "resume")

    prompts = [str(c["prompt"]) for c in fresh_panel["cases"]]
    fmt_prompts = [str(fc["prompt"]) for fc in fresh_panel["format_cases"]]
    comp_prompts = [c.public_prompt for c in comp_panel.cases]

    qualifications: list[dict[str, Any]] = []
    evaluated_models: list[dict[str, Any]] = []
    profiles: list[dict[str, Any]] = []
    receipts: list[dict[str, Any]] = []
    causal_evidence: list[dict[str, Any]] = []
    failure_events: list[dict[str, Any]] = []
    obligations: list[dict[str, Any]] = []

    use_dual_gpu = run_inference and len(target_devices) > 1 and all(d.startswith("cuda") for d in target_devices)
    if use_dual_gpu and selected:
        with ThreadPoolExecutor(max_workers=len(target_devices)) as pool:
            futs = {}
            for idx, rec in enumerate(selected):
                if time.perf_counter() - t_start > float(time_budget_s):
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
                dev_str = target_devices[idx % len(target_devices)]
                fut = pool.submit(
                    _evaluate_single_record,
                    rec,
                    device_str=dev_str,
                    fresh_panel=fresh_panel,
                    comp_panel=comp_panel,
                    fewshot_panel=fewshot_panel,
                    prompts=prompts,
                    fmt_prompts=fmt_prompts,
                    comp_prompts=comp_prompts,
                    cache_p=cache_p,
                    resume=resume,
                    run_inference=run_inference,
                    run_deep=run_deep,
                    native_profile=native_profile,
                )
                futs[fut] = rec
            for fut in as_completed(futs):
                out_item = fut.result()
                qualifications.append(out_item["qual"])
                if out_item["kind"] == "obligation":
                    qdict = out_item["qual"]
                    obligations.append(
                        {
                            "checkpoint_id": qdict["checkpoint_id"],
                            "generation": qdict["generation"],
                            "status": qdict["qualification_status"],
                            "reason": qdict.get("load_error") or "Not hydrated",
                            "parameter_sha256": qdict.get("parameter_sha256"),
                        }
                    )
                else:
                    evaluated_models.append(out_item["evaluated"])
                    profiles.append(out_item["profile"])
                    receipts.append(out_item["receipt"])
                    failure_events.extend(out_item["sigs"])
                    if out_item["causal"]:
                        causal_evidence.append(out_item["causal"])
    else:
        dev0 = target_devices[0]
        for rec in selected:
            if run_inference and time.perf_counter() - t_start > float(time_budget_s):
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
            out_item = _evaluate_single_record(
                rec,
                device_str=dev0,
                fresh_panel=fresh_panel,
                comp_panel=comp_panel,
                fewshot_panel=fewshot_panel,
                prompts=prompts,
                fmt_prompts=fmt_prompts,
                comp_prompts=comp_prompts,
                cache_p=cache_p,
                resume=resume,
                run_inference=run_inference,
                run_deep=run_deep,
                native_profile=native_profile,
            )
            qualifications.append(out_item["qual"])
            if out_item["kind"] == "obligation":
                qdict = out_item["qual"]
                if qdict["qualification_status"] in ("INCOMPATIBLE", "BLOCKED", "HISTORICAL_EVIDENCE_ONLY", "SEMANTIC_PROBE_FAILED"):
                    obligations.append(
                        {
                            "checkpoint_id": qdict["checkpoint_id"],
                            "generation": qdict["generation"],
                            "status": qdict["qualification_status"],
                            "reason": qdict.get("load_error") or "Semantic probe failed or unhydratable",
                            "parameter_sha256": qdict.get("parameter_sha256"),
                        }
                    )
            else:
                evaluated_models.append(out_item["evaluated"])
                profiles.append(out_item["profile"])
                receipts.append(out_item["receipt"])
                failure_events.extend(out_item["sigs"])
                if out_item["causal"]:
                    causal_evidence.append(out_item["causal"])

    # Preserve deterministic order matching selected list
    order_idx = {str(r["checkpoint_id"]): i for i, r in enumerate(selected)}
    evaluated_models.sort(key=lambda m: order_idx.get(str(m["checkpoint_id"]), 999999))
    profiles.sort(key=lambda p: order_idx.get(str(p["subject_id"]), 999999))
    receipts.sort(key=lambda r: order_idx.get(str(r["checkpoint_id"]), 999999))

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
                "reason": f"Canonical weights identical to {rec.get('duplicate_of_checkpoint_id')}; zero independent weight (D23).",
                "parameter_sha256": rec.get("parameter_sha256"),
            }
        )

    rem_cnt = sum(1 for o in obligations if o.get("status") == MeasurementStatus.NOT_EVALUATED.value)
    pareto_by_cohort = _compute_split_bound_pareto(evaluated_models)
    findings_payload = extract_campaign_knowledge(
        evaluated_models,
        benchmark_id=fresh_panel["panel_id"],
        split_name="fresh_unseen",
        panel_digest=fresh_panel["digest"],
        remaining_obligations_count=rem_cnt,
    )
    cross_gen = build_cross_generation_matrix(evaluated_models, split_name="fresh_unseen")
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

    # Verified Cache Manifest (for Kaggle cross-session resume verification)
    cache_entries = []
    for cf in sorted(cache_p.glob("*.json")):
        if cf.name.startswith("inv_"):
            continue
        raw_b = cf.read_bytes()
        cache_entries.append({"file": cf.name, "sha256": sha256(raw_b).hexdigest(), "bytes": len(raw_b)})
    (out_p / "CACHE_MANIFEST.json").write_text(
        serialize_json({"schema": "gauntlet-cache-manifest-v3", "count": len(cache_entries), "entries": cache_entries}),
        encoding="utf-8",
    )

    # Emit ALL 13 required JSON deliverables
    (out_p / "MODEL_QUALIFICATION.json").write_text(
        serialize_json({"schema": "gauntlet-qualification-batch-v3", "count": len(qualifications), "qualifications": qualifications}),
        encoding="utf-8",
    )
    (out_p / "CAPABILITY_PROFILES.json").write_text(
        serialize_json({"schema": "gauntlet-capability-profiles-v3", "count": len(profiles), "pareto_by_cohort": pareto_by_cohort, "profiles": profiles}),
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
        serialize_json({"schema": "gauntlet-failure-registry-v3", "detected_count": len(failure_events), "events": failure_events, "claim_ledger": claim_ledger}),
        encoding="utf-8",
    )
    (out_p / "CAPABILITY_REGISTRY.json").write_text(serialize_json(cap_registry), encoding="utf-8")
    (out_p / "RESEARCH_RECOMMENDATIONS.json").write_text(serialize_json(findings_payload["recommendations"]), encoding="utf-8")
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
        "devices_used": target_devices,
        "gpu_profile_status": "MEASURED_CUDA" if any(d.startswith("cuda") for d in target_devices) else "GPU_RUNTIME_UNMEASURED_ON_CPU_HOST",
        "total_checkpoints": merged_inv["total_checkpoints"],
        "distinct_parameter_hashes": merged_inv["distinct_parameter_hashes"],
        "duplicate_weight_checkpoints": merged_inv["duplicate_weight_checkpoints"],
        "evaluated_models_count": len(evaluated_models),
        "remaining_obligations_count": rem_cnt,
        "ranking_eligibility": findings_payload["ranking_eligibility"],
        "training_launched": False,
        "scientific_completion_status": "PARTIAL_COHORT_EXTRACTED" if rem_cnt > 0 else "COMPLETE",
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

    heatmap = _format_heatmap(evaluated_models)
    (out_p / "CAPABILITY_HEATMAP.txt").write_text(heatmap, encoding="utf-8")
    (out_p / "OWNER_SUMMARY.md").write_text(
        _render_owner_summary(
            campaign_id=cid_str,
            inv=merged_inv,
            evaluated=evaluated_models,
            baselines=baselines,
            findings_payload=findings_payload,
            obligations_cnt=rem_cnt,
            elapsed_s=elapsed_campaign,
            devices=target_devices,
        ),
        encoding="utf-8",
    )
    (out_p / "SCIENTIFIC_REPORT.md").write_text(
        _render_scientific_report(
            campaign_id=cid_str,
            inv=merged_inv,
            pareto_by_cohort=pareto_by_cohort,
            cross_gen=cross_gen,
            findings_payload=findings_payload,
            claim_ledger=claim_ledger,
            heatmap=heatmap,
        ),
        encoding="utf-8",
    )
    (out_p / "AGENT_HANDOFFS.md").write_text(_render_agent_handoffs(findings_payload, cap_registry), encoding="utf-8")

    return {
        "final_status": final_status,
        "evaluated_models": evaluated_models,
        "inventory": merged_inv,
        "findings": findings_payload,
        "pareto_by_cohort": pareto_by_cohort,
    }
