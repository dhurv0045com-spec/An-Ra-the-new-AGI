"""Versioned capability catalog, scope-diff guard, and compact task-specific agent briefing."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .knowledge import build_evidence_index, query_evidence_index
from .backend import list_backends

CAPABILITY_CATALOG_SCHEMA = "anra-planthir-capability-catalog-v1"
SCOPE_DIFF_SCHEMA = "anra-planthir-scope-diff-v1"
AGENT_BRIEF_SCHEMA = "anra-planthir-agent-brief-v1"
FEEDBACK_INDEX_SCHEMA = "anra-planthir-feedback-index-v1"
OWNER_HANDOFF_SCHEMA = "anra-planthir-owner-handoff-v1"

QUALITY_FIRST_RULE = (
    "Write down what you would test if Palantiri did not exist. Preserve the question, "
    "difficult cases, controls, budget, evidence and decision rule when choosing tools. "
    "Use any compatible parts of Palantiri. Extend, replace or leave out any helper that "
    "compromises the experiment. Verify the work independently and leave PALANTIRI_FEEDBACK "
    "on gaps."
)

CAPABILITY_CATALOG: dict[str, dict[str, Any]] = {
    "core": {
        "id": "core",
        "version": "1.0.0",
        "status": "implemented_and_tested",
        "requires": (),
        "minimum_observables": ("hypothesis", "rival", "contrast", "falsifier", "unit", "decision_rule"),
        "downgrade_if_missing": "Draft only; cannot support an explanatory claim",
        "palantiri_hooks": ("HypothesisSpec", "ExperimentCartridge", "diff_planned_vs_resolved_scope"),
        "gauntlet_hooks": ("GauntletBridge.discover_testers",),
        "summary": "Core scientific question, rival hypothesis, paired contrasts, falsifier, and scope integrity.",
    },
    "decisions": {
        "id": "decisions",
        "version": "1.0.0",
        "status": "implemented_and_tested",
        "requires": ("core",),
        "minimum_observables": ("action_confusion", "expected_costs", "matched_edits", "missing_action_support"),
        "downgrade_if_missing": "No decision-process conclusion",
        "palantiri_hooks": (
            "decompose_decision_regret",
            "compare_decision_regret",
            "discover_anomalous_error_slices",
            "solve_bellman_dp",
        ),
        "gauntlet_hooks": ("MultiTurnBellmanKernelEvaluator",),
        "summary": "Information-buying regret decomposition, abstain/query error separation, and anomalous slice discovery.",
    },
    "mechanism": {
        "id": "mechanism",
        "version": "1.0.0",
        "status": "implemented_and_tested",
        "requires": ("core",),
        "minimum_observables": ("causal_intervention", "sham_or_matched_control", "branch_output_and_uncertainty"),
        "downgrade_if_missing": "Association only; causal explanation unresolved",
        "palantiri_hooks": (
            "CausalContrastSpec",
            "run_surgical_mechanism_ablation",
            "run_invariance_counterfactuals",
        ),
        "gauntlet_hooks": ("GauntletBridge.evaluate_checkpoint",),
        "summary": "Matched causal interventions, sham controls, representation probes, and invariance falsifiers.",
    },
    "training": {
        "id": "training",
        "version": "1.0.0",
        "status": "implemented_and_tested",
        "requires": ("core",),
        "minimum_observables": ("aligned_input_digests", "optimizer_groups", "updates", "grad_or_traj_receipts"),
        "downgrade_if_missing": "No optimizer or learning-dynamics attribution",
        "palantiri_hooks": (
            "GenericExperimentTrainer",
            "PalantiriExperimentSession",
            "audit_token_starvation_and_compute_ledger",
            "calibrate_and_lock_budget",
            "deterministic_kernel_context",
            "audit_optimizer_param_binding",
            "audit_matched_exposure",
            "verify_recovery_next_step_parity",
            "compute_incremental_invalidation",
            "StaticShapeBucketer",
            "TpuStepEngine",
            "audit_tpu_xla_hygiene",
            "validate_bf16_tpu_forward_backward",
            "run_tpu_u0000_preflight_gate",
        ),
        "gauntlet_hooks": ("GauntletBridge.qualify_before_training", "GauntletBridge.run_v4_stage0_preflight"),
        "summary": "Optimizer identity honesty, matched exposure, exact next-step recovery parity, and incremental invalidation.",
    },
    "transfer": {
        "id": "transfer",
        "version": "1.0.0",
        "status": "implemented_and_tested",
        "requires": ("core", "training"),
        "minimum_observables": ("parent_separated_splits", "prior_free_control", "pre_post_probes_and_reset"),
        "downgrade_if_missing": "No transfer or retention claim",
        "palantiri_hooks": (
            "verify_split_disjointness",
            "ScientificReceiptLineage",
            "comparison_key_for_estimand",
        ),
        "gauntlet_hooks": ("GauntletBridge.compare_cohorts",),
        "summary": "Disjoint parent splits, prior-free baseline controls, reset verification, and world transfer lineage.",
    },
    "measurement": {
        "id": "measurement",
        "version": "1.0.0",
        "status": "implemented_and_tested",
        "requires": ("core",),
        "minimum_observables": ("independent_labels", "negative_control", "versioned_output_replay"),
        "downgrade_if_missing": "Unverified measurement",
        "palantiri_hooks": (
            "score_typed_output",
            "derive_effective_support",
            "EvaluationCache.make_observation_key",
            "independent_replay_bundle",
        ),
        "gauntlet_hooks": (
            "GauntletBridge.qualify_before_training",
            "GauntletBridge.evaluate_checkpoint",
            "GauntletBridge.run_v4_stage1_checkpoint",
            "build_tpu_gauntlet_adapter",
        ),
        "summary": "Public/private label separation, typed byte scoring, cold replay, and effective support accounting.",
    },
    "confirmation": {
        "id": "confirmation",
        "version": "1.0.0",
        "status": "implemented_and_tested",
        "requires": ("core", "measurement"),
        "minimum_observables": ("frozen_subjects", "heldout_panel", "multiplicity_rule", "independent_seed_groups"),
        "downgrade_if_missing": "Exploratory only",
        "palantiri_hooks": (
            "ConfirmLock",
            "GauntletBridge.execute_independent_confirmation",
            "count_independent_replication_groups",
            "ScientificObligationLedger",
        ),
        "gauntlet_hooks": ("GauntletBridge.execute_independent_confirmation", "GauntletBridge.run_v4_stage2_campaign"),
        "summary": "Sealed task-commitment lock, cold-rescored held-out confirmation, Holm-Bonferroni, and independent seed accounting.",
    },
    "delivery": {
        "id": "delivery",
        "version": "1.0.0",
        "status": "implemented_and_tested",
        "requires": ("core",),
        "minimum_observables": ("measured_admission", "recovery_parity", "verified_partial_and_final_export"),
        "downgrade_if_missing": "No recovery or delivery guarantee",
        "palantiri_hooks": (
            "CampaignOrchestrator",
            "DynamicLaneScheduler",
            "plan_remaining_updates_wave",
            "AttemptReservationLedger",
            "export_session_archives",
            "audit_portable_archive_hygiene",
            "verify_campaign_bundle_completeness",
            "verify_commit_pushed_to_remote",
            "run_boot_all",
            "LaptopGuard",
            "TpuCampaignLauncher",
            "plan_tpu_v5e8_sessions",
            "save_portable_tpu_checkpoint",
            "build_pinned_kaggle_tpu_notebook",
        ),
        "gauntlet_hooks": ("GauntletBridge.build_job_resolver", "GauntletBridge.export_v4_handoff_bundle"),
        "summary": "Multi-worker lane isolation, dual-reserve remaining-update admission, CAS retries, and ZIP custody exports.",
    },
    "gauntlet": {
        "id": "gauntlet",
        "version": "1.0.0",
        "status": "implemented_and_tested",
        "requires": ("core", "measurement"),
        "minimum_observables": ("causal_mask_fn", "ablate_fn", "stopping_diag_fn", "checkpoint_roundtrip_fn"),
        "downgrade_if_missing": "ADAPTER_ERROR on unverified hook return schemas",
        "palantiri_hooks": (
            "GauntletBridge.validate_ivil_subject_hooks",
            "GauntletBridge.run_ivil_stage0_kill_gate",
            "GauntletBridge.diagnostic_probe_context",
            "GauntletBridge.preflight_all_variants",
            "GauntletBridge.merge_stage1_leaderboards",
        ),
        "gauntlet_hooks": (
            "run_ivil_stage0_kill_gate",
            "run_ivil_suite",
            "run_stage0_preflight",
            "run_stage1_checkpoint",
            "run_stage2_campaign",
        ),
        "hook_return_keys": {
            "causal_mask_fn": "{max_future_leak: float, future_sensitivity: float}",
            "ablate_fn": "{mute_delta: float, sham_delta: float, clean_acc?: float, mute_acc?: float, sham_acc?: float}",
            "stopping_diag_fn": "{stop_steps: list[int], mean_stop: float, ...}",
            "checkpoint_roundtrip_fn": "{max_diff: float, sha_match: bool}",
            "continual_probe_fn": "{task0_after_task0: float, task0_after_task1: float, task1_acc: float}",
            "kv_memory_probe_fn": "{stale_leak_err: float, retained_acc: float}",
            "batch_bench_fn(B)": "{latency_ms: float, samples_per_sec?: float}",
            "determinism_parity_fn": "{repeat_max_diff: float, batch_serial_max_diff?: float}",
        },
        "summary": "GAUNTLET v4 + IVIL v3.0 hook return-key contract, Stage-0 kill gate, variant preflight, and race-free leaderboards.",
    },
}


def resolve_capabilities(focus: Sequence[str] = ()) -> dict[str, Any]:
    """Topologically resolve requested capability sections plus dependencies with auto-added explanations."""

    requested = [str(f).strip() for f in focus if str(f).strip()]
    unknown = sorted(set(requested) - set(CAPABILITY_CATALOG))
    if unknown:
        raise ValueError(
            f"Unknown design focus {unknown}. Choose from {sorted(CAPABILITY_CATALOG)}"
        )

    ordered: list[str] = []
    auto_added: list[dict[str, str]] = []
    seen: set[str] = set()

    def _visit(cid: str, *, reason: str | None = None) -> None:
        if cid in seen:
            return
        entry = CAPABILITY_CATALOG[cid]
        for dep in entry["requires"]:
            _visit(dep, reason=f"required_by:{cid}")
        if cid not in seen:
            seen.add(cid)
            ordered.append(cid)
            if cid not in requested and reason is not None:
                auto_added.append({"capability_id": cid, "reason": reason})

    _visit("core", reason="mandatory_scientific_base")
    for req in requested:
        _visit(req, reason=None)

    selected = {cid: dict(CAPABILITY_CATALOG[cid]) for cid in ordered}
    catalog_digest = sha256(
        json.dumps(CAPABILITY_CATALOG, sort_keys=True, separators=(",", ":"), default=list).encode("utf-8")
    ).hexdigest()

    return {
        "schema": CAPABILITY_CATALOG_SCHEMA,
        "catalog_digest": catalog_digest,
        "status": "RESOLVED_WITH_HOOKS",
        "requested": requested,
        "resolved_order": ordered,
        "auto_added": auto_added,
        "available": {k: v["summary"] for k, v in CAPABILITY_CATALOG.items()},
        "selected": selected,
    }


def design_guide(focus: Sequence[str] = ()) -> dict[str, Any]:
    """Alias for `resolve_capabilities(focus)` returning resolved hooks and guidance."""

    return resolve_capabilities(focus)


def diff_planned_vs_resolved_scope(
    planned_scope: Mapping[str, Any],
    resolved_scope: Mapping[str, Any],
    *,
    amendments: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Compare planned scientific scope against resolved execution IDs/quantities (even for custom jobs)."""

    keys = ("arms", "seeds", "splits", "interventions", "required_observables", "job_ids")
    amended_items: dict[tuple[str, str], str] = {}
    for am in amendments:
        if isinstance(am, Mapping):
            amended_items[(str(am.get("dimension", "")), str(am.get("item", "")))] = str(
                am.get("reason", "explicit_amendment")
            )

    silent_drops: list[dict[str, Any]] = []
    explicitly_amended: list[dict[str, Any]] = []
    added_items: dict[str, list[Any]] = {}

    for dim in keys:
        p_vals = [str(x) for x in planned_scope.get(dim, ())]
        r_vals = [str(x) for x in resolved_scope.get(dim, ())]
        p_set = set(p_vals)
        r_set = set(r_vals)
        for missing in sorted(p_set - r_set):
            if (dim, missing) in amended_items:
                explicitly_amended.append(
                    {"dimension": dim, "item": missing, "reason": amended_items[(dim, missing)]}
                )
            else:
                silent_drops.append({"dimension": dim, "missing_item": missing})
        extra = sorted(r_set - p_set)
        if extra:
            added_items[dim] = extra

    return {
        "schema": SCOPE_DIFF_SCHEMA,
        "passed": len(silent_drops) == 0,
        "silent_scope_drops": silent_drops,
        "explicitly_amended_drops": explicitly_amended,
        "added_items": added_items,
    }


def parse_palantiri_feedback_blocks(text: str, *, source_path: str = "<inline>") -> list[dict[str, Any]]:
    """Parse structured PALANTIRI_FEEDBACK blocks into indexed limitation & workaround records."""

    blocks: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for raw_line in str(text).splitlines():
        line = raw_line.strip()
        if line == "PALANTIRI_FEEDBACK":
            if cur is not None:
                blocks.append(cur)
            cur = {"source_path": source_path}
            continue
        if cur is None:
            continue
        if not line or line.startswith("```"):
            if len(cur) > 1:
                blocks.append(cur)
                cur = None
            continue
        if ":" in line:
            k, _, v = line.partition(":")
            key = k.strip().lower()
            if key in (
                "gap_or_bug",
                "rule_overridden",
                "local_workaround",
                "suggested_upstream_fix",
                "component",
                "verified_fix_version",
                "native_hook",
                "experiment_id",
                "platform_version",
            ):
                cur[key] = v.strip()
    if cur is not None and len(cur) > 1:
        blocks.append(cur)
    return blocks


def index_platform_feedback(
    repo_root: Path | str,
    *,
    current_version: str = "8.1.0",
    verified_fixes: Sequence[Mapping[str, Any]] = (),
    query: str | None = None,
) -> dict[str, Any]:
    """Index PALANTIRI_FEEDBACK records by component, version, workaround, and verified native fix."""

    root = Path(repo_root).resolve()
    entries: list[dict[str, Any]] = []
    scan_files: list[Path] = []
    if (root / "PALANTIRI_FEEDBACK.md").is_file():
        scan_files.append(root / "PALANTIRI_FEEDBACK.md")
    for sub in ("research", "Experiment Result", "gauntlet/docs"):
        base = root / sub
        if base.is_dir():
            scan_files.extend(sorted(base.rglob("*.md")))
    for p in scan_files:
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if "PALANTIRI_FEEDBACK" not in txt:
            continue
        rel = str(p.relative_to(root)).replace("\\", "/")
        entries.extend(parse_palantiri_feedback_blocks(txt, source_path=rel))

    fix_map = {str(f.get("component", "")).lower(): dict(f) for f in verified_fixes if f.get("component")}
    q_terms = {t for t in str(query or "").lower().split() if len(t) >= 3}

    indexed: list[dict[str, Any]] = []
    for ent in entries:
        comp = str(ent.get("component", "general"))
        fix_info = fix_map.get(comp.lower()) or fix_map.get(str(ent.get("rule_overridden", "")).lower())
        fix_ver = str(fix_info.get("verified_version") if fix_info else ent.get("verified_fix_version") or "")
        native_hook = (fix_info.get("native_hook") if fix_info else ent.get("native_hook")) or None
        available_here = bool(fix_ver and fix_ver == str(current_version))
        blob = " ".join(str(v) for v in ent.values()).lower()
        relevance = sum(1 for t in q_terms if t in blob) if q_terms else 1
        indexed.append(
            {
                **ent,
                "component": comp,
                "verified_fix_version": fix_ver or None,
                "native_hook": native_hook,
                "fix_available_in_current_version": available_here,
                "relevance": relevance,
            }
        )

    # Also allow purely newly registered verified fixes even if markdown note didn't include explicit block
    for f in verified_fixes:
        comp = str(f.get("component", ""))
        if not comp:
            continue
        if not any(it["component"].lower() == comp.lower() for it in indexed):
            fix_ver = str(f.get("verified_version", ""))
            indexed.append(
                {
                    "source_path": str(f.get("source_path", "verified_fixes_registry")),
                    "component": comp,
                    "gap_or_bug": str(f.get("gap_or_bug", "")),
                    "local_workaround": str(f.get("local_workaround", "")),
                    "suggested_upstream_fix": str(f.get("suggested_upstream_fix", "")),
                    "verified_fix_version": fix_ver or None,
                    "native_hook": f.get("native_hook"),
                    "fix_available_in_current_version": bool(fix_ver and fix_ver == str(current_version)),
                    "relevance": 1,
                }
            )

    indexed.sort(key=lambda r: (-int(r["relevance"]), str(r["component"]), str(r["source_path"])))
    return {
        "schema": FEEDBACK_INDEX_SCHEMA,
        "current_version": str(current_version),
        "entry_count": len(indexed),
        "entries": indexed,
    }


def generate_agent_brief(
    repo_root: Path | str,
    *,
    focus: Sequence[str] = (),
    query: str | None = None,
    max_chars: int = 5500,
    current_version: str = "8.1.0",
    verified_fixes: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Generate a compact ~1,200-token first-screen entry brief tailored to the task focus."""

    root = Path(repo_root).resolve()
    caps = resolve_capabilities(focus)
    index = build_evidence_index(root)
    q_str = query if query is not None else " ".join(caps["resolved_order"])
    ev_hits = query_evidence_index(index, q_str, top_k=6)
    fb_index = index_platform_feedback(
        root,
        current_version=current_version,
        verified_fixes=verified_fixes,
        query=q_str,
    )

    backends = list_backends()
    backend_names = sorted(backends) if isinstance(backends, Mapping) else []

    lines: list[str] = [
        "# Palantiri Compact Task Brief",
        "",
        f"- **Quality-First Rule:** {QUALITY_FIRST_RULE}",
        f"- **Catalog Digest:** `{caps['catalog_digest'][:16]}` | **Resolved Modules:** `{caps['resolved_order']}`",
    ]
    if caps["auto_added"]:
        lines.append(
            "- **Auto-Added Dependencies:** "
            + ", ".join(f"`{a['capability_id']}` ({a['reason']})" for a in caps["auto_added"])
        )
    if backend_names:
        lines.append(f"- **Registered Backends:** `{backend_names}`")

    lines.extend(["", "## Selected Hooks & Minimum Observables"])
    for cid in caps["resolved_order"]:
        ent = caps["selected"][cid]
        hooks = ", ".join(f"`{h}`" for h in ent["palantiri_hooks"][:4])
        obs = ", ".join(ent["minimum_observables"][:4])
        lines.append(f"- **`{cid}`**: hooks [{hooks}]; requires [{obs}]; missing -> {ent['downgrade_if_missing']}")
        if isinstance(ent.get("hook_return_keys"), Mapping):
            lines.append("  - **Hook Return Keys:**")
            for hk, hsig in ent["hook_return_keys"].items():
                lines.append(f"    - `{hk}` -> `{hsig}`")

    relevant_fb = [e for e in fb_index["entries"] if e.get("relevance", 0) > 0 or e.get("fix_available_in_current_version")]
    if relevant_fb:
        lines.extend(["", "## Known Limitations, Tested Workarounds & Native Fixes"])
        for fb in relevant_fb[:4]:
            if fb["fix_available_in_current_version"] and fb.get("native_hook"):
                lines.append(
                    f"- **[{fb['component']} FIXED in v{current_version}]** Native option: `{fb['native_hook']}` (prior gap: {fb.get('gap_or_bug', '')}; override still permitted)."
                )
            else:
                lines.append(
                    f"- **[{fb['component']} WORKAROUND]** Gap: {fb.get('gap_or_bug', '')} | Tested workaround: {fb.get('local_workaround', 'custom state wrapper')}"
                )

    if ev_hits["known_platform_gaps"] or ev_hits["findings"] or ev_hits.get("matched_workarounds"):
        lines.extend(["", "## Relevant Evidence & Known Platform Gaps"])
        for w in ev_hits.get("matched_workarounds", ())[:3]:
            lines.append(
                f"- **Workaround** ({w.get('source_path', '')}): gap={w['gap_or_bug']} -> workaround={w.get('local_workaround', '')}"
            )
        for g in ev_hits["known_platform_gaps"][:3]:
            lines.append(f"- **Gap/Doc** `{g['path']}`: {g['title']}")
        for f in ev_hits["findings"][:3]:
            lines.append(f"- **Finding** `{f['path']}`: {f['title']}")

    lines.extend(
        [
            "",
            "## Next Commands",
            "- `python -m anra_v5.palantiri doctor`",
            "- `python -m anra_v5.palantiri brief --focus " + " ".join(focus or ["core"]) + "`",
            "- `python -m gauntlet selfcheck`",
        ]
    )

    md = "\n".join(lines) + "\n"
    if max_chars > 0 and len(md) > int(max_chars):
        md = md[: int(max_chars) - 24].rstrip() + "\n... [brief capped]\n"

    return {
        "schema": AGENT_BRIEF_SCHEMA,
        "repo_root": str(root),
        "quality_first_rule": QUALITY_FIRST_RULE,
        "capabilities": caps,
        "registered_backends": backend_names,
        "feedback_index": fb_index,
        "evidence_summary": {
            "index_entry_count": index["entry_count"],
            "findings": ev_hits["findings"][:4],
            "known_platform_gaps": ev_hits["known_platform_gaps"][:4],
            "known_workarounds": ev_hits.get("matched_workarounds", [])[:4],
        },
        "brief_markdown": md,
        "approx_tokens": max(1, len(md) // 4),
    }


def build_owner_handoff_summary(
    *,
    what_changed_our_mind: Mapping[str, Any],
    what_failed_first: Mapping[str, Any],
    what_survived: Mapping[str, Any],
    what_did_palantiri_save: Mapping[str, Any] | None = None,
    what_should_next_agent_change: Mapping[str, Any],
) -> dict[str, Any]:
    """Construct the canonical 5-part §8 Owner Handoff ensuring UNMEASURED when token receipts are absent."""

    savings = dict(what_did_palantiri_save or {})
    if not savings.get("usage_receipts_present"):
        savings.setdefault("token_savings_status", "UNMEASURED")
        savings.setdefault("end_to_end_saving", None)
        savings.setdefault("incremental_saving", None)
    return {
        "schema": OWNER_HANDOFF_SCHEMA,
        "what_changed_our_mind": dict(what_changed_our_mind),
        "what_failed_first": {
            "cause_status": what_failed_first.get("cause_status", "CAUSE_UNRESOLVED"),
            **dict(what_failed_first),
        },
        "what_survived": dict(what_survived),
        "what_did_palantiri_save": savings,
        "what_should_next_agent_change": dict(what_should_next_agent_change),
    }


__all__ = [
    "AGENT_BRIEF_SCHEMA",
    "CAPABILITY_CATALOG",
    "CAPABILITY_CATALOG_SCHEMA",
    "FEEDBACK_INDEX_SCHEMA",
    "OWNER_HANDOFF_SCHEMA",
    "QUALITY_FIRST_RULE",
    "SCOPE_DIFF_SCHEMA",
    "build_owner_handoff_summary",
    "design_guide",
    "diff_planned_vs_resolved_scope",
    "generate_agent_brief",
    "index_platform_feedback",
    "parse_palantiri_feedback_blocks",
    "resolve_capabilities",
]
