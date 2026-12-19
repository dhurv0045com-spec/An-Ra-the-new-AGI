"""Automated test-selection planner: inspects diffs or manifests and selects minimal sufficient tests."""

from __future__ import annotations

import heapq
from pathlib import Path
import subprocess
from typing import Any, Mapping, Sequence

from gauntlet.contracts import (
    GAUNTLET_VERSION,
    BudgetSpec,
    ExclusionRecord,
    ExecutionPlan,
    SubjectManifest,
    T4ExperimentProposal,
    TestContract,
    TestTier,
    canonical_sha256,
)
from gauntlet.protocols.custody import PROFILE_CONFIGS
from gauntlet.protocols.panels import PanelManifest, build_panel
from gauntlet.registry import TestRegistry


def classify_changed_paths(changed_paths: Sequence[str]) -> dict[str, Any]:
    """Classify changed repository paths into Gauntlet component domains without guessing."""
    domains: set[str] = set()
    file_map: dict[str, str] = {}
    for raw in changed_paths:
        p = str(raw).replace("\\", "/")
        low = p.lower()
        if any(tok in low for tok in ("training_data/", "/data.py", "/tasks.py", "v5_data/", "gauntlet/data/", "elendril/data")):
            dom = "data"
        elif any(tok in low for tok in ("objectives.py", "/math.py", "v5_objectives/", "optimizer.py", "gauntlet/algorithm/")):
            dom = "algorithm"
        elif any(tok in low for tok in ("models.py", "v5_model/", "anra_brain.py", "gauntlet/architecture/", "elendril/v8/")):
            dom = "architecture"
        elif any(tok in low for tok in ("evaluation.py", "scoring.py", "gauntlet/cognition/", "gauntlet/scoring/")):
            dom = "model"
        elif low.endswith((".pt", ".pth", ".ckpt")):
            dom = "checkpoint"
        elif low.endswith(".md") or low.startswith("docs/") or "experiment result/" in low:
            dom = "docs"
        elif any(tok in low for tok in ("gauntlet/", "anra_v5/planthir/", "planthir/", "tests/")):
            dom = "integrity"
        else:
            dom = "integration"
        domains.add(dom)
        file_map[p] = dom

    active = domains - {"docs", "integrity"}
    if active == {"data"}:
        inferred_kind = "data"
    elif active == {"algorithm"}:
        inferred_kind = "algorithm"
    elif active == {"architecture"}:
        inferred_kind = "architecture"
    elif active == {"checkpoint"}:
        inferred_kind = "checkpoint"
    elif len(active) > 1:
        inferred_kind = "recipe"
    elif active == {"model"} or active == {"integration"}:
        inferred_kind = "model"
    else:
        inferred_kind = "branch"

    return {
        "changed_paths": list(changed_paths),
        "domains": sorted(domains),
        "file_classification": file_map,
        "inferred_subject_kind": inferred_kind,
        "training_required": False,
    }


def analyze_git_diff(
    repo_root: Path | str = ".",
    *,
    base_ref: str = "HEAD~1",
    target_ref: str = "HEAD",
) -> dict[str, Any]:
    """Inspect a Git diff between two refs (or working tree) and classify changed components."""
    root = Path(repo_root).resolve()
    try:
        out = subprocess.check_output(
            ["git", "-C", str(root), "diff", "--name-only", base_ref, target_ref],
            text=True,
            encoding="utf-8",
            stderr=subprocess.PIPE,
        )
        paths = [line.strip() for line in out.splitlines() if line.strip()]
        commit_sha = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", target_ref],
            text=True,
            encoding="utf-8",
        ).strip()
    except subprocess.SubprocessError as exc:
        raise ValueError(f"Unable to inspect Git revisions {base_ref!r} and {target_ref!r}") from exc
    summary = classify_changed_paths(paths)
    summary["base_ref"] = base_ref
    summary["target_ref"] = target_ref
    summary["commit"] = commit_sha
    return summary


def _expand_with_dependencies(
    initial_ids: Sequence[str],
    registry: TestRegistry,
) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()

    def _visit(tid: str) -> None:
        if tid in seen:
            return
        seen.add(tid)
        c = registry.get(tid)
        for dep in c.dependencies:
            _visit(dep)
        ordered.append(tid)

    for tid in initial_ids:
        _visit(tid)
    return ordered


def _toposort_cheapest_first(
    eligible_ids: Sequence[str],
    registry: TestRegistry,
) -> list[TestContract]:
    """Topological sort respecting all test dependencies, tie-breaking by (tier.rank, cost, test_id)."""
    eligible_set = set(eligible_ids)
    indeg: dict[str, int] = {tid: 0 for tid in eligible_set}
    dependents: dict[str, list[str]] = {tid: [] for tid in eligible_set}
    for tid in eligible_set:
        c = registry.get(tid)
        for dep in c.dependencies:
            if dep in eligible_set:
                indeg[tid] += 1
                dependents[dep].append(tid)

    heap: list[tuple[int, int, str]] = []
    for tid, deg in indeg.items():
        if deg == 0:
            c = registry.get(tid)
            heapq.heappush(heap, (c.tier.rank, c.estimated_cost_ms, c.test_id))

    ordered: list[TestContract] = []
    while heap:
        _, _, tid = heapq.heappop(heap)
        ordered.append(registry.get(tid))
        for nxt in dependents[tid]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                nc = registry.get(nxt)
                heapq.heappush(heap, (nc.tier.rank, nc.estimated_cost_ms, nc.test_id))

    if len(ordered) < len(eligible_set):
        seen = {c.test_id for c in ordered}
        raise ValueError(f"Cyclic test dependencies: {sorted(eligible_set - seen)}")
    return ordered


def _build_t4_spec_template(subject_id: str, allow_t4: bool) -> dict[str, Any]:
    """Build a valid Palantiri Level-8 spec template when available, with clean fallback."""
    try:
        import anra_v5.planthir as pl

        if hasattr(pl, "init_spec_template"):
            spec = dict(pl.init_spec_template(backend_id="v8", canary=True))
            clean_id = "".join(ch if ch.isalnum() or ch in ("-", "_") else "-" for ch in subject_id)[:24] or "SUBJECT"
            spec["campaign_id"] = f"GAUNTLET-T4-{clean_id}"
            spec["program"] = "GAUNTLET-T4"
            exec_blk = dict(spec.get("execution", {}))
            exec_blk["owner_authorized"] = bool(allow_t4)
            spec["execution"] = exec_blk
            return spec
    except Exception:
        pass
    return {
        "schema": "anra-planthir-spec-v1",
        "program": "GAUNTLET-T4",
        "subject_id": subject_id,
        "owner_authorized": bool(allow_t4),
    }


def build_execution_plan(
    subject: SubjectManifest,
    budget: BudgetSpec,
    registry: TestRegistry,
    *,
    requested_tests: Sequence[str] | None = None,
    include_dependencies: bool = False,
    panel_id: str = "public_anchor_v1",
    diff_summary: Mapping[str, Any] | None = None,
    external_panel: PanelManifest | None = None,
) -> ExecutionPlan:
    """Select applicable tests cheapest-first, explain every exclusion, and emit T4 proposals if needed."""
    prof_cfg = PROFILE_CONFIGS.get(budget.profile, PROFILE_CONFIGS["standard"])
    eff_panel_id = (
        str(prof_cfg["panel_id"])
        if external_panel is None and panel_id == "public_anchor_v1" and "panel_id" in prof_cfg
        else panel_id
    )
    panel = (
        external_panel
        if external_panel is not None
        else build_panel(eff_panel_id, parents_per_family=int(prof_cfg["parents_per_family"]))
    )

    req_set = {t.strip().upper() for t in requested_tests} if requested_tests else None
    if req_set and (unknown := req_set - set(registry.all_ids())):
        raise ValueError(f"Unknown test IDs: {sorted(unknown)}")
    if requested_tests is not None and not req_set:
        raise ValueError("Explicit test selection must not be empty")
    if req_set and include_dependencies:
        req_set = set(_expand_with_dependencies(sorted(req_set),registry))
    all_contracts = registry.list_tests()
    candidates: list[TestContract] = []
    excluded: list[ExclusionRecord] = []

    caps = subject.capabilities.to_dict()
    for c in all_contracts:
        if req_set is not None:
            if c.test_id not in req_set:
                excluded.append(ExclusionRecord(c.test_id, c.version, "NOT_REQUESTED", "Excluded by explicit --tests filter"))
                continue
        else:
            if subject.subject_kind not in c.applicable_subjects:
                excluded.append(
                    ExclusionRecord(
                        c.test_id,
                        c.version,
                        "NOT_APPLICABLE",
                        f"Subject kind {subject.subject_kind!r} not in applicable_subjects {list(c.applicable_subjects)}",
                    )
                )
                continue
            if budget.profile not in c.profiles:
                excluded.append(
                    ExclusionRecord(
                        c.test_id,
                        c.version,
                        "PROFILE_EXCLUDED",
                        f"Not part of profile {budget.profile!r}",
                    )
                )
                continue

        if c.tier > budget.max_tier:
            excluded.append(
                ExclusionRecord(
                    c.test_id,
                    c.version,
                    "NOT_RUN_TIER_CAP",
                    f"Requires tier {c.tier.value} > max_tier {budget.max_tier.value}",
                )
            )
            continue

        missing_caps = [cap for cap in c.required_capabilities if not caps.get(cap, False)]
        if missing_caps:
            excluded.append(
                ExclusionRecord(
                    c.test_id,
                    c.version,
                    "NOT_RUN_UNSUPPORTED",
                    f"Adapter lacks required capabilities: {missing_caps}",
                )
            )
            continue
        candidates.append(c)

    # Expand dependencies within eligible set, then sort strictly topologically with cheapest-first tie-breaking
    selected_ids_raw = [c.test_id for c in candidates]
    expanded_ids = _expand_with_dependencies(selected_ids_raw, registry)
    eligible_set = {c.test_id for c in candidates}
    ordered_eligible = [tid for tid in expanded_ids if tid in eligible_set]
    final_contracts = _toposort_cheapest_first(ordered_eligible, registry)
    selected_tuple = tuple(c.test_id for c in final_contracts)
    est_ms = sum(c.estimated_cost_ms for c in final_contracts)

    # Preregistered T4 proposal if claim implies matched training comparison (never auto-launched)
    t4_proposals: list[T4ExperimentProposal] = []
    claim_low = subject.intended_claim.lower()
    if budget.profile == "research" or any(k in claim_low for k in ("train", "learn", "causal comparison", "recipe")):
        t4_proposals.append(
            T4ExperimentProposal(
                proposal_id=f"T4-{subject.subject_id[:16]}",
                reason="Causal claims about learning dynamics, data recipes, or optimizer changes require matched training controls.",
                hypothesis=subject.intended_claim or "Matched treatment vs control training comparison",
                required_arms=("control_baseline", "treatment_candidate"),
                estimated_gpu_hours=1.5,
                palantiri_spec_template=_build_t4_spec_template(subject.subject_id, bool(budget.allow_t4_execution)),
                owner_authorization_required=True,
            )
        )

    plan_body = {
        "gauntlet_version": GAUNTLET_VERSION,
        "subject_digest": subject.digest(),
        "budget": budget.to_dict(),
        "panel_id": panel.panel_id,
        "panel_digest": panel.panel_digest,
        "selected_tests": list(selected_tuple),
        "excluded_tests": [e.to_dict() for e in excluded],
    }
    p_digest = canonical_sha256(plan_body)
    return ExecutionPlan(
        plan_id=f"plan-{p_digest[:12]}",
        gauntlet_version=GAUNTLET_VERSION,
        subject=subject,
        budget=budget,
        panel_id=panel.panel_id,
        panel_digest=panel.panel_digest,
        selected_tests=selected_tuple,
        excluded_tests=tuple(excluded),
        estimated_total_ms=est_ms,
        diff_summary=dict(diff_summary or {}),
        t4_proposals=tuple(t4_proposals),
        plan_digest=p_digest,
    )
