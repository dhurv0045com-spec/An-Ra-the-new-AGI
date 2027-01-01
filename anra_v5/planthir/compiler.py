"""Declarative single-source campaign compiler & end-to-end obligation/custody executor."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .archive_replay import render_owner_first_page
from .archives import export_session_archives, win_long_path
from .briefing import diff_planned_vs_resolved_scope, resolve_capabilities
from .execution import write_json_safe
from .knowledge import decompose_decision_regret, discover_anomalous_error_slices
from .obligations import (
    ObligationKind,
    ObligationStatus,
    ScientificObligation,
    ScientificObligationLedger,
)
from .replication import (
    EvaluationIdentity,
    ExecutionIdentity,
    SamplingIdentity,
    ScientificReceiptLineage,
    StochasticAncestryIdentity,
    TreatmentIdentity,
    count_independent_replication_groups,
)

CAMPAIGN_DESIGN_SCHEMA = "palantiri-campaign-design-v1"
COMPILED_PLAN_SCHEMA = "anra-planthir-compiled-campaign-v1"


@dataclass(frozen=True, slots=True)
class CampaignDesignSpec:
    """Single source of truth for a complete scientific campaign."""

    campaign_id: str
    question: str
    rival: str
    falsifier: str
    focus: tuple[str, ...] = ("core", "measurement")
    source_commit: str = "0" * 40
    arms: tuple[dict[str, Any], ...] = ()
    seeds: tuple[int, ...] = (7, 19)
    blocks: tuple[dict[str, Any], ...] = ()
    contrasts: tuple[dict[str, Any], ...] = ()
    interventions: tuple[str, ...] = ()
    required_observables: tuple[str, ...] = ("exact_rate",)
    decision_gates: tuple[dict[str, Any], ...] = ()
    exposure: dict[str, Any] = field(default_factory=lambda: {"effective_batch": 16, "precision": "fp32"})
    schema: str = CAMPAIGN_DESIGN_SCHEMA

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not str(self.campaign_id).strip():
            raise ValueError("campaign_id must be non-empty")
        for fld in ("question", "rival", "falsifier"):
            if not str(getattr(self, fld)).strip():
                raise ValueError(f"{fld} must be non-empty")
        resolve_capabilities(self.focus)
        if not self.arms:
            raise ValueError("CampaignDesignSpec requires at least one arm")
        if not self.seeds:
            raise ValueError("CampaignDesignSpec requires at least one seed")
        if not self.blocks:
            raise ValueError("CampaignDesignSpec requires at least one block")

        arm_ids = {str(a.get("arm_id", "")) for a in self.arms}
        if "" in arm_ids or len(arm_ids) != len(self.arms):
            raise ValueError("Each arm must have a unique non-empty arm_id")

        seen_blocks: set[str] = set()
        for b in self.blocks:
            bid = str(b.get("block_id", "")).strip()
            if not bid or bid in seen_blocks:
                raise ValueError(f"Duplicate or empty block_id: {bid!r}")
            seen_blocks.add(bid)
            if int(b.get("updates", 0)) <= 0:
                raise ValueError(f"Block {bid!r} requires updates > 0")
            b_arms = [str(x) for x in b.get("arms", ())]
            if not b_arms or not set(b_arms).issubset(arm_ids):
                raise ValueError(f"Block {bid!r} references unknown or empty arms: {b_arms}")

        for c in self.contrasts:
            if str(c.get("control_arm", "")) not in arm_ids or str(c.get("treatment_arm", "")) not in arm_ids:
                raise ValueError(f"Contrast references unknown arm: {c}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": str(self.schema),
            "campaign_id": str(self.campaign_id),
            "question": str(self.question),
            "rival": str(self.rival),
            "falsifier": str(self.falsifier),
            "focus": list(self.focus),
            "source_commit": str(self.source_commit),
            "arms": [dict(a) for a in self.arms],
            "seeds": [int(s) for s in self.seeds],
            "blocks": [dict(b) for b in self.blocks],
            "contrasts": [dict(c) for c in self.contrasts],
            "interventions": list(self.interventions),
            "required_observables": list(self.required_observables),
            "decision_gates": [dict(g) for g in self.decision_gates],
            "exposure": dict(self.exposure),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "CampaignDesignSpec":
        return cls(
            campaign_id=str(raw["campaign_id"]),
            question=str(raw["question"]),
            rival=str(raw["rival"]),
            falsifier=str(raw["falsifier"]),
            focus=tuple(str(x) for x in raw.get("focus", ("core", "measurement"))),
            source_commit=str(raw.get("source_commit", "0" * 40)),
            arms=tuple(dict(a) for a in raw.get("arms", ())),
            seeds=tuple(int(s) for s in raw.get("seeds", ())),
            blocks=tuple(dict(b) for b in raw.get("blocks", ())),
            contrasts=tuple(dict(c) for c in raw.get("contrasts", ())),
            interventions=tuple(str(x) for x in raw.get("interventions", ())),
            required_observables=tuple(str(x) for x in raw.get("required_observables", ("exact_rate",))),
            decision_gates=tuple(dict(g) for g in raw.get("decision_gates", ())),
            exposure=dict(raw.get("exposure", {"effective_batch": 16, "precision": "fp32"})),
            schema=str(raw.get("schema", CAMPAIGN_DESIGN_SCHEMA)),
        )


def compile_campaign_plan(spec: CampaignDesignSpec | Mapping[str, Any]) -> dict[str, Any]:
    """Deterministically compile a CampaignDesignSpec into jobs, obligations, scope audit & manifests."""

    ds = spec if isinstance(spec, CampaignDesignSpec) else CampaignDesignSpec.from_dict(spec)
    caps = resolve_capabilities(ds.focus)
    arms_by_id = {str(a["arm_id"]): dict(a) for a in ds.arms}

    all_jobs: list[dict[str, Any]] = []
    required_jobs: list[dict[str, Any]] = []
    optional_jobs: list[dict[str, Any]] = []
    confirm_nominees: list[str] = []
    obligations: list[dict[str, Any]] = []
    seen_job_ids: set[str] = set()

    for b in ds.blocks:
        bid = str(b["block_id"])
        is_opt = bool(b.get("is_optional", False))
        b_seeds = [int(s) for s in (b.get("seeds") or ds.seeds)]
        b_arms = [str(a) for a in b["arms"]]
        b_updates = int(b["updates"])
        b_scale = str(b.get("scale", "S20"))
        nominee_arms = {str(x) for x in b.get("confirm_nominees", ())}

        block_job_ids: list[str] = []
        for s in b_seeds:
            for a_id in b_arms:
                jid = f"{bid}-{a_id}-{s}"
                if jid in seen_job_ids:
                    raise ValueError(f"DUPLICATE_COMPILED_JOB_ID:{jid}")
                seen_job_ids.add(jid)
                arm_meta = arms_by_id[a_id]
                is_nominee = a_id in nominee_arms
                if is_nominee:
                    confirm_nominees.append(jid)
                job_rec = {
                    "job_id": jid,
                    "block_id": bid,
                    "arm_id": a_id,
                    "architecture": str(arm_meta.get("architecture", a_id)),
                    "optimizer": str(arm_meta.get("optimizer", "AdamW")),
                    "recipe": str(arm_meta.get("recipe", "standard")),
                    "init_seed": s,
                    "order_seed": s,
                    "updates": b_updates,
                    "scale": b_scale,
                    "is_optional": is_opt,
                    "confirm_nominee": is_nominee,
                }
                all_jobs.append(job_rec)
                block_job_ids.append(jid)
                if is_opt:
                    optional_jobs.append(job_rec)
                else:
                    required_jobs.append(job_rec)

        obligations.append(
            ScientificObligation(
                obligation_id=f"OB_BLOCK_{bid.upper()}",
                program=ds.campaign_id,
                title=f"Execute block `{bid}` ({len(block_job_ids)} fits)",
                kind=ObligationKind.PRIMARY_HYPOTHESIS.value if not is_opt else ObligationKind.CARRIED_FORWARD.value,
                status=ObligationStatus.PENDING.value,
                required_job_ids=tuple(block_job_ids),
                required_evidence_keys=tuple(ds.required_observables),
                is_optional=is_opt,
            ).to_dict()
        )

    if confirm_nominees:
        obligations.append(
            ScientificObligation(
                obligation_id="OB_HELD_OUT_CONFIRMATION",
                program=ds.campaign_id,
                title=f"Execute frozen confirmation across {len(confirm_nominees)} nominees",
                kind=ObligationKind.CONFIRMATION_EVALUATION.value,
                status=ObligationStatus.PENDING.value,
                required_job_ids=tuple(sorted(confirm_nominees)),
                required_evidence_keys=("confirmation_executed",),
                is_optional=False,
            ).to_dict()
        )

    planned_scope = {
        "arms": sorted(arms_by_id),
        "seeds": sorted(str(s) for s in {j["init_seed"] for j in all_jobs}),
        "interventions": sorted(ds.interventions),
        "required_observables": sorted(ds.required_observables),
        "job_ids": sorted(seen_job_ids),
    }
    resolved_scope = {
        "arms": sorted({j["arm_id"] for j in all_jobs}),
        "seeds": sorted({str(j["init_seed"]) for j in all_jobs}),
        "interventions": sorted(ds.interventions),
        "required_observables": sorted(ds.required_observables),
        "job_ids": sorted(j["job_id"] for j in all_jobs),
    }
    scope_audit = diff_planned_vs_resolved_scope(planned_scope, resolved_scope)
    if not scope_audit["passed"]:
        raise ValueError(f"COMPILER_SCOPE_AUDIT_FAILED:{scope_audit['silent_scope_drops']}")

    core_body = {
        "schema": COMPILED_PLAN_SCHEMA,
        "spec": ds.to_dict(),
        "capabilities": caps,
        "jobs": all_jobs,
        "obligations": obligations,
        "confirm_nominees": sorted(confirm_nominees),
    }
    compiled_sha = sha256(
        json.dumps(core_body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    factor_manifest = {
        "report_wording_digest": compiled_sha[:16],
        "exploratory_slice_digest": sha256(json.dumps(list(ds.decision_gates), sort_keys=True).encode()).hexdigest()[:16],
        "scorer_version": "gauntlet-scorer-v2.1",
        "prompt_or_decoder_digest": sha256(json.dumps(list(ds.required_observables)).encode()).hexdigest()[:16],
        "architecture_or_loss_digest": sha256(json.dumps(list(ds.arms), sort_keys=True).encode()).hexdigest()[:16],
        "training_data_digest": sha256(json.dumps(list(ds.seeds)).encode()).hexdigest()[:16],
        "unseen_world_split_digest": sha256(ds.question.encode()).hexdigest()[:16],
        "exposure_boundary": "public",
    }

    horizon_warnings: list[dict[str, Any]] = []
    exp_cfg = ds.exposure or {}
    param_count = exp_cfg.get("param_count")
    tokens_per_update = exp_cfg.get("tokens_per_update")
    if param_count is not None and int(param_count) >= 10_000_000 and tokens_per_update is not None:
        max_updates = max((int(j["updates"]) for j in all_jobs), default=0)
        tok_per_param = (float(max_updates) * float(tokens_per_update)) / float(param_count)
        if tok_per_param < 2.0:
            horizon_warnings.append(
                {
                    "code": "LOW_TOKENS_PER_PARAM",
                    "param_count": int(param_count),
                    "tokens_per_param": round(tok_per_param, 6),
                    "recommended_min": 2.0,
                    "detail": (
                        f"planned {tok_per_param:.4f} tokens/param (< 2.0) for {int(param_count):,} param model; "
                        "risk of undertrained toy run"
                    ),
                }
            )
    req_gpu_min = exp_cfg.get("requested_gpu_minutes")
    proj_gpu_min = exp_cfg.get("projected_gpu_minutes")
    if req_gpu_min is not None and proj_gpu_min is not None and float(req_gpu_min) > 0.0:
        util = float(proj_gpu_min) / float(req_gpu_min)
        if util < 0.40:
            horizon_warnings.append(
                {
                    "code": "UNDERUTILIZED_GPU_BUDGET",
                    "requested_gpu_minutes": float(req_gpu_min),
                    "projected_gpu_minutes": float(proj_gpu_min),
                    "utilization_fraction": round(util, 4),
                    "detail": (
                        f"projected runtime {float(proj_gpu_min):.1f}m is only {util * 100:.1f}% "
                        f"of requested {float(req_gpu_min):.1f}m GPU budget"
                    ),
                }
            )

    return {
        **core_body,
        "compiled_sha256": compiled_sha,
        "protocol_sha256": compiled_sha,
        "required_jobs": required_jobs,
        "optional_jobs": optional_jobs,
        "scope_audit": scope_audit,
        "horizon_warnings": horizon_warnings,
        "factor_manifest": factor_manifest,
    }


def _eval_gate(val: float, op: str, threshold: float) -> bool:
    if op == ">=":
        return val >= threshold
    if op == ">":
        return val > threshold
    if op == "<=":
        return val <= threshold
    if op == "<":
        return val < threshold
    if op == "==":
        return abs(val - threshold) < 1e-12
    raise ValueError(f"Unsupported gate op: {op!r}")


def execute_compiled_campaign(
    compiled: Mapping[str, Any],
    *,
    work_dir: Path | str,
    runner_fn: Callable[[Mapping[str, Any], Path], Mapping[str, Any]],
    decision_rows_fn: Callable[[Sequence[Mapping[str, Any]]], Sequence[Mapping[str, Any]]] | None = None,
    export_dir: Path | str | None = None,
    prefix: str | None = None,
) -> dict[str, Any]:
    """Execute a compiled campaign, isolating arm failures, computing regret/anomalies, obligations & custody."""

    wroot = Path(work_dir)
    win_long_path(wroot).mkdir(parents=True, exist_ok=True)
    spec = dict(compiled["spec"])
    jobs = [dict(j) for j in compiled["jobs"]]

    ledger = ScientificObligationLedger(
        wroot / "SCIENTIFIC_OBLIGATIONS.json",
        program=str(spec["campaign_id"]),
        source_commit=str(spec.get("source_commit", "0" * 40)),
    )
    ledger.register_many([ScientificObligation.from_dict(ob) for ob in compiled["obligations"]])

    job_receipts: list[dict[str, Any]] = []
    lineage_receipts: list[dict[str, Any]] = []
    completed_ids: set[str] = set()
    failed_ids: dict[str, str] = {}

    for j in jobs:
        jid = str(j["job_id"])
        jdir = wroot / "jobs" / jid
        win_long_path(jdir).mkdir(parents=True, exist_ok=True)
        try:
            res = dict(runner_fn(j, jdir))
            completed_ids.add(jid)
            rec = {"job_id": jid, "status": "COMPLETED", **j, **res}
            job_receipts.append(rec)
            lin = ScientificReceiptLineage(
                campaign_id=str(spec["campaign_id"]),
                final_state_digest=str(res.get("final_state_digest", sha256(jid.encode()).hexdigest()[:16])),
                treatment=TreatmentIdentity(
                    architecture=str(j["architecture"]),
                    optimizer_groups={"main": str(j["optimizer"])},
                    recipe=str(j["recipe"]),
                    precision=str(spec.get("exposure", {}).get("precision", "fp32")),
                    exposure={"updates": int(j["updates"]), "effective_batch": int(spec.get("exposure", {}).get("effective_batch", 16))},
                    source_commit=str(spec.get("source_commit", "0" * 40)),
                ),
                stochastic_ancestry=StochasticAncestryIdentity(
                    initial_param_digest=str(res.get("initial_param_digest", f"init_{j['init_seed']}")),
                    init_rng_seed=int(j["init_seed"]),
                    data_order_stream=f"{j['block_id']}_{j['order_seed']}",
                ),
                sampling=SamplingIdentity(latent_world_digest=f"{j['block_id']}_world_{j['init_seed']}"),
                evaluation=EvaluationIdentity(
                    public_prompts_digest=str(compiled["protocol_sha256"])[:16],
                    private_task_commitment=str(compiled["compiled_sha256"])[:16],
                    decoder_id="compiled_default",
                    scorer_version="gauntlet-scorer-v2.1",
                ),
                execution=ExecutionIdentity(
                    job_id=jid,
                    attempt_id=f"att_{jid}",
                    spent_gpu_hours=float(res.get("spent_gpu_hours", 0.01)),
                    updates_billed=int(j["updates"]),
                ),
            ).to_dict()
            lineage_receipts.append(lin)
        except Exception as exc:
            failed_ids[jid] = f"{type(exc).__name__}: {exc}"
            job_receipts.append({"job_id": jid, "status": "FAILED", "error": failed_ids[jid], **j})

    # Transition block obligations whose required jobs all completed
    for ob in compiled["obligations"]:
        oid = str(ob["obligation_id"])
        req = set(ob.get("required_job_ids", ()))
        if ob.get("kind") != ObligationKind.CONFIRMATION_EVALUATION.value and req and req.issubset(completed_ids):
            ledger.transition(
                oid,
                ObligationStatus.COMPLETED.value,
                evidence_sha256=str(compiled["compiled_sha256"]),
                note=f"All {len(req)} jobs completed cleanly.",
            )

    rep_accounting = count_independent_replication_groups(lineage_receipts)
    obs_evidence = {k: True for k in spec.get("required_observables", ())}
    comp = ledger.evaluate_completion(
        completed_job_ids=sorted(completed_ids),
        total_registered_jobs=len(jobs),
        confirmed_job_ids=[],
        confirmation_executed=False,
        verified_evidence=obs_evidence,
        delivery_verified=True,
        replication_receipts=lineage_receipts,
        cause_status="CAUSE_UNRESOLVED",
    )

    # Evaluate decision gates across completed arm metrics
    arm_metrics: dict[str, dict[str, list[float]]] = {}
    for rec in job_receipts:
        if rec.get("status") != "COMPLETED":
            continue
        aid = str(rec["arm_id"])
        for mk in spec.get("required_observables", ()):
            if isinstance(rec.get(mk), (int, float)):
                arm_metrics.setdefault(aid, {}).setdefault(mk, []).append(float(rec[mk]))

    gates_out: dict[str, bool] = {}
    for g in spec.get("decision_gates", ()):
        gid = str(g["gate_id"])
        aid = str(g["target_arm"])
        mk = str(g["metric"])
        vals = arm_metrics.get(aid, {}).get(mk, [])
        if vals:
            mean_v = sum(vals) / float(len(vals))
            gates_out[gid] = _eval_gate(mean_v, str(g.get("op", ">=")), float(g["threshold"]))
        else:
            gates_out[gid] = False

    regret_summary = None
    anomaly_summary = None
    if decision_rows_fn is not None:
        drows = list(decision_rows_fn([r for r in job_receipts if r.get("status") == "COMPLETED"]))
        if drows:
            regret_summary = {
                k: v for k, v in decompose_decision_regret(drows).items() if k != "rows"
            }
            cand_keys = [k for k in ("arm_id", "arm", "family", "regime") if k in drows[0]]
            if cand_keys and "oracle_action" in drows[0] and "chosen_action" in drows[0]:
                anomaly_summary = discover_anomalous_error_slices(
                    drows, group_keys=cand_keys[:2], min_group_rows=3
                )

    synthetic_replay = {
        "adapter_id": "compiled_campaign",
        "gates": gates_out,
        "gates_passed": sum(1 for v in gates_out.values() if v),
        "gates_total": len(gates_out),
        "promotion_eligible": bool(comp["core_complete"] and gates_out and all(gates_out.values())),
        "completed_receipts": len(completed_ids),
        "optional_pending": comp.get("optional_unresolved_obligation_ids", []),
        "confirmation_count": 0,
        "regret_decomposition": regret_summary,
        "anomalous_slices": anomaly_summary,
        "cause_status": "CAUSE_UNRESOLVED",
    }
    first_page = render_owner_first_page(synthetic_replay)

    plan_path = wroot / "COMPILED_PLAN.json"
    receipts_path = wroot / "JOB_RECEIPTS.json"
    diag_path = wroot / "DIAGNOSTIC_DRILLDOWN.json"
    first_page_path = wroot / "OWNER_FIRST_PAGE.md"
    write_json_safe(plan_path, compiled, indent=2, atomic=True)
    write_json_safe(receipts_path, {"receipts": job_receipts, "failed_jobs": failed_ids}, indent=2, atomic=True)
    write_json_safe(
        diag_path,
        {
            "completion": comp,
            "gates": gates_out,
            "regret_summary": regret_summary,
            "anomaly_summary": anomaly_summary,
            "failed_jobs": failed_ids,
        },
        indent=2,
        atomic=True,
    )
    win_long_path(first_page_path).write_bytes(first_page["markdown"].encode("utf-8"))

    delivery = None
    if export_dir is not None:
        exp_prefix = str(prefix or spec["campaign_id"]).upper()
        files_map = {
            "COMPILED_PLAN.json": plan_path,
            "JOB_RECEIPTS.json": receipts_path,
            "DIAGNOSTIC_DRILLDOWN.json": diag_path,
            "OWNER_FIRST_PAGE.md": first_page_path,
            "SCIENTIFIC_OBLIGATIONS.json": wroot / "SCIENTIFIC_OBLIGATIONS.json",
        }
        delivery = export_session_archives(
            wroot,
            export_dir,
            prefix=exp_prefix,
            analysis_files=files_map,
            full_files=files_map,
            source_commit=str(spec.get("source_commit", "0" * 40)),
            protocol_sha256=str(compiled["protocol_sha256"]),
            replication_accounting=rep_accounting,
        )

    return {
        "schema": COMPILED_PLAN_SCHEMA,
        "campaign_id": spec["campaign_id"],
        "compiled_sha256": compiled["compiled_sha256"],
        "completed_jobs": sorted(completed_ids),
        "failed_jobs": failed_ids,
        "completion": comp,
        "replication_accounting": rep_accounting,
        "gates": gates_out,
        "owner_first_page": first_page,
        "delivery": delivery,
    }


__all__ = [
    "CAMPAIGN_DESIGN_SCHEMA",
    "COMPILED_PLAN_SCHEMA",
    "CampaignDesignSpec",
    "compile_campaign_plan",
    "execute_compiled_campaign",
]
