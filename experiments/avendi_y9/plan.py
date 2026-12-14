"""Programmatic Y9 job ledger, dependency DAG, and ScientificObligationLedger."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from anra_v5.palantiri import ObligationKind, ObligationStatus, ScientificObligation, ScientificObligationLedger
from . import CAMPAIGN_ID, PROGRAM, SEEDS
from . import capacity, cognition, continual, growth, programs, scaling

MODULES = (scaling, capacity, growth, programs, continual, cognition)


def registry() -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for mod in MODULES:
        for row in mod.jobs():
            jid = str(row["id"])
            if jid in rows:
                raise ValueError(f"duplicate job ID: {jid}")
            rows[jid] = dict(row)
    return rows


def protocol_digest(rows: dict[str, dict[str, Any]] | None = None) -> str:
    data = rows if rows is not None else registry()
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def summary() -> dict[str, Any]:
    rows = registry()
    by_stage: dict[str, int] = {}
    by_worker: dict[str, int] = {}
    for row in rows.values():
        by_stage[str(row["stage"])] = by_stage.get(str(row["stage"]), 0) + 1
        by_worker[str(row["worker"])] = by_worker.get(str(row["worker"]), 0) + 1
    return {
        "campaign_id": CAMPAIGN_ID,
        "program": PROGRAM,
        "seeds": list(SEEDS),
        "total_jobs": len(rows),
        "by_stage": by_stage,
        "by_worker": by_worker,
        "protocol_sha256": protocol_digest(rows),
    }


def build_obligation_ledger(ledger_path: Path | str, rows: dict[str, dict[str, Any]] | None = None) -> ScientificObligationLedger:
    data = rows if rows is not None else registry()
    ledger = ScientificObligationLedger(Path(ledger_path), program=PROGRAM)

    def ids_for(stages: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(sorted(k for k, v in data.items() if v.get("stage") in stages))

    specs = (
        ("H1a_scaling_factorial", "Confirm 2x2 scaling repairs (cosine x LR) + expansion on sealed panels",
         ObligationKind.PRIMARY_HYPOTHESIS.value, ("S1_compact", "S1_factorial", "S1_control", "S1_expansion")),
        ("H1b_cross_arch_repairs", "Confirm repaired multihead/continuous/hybrid/transformer vs un-repaired large",
         ObligationKind.CAUSAL_INTERVENTION.value, ("S1_cross_arch",)),
        ("H2a_deconfound_curriculum", "Separate curriculum ordering from routing & distribution diversity",
         ObligationKind.EXPOSURE_MATCHED_COMPARISON.value, ("S2_deconfound", "S2_curriculum")),
        ("H2b_useful_capacity", "Establish positive capacity scaling via FactorizedModularCore vs width-only",
         ObligationKind.MECHANISM_AUDIT.value, ("S2_useful_capacity",)),
        ("H3_growth_into_intelligence", "Verify function-preserving growth enables new skill acquisition",
         ObligationKind.PRIMARY_HYPOTHESIS.value, ("S3_growth",)),
        ("H4_general_programs", "Solve shortcut-free programs with counterfactual & depth extrapolation gates",
         ObligationKind.PRIMARY_HYPOTHESIS.value, ("S4_programs",)),
        ("H5_continual_adaptive", "Unify continual transfer, competence-adaptive data, & strategy selection",
         ObligationKind.PRIMARY_HYPOTHESIS.value, ("S5_continual", "S5_data_engine", "S5_strategy")),
        ("H6_cognition_suite", "Verify slot-aligned reader, REVISE_RESTART control, ABSENT+recency memory, & learned acquisition",
         ObligationKind.PRIMARY_HYPOTHESIS.value, ("S6_reader", "S6_control", "S6_memory", "S6_acquisition")),
    )
    for oid, title, kind, stages in specs:
        ledger.register(
            ScientificObligation(
                obligation_id=oid,
                program=PROGRAM,
                title=title,
                kind=kind,
                status=ObligationStatus.PENDING.value,
                required_job_ids=ids_for(stages),
                required_evidence_keys=("DONE.json", "RESULT.json"),
            )
        )
    ledger.register(
        ScientificObligation(
            obligation_id="CONFIRM_SEALED_COHORT",
            program=PROGRAM,
            title="Independent sealed confirmation & transfer evaluation across ALL S1 arms (no tie-break discard)",
            kind=ObligationKind.CONFIRMATION_EVALUATION.value,
            status=ObligationStatus.PENDING.value,
            required_job_ids=tuple(sorted(data.keys())),
            required_evidence_keys=("confirmation/scores.json", "confirmation/confirm_evidence.jsonl"),
        )
    )
    return ledger
