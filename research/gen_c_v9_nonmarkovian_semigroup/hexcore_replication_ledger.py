#!/usr/bin/env python3
"""
HEXCORE Gen C-V9 — Donor D23 (Zero-Dependency Pure Python):
Palantiri V9 6-Identity Canonical Receipt & Replication Accounting Ledger
(Direct executable implementation of `palantiri/research/v9/REPLICATION_ACCOUNTING.md`,
commit `386c26f`, + Theorem 57 / CE-61 effective sample size math).

Key guarantees:
  1. Separates 6 canonical typed SHA-256 identities (NEVER hashing timestamps,
     absolute paths, or attempt IDs into scientific identities!):
       - `treatment`
       - `stochastic_ancestry`
       - `sampling`
       - `evaluation`
       - `execution`
       - `selection`
  2. Missing required provenance anchor -> explicit `UNKNOWN_DEPENDENCE` (blocks ONLY
     the affected claim; never guesses independence!).
  3. Atomic reservation + immutable attempt publishing + single compare-and-swap (CAS)
     winner selection with crash-resume reconciliation and zero double-billing.
  4. Separately reports `completed_jobs`, `independent_seed_groups`, `unique_eval_panels`,
     `independent_replications`, `effective_sample_size(rho)`, and deduplicated
     transformed-input inference cache counts (never conflating cache size with N!).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from typing import Any, Mapping, Sequence


SCHEMA_VERSION = "anra-replication-receipt-v1.0"

REQUIRED_ANCHORS: dict[str, tuple[str, ...]] = {
    "treatment": ("architecture", "loss_terms", "optimizer_groups", "recipe", "precision", "exposure"),
    "stochastic_ancestry": ("init_param_digest", "init_rng_seed", "data_order_stream", "world_generator"),
    "sampling": ("latent_world_root", "renderer_orbit", "transformed_input_digest"),
    "evaluation": ("panel_id", "task_commitment", "decoder", "scorer", "budget"),
    "execution": ("job_id", "attempt_id", "worker_id", "hardware"),
    "selection": ("decision_rule", "consulted_panels"),
}

# Strictly excluded from scientific digests so retries/paths/timestamps never mint fake new draws
NON_SCIENTIFIC_KEYS = frozenset({"timestamp", "wall_clock_s", "abs_path", "attempt_id", "job_id", "worker_id"})


def canonical_digest(identity_name: str, payload: Mapping[str, Any], *, strip_non_scientific: bool = True) -> str:
    clean = {}
    for k in sorted(payload.keys()):
        if strip_non_scientific and k in NON_SCIENTIFIC_KEYS:
            continue
        clean[k] = payload[k]
    blob = json.dumps(
        {"schema": SCHEMA_VERSION, "identity": identity_name, "fields": clean},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:24]


@dataclass
class CanonicalReceipt:
    treatment: dict[str, Any]
    stochastic_ancestry: dict[str, Any]
    sampling: dict[str, Any]
    evaluation: dict[str, Any]
    execution: dict[str, Any]
    selection: dict[str, Any]
    score: float | None = None
    checkpoint_verified: bool = True
    export_verified: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    def missing_anchors(self) -> list[str]:
        missing: list[str] = []
        sections = {
            "treatment": self.treatment,
            "stochastic_ancestry": self.stochastic_ancestry,
            "sampling": self.sampling,
            "evaluation": self.evaluation,
            "execution": self.execution,
            "selection": self.selection,
        }
        for sec_name, req_fields in REQUIRED_ANCHORS.items():
            sec = sections[sec_name]
            for f in req_fields:
                if f not in sec or sec[f] is None or sec[f] == "":
                    missing.append(f"{sec_name}.{f}")
        return missing

    def digests(self) -> dict[str, str]:
        return {
            "treatment": canonical_digest("treatment", self.treatment, strip_non_scientific=True),
            "stochastic_ancestry": canonical_digest("stochastic_ancestry", self.stochastic_ancestry, strip_non_scientific=True),
            "init_lineage": canonical_digest(
                "init_lineage",
                {
                    "init_param_digest": self.stochastic_ancestry.get("init_param_digest"),
                    "parent_id": self.stochastic_ancestry.get("parent_id", "root"),
                },
                strip_non_scientific=True,
            ),
            "data_stream": canonical_digest(
                "data_stream",
                {
                    "data_order_stream": self.stochastic_ancestry.get("data_order_stream"),
                    "augmentation_stream": self.stochastic_ancestry.get("augmentation_stream", "default"),
                },
                strip_non_scientific=True,
            ),
            "sampling": canonical_digest("sampling", self.sampling, strip_non_scientific=True),
            "evaluation": canonical_digest("evaluation", self.evaluation, strip_non_scientific=True),
            "execution": canonical_digest("execution", self.execution, strip_non_scientific=False),
            "selection": canonical_digest("selection", self.selection, strip_non_scientific=True),
        }

    def reservation_key(self, campaign: str) -> str:
        d = self.digests()
        return canonical_digest(
            "reservation_key",
            {
                "campaign": campaign,
                "treatment": d["treatment"],
                "stochastic_ancestry": d["stochastic_ancestry"],
                "evaluation": d["evaluation"],
            },
            strip_non_scientific=True,
        )


def effective_sample_size_cluster(group_sizes: Sequence[int], rho: float = 1.0) -> float:
    """Theorem 57 generalized cluster effective sample size for unequal or equal group sizes:
        Var(mean) = sigma^2 * sum_g (m_g + m_g*(m_g - 1)*rho) / (sum_g m_g)^2
        n_eff     = (sum_g m_g)^2 / sum_g (m_g + m_g*(m_g - 1)*rho)
    Matches exact (n*m)/(1 + (m-1)*rho) when all m_g == m!"""
    if not group_sizes:
        return 0.0
    total = sum(int(m) for m in group_sizes)
    if total <= 0:
        return 0.0
    denom = sum(m + m * (m - 1) * float(rho) for m in group_sizes)
    return (total * total) / max(1e-12, denom)


def se_underestimation_factor(m: int, rho: float) -> float:
    """Exact factor by which naive job-count SE underestimates true cluster SE: sqrt(1 + (m-1)*rho)."""
    return math.sqrt(max(1.0, 1.0 + (int(m) - 1) * float(rho)))


class ReplicationAccountingLedger:
    """Donor D23: Atomic Reservation, CAS Winner Selection & Replication Accounting Ledger."""

    def __init__(self, campaign: str) -> None:
        self.campaign = str(campaign)
        self._reservations: dict[str, dict[str, Any]] = {}
        self._attempts: list[dict[str, Any]] = []
        self._winners: dict[str, str] = {}  # reservation_key -> winning attempt_id
        self._inference_cache: dict[str, Any] = {}  # (ckpt, precision, decoder, transformed_text) -> result

    def reserve_and_publish(self, receipt: CanonicalReceipt) -> dict[str, Any]:
        """Materialize identities, check provenance anchors, reserve slot, and record attempt."""
        missing = receipt.missing_anchors()
        digests = receipt.digests()
        res_key = receipt.reservation_key(self.campaign)
        attempt_id = str(receipt.execution.get("attempt_id", f"att_{len(self._attempts)}"))

        if missing:
            record = {
                "attempt_id": attempt_id,
                "reservation_key": res_key,
                "status": "UNKNOWN_DEPENDENCE",
                "missing_anchors": missing,
                "digests": digests,
                "receipt": receipt,
            }
            self._attempts.append(record)
            return {"status": "UNKNOWN_DEPENDENCE", "missing_anchors": missing, "reservation_key": res_key}

        if res_key not in self._reservations:
            self._reservations[res_key] = {
                "reservation_key": res_key,
                "first_attempt_id": attempt_id,
                "relation": "NEW_INDEPENDENT_SLOT",
            }
            relation = "NEW_INDEPENDENT_SLOT"
        else:
            relation = "REPEATABILITY_OR_RETRY_REUSE"

        record = {
            "attempt_id": attempt_id,
            "reservation_key": res_key,
            "status": "PUBLISHED",
            "relation": relation,
            "digests": digests,
            "receipt": receipt,
        }
        self._attempts.append(record)
        return {
            "status": "PUBLISHED",
            "relation": relation,
            "reservation_key": res_key,
            "attempt_id": attempt_id,
        }

    def select_winner_cas(self, reservation_key: str, attempt_id: str) -> dict[str, Any]:
        """Single compare-and-swap winner selection after verifying checkpoint & export."""
        matches = [a for a in self._attempts if a["reservation_key"] == reservation_key and a["attempt_id"] == attempt_id]
        if not matches:
            return {"selected": False, "reason": "attempt_not_found"}
        att = matches[0]
        if att["status"] != "PUBLISHED":
            return {"selected": False, "reason": att["status"]}
        rec: CanonicalReceipt = att["receipt"]
        if not (rec.checkpoint_verified and rec.export_verified):
            return {"selected": False, "reason": "artifact_unverified"}

        if reservation_key in self._winners:
            return {
                "selected": False,
                "reason": "already_selected_cas",
                "winning_attempt_id": self._winners[reservation_key],
            }
        self._winners[reservation_key] = attempt_id
        return {"selected": True, "winning_attempt_id": attempt_id}

    def reconcile_after_crash(self) -> list[str]:
        """Crash recovery: select deterministic verified winner for any published reservation lacking a winner."""
        reconciled: list[str] = []
        for res_key in sorted(self._reservations.keys()):
            if res_key in self._winners:
                continue
            for att in self._attempts:
                if att["reservation_key"] == res_key and att["status"] == "PUBLISHED":
                    rec: CanonicalReceipt = att["receipt"]
                    if rec.checkpoint_verified and rec.export_verified:
                        self._winners[res_key] = att["attempt_id"]
                        reconciled.append(res_key)
                        break
        return reconciled

    def cache_lookup_or_compute(
        self,
        *,
        checkpoint_digest: str,
        precision: str,
        decoder: str,
        transformed_text: str,
        compute_fn: Any,
    ) -> tuple[Any, bool]:
        """Deduplicate fresh inference by (checkpoint, precision, decoder, transformed_text)
        without ever inflating statistical sample size."""
        ck = canonical_digest(
            "inference_cache",
            {
                "checkpoint_digest": checkpoint_digest,
                "precision": precision,
                "decoder": decoder,
                "transformed_text": transformed_text,
            },
            strip_non_scientific=False,
        )
        if ck in self._inference_cache:
            return self._inference_cache[ck], True
        val = compute_fn(transformed_text)
        self._inference_cache[ck] = val
        return val, False

    @staticmethod
    def assert_comparable(rec_a: CanonicalReceipt, rec_b: CanonicalReceipt, *, estimand: str = "treatment_effect") -> dict[str, Any]:
        """Verify two receipts share compatible evaluation & estimand anchors (Palantiri V9 fixture #4)."""
        da = rec_a.digests()
        db = rec_b.digests()
        if rec_a.missing_anchors() or rec_b.missing_anchors():
            return {"comparable": False, "reason": "UNKNOWN_DEPENDENCE"}
        if da["evaluation"] != db["evaluation"]:
            return {"comparable": False, "reason": "evaluation_mismatch_task_or_decoder"}
        if estimand == "paired_optimizer":
            paired_init = (da["init_lineage"] == db["init_lineage"]) and (da["data_stream"] == db["data_stream"])
            return {
                "comparable": True,
                "paired_variance_reduction": paired_init,
                "distinct_treatments": da["treatment"] != db["treatment"],
            }
        return {"comparable": True, "distinct_treatments": da["treatment"] != db["treatment"]}

    def summarize_accounting(self, *, treatment_digest: str | None = None, rho_within_seed: float = 1.0) -> dict[str, Any]:
        """Recompute completed jobs, independent init/seed groups, data streams, panels,
        and effective sample size strictly from recorded receipts."""
        valid = [a for a in self._attempts if a["status"] == "PUBLISHED"]
        unknown = [a for a in self._attempts if a["status"] == "UNKNOWN_DEPENDENCE"]
        if treatment_digest is not None:
            valid = [a for a in valid if a["digests"]["treatment"] == treatment_digest]

        init_groups: dict[str, int] = {}
        init_seed_labels: dict[str, set[str]] = {}
        data_streams: set[str] = set()
        eval_panels: set[str] = set()
        unique_slots: set[str] = set()
        for a in valid:
            d = a["digests"]
            ig = d["init_lineage"]
            init_groups[ig] = init_groups.get(ig, 0) + 1
            seed_lbl = str(a["receipt"].stochastic_ancestry.get("init_rng_seed"))
            init_seed_labels.setdefault(ig, set()).add(seed_lbl)
            data_streams.add(d["data_stream"])
            eval_panels.add(d["evaluation"])
            unique_slots.add(a["reservation_key"])

        copied_init_varied_seed = any(len(lbls) > 1 for lbls in init_seed_labels.values())
        group_counts = list(init_groups.values())
        n_eff = effective_sample_size_cluster(group_counts, rho=rho_within_seed)
        return {
            "completed_jobs": len(valid),
            "unknown_dependence_attempts": len(unknown),
            "unique_winners_selected": len(self._winners),
            "independent_init_groups": len(init_groups),
            "unique_data_streams": len(data_streams),
            "unique_eval_panels": len(eval_panels),
            "unique_reservation_slots": len(unique_slots),
            "effective_sample_size_rho": round(n_eff, 6),
            "copied_init_with_varied_seed_detected": copied_init_varied_seed,
            "inference_cache_unique_entries": len(self._inference_cache),
            "claim_unresolved": len(unknown) > 0,
        }
