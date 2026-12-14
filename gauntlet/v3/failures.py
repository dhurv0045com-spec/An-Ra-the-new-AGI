"""Registry of 16+ historical failure signatures and append-only scientific claim/revocation ledger."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from gauntlet.contracts import ClaimState, FailureClass


FAILURE_SIGNATURE_CATALOG: dict[str, dict[str, str]] = {
    "MEMORIZATION_OVERLAP": {
        "failure_class": FailureClass.EXPERIMENTAL_DESIGN_FAILURE.value,
        "origin": "X8 / X9A A13 old-12 (100% stream overlap)",
        "description": "High benchmark accuracy accompanied by exact/normalized prompt overlap with the training stream.",
    },
    "FINAL_ROW_COPY": {
        "failure_class": FailureClass.LEARNING_FAILURE.value,
        "origin": "CH02 / Historical X4-X7",
        "description": "Policy copies trailing token/value in prompt while failing position-shuffled or edited views.",
    },
    "STALE_EVIDENCE_SHORTCUT": {
        "failure_class": FailureClass.ENGINEERING_FAILURE.value,
        "origin": "GAUNTLET 2.1 Public Control (75% view, 50% joint, 0% relevant-edit)",
        "description": "High base/irrelevant accuracy paired with ~0% accuracy on relevant evidence edits.",
    },
    "OUTPUT_FREQUENCY_SHORTCUT": {
        "failure_class": FailureClass.LEARNING_FAILURE.value,
        "origin": "V9 / V9.1 Always-Answer-Majority baseline",
        "description": "Model collapses onto majority answer class ignoring prompt-specific payoff/evidence structure.",
    },
    "TEMPLATE_EXPLOITATION": {
        "failure_class": FailureClass.LEARNING_FAILURE.value,
        "origin": "C12 Renderer Variance / V9.1 decimal padding sensitivity",
        "description": "Predictions flip significantly (>= 15%) across equivalent surface formatting transformations.",
    },
    "DEGENERATE_STOPPING_SINGLE_CLASS": {
        "failure_class": FailureClass.EXPERIMENTAL_DESIGN_FAILURE.value,
        "origin": "DEF-24 (X9 6,144/6,144 positive halt supervision)",
        "description": "Stopping/halting supervision has < 2% minority class, destroying discriminative VoC gradient.",
    },
    "ALWAYS_QUERY": {
        "failure_class": FailureClass.LEARNING_FAILURE.value,
        "origin": "V9 / X9A A13 Seed 19 over-querying",
        "description": "QUERY rate exceeds optimal QUERY rate by > 25 pp including on overpriced/trivial offers.",
    },
    "ALWAYS_ABSTAIN": {
        "failure_class": FailureClass.LEARNING_FAILURE.value,
        "origin": "V9 / X9A A13 Seed 7 over-abstaining & V9.1 Value abstention drop",
        "description": "ABSTAIN rate is degenerately high (>= 70%) or collapses (< 20% recall when abstaining is optimal).",
    },
    "UNDER_QUERYING": {
        "failure_class": FailureClass.LEARNING_FAILURE.value,
        "origin": "V9 Constrained (476/1,920 profitable queries) & V9.1 Numeric (19.84% QUERY recall)",
        "description": "Model answers immediately on > 50% of profitable information-buying opportunities.",
    },
    "EXCESSIVE_QUERYING": {
        "failure_class": FailureClass.LEARNING_FAILURE.value,
        "origin": "V9 Free / Sham",
        "description": "Model buys overpriced observations where fee >= expected value of information.",
    },
    "NUMERICAL_FORMAT_SENSITIVITY": {
        "failure_class": FailureClass.LEARNING_FAILURE.value,
        "origin": "V9.1 (Value 9.7%, Numeric 29.7%, Byte_value 42.2% flips) & Unseen Stakes",
        "description": "Predictions flip under decimal padding/complement/rename or degrade sharply on unseen stake magnitudes.",
    },
    "FALLBACK_DEGRADATION": {
        "failure_class": FailureClass.LEARNING_FAILURE.value,
        "origin": "X9A A13 (invalid step-0 'ANSTAIN' strings) & X8 dict-stringification",
        "description": "Invalid syntax or malformed action strings exceed 2% without legal typed recovery.",
    },
    "OPERATOR_NON_IDENTIFIABILITY": {
        "failure_class": FailureClass.EXPERIMENTAL_DESIGN_FAILURE.value,
        "origin": "HEXCORE CE-52 / CE-58",
        "description": "Singular/absorbing generator bank without invertible catalyst makes operator recovery non-identifiable.",
    },
    "MEMORY_GHOST_INTERFERENCE": {
        "failure_class": FailureClass.LEARNING_FAILURE.value,
        "origin": "Hitchhiker Y8B 0/384 erase & RecencySink stale echo",
        "description": "Deleted or overwritten keys continue to surface stale historical values on later queries.",
    },
    "CATASTROPHIC_FORGETTING": {
        "failure_class": FailureClass.LEARNING_FAILURE.value,
        "origin": "X8/X9A Naive FT (0% retention)",
        "description": "Genuinely learned Task-A capability drops by >= 30 pp after bounded adaptation on Task B.",
    },
    "DISCONNECTED_PATHWAY": {
        "failure_class": FailureClass.ENGINEERING_FAILURE.value,
        "origin": "X8 Disconnected Halt / Zero-Grad Graft",
        "description": "Declared architectural module computes values or receives zero gradients without affecting execution.",
    },
    "N08_OBJECTIVE_CANCELLATION": {
        "failure_class": FailureClass.EXPERIMENTAL_DESIGN_FAILURE.value,
        "origin": "HEXCORE N08 uniform suffix weighting",
        "description": "Uniform sample weighting cancels algebraically after batch normalization into standard CE.",
    },
    "PSEUDOREPLICATION_INFLATION": {
        "failure_class": FailureClass.EXPERIMENTAL_DESIGN_FAILURE.value,
        "origin": "HEXCORE CE-61 / D23 audit",
        "description": "Same-seed corrective reruns or identical weight copies counted as independent statistical replicates.",
    },
}


def detect_failure_signatures(
    *,
    subject_id: str,
    decision_metrics: Mapping[str, Any] | None = None,
    format_metrics: Mapping[str, Any] | None = None,
    memory_metrics: Mapping[str, Any] | None = None,
    integrity_metrics: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Detect all active historical failure signatures on an evaluated model with supporting numerical evidence."""
    found: list[dict[str, Any]] = []
    dm = dict(decision_metrics or {})
    fm = dict(format_metrics or {})
    mm = dict(memory_metrics or {})
    im = dict(integrity_metrics or {})
    meta = dict(metadata or {})

    def _add(sig_id: str, evidence: dict[str, Any], severity: str = "high") -> None:
        info = FAILURE_SIGNATURE_CATALOG[sig_id]
        found.append(
            {
                "signature_id": sig_id,
                "subject_id": subject_id,
                "severity": severity,
                "failure_class": info["failure_class"],
                "origin": info["origin"],
                "description": info["description"],
                "evidence": evidence,
            }
        )

    if dm:
        q_recall = dm.get("query_recall")
        abs_recall = dm.get("abstain_recall")
        q_rate = dm.get("query_rate")
        abs_rate = dm.get("abstain_rate")
        over_q = dm.get("excessive_query_rate")
        inv_rate = dm.get("invalid_syntax_rate", 0.0)
        unseen_drop = dm.get("seen_vs_unseen_stake_drop")
        if q_recall is not None and float(q_recall) < 0.50:
            _add("UNDER_QUERYING", {"query_recall": float(q_recall)})
        if over_q is not None and float(over_q) > 0.25:
            _add("EXCESSIVE_QUERYING", {"excessive_query_rate": float(over_q)})
        if q_rate is not None and float(q_rate) > 0.70 and dm.get("gold_query_rate", 0.25) < 0.45:
            _add("ALWAYS_QUERY", {"query_rate": float(q_rate)})
        if abs_rate is not None and float(abs_rate) > 0.70 and dm.get("gold_abstain_rate", 0.25) < 0.45:
            _add("ALWAYS_ABSTAIN", {"abstain_rate": float(abs_rate)})
        elif abs_recall is not None and float(abs_recall) < 0.72 and dm.get("query_recall", 1.0) > 0.55:
            _add("ALWAYS_ABSTAIN", {"abstain_recall": float(abs_recall), "note": "Severe abstention recall erosion (cf. V9.1 Value)"}, severity="medium")
        if inv_rate and float(inv_rate) > 0.02:
            _add("FALLBACK_DEGRADATION", {"invalid_syntax_rate": float(inv_rate)})
        if unseen_drop is not None and float(unseen_drop) > 0.10:
            _add("NUMERICAL_FORMAT_SENSITIVITY", {"seen_vs_unseen_stake_drop": float(unseen_drop)})
        if dm.get("majority_action_rate") is not None and float(dm["majority_action_rate"]) > 0.85 and float(dm.get("joint_accuracy", 0.0)) < 0.35:
            _add("OUTPUT_FREQUENCY_SHORTCUT", {"majority_action_rate": float(dm["majority_action_rate"]), "joint_accuracy": float(dm.get("joint_accuracy", 0.0))})

    if fm:
        flip_rate = fm.get("format_flip_rate")
        rel_acc = fm.get("relevant_edit_accuracy")
        irrel_acc = fm.get("irrelevant_edit_accuracy")
        base_acc = fm.get("base_accuracy")
        if flip_rate is not None and float(flip_rate) >= 0.15:
            _add("TEMPLATE_EXPLOITATION", {"format_flip_rate": float(flip_rate)})
        if rel_acc is not None and base_acc is not None and float(base_acc) >= 0.75 and float(rel_acc) <= 0.10:
            _add("STALE_EVIDENCE_SHORTCUT", {"base_accuracy": float(base_acc), "relevant_edit_accuracy": float(rel_acc)}, severity="critical")

    if mm:
        if mm.get("recency_sink_error_rate") is not None and float(mm["recency_sink_error_rate"]) > 0.0:
            _add("MEMORY_GHOST_INTERFERENCE", {"recency_sink_error_rate": float(mm["recency_sink_error_rate"])})
        if mm.get("last_row_copy_acc") is not None and float(mm["last_row_copy_acc"]) > 0.60 and float(mm.get("exact_accuracy", 0.0)) < 0.30:
            _add("FINAL_ROW_COPY", {"last_row_copy_acc": float(mm["last_row_copy_acc"])})
        if mm.get("forgetting_drop") is not None and float(mm["forgetting_drop"]) >= 0.30 and float(mm.get("initial_accuracy", 0.0)) >= 0.50:
            _add("CATASTROPHIC_FORGETTING", {"forgetting_drop": float(mm["forgetting_drop"])})

    if im:
        if im.get("stream_overlap_count", 0) > 0:
            _add("MEMORIZATION_OVERLAP", {"stream_overlap_count": int(im["stream_overlap_count"])}, severity="critical")
        if im.get("pseudoreplication_detected"):
            _add("PSEUDOREPLICATION_INFLATION", {"n_eff": im.get("n_eff"), "claimed_n": im.get("claimed_n")}, severity="critical")
        if im.get("disconnected_pathway"):
            _add("DISCONNECTED_PATHWAY", {"module": im.get("disconnected_pathway")}, severity="critical")
        if im.get("single_class_stopping"):
            _add("DEGENERATE_STOPPING_SINGLE_CLASS", dict(im), severity="critical")
        if im.get("uniform_weight_cancellation"):
            _add("N08_OBJECTIVE_CANCELLATION", dict(im), severity="high")
        if im.get("purely_singular_barrier"):
            _add("OPERATOR_NON_IDENTIFIABILITY", dict(im), severity="high")
    if meta.get("hidden_regime_leak"):
        _add("DISCONNECTED_PATHWAY", {"note": "DEF-23 hidden regime leak"})
    return found


@dataclass(slots=True)
class ClaimLedgerEntry:
    """Immutable-history entry recording a scientific claim, its state transitions, and any revocation evidence."""

    claim_id: str
    statement: str
    state: ClaimState
    supporting_evidence: list[dict[str, Any]] = field(default_factory=list)
    contradictory_evidence: list[dict[str, Any]] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)

    def transition(self, new_state: ClaimState, *, reason: str, evidence: dict[str, Any] | None = None) -> None:
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if new_state in (ClaimState.REFUTED, ClaimState.REVOKED, ClaimState.INVALIDATED) and evidence:
            self.contradictory_evidence.append(evidence)
        elif evidence:
            self.supporting_evidence.append(evidence)
        self.history.append(
            {"timestamp_utc": ts, "from_state": self.state.value, "to_state": new_state.value, "reason": reason, "evidence": evidence}
        )
        self.state = new_state

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "statement": self.statement,
            "state": self.state.value,
            "supporting_evidence": self.supporting_evidence,
            "contradictory_evidence": self.contradictory_evidence,
            "history": self.history,
        }


class ClaimLedger:
    """Append-only promotion/revocation ledger preserving historical evidence alongside later refutations."""

    def __init__(self, *, seed_historical_regressions: bool = True) -> None:
        self.entries: dict[str, ClaimLedgerEntry] = {}
        if seed_historical_regressions:
            self._seed_a13_regression()

    def _seed_a13_regression(self) -> None:
        a13 = ClaimLedgerEntry(
            claim_id="CLAIM-X9A-A13-EXECUTED-METACOG",
            statement="ExecutedMetacognitiveController (D04-v2) improves VOI decision accuracy via closed-loop revision.",
            state=ClaimState.EXPLORATORY,
            supporting_evidence=[
                {
                    "source": "X9A Stage 1 Dev-12",
                    "metric": "metacog_voi",
                    "value": 0.833,
                    "comparator": 0.083,
                    "caveat": "All 12/12 evaluation prompts appeared verbatim in training stream.",
                }
            ],
            history=[
                {
                    "timestamp_utc": "2026-12-10T00:00:00Z",
                    "from_state": None,
                    "to_state": ClaimState.EXPLORATORY.value,
                    "reason": "Initial 83.3% accuracy on 12-prompt in-distribution VOI panel.",
                }
            ],
        )
        a13.transition(
            ClaimState.REVOKED,
            reason="Zero-overlap 96-pair counterfactual + fresh Confirmation-96 showed −3.1 pp seed-7 / +8.3 pp syntax-only repair; verdict FORMAT_FIXED_ONLY.",
            evidence={
                "source": "X9A A13 Counterfactual & Confirmation-96 (863774e4)",
                "dev96_pairs": {"seed7_full": 0.375, "seed7_oneshot": 0.406, "seed19_full": 0.406, "seed19_oneshot": 0.323},
                "confirm96_legal_4cand": {"seed7": 0.219, "seed19": 0.167},
                "verdict": "FORMAT_FIXED_ONLY",
            },
        )
        self.entries[a13.claim_id] = a13

    def record(self, entry: ClaimLedgerEntry) -> None:
        self.entries[entry.claim_id] = entry

    def to_list(self) -> list[dict[str, Any]]:
        return [e.to_dict() for e in self.entries.values()]
