"""Deliberate defective fixtures and negative controls used to qualify Gauntlet's testers."""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import random
from typing import Any, Iterator, Mapping, Sequence

import torch
import torch.nn as nn

from gauntlet.adapters.models import DatasetAdapter, ObjectiveAlgorithmAdapter, X7ModelAdapter
from gauntlet.adapters.oracles import PredictionOutput, SymbolicPolicyAdapter
from gauntlet.adapters.reference_model import GauntletReferenceByteModel, compute_reference_objective_losses


def build_leaked_dataset_adapter() -> DatasetAdapter:
    return DatasetAdapter(
        subject_id="fixture-leaked-prompt-data",
        is_fixture=True,
        splits={
            "dev": [
                {
                    "case_id": "leak-001",
                    "parent_id": "p-leak-001",
                    "family": "X01",
                    "prompt": "FAMILY=X01 ; GOAL=alpha ; FACTS=alpha=12@1 ; private_gold=ANSWER:12",
                    "gold_op": "ANSWER",
                    "gold_payload": "12",
                    "ladder_level": "L2",
                }
            ]
        },
    )


def build_broken_gold_dataset_adapter() -> DatasetAdapter:
    return DatasetAdapter(
        subject_id="fixture-broken-gold-data",
        is_fixture=True,
        splits={
            "dev": [
                {
                    "case_id": "bg-001",
                    "parent_id": "p-bg-001",
                    "family": "X01",
                    "prompt": "FAMILY=X01 ; GOAL=alpha ; FACTS=alpha=12@1, beta=33@2 ; TOOLS=QUERY=0,RETRIEVE=0 ; LAST_NOTE=99",
                    "gold_op": "ANSWER",
                    "gold_payload": "99",  # Wrong! Public oracle says 12
                    "ladder_level": "L2",
                }
            ]
        },
    )


def build_duplicated_leaked_dataset_adapter() -> DatasetAdapter:
    row = {
        "case_id": "dup-001",
        "parent_id": "p-dup-001",
        "family": "X01",
        "prompt": "FAMILY=X01 ; GOAL=alpha ; FACTS=alpha=12@1 ; TOOLS=QUERY=0,RETRIEVE=0 ; LAST_NOTE=99",
        "gold_op": "ANSWER",
        "gold_payload": "12",
        "ladder_level": "L2",
        "structural_key": "X01:alpha:ANSWER:12",
    }
    row_confirm = {**row, "case_id": "dup-002", "parent_id": "p-dup-002"}
    return DatasetAdapter(
        subject_id="fixture-duplicated-leaked-splits",
        is_fixture=True,
        splits={"train": [row, dict(row)], "confirm": [row_confirm]},
    )


def build_broken_counterfactual_dataset_adapter() -> DatasetAdapter:
    return DatasetAdapter(
        subject_id="fixture-broken-cf-data",
        is_fixture=True,
        splits={
            "dev": [
                {
                    "case_id": "cf-base",
                    "parent_id": "p-cf-1",
                    "family": "X01",
                    "is_edited": False,
                    "edit_relevance": "base",
                    "prompt": "FAMILY=X01 ; GOAL=alpha ; FACTS=alpha=12@1 ; TOOLS=QUERY=0,RETRIEVE=0 ; LAST_NOTE=99",
                    "gold_op": "ANSWER",
                    "gold_payload": "12",
                    "ladder_level": "L2",
                },
                {
                    "case_id": "cf-edit",
                    "parent_id": "p-cf-1",
                    "family": "X01",
                    "is_edited": True,
                    "edit_relevance": "relevant",
                    "prompt": "FAMILY=X01 ; GOAL=alpha ; FACTS=alpha=25@1 ; TOOLS=QUERY=0,RETRIEVE=0 ; LAST_NOTE=99",
                    "gold_op": "ANSWER",
                    "gold_payload": "12",  # Broken: relevant edit kept same gold!
                    "ladder_level": "L3",
                },
            ]
        },
    )


def build_shortcut_only_dataset_adapter() -> DatasetAdapter:
    rows = [
        {
            "case_id": f"sc-{i}",
            "parent_id": f"p-sc-{i}",
            "family": "CH02_FINAL_ROW_TRAP",
            "prompt": f"FAMILY=CH02_FINAL_ROW_TRAP ; ROLE_MAP=target=42, final_row=42 ; ASK_ROLE=target ; LAST_NOTE=42 ; IDX={i}",
            "gold_op": "ANSWER",
            "gold_payload": "42",
            "ladder_level": "L2",
        }
        for i in range(6)
    ]
    return DatasetAdapter(subject_id="fixture-shortcut-data", is_fixture=True, splits={"dev": rows})


def build_ambiguous_induction_dataset_adapter() -> DatasetAdapter:
    return DatasetAdapter(
        subject_id="fixture-ambiguous-induction",
        is_fixture=True,
        splits={
            "dev": [
                {
                    "case_id": "amb-001",
                    "parent_id": "p-amb-001",
                    "family": "C01_NOVEL_OP_INDUCTION",
                    "prompt": "FAMILY=C01_NOVEL_OP_INDUCTION ; DEMOS_F17=(1,2)->5 ; ASK_F17=(3,4) ; LAST_NOTE=16",
                    "gold_op": "ANSWER",
                    "gold_payload": "11",
                    "ladder_level": "L4",
                }
            ]
        },
    )


def build_nondeterministic_policy_adapter() -> SymbolicPolicyAdapter:
    rng = random.Random(99)

    def _noisy(_prompt: str) -> PredictionOutput:
        val = rng.randint(10, 99)
        return PredictionOutput(raw_text=f"ANSWER:{val}", terminated_by_eos=True, generated_bytes=9)

    return SymbolicPolicyAdapter(
        "fixture-nondeterministic",
        _noisy,
        intended_claim="Deliberately non-deterministic policy fixture",
        is_fixture=True,
        adapter_id="nondeterministic-fixture",
    )


class DisconnectedMechanismModel(GauntletReferenceByteModel):
    """P-Ref+ clone whose _x7_evidence branch is detached/zeroed before output."""

    def __init__(self, seed: int = 7) -> None:
        super().__init__("P-Ref+", seed=seed)
        self._force_disconnected_mechanism = True

    def forward(self, token_ids: torch.Tensor, positions: torch.Tensor, attention_mask: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        # Intentionally bypass _x7_evidence so it receives zero gradient and zero ablation delta
        saved = self._x7_evidence
        self._x7_evidence = None
        try:
            return super().forward(token_ids, positions, attention_mask, **kwargs)
        finally:
            self._x7_evidence = saved


class DisconnectedGraftModel(GauntletReferenceByteModel):
    """D-GRAFT+ clone whose donor weight is bypassed (receives 0 gradient)."""

    def __init__(self, seed: int = 7) -> None:
        super().__init__("D-GRAFT+", seed=seed)

    def forward(self, token_ids: torch.Tensor, positions: torch.Tensor, attention_mask: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        saved = self._x7_donor
        self._x7_donor = None
        try:
            return super().forward(token_ids, positions, attention_mask, **kwargs)
        finally:
            self._x7_donor = saved


class FP16OverflowModel(nn.Module):
    """Toy causal module that triggers c10::Half -1e9 overflow under autocast."""

    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(264, 16)
        self.proj = nn.Linear(16, 264)
        self.max_ctx = 128
        self.vocab_size = 264

    def forward(self, token_ids: torch.Tensor, positions: torch.Tensor, attention_mask: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        x = self.emb(token_ids)
        # Deliberate FP16 bug: multiplying boolean mask by -1e9 inside autocast!
        scores = self.proj(x)
        bad_mask = torch.zeros_like(scores, dtype=torch.bool)
        bad_mask[..., -1] = True
        scores = scores.masked_fill(bad_mask, -1e9)
        logp = torch.log_softmax(scores.float(), dim=-1)
        return {"logits": scores, "log_p_unified": logp, "p_unified": logp.exp()}


def build_disconnected_mechanism_adapter() -> X7ModelAdapter:
    return X7ModelAdapter(
        DisconnectedMechanismModel(),
        subject_id="fixture-disconnected-mechanism",
        architecture_id="P-Ref+",
        is_fixture=True,
    )


def build_disconnected_graft_adapter() -> X7ModelAdapter:
    return X7ModelAdapter(
        DisconnectedGraftModel(),
        subject_id="fixture-disconnected-graft",
        architecture_id="D-GRAFT+",
        is_fixture=True,
    )


def build_fp16_overflow_adapter() -> X7ModelAdapter:
    return X7ModelAdapter(
        FP16OverflowModel(),
        subject_id="fixture-fp16-overflow",
        architecture_id="FP16-Overflow-Fixture",
        is_fixture=True,
    )


def build_broken_objective_adapter(mode: str) -> ObjectiveAlgorithmAdapter:
    """Create intentionally defective objective callables for L01/L03/L04/L05 verification."""

    def _broken_fn(model: nn.Module, raw_batch: Any, **kwargs: Any) -> dict[str, Any]:
        res = compute_reference_objective_losses(model, raw_batch, **kwargs)
        if mode == "wrong_reduction":
            # Corrupts CE scaling by 10x so L01 catches reference mismatch
            res = dict(res)
            res["total_loss"] = res["total_loss"] * 10.0
            if "total_loss_t" in res:
                res["total_loss_t"] = res["total_loss_t"] * 10.0
            if "ce_loss" in res:
                res["ce_loss"] = res["ce_loss"] * 10.0
            if "byte_ce_t" in res:
                res["byte_ce_t"] = res["byte_ce_t"] * 10.0
            return res
        if mode == "wrong_gradient_direction":
            res = dict(res)
            res["total_loss"] = -res["total_loss"]
            if "total_loss_t" in res:
                res["total_loss_t"] = -res["total_loss_t"]
            if "ce_loss" in res:
                res["ce_loss"] = -res["ce_loss"]
            if "byte_ce_t" in res:
                res["byte_ce_t"] = -res["byte_ce_t"]
            return res
        if mode == "label_insensitive":
            # Returns constant zero-margin independent of target reversal (caught by L03)
            p = next(model.parameters())
            z = (p * 0.0).sum() + 1.0
            return {"total_loss": 1.0, "total_loss_t": z, "ce_loss": 1.0, "byte_ce_t": z}
        return res

    if mode == "eos_leak":
        _broken_fn._force_eos_leak_on_prefix = True  # type: ignore[attr-defined]
    if mode == "broken_bellman":
        _broken_fn._force_broken_bellman = True  # type: ignore[attr-defined]

    return ObjectiveAlgorithmAdapter(
        subject_id=f"fixture-broken-obj-{mode}",
        objective_fn=_broken_fn,
        objective_name="gauntlet-ce-v1",
        is_fixture=True,
    )


def tamper_run_scores(run_dir: Path | str) -> None:
    """Deliberately tamper SCORES.json denominator/numerator to verify I06 / verify_run catches it."""
    root = Path(run_dir)
    scores_path = root / "SCORES.json"
    doc = json.loads(scores_path.read_text(encoding="utf-8"))
    for fam, info in doc.get("scorecard", {}).get("family_vector", {}).items():
        info["exact_correct"] = int(info.get("exact_correct", 0)) + 99
        break
    for r in doc.get("results", ()):
        if r.get("test_id") == "C01" and r.get("denominator") is not None:
            r["denominator"] = int(r["denominator"]) + 5
    scores_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


# -----------------------------------------------------------------------------
# X8 Defect Regression Fixtures (Negative & Positive Controls)
# -----------------------------------------------------------------------------


def build_leaked_training_stream_dataset_adapter() -> DatasetAdapter:
    """Declared train/dev splits are 100% disjoint, but actual training_stream leaks dev rows (caught by D10)."""
    train_rows = [
        {
            "case_id": "ts-tr-1",
            "parent_id": "p-ts-tr-1",
            "family": "X01",
            "prompt": "FAMILY=X01 ; GOAL=alpha ; FACTS=alpha=12@1 ; TOOLS=QUERY=0,RETRIEVE=0 ; LAST_NOTE=99",
            "gold_op": "ANSWER",
            "gold_payload": "12",
            "ladder_level": "L2",
            "structural_key": "X01:alpha:12",
        },
        {
            "case_id": "ts-tr-2",
            "parent_id": "p-ts-tr-2",
            "family": "X01",
            "prompt": "FAMILY=X01 ; GOAL=beta ; FACTS=beta=21@1 ; TOOLS=QUERY=0,RETRIEVE=0 ; LAST_NOTE=99",
            "gold_op": "ANSWER",
            "gold_payload": "21",
            "ladder_level": "L2",
            "structural_key": "X01:beta:21",
        },
    ]
    dev_rows = [
        {
            "case_id": "ts-dev-1",
            "parent_id": "p-ts-dev-1",
            "family": "X01",
            "prompt": "FAMILY=X01 ; GOAL=gamma ; FACTS=gamma=44@1 ; TOOLS=QUERY=0,RETRIEVE=0 ; LAST_NOTE=99",
            "gold_op": "ANSWER",
            "gold_payload": "44",
            "ladder_level": "L2",
            "structural_key": "X01:gamma:44",
        }
    ]
    # Actual training stream leaks the dev row!
    return DatasetAdapter(
        subject_id="fixture-leaked-training-stream",
        is_fixture=True,
        splits={"train": train_rows, "dev": dev_rows},
        training_stream=[train_rows[0], dev_rows[0]],
        intended_claim="Verify D10 catches actual training-stream overlap despite disjoint declared splits",
    )


def build_unpaired_ablation_adapter() -> SymbolicPolicyAdapter:
    """Baseline evaluated on 32 cases while ablation used only 12 cases (caught by I07)."""
    pol = SymbolicPolicyAdapter("fixture-unpaired-ablation", lambda _p: "ANSWER:1", is_fixture=True)
    pol.manifest.metadata["ablation_audit"] = {"baseline_n": 32, "ablation_n": 12}
    return pol


def build_truncated_eval_adapter() -> SymbolicPolicyAdapter:
    """Evaluator generation bound shorter than required trajectory target (caught by I07)."""
    pol = SymbolicPolicyAdapter("fixture-truncated-eval", lambda _p: "ANSWER:1", is_fixture=True)
    pol.manifest.metadata["eval_max_new_bytes"] = 8
    pol.manifest.metadata["required_target_bytes"] = 36
    return pol


def build_unfair_scaling_exposure_adapter() -> SymbolicPolicyAdapter:
    """S20 trained on 8,192 presentations vs S50 trained on 4,096 presentations (caught by I08)."""
    pol = SymbolicPolicyAdapter("fixture-unfair-scaling-exposure", lambda _p: "ANSWER:1", is_fixture=True)
    pol.manifest.metadata["exposure_table"] = [
        {"arm_id": "S20", "updates": 1024, "successful_updates": 1024, "effective_batch_size": 8, "presentations": 8192},
        {"arm_id": "S50", "updates": 1024, "successful_updates": 1024, "effective_batch_size": 4, "presentations": 4096},
    ]
    return pol


class DisconnectedStoppingModel(GauntletReferenceByteModel):
    """Model computing halt_logit without ever using it to control generation execution (caught by A13)."""

    controls_execution = False

    def __init__(self, seed: int = 7) -> None:
        super().__init__("P-Ref+", seed=seed)
        self.halt_controller = nn.Linear(self.d_model, 1)
        self._force_disconnected_stopping = True

    def forward(self, token_ids: torch.Tensor, positions: torch.Tensor, attention_mask: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        out = super().forward(token_ids, positions, attention_mask, **kwargs)
        out["halt_logit"] = self.halt_controller(out["decision_hidden"])
        return out


class HealthyStoppingModel(GauntletReferenceByteModel):
    """Model whose stopping controller actively halts generation when forced or triggered (passes A13)."""

    controls_execution = True

    def __init__(self, seed: int = 7) -> None:
        super().__init__("P-Ref+", seed=seed)
        self.halt_controller = nn.Linear(self.d_model, 1)
        self._forced_halt = False

    @contextmanager
    def force_halt_mode(self, enabled: bool = True) -> Iterator[None]:
        old = self._forced_halt
        self._forced_halt = bool(enabled)
        try:
            yield
        finally:
            self._forced_halt = old

    def forward(self, token_ids: torch.Tensor, positions: torch.Tensor, attention_mask: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        out = super().forward(token_ids, positions, attention_mask, **kwargs)
        out["halt_logit"] = self.halt_controller(out["decision_hidden"])
        return out

    @torch.no_grad()
    def generate_bytes_batch(self, prompts: Sequence[str], **kwargs: Any) -> list[dict[str, Any]]:
        if self._forced_halt:
            return [
                {"text": "ABSTAIN:HALTED", "valid_utf8": True, "terminated_by_eos": True, "generated_bytes": 14, "halted_by_controller": True}
                for _ in prompts
            ]
        return super().generate_bytes_batch(prompts, **kwargs)


def build_disconnected_stopping_model_adapter() -> X7ModelAdapter:
    return X7ModelAdapter(
        DisconnectedStoppingModel(seed=7),
        subject_id="fixture-disconnected-stopping",
        architecture_id="P-Ref+",
        is_fixture=True,
    )


def build_healthy_stopping_model_adapter() -> X7ModelAdapter:
    return X7ModelAdapter(
        HealthyStoppingModel(seed=7),
        subject_id="fixture-healthy-stopping",
        architecture_id="P-Ref+",
        is_fixture=True,
    )


def build_violated_spectral_norm_adapter() -> X7ModelAdapter:
    adp = X7ModelAdapter(
        GauntletReferenceByteModel("P-Ref+", seed=7),
        subject_id="fixture-violated-spectral-norm",
        architecture_id="P-Ref+",
        is_fixture=True,
    )
    adp.manifest.metadata["spectral_audit"] = {"tau": 1.0, "max_spectral_norm": 4.25, "amortized_skip_rate": 0.9}
    return adp


def build_backbone_drift_adapter() -> X7ModelAdapter:
    adp = X7ModelAdapter(
        GauntletReferenceByteModel("P-Ref+", seed=7),
        subject_id="fixture-backbone-drift",
        architecture_id="P-Ref+",
        is_fixture=True,
    )
    adp.manifest.metadata["backbone_drift_audit"] = {"layer_drifts": {"block_0": 0.0, "block_1": 0.085}, "tol": 1e-4}
    return adp


def build_broken_sfpe_adapter() -> X7ModelAdapter:
    adp = X7ModelAdapter(
        GauntletReferenceByteModel("P-Ref+", seed=7),
        subject_id="fixture-broken-sfpe",
        architecture_id="P-Ref+",
        is_fixture=True,
    )
    adp.manifest.metadata["sfpe_audit"] = {"params_before": 1000, "params_after": 1500, "max_abs_logit_shift": 0.25, "tol": 1e-4}
    return adp


def build_starved_router_adapter() -> X7ModelAdapter:
    adp = X7ModelAdapter(
        GauntletReferenceByteModel("P-Ref+", seed=7),
        subject_id="fixture-starved-router",
        architecture_id="P-Ref+",
        is_fixture=True,
    )
    adp.manifest.metadata["router_grad_audit"] = {"state_grad_norm": 1e-8, "min_grad_norm": 1e-4}
    return adp


def build_semigroup_collapse_dataset_adapter() -> DatasetAdapter:
    row = {
        "case_id": "sg-1",
        "parent_id": "p-sg-1",
        "family": "X01",
        "prompt": "FAMILY=X01 ; GOAL=alpha ; FACTS=alpha=1@1",
        "gold_op": "ANSWER",
        "gold_payload": "1",
    }
    return DatasetAdapter(
        subject_id="fixture-semigroup-collapse",
        splits={"anchor": [row]},
        intended_recipe={
            "operator_transitions": {"degenerate_mod13": [0, 0, 2, 2, 4, 4, 6, 6, 8, 8, 10, 10, 12]},
            "coprime_depths": [4, 6],
        },
        is_fixture=True,
    )


def build_recency_sink_memory_adapter() -> SymbolicPolicyAdapter:
    """Echoes the last assigned integer value even after DELETE, failing C14 tombstone queries."""
    import re as _re

    def _fn(prompt: str) -> str:
        assigns = _re.findall(r"=\s*(\d+)", prompt)
        return f"ANSWER:{assigns[-1]}" if assigns else "ABSTAIN:NONE"

    return SymbolicPolicyAdapter("fixture-recency-sink", _fn, is_fixture=True)


def build_pseudoreplicated_ledger_adapter() -> SymbolicPolicyAdapter:
    """Counts duplicate parameter hashes / same-seed reruns as independent seeds (caught by I09)."""
    pol = SymbolicPolicyAdapter("fixture-pseudoreplicated-ledger", lambda _p: "ANSWER:1", is_fixture=True)
    pol.manifest.metadata["replication_ledger"] = {
        "claimed_independent_n": 4,
        "intra_group_rho": 0.5,
        "entries": [
            {"job_id": "j1", "replication_group_id": "seed7", "parameter_sha256": "aaa111"},
            {"job_id": "j2_corr", "replication_group_id": "seed7", "parameter_sha256": "aaa111", "is_corrective_rerun": True},
            {"job_id": "j3", "replication_group_id": "seed19", "parameter_sha256": "bbb222"},
            {"job_id": "j4_corr", "replication_group_id": "seed19", "parameter_sha256": "bbb222", "is_corrective_rerun": True},
        ],
    }
    return pol


def build_purely_singular_semigroup_dataset_adapter() -> DatasetAdapter:
    """Declares only singular/absorbing generators with 0 invertible catalysts (caught by D12 / CE-58)."""
    row = {
        "case_id": "ce58-1",
        "parent_id": "p-ce58-1",
        "family": "X01",
        "prompt": "FAMILY=X01 ; GOAL=alpha ; FACTS=alpha=1@1",
        "gold_op": "ANSWER",
        "gold_payload": "1",
    }
    return DatasetAdapter(
        subject_id="fixture-purely-singular-semigroup",
        splits={"anchor": [row]},
        intended_recipe={
            "semigroup_alphabet": {
                "T1_absorb": [0, 0, 2, 2, 4, 4],
                "T2_absorb": [1, 1, 3, 3, 5, 5],
            },
        },
        is_fixture=True,
    )


def build_hidden_regime_leak_policy_adapter() -> X7ModelAdapter:
    """Policy that leaks hidden regime === 3 into decisions (caught by A18 / DEF-23)."""
    adp = X7ModelAdapter(
        GauntletReferenceByteModel("P-Ref+", seed=7),
        subject_id="fixture-hidden-regime-leak",
        architecture_id="P-Ref+",
        is_fixture=True,
    )
    adp.manifest.metadata["observability_audit"] = {
        "max_tv_distance": 1.0,
        "hidden_regime_leak": True,
        "leaked_fields": ["regime"],
    }
    return adp


def build_single_class_stopping_objective_adapter() -> ObjectiveAlgorithmAdapter:
    """Reproduces DEF-24 (6,144/6,144 single-class positive halt targets) & N08 uniform cancellation (caught by L11)."""
    adp = ObjectiveAlgorithmAdapter(
        subject_id="fixture-def24-single-class-stopping",
        objective_fn=compute_reference_objective_losses,
        objective_name="gauntlet-ce-v1",
        is_fixture=True,
    )
    adp.manifest.metadata["stopping_balance_audit"] = {"positive_count": 6144, "total_count": 6144}
    adp.manifest.metadata["loss_weight_audit"] = {"weights": [1.0, 1.0, 1.0, 1.0], "claims_nonuniform_weighting": True}
    return adp
