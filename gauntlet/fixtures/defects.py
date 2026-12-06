"""Deliberate defective fixtures and negative controls used to qualify Gauntlet's testers."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn

from experiments.x7.models import X7CognitiveModel, build_x7_backbone_spec

from gauntlet.adapters.models import DatasetAdapter, ObjectiveAlgorithmAdapter, X7ModelAdapter
from gauntlet.adapters.oracles import PredictionOutput, SymbolicPolicyAdapter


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


class DisconnectedMechanismModel(X7CognitiveModel):
    """P-Ref+ clone whose _x7_evidence branch is detached/zeroed before output."""

    def __init__(self, seed: int = 7) -> None:
        super().__init__("P-Ref+", build_x7_backbone_spec("tiny"), seed=seed)
        self._force_disconnected_mechanism = True

    def forward(self, token_ids: torch.Tensor, positions: torch.Tensor, attention_mask: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        # Intentionally bypass _x7_evidence so it receives zero gradient and zero ablation delta
        saved = self._x7_evidence
        self._x7_evidence = None
        try:
            return super().forward(token_ids, positions, attention_mask, **kwargs)
        finally:
            self._x7_evidence = saved


class DisconnectedGraftModel(X7CognitiveModel):
    """D-GRAFT+ clone whose donor weight is bypassed (receives 0 gradient)."""

    def __init__(self, seed: int = 7) -> None:
        super().__init__("D-GRAFT+", build_x7_backbone_spec("tiny"), seed=seed)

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
    from experiments.x7b.math import compute_x7b_objective_losses

    def _broken_fn(model: nn.Module, raw_batch: Any, **kwargs: Any) -> dict[str, Any]:
        res = compute_x7b_objective_losses(model, raw_batch, **kwargs)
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
        objective_name="pure-ce-x7b-v1",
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
