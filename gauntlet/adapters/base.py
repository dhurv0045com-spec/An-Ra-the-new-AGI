"""Base SubjectAdapter contract and shared EvaluatedContext (load once, evaluate many)."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from hashlib import sha256
import time
from typing import Any, Iterator, Mapping, Sequence

import torch

from anra_v5.planthir.scoring import score_typed_output

from gauntlet.contracts import (
    AdapterCapabilities,
    EvidenceRecord,
    SubjectManifest,
    canonical_sha256,
)
from gauntlet.protocols.panels import GauntletCase, PanelManifest


@dataclass(slots=True)
class PredictionOutput:
    """Normalized prediction returned by any SubjectAdapter."""

    raw_text: str
    terminated_by_eos: bool = True
    valid_utf8: bool = True
    generated_bytes: int = 0
    seq_log_prob: float | None = None
    confidence: float | None = None
    elapsed_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


class SubjectAdapter:
    """Unified interface bridging architectures, algorithms, data, checkpoints, and policies to Gauntlet."""

    adapter_id: str = "base-adapter"
    adapter_version: str = "1.0.0"

    def __init__(self, manifest: SubjectManifest) -> None:
        self.manifest = manifest

    @property
    def capabilities(self) -> AdapterCapabilities:
        return self.manifest.capabilities

    def weight_sha256(self) -> str | None:
        return self.manifest.checkpoint_sha256

    def generate_batch(
        self,
        prompts: Sequence[str],
        *,
        max_new_bytes: int = 48,
        use_persistent_state: bool = False,
        eval_steps_override: int | None = None,
    ) -> list[PredictionOutput]:
        raise NotImplementedError(f"{self.adapter_id} does not support generation")

    def score_candidates_logprob(
        self,
        prompt: str,
        candidates: Sequence[str],
        *,
        include_eos: bool | Sequence[bool] = True,
    ) -> list[float]:
        raise NotImplementedError(f"{self.adapter_id} does not support candidate logprob scoring")

    def forward_logits(self, token_ids: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        raise NotImplementedError(f"{self.adapter_id} does not support white-box forward_logits")

    def reset_memory(self) -> None:
        return None

    @contextmanager
    def ablate_mechanism(self, mechanism: str) -> Iterator[str]:
        raise NotImplementedError(f"{self.adapter_id} does not support mechanism ablation")

    @contextmanager
    def swap_hidden(self, donor_prompt: str | None, mode: str = "donor", *, seed: int = 0) -> Iterator[None]:
        raise NotImplementedError(f"{self.adapter_id} does not support hidden representation swaps")

    def clone_isolated(self) -> "SubjectAdapter":
        raise NotImplementedError(f"{self.adapter_id} does not support isolated cloning")

    def get_torch_module(self) -> torch.nn.Module | None:
        return None

    def get_dataset(self) -> Sequence[Mapping[str, Any]] | None:
        return None

    def get_objective_fn(self) -> Any:
        return None

    def get_archive_bundle(self) -> Mapping[str, Any] | None:
        return None

    def get_checkpoint_payload(self) -> Mapping[str, Any] | None:
        return None


def score_case_prediction(case: GauntletCase, pred: PredictionOutput) -> EvidenceRecord:
    """Score one public case prediction strictly via Palantiri's score_typed_output."""
    scored = score_typed_output(
        case.public_prompt,
        pred.raw_text,
        expected_op=case.gold_op,
        expected_payload=case.gold_payload,
        value_kind=case.value_kind,
        max_new_bytes=max(48, len(case.gold_payload.encode("utf-8")) + 24),
        terminated_by_eos=pred.terminated_by_eos,
        allowed_ops=case.available_actions or ("ANSWER", "ABSTAIN", "QUERY", "RETRIEVE"),
        require_explicit_op=True,
        require_unit_match=True,
    )
    action_ok = bool(scored["op_match"])
    payload_ok = bool(scored["payload_match"])
    exact_ok = bool(scored["exact_match"])
    supported_terminal = bool(exact_ok and scored["valid_syntax"] and not scored["truncated"])
    return EvidenceRecord(
        case_id=case.case_id,
        parent_id=case.parent_id,
        family=case.family,
        view_id="edit" if case.is_edited else "base",
        renderer=case.renderer,
        is_edited=case.is_edited,
        edit_relevance=case.edit_relevance,
        ladder_level=case.ladder_level,
        prompt_sha256=case.prompt_sha256(),
        raw_prediction=pred.raw_text,
        parsed_op=scored["predicted_op"],
        parsed_payload=str(scored["predicted_canonical"] or ""),
        expected_op=case.gold_op,
        expected_payload=case.gold_payload,
        action_correct=action_ok,
        payload_correct=payload_ok,
        exact_correct=exact_ok,
        supported_terminal=supported_terminal,
        terminated_by_eos=bool(pred.terminated_by_eos),
        confidence=pred.confidence,
        cost=1.0 if (scored["predicted_op"] in ("QUERY", "RETRIEVE")) else 0.0,
        value_kind=case.value_kind,
        metadata={
            "failure_reason": scored["failure_reason"],
            "valid_syntax": scored["valid_syntax"],
            "valid_utf8": pred.valid_utf8,
            "generated_bytes": pred.generated_bytes,
        },
    )


class EvaluatedContext:
    """Shared execution context holding loaded adapter, batched inference cache & resource counters."""

    def __init__(
        self,
        adapter: SubjectAdapter,
        panels: Mapping[str, PanelManifest],
        *,
        batch_size: int = 16,
        max_examples: int = 2_000,
    ) -> None:
        self.adapter = adapter
        self.panels = dict(panels)
        self.batch_size = max(1, int(batch_size))
        self.max_examples = max(1, int(max_examples))
        self.pre_weight_sha256 = adapter.weight_sha256()
        self.inference_cache: dict[tuple[str, int, str], list[EvidenceRecord]] = {}
        self.inference_timings_ms: dict[tuple[str, int, str], float] = {}
        self.counters: dict[str, int | float] = {
            "inference_tokens": 0,
            "examples_evaluated": 0,
            "backward_passes": 0,
            "updates_performed": 0,
            "cache_hits": 0,
        }
        self.test_results: dict[str, Any] = {}
        self.all_evidence: list[EvidenceRecord] = []

    def get_panel(self, panel_id: str = "public_anchor_v1") -> PanelManifest:
        if panel_id not in self.panels:
            raise KeyError(f"Panel {panel_id!r} not loaded in EvaluatedContext")
        return self.panels[panel_id]

    def evaluate_panel_cached(
        self,
        panel_id: str = "public_anchor_v1",
        *,
        max_new_bytes: int = 48,
        families: Sequence[str] | None = None,
        eval_steps_override: int | None = None,
    ) -> list[EvidenceRecord]:
        """Run batched generation once per (panel_id, max_new_bytes, steps) and reuse across C01..C12."""
        panel = self.get_panel(panel_id)
        steps_tag = "default" if eval_steps_override is None else f"steps={int(eval_steps_override)}"
        key = (f"{panel.panel_id}:{panel.panel_digest}", int(max_new_bytes), steps_tag)
        if key not in self.inference_cache:
            cases = list(panel.cases[: self.max_examples])
            records: list[EvidenceRecord] = []
            t0 = time.perf_counter()
            for start in range(0, len(cases), self.batch_size):
                chunk = cases[start : start + self.batch_size]
                prompts = [c.public_prompt for c in chunk]
                preds = self.adapter.generate_batch(
                    prompts,
                    max_new_bytes=max_new_bytes,
                    eval_steps_override=eval_steps_override,
                )
                for c, pred in zip(chunk, preds):
                    rec = score_case_prediction(c, pred)
                    records.append(rec)
                    self.counters["inference_tokens"] += max(1, pred.generated_bytes)
                    self.counters["examples_evaluated"] += 1
            elapsed = (time.perf_counter() - t0) * 1000.0
            self.inference_cache[key] = records
            self.inference_timings_ms[key] = elapsed
            if steps_tag == "default" and panel_id == "public_anchor_v1":
                self.all_evidence = list(records)
        rows = self.inference_cache[key]
        if families is not None:
            fam_set = set(families)
            return [r for r in rows if r.family in fam_set]
        return list(rows)

    def digest_state(self) -> str:
        return canonical_sha256(
            {
                "subject": self.adapter.manifest.digest(),
                "pre_weight_sha256": self.pre_weight_sha256,
            }
        )
