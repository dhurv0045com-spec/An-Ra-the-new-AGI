"""Base SubjectAdapter contract and shared EvaluatedContext (load once, evaluate many)."""

from __future__ import annotations

from contextlib import contextmanager
import copy
from dataclasses import dataclass, field, replace
from hashlib import sha256
from pathlib import Path
import re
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

    def get_mechanism_parameters(self) -> dict[str, Sequence[torch.nn.Parameter]]:
        """Return mapping mechanism_name -> parameters for architecture-agnostic A02/A03 probing."""
        return {}

    def get_graft_parameters(self) -> Sequence[torch.nn.Parameter]:
        """Return graft/donor parameters for architecture-agnostic A11 probing."""
        return ()

    def get_optimizer_factory(self) -> Any:
        """Return optional optimizer constructor `(params, **kwargs) -> Optimizer` for L08."""
        return None

    def get_stopping_controller(self) -> Any:
        """Return optional stopping controller / halt module for A13 coupling checks."""
        return None

    def get_training_stream(self) -> Sequence[Mapping[str, Any]] | None:
        """Return actual sampled training presentations for D10 exposure-leakage auditing."""
        return None

    def get_spectral_controller(self) -> Any:
        """Return optional spectral/Weyl guard controller for A14 auditing."""
        return None

    def get_layerwise_representations(self, prompts: Sequence[str]) -> Mapping[str, Any] | None:
        """Return optional intermediate layer representations or drift audit for A15."""
        return None

    def expand_capacity(self) -> Mapping[str, Any] | None:
        """Return optional SFPE before/after capacity-expansion probe bundle for A16."""
        return None

    def get_router_module(self) -> Any:
        """Return optional router module for A17 state-stream gradient flow checks."""
        return None

    def with_checkpoint(
        self,
        checkpoint_path: Path | str,
        checkpoint_sha256: str | None = None,
        *,
        subject_kind: str = "checkpoint",
        subject_id: str | None = None,
        metadata_updates: Mapping[str, Any] | None = None,
    ) -> "SubjectAdapter":
        """Return a shallow clone bound to a new frozen SubjectManifest without mutating self."""
        ckpt_p = Path(checkpoint_path)
        sha_val = checkpoint_sha256
        if sha_val is None and ckpt_p.is_file():
            sha_val = sha256(ckpt_p.read_bytes()).hexdigest()
        meta = dict(self.manifest.metadata)
        if metadata_updates:
            meta.update(dict(metadata_updates))
        new_manifest = replace(
            self.manifest,
            subject_id=str(subject_id) if subject_id is not None else self.manifest.subject_id,
            subject_kind=str(subject_kind),
            checkpoint_path=str(ckpt_p),
            checkpoint_sha256=sha_val,
            metadata=meta,
        )
        cloned = copy.copy(self)
        cloned.manifest = new_manifest
        return cloned


_DICT_STRING_RE = re.compile(r"^\s*\{['\"](?:text|raw_text|op)['\"]\s*:")


def _split_trajectory_prediction(raw_text: str) -> tuple[list[str], str]:
    """Separate optional `STEPk:...` trajectory tokens from trailing `OP:PAYLOAD` decision."""
    text = str(raw_text or "").strip()
    if not text:
        return [], ""
    parts = text.split()
    steps: list[str] = []
    tail_idx = 0
    for idx, tok in enumerate(parts):
        if re.match(r"^STEP\d+:\S+$", tok):
            steps.append(tok)
            tail_idx = idx + 1
        else:
            break
    tail = " ".join(parts[tail_idx:]).strip() if tail_idx < len(parts) else ""
    return steps, tail


def score_case_prediction(
    case: GauntletCase,
    pred: PredictionOutput,
    *,
    max_new_bytes: int | None = None,
) -> EvidenceRecord:
    """Score one public case prediction with strict typed semantic parsing (never substring matching)."""
    raw_text = pred.raw_text if isinstance(pred.raw_text, str) else ""
    expected_steps = list(case.metadata.get("expected_trajectory_steps", ()) or ())
    full_target = f"{case.gold_op}:{case.gold_payload}" if case.gold_payload else case.gold_op
    if expected_steps:
        full_target = " ".join(str(s) for s in expected_steps) + " " + full_target
    target_bytes = len(full_target.encode("utf-8"))
    eff_bound = int(max_new_bytes) if max_new_bytes is not None else max(48, target_bytes + 16)

    # Explicitly reject dict-stringified predictions (X8 Defect #1)
    if not isinstance(pred.raw_text, str) or _DICT_STRING_RE.match(raw_text):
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
            raw_prediction=str(pred.raw_text),
            parsed_op=None,
            parsed_payload="",
            expected_op=case.gold_op,
            expected_payload=case.gold_payload,
            action_correct=False,
            payload_correct=False,
            exact_correct=False,
            supported_terminal=False,
            terminated_by_eos=bool(pred.terminated_by_eos),
            confidence=pred.confidence,
            cost=0.0,
            value_kind=case.value_kind,
            metadata={
                "failure_reason": "dict_stringification_defect",
                "valid_syntax": False,
                "final_answer_correct": False,
                "trajectory_correct": False if expected_steps else None,
                "partial_success": False,
                "truncated": False,
                "target_bytes": target_bytes,
                "max_new_bytes_used": eff_bound,
                "valid_utf8": bool(pred.valid_utf8),
                "generated_bytes": int(pred.generated_bytes),
            },
        )

    pred_steps, tail_text = _split_trajectory_prediction(raw_text) if expected_steps else ([], raw_text)
    scored = score_typed_output(
        case.public_prompt,
        tail_text if expected_steps else raw_text,
        expected_op=case.gold_op,
        expected_payload=case.gold_payload,
        value_kind=case.value_kind,
        max_new_bytes=eff_bound,
        terminated_by_eos=pred.terminated_by_eos,
        allowed_ops=case.available_actions or ("ANSWER", "ABSTAIN", "QUERY", "RETRIEVE"),
        require_explicit_op=True,
        require_unit_match=True,
    )
    action_ok = bool(scored["op_match"])
    payload_ok = bool(scored["payload_match"])
    final_ok = bool(scored["exact_match"])
    traj_ok: bool | None = None
    if expected_steps:
        traj_ok = pred_steps == [str(s) for s in expected_steps]
        exact_ok = bool(final_ok and traj_ok)
    else:
        exact_ok = final_ok

    gen_bytes = max(int(pred.generated_bytes), len(raw_text.encode("utf-8", errors="replace")))
    truncated = bool(scored.get("truncated", False) or (not pred.terminated_by_eos and gen_bytes >= eff_bound))
    bound_too_small = bool(eff_bound < target_bytes + 1)
    if bound_too_small and not exact_ok:
        truncated = True
    valid_syntax = bool(scored["valid_syntax"])
    exact_ok = bool(exact_ok and valid_syntax and pred.valid_utf8 and pred.terminated_by_eos
                    and not truncated and gen_bytes <= eff_bound)
    supported_terminal = exact_ok
    partial_success = bool((action_ok or final_ok or (traj_ok is True)) and not exact_ok)
    failure_reason = scored.get("failure_reason")
    if not pred.valid_utf8:
        failure_reason = "invalid_utf8"
    elif not pred.terminated_by_eos:
        failure_reason = "unterminated_prediction"
    elif gen_bytes > eff_bound:
        failure_reason = "overlong_prediction"
    elif truncated and not failure_reason:
        failure_reason = "output_truncated_by_eval_bound"
    elif expected_steps and final_ok and not traj_ok and not failure_reason:
        failure_reason = "trajectory_steps_mismatch"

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
        raw_prediction=raw_text,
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
            "failure_reason": failure_reason,
            "valid_syntax": valid_syntax,
            "final_answer_correct": final_ok,
            "trajectory_correct": traj_ok,
            "partial_success": partial_success,
            "truncated": truncated,
            "target_bytes": target_bytes,
            "max_new_bytes_used": eff_bound,
            "valid_utf8": bool(pred.valid_utf8),
            "generated_bytes": gen_bytes,
        },
    )


class EvaluatedContext:
    """Shared execution context holding loaded adapter, batched inference cache & resource counters."""

    def __init__(
        self,
        adapter: SubjectAdapter,
        panels: Mapping[str, PanelManifest],
        *,
        primary_panel_id: str | None = None,
        batch_size: int = 16,
        max_examples: int = 2_000,
    ) -> None:
        self.adapter = adapter
        self.panels = dict(panels)
        if primary_panel_id is not None:
            self.primary_panel_id = str(primary_panel_id)
        elif "public_anchor_v1" in self.panels:
            self.primary_panel_id = "public_anchor_v1"
        elif self.panels:
            self.primary_panel_id = next(iter(self.panels))
        else:
            self.primary_panel_id = "public_anchor_v1"
        self.batch_size = max(1, int(batch_size))
        self.max_examples = max(0, int(max_examples))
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
        self.challenge_evidence: list[EvidenceRecord] = []

    def get_panel(self, panel_id: str | None = None) -> PanelManifest:
        eff_id = panel_id or self.primary_panel_id
        if eff_id not in self.panels:
            raise KeyError(f"Panel {eff_id!r} not loaded in EvaluatedContext")
        return self.panels[eff_id]

    def evaluate_panel_cached(
        self,
        panel_id: str | None = None,
        *,
        max_new_bytes: int = 48,
        families: Sequence[str] | None = None,
        eval_steps_override: int | None = None,
        strict_max_new_bytes: bool = False,
    ) -> list[EvidenceRecord]:
        """Run batched generation once per (panel_id, max_new_bytes, steps) and reuse across C01..C12."""
        eff_id = panel_id or self.primary_panel_id
        panel = self.get_panel(eff_id)
        cases = list(panel.cases[: self.max_examples])
        if strict_max_new_bytes:
            eff_bound = max(1, int(max_new_bytes))
        else:
            max_tgt = max(
                (
                    len(
                        (
                            " ".join(str(s) for s in (c.metadata.get("expected_trajectory_steps") or ()))
                            + (" " if c.metadata.get("expected_trajectory_steps") else "")
                            + f"{c.gold_op}:{c.gold_payload}"
                        ).encode("utf-8")
                    )
                    for c in cases
                ),
                default=16,
            )
            eff_bound = max(int(max_new_bytes), max_tgt + 16)
        steps_tag = "default" if eval_steps_override is None else f"steps={int(eval_steps_override)}"
        key = (f"{panel.panel_id}:{panel.panel_digest}", eff_bound, steps_tag)
        if key not in self.inference_cache:
            records: list[EvidenceRecord] = []
            t0 = time.perf_counter()
            for start in range(0, len(cases), self.batch_size):
                chunk = cases[start : start + self.batch_size]
                prompts = [c.public_prompt for c in chunk]
                preds = self.adapter.generate_batch(
                    prompts,
                    max_new_bytes=eff_bound,
                    eval_steps_override=eval_steps_override,
                )
                for c, pred in zip(chunk, preds, strict=True):
                    rec = score_case_prediction(c, pred, max_new_bytes=eff_bound)
                    records.append(rec)
                    self.counters["inference_tokens"] += max(1, pred.generated_bytes)
                    self.counters["examples_evaluated"] += 1
            elapsed = (time.perf_counter() - t0) * 1000.0
            self.inference_cache[key] = records
            self.inference_timings_ms[key] = elapsed
            if steps_tag == "default":
                if eff_id == self.primary_panel_id:
                    self.all_evidence = list(records)
                elif eff_id == "challenge_probe_v1":
                    self.challenge_evidence = list(records)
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
