"""Native GAUNTLET v2.0.0 SubjectAdapter & Palantiri L8 GauntletBridge integration for V8-X9."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn

from anra_v5.palantiri import GauntletBridge
from experiments.x7.objectives import _encode
from experiments.x9.data import build_x9_eval_panels, infer_max_new_bytes, x9_training_batch
from experiments.x9.objectives import build_x9_optimizer, compute_x9_loss
from gauntlet.adapters.base import PredictionOutput, SubjectAdapter
from gauntlet.contracts.schemas import AdapterCapabilities, SubjectManifest


class X9SubjectAdapter(SubjectAdapter):
    """Unified GAUNTLET v2.0.0 SubjectAdapter exposing X9 models, mechanisms, data & optimizers."""

    adapter_id = "x9-subject-adapter"
    adapter_version = "2.0.0"

    def __init__(
        self,
        model: nn.Module,
        *,
        subject_id: str,
        architecture_id: str,
        algorithm_id: str = "pure-ce",
        data_id: str = "curator_v2",
        optimizer_name: str = "adamw",
        dataset: Sequence[Mapping[str, Any]] | None = None,
        training_stream: Sequence[Mapping[str, Any]] | None = None,
        checkpoint_path: str | None = None,
        checkpoint_sha256: str | None = None,
        source_commit: str | None = None,
        training_exposure: dict[str, Any] | None = None,
        is_fixture: bool = False,
    ) -> None:
        self._model = model
        self._dataset = list(dataset) if dataset is not None else x9_training_batch(7, 0, recipe=data_id, batch_size=8)
        self._stream = list(training_stream) if training_stream is not None else list(self._dataset)
        self._algorithm_id = algorithm_id
        self._optimizer_name = optimizer_name
        mechs = ("disable_state_transport", "disable_attention", "invert_router", "disable_memory", "disable_elmol")
        caps = AdapterCapabilities(
            can_generate=True,
            can_logprob_score=True,
            can_forward_logits=True,
            can_backward=True,
            can_ablate_mechanisms=hasattr(model, "ablate_mechanism"),
            can_reset_memory=hasattr(model, "reset_memory"),
            can_clone_for_t3=True,
            supports_fp16=True,
            supported_mechanisms=mechs if hasattr(model, "ablate_mechanism") else (),
            is_trainable_module=True,
            has_optimizer=True,
            has_dataset=True,
            has_objective=True,
        )
        manifest = SubjectManifest(
            subject_id=subject_id,
            subject_kind="checkpoint" if checkpoint_path else "model",
            branch="Elendril",
            commit=source_commit,
            model_id=subject_id,
            architecture_id=architecture_id,
            algorithm_id=algorithm_id,
            data_id=data_id,
            checkpoint_path=checkpoint_path,
            checkpoint_sha256=checkpoint_sha256,
            training_exposure=training_exposure,
            adapter_id=self.adapter_id,
            adapter_version=self.adapter_version,
            capabilities=caps,
            is_fixture=is_fixture,
        )
        super().__init__(manifest)

    def get_torch_module(self) -> nn.Module:
        return self._model

    def get_dataset(self) -> Sequence[Mapping[str, Any]]:
        return self._dataset

    def get_training_stream(self) -> Sequence[Mapping[str, Any]]:
        return self._stream

    def get_objective_fn(self):
        obj = self._algorithm_id

        def _obj_fn(model: nn.Module, cases: Sequence[Mapping[str, Any]]):
            loss, _ = compute_x9_loss(model, cases, objective=obj)
            return loss

        return _obj_fn

    def get_optimizer_factory(self):
        opt_name = self._optimizer_name

        def _factory(params, **kwargs):
            lr = float(kwargs.get("lr", 1e-4))
            wd = float(kwargs.get("weight_decay", 0.01))
            if opt_name == "adamw":
                return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
            return build_x9_optimizer(self._model, optimizer_name=opt_name, lr=lr, weight_decay=wd)

        return _factory

    def get_mechanism_parameters(self) -> dict[str, Sequence[torch.nn.Parameter]]:
        if hasattr(self._model, "get_mechanism_parameters"):
            return self._model.get_mechanism_parameters()
        return {}

    def get_stopping_controller(self) -> Any:
        if hasattr(self._model, "get_stopping_controller"):
            return self._model.get_stopping_controller()
        return None

    def ablate_mechanism(self, mechanism: str):
        if hasattr(self._model, "ablate_mechanism"):
            return self._model.ablate_mechanism(mechanism)
        raise NotImplementedError("Model does not support mechanism ablation")

    def forward_logits(self, token_ids: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        dev = next(self._model.parameters()).device
        t_ids = token_ids.to(dev)
        pos = torch.arange(t_ids.shape[1], device=dev).unsqueeze(0).expand_as(t_ids)
        mask = t_ids.ne(0)
        return self._model(t_ids, pos, mask, **kwargs)

    @torch.inference_mode()
    def generate_batch(
        self,
        prompts: Sequence[str],
        *,
        max_new_bytes: int = 48,
        use_persistent_state: bool = False,
        eval_steps_override: int | None = None,
    ) -> list[PredictionOutput]:
        self._model.eval()
        bounds = [max_new_bytes] * len(prompts)
        texts = self._model.generate_bytes_batch(list(prompts), max_new_bytes_list=bounds)
        return [
            PredictionOutput(
                raw_text=str(txt),
                terminated_by_eos=True,
                valid_utf8="\ufffd" not in str(txt),
                generated_bytes=len(str(txt).encode("utf-8", errors="replace")),
            )
            for txt in texts
        ]

    @torch.inference_mode()
    def score_candidates_logprob(
        self,
        prompt: str,
        candidates: Sequence[str],
        *,
        include_eos: bool | Sequence[bool] = True,
    ) -> list[float]:
        dev = next(self._model.parameters()).device
        self._model.eval()
        scores: list[float] = []
        for cand in candidates:
            ids, eligible, pos, mask, ends = _encode(
                [{"prompt": prompt, "private_gold": {"typed_target": cand}}],
                max_length=getattr(self._model, "max_ctx", 640),
                device=dev,
            )
            out = self._model(ids, pos, mask, prompt_end_positions=ends)
            lp = out["log_p_unified"][0, :-1].float()
            tgt = ids[0, 1:].long()
            el = eligible[0, 1:].bool()
            tok_lp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            scores.append(float((tok_lp * el.float()).sum().item()))
        return scores

    def clone_isolated(self) -> "X9SubjectAdapter":
        cloned_model = copy.deepcopy(self._model)
        return X9SubjectAdapter(
            cloned_model,
            subject_id=f"{self.manifest.subject_id}_clone",
            architecture_id=str(self.manifest.architecture_id),
            algorithm_id=self._algorithm_id,
            data_id=str(self.manifest.data_id),
            optimizer_name=self._optimizer_name,
            dataset=self._dataset,
            training_stream=self._stream,
            source_commit=self.manifest.commit,
            training_exposure=self.manifest.training_exposure,
            is_fixture=self.manifest.is_fixture,
        )


def gauntlet_qualify_x9_subject(
    adapter: X9SubjectAdapter,
    *,
    out_dir: str | Path,
) -> dict[str, Any]:
    """Invoke Palantiri GauntletBridge pre-training qualification returning v2 verdict & 9 rating profiles."""
    verdict = GauntletBridge.qualify_before_training(
        adapter,
        out_dir=Path(out_dir),
        batch_size=4,
        external_panel=None,
        write_verify_receipt=False,
    )
    return verdict.to_dict() if hasattr(verdict, "to_dict") else dict(verdict)


def gauntlet_evaluate_x9_checkpoint(
    adapter: X9SubjectAdapter,
    *,
    out_dir: str | Path,
    stage: str = "final",
) -> dict[str, Any]:
    """Invoke Palantiri GauntletBridge frozen T2 evaluation (weights_mutated == False + 9 profiles)."""
    verdict = GauntletBridge.evaluate_checkpoint(
        adapter,
        out_dir=Path(out_dir),
        stage=stage,
        batch_size=4,
        external_panel=None,
    )
    return verdict.to_dict() if hasattr(verdict, "to_dict") else dict(verdict)
