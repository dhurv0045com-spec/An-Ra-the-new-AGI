"""Concrete adapters for X7/X4 architectures, V8 models, Palantiri policies, checkpoints, data, objectives & archives."""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import torch
import torch.nn as nn

from anra_v5.elendril.representation import SpecialToken, UTF8
from anra_v5.planthir.checkpoint_intelligence import CheckpointCatalog
from anra_v5.planthir.contracts import ObservablePolicy, UniversalObservation
from anra_v5.planthir.scoring import decode_generated_bytes
from v5_model.core import packed_layout

from gauntlet.contracts import AdapterCapabilities, SubjectManifest, canonical_sha256

from .base import PredictionOutput, SubjectAdapter
from .reference_model import (
    REFERENCE_ABLATIONS,
    REFERENCE_ARCHITECTURES,
    GauntletReferenceByteModel,
    batched_byte_candidate_scores,
    build_gauntlet_model,
    swap_core_hidden_context,
)


def compute_module_weight_sha256(module: nn.Module) -> str:
    """Compute a deterministic SHA-256 over all parameter and buffer tensors."""
    h = sha256()
    for name, tensor in sorted(module.state_dict().items()):
        t = tensor.detach().cpu().contiguous()
        h.update(name.encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


class TorchByteModelAdapter(SubjectAdapter):
    """Generic adapter for causal byte-level PyTorch cognitive models & checkpoints (X4/X7/X8/HEXCORE/Reference)."""

    adapter_id = "torch-byte-model-adapter"
    adapter_version = "2.0.0"

    def __init__(
        self,
        model: nn.Module,
        *,
        subject_id: str | None = None,
        architecture_id: str | None = None,
        checkpoint_path: str | None = None,
        is_fixture: bool = False,
        training_exposure: dict[str, Any] | None = None,
        objective_fn: Any = None,
        optimizer_factory: Any = None,
        intended_claim: str = "Evaluate cognitive architecture or checkpoint",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self._objective_fn = objective_fn
        self._optimizer_factory = optimizer_factory
        was_training = bool(model.training)
        model.eval()
        try:
            arch = str(
                architecture_id
                or getattr(model, "x8_architecture", None)
                or getattr(model, "x7_architecture", None)
                or getattr(model, "architecture", "Unknown")
            )
            has_core = hasattr(model, "core") and hasattr(model.core, "forward_hidden")
            can_depth = arch in ("C-DEPTH+", "U4-Fix") or "DEPTH" in arch or "U4" in arch
            mechs: list[str] = []
            if hasattr(model, "ablate_mechanism"):
                mechs = list(REFERENCE_ABLATIONS)
            w_sha = compute_module_weight_sha256(model)
        finally:
            model.train(was_training)
        caps = AdapterCapabilities(
            can_generate=hasattr(model, "generate_bytes_batch"),
            can_logprob_score=True,
            can_forward_logits=True,
            can_backward=True,
            can_step_depth=can_depth,
            can_ablate_mechanisms=bool(mechs),
            can_swap_hidden=has_core,
            can_reset_memory=hasattr(model, "reset_episode"),
            can_clone_for_t3=True,
            supports_fp16=True,
            supported_mechanisms=tuple(mechs),
            is_trainable_module=True,
            has_objective=objective_fn is not None,
            has_optimizer=optimizer_factory is not None,
        )
        unknown_reasons: dict[str, str] = {}
        if training_exposure is None:
            unknown_reasons["training_exposure"] = "no verified training exposure receipt supplied"
        if checkpoint_path is None:
            unknown_reasons["checkpoint_path"] = "in-memory module without external checkpoint file"

        manifest = SubjectManifest(
            subject_id=subject_id or f"model-{arch}-{w_sha[:10]}",
            subject_kind="checkpoint" if checkpoint_path else "architecture",
            intended_claim=intended_claim,
            model_id=arch,
            architecture_id=arch,
            checkpoint_path=checkpoint_path,
            checkpoint_sha256=w_sha,
            tokenizer_id="UTF8-byte-v1",
            training_exposure=training_exposure,
            unknown_reasons=unknown_reasons,
            adapter_id=self.adapter_id,
            adapter_version=self.adapter_version,
            capabilities=caps,
            is_fixture=is_fixture,
            metadata=dict(metadata or {}),
        )
        super().__init__(manifest)

    def get_torch_module(self) -> nn.Module:
        return self.model

    def get_objective_fn(self) -> Any:
        return self._objective_fn

    def get_optimizer_factory(self) -> Any:
        return self._optimizer_factory

    def get_stopping_controller(self) -> Any:
        for attr in ("stopping_controller", "halt_controller", "_stopping_controller"):
            ctrl = getattr(self.model, attr, None)
            if ctrl is not None:
                return ctrl
        return None

    def get_mechanism_parameters(self) -> dict[str, Sequence[nn.Parameter]]:
        if hasattr(self.model, "gauntlet_mechanisms") and callable(self.model.gauntlet_mechanisms):
            raw = self.model.gauntlet_mechanisms()
            if isinstance(raw, Mapping):
                return {str(k): list(v) for k, v in raw.items()}
        groups: dict[str, list[nn.Parameter]] = {}
        mech_tokens = (
            ("evidence", ("_x7_evidence", "evidence", "pointer")),
            ("donor_graft", ("_x7_donor", "donor", "graft")),
            ("router", ("hexcore_router", "router")),
            ("executor", ("hexcore_executor", "contractive", "state_executor")),
            ("dsr", ("dsr_layer", "dsr")),
            ("stopping", ("stopping_controller", "halt")),
            ("x7_mechanism", ("_x7_",)),
        )
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            low = name.lower()
            for fam, toks in mech_tokens:
                if any(tok in low for tok in toks):
                    groups.setdefault(fam, []).append(param)
                    break
        return groups

    def get_graft_parameters(self) -> Sequence[nn.Parameter]:
        mechs = self.get_mechanism_parameters()
        if "donor_graft" in mechs:
            return list(mechs["donor_graft"])
        out: list[nn.Parameter] = []
        for name, p in self.model.named_parameters():
            if any(t in name.lower() for t in ("donor", "graft")) and p.requires_grad:
                out.append(p)
        return out

    def weight_sha256(self) -> str:
        return compute_module_weight_sha256(self.model)

    def reset_memory(self) -> None:
        if hasattr(self.model, "reset_episode"):
            self.model.reset_episode()

    @torch.no_grad()
    def generate_batch(
        self,
        prompts: Sequence[str],
        *,
        max_new_bytes: int = 48,
        use_persistent_state: bool = False,
        eval_steps_override: int | None = None,
    ) -> list[PredictionOutput]:
        was_training = bool(self.model.training)
        self.model.eval()
        try:
            raw_rows = self.model.generate_bytes_batch(
                list(prompts),
                max_new_bytes_list=[int(max_new_bytes)] * len(prompts),
                use_persistent_state=use_persistent_state,
                eval_steps_override=eval_steps_override,
            )
            out: list[PredictionOutput] = []
            for r in raw_rows:
                if isinstance(r, Mapping):
                    text_val = r.get("text", "")
                    raw_text = text_val if isinstance(text_val, str) else str(text_val)
                    out.append(
                        PredictionOutput(
                            raw_text=raw_text,
                            terminated_by_eos=bool(r.get("terminated_by_eos", False)),
                            valid_utf8=bool(r.get("valid_utf8", True)),
                            generated_bytes=int(r.get("generated_bytes", len(raw_text.encode("utf-8", errors="replace")))),
                            seq_log_prob=float(r["seq_log_prob"]) if r.get("seq_log_prob") is not None else None,
                            confidence=float(r["mean_token_prob"]) if r.get("mean_token_prob") is not None else None,
                            metadata={
                                "epistemic_uncertainty": r.get("epistemic_uncertainty"),
                                "info_uncertainty": r.get("info_uncertainty"),
                                "halted_by_controller": r.get("halted_by_controller"),
                            },
                        )
                    )
                else:
                    raw_s = str(r)
                    out.append(
                        PredictionOutput(
                            raw_text=raw_s,
                            terminated_by_eos=True,
                            valid_utf8=True,
                            generated_bytes=len(raw_s.encode("utf-8", errors="replace")),
                        )
                    )
            return out
        finally:
            self.model.train(was_training)

    @torch.no_grad()
    def score_candidates_logprob(
        self,
        prompt: str,
        candidates: Sequence[str],
        *,
        include_eos: bool | Sequence[bool] = True,
    ) -> list[float]:
        was_training = bool(self.model.training)
        self.model.eval()
        try:
            max_len = int(getattr(self.model, "max_ctx", 512))
            scores = batched_byte_candidate_scores(
                self.model,
                prompt,
                candidates,
                max_length=max_len,
                include_eos=include_eos,
            )
            return [float(x) for x in scores.detach().cpu().tolist()]
        finally:
            self.model.train(was_training)

    def forward_logits(self, token_ids: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        pos, mask = packed_layout(torch.zeros_like(token_ids), torch_module=torch)
        return self.model(token_ids, pos, mask, **kwargs)

    @contextmanager
    def ablate_mechanism(self, mechanism: str) -> Iterator[str]:
        with self.model.ablate_mechanism(mechanism) as m:
            yield m

    @contextmanager
    def swap_hidden(self, donor_prompt: str | None, mode: str = "donor", *, seed: int = 0) -> Iterator[None]:
        with swap_core_hidden_context(self.model, donor_prompt, mode=mode, seed=seed):
            yield

    def clone_isolated(self) -> "TorchByteModelAdapter":
        cloned = deepcopy(self.model)
        return TorchByteModelAdapter(
            cloned,
            subject_id=f"{self.manifest.subject_id}-clone",
            architecture_id=self.manifest.architecture_id,
            checkpoint_path=self.manifest.checkpoint_path,
            is_fixture=self.manifest.is_fixture,
            training_exposure=self.manifest.training_exposure,
            objective_fn=self._objective_fn,
            optimizer_factory=self._optimizer_factory,
            intended_claim=self.manifest.intended_claim,
            metadata={**self.manifest.metadata, "cloned_from": self.manifest.subject_id},
        )


X7ModelAdapter = TorchByteModelAdapter


class PalantiriPolicyAdapter(SubjectAdapter):
    """Wraps any Palantiri `ObservablePolicy` (V8, X1-RD2, X1-S20, Hitchhiker, Hexcore)."""

    adapter_id = "palantiri-observable-policy-adapter"
    adapter_version = "1.0.0"

    def __init__(
        self,
        policy: ObservablePolicy,
        *,
        subject_id: str,
        architecture_id: str | None = None,
        checkpoint_sha256: str | None = None,
        intended_claim: str = "Evaluate Palantiri ObservablePolicy",
        is_fixture: bool = False,
    ) -> None:
        self.policy = policy
        manifest = SubjectManifest(
            subject_id=subject_id,
            subject_kind="model",
            intended_claim=intended_claim,
            model_id=subject_id,
            architecture_id=architecture_id or getattr(policy, "architecture", None),
            checkpoint_sha256=checkpoint_sha256,
            adapter_id=self.adapter_id,
            adapter_version=self.adapter_version,
            capabilities=AdapterCapabilities(
                can_generate=True,
                can_logprob_score=callable(getattr(policy, "score_candidates_logprob", None)),
            ),
            is_fixture=is_fixture,
            unknown_reasons={
                "training_exposure": "policy wrapped externally without training exposure ledger",
            },
        )
        super().__init__(manifest)

    def score_candidates_logprob(
        self,
        prompt: str,
        candidates: Sequence[str],
        *,
        include_eos: bool | Sequence[bool] = True,
    ) -> list[float]:
        fn = getattr(self.policy, "score_candidates_logprob", None)
        if not callable(fn):
            raise NotImplementedError(f"{self.adapter_id} policy does not expose score_candidates_logprob")
        return [float(x) for x in fn(prompt, candidates, include_eos=include_eos)]

    def generate_batch(
        self,
        prompts: Sequence[str],
        *,
        max_new_bytes: int = 48,
        use_persistent_state: bool = False,
        eval_steps_override: int | None = None,
    ) -> list[PredictionOutput]:
        out: list[PredictionOutput] = []
        for idx, p in enumerate(prompts):
            obs = UniversalObservation(
                world_id=f"gauntlet-{idx}",
                step=0,
                rendered_text=str(p),
                available_tools={"query": "QUERY=1" in p, "retrieve": "RETRIEVE=1" in p},
                consumed_tools=(),
                metadata={"max_new_bytes": int(max_new_bytes)},
            )
            action, telemetry = self.policy.propose_with_telemetry(obs)
            op = str(getattr(action, "operation", "ANSWER"))
            arg = getattr(action, "argument", None)
            raw = f"{op}:{arg}" if arg is not None and str(arg) != "" else op
            tel_map = dict(telemetry) if isinstance(telemetry, Mapping) else {}
            conf = tel_map.get("confidence")
            if conf is None:
                dist = getattr(action, "action_distribution", None)
                if isinstance(dist, Mapping) and dist:
                    conf = max(float(v) for v in dist.values())
            out.append(
                PredictionOutput(
                    raw_text=raw,
                    terminated_by_eos=True,
                    valid_utf8=True,
                    generated_bytes=len(raw.encode("utf-8")),
                    seq_log_prob=float(getattr(action, "log_probability", 0.0)),
                    confidence=float(conf) if conf is not None else None,
                    metadata={"telemetry": tel_map},
                )
            )
        return out


class CheckpointArtifactAdapter(SubjectAdapter):
    """Loads and validates raw `.pt` or Palantiri CheckpointStore/ZIP checkpoints without retraining."""

    adapter_id = "checkpoint-artifact-adapter"
    adapter_version = "2.0.0"

    def __init__(
        self,
        checkpoint_path: Path | str,
        *,
        expected_parent_sha256: str | None = None,
        model_loader: Callable[[Path], nn.Module] | None = None,
        training_exposure: Mapping[str, Any] | None = None,
        intended_claim: str = "Verify checkpoint integrity and evaluate frozen capabilities",
        is_fixture: bool = False,
    ) -> None:
        self.path = Path(checkpoint_path)
        self.payload: dict[str, Any] = {}
        self.load_error: str | None = None
        self.file_sha256: str | None = None
        self.inner_adapter: SubjectAdapter | None = None
        self._model_loader = model_loader
        self._ext_training_exposure = dict(training_exposure) if training_exposure is not None else None

        if not self.path.exists():
            self.load_error = f"Checkpoint file not found: {self.path}"
        else:
            try:
                self.file_sha256 = sha256(self.path.read_bytes()).hexdigest()
                if self.path.suffix.lower() in (".pt", ".pth", ".ckpt"):
                    if hasattr(CheckpointCatalog, "inspect_pt_file"):
                        try:
                            inspected = CheckpointCatalog.inspect_pt_file(self.path)
                            if isinstance(inspected, Mapping):
                                self.payload["planthir_inspection"] = dict(inspected)
                        except Exception:
                            pass
                    loaded = torch.load(self.path, map_location="cpu", weights_only=True)
                    if not isinstance(loaded, Mapping):
                        self.load_error = f"Unsupported checkpoint object type: {type(loaded).__name__}"
                    else:
                        self.payload.update(dict(loaded))
                        self._try_hydrate_model()
                elif self.path.suffix.lower() == ".zip":
                    cat = CheckpointCatalog(self.path)
                    recs = cat.discover_checkpoints()
                    self.payload = {"catalog_records": [r.to_dict() for r in recs]}
                else:
                    self.load_error = f"Unsupported checkpoint extension: {self.path.suffix}"
            except Exception as exc:  # noqa: BLE001
                self.load_error = f"{type(exc).__name__}: {exc}"

        caps = (
            self.inner_adapter.capabilities
            if self.inner_adapter is not None
            else AdapterCapabilities()
        )
        arch_id = self.payload.get("architecture") if isinstance(self.payload, Mapping) else None
        meta = dict(self.payload.get("metadata", {})) if isinstance(self.payload.get("metadata"), Mapping) else {}
        if expected_parent_sha256:
            meta["expected_parent_sha256"] = expected_parent_sha256
        exp = self._ext_training_exposure or (
            self.payload.get("training_exposure") if isinstance(self.payload.get("training_exposure"), dict) else None
        )
        manifest = SubjectManifest(
            subject_id=f"ckpt-{self.path.stem}-{(self.file_sha256 or 'missing')[:10]}",
            subject_kind="checkpoint",
            intended_claim=intended_claim,
            model_id=str(arch_id) if arch_id else None,
            architecture_id=str(arch_id) if arch_id else None,
            checkpoint_path=str(self.path),
            checkpoint_sha256=self.file_sha256,
            training_exposure=exp,
            unknown_reasons={} if exp else {
                "training_exposure": "checkpoint artifact did not embed verified training_exposure"
            },
            adapter_id=self.adapter_id,
            adapter_version=self.adapter_version,
            capabilities=caps,
            is_fixture=is_fixture,
            metadata=meta,
        )
        super().__init__(manifest)

    def _try_hydrate_model(self) -> None:
        if self._model_loader is not None:
            model = self._model_loader(self.path)
            arch = str(
                self.payload.get("architecture")
                or getattr(model, "x8_architecture", None)
                or getattr(model, "x7_architecture", None)
                or getattr(model, "architecture", "Custom")
            )
            self.inner_adapter = TorchByteModelAdapter(
                model,
                subject_id=f"ckpt-{self.path.stem}",
                architecture_id=arch,
                checkpoint_path=str(self.path),
                is_fixture=bool(self.payload.get("is_fixture", False)),
                training_exposure=self._ext_training_exposure or self.payload.get("training_exposure"),
                metadata=self.payload.get("metadata") if isinstance(self.payload.get("metadata"), dict) else {},
            )
            return
        sd = self.payload.get("state_dict")
        if sd is None and all(isinstance(v, torch.Tensor) for v in self.payload.values() if v is not self.payload.get("planthir_inspection")):
            sd = {k: v for k, v in self.payload.items() if isinstance(v, torch.Tensor)}
        arch = self.payload.get("architecture")
        scale = self.payload.get("scale", "tiny")
        schema = self.payload.get("schema", "")
        if isinstance(sd, Mapping) and isinstance(arch, str) and arch in REFERENCE_ARCHITECTURES:
            seed = int(self.payload.get("seed", 7))
            if schema == "gauntlet-ref-checkpoint-v1" or str(scale).lower() == "reference":
                model = GauntletReferenceByteModel(architecture=arch, seed=seed)
            else:
                model = build_gauntlet_model(arch, str(scale), seed=seed)
            model.load_state_dict(sd, strict=True)
            self.inner_adapter = TorchByteModelAdapter(
                model,
                subject_id=f"ckpt-{self.path.stem}",
                architecture_id=arch,
                checkpoint_path=str(self.path),
                is_fixture=bool(self.payload.get("is_fixture", False)),
                training_exposure=self._ext_training_exposure or self.payload.get("training_exposure"),
                metadata=self.payload.get("metadata") if isinstance(self.payload.get("metadata"), dict) else {},
            )

    def get_checkpoint_payload(self) -> Mapping[str, Any]:
        return {
            "path": str(self.path),
            "file_sha256": self.file_sha256,
            "load_error": self.load_error,
            "payload": self.payload,
        }

    def get_torch_module(self) -> nn.Module | None:
        return self.inner_adapter.get_torch_module() if self.inner_adapter is not None else None

    def weight_sha256(self) -> str | None:
        if self.inner_adapter is not None:
            return self.inner_adapter.weight_sha256()
        return self.file_sha256

    def generate_batch(self, prompts: Sequence[str], **kwargs: Any) -> list[PredictionOutput]:
        if self.inner_adapter is None:
            raise NotImplementedError(self.load_error or "Checkpoint lacks hydrated model metadata")
        return self.inner_adapter.generate_batch(prompts, **kwargs)

    def score_candidates_logprob(self, prompt: str, candidates: Sequence[str], **kwargs: Any) -> list[float]:
        if self.inner_adapter is None:
            raise NotImplementedError(self.load_error or "Checkpoint lacks hydrated model metadata")
        return self.inner_adapter.score_candidates_logprob(prompt, candidates, **kwargs)

    def forward_logits(self, token_ids: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        if self.inner_adapter is None:
            raise NotImplementedError(self.load_error or "Checkpoint lacks hydrated model metadata")
        return self.inner_adapter.forward_logits(token_ids, **kwargs)

    def reset_memory(self) -> None:
        if self.inner_adapter is not None:
            self.inner_adapter.reset_memory()

    @contextmanager
    def ablate_mechanism(self, mechanism: str) -> Iterator[str]:
        if self.inner_adapter is None:
            raise NotImplementedError("Checkpoint lacks hydrated model")
        with self.inner_adapter.ablate_mechanism(mechanism) as m:
            yield m

    @contextmanager
    def swap_hidden(self, donor_prompt: str | None, mode: str = "donor", *, seed: int = 0) -> Iterator[None]:
        if self.inner_adapter is None:
            raise NotImplementedError("Checkpoint lacks hydrated model")
        with self.inner_adapter.swap_hidden(donor_prompt, mode, seed=seed):
            yield

    def clone_isolated(self) -> SubjectAdapter:
        if self.inner_adapter is None:
            raise NotImplementedError("Checkpoint lacks hydrated model")
        return self.inner_adapter.clone_isolated()

    def get_mechanism_parameters(self) -> dict[str, Sequence[nn.Parameter]]:
        return self.inner_adapter.get_mechanism_parameters() if self.inner_adapter is not None else {}

    def get_graft_parameters(self) -> Sequence[nn.Parameter]:
        return self.inner_adapter.get_graft_parameters() if self.inner_adapter is not None else ()

    def get_optimizer_factory(self) -> Any:
        return self.inner_adapter.get_optimizer_factory() if self.inner_adapter is not None else None

    def get_stopping_controller(self) -> Any:
        return self.inner_adapter.get_stopping_controller() if self.inner_adapter is not None else None


class DatasetAdapter(SubjectAdapter):
    """Wraps a dataset bundle (splits, records, intended exposure, training stream, or Gauntlet panel)."""

    adapter_id = "dataset-adapter"
    adapter_version = "2.0.0"

    def __init__(
        self,
        *,
        subject_id: str,
        splits: Mapping[str, Sequence[Mapping[str, Any]]],
        intended_recipe: Mapping[str, Any] | None = None,
        training_stream: Sequence[Mapping[str, Any]] | Callable[[], Sequence[Mapping[str, Any]]] | None = None,
        is_fixture: bool = False,
        intended_claim: str = "Audit dataset schema, leakage, shortcuts, and coverage",
    ) -> None:
        self.splits = {str(k): [dict(x) for x in v] for k, v in splits.items()}
        self.intended_recipe = dict(intended_recipe or {})
        self._training_stream = training_stream
        flat = [row for rows in self.splits.values() for row in rows]
        self._flat = flat
        manifest = SubjectManifest(
            subject_id=subject_id,
            subject_kind="data",
            intended_claim=intended_claim,
            data_id=subject_id,
            adapter_id=self.adapter_id,
            adapter_version=self.adapter_version,
            capabilities=AdapterCapabilities(has_dataset=True),
            is_fixture=is_fixture,
            metadata={
                "split_counts": {k: len(v) for k, v in self.splits.items()},
                "dataset_digest": canonical_sha256(self.splits),
                "stream_digest": canonical_sha256(training_stream) if not callable(training_stream) else None,
                "intended_recipe": self.intended_recipe,
                "has_training_stream": training_stream is not None,
            },
        )
        super().__init__(manifest)

    def get_dataset(self) -> Sequence[Mapping[str, Any]]:
        return self._flat

    def get_splits(self) -> dict[str, list[dict[str, Any]]]:
        return self.splits

    def get_training_stream(self) -> Sequence[Mapping[str, Any]] | None:
        if self._training_stream is None:
            return None
        if callable(self._training_stream):
            return [dict(x) for x in self._training_stream()]
        return [dict(x) for x in self._training_stream]


class ObjectiveAlgorithmAdapter(SubjectAdapter):
    """Wraps an objective / loss / optimizer callable for T1 exact mathematical checks."""

    adapter_id = "objective-algorithm-adapter"
    adapter_version = "2.0.0"

    def __init__(
        self,
        *,
        subject_id: str,
        objective_fn: Callable[..., Mapping[str, Any]],
        objective_name: str = "pure-ce",
        model_factory: Callable[[], nn.Module] | None = None,
        optimizer_factory: Callable[..., Any] | None = None,
        extra_kwargs: Mapping[str, Any] | None = None,
        is_fixture: bool = False,
        intended_claim: str = "Verify loss, gradient, counterfactual, and optimizer behavior",
    ) -> None:
        self.objective_fn = objective_fn
        self.objective_name = str(objective_name)
        self.model_factory = model_factory or (lambda: build_gauntlet_model("Base", "tiny", seed=7))
        self.optimizer_factory = optimizer_factory
        self.extra_kwargs = dict(extra_kwargs or {})
        manifest = SubjectManifest(
            subject_id=subject_id,
            subject_kind="algorithm",
            intended_claim=intended_claim,
            algorithm_id=self.objective_name,
            adapter_id=self.adapter_id,
            adapter_version=self.adapter_version,
            capabilities=AdapterCapabilities(
                has_objective=True,
                can_backward=True,
                has_optimizer=True,
            ),
            is_fixture=is_fixture,
            metadata={"objective_name": self.objective_name},
        )
        super().__init__(manifest)

    def get_objective_fn(self) -> Callable[..., Mapping[str, Any]]:
        return self.objective_fn

    def get_optimizer_factory(self) -> Any:
        return self.optimizer_factory


class ArchiveReceiptAdapter(SubjectAdapter):
    """Wraps an exported Gauntlet or Palantiri run/archive directory for independent verification."""

    adapter_id = "archive-receipt-adapter"
    adapter_version = "1.0.0"

    def __init__(
        self,
        archive_or_run_dir: Path | str,
        *,
        is_fixture: bool = False,
        intended_claim: str = "Verify archive/run evidence custody and independent rescore",
    ) -> None:
        self.root = Path(archive_or_run_dir)
        manifest = SubjectManifest(
            subject_id=f"archive-{self.root.name}",
            subject_kind="archive",
            intended_claim=intended_claim,
            adapter_id=self.adapter_id,
            adapter_version=self.adapter_version,
            capabilities=AdapterCapabilities(has_archive=True),
            is_fixture=is_fixture,
            metadata={"root_path": str(self.root)},
        )
        super().__init__(manifest)

    def get_archive_bundle(self) -> Mapping[str, Any]:
        return {"root": str(self.root), "exists": self.root.exists()}


def save_x7_checkpoint_for_gauntlet(
    model: nn.Module,
    path: Path | str,
    *,
    architecture: str,
    scale: str = "tiny",
    seed: int = 7,
    is_fixture: bool = True,
    training_exposure: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Persist a compatible X7 or Reference model with full Gauntlet-inspectable metadata."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    is_ref = isinstance(model, GauntletReferenceByteModel) or str(scale).lower() == "reference"
    payload = {
        "schema": "gauntlet-ref-checkpoint-v1" if is_ref else "gauntlet-x7-checkpoint-v1",
        "architecture": architecture,
        "scale": "reference" if is_ref else scale,
        "seed": int(seed),
        "is_fixture": bool(is_fixture),
        "training_exposure": dict(training_exposure) if training_exposure is not None else None,
        "metadata": dict(metadata or {}),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    torch.save(payload, out)
    return out


save_checkpoint_for_gauntlet = save_x7_checkpoint_for_gauntlet
