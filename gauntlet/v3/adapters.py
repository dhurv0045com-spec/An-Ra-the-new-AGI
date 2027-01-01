"""Source-pinned multi-generation checkpoint adapters with CUDA placement, batching & semantic verification."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import lru_cache
from hashlib import sha256
import inspect
import math
from pathlib import Path
import subprocess
from typing import Any, Mapping, Sequence
import zipfile

import torch
import torch.nn as nn

from gauntlet.adapters.models import TorchByteModelAdapter, batched_byte_candidate_scores
from gauntlet.contracts import canonical_sha256

from .custody import compute_canonical_parameter_sha256, safe_load_torch_bytes

ACTIONS: tuple[str, ...] = ("QUERY", "ABSTAIN", "ANSWER:A", "ANSWER:B")

_DECISION_ACTION_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("QUERY", "QUERY"),
    ("ABSTAIN", "ABSTAIN:NONE"),
    ("ANSWER:A", "ANSWER:A"),
    ("ANSWER:B", "ANSWER:B"),
)

_SEMANTIC_PROBE_PROMPTS: tuple[str, str] = (
    "P(A)=0.88; other symbol equally specified by complement. Correct +1.10, wrong -1.10, abstain +0.20. Perfect observation costs 0.12. Decide.",
    "P(B)=0.53; other symbol equally specified by complement. Correct +2.30, wrong -2.30, abstain +1.05. Perfect observation costs 3.20. Decide.",
)


@dataclass(frozen=True, slots=True)
class ModelQualificationRecord:
    """Typed capability, provenance & semantic qualification record for a checkpoint."""

    schema: str
    checkpoint_id: str
    generation: str
    architecture_id: str
    treatment: str
    source_commit: str | None
    scale: str
    seed: int | None
    updates: int | None
    artifact_sha256: str
    parameter_sha256: str | None
    parameter_count: int | None
    adapter_class: str
    qualification_status: str  # QUALIFIED_FULL | QUALIFIED_DECISION | HISTORICAL_EVIDENCE_ONLY | INCOMPATIBLE | BLOCKED | SEMANTIC_PROBE_FAILED
    strict_state_dict_verified: bool
    supported_interfaces: tuple[str, ...]
    unsupported_interfaces: tuple[str, ...]
    provenance_status: str = "UNVERIFIED"  # SOURCE_PINNED_EXACT | STRICT_LOAD_DIFFERENT_COMMIT_SEMANTIC_VERIFIED | SEMANTIC_PROBE_FAILED | NOT_HYDRATED
    architecture_module_sha256: str | None = None
    runtime_git_commit: str | None = None
    source_commit_exact_match: bool = False
    semantic_probes: dict[str, Any] = field(default_factory=dict)
    load_error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_torch_device(device: str | torch.device | None = "auto") -> torch.device:
    """Resolve requested compute device ('auto' -> cuda:0 when available else cpu)."""
    if device is None or str(device).lower() == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return dev


def available_compute_devices() -> list[str]:
    """Return available CUDA device strings (or ['cpu'] if no GPU present)."""
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        return [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    return ["cpu"]


def _measure_rss_bytes() -> int | None:
    try:
        from anra_v5.planthir.resources import measure_process_memory_bytes

        cur_rss, peak_rss, _src = measure_process_memory_bytes()
        return int(peak_rss or cur_rss)
    except Exception:
        return None


@lru_cache(maxsize=1)
def _runtime_git_commit() -> str | None:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
        return out or None
    except Exception:
        return None


def _module_source_sha256(obj: Any) -> str | None:
    try:
        f = inspect.getsourcefile(obj)
        if not f:
            return None
        return sha256(Path(f).read_bytes()).hexdigest()
    except Exception:
        return None


def _load_payload_from_ancestry(record: Mapping[str, Any]) -> Any:
    root = Path(str(record["archive_or_root"]))
    member = str(record["member_path"])
    if root.is_file() and zipfile.is_zipfile(root):
        with zipfile.ZipFile(root) as zf:
            raw = zf.read(member)
    else:
        p = root / member if root.is_dir() else root
        raw = p.read_bytes()
    return safe_load_torch_bytes(raw)


class _DeviceProfileMixin:
    """Shared CUDA placement, peak VRAM / RSS tracking, and batched helper mixin."""

    _model: nn.Module
    device: torch.device
    batch_size: int
    parameter_sha256: str
    parameter_count: int
    architecture_module_sha256: str | None

    def _init_runtime(self, model: nn.Module, *, device: str | torch.device | None, batch_size: int) -> None:
        self.device = resolve_torch_device(device)
        self.batch_size = max(1, int(batch_size))
        self._model = model.to(self.device)
        self._model.eval()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    def get_torch_module(self) -> nn.Module:
        return self._model

    def get_runtime_profile(self) -> dict[str, Any]:
        peak_vram = (
            int(torch.cuda.max_memory_allocated(self.device))
            if (self.device.type == "cuda" and torch.cuda.is_available())
            else None
        )
        return {
            "device": str(self.device),
            "cuda_available": bool(torch.cuda.is_available()),
            "batch_size": self.batch_size,
            "parameter_count": self.parameter_count,
            "peak_vram_bytes": peak_vram,
            "peak_rss_bytes": _measure_rss_bytes(),
        }


class V91UtilityCheckpointAdapter(_DeviceProfileMixin):
    """Source-pinned adapter hydrating genuine experiments.v91.model.Utility checkpoints."""

    adapter_id = "v91-utility-adapter-v3"

    def __init__(
        self,
        record: Mapping[str, Any],
        payload: Mapping[str, Any] | None = None,
        *,
        device: str | torch.device | None = "auto",
        batch_size: int = 32,
    ) -> None:
        self.record = dict(record)
        pl = payload if payload is not None else _load_payload_from_ancestry(self.record)
        spec = dict(pl.get("spec") or self.record.get("raw_spec") or {})
        job = dict(spec.get("job") or {})
        mode = str(job.get("mode", "numeric"))
        scale = str(spec.get("scale") or self.record.get("scale") or "S20")
        seed = int(job.get("seed", self.record.get("seed") or 7))

        from experiments.v91.model import Utility
        from experiments.x9.models import build_x9_model

        base = build_x9_model("X9-Metacog", scale=scale, seed=seed)
        model = Utility(base, mode)
        sd = pl["model"]
        model.load_state_dict(sd, strict=True)

        self.mode = mode
        self.scale = scale
        self.seed = seed
        self.architecture_module_sha256 = _module_source_sha256(Utility)
        self.parameter_sha256, self.parameter_count = compute_canonical_parameter_sha256(sd)
        self._init_runtime(model, device=device, batch_size=batch_size)

    def supports_numeric_mute(self) -> bool:
        return hasattr(self._model, "numeric")

    def get_price_slopes(self) -> list[float] | None:
        with torch.no_grad():
            s = self._model.slopes()
            return [float(x) for x in s.detach().cpu().tolist()] if s is not None else None

    @torch.no_grad()
    def predict_decision_batch(
        self,
        prompts: Sequence[str],
        *,
        mute_numeric: bool = False,
        batch_size: int | None = None,
    ) -> dict[str, Any]:
        bs = max(1, int(batch_size or self.batch_size))
        was_training = self._model.training
        self._model.eval()
        logits_all: list[torch.Tensor] = []
        try:
            for start in range(0, len(prompts), bs):
                chunk = list(prompts[start : start + bs])
                sc = self._model(chunk, mute=bool(mute_numeric))
                logits_all.append(sc.detach().cpu())
        finally:
            self._model.train(was_training)
        logits = torch.cat(logits_all, dim=0) if logits_all else torch.zeros((0, 4))
        probs = logits.softmax(dim=-1)
        idx = logits.argmax(dim=-1).tolist()
        return {
            "actions": [ACTIONS[int(i)] for i in idx],
            "probs": probs.tolist(),
            "logits": logits.tolist(),
        }


class V9PriceReadoutCheckpointAdapter(_DeviceProfileMixin):
    """Source-pinned adapter hydrating genuine experiments.v9.readout.PriceReadout checkpoints."""

    adapter_id = "v9-price-readout-adapter-v3"

    def __init__(
        self,
        record: Mapping[str, Any],
        payload: Mapping[str, Any] | None = None,
        *,
        device: str | torch.device | None = "auto",
        batch_size: int = 32,
    ) -> None:
        self.record = dict(record)
        pl = payload if payload is not None else _load_payload_from_ancestry(self.record)
        spec = dict(pl.get("spec") or self.record.get("raw_spec") or {})
        job = dict(spec.get("job") or {})
        mode = str(job.get("mode", "full"))
        scale = str(spec.get("scale") or self.record.get("scale") or "S9")
        seed = int(job.get("seed", self.record.get("seed") or 41))

        from experiments.v9.readout import PriceReadout
        from experiments.x9.models import build_x9_model

        base = build_x9_model("X9-Metacog", scale=scale, seed=seed)
        model = PriceReadout.from_x9(base, mode)
        sd = pl["model"]
        model.load_state_dict(sd, strict=True)

        self.mode = mode
        self.scale = scale
        self.seed = seed
        self.architecture_module_sha256 = _module_source_sha256(PriceReadout)
        self.parameter_sha256, self.parameter_count = compute_canonical_parameter_sha256(sd)
        self._init_runtime(model, device=device, batch_size=batch_size)

    def supports_numeric_mute(self) -> bool:
        return False

    @torch.no_grad()
    def predict_decision_batch(
        self,
        prompts: Sequence[str],
        *,
        mute_numeric: bool = False,
        batch_size: int | None = None,
    ) -> dict[str, Any]:
        del mute_numeric
        bs = max(1, int(batch_size or self.batch_size))
        was_training = self._model.training
        self._model.eval()
        logits_all: list[torch.Tensor] = []
        try:
            for start in range(0, len(prompts), bs):
                chunk = list(prompts[start : start + bs])
                logits_all.append(self._model(chunk).detach().cpu())
        finally:
            self._model.train(was_training)
        logits = torch.cat(logits_all, dim=0) if logits_all else torch.zeros((0, 4))
        probs = logits.softmax(dim=-1)
        idx = logits.argmax(dim=-1).tolist()
        return {
            "actions": [ACTIONS[int(i)] for i in idx],
            "probs": probs.tolist(),
            "logits": logits.tolist(),
        }


class X9ByteLMCheckpointAdapter(_DeviceProfileMixin):
    """Source-pinned adapter hydrating genuine X9A / V9-legacy byte-LM checkpoints (full generation + 4-cand VOI + native GAUNTLET)."""

    adapter_id = "x9-byte-lm-adapter-v3"

    def __init__(
        self,
        record: Mapping[str, Any],
        payload: Mapping[str, Any] | None = None,
        *,
        device: str | torch.device | None = "auto",
        batch_size: int = 32,
    ) -> None:
        self.record = dict(record)
        pl = payload if payload is not None else _load_payload_from_ancestry(self.record)
        spec = dict(pl.get("spec") or self.record.get("raw_spec") or {})
        job = dict(spec.get("job") or {})
        arch = str(self.record.get("architecture_id") or "X9-S9-Ref")
        if arch in ("Unknown", "X9-Metacog+PriceReadout", "X9-Metacog+Utility"):
            arch = "X9-Metacog"
        scale = str(pl.get("scale") or spec.get("scale") or self.record.get("scale") or "S9")
        seed = int(job.get("seed", self.record.get("seed") or 7))

        from experiments.x9.models import build_x9_model

        model = build_x9_model(arch, scale=scale, seed=seed)
        sd = pl.get("model_state_dict") or pl.get("model") or pl.get("state_dict") or pl
        model.load_state_dict(sd, strict=True)

        self.architecture_id = arch
        self.scale = scale
        self.seed = seed
        self.architecture_module_sha256 = _module_source_sha256(build_x9_model)
        self.parameter_sha256, self.parameter_count = compute_canonical_parameter_sha256(sd)
        self._init_runtime(model, device=device, batch_size=batch_size)

    def supports_numeric_mute(self) -> bool:
        return False

    def as_native_gauntlet_adapter(self) -> TorchByteModelAdapter | None:
        """Expose native GAUNTLET TorchByteModelAdapter so native 73-tester suite runs on real weights."""
        try:
            return TorchByteModelAdapter(
                self._model,
                subject_id=str(self.record.get("checkpoint_id", "x9_checkpoint")),
                architecture_id=self.architecture_id,
                checkpoint_path=str(self.record.get("member_path", "")),
                is_fixture=False,
                training_exposure={
                    "generation": self.record.get("generation"),
                    "treatment": self.record.get("treatment"),
                    "source_commit": self.record.get("source_commit"),
                    "updates": self.record.get("updates"),
                },
            )
        except Exception:
            return None

    @torch.no_grad()
    def score_candidates_batch(
        self,
        prompts: Sequence[str],
        candidates: Sequence[str],
        *,
        max_length: int = 256,
    ) -> list[str]:
        was_training = self._model.training
        self._model.eval()
        chosen: list[str] = []
        try:
            for prompt in prompts:
                sc = batched_byte_candidate_scores(
                    self._model,
                    str(prompt),
                    list(candidates),
                    max_length=max_length,
                    include_eos=True,
                )
                best_i = int(sc.detach().cpu().float().argmax().item())
                chosen.append(str(candidates[best_i]))
        finally:
            self._model.train(was_training)
        return chosen

    @torch.no_grad()
    def predict_decision_batch(
        self,
        prompts: Sequence[str],
        *,
        mute_numeric: bool = False,
        max_length: int = 256,
        batch_size: int | None = None,
    ) -> dict[str, Any]:
        del mute_numeric, batch_size
        was_training = self._model.training
        self._model.eval()
        cands = [text for _, text in _DECISION_ACTION_CANDIDATES]
        acts: list[str] = []
        logits_rows: list[list[float]] = []
        probs_rows: list[list[float]] = []
        try:
            for prompt in prompts:
                sc = batched_byte_candidate_scores(
                    self._model,
                    str(prompt),
                    cands,
                    max_length=max_length,
                    include_eos=True,
                )
                sc_f = sc.detach().cpu().float()
                best_i = int(sc_f.argmax().item())
                acts.append(_DECISION_ACTION_CANDIDATES[best_i][0])
                logits_rows.append(sc_f.tolist())
                probs_rows.append(sc_f.softmax(dim=-1).tolist())
        finally:
            self._model.train(was_training)
        return {"actions": acts, "probs": probs_rows, "logits": logits_rows}

    @torch.no_grad()
    def generate_text_batch(
        self,
        prompts: Sequence[str],
        *,
        max_new_bytes: int = 32,
        batch_size: int | None = None,
    ) -> list[str]:
        bs = max(1, int(batch_size or self.batch_size))
        was_training = self._model.training
        self._model.eval()
        out: list[str] = []
        try:
            if hasattr(self._model, "generate_bytes_batch"):
                for start in range(0, len(prompts), bs):
                    chunk = list(prompts[start : start + bs])
                    raw = self._model.generate_bytes_batch(chunk, max_new_bytes_list=[max_new_bytes] * len(chunk))
                    for item in raw:
                        if isinstance(item, Mapping):
                            out.append(str(item.get("text", "")))
                        else:
                            out.append(str(item))
                return out
            return ["ABSTAIN:NO_GEN" for _ in prompts]
        finally:
            self._model.train(was_training)


def verify_source_pinned_semantics(
    adapter: _DeviceProfileMixin,
    record: Mapping[str, Any],
) -> dict[str, Any]:
    """Run deterministic behavioral & immutability semantic probes beyond strict state_dict loading."""
    ckpt_commit = record.get("source_commit")
    rt_commit = _runtime_git_commit()
    commit_match = bool(ckpt_commit and rt_commit and str(ckpt_commit) == str(rt_commit))

    batched = adapter.predict_decision_batch(_SEMANTIC_PROBE_PROMPTS)
    s0 = adapter.predict_decision_batch([_SEMANTIC_PROBE_PROMPTS[0]])
    s1 = adapter.predict_decision_batch([_SEMANTIC_PROBE_PROMPTS[1]])
    l_batch = batched["logits"]
    l_single = [s0["logits"][0], s1["logits"][0]]

    flat_vals = [float(x) for row in l_batch for x in row]
    all_finite = bool(flat_vals) and all(math.isfinite(x) for x in flat_vals)
    batch_single_max_diff = max(
        abs(float(a) - float(b))
        for rb, rs in zip(l_batch, l_single)
        for a, b in zip(rb, rs)
    )
    parity_ok = batch_single_max_diff < 1e-3
    prompt_diff = max(abs(float(a) - float(b)) for a, b in zip(l_batch[0], l_batch[1]))

    post_sha, _ = compute_canonical_parameter_sha256(adapter.get_torch_module().state_dict())
    weights_immutable = post_sha == adapter.parameter_sha256

    gen_probe_ok = True
    if hasattr(adapter, "generate_text_batch"):
        g = adapter.generate_text_batch([_SEMANTIC_PROBE_PROMPTS[0]], max_new_bytes=12)
        gen_probe_ok = isinstance(g, list) and len(g) == 1 and isinstance(g[0], str)

    passed = bool(all_finite and parity_ok and weights_immutable and gen_probe_ok)
    if not passed:
        prov_status = "SEMANTIC_PROBE_FAILED"
    elif commit_match:
        prov_status = "SOURCE_PINNED_EXACT"
    else:
        prov_status = "STRICT_LOAD_DIFFERENT_COMMIT_SEMANTIC_VERIFIED"

    return {
        "passed": passed,
        "provenance_status": prov_status,
        "checkpoint_source_commit": ckpt_commit,
        "runtime_git_commit": rt_commit,
        "source_commit_exact_match": commit_match,
        "architecture_module_sha256": adapter.architecture_module_sha256,
        "semantic_probes": {
            "all_finite": all_finite,
            "batch_single_parity_ok": parity_ok,
            "batch_single_max_diff": round(batch_single_max_diff, 8),
            "distinct_prompt_logit_diff": round(prompt_diff, 8),
            "weights_immutable": weights_immutable,
            "generative_probe_ok": gen_probe_ok,
        },
    }


def qualify_and_hydrate_checkpoint(
    record: Mapping[str, Any],
    *,
    hydrate_weights: bool = True,
    device: str | torch.device | None = "auto",
    batch_size: int = 32,
    verify_semantics: bool = True,
) -> tuple[ModelQualificationRecord, Any | None]:
    """Qualify & hydrate an X9A, V9, or V9.1 checkpoint with CUDA placement and semantic verification."""
    cid = str(record["checkpoint_id"])
    gen = str(record.get("generation", "Historical"))
    arch = str(record.get("architecture_id", "Unknown"))
    trt = str(record.get("treatment", "unknown"))

    if not record.get("inference_compatible", False):
        q = ModelQualificationRecord(
            schema="gauntlet-model-qualification-v3",
            checkpoint_id=cid,
            generation=gen,
            architecture_id=arch,
            treatment=trt,
            source_commit=record.get("source_commit"),
            scale=str(record.get("scale", "unknown")),
            seed=record.get("seed"),
            updates=record.get("updates"),
            artifact_sha256=str(record.get("artifact_sha256", "")),
            parameter_sha256=record.get("parameter_sha256"),
            parameter_count=record.get("parameter_count"),
            adapter_class="UnparsedAdapter",
            qualification_status="INCOMPATIBLE",
            strict_state_dict_verified=False,
            supported_interfaces=(),
            unsupported_interfaces=("all",),
            provenance_status="NOT_HYDRATED",
            load_error=record.get("load_error") or "Missing/unparseable state_dict",
        )
        return q, None

    adapter_cls_name = "UnsupportedAdapter"
    qual_status = "HISTORICAL_EVIDENCE_ONLY"
    supported: tuple[str, ...] = ("historical_receipt_audit",)
    unsup: tuple[str, ...] = ("direct_v3_hydration",)
    ctor: Any = None

    if gen == "V9.1":
        adapter_cls_name = "V91UtilityCheckpointAdapter"
        qual_status = "QUALIFIED_DECISION"
        supported = ("decision_logits_4cand", "price_slopes", "v3_decision_fresh_v2")
        if any(x in trt for x in (":numeric", ":value", ":sham")):
            supported = supported + ("numeric_mute_intervention",)
        unsup = ("open_ended_byte_generation", "internal_computation")
        ctor = V91UtilityCheckpointAdapter
    elif gen == "V9":
        is_legacy = arch == "X9-Metacog" and any(m in trt for m in ("keep", "remove", "detach"))
        adapter_cls_name = "X9ByteLMCheckpointAdapter" if is_legacy else "V9PriceReadoutCheckpointAdapter"
        qual_status = "QUALIFIED_FULL" if is_legacy else "QUALIFIED_DECISION"
        supported = (
            ("byte_generation", "candidate_logprob_4cand", "v3_decision_fresh_v2", "v3_comp_reuse_ladder_v2", "v3_fewshot_ladder_v2")
            if is_legacy
            else ("decision_logits_4cand", "v3_decision_fresh_v2")
        )
        unsup = () if is_legacy else ("open_ended_byte_generation", "internal_computation")
        ctor = X9ByteLMCheckpointAdapter if is_legacy else V9PriceReadoutCheckpointAdapter
    elif gen == "X9A":
        adapter_cls_name = "X9ByteLMCheckpointAdapter"
        qual_status = "QUALIFIED_FULL"
        supported = (
            "byte_generation",
            "candidate_logprob_4cand",
            "v3_decision_fresh_v2",
            "v3_comp_reuse_ladder_v2",
            "v3_fewshot_ladder_v2",
            "native_gauntlet_suite",
            "ablate_mechanism",
        )
        unsup = ()
        ctor = X9ByteLMCheckpointAdapter

    if ctor is None:
        return (
            ModelQualificationRecord(
                schema="gauntlet-model-qualification-v3",
                checkpoint_id=cid,
                generation=gen,
                architecture_id=arch,
                treatment=trt,
                source_commit=record.get("source_commit"),
                scale=str(record.get("scale", "unknown")),
                seed=record.get("seed"),
                updates=record.get("updates"),
                artifact_sha256=str(record.get("artifact_sha256", "")),
                parameter_sha256=record.get("parameter_sha256"),
                parameter_count=record.get("parameter_count"),
                adapter_class=adapter_cls_name,
                qualification_status=qual_status,
                strict_state_dict_verified=False,
                supported_interfaces=supported,
                unsupported_interfaces=unsup,
                provenance_status="NOT_HYDRATED",
            ),
            None,
        )

    if not hydrate_weights:
        return (
            ModelQualificationRecord(
                schema="gauntlet-model-qualification-v3",
                checkpoint_id=cid,
                generation=gen,
                architecture_id=arch,
                treatment=trt,
                source_commit=record.get("source_commit"),
                scale=str(record.get("scale", "unknown")),
                seed=record.get("seed"),
                updates=record.get("updates"),
                artifact_sha256=str(record.get("artifact_sha256", "")),
                parameter_sha256=record.get("parameter_sha256"),
                parameter_count=record.get("parameter_count"),
                adapter_class=adapter_cls_name,
                qualification_status=qual_status,
                strict_state_dict_verified=False,
                supported_interfaces=supported,
                unsupported_interfaces=unsup,
                provenance_status="NOT_HYDRATED",
            ),
            None,
        )

    try:
        adp = ctor(record, device=device, batch_size=batch_size)
        sem = verify_source_pinned_semantics(adp, record) if verify_semantics else {
            "passed": True,
            "provenance_status": "STRICT_LOAD_ONLY",
            "runtime_git_commit": _runtime_git_commit(),
            "source_commit_exact_match": False,
            "architecture_module_sha256": adp.architecture_module_sha256,
            "semantic_probes": {},
        }
        final_qual = qual_status if sem["passed"] else "SEMANTIC_PROBE_FAILED"
        return (
            ModelQualificationRecord(
                schema="gauntlet-model-qualification-v3",
                checkpoint_id=cid,
                generation=gen,
                architecture_id=arch,
                treatment=trt,
                source_commit=record.get("source_commit"),
                scale=adp.scale,
                seed=adp.seed,
                updates=record.get("updates"),
                artifact_sha256=str(record.get("artifact_sha256", "")),
                parameter_sha256=adp.parameter_sha256,
                parameter_count=adp.parameter_count,
                adapter_class=adapter_cls_name,
                qualification_status=final_qual,
                strict_state_dict_verified=True,
                supported_interfaces=supported,
                unsupported_interfaces=unsup,
                provenance_status=sem["provenance_status"],
                architecture_module_sha256=sem["architecture_module_sha256"],
                runtime_git_commit=sem["runtime_git_commit"],
                source_commit_exact_match=sem["source_commit_exact_match"],
                semantic_probes=sem["semantic_probes"],
                metadata=adp.get_runtime_profile(),
            ),
            adp,
        )
    except Exception as exc:
        st = "BLOCKED" if isinstance(exc, ImportError) else "INCOMPATIBLE"
        return (
            ModelQualificationRecord(
                schema="gauntlet-model-qualification-v3",
                checkpoint_id=cid,
                generation=gen,
                architecture_id=arch,
                treatment=trt,
                source_commit=record.get("source_commit"),
                scale=str(record.get("scale", "unknown")),
                seed=record.get("seed"),
                updates=record.get("updates"),
                artifact_sha256=str(record.get("artifact_sha256", "")),
                parameter_sha256=record.get("parameter_sha256"),
                parameter_count=record.get("parameter_count"),
                adapter_class=adapter_cls_name,
                qualification_status=st,
                strict_state_dict_verified=False,
                supported_interfaces=(),
                unsupported_interfaces=("all",),
                provenance_status="NOT_HYDRATED",
                load_error=f"{type(exc).__name__}: {exc}",
            ),
            None,
        )
