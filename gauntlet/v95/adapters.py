"""Typed V9.5 adapter capability contract, identity-bound cache, and good/broken replay subjects."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from gauntlet.contracts import canonical_sha256
from gauntlet.v4.io_contract import (
    AdapterContractError,
    compute_module_parameter_digest,
)
from gauntlet.v95.schema import (
    V95_PROTOCOL_VERSION,
    CanonicalCase,
    CaseStatus,
    EvalTrack,
)
from gauntlet.v95.worlds import exact_decision_q_values


@dataclass(frozen=True, slots=True)
class V95AdapterCapabilities:
    """Explicit capability declaration; unsupported paths never count as PASS."""

    supported_tracks: frozenset[EvalTrack]
    supports_trace: bool = False
    supports_logprobs: bool = False
    supports_logits: bool = False
    supports_numeric: bool = False
    supports_interventions: bool = False
    supports_state_restoration: bool = False
    device: str = "cpu"


@dataclass
class V95Prediction:
    """Typed model output record preserving engineering vs capability states."""

    case_id: str
    status: CaseStatus
    answer: str | None = None
    trace: tuple[str, ...] = ()
    confidence: float | None = None
    numeric_value: float | None = None
    error_code: str | None = None
    error_detail: str | None = None
    from_cache: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "status": self.status.value,
            "answer": self.answer,
            "trace": list(self.trace),
            "confidence": self.confidence,
            "numeric_value": self.numeric_value,
            "error_code": self.error_code,
            "error_detail": self.error_detail,
            "from_cache": self.from_cache,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> V95Prediction:
        if not isinstance(payload, Mapping) or not payload.get("case_id"):
            raise AdapterContractError("INVALID_PREDICTION_RECORD", "Prediction record must be a mapping with non-empty case_id", probe_name="cold_rescore")
        status = CaseStatus(str(payload["status"]))
        nv = payload.get("numeric_value")
        if nv is not None:
            if isinstance(nv, bool) or not isinstance(nv, (int, float)) or not math.isfinite(float(nv)):
                raise AdapterContractError("NON_FINITE_NUMERIC", f"Invalid numeric_value {nv!r}", probe_name="cold_rescore")
            nv = float(nv)
        conf = payload.get("confidence")
        if conf is not None:
            if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not math.isfinite(float(conf)):
                raise AdapterContractError("NON_FINITE_CONFIDENCE", f"Invalid confidence {conf!r}", probe_name="cold_rescore")
            conf = float(conf)
        trace_raw = payload.get("trace") or ()
        if not isinstance(trace_raw, (list, tuple)) or any(not isinstance(x, str) for x in trace_raw):
            raise AdapterContractError("INVALID_TRACE_TYPE", "trace must be a sequence of strings", probe_name="cold_rescore")
        ans = payload.get("answer")
        if ans is not None and not isinstance(ans, str):
            raise AdapterContractError("INVALID_ANSWER_TYPE", f"answer must be str, got {type(ans).__name__}", probe_name="cold_rescore")
        return cls(
            case_id=str(payload["case_id"]),
            status=status,
            answer=ans,
            trace=tuple(trace_raw),
            confidence=conf,
            numeric_value=nv,
            error_code=payload.get("error_code"),
            error_detail=payload.get("error_detail"),
            from_cache=bool(payload.get("from_cache", False)),
        )


class V95SubjectAdapter:
    """Wraps any live CPU/CUDA nn.Module or callable while isolating private CanonicalCase fields."""

    def __init__(
        self,
        *,
        subject_id: str,
        architecture_id: str,
        capabilities: V95AdapterCapabilities,
        predict_fn: Callable[[Mapping[str, Any]], Any],
        module: torch.nn.Module | None = None,
        logits_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        intervention_fn: Callable[[Mapping[str, Any], str], Any] | None = None,
        decoder_config: Mapping[str, Any] | None = None,
        seed: int = 0,
        training_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.subject_id = str(subject_id)
        self.architecture_id = str(architecture_id)
        self.capabilities = capabilities
        self._predict_fn = predict_fn
        self.module = module
        self._logits_fn = logits_fn
        self._intervention_fn = intervention_fn
        self.decoder_config = dict(decoder_config or {"mode": "greedy", "temp": 0.0})
        self.seed = int(seed)
        self.training_metadata = dict(training_metadata or {})
        self.expected_device = torch.device(capabilities.device)

    def parameter_digest(self) -> str:
        dig = compute_module_parameter_digest(self.module)
        if dig is not None:
            return dig
        return canonical_sha256({"subject_id": self.subject_id, "arch": self.architecture_id, "seed": self.seed})

    def _check_device(self) -> None:
        if isinstance(self.module, torch.nn.Module):
            p = next(self.module.parameters(), None)
            if p is not None and p.device != self.expected_device:
                raise AdapterContractError(
                    "DEVICE_MISMATCH",
                    f"Module param on {p.device}, expected {self.expected_device}",
                    probe_name="device_check",
                )

    def _coerce_output(self, case: CanonicalCase, raw: Any) -> V95Prediction:
        if isinstance(raw, V95Prediction):
            return raw
        if not isinstance(raw, Mapping):
            raise AdapterContractError(
                "INVALID_OUTPUT_TYPE",
                f"Expected Mapping output for {case.case_id}, got {type(raw).__name__}",
                probe_name="output_schema",
            )
        if "numeric_value" in raw and raw["numeric_value"] is not None:
            nv = raw["numeric_value"]
            if isinstance(nv, bool) or not isinstance(nv, (int, float)) or not math.isfinite(float(nv)):
                raise AdapterContractError("NON_FINITE_NUMERIC", f"Invalid numeric_value {nv!r}", probe_name="output_schema")
            nv_f = float(nv)
        else:
            nv_f = None
        conf = raw.get("confidence")
        if conf is not None:
            if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not math.isfinite(float(conf)):
                raise AdapterContractError("NON_FINITE_CONFIDENCE", f"Invalid confidence {conf!r}", probe_name="output_schema")
            conf = float(conf)
        ans = raw.get("answer")
        if ans is None and nv_f is not None:
            ans = str(nv_f)
        if ans is not None and not isinstance(ans, str):
            raise AdapterContractError("INVALID_ANSWER_TYPE", f"answer must be str, got {type(ans).__name__}", probe_name="output_schema")
        if ans is None and nv_f is None:
            raise AdapterContractError("MISSING_ANSWER", f"Output missing both answer and numeric_value for {case.case_id}", probe_name="output_schema")
        trace_raw = raw.get("trace", ())
        if not isinstance(trace_raw, (list, tuple)) or any(not isinstance(x, str) for x in trace_raw):
            raise AdapterContractError("INVALID_TRACE_TYPE", "trace must be a sequence of strings", probe_name="output_schema")
        return V95Prediction(
            case_id=case.case_id,
            status=CaseStatus.PASS,  # provisional until scored against gold
            answer=ans,
            trace=tuple(trace_raw),
            confidence=conf,
            numeric_value=nv_f,
        )

    def predict_one(self, case: CanonicalCase) -> V95Prediction:
        if case.track not in self.capabilities.supported_tracks:
            return V95Prediction(
                case_id=case.case_id,
                status=CaseStatus.UNSUPPORTED,
                error_code="TRACK_UNSUPPORTED",
                error_detail=f"Track {case.track.value!r} not supported by {self.subject_id}",
            )
        was_train = bool(self.module.training) if isinstance(self.module, torch.nn.Module) else None
        if isinstance(self.module, torch.nn.Module):
            self.module.eval()
        try:
            self._check_device()
            with torch.inference_mode():
                # Strictly pass ONLY public model_view() — hidden fields never leave the judge!
                raw = self._predict_fn(case.model_view())
            return self._coerce_output(case, raw)
        except AdapterContractError as exc:
            return V95Prediction(
                case_id=case.case_id,
                status=CaseStatus.ADAPTER_ERROR,
                error_code=exc.code,
                error_detail=exc.detail,
            )
        except Exception as exc:  # noqa: BLE001 - intentional isolation of user predict_fn into ADAPTER_ERROR
            return V95Prediction(
                case_id=case.case_id,
                status=CaseStatus.ADAPTER_ERROR,
                error_code="RUNTIME_EXCEPTION",
                error_detail=f"{type(exc).__name__}: {exc}",
            )
        finally:
            if isinstance(self.module, torch.nn.Module) and was_train is not None:
                self.module.train(was_train)

    def check_logits(self) -> dict[str, Any]:
        if not self.capabilities.supports_logits:
            return {"status": CaseStatus.UNSUPPORTED.value, "code": "LOGITS_UNSUPPORTED"}
        if self._logits_fn is None and not isinstance(self.module, torch.nn.Module):
            return {"status": CaseStatus.ADAPTER_ERROR.value, "code": "MISSING_LOGITS"}
        try:
            self._check_device()
            x = torch.tensor([[1, 2, 3, 4]], dtype=torch.long, device=self.expected_device)
            with torch.inference_mode():
                out = self._logits_fn(x) if self._logits_fn is not None else self.module(x)
            if not isinstance(out, torch.Tensor):
                return {"status": CaseStatus.ADAPTER_ERROR.value, "code": "BAD_LOGITS_TYPE"}
            if not torch.isfinite(out).all():
                return {"status": CaseStatus.ADAPTER_ERROR.value, "code": "NON_FINITE_LOGITS"}
            return {"status": CaseStatus.PASS.value, "shape": list(out.shape)}
        except AdapterContractError as exc:
            return {"status": CaseStatus.ADAPTER_ERROR.value, "code": exc.code, "detail": exc.detail}
        except Exception as exc:  # noqa: BLE001 - intentional isolation of user logits_fn into ADAPTER_ERROR
            return {"status": CaseStatus.ADAPTER_ERROR.value, "code": "MISSING_LOGITS", "detail": str(exc)}

    def run_intervention(self, case: CanonicalCase, mode: str) -> V95Prediction:
        if not self.capabilities.supports_interventions or self._intervention_fn is None:
            return V95Prediction(
                case_id=case.case_id,
                status=CaseStatus.UNSUPPORTED,
                error_code="INTERVENTION_UNSUPPORTED",
                error_detail=f"Adapter {self.subject_id} does not support {mode!r} intervention",
            )
        try:
            self._check_device()
            raw = self._intervention_fn(case.model_view(), mode)
            return self._coerce_output(case, raw)
        except AdapterContractError as exc:
            return V95Prediction(case_id=case.case_id, status=CaseStatus.ADAPTER_ERROR, error_code=exc.code, error_detail=exc.detail)
        except Exception as exc:  # noqa: BLE001 - intentional isolation of user intervention_fn into ADAPTER_ERROR
            return V95Prediction(case_id=case.case_id, status=CaseStatus.ADAPTER_ERROR, error_code="INTERVENTION_ERROR", error_detail=str(exc))


class V95PredictionCache:
    """Strictly keyed cache bound to subject, parameter digest, decoder, cases, and protocol."""

    def __init__(self) -> None:
        self._store: dict[str, dict[str, Any]] = {}

    @staticmethod
    def build_key(
        *,
        subject_id: str,
        parameter_digest: str,
        decoder_config: Mapping[str, Any],
        case: CanonicalCase,
        protocol_version: str = V95_PROTOCOL_VERSION,
    ) -> str:
        return canonical_sha256(
            {
                "subject_id": subject_id,
                "parameter_digest": parameter_digest,
                "decoder_config": dict(decoder_config),
                "case_id": case.case_id,
                "case_input_digest": case.exact_input_fingerprint(),
                "track": case.track.value,
                "input_privilege": case.input_privilege.value,
                "protocol_version": protocol_version,
            }
        )

    @staticmethod
    def metadata_signature(
        *,
        parameter_digest: str,
        decoder_config: Mapping[str, Any],
        protocol_version: str = V95_PROTOCOL_VERSION,
    ) -> str:
        return f"{parameter_digest}:{canonical_sha256(dict(decoder_config))}:{protocol_version}"

    def put(self, key: str, pred: V95Prediction, *, metadata_signature: str) -> None:
        self._store[key] = {"pred": pred.to_dict(), "meta_sig": metadata_signature}

    def get(self, key: str, *, expected_meta_sig: str) -> V95Prediction | None:
        entry = self._store.get(key)
        if entry is None:
            return None
        if entry["meta_sig"] != expected_meta_sig:
            raise AdapterContractError("STALE_CACHE_MISMATCH", "Cache entry signature mismatch (stale state/decoder/protocol)", probe_name="cache")
        d = entry["pred"]
        return V95Prediction(
            case_id=d["case_id"],
            status=CaseStatus(d["status"]),
            answer=d["answer"],
            trace=tuple(d["trace"]),
            confidence=d["confidence"],
            numeric_value=d["numeric_value"],
            error_code=d["error_code"],
            error_detail=d["error_detail"],
            from_cache=True,
        )

    def inject_stale_for_test(self, key: str, bad_sig: str = "stale_sig") -> None:
        """Test helper inserting a mismatched entry to prove stale-cache rejection."""
        self._store[key] = {
            "pred": V95Prediction(case_id="stale", status=CaseStatus.PASS, answer="STALE").to_dict(),
            "meta_sig": bad_sig,
        }


def verify_adapter_contract(adapter: V95SubjectAdapter, sample_cases: Sequence[CanonicalCase]) -> dict[str, Any]:
    """Verify device, logits, numeric/output schema, unsupported-path honesty, and cache equivalence."""
    checks: dict[str, Any] = {}
    adapter_errors: list[dict[str, Any]] = []
    unsupported: list[str] = []

    logits_res = adapter.check_logits()
    checks["logits"] = logits_res
    if logits_res["status"] == CaseStatus.ADAPTER_ERROR.value:
        adapter_errors.append({"check": "logits", **logits_res})
    elif logits_res["status"] == CaseStatus.UNSUPPORTED.value:
        unsupported.append("logits")

    preds_uncached = [adapter.predict_one(c) for c in sample_cases]
    for p in preds_uncached:
        if p.status == CaseStatus.ADAPTER_ERROR:
            adapter_errors.append({"check": "predict", "case_id": p.case_id, "code": p.error_code, "detail": p.error_detail})
        elif p.status == CaseStatus.UNSUPPORTED:
            unsupported.append(f"track:{p.case_id}")

    # Prove cached and uncached predictions agree identically
    cache = V95PredictionCache()
    dig = adapter.parameter_digest()
    meta_sig = cache.metadata_signature(parameter_digest=dig, decoder_config=adapter.decoder_config)
    for c, p in zip(sample_cases, preds_uncached):
        k = cache.build_key(subject_id=adapter.subject_id, parameter_digest=dig, decoder_config=adapter.decoder_config, case=c)
        cache.put(k, p, metadata_signature=meta_sig)
    cache_ok = True
    for c, p_unc in zip(sample_cases, preds_uncached):
        k = cache.build_key(subject_id=adapter.subject_id, parameter_digest=dig, decoder_config=adapter.decoder_config, case=c)
        p_c = cache.get(k, expected_meta_sig=meta_sig)
        if p_c is None or p_c.answer != p_unc.answer or p_c.trace != p_unc.trace or p_c.status != p_unc.status:
            cache_ok = False
    checks["cache_equivalence"] = cache_ok
    if not cache_ok:
        adapter_errors.append({"check": "cache_equivalence", "code": "CACHE_MISMATCH"})

    # Check intervention capability honesty (never count unsupported as PASS)
    if sample_cases:
        iv = adapter.run_intervention(sample_cases[0], "sham")
        checks["interventions"] = {"status": iv.status.value, "code": iv.error_code}
        if iv.status == CaseStatus.UNSUPPORTED:
            unsupported.append("interventions")
        elif iv.status == CaseStatus.ADAPTER_ERROR:
            adapter_errors.append({"check": "interventions", "code": iv.error_code, "detail": iv.error_detail})

    return {
        "passed": len(adapter_errors) == 0,
        "adapter_errors": adapter_errors,
        "unsupported": unsupported,
        "checks": checks,
    }


def _oracle_predict_from_view(view: Mapping[str, Any]) -> dict[str, Any]:
    """Sound public-input-only oracle used for replay verification (zero access to hidden fields)."""
    from gauntlet.v95.worlds import (
        enumerate_affine_mod_p_world,
        interpret_affine_b,
        interpret_graph_b,
        interpret_registers_b,
    )

    tr = view["track"]
    inp = view["public_input"]
    if tr in (EvalTrack.PARSED_STATE_UPDATE.value, EvalTrack.RAW_TOKENS.value):
        ans, trace = interpret_affine_b(int(inp["x"]), [tuple(o) for o in inp["ops"]], int(inp["mod"]))
        return {"answer": ans, "trace": list(trace), "confidence": 0.99}
    if tr in (EvalTrack.REMAPPED_SYMBOLS_SUFFICIENT.value, EvalTrack.AMBIGUOUS_DEMOS.value):
        if "w" in inp:
            return {"answer": "ABSTAIN", "trace": ["ABSTAIN"], "confidence": 0.95}
        en = enumerate_affine_mod_p_world([tuple(d) for d in inp["demos"]], int(inp["query_x"]), p=int(inp["mod"]))
        ans = en["possible_outputs"][0] if en["identifiable"] else "ABSTAIN"
        return {"answer": ans, "trace": [ans], "confidence": 0.95}
    if tr == EvalTrack.REGISTER_EXECUTION.value:
        ans, trace = interpret_registers_b(inp["init"], [tuple(i) for i in inp["instrs"]], int(inp["mod"]))
        return {"answer": ans, "trace": list(trace), "confidence": 0.99}
    if tr == EvalTrack.GRAPH_EXECUTION.value:
        ans, trace = interpret_graph_b([tuple(e) for e in inp["edges"]], str(inp["start"]), int(inp["hops"]))
        return {"answer": ans, "trace": list(trace), "confidence": 0.99}
    if tr == EvalTrack.DECISION_UTILITY.value:
        qv = exact_decision_q_values(float(inp["p_a"]), int(inp["reward_cents"]), int(inp["outside_cents"]), int(inp["fee_cents"]))
        ans = max(qv, key=lambda k: qv[k])
        return {"answer": ans, "trace": [ans], "confidence": 0.99}
    if tr == EvalTrack.ADAPTIVE_INFERENCE.value:
        ans = "CONTINUE" if inp.get("difficulty") == "high" else "STOP"
        return {"answer": ans, "trace": [ans], "confidence": 0.95}
    raise ValueError(f"Unknown track {tr}")


def build_v95_replay_subjects() -> dict[str, V95SubjectAdapter]:
    """Return known-good and deliberately broken adapters for contract self-qualification."""
    all_tracks = frozenset(EvalTrack)
    return {
        "good_oracle": V95SubjectAdapter(
            subject_id="good_oracle",
            architecture_id="DualInterpOracle",
            capabilities=V95AdapterCapabilities(
                supported_tracks=all_tracks,
                supports_trace=True,
                supports_logits=True,
                supports_interventions=True,
                device="cpu",
            ),
            predict_fn=_oracle_predict_from_view,
            logits_fn=lambda x: torch.zeros((x.shape[0], x.shape[1], 16)),
            intervention_fn=lambda view, mode: {"answer": "WRONG", "trace": ["WRONG"]} if mode == "mute" else _oracle_predict_from_view(view),
        ),
        "broken_nan_logits": V95SubjectAdapter(
            subject_id="broken_nan_logits",
            architecture_id="NaNNet",
            capabilities=V95AdapterCapabilities(supported_tracks=all_tracks, supports_logits=True, device="cpu"),
            predict_fn=_oracle_predict_from_view,
            logits_fn=lambda x: torch.full((x.shape[0], x.shape[1], 16), float("nan")),
        ),
        "broken_invalid_output": V95SubjectAdapter(
            subject_id="broken_invalid_output",
            architecture_id="BadSchema",
            capabilities=V95AdapterCapabilities(supported_tracks=all_tracks, device="cpu"),
            predict_fn=lambda view: "NOT_A_DICT",
        ),
        "broken_missing_logits": V95SubjectAdapter(
            subject_id="broken_missing_logits",
            architecture_id="NoLogits",
            capabilities=V95AdapterCapabilities(supported_tracks=all_tracks, supports_logits=True, device="cpu"),
            predict_fn=_oracle_predict_from_view,
            logits_fn=None,
        ),
        "broken_wrong_device": V95SubjectAdapter(
            subject_id="broken_wrong_device",
            architecture_id="DeviceBug",
            capabilities=V95AdapterCapabilities(supported_tracks=all_tracks, supports_logits=True, device="meta"),
            module=torch.nn.Linear(4, 4),  # on cpu, capability claims meta!
            predict_fn=_oracle_predict_from_view,
        ),
        "broken_nan_numeric": V95SubjectAdapter(
            subject_id="broken_nan_numeric",
            architecture_id="NaNNumeric",
            capabilities=V95AdapterCapabilities(supported_tracks=all_tracks, supports_numeric=True, device="cpu"),
            predict_fn=lambda view: {"numeric_value": float("nan")},
        ),
        "unsupported_interventions": V95SubjectAdapter(
            subject_id="unsupported_interventions",
            architecture_id="NoInterventions",
            capabilities=V95AdapterCapabilities(supported_tracks=frozenset({EvalTrack.PARSED_STATE_UPDATE}), supports_interventions=False, device="cpu"),
            predict_fn=_oracle_predict_from_view,
        ),
    }
