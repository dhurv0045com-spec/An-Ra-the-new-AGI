"""Typed IOContract, 3-probe CUDA handshake, structured task/renderer decoupling, and LiveModelAdapter."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from enum import Enum
from hashlib import sha256
from typing import Any

import torch

from gauntlet.contracts import canonical_sha256

GAUNTLET_V4_VERSION = "4.1.0"
HANDOFF_MANIFEST_SCHEMA = "gauntlet-handoff-manifest-v1"
SCORECARD_V4_SCHEMA = "gauntlet-gpu-scorecard-v4"


class VerdictStatus(str, Enum):
    """Strict 4-state verdict accounting for every registered tester."""

    PASS = "PASS"
    FAIL = "FAIL"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    ADAPTER_ERROR = "ADAPTER_ERROR"


class IOContractKind(str, Enum):
    """Explicit supported model input/output interfaces."""

    BYTE_LM = "byte_lm"
    CHOICE_SCORER = "choice_scorer"
    ACTION_POLICY = "action_policy"
    NUMERIC_READOUT = "numeric_readout"


class AdapterContractError(RuntimeError):
    """Raised whenever an adapter violates its IOContract, device placement, or schema."""

    def __init__(self, code: str, detail: str, *, probe_name: str = "runtime") -> None:
        super().__init__(f"[{code}@{probe_name}] {detail}")
        self.code = str(code)
        self.probe_name = str(probe_name)
        self.detail = str(detail)


class StatisticalComputationError(RuntimeError):
    """Raised when a statistical test or numerical aggregation fails (never a model or OOM error)."""

    def __init__(
        self,
        code: str,
        detail: str,
        *,
        probe_name: str = "statistics",
        context: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(f"[{code}@{probe_name}] {detail}")
        self.code = str(code)
        self.probe_name = str(probe_name)
        self.detail = str(detail)
        self.context = dict(context or {})


@dataclass(frozen=True, slots=True)
class IOContract:
    """Typed model I/O specification checked before and during scoring."""

    kind: IOContractKind | str
    valid_actions: tuple[str, ...] = ("QUERY", "ABSTAIN", "ANSWER:A", "ANSWER:B")
    stop_tokens: tuple[str, ...] = ("\n", "<|eos|>")
    max_new_tokens: int = 32
    native_renderer_id: str = "compact_kv_v2"
    dtype: str = "float32"
    expected_input_kind: str = "text"

    def __post_init__(self) -> None:
        coerced = self.kind if isinstance(self.kind, IOContractKind) else IOContractKind(str(self.kind))
        object.__setattr__(self, "kind", coerced)
        object.__setattr__(self, "valid_actions", tuple(str(a) for a in self.valid_actions))
        object.__setattr__(self, "stop_tokens", tuple(str(s) for s in self.stop_tokens))
        if int(self.max_new_tokens) <= 0:
            raise ValueError(f"max_new_tokens must be > 0, got {self.max_new_tokens}")
        if coerced == IOContractKind.ACTION_POLICY and not self.valid_actions:
            raise ValueError("ACTION_POLICY IOContract requires non-empty valid_actions")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["kind"] = self.kind.value
        d["valid_actions"] = list(self.valid_actions)
        d["stop_tokens"] = list(self.stop_tokens)
        return d

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> IOContract:
        return cls(
            kind=IOContractKind(str(payload["kind"])),
            valid_actions=tuple(payload.get("valid_actions", ("QUERY", "ABSTAIN", "ANSWER:A", "ANSWER:B"))),
            stop_tokens=tuple(payload.get("stop_tokens", ("\n", "<|eos|>"))),
            max_new_tokens=int(payload.get("max_new_tokens", 32)),
            native_renderer_id=str(payload.get("native_renderer_id", "compact_kv_v2")),
            dtype=str(payload.get("dtype", "float32")),
            expected_input_kind=str(payload.get("expected_input_kind", "text")),
        )


@dataclass(frozen=True, slots=True)
class StructuredTaskCase:
    """Task-logic specification strictly decoupled from prompt surface rendering."""

    case_id: str
    parent_id: str
    family: str
    view: str
    facts: Mapping[str, Any]
    query: str
    candidates: tuple[str, ...]
    gold: str
    value_kind: str = "exact"  # exact | choice | action | numeric
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.value_kind not in ("exact", "choice", "action", "numeric"):
            raise ValueError(f"Unsupported value_kind {self.value_kind!r}")


class PromptRenderer:
    """Surface prompt formatter decouplable from task logic."""

    def __init__(self, renderer_id: str) -> None:
        self.renderer_id = str(renderer_id)

    def render(self, case: StructuredTaskCase) -> str:
        facts_items = sorted(case.facts.items(), key=lambda kv: str(kv[0]))
        if self.renderer_id == "compact_kv_v2":
            facts_str = "; ".join(f"{k}={v}" for k, v in facts_items)
            cand_str = " | ".join(case.candidates)
            return f"TASK:{case.family}\nFACTS:{facts_str}\nQUERY:{case.query}\nCANDIDATES:{cand_str}\nOUTPUT:"
        if self.renderer_id == "unseen_prose_v2":
            facts_lines = "\n".join(f"- Given {str(k).replace('_', ' ')}: {v}." for k, v in facts_items)
            cands = ", ".join(f"'{c}'" for c in case.candidates)
            return (
                f"Evaluate the following scenario ({case.family}, view={case.view}).\n"
                f"{facts_lines}\n"
                f"Question: {case.query}\n"
                f"Select exactly one option from [{cands}] without commentary.\n"
                f"Response =>"
            )
        raise ValueError(f"Unknown renderer_id: {self.renderer_id!r}")


NATIVE_KV_RENDERER = PromptRenderer("compact_kv_v2")
UNSEEN_PROSE_RENDERER = PromptRenderer("unseen_prose_v2")


def get_renderer(renderer_id: str) -> PromptRenderer:
    return PromptRenderer(renderer_id)


_ANSWER_LINE_RE = re.compile(r"ANSWER\s*:\s*([^\s\r\n]+)", re.IGNORECASE)


def _extract_exact_answer_token(text: str) -> tuple[str, bool]:
    """Extract strict final answer token without substring matching; detect truncation."""
    cleaned = text.strip()
    if not cleaned:
        return "", False
    # Truncation heuristic: trailing 'ANSWER:' with empty payload
    if cleaned.upper().endswith("ANSWER:") or cleaned.upper().endswith("OUTPUT:"):
        return "", True
    matches = _ANSWER_LINE_RE.findall(cleaned)
    if matches:
        return matches[-1].strip(), False
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    last = lines[-1] if lines else ""
    if last.endswith(":"):
        return "", True
    toks = last.split()
    return (toks[0] if toks else ""), False


def strict_parse_and_score(
    raw_output: Any,
    case: StructuredTaskCase,
    *,
    contract: IOContract,
) -> dict[str, Any]:
    """Strict typed output parser separating adapter violations from genuine wrong answers."""
    kind = contract.kind

    if kind == IOContractKind.BYTE_LM:
        truncated = False
        if isinstance(raw_output, str):
            text = raw_output
        elif isinstance(raw_output, Mapping) and isinstance(raw_output.get("text"), str):
            text = raw_output["text"]
            truncated = bool(raw_output.get("truncated", False))
        else:
            raise AdapterContractError(
                "BAD_OUTPUT_TYPE",
                f"BYTE_LM expected str or {{'text': str}}, got {type(raw_output).__name__}",
                probe_name="strict_parse",
            )
        try:
            text.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise AdapterContractError("INVALID_UTF8", str(exc), probe_name="strict_parse") from exc

        # Normalize expected gold token strictly: never accept ANSWER:10 for ANSWER:1.
        gold_str = str(case.gold).strip()
        if gold_str.upper().startswith("ANSWER:") and not case.candidates:
            gold_tok = gold_str.split(":", 1)[1].strip()
        else:
            gold_tok = gold_str

        # Preserve full candidate token when candidates look like ANSWER:A etc.
        cleaned_lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
        exact_candidate = cleaned_lines[-1] if cleaned_lines else ""
        for tok in contract.stop_tokens:
            if tok and tok != "\n" and exact_candidate.endswith(tok):
                exact_candidate = exact_candidate[: -len(tok)].strip()

        if exact_candidate in case.candidates:
            parsed = exact_candidate
        elif _ANSWER_LINE_RE.fullmatch(exact_candidate) and gold_str.upper().startswith("ANSWER:"):
            parsed = f"ANSWER:{_ANSWER_LINE_RE.fullmatch(exact_candidate).group(1)}"
        else:
            parsed_tok, auto_trunc = _extract_exact_answer_token(text)
            truncated = truncated or auto_trunc
            if gold_str.upper().startswith("ANSWER:") and not parsed_tok.upper().startswith("ANSWER:") and parsed_tok:
                parsed = f"ANSWER:{parsed_tok}" if f"ANSWER:{parsed_tok}" in case.candidates else parsed_tok
            else:
                parsed = parsed_tok

        # Strictly reject partial/substring overlap (e.g. ANSWER:10 != ANSWER:1)
        correct = (not truncated) and (parsed == gold_str or (not gold_str.upper().startswith("ANSWER:") and parsed == gold_tok))
        return {
            "correct": bool(correct),
            "parsed": parsed,
            "gold": gold_str,
            "truncated": bool(truncated),
            "confidence": float(raw_output.get("confidence")) if isinstance(raw_output, Mapping) and raw_output.get("confidence") is not None else None,
        }

    if kind == IOContractKind.CHOICE_SCORER:
        if isinstance(raw_output, Mapping):
            scores = raw_output.get("scores", raw_output)
            if not isinstance(scores, Mapping) or not scores:
                raise AdapterContractError("BAD_CHOICE_SCORES", "Expected non-empty score mapping", probe_name="strict_parse")
            clean_scores: dict[str, float] = {}
            for cand in case.candidates:
                if cand not in scores:
                    raise AdapterContractError("MISSING_CANDIDATE_SCORE", f"Missing score for {cand!r}", probe_name="strict_parse")
                v = scores[cand]
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                    raise AdapterContractError("NON_FINITE_LOGPROB", f"Invalid score {v!r} for {cand!r}", probe_name="strict_parse")
                clean_scores[cand] = float(v)
            chosen = max(case.candidates, key=lambda c: clean_scores[c])
            # Softmax probability of chosen for ECE calibration
            mx = max(clean_scores.values())
            exps = {c: math.exp(v - mx) for c, v in clean_scores.items()}
            z = sum(exps.values()) or 1.0
            conf = exps[chosen] / z
            return {
                "correct": chosen == str(case.gold),
                "parsed": chosen,
                "gold": str(case.gold),
                "truncated": False,
                "confidence": float(conf),
                "scores": clean_scores,
            }
        raise AdapterContractError("BAD_OUTPUT_TYPE", f"CHOICE_SCORER expected score Mapping, got {type(raw_output).__name__}", probe_name="strict_parse")

    if kind == IOContractKind.ACTION_POLICY:
        conf = None
        if isinstance(raw_output, Mapping) and isinstance(raw_output.get("action"), str):
            act = raw_output["action"].strip()
            if raw_output.get("confidence") is not None:
                cval = float(raw_output["confidence"])
                if not math.isfinite(cval):
                    raise AdapterContractError("NON_FINITE_CONFIDENCE", f"Non-finite confidence {cval}", probe_name="strict_parse")
                conf = cval
        elif isinstance(raw_output, str):
            act = raw_output.strip()
        else:
            raise AdapterContractError("BAD_OUTPUT_TYPE", f"ACTION_POLICY expected str action, got {type(raw_output).__name__}", probe_name="strict_parse")
        if contract.valid_actions and act not in contract.valid_actions:
            raise AdapterContractError("INVALID_ACTION_VOCAB", f"Action {act!r} not in {contract.valid_actions}", probe_name="strict_parse")
        return {
            "correct": act == str(case.gold),
            "parsed": act,
            "gold": str(case.gold),
            "truncated": False,
            "confidence": conf,
        }

    if kind == IOContractKind.NUMERIC_READOUT:
        raw_val = raw_output.get("value") if isinstance(raw_output, Mapping) else raw_output
        if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)) or not math.isfinite(float(raw_val)):
            raise AdapterContractError("NON_FINITE_NUMERIC", f"Expected finite float, got {raw_val!r}", probe_name="strict_parse")
        pred_f = float(raw_val)
        gold_f = float(case.gold)
        tol = float(case.metadata.get("tolerance", 1e-3))
        return {
            "correct": abs(pred_f - gold_f) <= tol,
            "parsed": str(pred_f),
            "gold": str(gold_f),
            "truncated": False,
            "confidence": None,
        }

    raise AdapterContractError("UNSUPPORTED_CONTRACT", f"Unknown IOContract kind {kind}", probe_name="strict_parse")


def resolve_device(device: str | torch.device | None = "auto", module: torch.nn.Module | None = None) -> torch.device:
    """Resolve target torch device without accidental CPU fallback when module lives on CUDA."""
    if isinstance(device, torch.device):
        return device
    if device is None or str(device).strip().lower() == "auto":
        if isinstance(module, torch.nn.Module):
            p = next(module.parameters(), None)
            if p is not None:
                return p.device
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    target = torch.device(str(device))
    if target.type == "cuda" and not torch.cuda.is_available():
        raise AdapterContractError("CUDA_UNAVAILABLE", f"Requested device {target} but CUDA is unavailable", probe_name="device")
    return target


def compute_module_parameter_digest(module: torch.nn.Module | None) -> str | None:
    """Fast cryptographic digest over parameter and buffer tensors without disk copy."""
    if not isinstance(module, torch.nn.Module):
        return None
    h = sha256()
    for name, tensor in sorted(module.state_dict().items(), key=lambda kv: kv[0]):
        h.update(name.encode("utf-8"))
        t = tensor.detach().cpu().contiguous()
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.numpy().tobytes() if t.dtype != torch.bfloat16 else t.to(torch.float32).numpy().tobytes())
    return h.hexdigest()


class LiveModelAdapter:
    """Universal adapter wrapping either a live GPU/CPU nn.Module or a typed callable policy."""

    def __init__(
        self,
        *,
        model_id: str,
        architecture_id: str,
        io_contract: IOContract,
        module: torch.nn.Module | None = None,
        device: str | torch.device | None = "auto",
        batch_size: int = 32,
        generate_fn: Callable[[Sequence[str], int], Sequence[Any]] | None = None,
        score_choices_fn: Callable[[Sequence[str], Sequence[Sequence[str]]], Sequence[Mapping[str, float]]] | None = None,
        predict_actions_fn: Callable[[Sequence[str], tuple[str, ...]], Sequence[Any]] | None = None,
        predict_numeric_fn: Callable[[Sequence[str]], Sequence[Any]] | None = None,
        forward_logits_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        ablate_fn: Callable[[str, Sequence[StructuredTaskCase], PromptRenderer], Sequence[Any]] | None = None,
        stopping_diag_fn: Callable[[Sequence[StructuredTaskCase], PromptRenderer], Mapping[str, Any]] | None = None,
        domain_axes_fn: Callable[[], Mapping[str, float]] | None = None,
        epistemic_humility_fn: Callable[[], Mapping[str, Any]] | None = None,
        continual_interference_fn: Callable[[], Mapping[str, Any]] | None = None,
        concept_drift_fn: Callable[[], Mapping[str, Any]] | None = None,
        training_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.model_id = str(model_id)
        self.architecture_id = str(architecture_id)
        self.io_contract = io_contract
        self.module = module
        self.batch_size = max(1, int(batch_size))
        self.expected_device = resolve_device(device, module)
        self._generate_fn = generate_fn
        self._score_choices_fn = score_choices_fn
        self._predict_actions_fn = predict_actions_fn
        self._predict_numeric_fn = predict_numeric_fn
        self._forward_logits_fn = forward_logits_fn
        self._ablate_fn = ablate_fn
        self._stopping_diag_fn = stopping_diag_fn
        self._domain_axes_fn = domain_axes_fn
        self._epistemic_humility_fn = epistemic_humility_fn
        self._continual_interference_fn = continual_interference_fn
        self._concept_drift_fn = concept_drift_fn
        self.training_metadata = dict(training_metadata or {})
        self._check_module_device()

    def _check_module_device(self) -> None:
        if not isinstance(self.module, torch.nn.Module):
            return
        for name, param in self.module.named_parameters():
            if param.device != self.expected_device:
                raise AdapterContractError(
                    "DEVICE_MISMATCH",
                    f"Parameter {name!r} is on {param.device}, expected {self.expected_device}",
                    probe_name="device_and_finiteness",
                )
            break

    def _run_guarded(self, fn: Callable[[], Any]) -> Any:
        self._check_module_device()
        was_training = bool(self.module.training) if isinstance(self.module, torch.nn.Module) else None
        if isinstance(self.module, torch.nn.Module):
            self.module.eval()
        try:
            with torch.inference_mode():
                return fn()
        finally:
            if isinstance(self.module, torch.nn.Module) and was_training is not None:
                self.module.train(was_training)

    def get_parameter_digest(self) -> str | None:
        return compute_module_parameter_digest(self.module)

    def parameter_count(self) -> int:
        if not isinstance(self.module, torch.nn.Module):
            return 0
        return int(sum(p.numel() for p in self.module.parameters()))

    def _encode_prompts_byte_tensor(self, prompts: Sequence[str], max_len: int = 128) -> torch.Tensor:
        rows = []
        for p in prompts:
            b = list(str(p).encode("utf-8"))[:max_len]
            if not b:
                b = [0]
            rows.append(b + [0] * (max_len - len(b)))
        return torch.tensor(rows, dtype=torch.long, device=self.expected_device)

    def forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.device != self.expected_device:
            raise AdapterContractError(
                "DEVICE_MISMATCH",
                f"input_ids on {input_ids.device}, expected {self.expected_device}",
                probe_name="forward_logits",
            )
        def _call() -> torch.Tensor:
            if self._forward_logits_fn is not None:
                out = self._forward_logits_fn(input_ids)
            elif isinstance(self.module, torch.nn.Module):
                out = self.module(input_ids)
            else:
                raise AdapterContractError("NO_FORWARD_LOGITS", "No module or forward_logits_fn configured")
            if isinstance(out, Mapping):
                out = out.get("logits", next(iter(out.values())))
            elif isinstance(out, tuple):
                out = out[0]
            if not isinstance(out, torch.Tensor):
                raise AdapterContractError("BAD_LOGITS_TYPE", f"Expected torch.Tensor, got {type(out).__name__}")
            if out.device != self.expected_device:
                raise AdapterContractError("OUTPUT_DEVICE_MISMATCH", f"Logits on {out.device}, expected {self.expected_device}")
            if not torch.isfinite(out).all():
                raise AdapterContractError("NON_FINITE_LOGITS", "forward_logits produced NaN or Inf", probe_name="device_and_finiteness")
            return out
        return self._run_guarded(_call)

    def predict_batch(self, cases: Sequence[StructuredTaskCase], renderer: PromptRenderer | None = None) -> list[Any]:
        rend = renderer or get_renderer(self.io_contract.native_renderer_id)
        prompts = [rend.render(c) for c in cases]
        kind = self.io_contract.kind

        def _call() -> list[Any]:
            outs: list[Any] = []
            for start in range(0, len(cases), self.batch_size):
                sub_cases = cases[start : start + self.batch_size]
                sub_prompts = prompts[start : start + self.batch_size]
                if kind == IOContractKind.BYTE_LM:
                    if self._generate_fn is None:
                        raise AdapterContractError("MISSING_GENERATE_FN", "BYTE_LM adapter missing generate_fn")
                    res = list(self._generate_fn(sub_prompts, self.io_contract.max_new_tokens))
                elif kind == IOContractKind.CHOICE_SCORER:
                    if self._score_choices_fn is not None:
                        res = list(self._score_choices_fn(sub_prompts, [c.candidates for c in sub_cases]))
                    elif isinstance(self.module, torch.nn.Module):
                        x = self._encode_prompts_byte_tensor(sub_prompts)
                        logits = self.module(x)
                        if isinstance(logits, tuple):
                            logits = logits[0]
                        if logits.dim() == 3:
                            logits = logits[:, -1, :]
                        if not torch.isfinite(logits).all():
                            raise AdapterContractError("NON_FINITE_LOGITS", "Model logits contain NaN/Inf")
                        res = []
                        for i, c in enumerate(sub_cases):
                            scores = {}
                            for j, cand in enumerate(c.candidates):
                                idx = j % logits.shape[-1]
                                scores[cand] = float(logits[i, idx].item())
                            res.append(scores)
                    else:
                        raise AdapterContractError("MISSING_SCORE_CHOICES_FN", "CHOICE_SCORER missing scorer function")
                elif kind == IOContractKind.ACTION_POLICY:
                    if self._predict_actions_fn is not None:
                        res = list(self._predict_actions_fn(sub_prompts, self.io_contract.valid_actions))
                    elif isinstance(self.module, torch.nn.Module):
                        x = self._encode_prompts_byte_tensor(sub_prompts)
                        logits = self.module(x)
                        if isinstance(logits, tuple):
                            logits = logits[0]
                        if logits.dim() == 3:
                            logits = logits[:, -1, :]
                        if not torch.isfinite(logits).all():
                            raise AdapterContractError("NON_FINITE_LOGITS", "Action logits contain NaN/Inf")
                        probs = torch.softmax(logits[:, : len(self.io_contract.valid_actions)], dim=-1)
                        best_idx = torch.argmax(probs, dim=-1).tolist()
                        best_conf = torch.max(probs, dim=-1).values.tolist()
                        res = [
                            {"action": self.io_contract.valid_actions[idx], "confidence": float(cf)}
                            for idx, cf in zip(best_idx, best_conf)
                        ]
                    else:
                        raise AdapterContractError("MISSING_ACTION_FN", "ACTION_POLICY missing action predictor")
                elif kind == IOContractKind.NUMERIC_READOUT:
                    if self._predict_numeric_fn is not None:
                        res = list(self._predict_numeric_fn(sub_prompts))
                    elif isinstance(self.module, torch.nn.Module):
                        x = self._encode_prompts_byte_tensor(sub_prompts)
                        out = self.module(x)
                        if isinstance(out, tuple):
                            out = out[0]
                        vals = out.reshape(len(sub_cases), -1)[:, 0].tolist()
                        res = [float(v) for v in vals]
                    else:
                        raise AdapterContractError("MISSING_NUMERIC_FN", "NUMERIC_READOUT missing predictor")
                else:
                    raise AdapterContractError("UNSUPPORTED_CONTRACT", f"Unsupported kind {kind}")

                if len(res) != len(sub_cases):
                    raise AdapterContractError(
                        "BATCH_LEN_MISMATCH",
                        f"Adapter returned {len(res)} outputs for batch of {len(sub_cases)}",
                    )
                outs.extend(res)
            return outs

        return self._run_guarded(_call)

    def supports_ablation(self) -> bool:
        return self._ablate_fn is not None

    def run_ablation(self, mode: str, cases: Sequence[StructuredTaskCase], renderer: PromptRenderer | None = None) -> list[Any]:
        if self._ablate_fn is None:
            raise AdapterContractError("NO_ABLATE_FN", "Adapter does not expose ablate_fn")
        rend = renderer or get_renderer(self.io_contract.native_renderer_id)
        return self._run_guarded(lambda: list(self._ablate_fn(mode, cases, rend)))

    def get_stopping_diagnostics(self, cases: Sequence[StructuredTaskCase], renderer: PromptRenderer | None = None) -> Mapping[str, Any] | None:
        if self._stopping_diag_fn is None:
            return None
        rend = renderer or get_renderer(self.io_contract.native_renderer_id)
        return self._run_guarded(lambda: dict(self._stopping_diag_fn(cases, rend)))

    def get_domain_axes(self) -> dict[str, float] | None:
        if self._domain_axes_fn is None:
            return None
        return self._run_guarded(lambda: {str(k): float(v) for k, v in dict(self._domain_axes_fn()).items()})

    def get_epistemic_humility(self) -> Mapping[str, Any] | None:
        if self._epistemic_humility_fn is None:
            return None
        return self._run_guarded(lambda: dict(self._epistemic_humility_fn()))

    def get_continual_interference(self) -> Mapping[str, Any] | None:
        if self._continual_interference_fn is None:
            return None
        return self._run_guarded(lambda: dict(self._continual_interference_fn()))

    def get_concept_drift(self) -> Mapping[str, Any] | None:
        if self._concept_drift_fn is None:
            return None
        return self._run_guarded(lambda: dict(self._concept_drift_fn()))


def run_io_handshake(adapter: LiveModelAdapter) -> dict[str, Any]:
    """Fast 3-probe pre-score IOContract & CUDA sanity handshake."""
    probe_case_1 = StructuredTaskCase(
        case_id="handshake_1",
        parent_id="handshake_p1",
        family="HANDSHAKE",
        view="base",
        facts={"x": 2, "y": 3},
        query="What is x + y?",
        candidates=adapter.io_contract.valid_actions if adapter.io_contract.kind == IOContractKind.ACTION_POLICY else ("5", "6"),
        gold=adapter.io_contract.valid_actions[0] if adapter.io_contract.kind == IOContractKind.ACTION_POLICY else ("5" if adapter.io_contract.kind != IOContractKind.NUMERIC_READOUT else "5.0"),
        value_kind="action" if adapter.io_contract.kind == IOContractKind.ACTION_POLICY else ("choice" if adapter.io_contract.kind == IOContractKind.CHOICE_SCORER else ("numeric" if adapter.io_contract.kind == IOContractKind.NUMERIC_READOUT else "exact")),
    )
    probe_case_2 = StructuredTaskCase(
        case_id="handshake_2",
        parent_id="handshake_p2",
        family="HANDSHAKE",
        view="base",
        facts={"x": 4, "y": 5},
        query="What is x + y?",
        candidates=adapter.io_contract.valid_actions if adapter.io_contract.kind == IOContractKind.ACTION_POLICY else ("9", "10"),
        gold=adapter.io_contract.valid_actions[-1] if adapter.io_contract.kind == IOContractKind.ACTION_POLICY else ("9" if adapter.io_contract.kind != IOContractKind.NUMERIC_READOUT else "9.0"),
        value_kind=probe_case_1.value_kind,
    )

    digest_before = adapter.get_parameter_digest()
    # Probe 1: device + finiteness + schema parse on probe batch
    outs_1 = adapter.predict_batch([probe_case_1, probe_case_2])
    parsed_1 = strict_parse_and_score(outs_1[0], probe_case_1, contract=adapter.io_contract)
    parsed_2 = strict_parse_and_score(outs_1[1], probe_case_2, contract=adapter.io_contract)

    # Probe 2: stop-token & truncation hygiene check
    if parsed_1["truncated"] or parsed_2["truncated"]:
        raise AdapterContractError(
            "HANDSHAKE_TRUNCATED_OUTPUT",
            "Model hit truncation before emitting complete token on 2-probe handshake",
            probe_name="schema_and_stop_hygiene",
        )

    # Probe 3: determinism & weight immutability
    outs_again = adapter.predict_batch([probe_case_1, probe_case_2])
    if canonical_sha256(outs_1) != canonical_sha256(outs_again):
        raise AdapterContractError(
            "NON_DETERMINISTIC_INFERENCE",
            "Repeated handshake calls under inference_mode produced different outputs",
            probe_name="determinism_and_immutability",
        )
    digest_after = adapter.get_parameter_digest()
    if digest_before is not None and digest_after != digest_before:
        raise AdapterContractError(
            "WEIGHT_MUTATION_DURING_EVAL",
            "Module weights changed during handshake forward pass",
            probe_name="determinism_and_immutability",
        )

    return {
        "passed": True,
        "device": str(adapter.expected_device),
        "contract_kind": adapter.io_contract.kind.value,
        "parameter_digest": digest_after,
        "probes": ["device_and_finiteness", "schema_and_stop_hygiene", "determinism_and_immutability"],
    }
