"""Kaggle TPU v5e-8 execution, static XLA shape bucketing, BF16 gate, TpuStepEngine, 8-way/SPMD & GAUNTLET bridge."""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from hashlib import sha256
import importlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import random
import threading
import time
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn as nn

from .archives import win_long_path
from .execution import sanitize_for_json, write_json_safe
from .instrument import _preserve_model_and_rng_state
from .resources import measure_free_disk_bytes, plan_notebook_sessions

TPU_RUNTIME_SCHEMA = "anra-planthir-tpu-runtime-v1"
TPU_HYGIENE_SCHEMA = "anra-planthir-tpu-xla-hygiene-v1"
TPU_BF16_GATE_SCHEMA = "anra-planthir-tpu-bf16-gate-v1"
TPU_SWEEP_RECEIPT_SCHEMA = "anra-planthir-tpu-sweep-receipt-v1"
TPU_SESSION_PLAN_SCHEMA = "anra-planthir-tpu-v5e8-session-plan-v1"
TPU_HBM_BUDGET_SCHEMA = "anra-planthir-tpu-hbm-budget-v1"
TPU_PREFLIGHT_SCHEMA = "anra-planthir-tpu-preflight-v1"
TPU_U0000_GATE_SCHEMA = "anra-planthir-tpu-u0000-gate-v1"
TPU_HONESTY_LIVE = "TPU_LIVE"
TPU_HONESTY_UNMEASURED = "TPU_RUNTIME_UNMEASURED_ON_NON_TPU_HOST"


class TpuExecutionMode(str, Enum):
    """Supported Kaggle TPU v5e-8 execution topologies."""

    SWEEP_8WAY = "sweep_8way"
    SPMD_8CHIP = "spmd_8chip"


@dataclass(frozen=True, slots=True)
class TpuHardwareSpec:
    """Hardware envelope and Kaggle quota limits for TPU v5e-8."""

    accelerator: str = "tpu_v5e_8"
    num_chips: int = 8
    hbm_gb_per_chip: float = 16.0
    total_hbm_gb: float = 128.0
    mxu_alignment: int = 128
    native_dtype: str = "bfloat16"
    kaggle_session_minutes: int = 540
    recommended_reserve_minutes: int = 45
    max_working_disk_gb: float = 19.5

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


TPU_V5E_8_SPEC = TpuHardwareSpec()


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _import_xla_modules() -> tuple[Any | None, Any | None]:
    """Safely inspect optional torch_xla modules without raising on CPU/CUDA hosts."""

    if importlib.util.find_spec("torch_xla") is None:
        return None, None
    try:
        import torch_xla  # type: ignore[import-not-found]
        import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]

        return torch_xla, xm
    except Exception:
        return None, None


def detect_tpu_runtime() -> dict[str, Any]:
    """Inspect live XLA/TPU runtime availability (PJRT 2.3+ & legacy xm) without fabricating metrics."""

    torch_xla, xm = _import_xla_modules()
    pjrt = os.environ.get("PJRT_DEVICE")
    tpu_name = os.environ.get("TPU_NAME")
    cache_path = os.environ.get("XLA_PERSISTENT_CACHE_PATH")
    tx_version = getattr(torch_xla, "__version__", None) if torch_xla is not None else None
    tpu_available = False
    world_size = 0
    detected_dev = None

    if xm is not None or torch_xla is not None:
        try:
            if torch_xla is not None and hasattr(torch_xla, "device"):
                detected_dev = str(torch_xla.device())
            elif xm is not None and hasattr(xm, "xla_device"):
                detected_dev = str(xm.xla_device())
            if detected_dev and "xla" in detected_dev.lower() and (str(pjrt or "").upper() == "TPU" or bool(tpu_name)):
                tpu_available = True
            if torch_xla is not None and hasattr(torch_xla, "runtime") and hasattr(torch_xla.runtime, "world_size"):
                world_size = int(torch_xla.runtime.world_size())
            elif xm is not None and hasattr(xm, "xrt_world_size"):
                world_size = int(xm.xrt_world_size())
            if xm is not None and hasattr(xm, "get_xla_supported_devices"):
                devs = list(xm.get_xla_supported_devices("TPU") or [])
                if devs and world_size <= 0:
                    world_size = len(devs)
        except Exception:
            tpu_available = False

    return {
        "schema": TPU_RUNTIME_SCHEMA,
        "tpu_available": tpu_available,
        "accelerator": TPU_V5E_8_SPEC.accelerator if tpu_available else None,
        "num_chips": world_size if tpu_available and world_size > 0 else (TPU_V5E_8_SPEC.num_chips if tpu_available else 0),
        "torch_xla_version": str(tx_version) if tx_version is not None else None,
        "pjrt_device": pjrt,
        "tpu_name": tpu_name,
        "detected_device": detected_dev,
        "bf16_supported": True,
        "cache_path": cache_path,
        "honesty_tag": TPU_HONESTY_LIVE if tpu_available else TPU_HONESTY_UNMEASURED,
        "target_hardware_spec": TPU_V5E_8_SPEC.to_dict(),
    }


def build_tpu_env(
    *,
    cache_dir: str | Path = "/tmp/xla_cache",
    debug_compile: bool = False,
    deterministic: bool = True,
) -> dict[str, str]:
    """Build Kaggle TPU v5e-8 env vars storing XLA cache in /tmp so /kaggle/working disk stays free."""

    env: dict[str, str] = {
        "PJRT_DEVICE": "TPU",
        "XLA_PERSISTENT_CACHE_PATH": str(cache_dir),
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    if deterministic:
        env["PYTHONHASHSEED"] = "0"
    if debug_compile:
        env["PT_XLA_DEBUG_LEVEL"] = "2"
    return env


def tpu_mark_step() -> bool:
    """Flush pending XLA lazy graph execution cleanly when running under torch_xla; safe no-op otherwise."""

    torch_xla, xm = _import_xla_modules()
    if xm is None and torch_xla is None:
        return False
    try:
        if torch_xla is not None and hasattr(torch_xla, "sync"):
            torch_xla.sync()
            return True
        if xm is not None and hasattr(xm, "mark_step"):
            xm.mark_step()
            return True
    except Exception:
        return False
    return False


# ---------------------------------------------------------------------------
# Static Shape Bucketing, MXU Alignment & Recompilation Storm Guard
# ---------------------------------------------------------------------------


class StaticShapeBucketer:
    """Pad variable-length batches to fixed bucket shapes and MXU multiples to eliminate XLA recompilations."""

    def __init__(
        self,
        *,
        seq_buckets: Sequence[int] = (64, 128, 256, 512),
        batch_size: int | None = None,
        mxu_multiple: int = 128,
        pad_id: int = 0,
    ) -> None:
        cleaned = sorted({int(b) for b in seq_buckets if int(b) > 0})
        if not cleaned:
            raise ValueError("StaticShapeBucketer requires at least one positive bucket size")
        self.seq_buckets = tuple(cleaned)
        self.batch_size = int(batch_size) if batch_size is not None else None
        self.mxu_multiple = max(1, int(mxu_multiple))
        self.pad_id = int(pad_id)

    def select_bucket(self, length: int) -> int:
        n = max(1, int(length))
        for b in self.seq_buckets:
            if n <= b:
                return b
        m = self.mxu_multiple
        return ((n + m - 1) // m) * m

    def pad_batch(
        self,
        sequences: Sequence[Sequence[int]],
        *,
        fixed_batch_size: int | None = None,
        dtype: torch.dtype = torch.long,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        valid_bs = len(sequences)
        target_bs = int(fixed_batch_size) if fixed_batch_size is not None else (self.batch_size or max(1, valid_bs))
        if target_bs < valid_bs:
            raise ValueError(f"fixed_batch_size ({target_bs}) cannot be smaller than valid_batch_size ({valid_bs})")
        max_len = max((len(s) for s in sequences), default=1)
        bucket_len = self.select_bucket(max_len)

        tokens = torch.full((target_bs, bucket_len), self.pad_id, dtype=dtype)
        mask = torch.zeros((target_bs, bucket_len), dtype=torch.bool)
        for row_idx, seq in enumerate(sequences):
            if not seq:
                continue
            row_t = torch.tensor(list(seq), dtype=dtype)
            tokens[row_idx, : len(seq)] = row_t
            mask[row_idx, : len(seq)] = True

        meta = {
            "bucket_len": bucket_len,
            "valid_batch_size": valid_bs,
            "padded_batch_size": target_bs,
            "max_unpadded_len": max_len,
            "shape_signature": (target_bs, bucket_len),
        }
        return tokens, mask, meta

    def check_mxu_alignment(
        self,
        *,
        hidden_dim: int,
        vocab_size: int | None = None,
        per_chip_batch: int | None = None,
        mxu_alignment: int | None = None,
    ) -> dict[str, Any]:
        align = max(1, int(mxu_alignment or self.mxu_multiple))

        def _round_up(v: int) -> int:
            return max(align, ((int(v) + align - 1) // align) * align)

        dims: dict[str, int] = {"hidden_dim": int(hidden_dim)}
        if vocab_size is not None:
            dims["vocab_size"] = int(vocab_size)
        if per_chip_batch is not None:
            dims["per_chip_batch"] = int(per_chip_batch)

        details: dict[str, dict[str, Any]] = {}
        all_aligned = True
        for name, val in dims.items():
            ok = val > 0 and (val % align == 0)
            if not ok:
                all_aligned = False
            details[name] = {
                "value": val,
                "aligned": ok,
                "nearest_aligned": _round_up(val),
            }
        return {
            "mxu_alignment": align,
            "all_aligned": all_aligned,
            "dimensions": details,
        }


class XlaCompileGuard:
    """Track static shape signatures & live XLA compile counts to stop recompilation storms fast."""

    def __init__(self, *, max_post_warmup_compiles: int = 0, warmup_steps: int = 3) -> None:
        self.max_post_warmup_compiles = max(0, int(max_post_warmup_compiles))
        self.warmup_steps = max(1, int(warmup_steps))
        self._seen_signatures: set[tuple[Any, ...]] = set()
        self._post_warmup_signatures: list[tuple[Any, ...]] = []
        self._step_count = 0

    @staticmethod
    def _live_xla_compile_count() -> int | None:
        if importlib.util.find_spec("torch_xla") is None:
            return None
        try:
            import torch_xla.debug.metrics as met  # type: ignore[import-not-found]

            data = met.metric_data("CompileTime")
            if isinstance(data, tuple) and len(data) >= 1:
                return int(data[0])
        except Exception:
            return None
        return None

    def record_step(self, shape_signature: Sequence[Any], *, step: int | None = None) -> dict[str, Any]:
        sig = tuple(shape_signature)
        self._step_count = int(step) if step is not None else (self._step_count + 1)
        is_new = sig not in self._seen_signatures
        self._seen_signatures.add(sig)
        if is_new and self._step_count > self.warmup_steps:
            self._post_warmup_signatures.append(sig)
            if len(self._post_warmup_signatures) > self.max_post_warmup_compiles:
                raise RuntimeError(
                    "XLA_RECOMPILE_STORM_DETECTED: "
                    f"observed new shape {sig} at step={self._step_count} "
                    f"(post_warmup_new={len(self._post_warmup_signatures)} > "
                    f"max_post_warmup_compiles={self.max_post_warmup_compiles}). "
                    "Use StaticShapeBucketer with fixed buckets."
                )
        return self.summary()

    def summary(self) -> dict[str, Any]:
        return {
            "steps_recorded": self._step_count,
            "warmup_steps": self.warmup_steps,
            "unique_shape_count": len(self._seen_signatures),
            "post_warmup_new_shapes": len(self._post_warmup_signatures),
            "max_post_warmup_compiles": self.max_post_warmup_compiles,
            "live_xla_compile_count": self._live_xla_compile_count(),
        }


# ---------------------------------------------------------------------------
# Expanded AST XLA Hygiene Auditor & Native BF16 Gate
# ---------------------------------------------------------------------------


def _dotted_attr(node: ast.AST) -> str:
    parts: list[str] = []
    cur: ast.AST | None = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    return ".".join(reversed(parts))


def _contains_float_cast(node: ast.AST) -> bool:
    cur: ast.AST | None = node
    while isinstance(cur, ast.Call):
        if isinstance(cur.func, ast.Attribute):
            if cur.func.attr == "float":
                return True
            if cur.func.attr == "to":
                for arg in list(cur.args) + [kw.value for kw in cur.keywords]:
                    if "float32" in _dotted_attr(arg):
                        return True
            cur = cur.func.value
        else:
            break
    return False


def audit_tpu_xla_hygiene(source_or_path: str | Path, *, strict: bool = False) -> dict[str, Any]:
    """Static AST audit catching PJRT spawn bugs, CUDA lock-in, GradScaler, dynamic ops, host-syncs & causal Conv1d leaks."""

    label = "<source>"
    if isinstance(source_or_path, Path) or (
        isinstance(source_or_path, str) and "\n" not in source_or_path and Path(source_or_path).is_file()
    ):
        p = Path(source_or_path)
        label = str(p)
        src = win_long_path(p).read_text(encoding="utf-8", errors="replace")
    else:
        src = str(source_or_path)

    tree = ast.parse(src)
    blocking: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    def _add(kind: str, code: str, lineno: int, detail: str) -> None:
        item = {"severity": kind, "code": code, "lineno": int(lineno), "detail": detail, "label": label}
        if kind == "blocking" or strict:
            blocking.append(item)
        else:
            warnings.append(item)

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.loop_depth = 0
            self.scope_names: list[str] = []

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            self.scope_names.append(node.name.lower())
            self.generic_visit(node)
            self.scope_names.pop()

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self.scope_names.append(node.name.lower())
            self.generic_visit(node)
            self.scope_names.pop()

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self.scope_names.append(node.name.lower())
            self.generic_visit(node)
            self.scope_names.pop()

        def visit_For(self, node: ast.For) -> None:
            self.loop_depth += 1
            self.generic_visit(node)
            self.loop_depth -= 1

        def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
            self.loop_depth += 1
            self.generic_visit(node)
            self.loop_depth -= 1

        def visit_While(self, node: ast.While) -> None:
            self.loop_depth += 1
            self.generic_visit(node)
            self.loop_depth -= 1

        def visit_Attribute(self, node: ast.Attribute) -> None:
            dotted = _dotted_attr(node)
            if dotted == "torch.float16":
                _add("blocking", "FLOAT16_DTYPE_ON_TPU", node.lineno, "Use torch.bfloat16 natively on TPU v5e-8 instead of torch.float16.")
            elif dotted.startswith("torch.cuda.") or dotted == "torch.cuda":
                _add("blocking", "CUDA_API_IN_TPU_CODE", node.lineno, f"Remove CUDA call {dotted!r} from TPU execution path.")
            self.generic_visit(node)

        def visit_Call(self, node: ast.Call) -> None:
            dotted = _dotted_attr(node.func)
            attr_name = node.func.attr if isinstance(node.func, ast.Attribute) else (node.func.id if isinstance(node.func, ast.Name) else "")

            # 1. PJRT invalid nprocs>1 on xmp.spawn
            if dotted.endswith(".spawn") or attr_name == "spawn":
                for kw in node.keywords:
                    if kw.arg == "nprocs" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, int) and kw.value.value > 1:
                        _add("blocking", "PJRT_NPROCS_INVALID", node.lineno, f"xmp.spawn(nprocs={kw.value.value}) fails on PJRT TPU v5e-8; pass nprocs=None or use torch_xla.launch / TpuCampaignLauncher.")
            # 2. GradScaler
            elif "GradScaler" in attr_name or dotted.endswith("GradScaler"):
                _add("blocking", "GRAD_SCALER_FORBIDDEN_ON_TPU_BF16", node.lineno, "TPU v5e uses native BF16 without GradScaler; remove GradScaler.")
            # 3. .half()
            elif attr_name == "half":
                _add("blocking", "HALF_CAST_ON_TPU", node.lineno, "Avoid .half() on TPU v5e; use .to(torch.bfloat16).")
            # 4. CUDA device strings (.to("cuda"), torch.device("cuda"), device="cuda")
            elif attr_name in ("to", "device"):
                for arg in node.args[:1]:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and "cuda" in arg.value.lower():
                        _add("blocking", "CUDA_DEVICE_STRING_IN_TPU_CODE", node.lineno, f"Hardcoded CUDA device {arg.value!r} fails on TPU v5e-8.")
            elif any(kw.arg == "device" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str) and "cuda" in kw.value.value.lower() for kw in node.keywords):
                _add("blocking", "CUDA_DEVICE_STRING_IN_TPU_CODE", node.lineno, "Hardcoded device='cuda*' fails on TPU v5e-8.")
            # 5. DataLoader(pin_memory=True)
            elif attr_name == "DataLoader":
                for kw in node.keywords:
                    if kw.arg == "pin_memory" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        _add("blocking", "PIN_MEMORY_TRUE_ON_TPU", node.lineno, "DataLoader(pin_memory=True) is CUDA-only pinned host memory; set pin_memory=False on TPU.")
            # 6. Dynamic-shape operations on XLA
            elif attr_name == "nonzero":
                _add("blocking", "DYNAMIC_NONZERO_ON_XLA", node.lineno, ".nonzero() creates dynamic shapes on XLA; use static masks / where().")
            elif dotted in ("torch.masked_select", "torch.unique") or attr_name == "masked_select":
                _add("blocking", "DYNAMIC_OP_ON_XLA", node.lineno, f"{dotted or attr_name}() produces variable-length XLA shapes; use static padding / masks.")
            elif dotted == "torch.where" and len(node.args) == 1 and not node.keywords:
                _add("blocking", "DYNAMIC_OP_ON_XLA", node.lineno, "1-argument torch.where(cond) returns dynamic-shape indices like .nonzero(); use 3-argument torch.where(cond, a, b).")
            # 7. CUDA autocast
            elif attr_name == "autocast":
                dev_args = [ast.literal_eval(a) for a in node.args[:1] if isinstance(a, ast.Constant) and isinstance(a.value, str)]
                kw_devs = [ast.literal_eval(kw.value) for kw in node.keywords if kw.arg == "device_type" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str)]
                if "cuda" in dev_args + kw_devs or dotted.startswith("torch.cuda."):
                    _add("blocking", "CUDA_AUTOCAST_IN_TPU_CODE", node.lineno, "Use torch.autocast('xla', dtype=torch.bfloat16) instead of CUDA autocast.")
            # 8. Host sync inside training/eval loop
            elif attr_name in ("item", "cpu", "numpy", "tolist") and self.loop_depth > 0:
                _add("warning", "HOST_SYNC_INSIDE_STEP_LOOP", node.lineno, f".{attr_name}() inside a loop forces an XLA barrier; batch metrics or log every N steps.")
            elif attr_name == "print" and not isinstance(node.func, ast.Attribute) and self.loop_depth > 0:
                if any(not isinstance(a, ast.Constant) for a in node.args):
                    _add("warning", "HOST_SYNC_INSIDE_STEP_LOOP", node.lineno, "print() of dynamic expressions inside a step loop can force XLA host sync.")
            # 9. Large negative masked_fill without FP32 cast
            elif attr_name == "masked_fill" and isinstance(node.func, ast.Attribute):
                for arg in node.args[1:2] + [kw.value for kw in node.keywords if kw.arg == "value"]:
                    if isinstance(arg, ast.UnaryOp) and isinstance(arg.op, ast.USub) and isinstance(arg.operand, ast.Constant):
                        val = -float(arg.operand.value) if isinstance(arg.operand.value, (int, float)) else 0.0
                        if val <= -1e6 and not _contains_float_cast(node.func.value):
                            _add("warning", "MASKED_FILL_WITHOUT_FP32_CAST", node.lineno, "Prefer .float().masked_fill(..., -1e9) before softmax for portable precision.")
            # 10. Raw torch.save without portable CPU detachment
            elif dotted == "torch.save":
                _add("warning", "RAW_TORCH_SAVE_ON_TPU", node.lineno, "Use save_portable_tpu_checkpoint() so XLA tensors detach cleanly to CPU before saving.")
            # 11. Unconstrained UTF8.decode (0xB5 crash lesson)
            elif dotted == "UTF8.decode":
                _add("warning", "UNSAFE_UTF8_DECODE_ON_NEURAL_OUTPUT", node.lineno, "Use decode_generated_bytes() or UTF8.decode_lossy() for unconstrained neural outputs.")
            # 12. Non-causal padding in causal Conv1d (Y6 lesson)
            elif attr_name == "Conv1d" and any("causal" in s for s in self.scope_names):
                for kw in node.keywords:
                    if kw.arg == "padding" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, int) and kw.value.value != 0:
                        _add("warning", "CAUSAL_CONV1D_NONZERO_PADDING", node.lineno, f"Causal Conv1d with padding={kw.value.value} leaks future/pad tokens; use F.pad(..., (k-1, 0)) + padding=0.")

            self.generic_visit(node)

    _Visitor().visit(tree)
    return {
        "schema": TPU_HYGIENE_SCHEMA,
        "label": label,
        "passed": len(blocking) == 0,
        "blocking_count": len(blocking),
        "warning_count": len(warnings),
        "blocking_defects": blocking,
        "warnings": warnings,
        "findings": [*blocking, *warnings],
    }


def validate_bf16_tpu_forward_backward(
    model: nn.Module,
    loss_fn: Callable[[nn.Module], torch.Tensor],
    *,
    active_param_contract: set[str] | frozenset[str] | None = None,
) -> dict[str, Any]:
    """Non-mutating native BF16 forward/backward gate (zero GradScaler, full state & grad rollback)."""

    first_p = next(model.parameters(), None)
    dev_type = "xla" if (first_p is not None and first_p.device.type == "xla") else "cpu"
    defects: list[str] = []
    nonzero_params: set[str] = set()
    non_none_params: set[str] = set()
    loss_value: float | None = None
    total_params = sum(1 for p in model.parameters() if p.requires_grad)

    with _preserve_model_and_rng_state(model):
        try:
            model.train()
            model.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev_type, dtype=torch.bfloat16):
                loss = loss_fn(model)
            loss_value = float(loss.detach().float().item())
            if not math.isfinite(loss_value):
                defects.append(f"nonfinite_bf16_loss:{loss_value!r}")
            else:
                loss.backward()
                for name, param in model.named_parameters():
                    if not param.requires_grad or param.grad is None:
                        continue
                    if not torch.isfinite(param.grad).all():
                        defects.append(f"nonfinite_bf16_grad:{name}")
                        continue
                    norm = float(param.grad.detach().float().norm().item())
                    non_none_params.add(name)
                    if norm > 0.0:
                        nonzero_params.add(name)
                if not nonzero_params:
                    defects.append("no_nonzero_bf16_gradients")
                if active_param_contract is not None:
                    for name in sorted(active_param_contract - nonzero_params):
                        defects.append(f"missing_active_bf16_gradient:{name}")
        except (RuntimeError, FloatingPointError, OverflowError, ValueError) as exc:
            defects.append(f"bf16_runtime_error:{type(exc).__name__}:{exc}")

    passed = len(defects) == 0
    return {
        "schema": TPU_BF16_GATE_SCHEMA,
        "passed": passed,
        "status": "BF16_GATE_PASS" if passed else "INSTRUMENT_DEFECT_DETECTED",
        "device_type": dev_type,
        "dtype": "bfloat16",
        "grad_scaler_used": False,
        "loss": loss_value,
        "non_none_grad_count": len(non_none_params),
        "nonzero_grad_count": len(nonzero_params),
        "total_param_count": total_params,
        "defects": defects,
    }


# ---------------------------------------------------------------------------
# Dual-Mode 8-Chip Orchestration (SWEEP_8WAY + SPMD_8CHIP) & Recovery
# ---------------------------------------------------------------------------


def _is_pid_alive(pid: int) -> bool:
    """Safely check whether an OS PID is currently alive across Windows & POSIX."""

    p = int(pid)
    if p <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes

            handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, p)  # PROCESS_QUERY_LIMITED_INFORMATION
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong(0)
                ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
                return bool(ok and exit_code.value == 259)  # STILL_ACTIVE
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(p, 0)
        return True
    except OSError:
        return False


def _isolated_job_seed(job: "TpuJobItem") -> int:
    meta_seed = job.metadata.get("init_seed") if isinstance(job.metadata, Mapping) else None
    if isinstance(meta_seed, int):
        return int(meta_seed)
    return int(sha256(str(job.job_id).encode("utf-8")).hexdigest()[:8], 16)


@dataclass(frozen=True, slots=True)
class TpuJobItem:
    """Declarative job entry scheduled across independent TPU chips."""

    job_id: str
    work_root: str
    depends_on: tuple[str, ...] = ()
    updates: int = 0
    architecture: str = "default"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": str(self.job_id),
            "work_root": str(self.work_root),
            "depends_on": list(self.depends_on),
            "updates": int(self.updates),
            "architecture": str(self.architecture),
            "metadata": dict(sanitize_for_json(self.metadata)),
        }


class TpuWorkQueue:
    """Atomic file-locked DAG work queue with stale-claim recovery, wall-clock & disk reserve guards."""

    def __init__(self, queue_dir: Path | str, jobs: Sequence[TpuJobItem]) -> None:
        self.queue_dir = Path(queue_dir)
        self.claims_dir = self.queue_dir / "claims"
        self.done_dir = self.queue_dir / "done"
        self.failed_dir = self.queue_dir / "failed"
        self.recovery_log_path = self.queue_dir / "RECOVERY_LOG.jsonl"
        self.deferred_state_path = self.queue_dir / "DEFERRED_STATE.json"
        self._lock = threading.RLock()
        for d in (self.queue_dir, self.claims_dir, self.done_dir, self.failed_dir):
            win_long_path(d).mkdir(parents=True, exist_ok=True)
        self.jobs = [j if isinstance(j, TpuJobItem) else TpuJobItem(**j) for j in jobs]
        self._jobs_by_id = {j.job_id: j for j in self.jobs}
        if len(self._jobs_by_id) != len(self.jobs):
            raise ValueError("Duplicate job_id in TpuWorkQueue")
        write_json_safe(
            self.queue_dir / "QUEUE_MANIFEST.json",
            {"schema": "anra-planthir-tpu-queue-v1", "jobs": [j.to_dict() for j in self.jobs]},
            indent=2,
            atomic=True,
        )

    def _done_ids(self) -> set[str]:
        return {p.stem for p in win_long_path(self.done_dir).glob("*.json")}

    def _failed_ids(self) -> set[str]:
        return {p.stem for p in win_long_path(self.failed_dir).glob("*.json")}

    def reconcile_stale_claims(self, *, force_release_incomplete: bool = False) -> dict[str, Any]:
        """Release abandoned lock files from crashed workers/VMs so interrupted DAG jobs can resume cleanly."""

        with self._lock:
            done = self._done_ids()
            failed = self._failed_ids()
            released: list[str] = []
            active: list[str] = []
            events: list[dict[str, Any]] = []

            for lock_p in sorted(win_long_path(self.claims_dir).glob("*.lock"), key=lambda p: p.name):
                jid = lock_p.stem
                if jid in done or jid in failed:
                    continue
                pid = -1
                ordinal = -1
                try:
                    info = json.loads(lock_p.read_text(encoding="utf-8"))
                    pid = int(info.get("pid", -1))
                    ordinal = int(info.get("ordinal", -1))
                except Exception:
                    pass
                alive = _is_pid_alive(pid)
                if force_release_incomplete or not alive:
                    lock_p.unlink(missing_ok=True)
                    released.append(jid)
                    events.append(
                        {
                            "timestamp_utc": _utc_now(),
                            "event": "STALE_CLAIM_RELEASED",
                            "job_id": jid,
                            "dead_pid": pid,
                            "ordinal": ordinal,
                            "forced": bool(force_release_incomplete),
                        }
                    )
                else:
                    active.append(jid)

            if events:
                existing = (
                    win_long_path(self.recovery_log_path).read_text(encoding="utf-8")
                    if win_long_path(self.recovery_log_path).is_file()
                    else ""
                )
                lines = "".join(json.dumps(e, sort_keys=True) + "\n" for e in events)
                win_long_path(self.recovery_log_path).write_text(existing + lines, encoding="utf-8")

            return {
                "released_job_ids": released,
                "active_job_ids": active,
                "recovery_log_path": str(self.recovery_log_path),
            }

    def _record_deferral(self, job_id: str, reason: str, detail: str) -> None:
        cur: dict[str, dict[str, Any]] = {}
        lp = win_long_path(self.deferred_state_path)
        if lp.is_file():
            try:
                cur = dict(json.loads(lp.read_text(encoding="utf-8")))
            except Exception:
                cur = {}
        cur[str(job_id)] = {"reason": reason, "detail": detail, "recorded_utc": _utc_now()}
        write_json_safe(self.deferred_state_path, cur, indent=2, atomic=True)

    def observed_seconds_per_update(self, default_spu: float = 0.08) -> float:
        with self._lock:
            samples: list[float] = []
            for p in win_long_path(self.done_dir).glob("*.json"):
                try:
                    d = json.loads(p.read_text(encoding="utf-8"))
                    wall = float(d.get("wall_seconds", 0.0))
                    job = self._jobs_by_id.get(str(d.get("job_id", p.stem)))
                    upd = int(job.updates) if job is not None else 0
                    if upd > 0 and wall > 0.0:
                        samples.append(wall / float(upd))
                except Exception:
                    continue
            if not samples:
                return float(default_spu)
            return sum(samples) / float(len(samples))

    def claim_next(
        self,
        ordinal: int,
        *,
        deadline_monotonic: float | None = None,
        estimated_job_seconds_fn: Callable[[TpuJobItem], float] | None = None,
        min_free_disk_bytes: int = 0,
        disk_check_paths: Sequence[Path | str] = (),
    ) -> TpuJobItem | None:
        with self._lock:
            done = self._done_ids()
            failed = self._failed_ids()

            # Dual disk reserve guard
            if int(min_free_disk_bytes) > 0:
                for dp in disk_check_paths:
                    p = Path(dp)
                    if p.exists() and measure_free_disk_bytes(p) < int(min_free_disk_bytes):
                        rem = self.status()["pending_ids"]
                        for r_id in rem:
                            self._record_deferral(r_id, "DEFERRED_DISK_RESERVE", f"Free disk below {min_free_disk_bytes} bytes on {p}")
                        return None

            for job in self.jobs:
                if job.job_id in done or job.job_id in failed:
                    continue
                if any(dep in failed for dep in job.depends_on):
                    continue
                if not all(dep in done for dep in job.depends_on):
                    continue

                if deadline_monotonic is not None and estimated_job_seconds_fn is not None:
                    rem_sec = float(deadline_monotonic) - time.monotonic()
                    need_sec = float(estimated_job_seconds_fn(job))
                    if rem_sec < need_sec:
                        self._record_deferral(
                            job.job_id,
                            "DEFERRED_BUDGET",
                            f"remaining={rem_sec:.2f}s < needed={need_sec:.2f}s",
                        )
                        continue

                lock_p = win_long_path(self.claims_dir / f"{job.job_id}.lock")
                try:
                    fd = os.open(str(lock_p), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                    os.write(
                        fd,
                        json.dumps(
                            {"job_id": job.job_id, "ordinal": int(ordinal), "pid": os.getpid(), "claimed_utc": _utc_now()}
                        ).encode("utf-8"),
                    )
                    os.close(fd)
                    return job
                except FileExistsError:
                    continue
            return None

    def mark_done(self, job_id: str, receipt: Mapping[str, Any] | None = None, *, wall_seconds: float | None = None) -> None:
        with self._lock:
            payload = {
                "job_id": str(job_id),
                "status": "DONE",
                "finished_utc": _utc_now(),
                "wall_seconds": round(float(wall_seconds), 6) if wall_seconds is not None else None,
                "receipt": dict(sanitize_for_json(receipt or {})),
            }
            write_json_safe(self.done_dir / f"{job_id}.json", payload, indent=2, atomic=True)

    def mark_failed(self, job_id: str, error: str) -> None:
        with self._lock:
            payload = {
                "job_id": str(job_id),
                "status": "FAILED",
                "finished_utc": _utc_now(),
                "error": str(error),
            }
            write_json_safe(self.failed_dir / f"{job_id}.json", payload, indent=2, atomic=True)

    def _deferred_map(self) -> dict[str, dict[str, Any]]:
        lp = win_long_path(self.deferred_state_path)
        if not lp.is_file():
            return {}
        try:
            return dict(json.loads(lp.read_text(encoding="utf-8")))
        except Exception:
            return {}

    def status(self) -> dict[str, Any]:
        with self._lock:
            done = self._done_ids()
            failed = self._failed_ids()
            def_map = self._deferred_map()
            blocked: list[str] = []
            deferred_budget: list[str] = []
            deferred_disk: list[str] = []
            pending: list[str] = []
            for j in self.jobs:
                if j.job_id in done or j.job_id in failed:
                    continue
                stack = list(j.depends_on)
                seen: set[str] = set()
                has_failed_dep = False
                has_deferred_dep = False
                while stack:
                    d_id = stack.pop()
                    if d_id in seen:
                        continue
                    seen.add(d_id)
                    if d_id in failed:
                        has_failed_dep = True
                        break
                    if d_id in def_map:
                        has_deferred_dep = True
                    dep_job = self._jobs_by_id.get(d_id)
                    if dep_job is not None:
                        stack.extend(dep_job.depends_on)
                if has_failed_dep:
                    blocked.append(j.job_id)
                elif j.job_id in def_map:
                    rsn = str(def_map[j.job_id].get("reason", ""))
                    if rsn == "DEFERRED_DISK_RESERVE":
                        deferred_disk.append(j.job_id)
                    else:
                        deferred_budget.append(j.job_id)
                elif has_deferred_dep:
                    deferred_budget.append(j.job_id)
                else:
                    pending.append(j.job_id)
            return {
                "total": len(self.jobs),
                "done_ids": sorted(done),
                "failed_ids": sorted(failed),
                "blocked_upstream_ids": sorted(blocked),
                "deferred_budget_ids": sorted(deferred_budget),
                "deferred_disk_ids": sorted(deferred_disk),
                "pending_ids": sorted(pending),
            }


def _resolve_worker_callable(worker_fn_or_spec: Callable[..., Any] | str) -> Callable[..., Any]:
    if callable(worker_fn_or_spec):
        return worker_fn_or_spec
    mod_name, _, attr = str(worker_fn_or_spec).partition(":")
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, attr)
    if not callable(fn):
        raise TypeError(f"Resolved worker {worker_fn_or_spec!r} is not callable")
    return fn


def _run_queue_worker_loop(
    ordinal: int,
    *,
    queue: TpuWorkQueue,
    worker_fn: Callable[[TpuJobItem, int, str, Mapping[str, str]], Any],
    dev: str,
    env_base: Mapping[str, str],
    deadline_monotonic: float | None,
    default_spu: float,
    xla_warmup_seconds: float,
    min_free_disk_bytes: int,
    disk_check_paths: Sequence[Path | str],
) -> None:
    def _est_sec(job: TpuJobItem) -> float:
        spu = queue.observed_seconds_per_update(default_spu)
        return max(0.0, float(job.updates) * spu + float(xla_warmup_seconds))

    while True:
        job = queue.claim_next(
            ordinal,
            deadline_monotonic=deadline_monotonic,
            estimated_job_seconds_fn=_est_sec,
            min_free_disk_bytes=min_free_disk_bytes,
            disk_check_paths=disk_check_paths,
        )
        if job is None:
            st = queue.status()
            if not st["pending_ids"]:
                break
            time.sleep(0.02)
            continue
        chip_env = {
            **env_base,
            "PLANTHIR_TPU_ORDINAL": str(ordinal),
            "PLANTHIR_ASSIGNED_DEVICE": dev,
            "PLANTHIR_JOB_SEED_ISOLATED": "1",
            "PLANTHIR_JOB_SEED": str(_isolated_job_seed(job)),
        }
        jt0 = time.perf_counter()
        try:
            out = worker_fn(job, int(ordinal), dev, chip_env)
            queue.mark_done(
                job.job_id,
                out if isinstance(out, Mapping) else {"result": out},
                wall_seconds=time.perf_counter() - jt0,
            )
        except Exception as exc:
            queue.mark_failed(job.job_id, f"{type(exc).__name__}: {exc}")


def _live_xla_worker_entry(index: int, cfg: Mapping[str, Any]) -> None:
    """Process-safe live PJRT worker loop writing solely to disk-backed TpuWorkQueue receipts."""

    _, xm = _import_xla_modules()
    dev = str(xm.xla_device()) if xm is not None else f"xla:{index}"
    jobs = [TpuJobItem(**j) for j in cfg["jobs"]]
    queue = TpuWorkQueue(cfg["queue_dir"], jobs)
    worker_fn = _resolve_worker_callable(cfg["worker"])
    _run_queue_worker_loop(
        int(index),
        queue=queue,
        worker_fn=worker_fn,
        dev=dev,
        env_base=cfg["env_base"],
        deadline_monotonic=cfg.get("deadline_monotonic"),
        default_spu=float(cfg.get("default_seconds_per_update", 0.08)),
        xla_warmup_seconds=float(cfg.get("xla_warmup_seconds", 0.0)),
        min_free_disk_bytes=int(cfg.get("min_free_disk_bytes", 0)),
        disk_check_paths=cfg.get("disk_check_paths", ()),
    )
    if xm is not None and hasattr(xm, "rendezvous"):
        xm.rendezvous("planthir_tpu_sweep_complete")


class TpuCampaignLauncher:
    """Dual-mode Kaggle TPU v5e-8 launcher with stale-claim recovery, budget preemption & dual disk reserves."""

    def __init__(self, coordinator_root: Path | str) -> None:
        self.coordinator_root = Path(coordinator_root)
        win_long_path(self.coordinator_root).mkdir(parents=True, exist_ok=True)

    def run_sweep_8way(
        self,
        jobs: Sequence[TpuJobItem],
        worker_fn: Callable[[TpuJobItem, int, str, Mapping[str, str]], Any] | str,
        *,
        num_chips: int = 8,
        simulate_cpu_chips: int | None = None,
        allow_cpu_simulation: bool = True,
        cache_dir: str | Path = "/tmp/xla_cache",
        session_minutes: float | None = None,
        reserve_minutes: float = 45.0,
        default_seconds_per_update: float = 0.08,
        xla_warmup_seconds: float = 0.0,
        min_working_free_bytes: int = 0,
        export_dir: Path | str | None = None,
        min_export_free_bytes: int = 0,
        reconcile_stale_on_start: bool = True,
        force_release_incomplete_claims: bool = False,
    ) -> dict[str, Any]:
        """Run independent DAG jobs across TPU v5e-8 chips with budget/disk preemption and crash salvage."""

        t0 = time.perf_counter()
        rt = detect_tpu_runtime()
        env_base = build_tpu_env(cache_dir=cache_dir)
        queue = TpuWorkQueue(self.coordinator_root / "tpu_queue", jobs)
        recovery_info = (
            queue.reconcile_stale_claims(force_release_incomplete=force_release_incomplete_claims)
            if reconcile_stale_on_start
            else {"released_job_ids": [], "active_job_ids": []}
        )

        deadline_mono: float | None = None
        if session_minutes is not None:
            usable_sec = max(0.0, (float(session_minutes) - float(reserve_minutes)) * 60.0)
            deadline_mono = time.monotonic() + usable_sec

        disk_paths: list[Path] = [self.coordinator_root]
        if export_dir is not None:
            disk_paths.append(Path(export_dir))
        min_disk = max(int(min_working_free_bytes), int(min_export_free_bytes))

        chips_n = max(1, int(simulate_cpu_chips if simulate_cpu_chips is not None else num_chips))
        execution_mode = "SIMULATED_CPU_CHIPS"

        try:
            if rt["tpu_available"] and simulate_cpu_chips is None:
                torch_xla, _ = _import_xla_modules()
                if torch_xla is None:
                    raise RuntimeError("TPU reported available but torch_xla could not be imported")
                if callable(worker_fn) and not isinstance(worker_fn, str) and getattr(worker_fn, "__name__", "") == "<lambda>":
                    raise ValueError("Live PJRT sweep requires a top-level picklable function or 'module:func' string, not a lambda.")
                execution_mode = "LIVE_TPU_V5E8"
                cfg = {
                    "queue_dir": str(queue.queue_dir),
                    "jobs": [j.to_dict() for j in queue.jobs],
                    "worker": worker_fn,
                    "env_base": env_base,
                    "deadline_monotonic": deadline_mono,
                    "default_seconds_per_update": float(default_seconds_per_update),
                    "xla_warmup_seconds": float(xla_warmup_seconds),
                    "min_free_disk_bytes": min_disk,
                    "disk_check_paths": [str(p) for p in disk_paths],
                }
                if hasattr(torch_xla, "launch"):
                    sig = inspect.signature(torch_xla.launch)
                    kw: dict[str, Any] = {}
                    if "args" in sig.parameters:
                        kw["args"] = (cfg,)
                    torch_xla.launch(_live_xla_worker_entry, **kw)
                else:
                    import torch_xla.distributed.xla_multiprocessing as xmp  # type: ignore[import-not-found]

                    # PJRT on TPU v5e-8 requires nprocs=None (runtime detects all 8 local chips automatically)
                    xmp.spawn(_live_xla_worker_entry, args=(cfg,), nprocs=None)
            else:
                if not allow_cpu_simulation and simulate_cpu_chips is None:
                    raise RuntimeError("No live TPU v5e-8 detected and allow_cpu_simulation=False")
                resolved_fn = _resolve_worker_callable(worker_fn)

                def _sim_one(ordinal: int) -> None:
                    _run_queue_worker_loop(
                        ordinal,
                        queue=queue,
                        worker_fn=resolved_fn,
                        dev=f"cpu:tpu_sim_{ordinal}",
                        env_base=env_base,
                        deadline_monotonic=deadline_mono,
                        default_spu=float(default_seconds_per_update),
                        xla_warmup_seconds=float(xla_warmup_seconds),
                        min_free_disk_bytes=min_disk,
                        disk_check_paths=disk_paths,
                    )

                with ThreadPoolExecutor(max_workers=chips_n) as pool:
                    list(pool.map(_sim_one, range(chips_n)))
        finally:
            st = queue.status()
            pending_doc = {
                "schema": "anra-planthir-tpu-pending-queue-v1",
                "generated_utc": _utc_now(),
                "deferred_budget_ids": st["deferred_budget_ids"],
                "deferred_disk_ids": st["deferred_disk_ids"],
                "blocked_upstream_ids": st["blocked_upstream_ids"],
                "failed_ids": st["failed_ids"],
                "pending_ids": st["pending_ids"],
            }
            write_json_safe(self.coordinator_root / "PENDING_QUEUE.json", pending_doc, indent=2, atomic=True)

            if not st["failed_ids"] and not st["blocked_upstream_ids"] and not st["deferred_budget_ids"] and not st["deferred_disk_ids"] and not st["pending_ids"]:
                status_str = "COMPLETE"
            elif st["done_ids"] and not st["failed_ids"] and (st["deferred_budget_ids"] or st["deferred_disk_ids"]):
                status_str = "PREEMPTED_PARTIAL"
            elif st["done_ids"]:
                status_str = "PARTIAL_FAILURE"
            else:
                status_str = "FAILED"

            receipt = {
                "schema": TPU_SWEEP_RECEIPT_SCHEMA,
                "mode": TpuExecutionMode.SWEEP_8WAY.value,
                "execution_backend": execution_mode,
                "tpu_available": bool(rt["tpu_available"]),
                "honesty_tag": rt["honesty_tag"],
                "chips_used": chips_n,
                "status": status_str,
                "total_jobs": st["total"],
                "done_count": len(st["done_ids"]),
                "failed_count": len(st["failed_ids"]),
                "blocked_count": len(st["blocked_upstream_ids"]),
                "deferred_count": len(st["deferred_budget_ids"]) + len(st["deferred_disk_ids"]),
                "done_ids": st["done_ids"],
                "failed_ids": st["failed_ids"],
                "blocked_upstream_ids": st["blocked_upstream_ids"],
                "deferred_budget_ids": st["deferred_budget_ids"],
                "deferred_disk_ids": st["deferred_disk_ids"],
                "observed_seconds_per_update": round(queue.observed_seconds_per_update(default_seconds_per_update), 6),
                "stale_claims_recovered": list(recovery_info.get("released_job_ids", ())),
                "wall_seconds": round(float(time.perf_counter() - t0), 6),
            }
            write_json_safe(self.coordinator_root / "TPU_SWEEP_RECEIPT.json", receipt, indent=2, atomic=True)
        return receipt


def compute_spmd_batch_plan(
    *,
    global_effective_batch: int,
    num_chips: int = 8,
    per_chip_microbatch: int | None = None,
) -> dict[str, Any]:
    """Compute exact 8-chip SPMD microbatch and grad-accumulation split matching target global batch."""

    gb = int(global_effective_batch)
    chips = int(num_chips)
    if gb <= 0 or chips <= 0:
        raise ValueError(f"global_effective_batch and num_chips must be positive, got {gb}, {chips}")
    if gb % chips != 0:
        raise ValueError(f"global_effective_batch={gb} must be divisible by num_chips={chips}")
    per_chip_eff = gb // chips
    if per_chip_microbatch is None:
        micro = per_chip_eff
    else:
        micro = int(per_chip_microbatch)
        if micro <= 0 or per_chip_eff % micro != 0:
            raise ValueError(f"per_chip_effective={per_chip_eff} must be divisible by per_chip_microbatch={micro}")
    grad_accum = per_chip_eff // micro
    return {
        "mode": TpuExecutionMode.SPMD_8CHIP.value,
        "global_effective_batch": gb,
        "num_chips": chips,
        "per_chip_microbatch": micro,
        "grad_accum_steps": grad_accum,
        "matched": (micro * chips * grad_accum) == gb,
    }


def shard_indices_for_ordinal(
    indices: Sequence[int],
    ordinal: int,
    world_size: int = 8,
    *,
    drop_last: bool = True,
) -> list[int]:
    """Deterministically shard indices across chips with equal lengths (preventing XLA straggler hang)."""

    ws = max(1, int(world_size))
    ord_i = int(ordinal)
    if ord_i < 0 or ord_i >= ws:
        raise ValueError(f"ordinal {ord_i} out of range [0, {ws})")
    items = list(indices)
    if drop_last:
        usable = (len(items) // ws) * ws
        items = items[:usable]
    return [items[i] for i in range(ord_i, len(items), ws)]


def _to_cpu_detached(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, Mapping):
        return {k: _to_cpu_detached(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu_detached(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu_detached(v) for v in obj)
    return obj


def save_portable_tpu_checkpoint(path: Path | str, state: Mapping[str, Any]) -> dict[str, Any]:
    """Detach and move all tensors to CPU before atomic save so TPU checkpoints load anywhere."""

    target = Path(path)
    lp = win_long_path(target)
    lp.parent.mkdir(parents=True, exist_ok=True)
    cpu_state = _to_cpu_detached(dict(state))
    tmp = win_long_path(target.with_name(f".{target.name}.tmp.{os.getpid()}"))
    torch.save(cpu_state, tmp)
    os.replace(tmp, lp)
    h = sha256()
    with lp.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return {
        "schema": "anra-planthir-portable-tpu-ckpt-v1",
        "path": str(target),
        "sha256": h.hexdigest(),
        "size_bytes": lp.stat().st_size,
        "cpu_portable": True,
    }


def _module_digest_cpu(module: nn.Module) -> str:
    h = sha256()
    for name, tensor in sorted(module.state_dict().items(), key=lambda kv: kv[0]):
        h.update(name.encode("utf-8"))
        t = tensor.detach().cpu().contiguous()
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.view(torch.int16).numpy().tobytes() if t.dtype == torch.bfloat16 else t.numpy().tobytes())
    return h.hexdigest()


def verify_spmd_weight_parity(models_or_digests: Sequence[Any]) -> dict[str, Any]:
    """Verify all SPMD ranks start/finish step sync with byte-identical weights."""

    digests = [
        _module_digest_cpu(m) if isinstance(m, nn.Module) else str(m)
        for m in models_or_digests
    ]
    unique = sorted(set(digests))
    return {
        "schema": "anra-planthir-tpu-spmd-parity-v1",
        "rank_count": len(digests),
        "passed": len(digests) > 0 and len(unique) == 1,
        "unique_digests": unique,
    }


class TpuStepEngine:
    """Unified TPU/CPU training loop handling BF16 autocast, SPMD reduce, hooks, compile guard & exact resume."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        *,
        mode: str = "sweep_8way",
        grad_accum_steps: int = 1,
        max_grad_norm: float = 1.0,
        use_bf16: bool = True,
        pre_step_hook: Callable[[nn.Module, torch.optim.Optimizer], None] | None = None,
        post_optimizer_step_hook: Callable[[nn.Module, torch.optim.Optimizer], None] | None = None,
        compile_guard: XlaCompileGuard | None = None,
    ) -> None:
        from .runtime import build_runtime_optimizer_receipt

        self.model = model
        self.optimizer = optimizer
        self.mode = TpuExecutionMode(str(mode))
        self.grad_accum_steps = max(1, int(grad_accum_steps))
        self.max_grad_norm = float(max_grad_norm) if max_grad_norm is not None else 0.0
        self.use_bf16 = bool(use_bf16)
        self.pre_step_hook = pre_step_hook
        self.post_optimizer_step_hook = post_optimizer_step_hook
        self.compile_guard = compile_guard

        self.attempted_updates: int = 0
        self.successful_updates: int = 0
        self.skipped_nonfinite_updates: int = 0
        self.cumulative_examples: int = 0
        self.cumulative_target_tokens: int = 0
        self.optimizer_receipt = build_runtime_optimizer_receipt(model, optimizer)

    def _device_type(self) -> str:
        p = next(self.model.parameters(), None)
        return "xla" if (p is not None and p.device.type == "xla") else "cpu"

    def train_step(
        self,
        microbatches: Sequence[Any],
        loss_fn: Callable[[nn.Module, Any], torch.Tensor | tuple[torch.Tensor, Mapping[str, Any]]],
        *,
        shape_signature: Sequence[Any] | None = None,
        examples_per_microbatch: int | None = None,
        target_tokens_per_microbatch: int | None = None,
    ) -> dict[str, Any]:
        """Run one gradient-accumulated update step with zero GradScaler and optional SPMD gradient reduce."""

        if not microbatches:
            raise ValueError("TpuStepEngine.train_step requires at least one microbatch")
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        dev_type = self._device_type()
        n_mb = len(microbatches)
        scale = 1.0 / float(n_mb)
        loss_accum = 0.0

        for mb in microbatches:
            if shape_signature is not None and self.compile_guard is not None:
                self.compile_guard.record_step(shape_signature)
            with torch.autocast(device_type=dev_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                res = loss_fn(self.model, mb)
            if isinstance(res, tuple):
                loss_t, _info = res
            else:
                loss_t = res
            scaled = loss_t * scale
            scaled.backward()
            loss_accum += float(loss_t.detach().float().item()) * scale

            if examples_per_microbatch is not None:
                self.cumulative_examples += int(examples_per_microbatch)
            elif isinstance(mb, torch.Tensor) and mb.ndim >= 1:
                self.cumulative_examples += int(mb.shape[0])
            else:
                self.cumulative_examples += 1
            if target_tokens_per_microbatch is not None:
                self.cumulative_target_tokens += int(target_tokens_per_microbatch)

        if self.mode == TpuExecutionMode.SPMD_8CHIP and dev_type == "xla":
            _, xm = _import_xla_modules()
            if xm is not None and hasattr(xm, "reduce_gradients"):
                xm.reduce_gradients(self.optimizer)

        self.attempted_updates += 1

        # Finite gradient check across trainable parameters (skip step cleanly without crashing)
        nonfinite = not math.isfinite(loss_accum)
        if not nonfinite:
            for p in self.model.parameters():
                if p.grad is not None and not bool(torch.isfinite(p.grad).all().item()):
                    nonfinite = True
                    break

        if nonfinite:
            self.optimizer.zero_grad(set_to_none=True)
            self.skipped_nonfinite_updates += 1
            tpu_mark_step()
            return {
                "step_applied": False,
                "reason": "NONFINITE_LOSS_OR_GRAD",
                "loss": loss_accum,
                "attempted_updates": self.attempted_updates,
                "successful_updates": self.successful_updates,
                "skipped_nonfinite_updates": self.skipped_nonfinite_updates,
            }

        if self.pre_step_hook is not None:
            self.pre_step_hook(self.model, self.optimizer)
        if self.max_grad_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad],
                self.max_grad_norm,
            )
        self.optimizer.step()
        if self.post_optimizer_step_hook is not None:
            self.post_optimizer_step_hook(self.model, self.optimizer)
        self.successful_updates += 1
        tpu_mark_step()

        return {
            "step_applied": True,
            "loss": loss_accum,
            "attempted_updates": self.attempted_updates,
            "successful_updates": self.successful_updates,
            "skipped_nonfinite_updates": self.skipped_nonfinite_updates,
            "cumulative_examples": self.cumulative_examples,
            "cumulative_target_tokens": self.cumulative_target_tokens,
        }

    def save_exact_checkpoint(
        self,
        path: Path | str,
        *,
        sampler_cursor: Any,
        extra_state: Mapping[str, Any] | None = None,
        state_providers: Any = None,
    ) -> dict[str, Any]:
        """Persist a CPU-portable `exact_resume` checkpoint preserving model, optimizer, RNG, cursor & custom providers."""

        provider_states: dict[str, Any] = {}
        if state_providers is not None:
            if hasattr(state_providers, "capture_all"):
                provider_states = dict(state_providers.capture_all(self))
            elif isinstance(state_providers, Mapping):
                for name, prov in state_providers.items():
                    provider_states[str(name)] = prov["capture"]() if isinstance(prov, Mapping) else prov.capture()

        xla_rng = None
        if self._device_type() == "xla":
            _, xm = _import_xla_modules()
            if xm is not None and hasattr(xm, "get_rng_state"):
                xla_rng = xm.get_rng_state()

        payload = {
            "schema": "anra-planthir-tpu-exact-checkpoint-v1",
            "checkpoint_type": "exact_resume",
            "mode": self.mode.value,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "optimizer_receipt": dict(self.optimizer_receipt),
            "python_rng": random.getstate(),
            "torch_cpu_rng": torch.get_rng_state(),
            "xla_rng": xla_rng,
            "sampler_cursor": copy.deepcopy(sampler_cursor),
            "step_counters": {
                "attempted_updates": int(self.attempted_updates),
                "successful_updates": int(self.successful_updates),
                "skipped_nonfinite_updates": int(self.skipped_nonfinite_updates),
                "cumulative_examples": int(self.cumulative_examples),
                "cumulative_target_tokens": int(self.cumulative_target_tokens),
            },
            "provider_states": provider_states,
            "extra_state": dict(extra_state or {}),
        }
        res = save_portable_tpu_checkpoint(path, payload)
        res["checkpoint_type"] = "exact_resume"
        res["successful_updates"] = int(self.successful_updates)
        return res

    def restore_exact_checkpoint(
        self,
        path: Path | str,
        *,
        state_providers: Any = None,
    ) -> dict[str, Any]:
        """Restore an `exact_resume` checkpoint, failing closed on weights-only / incomplete checkpoints."""

        lp = win_long_path(path)
        payload = torch.load(lp, map_location="cpu", weights_only=False)
        if not isinstance(payload, Mapping):
            raise ValueError(f"WEIGHTS_ONLY_CANNOT_EXACT_RESUME: invalid checkpoint payload at {path}")
        ctype = str(payload.get("checkpoint_type", "inference_only"))
        required = ("model_state_dict", "optimizer_state_dict", "torch_cpu_rng", "python_rng", "sampler_cursor")
        missing = [k for k in required if k not in payload or payload[k] is None]
        if ctype != "exact_resume" or missing:
            raise ValueError(
                f"WEIGHTS_ONLY_CANNOT_EXACT_RESUME: checkpoint at {path} has type={ctype!r}, missing={missing}"
            )

        self.model.load_state_dict(payload["model_state_dict"])
        self.optimizer.load_state_dict(payload["optimizer_state_dict"])
        random.setstate(payload["python_rng"])
        torch.set_rng_state(payload["torch_cpu_rng"])
        if payload.get("xla_rng") is not None and self._device_type() == "xla":
            _, xm = _import_xla_modules()
            if xm is not None and hasattr(xm, "set_rng_state"):
                xm.set_rng_state(payload["xla_rng"])

        counters = dict(payload.get("step_counters") or {})
        self.attempted_updates = int(counters.get("attempted_updates", 0))
        self.successful_updates = int(counters.get("successful_updates", 0))
        self.skipped_nonfinite_updates = int(counters.get("skipped_nonfinite_updates", 0))
        self.cumulative_examples = int(counters.get("cumulative_examples", 0))
        self.cumulative_target_tokens = int(counters.get("cumulative_target_tokens", 0))

        prov_states = payload.get("provider_states") or {}
        if state_providers is not None and isinstance(prov_states, Mapping):
            if hasattr(state_providers, "restore_all"):
                state_providers.restore_all(self, prov_states)
            elif isinstance(state_providers, Mapping):
                for name, prov in state_providers.items():
                    if name in prov_states:
                        if isinstance(prov, Mapping):
                            prov["restore"](prov_states[name])
                        else:
                            prov.restore(prov_states[name])

        return {
            "restored": True,
            "checkpoint_type": "exact_resume",
            "sampler_cursor": payload["sampler_cursor"],
            "step_counters": counters,
            "extra_state": dict(payload.get("extra_state") or {}),
        }


# ---------------------------------------------------------------------------
# Unified u0000 TPU Preflight Gate
# ---------------------------------------------------------------------------


def run_tpu_u0000_preflight_gate(
    *,
    model_factory: Callable[[], nn.Module],
    optimizer_factory: Callable[[nn.Module], torch.optim.Optimizer],
    microbatch_fn: Callable[[int], Any],
    loss_fn: Callable[[nn.Module, Any], torch.Tensor],
    source_files: Sequence[Path | str] = (),
    strict_hygiene: bool = False,
    bucketer: StaticShapeBucketer | None = None,
    sample_sequences: Sequence[Sequence[int]] | None = None,
    byte_decode_fn: Callable[[Sequence[int]], Any] | None = None,
    arm_records: Sequence[Mapping[str, Any]] | None = None,
    gauntlet_adapter: Any = None,
    mode: str = "sweep_8way",
    global_batch: int = 64,
    per_chip_microbatch: int | None = None,
    param_count_for_budget: int | None = None,
    seq_len: int = 256,
    hidden_dim: int = 512,
    n_layers: int = 8,
    parity_atol: float = 1e-4,
    out_dir: Path | str | None = None,
    tmp_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Run all non-negotiable TPU v5e-8 safety gates before burning a single minute of TPU quota."""

    from .design import validate_paired_arm_records_preflight
    from .gauntlet_bridge import GauntletBridge
    from .instrument import validate_byte_decoder_resilience

    blocking: list[str] = []
    checks: dict[str, Any] = {}

    # 1. XLA AST Hygiene across all source files
    hygiene_reports = [audit_tpu_xla_hygiene(Path(sf), strict=strict_hygiene) for sf in source_files]
    hyg_ok = all(r["passed"] for r in hygiene_reports)
    checks["hygiene"] = {"passed": hyg_ok, "reports": hygiene_reports}
    if not hyg_ok:
        blocking.append("TPU_XLA_HYGIENE_FAILED")

    # 2. BF16 Forward/Backward Gate
    torch.manual_seed(0)
    m_bf16 = model_factory()
    mb0 = microbatch_fn(0)
    bf16_res = validate_bf16_tpu_forward_backward(m_bf16, lambda mod: loss_fn(mod, mb0))
    checks["bf16_gate"] = bf16_res
    if not bf16_res["passed"]:
        blocking.append("TPU_BF16_GATE_FAILED")

    # 3. StaticShapeBucketer + XlaCompileGuard 5-step smoke
    buck = bucketer or StaticShapeBucketer(seq_buckets=(64, 128, 256, 512), batch_size=4)
    seqs = list(sample_sequences or [[1, 2, 3, 4], [5, 6], [7, 8, 9, 10, 11], [12]])
    guard = XlaCompileGuard(max_post_warmup_compiles=0, warmup_steps=2)
    try:
        for step_idx in range(5):
            _, _, meta = buck.pad_batch(seqs)
            guard.record_step(meta["shape_signature"], step=step_idx + 1)
        cg_sum = guard.summary()
        cg_ok = cg_sum["post_warmup_new_shapes"] == 0
    except Exception as exc:
        cg_ok = False
        cg_sum = {"error": str(exc)}
    checks["compile_guard"] = {"passed": cg_ok, **cg_sum}
    if not cg_ok:
        blocking.append("XLA_COMPILE_GUARD_FAILED")

    # 4. Exact-resume next-step parity check (save -> restore -> step 2 matches uninterrupted step 2)
    parity_dir = Path(tmp_dir or out_dir or Path.cwd()) / ".tpu_u0000_parity"
    win_long_path(parity_dir).mkdir(parents=True, exist_ok=True)
    ckpt_path = parity_dir / "u0000_exact.pt"
    torch.manual_seed(11)
    m_ref = model_factory()
    opt_ref = optimizer_factory(m_ref)
    eng_ref = TpuStepEngine(m_ref, opt_ref, mode=mode, use_bf16=True)
    random.seed(123)
    torch.manual_seed(123)
    eng_ref.train_step([microbatch_fn(0)], loss_fn)
    eng_ref.save_exact_checkpoint(ckpt_path, sampler_cursor={"step": 1})
    step2_ref = eng_ref.train_step([microbatch_fn(1)], loss_fn)
    ref_digest = _module_digest_cpu(m_ref)

    torch.manual_seed(999)  # intentionally different init before restore
    m_res = model_factory()
    opt_res = optimizer_factory(m_res)
    eng_res = TpuStepEngine(m_res, opt_res, mode=mode, use_bf16=True)
    eng_res.restore_exact_checkpoint(ckpt_path)
    step2_res = eng_res.train_step([microbatch_fn(1)], loss_fn)
    res_digest = _module_digest_cpu(m_res)
    loss_diff = abs(float(step2_ref["loss"]) - float(step2_res["loss"]))
    parity_ok = bool(ref_digest == res_digest and loss_diff <= float(parity_atol))
    checks["exact_resume_parity"] = {
        "passed": parity_ok,
        "weight_digest_match": ref_digest == res_digest,
        "loss_diff": loss_diff,
    }
    if not parity_ok:
        blocking.append("TPU_EXACT_RESUME_PARITY_FAILED")

    # 5. Optional 0xB5 byte decoder check
    if byte_decode_fn is not None:
        bd = validate_byte_decoder_resilience(byte_decode_fn)
        checks["byte_decode_resilience"] = bd
        if not bd["passed"]:
            blocking.append("BYTE_DECODE_RESILIENCE_FAILED")

    # 6. HBM, MXU & SPMD plan
    p_cnt = int(param_count_for_budget) if param_count_for_budget is not None else sum(int(p.numel()) for p in m_ref.parameters())
    per_chip_b = max(1, int(global_batch) // TPU_V5E_8_SPEC.num_chips) if mode == TpuExecutionMode.SPMD_8CHIP.value else int(global_batch)
    spmd_plan = None
    spmd_ok = True
    if mode == TpuExecutionMode.SPMD_8CHIP.value:
        try:
            spmd_plan = compute_spmd_batch_plan(
                global_effective_batch=global_batch,
                num_chips=TPU_V5E_8_SPEC.num_chips,
                per_chip_microbatch=per_chip_microbatch,
            )
            per_chip_b = int(spmd_plan["per_chip_microbatch"])
        except Exception as exc:
            spmd_ok = False
            spmd_plan = {"error": str(exc)}
            blocking.append("SPMD_BATCH_PLAN_INVALID")
    hbm = estimate_tpu_hbm_budget(
        param_count=p_cnt,
        per_chip_batch=per_chip_b,
        seq_len=seq_len,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        mode=mode,
    )
    if not hbm["fits_16gb_hbm"]:
        blocking.append("TPU_HBM_16GB_EXCEEDED")
    checks["resources"] = {"hbm": hbm, "spmd_plan": spmd_plan, "spmd_ok": spmd_ok}

    # 7. Optional multi-stage paired-arm collision preflight
    if arm_records is not None:
        arm_res = validate_paired_arm_records_preflight(arm_records)
        checks["paired_arm_preflight"] = arm_res
        if not arm_res["passed"]:
            blocking.append("PAIRED_ARM_COLLISION_DETECTED")

    # 8. Optional GAUNTLET v4 Stage 0 gate
    if gauntlet_adapter is not None:
        s0 = GauntletBridge.run_v4_stage0_preflight(
            gauntlet_adapter,
            loss_fn=lambda w: (w ** 2).sum(),
            fail_fast=True,
        )
        checks["gauntlet_v4_stage0"] = s0
        if not s0["passed"]:
            blocking.append("GAUNTLET_V4_STAGE0_FAILED")

    passed = len(blocking) == 0
    receipt = {
        "schema": TPU_U0000_GATE_SCHEMA,
        "generated_utc": _utc_now(),
        "mode": mode,
        "passed": passed,
        "blocking_defects": blocking,
        "checks": dict(sanitize_for_json(checks)),
    }
    if out_dir is not None:
        write_json_safe(Path(out_dir) / "TPU_U0000_GATE_RECEIPT.json", receipt, indent=2, atomic=True)
    return receipt


# ---------------------------------------------------------------------------
# GAUNTLET v4 Seamless TPU Adapter & Resource / Session Planners
# ---------------------------------------------------------------------------


def _cpu_mirror_module(module: nn.Module) -> tuple[nn.Module, str, str]:
    """Materialize a CPU mirror of an XLA/TPU or CPU module while verifying parameter SHA-256 parity."""

    src_sha = _module_digest_cpu(module)
    was_train = bool(module.training)
    clone = copy.deepcopy(module).to(torch.device("cpu"))
    clone.train(was_train)
    dst_sha = _module_digest_cpu(clone)
    if src_sha != dst_sha:
        raise RuntimeError(f"TPU_CPU_MIRROR_SHA_MISMATCH: src={src_sha} != dst={dst_sha}")
    return clone, src_sha, dst_sha


def build_tpu_gauntlet_adapter(
    *,
    model_id: str,
    architecture_id: str,
    io_contract: Any,
    module: nn.Module | None,
    bucketer: StaticShapeBucketer | None = None,
    generate_fn: Callable[[Sequence[str], int], Sequence[Any]] | None = None,
    score_choices_fn: Callable[[Sequence[str], Sequence[Sequence[str]]], Sequence[Mapping[str, float]]] | None = None,
    predict_actions_fn: Callable[[Sequence[str], tuple[str, ...]], Sequence[Any]] | None = None,
    predict_numeric_fn: Callable[[Sequence[str]], Sequence[Any]] | None = None,
    ablate_fn: Callable[..., Sequence[Any]] | None = None,
    stopping_diag_fn: Callable[..., Mapping[str, Any]] | None = None,
    training_metadata: Mapping[str, Any] | None = None,
    batch_size: int = 64,
    xla_compile_count: int | None = None,
) -> Any:
    """Create a GAUNTLET v4 LiveModelAdapter bridged cleanly for TPU v5e-8 models without touching gauntlet/."""

    from .gauntlet_bridge import GauntletBridge

    rt = detect_tpu_runtime()
    cpu_mod = None
    mirror_sha = None
    if isinstance(module, nn.Module):
        cpu_mod, _, mirror_sha = _cpu_mirror_module(module)

    def _wrap_sync(fn: Any) -> Any:
        if fn is None:
            return None

        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            out = fn(*args, **kwargs)
            tpu_mark_step()
            return out

        return _wrapped

    meta = dict(training_metadata or {})
    meta.setdefault("accelerator", TPU_V5E_8_SPEC.accelerator)
    meta.setdefault("tpu_available", bool(rt["tpu_available"]))
    meta.setdefault("tpu_honesty_tag", rt["honesty_tag"])
    if mirror_sha is not None:
        meta["cpu_mirror_parameter_sha256"] = mirror_sha
    if xla_compile_count is not None:
        meta["xla_compile_count"] = int(xla_compile_count)
    if bucketer is not None:
        meta["static_seq_buckets"] = list(bucketer.seq_buckets)

    return GauntletBridge.build_live_adapter(
        model_id=model_id,
        architecture_id=architecture_id,
        io_contract=io_contract,
        module=cpu_mod,
        device="cpu",
        batch_size=batch_size,
        generate_fn=_wrap_sync(generate_fn),
        score_choices_fn=_wrap_sync(score_choices_fn),
        predict_actions_fn=_wrap_sync(predict_actions_fn),
        predict_numeric_fn=_wrap_sync(predict_numeric_fn),
        ablate_fn=ablate_fn,
        stopping_diag_fn=stopping_diag_fn,
        training_metadata=meta,
    )


def estimate_tpu_hbm_budget(
    *,
    param_count: int,
    per_chip_batch: int = 16,
    seq_len: int = 256,
    hidden_dim: int = 512,
    n_layers: int = 8,
    optimizer: str = "adamw",
    precision: str = "bf16",
    mode: str = "sweep_8way",
) -> dict[str, Any]:
    """Conservatively estimate per-chip TPU v5e-8 HBM footprint against the 16 GB per-chip limit."""

    p = max(1, int(param_count))
    prec = str(precision).strip().lower()
    weight_b = 2 if prec in ("bf16", "bfloat16") else 4
    grad_b = 4 if prec in ("fp32", "float32") else 2
    opt_low = str(optimizer).strip().lower()
    opt_mult = 8 if "adam" in opt_low else 4  # FP32 m+v for AdamW

    weights_bytes = p * weight_b
    grads_bytes = p * grad_b
    opt_bytes = p * opt_mult
    act_bytes = int(max(1, per_chip_batch)) * int(max(1, seq_len)) * int(max(64, hidden_dim)) * int(max(1, n_layers)) * 12
    xla_buffer_overhead = int(1.5 * (1024 ** 3))
    total_bytes = weights_bytes + grads_bytes + opt_bytes + act_bytes + xla_buffer_overhead
    limit_bytes = int(TPU_V5E_8_SPEC.hbm_gb_per_chip * (1024 ** 3))
    gb = 1024 ** 3
    return {
        "schema": TPU_HBM_BUDGET_SCHEMA,
        "mode": TpuExecutionMode(str(mode)).value,
        "precision": prec,
        "optimizer": opt_low,
        "per_chip_limit_gb": TPU_V5E_8_SPEC.hbm_gb_per_chip,
        "weights_gb": round(weights_bytes / gb, 4),
        "grads_gb": round(grads_bytes / gb, 4),
        "optimizer_gb": round(opt_bytes / gb, 4),
        "activations_gb": round(act_bytes / gb, 4),
        "xla_headroom_gb": round(xla_buffer_overhead / gb, 4),
        "estimated_total_gb": round(total_bytes / gb, 4),
        "headroom_gb": round((limit_bytes - total_bytes) / gb, 4),
        "fits_16gb_hbm": total_bytes <= limit_bytes,
    }


def plan_tpu_v5e8_sessions(
    *,
    jobs: Sequence[Any],
    mode: str = "sweep_8way",
    seconds_per_update_by_group: Mapping[str, float] | None = None,
    default_seconds_per_update: float = 0.08,
    eval_seconds_by_group: Mapping[str, float] | None = None,
    default_eval_seconds: float = 30.0,
    xla_warmup_seconds_per_job: float = 45.0,
    checkpoint_seconds_per_job: float = 3.0,
    archive_overhead_seconds: float = 90.0,
    session_minutes: float = 540.0,
    reserve_minutes: float = 45.0,
    max_disk_bytes: int = 18 * 1024 * 1024 * 1024,
    disk_bytes_by_group: Mapping[str, int] | None = None,
    default_disk_bytes: int = 256 * 1024 * 1024,
) -> dict[str, Any]:
    """Forecast Kaggle TPU v5e-8 1-vs-N sessions across SWEEP_8WAY (8 parallel) or SPMD_8CHIP (1 global)."""

    mode_enum = TpuExecutionMode(str(mode))
    workers = TPU_V5E_8_SPEC.num_chips if mode_enum == TpuExecutionMode.SWEEP_8WAY else 1
    base = plan_notebook_sessions(
        jobs=jobs,
        seconds_per_update_by_group=seconds_per_update_by_group,
        default_seconds_per_update=float(default_seconds_per_update),
        eval_seconds_by_group=eval_seconds_by_group,
        default_eval_seconds=float(default_eval_seconds),
        init_seconds_per_job=float(xla_warmup_seconds_per_job),
        checkpoint_seconds_per_job=float(checkpoint_seconds_per_job),
        archive_overhead_seconds=float(archive_overhead_seconds),
        parallel_workers=workers,
        session_minutes=float(session_minutes),
        reserve_minutes=float(reserve_minutes),
        max_disk_bytes=int(max_disk_bytes),
        disk_bytes_by_group=disk_bytes_by_group,
        default_disk_bytes=int(default_disk_bytes),
    )
    return {
        **base,
        "schema": TPU_SESSION_PLAN_SCHEMA,
        "accelerator": TPU_V5E_8_SPEC.accelerator,
        "tpu_mode": mode_enum.value,
        "tpu_chips": TPU_V5E_8_SPEC.num_chips,
    }


__all__ = [
    "StaticShapeBucketer",
    "TPU_BF16_GATE_SCHEMA",
    "TPU_HBM_BUDGET_SCHEMA",
    "TPU_HONESTY_LIVE",
    "TPU_HONESTY_UNMEASURED",
    "TPU_HYGIENE_SCHEMA",
    "TPU_PREFLIGHT_SCHEMA",
    "TPU_RUNTIME_SCHEMA",
    "TPU_SESSION_PLAN_SCHEMA",
    "TPU_SWEEP_RECEIPT_SCHEMA",
    "TPU_U0000_GATE_SCHEMA",
    "TPU_V5E_8_SPEC",
    "TpuCampaignLauncher",
    "TpuExecutionMode",
    "TpuHardwareSpec",
    "TpuJobItem",
    "TpuStepEngine",
    "TpuWorkQueue",
    "XlaCompileGuard",
    "audit_tpu_xla_hygiene",
    "build_tpu_env",
    "build_tpu_gauntlet_adapter",
    "compute_spmd_batch_plan",
    "detect_tpu_runtime",
    "estimate_tpu_hbm_budget",
    "plan_tpu_v5e8_sessions",
    "run_tpu_u0000_preflight_gate",
    "save_portable_tpu_checkpoint",
    "shard_indices_for_ordinal",
    "tpu_mark_step",
    "validate_bf16_tpu_forward_backward",
    "verify_spmd_weight_parity",
]
