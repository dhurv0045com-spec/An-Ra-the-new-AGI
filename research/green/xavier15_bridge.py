"""ctypes C-ABI Bridge for Xavier 15 C17 (`xavier15.dll` / `libxavier15.so`).

Exposes:
  - Automatic `torch/lib` CUDA/cuBLAS/NVRTC dynamic loader path setup.
  - `NativeX15Lib` and RAII `X15NativeHandle` (`create_compact`, `create`, `load_x15m`,
    `save_x15m`, `forward_logits`, `score_candidate`, `export_params`, `import_params`).
  - Honest `HardwareAttestation` & `NativeProfileReceipt` helpers for Palantiri Level 10.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np
import torch

X15_BACKEND_SCALAR_REF = 0
X15_BACKEND_CPU_AVX2 = 1

_DLL_HANDLES: list[Any] = []


def _ensure_cuda_loader_path() -> None:
    try:
        tlib = Path(torch.__file__).resolve().parent / "lib"
        if tlib.is_dir():
            s = str(tlib)
            if sys.platform.startswith("win"):
                if hasattr(os, "add_dll_directory"):
                    _DLL_HANDLES.append(os.add_dll_directory(s))
                cur = os.environ.get("PATH", "")
                if s.lower() not in cur.lower():
                    os.environ["PATH"] = s + os.pathsep + cur
            else:
                cur = os.environ.get("LD_LIBRARY_PATH", "")
                if s not in cur:
                    os.environ["LD_LIBRARY_PATH"] = s + (os.pathsep + cur if cur else "")
    except Exception:
        pass


def x15_env() -> dict[str, str]:
    env = dict(os.environ)
    tlib = Path(torch.__file__).resolve().parent / "lib"
    if tlib.is_dir():
        key = "PATH" if sys.platform.startswith("win") else "LD_LIBRARY_PATH"
        env[key] = str(tlib) + (os.pathsep + env[key] if env.get(key) else "")
    return env


def default_x15_lib_path(build_dir: str | Path) -> Path:
    return Path(build_dir).resolve() / ("xavier15.dll" if sys.platform.startswith("win") else "libxavier15.so")


def x15_exe_path(build_dir: str | Path, stem: str = "xavier15") -> Path:
    return Path(build_dir).resolve() / (f"{stem}.exe" if sys.platform.startswith("win") else stem)


def parse_x15_selftest(line: str) -> dict[str, Any]:
    out: dict[str, Any] = {"raw": line.strip()}
    for k, v in re.findall(r"([a-z0-9_]+)=([^\s]+)", line):
        if v in ("PASS", "FAIL"):
            out[k] = v
        else:
            try:
                out[k] = int(v)
            except ValueError:
                try:
                    out[k] = float(v)
                except ValueError:
                    out[k] = v
    return out


class NativeX15Lib:
    """Thin ctypes wrapper around pure C17 `xavier15.dll` / `libxavier15.so`."""

    def __init__(self, lib_path: str | Path):
        _ensure_cuda_loader_path()
        self.path = Path(lib_path).resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"Xavier 15 native library not found: {self.path}")
        lib = ctypes.CDLL(str(self.path))
        self.lib = lib

        f32p = ctypes.POINTER(ctypes.c_float)
        i32p = ctypes.POINTER(ctypes.c_int)
        u8p = ctypes.POINTER(ctypes.c_ubyte)
        u64p = ctypes.POINTER(ctypes.c_ulonglong)

        lib.x15_api_backend_name.argtypes = [ctypes.c_int]
        lib.x15_api_backend_name.restype = ctypes.c_char_p
        lib.x15_api_cuda_caps.argtypes = [i32p, i32p, i32p, i32p, i32p, u64p, u64p]
        lib.x15_api_cuda_caps.restype = ctypes.c_int

        lib.x15_api_create_compact.argtypes = [ctypes.c_ulonglong]
        lib.x15_api_create_compact.restype = ctypes.c_void_p
        lib.x15_api_create.argtypes = [ctypes.c_int] * 11 + [ctypes.c_ulonglong]
        lib.x15_api_create.restype = ctypes.c_void_p
        lib.x15_api_load_x15m.argtypes = [ctypes.c_char_p]
        lib.x15_api_load_x15m.restype = ctypes.c_void_p
        lib.x15_api_save_x15m.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.x15_api_save_x15m.restype = ctypes.c_int
        lib.x15_api_destroy.argtypes = [ctypes.c_void_p]
        lib.x15_api_destroy.restype = None

        lib.x15_api_param_count.argtypes = [ctypes.c_void_p]
        lib.x15_api_param_count.restype = ctypes.c_int
        lib.x15_api_max_k.argtypes = [ctypes.c_void_p]
        lib.x15_api_max_k.restype = ctypes.c_int
        lib.x15_api_weight_hash.argtypes = [ctypes.c_void_p]
        lib.x15_api_weight_hash.restype = ctypes.c_ulonglong
        lib.x15_api_export_params.argtypes = [ctypes.c_void_p, f32p, ctypes.c_int]
        lib.x15_api_export_params.restype = ctypes.c_int
        lib.x15_api_import_params.argtypes = [ctypes.c_void_p, f32p, ctypes.c_int]
        lib.x15_api_import_params.restype = ctypes.c_int

        lib.x15_api_forward_logits.argtypes = [
            ctypes.c_void_p, i32p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            f32p, f32p, i32p, f32p,
        ]
        lib.x15_api_forward_logits.restype = ctypes.c_int

        lib.x15_api_score_candidate.argtypes = [
            ctypes.c_void_p, u8p, ctypes.c_int, u8p, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            f32p, i32p, f32p,
        ]
        lib.x15_api_score_candidate.restype = ctypes.c_float

        lib.x15_api_bench_forward_ms.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.x15_api_bench_forward_ms.restype = ctypes.c_double

    def backend_name(self, backend: int = X15_BACKEND_CPU_AVX2) -> str:
        return self.lib.x15_api_backend_name(int(backend)).decode("utf-8")

    def cuda_caps(self) -> dict[str, Any]:
        sm_maj = ctypes.c_int(0)
        sm_min = ctypes.c_int(0)
        fp16_tc = ctypes.c_int(0)
        bf16 = ctypes.c_int(0)
        fp4 = ctypes.c_int(0)
        vt = ctypes.c_ulonglong(0)
        vf = ctypes.c_ulonglong(0)
        avail = int(
            self.lib.x15_api_cuda_caps(
                ctypes.byref(sm_maj), ctypes.byref(sm_min),
                ctypes.byref(fp16_tc), ctypes.byref(bf16), ctypes.byref(fp4),
                ctypes.byref(vt), ctypes.byref(vf),
            )
        )
        return {
            "available": bool(avail),
            "sm": f"{sm_maj.value}{sm_min.value}" if avail else None,
            "sm_major": int(sm_maj.value),
            "sm_minor": int(sm_min.value),
            "supports_fp32": bool(avail),
            "supports_fp16_tc": bool(fp16_tc.value),
            "supports_bf16": bool(bf16.value),
            "supports_fp4": bool(fp4.value),
            "vram_total_bytes": int(vt.value),
            "vram_free_bytes": int(vf.value),
        }


class X15NativeHandle:
    """RAII Python wrapper for a pure C17 `X15Model` instance."""

    def __init__(self, lib: NativeX15Lib, handle: int, vocab_size: int = 260):
        self.lib = lib
        self.handle = handle
        self.vocab_size = int(vocab_size)
        self.max_k = int(lib.lib.x15_api_max_k(handle))

    @classmethod
    def create_compact(cls, lib: NativeX15Lib, *, seed: int = 15001) -> "X15NativeHandle":
        h = lib.lib.x15_api_create_compact(int(seed))
        if not h:
            raise RuntimeError("x15_api_create_compact returned null")
        return cls(lib, h, vocab_size=260)

    @classmethod
    def create(cls, lib: NativeX15Lib, cfg: Any, *, seed: int = 15001) -> "X15NativeHandle":
        h = lib.lib.x15_api_create(
            int(cfg.vocab_size), int(cfg.d_model), int(cfg.n_heads), int(cfg.window),
            int(cfg.n_kv_heads), int(cfg.d_kv), int(cfg.n_experts), int(cfg.d_ff),
            int(cfg.conv_groups), int(cfg.max_thought_steps), int(cfg.max_seq),
            int(seed),
        )
        if not h:
            raise RuntimeError("x15_api_create returned null")
        return cls(lib, h, vocab_size=int(cfg.vocab_size))

    @classmethod
    def load_x15m(cls, lib: NativeX15Lib, path: str | Path, *, vocab_size: int = 260) -> "X15NativeHandle":
        h = lib.lib.x15_api_load_x15m(str(Path(path).resolve()).encode("utf-8"))
        if not h:
            raise RuntimeError(f"x15_api_load_x15m failed for {path}")
        return cls(lib, h, vocab_size=vocab_size)

    def __del__(self) -> None:
        h = getattr(self, "handle", None)
        lib = getattr(self, "lib", None)
        if h and lib:
            lib.lib.x15_api_destroy(h)
            self.handle = None

    def save_x15m(self, path: str | Path) -> None:
        rc = self.lib.lib.x15_api_save_x15m(self.handle, str(Path(path).resolve()).encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"x15_api_save_x15m failed with code {rc}")

    def param_count(self) -> int:
        return int(self.lib.lib.x15_api_param_count(self.handle))

    def weight_hash(self) -> int:
        return int(self.lib.lib.x15_api_weight_hash(self.handle))

    def export_params(self) -> np.ndarray:
        n = self.param_count()
        buf = np.empty(n, dtype=np.float32)
        rc = self.lib.lib.x15_api_export_params(
            self.handle, buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n
        )
        if rc != 0:
            raise RuntimeError(f"x15_api_export_params failed with code {rc}")
        return buf

    def import_params(self, arr: np.ndarray) -> None:
        c = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
        rc = self.lib.lib.x15_api_import_params(
            self.handle, c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), int(c.size)
        )
        if rc != 0:
            raise RuntimeError(f"x15_api_import_params failed with code {rc}")

    def forward_logits(
        self,
        tokens: np.ndarray,
        *,
        max_k: int | None = None,
        ablation_mode: int = 0,
        backend: int = X15_BACKEND_CPU_AVX2,
    ) -> tuple[np.ndarray, np.ndarray, int, float]:
        tok = np.ascontiguousarray(tokens, dtype=np.int32).reshape(-1)
        T = int(tok.size)
        logits = np.empty((T, self.vocab_size), dtype=np.float32)
        conf = np.empty(T, dtype=np.float32)
        st_exec = ctypes.c_int(0)
        exp_k = ctypes.c_float(0.0)
        rc = self.lib.lib.x15_api_forward_logits(
            self.handle,
            tok.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            T,
            int(self.max_k if max_k is None else max_k),
            int(ablation_mode),
            int(backend),
            logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            conf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(st_exec),
            ctypes.byref(exp_k),
        )
        if rc != 0:
            raise RuntimeError(f"x15_api_forward_logits failed with code {rc}")
        return logits, conf, int(st_exec.value), float(exp_k.value)

    def score_candidate(
        self,
        prompt: str,
        candidate: str,
        *,
        max_k: int | None = None,
        ablation_mode: int = 0,
        backend: int = X15_BACKEND_CPU_AVX2,
    ) -> tuple[float, float, int, float]:
        pb = np.frombuffer(prompt.encode("utf-8", errors="replace"), dtype=np.uint8)
        cb = np.frombuffer(candidate.encode("utf-8", errors="replace"), dtype=np.uint8)
        if len(pb) == 0:
            pb = np.array([32], dtype=np.uint8)
        if len(cb) == 0:
            cb = np.array([32], dtype=np.uint8)
        cf = ctypes.c_float(0.0)
        st_exec = ctypes.c_int(0)
        ek = ctypes.c_float(0.0)
        sc = self.lib.lib.x15_api_score_candidate(
            self.handle,
            pb.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)), len(pb),
            cb.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)), len(cb),
            int(self.max_k if max_k is None else max_k),
            int(ablation_mode),
            int(backend),
            ctypes.byref(cf), ctypes.byref(st_exec), ctypes.byref(ek),
        )
        return float(sc), float(cf.value), int(st_exec.value), float(ek.value)

    def bench_forward_ms(self, T: int, reps: int = 5, *, backend: int = X15_BACKEND_CPU_AVX2) -> float:
        return float(self.lib.lib.x15_api_bench_forward_ms(self.handle, int(T), int(reps), int(backend)))
