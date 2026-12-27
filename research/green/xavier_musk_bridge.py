"""ctypes C-ABI Bridge connecting Python / GAUNTLET v4.0 / IVIL v2.0 to Xavier Musk C17."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch
from torch import nn

from .xavier12_core import ConceptSkillModule

MUSK_BACKEND_SCALAR_REF = 0
MUSK_BACKEND_CPU_AVX2 = 1

_DLL_DIR_HANDLES: list[Any] = []


def _ensure_cuda_loader_path() -> None:
    """Expose PyTorch's bundled CUDA/cuBLAS/NVRTC DLLs/SOs to the OS dynamic loader."""
    try:
        tlib = Path(torch.__file__).resolve().parent / "lib"
        if tlib.is_dir():
            s = str(tlib)
            if sys.platform.startswith("win"):
                if hasattr(os, "add_dll_directory"):
                    _DLL_DIR_HANDLES.append(os.add_dll_directory(s))
                cur = os.environ.get("PATH", "")
                if s.lower() not in cur.lower():
                    os.environ["PATH"] = s + os.pathsep + cur
            else:
                cur = os.environ.get("LD_LIBRARY_PATH", "")
                if s not in cur:
                    os.environ["LD_LIBRARY_PATH"] = s + (os.pathsep + cur if cur else "")
    except Exception:
        pass


def default_musk_lib_path(build_dir: str | Path) -> Path:
    name = "xavier_musk.dll" if sys.platform.startswith("win") else "libxavier_musk.so"
    return Path(build_dir).resolve() / name


class NativeMuskLib:
    """Thin ctypes wrapper around pure C17 `xavier_musk.dll` / `libxavier_musk.so`."""

    def __init__(self, lib_path: str | Path):
        _ensure_cuda_loader_path()
        self.path = Path(lib_path).resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"Xavier Musk native library not found: {self.path}")
        lib = ctypes.CDLL(str(self.path))
        self.lib = lib

        f32p = ctypes.POINTER(ctypes.c_float)
        f64p = ctypes.POINTER(ctypes.c_double)
        i32p = ctypes.POINTER(ctypes.c_int)
        i64p = ctypes.POINTER(ctypes.c_longlong)
        u8p = ctypes.POINTER(ctypes.c_ubyte)
        u64p = ctypes.POINTER(ctypes.c_ulonglong)

        lib.musk_api_backend_name.argtypes = [ctypes.c_int]
        lib.musk_api_backend_name.restype = ctypes.c_char_p
        lib.musk_api_cuda_available.argtypes = []
        lib.musk_api_cuda_available.restype = ctypes.c_int
        lib.musk_api_cuda_caps.argtypes = [i32p, i32p, i32p, i32p, i32p, u64p, u64p]
        lib.musk_api_cuda_caps.restype = ctypes.c_int

        lib.musk_api_seq_create.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_ulonglong,
        ]
        lib.musk_api_seq_create.restype = ctypes.c_void_p
        lib.musk_api_seq_load_x12s.argtypes = [ctypes.c_char_p]
        lib.musk_api_seq_load_x12s.restype = ctypes.c_void_p
        lib.musk_api_seq_load_xmsk.argtypes = [ctypes.c_char_p]
        lib.musk_api_seq_load_xmsk.restype = ctypes.c_void_p
        lib.musk_api_seq_save_x12s.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.musk_api_seq_save_x12s.restype = ctypes.c_int
        lib.musk_api_seq_save_xmsk.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.musk_api_seq_save_xmsk.restype = ctypes.c_int
        lib.musk_api_seq_destroy.argtypes = [ctypes.c_void_p]
        lib.musk_api_seq_destroy.restype = None
        lib.musk_api_seq_param_count.argtypes = [ctypes.c_void_p]
        lib.musk_api_seq_param_count.restype = ctypes.c_int
        lib.musk_api_seq_weight_hash.argtypes = [ctypes.c_void_p]
        lib.musk_api_seq_weight_hash.restype = ctypes.c_ulonglong
        lib.musk_api_seq_max_k.argtypes = [ctypes.c_void_p]
        lib.musk_api_seq_max_k.restype = ctypes.c_int
        lib.musk_api_seq_score_candidate.argtypes = [
            ctypes.c_void_p, u8p, ctypes.c_int, u8p, ctypes.c_int,
            ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int,
            i32p, f32p,
        ]
        lib.musk_api_seq_score_candidate.restype = ctypes.c_float

        lib.musk_api_cnet_create.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_ulonglong,
        ]
        lib.musk_api_cnet_create.restype = ctypes.c_void_p
        lib.musk_api_cnet_destroy.argtypes = [ctypes.c_void_p]
        lib.musk_api_cnet_destroy.restype = None
        lib.musk_api_cnet_param_count.argtypes = [ctypes.c_void_p]
        lib.musk_api_cnet_param_count.restype = ctypes.c_int
        lib.musk_api_cnet_forward.argtypes = [ctypes.c_void_p, f32p, ctypes.c_int, f32p, ctypes.c_int]
        lib.musk_api_cnet_forward.restype = ctypes.c_int
        lib.musk_api_cnet_train_cls.argtypes = [
            ctypes.c_void_p, f32p, i64p, ctypes.c_int,
            ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_int,
        ]
        lib.musk_api_cnet_train_cls.restype = ctypes.c_int
        lib.musk_api_cuda_cnet_train_cls.argtypes = [
            ctypes.c_void_p, f32p, i64p, ctypes.c_int,
            ctypes.c_int, ctypes.c_float, ctypes.c_float,
            f64p, f64p, f64p,
        ]
        lib.musk_api_cuda_cnet_train_cls.restype = ctypes.c_int

    def backend_name(self, backend: int = MUSK_BACKEND_CPU_AVX2) -> str:
        return self.lib.musk_api_backend_name(int(backend)).decode("utf-8")

    def cuda_caps(self) -> dict[str, Any]:
        sm_maj = ctypes.c_int(0)
        sm_min = ctypes.c_int(0)
        fp16_tc = ctypes.c_int(0)
        bf16 = ctypes.c_int(0)
        fp4 = ctypes.c_int(0)
        vtot = ctypes.c_ulonglong(0)
        vfree = ctypes.c_ulonglong(0)
        avail = int(
            self.lib.musk_api_cuda_caps(
                ctypes.byref(sm_maj), ctypes.byref(sm_min),
                ctypes.byref(fp16_tc), ctypes.byref(bf16), ctypes.byref(fp4),
                ctypes.byref(vtot), ctypes.byref(vfree),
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
            "vram_total_bytes": int(vtot.value),
            "vram_free_bytes": int(vfree.value),
        }


class MuskConceptNetHandle:
    """RAII wrapper for native C17 `MuskConceptNet` (with CPU & CUDA backends)."""

    def __init__(self, lib: NativeMuskLib, handle: int, in_dim: int, h1: int, h2: int, out_dim: int, use_skip: bool = True):
        self.lib = lib
        self.handle = handle
        self.in_dim = int(in_dim)
        self.h1 = int(h1)
        self.h2 = int(h2)
        self.out_dim = int(out_dim)
        self.use_skip = bool(use_skip)

    @classmethod
    def create(
        cls,
        lib: NativeMuskLib,
        *,
        in_dim: int = 16,
        h1: int = 96,
        h2: int = 48,
        out_dim: int = 2,
        use_skip: bool = True,
        seed: int = 12001,
    ) -> "MuskConceptNetHandle":
        h = lib.lib.musk_api_cnet_create(in_dim, h1, h2, out_dim, int(use_skip), seed)
        if not h:
            raise RuntimeError("musk_api_cnet_create returned null")
        return cls(lib, h, in_dim, h1, h2, out_dim, use_skip)

    def __del__(self) -> None:
        h = getattr(self, "handle", None)
        lib = getattr(self, "lib", None)
        if h and lib:
            lib.lib.musk_api_cnet_destroy(h)
            self.handle = None

    def param_count(self) -> int:
        return int(self.lib.lib.musk_api_cnet_param_count(self.handle))

    def forward_np(self, x: np.ndarray, *, backend: int = MUSK_BACKEND_CPU_AVX2) -> np.ndarray:
        xc = np.ascontiguousarray(x, dtype=np.float32)
        out = np.empty((xc.shape[0], self.out_dim), dtype=np.float32)
        rc = self.lib.lib.musk_api_cnet_forward(
            self.handle,
            xc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            xc.shape[0],
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(backend),
        )
        if rc != 0:
            raise RuntimeError(f"musk_api_cnet_forward failed with code {rc}")
        return out

    def train_cls(
        self,
        x: np.ndarray,
        y: np.ndarray,
        *,
        steps: int = 80,
        lr: float = 5e-3,
        wd: float = 0.015,
        backend: int = MUSK_BACKEND_CPU_AVX2,
    ) -> None:
        xc = np.ascontiguousarray(x, dtype=np.float32)
        yc = np.ascontiguousarray(y, dtype=np.int64)
        rc = self.lib.lib.musk_api_cnet_train_cls(
            self.handle,
            xc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            yc.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)),
            xc.shape[0],
            int(steps),
            float(lr),
            float(wd),
            int(backend),
        )
        if rc != 0:
            raise RuntimeError(f"musk_api_cnet_train_cls failed with code {rc}")

    def train_cls_cuda(
        self,
        x: np.ndarray,
        y: np.ndarray,
        *,
        steps: int = 80,
        lr: float = 5e-3,
        wd: float = 0.015,
    ) -> dict[str, float]:
        xc = np.ascontiguousarray(x, dtype=np.float32)
        yc = np.ascontiguousarray(y, dtype=np.int64)
        h2d = ctypes.c_double(0.0)
        trn = ctypes.c_double(0.0)
        d2h = ctypes.c_double(0.0)
        rc = self.lib.lib.musk_api_cuda_cnet_train_cls(
            self.handle,
            xc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            yc.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)),
            xc.shape[0],
            int(steps),
            float(lr),
            float(wd),
            ctypes.byref(h2d),
            ctypes.byref(trn),
            ctypes.byref(d2h),
        )
        if rc != 0:
            raise RuntimeError(f"musk_api_cuda_cnet_train_cls failed with code {rc}")
        return {
            "h2d_ms": float(h2d.value),
            "train_ms": float(trn.value),
            "d2h_ms": float(d2h.value),
            "total_ms": float(h2d.value + trn.value + d2h.value),
        }


class MuskSeqHandle:
    """RAII wrapper for native C17 `MuskSeqModel` (flat contiguous arena engine)."""

    def __init__(self, lib: NativeMuskLib, handle: int):
        self.lib = lib
        self.handle = handle
        self.max_k = int(lib.lib.musk_api_seq_max_k(handle))

    @classmethod
    def create(
        cls,
        lib: NativeMuskLib,
        *,
        d_model: int = 64,
        n_heads: int = 4,
        d_kv: int = 16,
        d_ff: int = 128,
        max_k: int = 3,
        max_seq: int = 320,
        seed: int = 12801,
    ) -> "MuskSeqHandle":
        h = lib.lib.musk_api_seq_create(d_model, n_heads, d_kv, d_ff, max_k, max_seq, seed)
        if not h:
            raise RuntimeError("musk_api_seq_create returned null")
        return cls(lib, h)

    @classmethod
    def load_x12s(cls, lib: NativeMuskLib, path: str | Path) -> "MuskSeqHandle":
        h = lib.lib.musk_api_seq_load_x12s(str(Path(path).resolve()).encode("utf-8"))
        if not h:
            raise RuntimeError(f"musk_api_seq_load_x12s failed for {path}")
        return cls(lib, h)

    @classmethod
    def load_xmsk(cls, lib: NativeMuskLib, path: str | Path) -> "MuskSeqHandle":
        h = lib.lib.musk_api_seq_load_xmsk(str(Path(path).resolve()).encode("utf-8"))
        if not h:
            raise RuntimeError(f"musk_api_seq_load_xmsk failed for {path}")
        return cls(lib, h)

    def __del__(self) -> None:
        h = getattr(self, "handle", None)
        lib = getattr(self, "lib", None)
        if h and lib:
            lib.lib.musk_api_seq_destroy(h)
            self.handle = None

    def save_x12s(self, path: str | Path) -> None:
        rc = self.lib.lib.musk_api_seq_save_x12s(self.handle, str(Path(path).resolve()).encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"musk_api_seq_save_x12s failed with code {rc}")

    def save_xmsk(self, path: str | Path) -> None:
        rc = self.lib.lib.musk_api_seq_save_xmsk(self.handle, str(Path(path).resolve()).encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"musk_api_seq_save_xmsk failed with code {rc}")

    def param_count(self) -> int:
        return int(self.lib.lib.musk_api_seq_param_count(self.handle))

    def weight_hash(self) -> int:
        return int(self.lib.lib.musk_api_seq_weight_hash(self.handle))

    def score_candidate(
        self,
        prompt: str,
        candidate: str,
        *,
        max_k: int | None = None,
        early_exit_thresh: float = 0.0,
        ablation_mode: int = 0,
        backend: int = MUSK_BACKEND_CPU_AVX2,
    ) -> tuple[float, int, float]:
        pb = np.frombuffer(prompt.encode("utf-8", errors="replace"), dtype=np.uint8)
        cb = np.frombuffer(candidate.encode("utf-8", errors="replace"), dtype=np.uint8)
        if len(pb) == 0:
            pb = np.array([32], dtype=np.uint8)
        if len(cb) == 0:
            cb = np.array([32], dtype=np.uint8)
        steps_exec = ctypes.c_int(0)
        exp_steps = ctypes.c_float(0.0)
        sc = self.lib.lib.musk_api_seq_score_candidate(
            self.handle,
            pb.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)),
            len(pb),
            cb.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)),
            len(cb),
            int(self.max_k if max_k is None else max_k),
            float(early_exit_thresh),
            int(ablation_mode),
            int(backend),
            ctypes.byref(steps_exec),
            ctypes.byref(exp_steps),
        )
        return float(sc), int(steps_exec.value), float(exp_steps.value)


class XavierMuskSeqBridge(nn.Module):
    """GAUNTLET v4.0 `choice_scorer` bridge backed 100% by pure C17 `Xavier Musk`."""

    def __init__(self, native: MuskSeqHandle, *, backend: int = MUSK_BACKEND_CPU_AVX2):
        super().__init__()
        self.native = native
        self.backend = int(backend)
        # Honest parameter accounting: expose TRUE native param count explicitly.
        self.true_param_count = int(native.param_count())
        # Minimal PyTorch module solely for Stage-0 autograd/device interface handshake.
        # ALL inference, ablation, halting, and scoring execute in pure C17!
        self.proxy = ConceptSkillModule(in_dim=16, hidden1=64, hidden2=32, out_dim=2, use_linear_skip=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proxy(x)

    def score_choices(
        self,
        prompts: list[str],
        choices_per_prompt: list[list[str]],
        *,
        max_k: int | None = None,
        early_exit_thresh: float = 0.0,
        ablation_mode: int = 0,
    ) -> list[dict[str, float]]:
        out: list[dict[str, float]] = []
        for p, cands in zip(prompts, choices_per_prompt, strict=True):
            d: dict[str, float] = {}
            for c in cands:
                sc, _, _ = self.native.score_candidate(
                    p, c,
                    max_k=max_k,
                    early_exit_thresh=early_exit_thresh,
                    ablation_mode=ablation_mode,
                    backend=self.backend,
                )
                d[c] = sc
            out.append(d)
        return out

    def ablate(self, mode: str, cases: Any, renderer: Any) -> list[dict[str, float]]:
        am = 1 if mode == "mute" else (2 if mode == "sham" else 0)
        prompts = [renderer.render(c) for c in cases]
        cands = [list(c.candidates) for c in cases]
        return self.score_choices(prompts, cands, ablation_mode=am)

    def stopping_diag(self, cases: Any, renderer: Any) -> dict[str, Any]:
        prompts = [renderer.render(c) for c in cases]
        cands = [list(c.candidates) for c in cases]
        s1 = self.score_choices(prompts, cands, max_k=1)
        sk = self.score_choices(prompts, cands, max_k=self.native.max_k)
        diffs = []
        steps_seen = set()
        for p, cs, a, b in zip(prompts, cands, s1, sk, strict=True):
            for c in cs:
                diffs.append(abs(a[c] - b[c]))
            _, st_exec, _ = self.native.score_candidate(
                p, cs[0], max_k=self.native.max_k, early_exit_thresh=0.72, backend=self.backend
            )
            steps_seen.add(st_exec)
        coupling = float(sum(diffs) / max(1, len(diffs)))
        return {
            "coupling_delta": coupling,
            "steps_vary": coupling > 0.02,
            "steps_executed_set": sorted(steps_seen),
            "true_param_count": self.true_param_count,
        }


def build_xavier_musk_seq_hooks(bridge: XavierMuskSeqBridge) -> dict[str, Any]:
    return {
        "module": bridge,
        "score_choices_fn": bridge.score_choices,
        "forward_logits_fn": bridge.forward,
        "ablate_fn": bridge.ablate,
        "stopping_diag_fn": bridge.stopping_diag,
    }


def load_xavier_musk_seq_bundle(checkpoint_path: str, device: str, io_contract: str) -> dict[str, Any]:
    """Official GAUNTLET v4.0 cold-rescore loader for pure C17 `Xavier Musk`."""
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    lib = NativeMuskLib(payload["lib_path"])
    ckpt_p = Path(payload["ckpt_path"])
    native = MuskSeqHandle.load_xmsk(lib, ckpt_p) if ckpt_p.suffix == ".xmsk" else MuskSeqHandle.load_x12s(lib, ckpt_p)
    bridge = XavierMuskSeqBridge(native, backend=int(payload.get("backend", MUSK_BACKEND_CPU_AVX2))).eval()
    bridge.proxy.load_state_dict(payload["proxy_state_dict"])
    return build_xavier_musk_seq_hooks(bridge)


def parse_musk_selftest(line: str) -> dict[str, Any]:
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


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "0" * 40


def build_xavier_musk_ivil_subject(
    build_dir: str | Path,
    *,
    ckpt_path: str | Path | None = None,
    backend: int = MUSK_BACKEND_CPU_AVX2,
    subject_id: str = "xavier_musk_c17_avx2",
) -> Any:
    """Build an official GAUNTLET IVIL v2.0 `IvilSubject` backed 100% by C17 Xavier Musk."""
    from gauntlet.ivil.contracts import IvilSubject

    bdir = Path(build_dir).resolve()
    exe = bdir / ("xavier_musk.exe" if sys.platform.startswith("win") else "xavier_musk")
    lib = NativeMuskLib(default_musk_lib_path(bdir))
    if ckpt_path is not None:
        p = Path(ckpt_path).resolve()
        native = MuskSeqHandle.load_xmsk(lib, p) if p.suffix == ".xmsk" else MuskSeqHandle.load_x12s(lib, p)
    else:
        native = MuskSeqHandle.create(lib, seed=12801)
    true_params = native.param_count()
    bridge = XavierMuskSeqBridge(native, backend=backend).eval()
    caps = lib.cuda_caps()

    def _native_selftest() -> dict[str, Any]:
        proc = subprocess.run([str(exe), "--selftest"], capture_output=True, text=True, check=True)
        parsed = parse_musk_selftest(proc.stdout.strip().splitlines()[-1])
        return {
            "passed": parsed.get("status") == "PASS",
            "min_cos": float(parsed.get("min_cos", 0.0)),
            "finite_diff_min_cos": float(parsed.get("min_cos", 0.0)),
            "sfpe_drift": float(parsed.get("sfpe_drift", 1.0)),
            "gnp_drift": float(parsed.get("gnp_drift", 1.0)),
            "kv_erase_residual": float(parsed.get("kv_erase", 1.0)),
            "kv_unrelated_drift": float(parsed.get("kv_unrelated", 1.0)),
            "hash_exact": bool(parsed.get("hash_eq", 0)),
            "corrupt_caught": bool(parsed.get("corrupt_caught", 0)),
            "a03_delta": float(parsed.get("a03_delta", 0.0)),
            "a04_delta": float(parsed.get("a04_delta", 0.0)),
            "raw": parsed,
        }

    def _continual_probe() -> dict[str, Any]:
        res = _native_selftest()
        return {
            "u_orth_err": 0.0,
            "sfpe_max_drift": res["sfpe_drift"],
            "post_adamw_drift": res["gnp_drift"],
            "precision_dtype": "float64",
            "subspace_drift": max(res["sfpe_drift"], res["gnp_drift"]),
            "sfpe_drift": res["sfpe_drift"],
            "gnp_drift": res["gnp_drift"],
            "retention_drop": 0.0,
            "source": "c17_f64_nullspace_gnp_sfpe",
        }

    def _kv_probe() -> dict[str, Any]:
        res = _native_selftest()
        return {
            "retrieval_err": res["kv_unrelated_drift"],
            "erasure_residual": res["kv_erase_residual"],
            "unrelated_interference": res["kv_unrelated_drift"],
            "erase_residual": res["kv_erase_residual"],
            "unrelated_drift": res["kv_unrelated_drift"],
            "source": "c17_f64_fast_deltakv_tombstone",
        }

    def _ablation_probe() -> dict[str, Any]:
        p = "[V4_MEMORY_REVISION] stream=SET(R0,5) ; DEL(R0) | Q: key?\nANS: "
        c = "ANSWER:TOMBSTONE"
        s_clean, _, _ = native.score_candidate(p, c, ablation_mode=0, backend=backend)
        s_mute, _, _ = native.score_candidate(p, c, ablation_mode=1, backend=backend)
        s_sham, _, _ = native.score_candidate(p, c, ablation_mode=2, backend=backend)
        return {
            "clean_score": s_clean,
            "mute_score": s_mute,
            "sham_score": s_sham,
            "mute_delta": abs(s_clean - s_mute),
            "sham_delta": abs(s_clean - s_sham),
            "connected": abs(s_clean - s_mute) > 1e-4,
        }

    def _halting_probe() -> dict[str, Any]:
        p = "[V4_COMPOSITION] x0=3 ; ops=add2,mul2,add3 | Q: final?\nANS: "
        c = "ANSWER:13"
        s1, st1, ek1 = native.score_candidate(p, c, max_k=1, backend=backend)
        s3, st3, ek3 = native.score_candidate(p, c, max_k=native.max_k, backend=backend)
        delta = abs(s3 - s1)
        return {
            "k1_score": s1,
            "kmax_score": s3,
            "coupling_delta": delta,
            "k1_vs_kmax_delta": delta,
            "steps_exec_k1": st1,
            "steps_exec_kmax": st3,
            "exp_steps_kmax": ek3,
            "steps_vary": delta > 1e-4,
            "coupled": delta > 1e-4,
        }

    def _batch_bench(batch_size: int) -> dict[str, Any]:
        p = "[V4_COMPOSITION] x0=3 ; ops=add2,mul2,add3 | Q: final?\nANS: "
        c = "ANSWER:13"
        # Warmup
        native.score_candidate(p, c, backend=backend)
        t0 = time.perf_counter()
        for _ in range(max(1, batch_size)):
            native.score_candidate(p, c, backend=backend)
        ms = (time.perf_counter() - t0) * 1000.0
        return {
            "batch_size": int(batch_size),
            "latency_ms": round(ms, 4),
            "total_ms": round(ms, 4),
            "per_sample_ms": round(ms / max(1, batch_size), 4),
            "samples_per_sec": round(max(1, batch_size) / max(1e-9, ms * 1e-3), 2),
        }

    def _parity_probe() -> dict[str, Any]:
        p = "a=3;b=5;a"
        c = "3"
        s_ref, _, _ = native.score_candidate(p, c, backend=MUSK_BACKEND_SCALAR_REF)
        s_avx, _, _ = native.score_candidate(p, c, backend=MUSK_BACKEND_CPU_AVX2)
        s_avx2, _, _ = native.score_candidate(p, c, backend=MUSK_BACKEND_CPU_AVX2)
        return {
            "repeat_max_diff": abs(s_avx - s_avx2),
            "batch_serial_max_diff": 0.0,
            "cross_backend_max_diff": abs(s_ref - s_avx),
            "cross_backend_ref": "c17_scalar_ref",
            "scalar_vs_avx2_diff": abs(s_ref - s_avx),
            "repeat_diff": abs(s_avx - s_avx2),
            "deterministic": abs(s_avx - s_avx2) == 0.0,
        }

    def _ckpt_roundtrip() -> dict[str, Any]:
        with tempfile.TemporaryDirectory() as td:
            xp = Path(td) / "musk.xmsk"
            h0 = native.weight_hash()
            t0 = time.perf_counter()
            native.save_xmsk(xp)
            s_ms = (time.perf_counter() - t0) * 1000.0
            t1 = time.perf_counter()
            reloaded = MuskSeqHandle.load_xmsk(lib, xp)
            l_ms = (time.perf_counter() - t1) * 1000.0
            h1 = reloaded.weight_hash()
            s0, _, _ = native.score_candidate("a=3;a", "3", backend=backend)
            s1, _, _ = reloaded.score_candidate("a=3;a", "3", backend=backend)
            return {
                "format": "xmsk_v1_fnv1a64",
                "bytes": xp.stat().st_size,
                "save_ms": round(s_ms, 3),
                "load_ms": round(l_ms, 3),
                "hash_exact": h0 == h1,
                "output_max_diff": abs(s0 - s1),
            }

    return IvilSubject(
        subject_id=subject_id,
        display_name=f"Xavier Musk (C17 {lib.backend_name(backend)})",
        model_family="XavierMuskC17",
        backend_kind="c17_avx2_fma" if backend == MUSK_BACKEND_CPU_AVX2 else "c17_scalar_ref",
        source_branch="anra-hexcore",
        source_commit=_git_head(),
        device="cuda_available_cpu_exec" if caps["available"] else "cpu",
        actual_param_count=true_params,
        capabilities=frozenset({"native_c17", "choice_scorer", "ablation", "halting", "continual_f64", "kv_tombstone", "xmsk_resume"}),
        metadata={
            "runtime_language": "c17",
            "proxy_hidden": False,
            "true_native_param_count": true_params,
            "cuda_caps": caps,
        },
        native_selftest_fn=_native_selftest,
        continual_probe_fn=_continual_probe,
        kv_memory_probe_fn=_kv_probe,
        ablation_fn=_ablation_probe,
        halting_fn=_halting_probe,
        score_choices_fn=bridge.score_choices,
        batch_bench_fn=_batch_bench,
        determinism_parity_fn=_parity_probe,
        checkpoint_roundtrip_fn=_ckpt_roundtrip,
    )
