"""ctypes C-ABI Bridge connecting Python / GAUNTLET v4.0 to native C++20 Xavier 12."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .xavier12_core import ConceptSkillModule


class NativeXavier12Lib:
    """Thin ctypes wrapper around `xavier12_cpp.dll` / `libxavier12_cpp.so`."""

    def __init__(self, dll_path: str | Path):
        self.path = Path(dll_path).resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f"native library not found: {self.path}")
        lib = ctypes.CDLL(str(self.path))
        self.lib = lib

        f32p = ctypes.POINTER(ctypes.c_float)
        i64p = ctypes.POINTER(ctypes.c_longlong)

        lib.x12_simd_name.argtypes = []
        lib.x12_simd_name.restype = ctypes.c_char_p

        lib.x12_net_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_ulonglong]
        lib.x12_net_create.restype = ctypes.c_void_p

        lib.x12_net_destroy.argtypes = [ctypes.c_void_p]
        lib.x12_net_destroy.restype = None

        lib.x12_net_param_count.argtypes = [ctypes.c_void_p]
        lib.x12_net_param_count.restype = ctypes.c_int

        lib.x12_net_forward.argtypes = [ctypes.c_void_p, f32p, ctypes.c_int, f32p]
        lib.x12_net_forward.restype = None

        lib.x12_net_train_cls.argtypes = [
            ctypes.c_void_p, f32p, i64p, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_ulonglong,
        ]
        lib.x12_net_train_cls.restype = None

        lib.x12_net_import_weights.argtypes = [ctypes.c_void_p, f32p, f32p, f32p, f32p, f32p, f32p, f32p, f32p]
        lib.x12_net_import_weights.restype = None

        lib.x12_net_export_weights.argtypes = [ctypes.c_void_p, f32p, f32p, f32p, f32p, f32p, f32p, f32p, f32p]
        lib.x12_net_export_weights.restype = None

        lib.x12_net_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.x12_net_save.restype = ctypes.c_int

        lib.x12_net_load.argtypes = [ctypes.c_char_p]
        lib.x12_net_load.restype = ctypes.c_void_p

    @property
    def simd_name(self) -> str:
        return self.lib.x12_simd_name().decode("utf-8")


class NativeConceptNetHandle:
    """RAII Python wrapper for a native C++ `ConceptSkillNet` instance."""

    def __init__(self, lib: NativeXavier12Lib, handle: int, in_dim: int, h1: int, h2: int, out_dim: int, use_skip: bool = True):
        self.lib = lib
        self.handle = handle
        self.in_dim = int(in_dim)
        self.h1 = int(h1)
        self.h2 = int(h2)
        self.out_dim = int(out_dim)
        self.use_skip = bool(use_skip)

    @classmethod
    def create(cls, lib: NativeXavier12Lib, *, in_dim: int = 16, h1: int = 96, h2: int = 48, out_dim: int = 2, use_skip: bool = True, seed: int = 12001):
        h = lib.lib.x12_net_create(in_dim, h1, h2, out_dim, int(use_skip), seed)
        if not h:
            raise RuntimeError("x12_net_create returned null")
        return cls(lib, h, in_dim, h1, h2, out_dim, use_skip)

    def __del__(self):
        h = getattr(self, "handle", None)
        lib = getattr(self, "lib", None)
        if h and lib:
            lib.lib.x12_net_destroy(h)
            self.handle = None

    def param_count(self) -> int:
        return int(self.lib.lib.x12_net_param_count(self.handle))

    def forward_np(self, x: np.ndarray) -> np.ndarray:
        xc = np.ascontiguousarray(x, dtype=np.float32)
        out = np.empty((xc.shape[0], self.out_dim), dtype=np.float32)
        self.lib.lib.x12_net_forward(
            self.handle,
            xc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            xc.shape[0],
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        return out

    def train_cls(self, x: np.ndarray, y: np.ndarray, *, steps: int = 40, lr: float = 5e-3, wd: float = 0.015, label_smoothing: float = 0.0, seed: int = 12001) -> None:
        xc = np.ascontiguousarray(x, dtype=np.float32)
        yc = np.ascontiguousarray(y, dtype=np.int64)
        self.lib.lib.x12_net_train_cls(
            self.handle,
            xc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            yc.ctypes.data_as(ctypes.POINTER(ctypes.c_longlong)),
            xc.shape[0],
            steps,
            lr,
            wd,
            label_smoothing,
            seed,
        )

    def import_from_torch(self, mod: ConceptSkillModule) -> None:
        def _arr(t: torch.Tensor) -> np.ndarray:
            return np.ascontiguousarray(t.detach().cpu().float().numpy(), dtype=np.float32)

        def _ptr(a: np.ndarray):
            return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        fc1_w, fc1_b = _arr(mod.fc1.weight), _arr(mod.fc1.bias)
        fc2_w, fc2_b = _arr(mod.fc2.weight), _arr(mod.fc2.bias)
        fc3_w, fc3_b = _arr(mod.fc3.weight), _arr(mod.fc3.bias)
        if mod.skip is not None:
            sk_w, sk_b = _arr(mod.skip.weight), _arr(mod.skip.bias)
            swp, sbp = _ptr(sk_w), _ptr(sk_b)
        else:
            swp, sbp = None, None
        self.lib.lib.x12_net_import_weights(
            self.handle, _ptr(fc1_w), _ptr(fc1_b), _ptr(fc2_w), _ptr(fc2_b), _ptr(fc3_w), _ptr(fc3_b), swp, sbp
        )

    def export_to_torch(self, mod: ConceptSkillModule) -> None:
        def _buf(t: torch.Tensor) -> np.ndarray:
            return np.empty(tuple(t.shape), dtype=np.float32)

        def _ptr(a: np.ndarray):
            return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        fc1_w, fc1_b = _buf(mod.fc1.weight), _buf(mod.fc1.bias)
        fc2_w, fc2_b = _buf(mod.fc2.weight), _buf(mod.fc2.bias)
        fc3_w, fc3_b = _buf(mod.fc3.weight), _buf(mod.fc3.bias)
        sk_w = _buf(mod.skip.weight) if mod.skip is not None else None
        sk_b = _buf(mod.skip.bias) if mod.skip is not None else None
        self.lib.lib.x12_net_export_weights(
            self.handle,
            _ptr(fc1_w), _ptr(fc1_b), _ptr(fc2_w), _ptr(fc2_b), _ptr(fc3_w), _ptr(fc3_b),
            _ptr(sk_w) if sk_w is not None else None,
            _ptr(sk_b) if sk_b is not None else None,
        )
        with torch.no_grad():
            mod.fc1.weight.copy_(torch.from_numpy(fc1_w))
            mod.fc1.bias.copy_(torch.from_numpy(fc1_b))
            mod.fc2.weight.copy_(torch.from_numpy(fc2_w))
            mod.fc2.bias.copy_(torch.from_numpy(fc2_b))
            mod.fc3.weight.copy_(torch.from_numpy(fc3_w))
            mod.fc3.bias.copy_(torch.from_numpy(fc3_b))
            if mod.skip is not None:
                mod.skip.weight.copy_(torch.from_numpy(sk_w))
                mod.skip.bias.copy_(torch.from_numpy(sk_b))

    def save(self, path: str | Path) -> None:
        rc = self.lib.lib.x12_net_save(self.handle, str(path).encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"x12_net_save failed with rc={rc}")

    @classmethod
    def load(cls, lib: NativeXavier12Lib, path: str | Path, in_dim: int = 16, h1: int = 96, h2: int = 48, out_dim: int = 2, use_skip: bool = True):
        h = lib.lib.x12_net_load(str(path).encode("utf-8"))
        if not h:
            raise RuntimeError(f"x12_net_load failed for {path}")
        return cls(lib, h, in_dim, h1, h2, out_dim, use_skip)


class Xavier12CppSkillBridge(nn.Module):
    """GAUNTLET v4.0 compatible wrapper whose `numeric()` inference executes directly in C++20."""

    def __init__(self, native: NativeConceptNetHandle):
        super().__init__()
        self.native = native
        self.mirror = ConceptSkillModule(
            in_dim=native.in_dim,
            hidden1=native.h1,
            hidden2=native.h2,
            out_dim=native.out_dim,
            dropout=0.0,
            use_linear_skip=native.use_skip,
        )
        native.export_to_torch(self.mirror)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mirror(x)

    @torch.no_grad()
    def numeric(self, prompts: list[str]) -> list[int]:
        arr = np.zeros((len(prompts), self.native.in_dim), dtype=np.float32)
        for i, p in enumerate(prompts):
            b = p.encode()[: self.native.in_dim]
            for j, byte in enumerate(b):
                arr[i, j] = float(byte) / 128.0 - 0.5
            for j in range(len(b), self.native.in_dim):
                arr[i, j] = -0.5
        logits = self.native.forward_np(arr)
        return logits.argmax(axis=1).tolist()


def load_xavier12_cpp_head(checkpoint_path: str, device: str, io_contract: str) -> dict[str, Any]:
    """Official GAUNTLET v4.0 cold-rescore loader for Xavier 12 C++20 exported checkpoint."""
    payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
    mod = ConceptSkillModule(**payload["cfg"]).to(device)
    mod.load_state_dict(payload["state_dict"])
    mod.eval()
    return {"module": mod, "predict_numeric_fn": mod.numeric}
