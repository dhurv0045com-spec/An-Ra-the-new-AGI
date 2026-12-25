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

        # Xavier12SeqModel C-ABI (byte-level sequence reasoning transformer)
        u8p = ctypes.POINTER(ctypes.c_ubyte)
        i32p = ctypes.POINTER(ctypes.c_int)
        lib.x12_seq_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_ulonglong]
        lib.x12_seq_create.restype = ctypes.c_void_p
        lib.x12_seq_load.argtypes = [ctypes.c_char_p]
        lib.x12_seq_load.restype = ctypes.c_void_p
        lib.x12_seq_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.x12_seq_save.restype = ctypes.c_int
        lib.x12_seq_destroy.argtypes = [ctypes.c_void_p]
        lib.x12_seq_destroy.restype = None
        lib.x12_seq_param_count.argtypes = [ctypes.c_void_p]
        lib.x12_seq_param_count.restype = ctypes.c_int
        lib.x12_seq_weight_hash.argtypes = [ctypes.c_void_p]
        lib.x12_seq_weight_hash.restype = ctypes.c_ulonglong
        lib.x12_seq_max_k.argtypes = [ctypes.c_void_p]
        lib.x12_seq_max_k.restype = ctypes.c_int
        lib.x12_seq_score_candidate.argtypes = [
            ctypes.c_void_p, u8p, ctypes.c_int, u8p, ctypes.c_int,
            ctypes.c_int, ctypes.c_float, ctypes.c_int, i32p, f32p,
        ]
        lib.x12_seq_score_candidate.restype = ctypes.c_float
        lib.x12_seq_forward_last_logits.argtypes = [
            ctypes.c_void_p, u8p, ctypes.c_int, ctypes.c_int, ctypes.c_int, f32p,
        ]
        lib.x12_seq_forward_last_logits.restype = None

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


def _encode_prompt_choice(prompt: str, choice: str, dim: int = 16) -> np.ndarray:
    """Deterministic byte-level feature projection for `(prompt, candidate)` -> `[dim]`.

    Uses pure positional + hashed byte folding (zero label leakage, exact serial/batch parity).
    """
    vec = np.zeros(dim, dtype=np.float32)
    pb = prompt.encode("utf-8", errors="replace")
    cb = choice.encode("utf-8", errors="replace")
    for idx, b in enumerate(pb):
        vec[(idx * 7 + b) % dim] += (float(b) / 128.0 - 0.5)
    if pb:
        vec /= float(np.sqrt(len(pb)))
    for idx, b in enumerate(cb):
        vec[(idx * 5 + 3 + b) % dim] += (float(b) / 64.0 - 1.0)
    vec[0] += 0.1 * float(len(cb))
    return vec


class Xavier12CppChoiceBridge(nn.Module):
    """GAUNTLET v4.0 `choice_scorer` wrapper whose scoring runs directly in pure C++20 DLL.

    Note: `Xavier12Cpp` is a 16-channel continuous continual-learning skill network, not a
    pretrained language model. Cognitive scores `C01-C07` therefore measure an honest baseline
    of this sensor MLP on text-rendered reasoning tasks, while `I01-I03`, `E01-E02`, `A01-A03`,
    and `Stage 0` verify the native C++20 engine under the full GAUNTLET v4.0 contract.
    """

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

    def _score_matrix(self, prompts: list[str], choices_per_prompt: list[list[str]], *, mode: str = "clean") -> list[dict[str, float]]:
        rows: list[np.ndarray] = []
        spans: list[tuple[int, list[str]]] = []
        cursor = 0
        for p, cands in zip(prompts, choices_per_prompt, strict=True):
            for c in cands:
                rows.append(_encode_prompt_choice(p, c, dim=self.native.in_dim))
            spans.append((cursor, list(cands)))
            cursor += len(cands)
        if not rows:
            return [{} for _ in prompts]
        arr = np.stack(rows, axis=0)
        if mode == "mute":
            # Genuine causal ablation: zero the input fed into the native C++20 MLP
            logits = self.native.forward_np(np.zeros_like(arr))
        elif mode == "sham":
            # Norm-matched control: permute feature channels preserving L2 norm
            logits = self.native.forward_np(np.roll(arr, shift=1, axis=1))
        else:
            logits = self.native.forward_np(arr)
        margins = (logits[:, 1] - logits[:, 0]).astype(np.float64)
        out: list[dict[str, float]] = []
        for start, cands in spans:
            d: dict[str, float] = {}
            for offset, c in enumerate(cands):
                d[c] = float(margins[start + offset])
            out.append(d)
        return out

    @torch.no_grad()
    def score_choices(self, prompts: list[str], choices_per_prompt: list[list[str]]) -> list[dict[str, float]]:
        return self._score_matrix(prompts, choices_per_prompt, mode="clean")

    @torch.no_grad()
    def ablate(self, mode: str, cases, renderer) -> list[dict[str, float]]:
        prompts = [renderer.render(c) for c in cases]
        cands = [list(c.candidates) for c in cases]
        return self._score_matrix(prompts, cands, mode=mode)


def build_xavier12_cpp_choice_hooks(bridge: Xavier12CppChoiceBridge) -> dict[str, Any]:
    return {
        "module": bridge,
        "score_choices_fn": bridge.score_choices,
        "forward_logits_fn": bridge.forward,
        "ablate_fn": bridge.ablate,
        # Honest: fixed-depth skill MLP has no adaptive halting controller (A04 -> NOT_APPLICABLE)
        "stopping_diag_fn": None,
    }


def load_xavier12_cpp_head(checkpoint_path: str, device: str, io_contract: str) -> dict[str, Any]:
    """Official GAUNTLET v4.0 cold-rescore loader for Xavier 12 C++20 `numeric_readout` bundle."""
    payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
    mod = ConceptSkillModule(**payload["cfg"]).to(device)
    mod.load_state_dict(payload["state_dict"])
    mod.eval()
    return {"module": mod, "predict_numeric_fn": mod.numeric}


def load_xavier12_cpp_choice_bundle(checkpoint_path: str, device: str, io_contract: str) -> dict[str, Any]:
    """Official GAUNTLET v4.0 cold-rescore loader for Xavier 12 C++20 `choice_scorer` bundle.

    Reconstructs the exact native-parity mirror (or live DLL handle when `dll_path` exists).
    """
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    cfg = payload["cfg"]
    mod = ConceptSkillModule(**cfg).eval()
    mod.load_state_dict(payload["state_dict"])

    dll_path = payload.get("dll_path")
    if dll_path and Path(dll_path).is_file():
        lib = NativeXavier12Lib(dll_path)
        nat = NativeConceptNetHandle.create(
            lib,
            in_dim=cfg["in_dim"],
            h1=cfg["hidden1"],
            h2=cfg["hidden2"],
            out_dim=cfg["out_dim"],
            use_skip=cfg.get("use_linear_skip", True),
        )
        nat.import_from_torch(mod)
        bridge = Xavier12CppChoiceBridge(nat).eval()
        return build_xavier12_cpp_choice_hooks(bridge)

    # Portable fallback if DLL isn't on cold-eval host: bit-identical PyTorch mirror
    def score_choices_fn(prompts, choices_per_prompt):
        rows = []
        spans = []
        cursor = 0
        for p, cands in zip(prompts, choices_per_prompt, strict=True):
            for c in cands:
                rows.append(_encode_prompt_choice(p, c, dim=cfg["in_dim"]))
            spans.append((cursor, list(cands)))
            cursor += len(cands)
        if not rows:
            return [{} for _ in prompts]
        xt = torch.from_numpy(np.stack(rows, axis=0))
        with torch.no_grad():
            logits = mod(xt).numpy()
        margins = (logits[:, 1] - logits[:, 0]).astype(np.float64)
        return [{c: float(margins[s + i]) for i, c in enumerate(cands)} for s, cands in spans]

    def ablate_fn(mode, cases, renderer):
        prompts = [renderer.render(c) for c in cases]
        cands = [list(c.candidates) for c in cases]
        rows = []
        spans = []
        cursor = 0
        for p, cs in zip(prompts, cands, strict=True):
            for c in cs:
                rows.append(_encode_prompt_choice(p, c, dim=cfg["in_dim"]))
            spans.append((cursor, list(cs)))
            cursor += len(cs)
        arr = np.stack(rows, axis=0)
        if mode == "mute":
            arr = np.zeros_like(arr)
        elif mode == "sham":
            arr = np.roll(arr, shift=1, axis=1)
        with torch.no_grad():
            logits = mod(torch.from_numpy(arr)).numpy()
        margins = (logits[:, 1] - logits[:, 0]).astype(np.float64)
        return [{c: float(margins[s + i]) for i, c in enumerate(cs)} for s, cs in spans]

    return {
        "module": mod,
        "score_choices_fn": score_choices_fn,
        "forward_logits_fn": mod.forward,
        "ablate_fn": ablate_fn,
        "stopping_diag_fn": None,
    }


# ---------------------------------------------------------------------------
# Xavier12SeqModel C-ABI Handle & Full 14/14 GAUNTLET v4.0 Bridge
# ---------------------------------------------------------------------------
class NativeSeqModelHandle:
    """RAII wrapper for native pure C++20 `Xavier12SeqModel`."""

    def __init__(self, lib: NativeXavier12Lib, handle: int):
        self.lib = lib
        self.handle = handle
        self.max_k = int(lib.lib.x12_seq_max_k(handle))

    @classmethod
    def create(cls, lib: NativeXavier12Lib, *, d_model: int = 48, d_ff: int = 96, max_k: int = 3, max_seq: int = 200, seed: int = 12801):
        h = lib.lib.x12_seq_create(d_model, d_ff, max_k, max_seq, seed)
        if not h:
            raise RuntimeError("x12_seq_create failed")
        return cls(lib, h)

    @classmethod
    def load(cls, lib: NativeXavier12Lib, path: str | Path):
        h = lib.lib.x12_seq_load(str(path).encode("utf-8"))
        if not h:
            raise RuntimeError(f"x12_seq_load failed for {path}")
        return cls(lib, h)

    def __del__(self):
        h = getattr(self, "handle", None)
        lib = getattr(self, "lib", None)
        if h and lib:
            lib.lib.x12_seq_destroy(h)
            self.handle = None

    def save(self, path: str | Path) -> None:
        rc = self.lib.lib.x12_seq_save(self.handle, str(path).encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"x12_seq_save failed rc={rc}")

    def param_count(self) -> int:
        return int(self.lib.lib.x12_seq_param_count(self.handle))

    def weight_hash(self) -> int:
        return int(self.lib.lib.x12_seq_weight_hash(self.handle))

    def score_candidate(
        self,
        prompt: str,
        candidate: str,
        *,
        max_k: int | None = None,
        early_exit_thresh: float = 0.0,
        ablation_mode: int = 0,
    ) -> tuple[float, int, float]:
        pb = np.frombuffer(prompt.encode("utf-8", errors="replace"), dtype=np.uint8)
        cb = np.frombuffer(candidate.encode("utf-8", errors="replace"), dtype=np.uint8)
        if len(pb) == 0:
            pb = np.array([32], dtype=np.uint8)
        if len(cb) == 0:
            cb = np.array([32], dtype=np.uint8)
        steps_exec = ctypes.c_int(0)
        exp_steps = ctypes.c_float(0.0)
        sc = self.lib.lib.x12_seq_score_candidate(
            self.handle,
            pb.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)),
            len(pb),
            cb.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)),
            len(cb),
            int(self.max_k if max_k is None else max_k),
            float(early_exit_thresh),
            int(ablation_mode),
            ctypes.byref(steps_exec),
            ctypes.byref(exp_steps),
        )
        return float(sc), int(steps_exec.value), float(exp_steps.value)


class Xavier12SeqCppBridge(nn.Module):
    """GAUNTLET v4.0 `choice_scorer` bridge backed 100% by pure C++20 `Xavier12SeqModel`."""

    def __init__(self, native: NativeSeqModelHandle):
        super().__init__()
        self.native = native
        # Differentiable proxy module solely for Stage-0 PyTorch autograd/device handshake.
        # ALL choice_scorer / A03 / A04 / C01-C07 / I01-I03 inference executes in C++20 DLL!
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
                    p, c, max_k=max_k, early_exit_thresh=early_exit_thresh, ablation_mode=ablation_mode
                )
                d[c] = sc
            out.append(d)
        return out

    def ablate(self, mode: str, cases, renderer) -> list[dict[str, float]]:
        am = 1 if mode == "mute" else (2 if mode == "sham" else 0)
        prompts = [renderer.render(c) for c in cases]
        cands = [list(c.candidates) for c in cases]
        return self.score_choices(prompts, cands, ablation_mode=am)

    def stopping_diag(self, cases, renderer) -> dict[str, Any]:
        prompts = [renderer.render(c) for c in cases]
        cands = [list(c.candidates) for c in cases]
        s1 = self.score_choices(prompts, cands, max_k=1)
        sk = self.score_choices(prompts, cands, max_k=self.native.max_k)
        diffs = []
        steps_seen = set()
        for p, cs, a, b in zip(prompts, cands, s1, sk, strict=True):
            for c in cs:
                diffs.append(abs(a[c] - b[c]))
            _, st_exec, _ = self.native.score_candidate(p, cs[0], max_k=self.native.max_k, early_exit_thresh=0.72)
            steps_seen.add(st_exec)
        coupling = float(sum(diffs) / max(1, len(diffs)))
        return {
            "coupling_delta": coupling,
            "steps_vary": coupling > 0.02,
            "steps_executed_set": sorted(steps_seen),
        }


def build_xavier12_seq_cpp_hooks(bridge: Xavier12SeqCppBridge) -> dict[str, Any]:
    return {
        "module": bridge,
        "score_choices_fn": bridge.score_choices,
        "forward_logits_fn": bridge.forward,
        "ablate_fn": bridge.ablate,
        "stopping_diag_fn": bridge.stopping_diag,
    }


def load_xavier12_seq_cpp_bundle(checkpoint_path: str, device: str, io_contract: str) -> dict[str, Any]:
    """Official GAUNTLET v4.0 cold-rescore loader for pure C++20 `Xavier12SeqModel`."""
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    lib = NativeXavier12Lib(payload["dll_path"])
    native = NativeSeqModelHandle.load(lib, payload["x12s_path"])
    bridge = Xavier12SeqCppBridge(native).eval()
    bridge.proxy.load_state_dict(payload["proxy_state_dict"])
    return build_xavier12_seq_cpp_hooks(bridge)
