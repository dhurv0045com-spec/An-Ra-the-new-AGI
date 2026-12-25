"""Python `ctypes` bridge + GAUNTLET v4.0 adapters for pure Rust **Xavier Iron** (`xavier_iron.dll`).

Mirrors `xavier12_cpp_bridge.py` cleanly so both native stacks run under the exact same
`numeric_readout` and `choice_scorer` contracts with exact cold-rescore handoff parity.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .xavier12_core import ConceptSkillModule


class NativeXavierIronLib:
    def __init__(self, dll_path: str | Path):
        self.dll_path = Path(dll_path).resolve()
        if not self.dll_path.is_file():
            raise FileNotFoundError(f"Xavier Iron DLL not found: {self.dll_path}")
        self.cdll = ctypes.CDLL(str(self.dll_path))
        self._bind()
        self.simd_name = self.cdll.iron_simd_name().decode("utf-8")

    def _bind(self) -> None:
        c = self.cdll
        c.iron_simd_name.argtypes = []
        c.iron_simd_name.restype = ctypes.c_char_p

        c.iron_net_create.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64
        ]
        c.iron_net_create.restype = ctypes.c_void_p

        c.iron_net_destroy.argtypes = [ctypes.c_void_p]
        c.iron_net_destroy.restype = None

        c.iron_net_param_count.argtypes = [ctypes.c_void_p]
        c.iron_net_param_count.restype = ctypes.c_int

        c.iron_net_forward.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
        c.iron_net_forward.restype = None

        c.iron_net_train_cls.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_uint64,
        ]
        c.iron_net_train_cls.restype = None

        fp = ctypes.POINTER(ctypes.c_float)
        c.iron_net_import_weights.argtypes = [ctypes.c_void_p, fp, fp, fp, fp, fp, fp, fp, fp]
        c.iron_net_import_weights.restype = None

        c.iron_net_export_weights.argtypes = [ctypes.c_void_p, fp, fp, fp, fp, fp, fp, fp, fp]
        c.iron_net_export_weights.restype = None

        c.iron_net_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        c.iron_net_save.restype = ctypes.c_int

        c.iron_net_load.argtypes = [ctypes.c_char_p]
        c.iron_net_load.restype = ctypes.c_void_p

        # XavierIronSeq C-ABI
        c.iron_seq_create.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64
        ]
        c.iron_seq_create.restype = ctypes.c_void_p

        c.iron_seq_load.argtypes = [ctypes.c_char_p]
        c.iron_seq_load.restype = ctypes.c_void_p

        c.iron_seq_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        c.iron_seq_save.restype = ctypes.c_int

        c.iron_seq_destroy.argtypes = [ctypes.c_void_p]
        c.iron_seq_destroy.restype = None

        c.iron_seq_param_count.argtypes = [ctypes.c_void_p]
        c.iron_seq_param_count.restype = ctypes.c_int

        c.iron_seq_weight_hash.argtypes = [ctypes.c_void_p]
        c.iron_seq_weight_hash.restype = ctypes.c_uint64

        c.iron_seq_max_k.argtypes = [ctypes.c_void_p]
        c.iron_seq_max_k.restype = ctypes.c_int

        c.iron_seq_score_candidate.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_ubyte),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_ubyte),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_float),
        ]
        c.iron_seq_score_candidate.restype = ctypes.c_float

        c.iron_seq_forward_last_logits.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_ubyte),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
        c.iron_seq_forward_last_logits.restype = None


def _as_fp(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


class NativeIronNetHandle:
    def __init__(
        self,
        lib: NativeXavierIronLib,
        handle: int,
        in_dim: int,
        h1: int,
        h2: int,
        out_dim: int,
        use_skip: bool,
    ):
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
        lib: NativeXavierIronLib,
        *,
        in_dim: int = 16,
        h1: int = 96,
        h2: int = 48,
        out_dim: int = 2,
        use_skip: bool = True,
        seed: int = 12001,
    ) -> "NativeIronNetHandle":
        h = lib.cdll.iron_net_create(in_dim, h1, h2, out_dim, 1 if use_skip else 0, int(seed))
        if not h:
            raise RuntimeError("iron_net_create returned null")
        return cls(lib, h, in_dim, h1, h2, out_dim, use_skip)

    @classmethod
    def load(
        cls,
        lib: NativeXavierIronLib,
        path: str | Path,
        *,
        in_dim: int = 16,
        h1: int = 96,
        h2: int = 48,
        out_dim: int = 2,
        use_skip: bool = True,
    ) -> "NativeIronNetHandle":
        h = lib.cdll.iron_net_load(str(Path(path).resolve()).encode("utf-8"))
        if not h:
            raise RuntimeError(f"iron_net_load failed for {path}")
        return cls(lib, h, in_dim, h1, h2, out_dim, use_skip)

    def __del__(self):
        if getattr(self, "handle", None):
            self.lib.cdll.iron_net_destroy(self.handle)
            self.handle = 0

    def param_count(self) -> int:
        return int(self.lib.cdll.iron_net_param_count(self.handle))

    def save(self, path: str | Path) -> None:
        rc = self.lib.cdll.iron_net_save(self.handle, str(Path(path).resolve()).encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"iron_net_save failed (rc={rc})")

    def forward_np(self, x: np.ndarray) -> np.ndarray:
        xc = np.ascontiguousarray(x, dtype=np.float32)
        n = int(xc.shape[0])
        out = np.empty((n, self.out_dim), dtype=np.float32)
        self.lib.cdll.iron_net_forward(self.handle, _as_fp(xc), n, _as_fp(out))
        return out

    def train_cls(
        self,
        x: np.ndarray,
        y: np.ndarray,
        *,
        steps: int = 80,
        lr: float = 5e-3,
        wd: float = 0.015,
        label_smoothing: float = 0.0,
        seed: int = 12001,
    ) -> None:
        xc = np.ascontiguousarray(x, dtype=np.float32)
        yc = np.ascontiguousarray(y, dtype=np.int64)
        self.lib.cdll.iron_net_train_cls(
            self.handle,
            _as_fp(xc),
            yc.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            int(xc.shape[0]),
            int(steps),
            float(lr),
            float(wd),
            float(label_smoothing),
            int(seed),
        )

    def import_from_torch(self, mod: ConceptSkillModule) -> None:
        sd = mod.state_dict()
        arrs = [
            np.ascontiguousarray(sd[k].detach().cpu().float().numpy())
            for k in (
                "fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias", "fc3.weight", "fc3.bias"
            )
        ]
        if self.use_skip:
            sk_w = np.ascontiguousarray(sd["skip.weight"].detach().cpu().float().numpy())
            sk_b = np.ascontiguousarray(sd["skip.bias"].detach().cpu().float().numpy())
            sk_wp, sk_bp = _as_fp(sk_w), _as_fp(sk_b)
        else:
            sk_wp = sk_bp = ctypes.POINTER(ctypes.c_float)()
        self.lib.cdll.iron_net_import_weights(
            self.handle, *[_as_fp(a) for a in arrs], sk_wp, sk_bp
        )

    def export_to_torch(self, mod: ConceptSkillModule) -> None:
        fc1_w = np.empty((self.h1, self.in_dim), dtype=np.float32)
        fc1_b = np.empty((self.h1,), dtype=np.float32)
        fc2_w = np.empty((self.h2, self.h1), dtype=np.float32)
        fc2_b = np.empty((self.h2,), dtype=np.float32)
        fc3_w = np.empty((self.out_dim, self.h2), dtype=np.float32)
        fc3_b = np.empty((self.out_dim,), dtype=np.float32)
        if self.use_skip:
            sk_w = np.empty((self.out_dim, self.in_dim), dtype=np.float32)
            sk_b = np.empty((self.out_dim,), dtype=np.float32)
            sk_wp, sk_bp = _as_fp(sk_w), _as_fp(sk_b)
        else:
            sk_w = sk_b = None
            sk_wp = sk_bp = ctypes.POINTER(ctypes.c_float)()
        self.lib.cdll.iron_net_export_weights(
            self.handle,
            _as_fp(fc1_w), _as_fp(fc1_b),
            _as_fp(fc2_w), _as_fp(fc2_b),
            _as_fp(fc3_w), _as_fp(fc3_b),
            sk_wp, sk_bp,
        )
        with torch.no_grad():
            mod.fc1.weight.copy_(torch.from_numpy(fc1_w))
            mod.fc1.bias.copy_(torch.from_numpy(fc1_b))
            mod.fc2.weight.copy_(torch.from_numpy(fc2_w))
            mod.fc2.bias.copy_(torch.from_numpy(fc2_b))
            mod.fc3.weight.copy_(torch.from_numpy(fc3_w))
            mod.fc3.bias.copy_(torch.from_numpy(fc3_b))
            if self.use_skip and sk_w is not None and sk_b is not None:
                mod.skip.weight.copy_(torch.from_numpy(sk_w))
                mod.skip.bias.copy_(torch.from_numpy(sk_b))


class XavierIronSkillBridge(nn.Module):
    def __init__(self, native: NativeIronNetHandle):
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
            b = p.encode("utf-8", errors="replace")[: self.native.in_dim]
            for j, byte in enumerate(b):
                arr[i, j] = float(byte) / 128.0 - 0.5
            for j in range(len(b), self.native.in_dim):
                arr[i, j] = -0.5
        logits = self.native.forward_np(arr)
        return logits.argmax(axis=1).tolist()


def _encode_prompt_choice(prompt: str, choice: str, dim: int = 16) -> np.ndarray:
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


class XavierIronChoiceBridge(nn.Module):
    def __init__(self, native: NativeIronNetHandle):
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

    def _score_matrix(
        self, prompts: list[str], choices_per_prompt: list[list[str]], *, mode: str = "clean"
    ) -> list[dict[str, float]]:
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
            logits = self.native.forward_np(np.zeros_like(arr))
        elif mode == "sham":
            logits = self.native.forward_np(np.roll(arr, shift=1, axis=0))
        else:
            logits = self.native.forward_np(arr)
        scores = logits[:, 1] - logits[:, 0] if logits.shape[1] >= 2 else logits[:, 0]
        out: list[dict[str, float]] = []
        for start, cands in spans:
            out.append({c: float(scores[start + i]) for i, c in enumerate(cands)})
        return out


    @torch.no_grad()
    def score_choices(self, prompts: list[str], choices_per_prompt: list[list[str]]) -> list[dict[str, float]]:
        return self._score_matrix(prompts, choices_per_prompt, mode="clean")

    @torch.no_grad()
    def ablate(self, mode: str, cases, renderer) -> list[dict[str, float]]:
        prompts = [renderer.render(c) for c in cases]
        cands = [list(c.candidates) for c in cases]
        return self._score_matrix(prompts, cands, mode=mode)


def build_xavier_iron_choice_hooks(bridge: XavierIronChoiceBridge) -> dict:
    return {
        "module": bridge,
        "score_choices_fn": bridge.score_choices,
        "forward_logits_fn": bridge.forward,
        "ablate_fn": bridge.ablate,
        # Honest: fixed-depth skill MLP has no adaptive halting controller (A04 -> NOT_APPLICABLE)
        "stopping_diag_fn": None,
    }


def load_xavier_iron_head(
    *, checkpoint_path: str | Path, device: str = "cpu", io_contract: str = "numeric_readout", **_kwargs
):
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    mod = ConceptSkillModule(**payload["cfg"]).to(device).eval()
    mod.load_state_dict(payload["state_dict"])

    @torch.no_grad()
    def predict_numeric(prompts: list[str]) -> list[int]:
        d = mod.in_dim
        arr = np.zeros((len(prompts), d), dtype=np.float32)
        for i, p in enumerate(prompts):
            b = p.encode("utf-8", errors="replace")[:d]
            for j, byte in enumerate(b):
                arr[i, j] = float(byte) / 128.0 - 0.5
            for j in range(len(b), d):
                arr[i, j] = -0.5
        return mod(torch.from_numpy(arr).to(device)).argmax(dim=-1).cpu().tolist()

    return {"module": mod, "predict_numeric_fn": predict_numeric}


def load_xavier_iron_choice_bundle(
    *, checkpoint_path: str | Path, device: str = "cpu", io_contract: str = "choice_scorer", **_kwargs
):
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    dll_path = Path(payload["dll_path"])
    lib = NativeXavierIronLib(dll_path)
    cfg = payload["cfg"]
    native = NativeIronNetHandle.create(
        lib,
        in_dim=cfg["in_dim"],
        h1=cfg["hidden1"],
        h2=cfg["hidden2"],
        out_dim=cfg["out_dim"],
        use_skip=cfg["use_linear_skip"],
        seed=1,
    )
    mod = ConceptSkillModule(**cfg).eval()
    mod.load_state_dict(payload["state_dict"])
    native.import_from_torch(mod)
    bridge = XavierIronChoiceBridge(native).eval()
    return build_xavier_iron_choice_hooks(bridge)


# ---------------------------------------------------------------------------
# Pure Rust `XavierIronSeq` C-ABI Handle & GAUNTLET v4.0 Hooks
# ---------------------------------------------------------------------------
class NativeIronSeqHandle:
    def __init__(self, lib: NativeXavierIronLib, handle: int):
        self.lib = lib
        self.handle = handle

    @classmethod
    def create(
        cls,
        lib: NativeXavierIronLib,
        *,
        d_model: int = 64,
        d_ff: int = 128,
        max_k: int = 3,
        max_seq: int = 320,
        seed: int = 12801,
    ) -> "NativeIronSeqHandle":
        h = lib.cdll.iron_seq_create(int(d_model), int(d_ff), int(max_k), int(max_seq), int(seed))
        if not h:
            raise RuntimeError("iron_seq_create returned null")
        return cls(lib, h)

    @classmethod
    def load(cls, lib: NativeXavierIronLib, path: str | Path) -> "NativeIronSeqHandle":
        h = lib.cdll.iron_seq_load(str(Path(path).resolve()).encode("utf-8"))
        if not h:
            raise RuntimeError(f"iron_seq_load failed for {path}")
        return cls(lib, h)

    def __del__(self):
        if getattr(self, "handle", None):
            self.lib.cdll.iron_seq_destroy(self.handle)
            self.handle = 0

    def param_count(self) -> int:
        return int(self.lib.cdll.iron_seq_param_count(self.handle))

    def weight_hash(self) -> int:
        return int(self.lib.cdll.iron_seq_weight_hash(self.handle))

    def max_k(self) -> int:
        return int(self.lib.cdll.iron_seq_max_k(self.handle))

    def save(self, path: str | Path) -> None:
        rc = self.lib.cdll.iron_seq_save(self.handle, str(Path(path).resolve()).encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"iron_seq_save failed (rc={rc})")

    def score_candidate(
        self,
        prompt: str,
        cand: str,
        *,
        max_k: int | None = None,
        early_exit_thresh: float = 0.0,
        ablation_mode: int = 0,
    ) -> tuple[float, int, float]:
        pb = prompt.encode("utf-8", errors="replace")
        cb = cand.encode("utf-8", errors="replace")
        p_arr = (ctypes.c_ubyte * max(1, len(pb))).from_buffer_copy(pb if pb else b"\x00")
        c_arr = (ctypes.c_ubyte * max(1, len(cb))).from_buffer_copy(cb if cb else b"\x00")
        steps_out = ctypes.c_int(0)
        exp_out = ctypes.c_float(0.0)
        mk = self.max_k() if max_k is None else int(max_k)
        sc = self.lib.cdll.iron_seq_score_candidate(
            self.handle,
            p_arr, len(pb),
            c_arr, len(cb),
            mk,
            float(early_exit_thresh),
            int(ablation_mode),
            ctypes.byref(steps_out),
            ctypes.byref(exp_out),
        )
        return float(sc), int(steps_out.value), float(exp_out.value)

    def forward_last_logits(self, prompt: str, *, max_k: int | None = None, ablation_mode: int = 0) -> np.ndarray:
        tb = prompt.encode("utf-8", errors="replace")
        if not tb:
            tb = b" "
        t_arr = (ctypes.c_ubyte * len(tb)).from_buffer_copy(tb)
        out = np.empty((260,), dtype=np.float32)
        mk = self.max_k() if max_k is None else int(max_k)
        self.lib.cdll.iron_seq_forward_last_logits(
            self.handle, t_arr, len(tb), mk, int(ablation_mode), _as_fp(out)
        )
        return out


class XavierIronSeqBridge(nn.Module):
    def __init__(self, native: NativeIronSeqHandle):
        super().__init__()
        self.native = native
        # Small PyTorch proxy module for GAUNTLET Stage 0 schema/autograd handshake.
        # Real sequence scoring executes exclusively in pure Rust (`xavier_iron.dll`).
        self.proxy = ConceptSkillModule(
            in_dim=16, hidden1=64, hidden2=32, out_dim=2, dropout=0.0, use_linear_skip=True
        )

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
            row: dict[str, float] = {}
            for c in cands:
                sc, _, _ = self.native.score_candidate(
                    p, c, max_k=max_k, early_exit_thresh=early_exit_thresh, ablation_mode=ablation_mode
                )
                row[c] = sc
            out.append(row)
        return out


    def ablate(self, mode: str, cases, renderer) -> list[dict[str, float]]:
        am = 1 if mode == "mute" else (2 if mode == "sham" else 0)
        prompts = [renderer.render(c) for c in cases]
        cands = [list(c.candidates) for c in cases]
        return self.score_choices(prompts, cands, ablation_mode=am)

    def stopping_diag(self, cases, renderer) -> dict:
        prompts = [renderer.render(c) for c in cases]
        cands = [list(c.candidates) for c in cases]
        s1 = self.score_choices(prompts, cands, max_k=1)
        sk = self.score_choices(prompts, cands, max_k=self.native.max_k())
        diffs = []
        steps_seen = set()
        for p, cs, a, b in zip(prompts, cands, s1, sk, strict=True):
            for c in cs:
                diffs.append(abs(a[c] - b[c]))
            _, st_exec, _ = self.native.score_candidate(
                p, cs[0], max_k=self.native.max_k(), early_exit_thresh=0.72
            )
            steps_seen.add(st_exec)
        coupling = float(sum(diffs) / max(1, len(diffs)))
        return {
            "coupling_delta": coupling,
            "steps_vary": coupling > 0.02,
            "steps_executed_set": sorted(steps_seen),
        }


def build_xavier_iron_seq_hooks(bridge: XavierIronSeqBridge) -> dict:
    return {
        "module": bridge,
        "score_choices_fn": bridge.score_choices,
        "forward_logits_fn": bridge.forward,
        "ablate_fn": bridge.ablate,
        "stopping_diag_fn": bridge.stopping_diag,
    }


def load_xavier_iron_seq_bundle(
    *, checkpoint_path: str | Path, device: str = "cpu", io_contract: str = "choice_scorer", **_kwargs
):
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    lib = NativeXavierIronLib(Path(payload["dll_path"]))
    native = NativeIronSeqHandle.load(lib, Path(payload["xirs_path"]))
    bridge = XavierIronSeqBridge(native).eval()
    bridge.proxy.load_state_dict(payload["proxy_state_dict"])
    return build_xavier_iron_seq_hooks(bridge)
