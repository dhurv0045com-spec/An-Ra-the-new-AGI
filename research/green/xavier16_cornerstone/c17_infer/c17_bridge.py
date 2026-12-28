"""ctypes wrapper & TRUE Xavier16Cornerstone parity + perturbed-weight MUST FAIL verifier."""

from __future__ import annotations

import ctypes
from pathlib import Path
import platform
import tempfile
import time
from typing import Any

import numpy as np
import torch


def default_c17_lib_path(build_dir: str | Path) -> Path:
    name = "x16c_infer.dll" if platform.system().lower().startswith("win") else "libx16c_infer.so"
    return Path(build_dir) / name


class C17InferLib:
    def __init__(self, path: str | Path):
        lib = ctypes.CDLL(str(path))
        lib.x16c_load.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
        lib.x16c_load.restype = ctypes.c_void_p
        lib.x16c_free.argtypes = [ctypes.c_void_p]
        lib.x16c_free.restype = None
        lib.x16c_forward.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ]
        lib.x16c_forward.restype = ctypes.c_int32
        lib.x16c_vocab_size.argtypes = [ctypes.c_void_p]
        lib.x16c_vocab_size.restype = ctypes.c_int32
        lib.x16c_param_count.argtypes = [ctypes.c_void_p]
        lib.x16c_param_count.restype = ctypes.c_uint64
        self._lib = lib


def verify_c17_cornerstone_parity(
    model: Any,
    build_dir: str | Path | None,
    *,
    tol: float = 1e-4,
) -> dict[str, Any]:
    """Compare ACTUAL `Xavier16Cornerstone` weights/logits/conf/decisions between PyTorch CPU & pure C17,
    PLUS a deliberately perturbed-weight (`+1e-2` on 1 weight) negative control that MUST FAIL."""
    if not build_dir:
        return {"status": "NOT_BUILT", "reason": "No build dir supplied"}
    lp = default_c17_lib_path(build_dir)
    if not lp.is_file():
        return {"status": "NOT_BUILT", "expected_path": str(lp)}

    c_lib = C17InferLib(lp)._lib
    orig_dev = next(model.parameters()).device
    m_cpu = model.to("cpu").eval()
    try:
        toks_np = np.array([257, 67, 70, 40, 65, 41, 32, 97, 61, 51, 59, 98, 61, 53, 63], dtype=np.int32)
        T = int(toks_np.size)
        V = int(m_cpu.cfg.vocab_size)
        toks_t = torch.from_numpy(toks_np).long().unsqueeze(0)

        with tempfile.TemporaryDirectory() as td:
            xp = Path(td) / "cornerstone.x16c"
            sha = m_cpu.export_x16c(xp)
            err = ctypes.create_string_buffer(256)
            h = c_lib.x16c_load(str(xp).encode("utf-8"), err, len(err))
            if not h:
                return {"status": "LOAD_FAILED", "error": err.value.decode("utf-8", errors="replace")}
            try:
                c_logits = np.zeros(T * V, dtype=np.float32)
                c_conf = np.zeros(T, dtype=np.float32)
                c_exp = np.zeros(T, dtype=np.float32)
                rc = c_lib.x16c_forward(
                    h,
                    toks_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    T, int(m_cpu.cfg.max_thought_steps), 0,
                    c_logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    c_conf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    c_exp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                )
                assert rc == 0, f"x16c_forward rc={rc}"
                c_lg = c_logits.reshape(T, V)

                with torch.inference_mode():
                    meta = m_cpu.forward_with_meta(toks_t)
                    pt_lg = meta["logits"][0].float().numpy()
                    pt_cf = meta["conf"][0].float().numpy()
                    pt_ex = meta["exp_steps"][0].float().numpy()

                lg_diff = float(np.max(np.abs(c_lg - pt_lg)))
                cf_diff = float(np.max(np.abs(c_conf - pt_cf)))
                ex_diff = float(np.max(np.abs(c_exp - pt_ex)))
                argmax_match = bool(np.array_equal(c_lg.argmax(axis=-1), pt_lg.argmax(axis=-1)))

                # Warm p50/p95 C17 vs PyTorch CPU
                c_lats, pt_lats = [], []
                for _ in range(10):
                    t0 = time.perf_counter()
                    c_lib.x16c_forward(
                        h, toks_np.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        T, int(m_cpu.cfg.max_thought_steps), 0,
                        c_logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        c_conf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        c_exp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    )
                    c_lats.append((time.perf_counter() - t0) * 1000.0)
                    t1 = time.perf_counter()
                    with torch.inference_mode():
                        _ = m_cpu(toks_t)
                    pt_lats.append((time.perf_counter() - t1) * 1000.0)

                # Deliberately perturbed-weight negative control MUST FAIL tolerance!
                with torch.no_grad():
                    old_v = float(m_cpu.lm_head.weight[0, 0].item())
                    m_cpu.lm_head.weight[0, 0] += 0.05
                    with torch.inference_mode():
                        pert_lg = m_cpu(toks_t)[0].float().numpy()
                    m_cpu.lm_head.weight[0, 0] = old_v
                pert_diff = float(np.max(np.abs(c_lg - pert_lg)))
                pert_caught = pert_diff > tol
            finally:
                c_lib.x16c_free(h)

        passed = (lg_diff <= tol) and (cf_diff <= tol) and (ex_diff <= tol) and argmax_match and pert_caught
        return {
            "status": "VERIFIED" if passed else "FAIL",
            "x16c_sha256": sha[:16],
            "tolerance": tol,
            "logits_max_diff": lg_diff,
            "conf_max_diff": cf_diff,
            "exp_steps_max_diff": ex_diff,
            "argmax_exact_match": argmax_match,
            "perturbed_weight_diff": pert_diff,
            "perturbed_control_failed_as_expected": pert_caught,
            "c17_p50_ms": round(float(np.percentile(c_lats, 50)), 3),
            "c17_p95_ms": round(float(np.percentile(c_lats, 95)), 3),
            "pytorch_cpu_p50_ms": round(float(np.percentile(pt_lats, 50)), 3),
            "pytorch_cpu_p95_ms": round(float(np.percentile(pt_lats, 95)), 3),
        }
    finally:
        model.to(orig_dev)
