"""ctypes wrapper & parity/negative-control verifier for Rust `x16_state`."""

from __future__ import annotations

import ctypes
from pathlib import Path
import platform
import time
from typing import Any

import numpy as np


def default_rust_lib_path(build_dir: str | Path) -> Path:
    name = "x16_state.dll" if platform.system().lower().startswith("win") else "libx16_state.so"
    return Path(build_dir) / name


class RustStateLib:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        lib = ctypes.CDLL(str(self.path))
        lib.x16s_create.argtypes = [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint64]
        lib.x16s_create.restype = ctypes.c_void_p
        lib.x16s_free.argtypes = [ctypes.c_void_p]
        lib.x16s_free.restype = None
        lib.x16s_kv_write.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_double]
        lib.x16s_kv_write.restype = ctypes.c_int32
        lib.x16s_kv_query.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        lib.x16s_kv_query.restype = ctypes.c_int32
        lib.x16s_kv_erase.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        lib.x16s_kv_erase.restype = ctypes.c_double
        lib.x16s_ring_push.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_double, ctypes.c_uint8]
        lib.x16s_ring_push.restype = ctypes.c_uint64
        lib.x16s_sample_replay.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        lib.x16s_sample_replay.restype = ctypes.c_size_t
        lib.x16s_state_bytes.argtypes = [ctypes.c_void_p]
        lib.x16s_state_bytes.restype = ctypes.c_size_t
        lib.x16s_copy_s_mat.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        lib.x16s_copy_s_mat.restype = ctypes.c_int32
        self._lib = lib


def verify_rust_state_parity(build_dir: str | Path | None, *, tol: float = 1e-12) -> dict[str, Any]:
    """Compare Rust `x16_state` vs pure-Python float64 reference + perturbed-state MUST FAIL control."""
    if not build_dir:
        return {"status": "NOT_BUILT", "reason": "No build dir supplied"}
    lp = default_rust_lib_path(build_dir)
    if not lp.is_file():
        return {"status": "NOT_BUILT", "expected_path": str(lp)}

    lib = RustStateLib(lp)._lib
    d = 16
    rng = np.random.default_rng(16401)
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    vals = [rng.standard_normal(d).astype(np.float64) for _ in range(8)]

    h = lib.x16s_create(d, 8, 16401)
    s_ref = np.zeros((d, d), dtype=np.float64)
    try:
        for i in range(8):
            k = np.ascontiguousarray(Q[:, i], dtype=np.float64)
            v = vals[i]
            rc = lib.x16s_kv_write(h, k.ctypes.data, v.ctypes.data, d, 1.0)
            assert rc == 0
            pred = s_ref @ k
            s_ref = s_ref + np.outer(v - pred, k) / float(np.dot(k, k))
            lib.x16s_ring_push(h, i + 100, 1.0, 1 if i == 0 else 0)

        out = np.zeros(d, dtype=np.float64)
        k0 = np.ascontiguousarray(Q[:, 0], dtype=np.float64)
        lib.x16s_kv_query(h, k0.ctypes.data, out.ctypes.data, d)
        q_diff = float(np.max(np.abs(out - (s_ref @ k0))))

        er_rust = float(lib.x16s_kv_erase(h, k0.ctypes.data, d))
        sk = s_ref @ k0
        s_ref = s_ref - np.outer(sk, k0) / float(np.dot(k0, k0))
        er_ref = float(np.linalg.norm(s_ref @ k0))

        s_rust = np.zeros(d * d, dtype=np.float64)
        lib.x16s_copy_s_mat(h, s_rust.ctypes.data, d * d)
        mat_diff = float(np.max(np.abs(s_rust.reshape(d, d) - s_ref)))

        # Warm p50/p95 query benchmark
        lats = []
        for _ in range(200):
            t0 = time.perf_counter()
            lib.x16s_kv_query(h, k0.ctypes.data, out.ctypes.data, d)
            lats.append((time.perf_counter() - t0) * 1e6)
        p50_us, p95_us = float(np.percentile(lats, 50)), float(np.percentile(lats, 95))

        # Deliberately perturbed negative control MUST FAIL tolerance!
        s_pert = s_ref.copy()
        s_pert[0, 0] += 1e-2
        pert_diff = float(np.max(np.abs(s_rust.reshape(d, d) - s_pert)))
        pert_caught = pert_diff > tol

        # Verify DIA-11 rare-skill protection keeps key_hash=100 alive after pushing 20 non-rare entries
        for i in range(20):
            lib.x16s_ring_push(h, 500 + i, 0.5, 0)
        samp = np.zeros(256, dtype=np.uint64)
        lib.x16s_sample_replay(h, samp.ctypes.data, 256)
        rare_retained = bool(np.any(samp == 100))
        sbytes = int(lib.x16s_state_bytes(h))
    finally:
        lib.x16s_free(h)

    passed = (q_diff <= tol) and (mat_diff <= tol) and (er_rust <= 1e-13) and pert_caught and rare_retained
    return {
        "status": "VERIFIED" if passed else "FAIL",
        "tolerance": tol,
        "query_max_diff": q_diff,
        "state_matrix_max_diff": mat_diff,
        "erase_residual_rust": er_rust,
        "erase_residual_ref": er_ref,
        "perturbed_state_diff": pert_diff,
        "perturbed_control_failed_as_expected": pert_caught,
        "rare_skill_ring_protected": rare_retained,
        "state_bytes": sbytes,
        "query_p50_us": round(p50_us, 3),
        "query_p95_us": round(p95_us, 3),
    }
