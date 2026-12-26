"""Unit tests for IVIL+ Deep Extension, 5-Model 20M scaling & Rust/C++20 binary parity."""

from __future__ import annotations

import os
import unittest
from pathlib import Path

import torch

from anra_v5.planthir.native_runtime import audit_true_parameter_count
from research.green.ivil_5model_20m import (
    MODEL_IDS_6,
    build_20m_model,
    verify_disjoint_from_gauntlet,
    verify_native_cpp_parity,
    verify_native_rust_parity,
)
from research.green.ivil_deep_extension import calibrate_ivil_extension

CPP_DLL = Path(
    os.environ.get(
        "XAVIER12_CPP_DLL",
        r"C:\Users\ankit\.gemini\antigravity\brain\6db0c907-7893-4c42-b770-9ad821490954\scratch\xavier12_cpp_build\xavier12_cpp.dll",
    )
)
RUST_DLL = Path(
    os.environ.get(
        "XAVIER_IRON_DLL",
        r"C:\Users\ankit\.gemini\antigravity\brain\6db0c907-7893-4c42-b770-9ad821490954\scratch\xavier_iron_build\xavier_iron.dll",
    )
)


class TestIvil5Model20M(unittest.TestCase):
    def test_ivil_extension_calibration(self) -> None:
        cal = calibrate_ivil_extension()
        self.assertTrue(cal["passed"], f"Calibration failed: {cal}")
        self.assertEqual(cal["calibrated_count"], 8)
        self.assertEqual(cal["total_probes"], 8)

    def test_disjoint_corpus_from_gauntlet(self) -> None:
        res = verify_disjoint_from_gauntlet(num_samples=100)
        self.assertTrue(res["passed"], f"Corpus collision detected: {res}")

    def test_all_six_models_hit_20m_band_without_proxy_hiding(self) -> None:
        with torch.device("meta"):
            for mid in MODEL_IDS_6:
                m = build_20m_model(mid, seed=42)
                n = sum(p.numel() for p in m.parameters())
                audit = audit_true_parameter_count(n, reported_param_count=n, proxy_module=m)
                self.assertTrue(audit["passed"], f"{mid} failed param audit: {audit}")
                self.assertTrue(
                    19_200_000 <= n <= 21_200_000,
                    f"{mid} param count {n:,} outside [19.2M, 21.2M]",
                )

    @unittest.skipUnless(CPP_DLL.is_file(), "compiled xavier12_cpp.dll not present")
    def test_cpp20_x12s_export_parity(self) -> None:
        res = verify_native_cpp_parity(CPP_DLL)
        self.assertTrue(res["passed"], f"C++20 X12S parity failed: {res}")
        self.assertLess(res["max_diff"], 1e-4)

    @unittest.skipUnless(RUST_DLL.is_file(), "compiled xavier_iron.dll not present")
    def test_rust_xirs_export_parity(self) -> None:
        res = verify_native_rust_parity(RUST_DLL)
        self.assertTrue(res["passed"], f"Rust XIRS parity failed: {res}")
        self.assertLess(res["max_diff"], 1e-4)


if __name__ == "__main__":
    unittest.main()
