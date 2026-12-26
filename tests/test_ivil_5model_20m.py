"""Unit tests for IVIL+ Deep Extension, 7-Family AGI Frontier Suite, 5-Model 20M scaling & native parity."""

from __future__ import annotations

import os
import random
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

from anra_v5.planthir.native_runtime import audit_true_parameter_count
from research.green.agi_frontier_suite import (
    AGI_FAMILIES_7,
    make_agi_episode_v2,
    make_cf_4view,
    make_noncomm_pair,
    run_agi_frontier_battery,
    sample_batch_v2,
)
from research.green.ivil_5model_20m import (
    MODEL_IDS_6,
    Xavier10Scaled20M,
    XavierIronSeqTorch,
    build_20m_model,
    verify_disjoint_from_gauntlet,
    verify_native_cpp_parity,
    verify_native_rust_parity,
)
from research.green.ivil_deep_extension import (
    calibrate_ivil_extension,
    compute_update_to_weight_ratios,
)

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

    def test_seven_agi_families_and_invariants(self) -> None:
        rng = random.Random(12345)
        self.assertEqual(len(AGI_FAMILIES_7), 7)
        for st in ("A", "B", "C", "D"):
            for fam in AGI_FAMILIES_7:
                p, g, dists = make_agi_episode_v2(rng, fam, stage=st)
                self.assertTrue(p and g)
                self.assertNotIn(g, dists)
        for st in ("A", "B", "C"):
            (_, g_fg), (_, g_gf) = make_noncomm_pair(rng, stage=st)
            self.assertNotEqual(g_fg, g_gf)
            cf = make_cf_4view(rng, stage=st)
            self.assertNotEqual(cf["relevant_edit"][1], cf["stale_gold"])
            self.assertEqual(cf["orig"][1], cf["equiv"][1])
            self.assertEqual(cf["orig"][1], cf["irrelevant_edit"][1])

    def test_frontier_battery_and_exact_ttt_restore(self) -> None:
        torch.manual_seed(77)
        m = XavierIronSeqTorch(d_model=32, n_heads=4, d_kv=8, d_ff=64, max_thought_steps=2, max_seq=200)
        rep = run_agi_frontier_battery(m, "tiny_iron", torch.device("cpu"), seq_len=64, n_episodes=4, ttt_steps=2)
        for key in ("CF_4V", "NONCOMM", "L_EXTRAP", "ICL_NEG", "MECH_CAUSAL", "TTT_ADAPT", "TTC_SCALING"):
            self.assertIn(key, rep)
        self.assertTrue(rep["TTT_ADAPT"]["weights_restored_exact"])
        self.assertEqual(rep["TTC_SCALING"]["mode"], "recurrent_thought_depth")

    def test_xavier10_shifts_mup_fix(self) -> None:
        torch.manual_seed(88)
        m = Xavier10Scaled20M(d_model=64, n_layers=2, n_experts=4, expert_hidden=64, n_heads=4)
        bx, by, bm = sample_batch_v2(random.Random(99), 2, 32, stage="A")
        def _loss():
            lg = m(bx).float()
            ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), by.reshape(-1), reduction="none").reshape(by.shape)
            return (ce * bm).sum() / bm.sum().clamp_min(1.0)
        res = compute_update_to_weight_ratios(m, _loss, lambda ps: torch.optim.AdamW(ps, lr=3e-4, weight_decay=0.0))
        self.assertLessEqual(res["ratio_spread"], 1000.0, f"muP ratio spread still too high: {res}")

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
