"""Tests for pure C++20 Xavier 12 engine, C-ABI DLL bridge, and GAUNTLET v4.0 integration."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from anra_v5.palantiri import GauntletBridge

from research.green.xavier12_core import ConceptSkillModule
from research.green.xavier12_cpp.build import build_xavier12_cpp
from research.green.xavier12_cpp_bridge import (
    NativeConceptNetHandle,
    NativeSeqModelHandle,
    NativeXavier12Lib,
    Xavier12CppSkillBridge,
    Xavier12SeqCppBridge,
)


class TestXavier12Cpp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        env_dir = os.environ.get("X12_CPP_BUILD_DIR")
        if env_dir and (Path(env_dir) / "xavier12_cpp.exe").is_file():
            cls._tmp = None
            cls.build_dir = Path(env_dir)
            cls.exe = cls.build_dir / "xavier12_cpp.exe"
            cls.dll = cls.build_dir / "xavier12_cpp.dll"
        else:
            cls._tmp = tempfile.TemporaryDirectory()
            cls.build_dir = Path(cls._tmp.name)
            cls.exe, cls.dll = build_xavier12_cpp(cls.build_dir)
        cls.lib = NativeXavier12Lib(cls.dll)

    @classmethod
    def tearDownClass(cls):
        if cls._tmp is not None:
            cls._tmp.cleanup()

    def test_native_selftest_all_pass(self):
        res = subprocess.run([str(self.exe), "--selftest"], capture_output=True, text=True, check=True)
        self.assertIn("status=PASS", res.stdout)

    def test_dll_forward_exact_parity_with_pytorch(self):
        torch.manual_seed(1201)
        mod = ConceptSkillModule(in_dim=16, hidden1=96, hidden2=48, out_dim=2, use_linear_skip=True).eval()
        nat = NativeConceptNetHandle.create(self.lib, in_dim=16, h1=96, h2=48, out_dim=2, use_skip=True)
        nat.import_from_torch(mod)

        x = torch.randn(64, 16)
        with torch.no_grad():
            y_pt = mod(x).numpy()
        y_cpp = nat.forward_np(x.numpy())
        max_diff = float(np.max(np.abs(y_pt - y_cpp)))
        self.assertLess(max_diff, 1e-5)

    def test_dll_native_training_and_binary_roundtrip(self):
        g = torch.Generator().manual_seed(1202)
        x_tr = torch.randn(384, 16, generator=g)
        y_tr = (x_tr[:, 0] + 0.65 * x_tr[:, 1] * x_tr[:, 2] > 0).long()
        x_te = torch.randn(256, 16, generator=g)
        y_te = (x_te[:, 0] + 0.65 * x_te[:, 1] * x_te[:, 2] > 0).long()

        nat = NativeConceptNetHandle.create(self.lib, in_dim=16, h1=96, h2=48, out_dim=2, use_skip=True, seed=1202)
        nat.train_cls(x_tr.numpy(), y_tr.numpy(), steps=80, lr=0.006, wd=0.015, seed=1202)
        pred = nat.forward_np(x_te.numpy()).argmax(axis=1)
        acc = float((pred == y_te.numpy()).mean())
        self.assertGreaterEqual(acc, 0.85)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "net.bin"
            nat.save(p)
            loaded = NativeConceptNetHandle.load(self.lib, p)
            self.assertTrue(np.array_equal(nat.forward_np(x_te.numpy()), loaded.forward_np(x_te.numpy())))

    def test_gauntlet_v4_stage0_and_stage1_pass_on_cpp_bridge(self):
        g = torch.Generator().manual_seed(1203)
        x = torch.randn(128, 16, generator=g)
        y = (x[:, 0] > 0).long()
        nat = NativeConceptNetHandle.create(self.lib, in_dim=16, h1=96, h2=48, out_dim=2, use_skip=True, seed=1203)
        bridge = Xavier12CppSkillBridge(nat).eval()
        adapter = GauntletBridge.build_live_adapter(
            model_id="x12cpp_unit", architecture_id="Xavier12CppSkill",
            module=bridge, io_contract="numeric_readout", device="cpu",
            predict_numeric_fn=bridge.numeric,
        )
        data = {
            "train": [{"facts": v, "parent_id": f"tr-{i}", "gold": str(t)} for i, (v, t) in enumerate(zip(x[:32].tolist(), y[:32].tolist()))],
            "eval": [{"facts": v, "parent_id": f"ev-{i}", "gold": str(t)} for i, (v, t) in enumerate(zip(x[32:64].tolist(), y[32:64].tolist()))],
        }
        with tempfile.TemporaryDirectory() as td:
            g0 = GauntletBridge.run_v4_stage0_preflight(
                adapter, fail_fast=True, dataset=data, out_dir=Path(td) / "g0",
                loss_fn=lambda w: F.cross_entropy(w[None], w.new_tensor([1], dtype=torch.long)),
            )
            self.assertFalse(g0["has_adapter_error"])
            self.assertEqual(g0["counts"]["FAIL"], 0)
            s1 = GauntletBridge.run_v4_stage1_checkpoint(adapter, out_dir=Path(td) / "s1")
            self.assertFalse(s1["has_adapter_error"])
            self.assertEqual(s1["counts"]["FAIL"], 0)

    def test_seq_selftest_finite_diff_gradients_and_roundtrip(self):
        res = subprocess.run([str(self.exe), "--selftest-seq"], capture_output=True, text=True, check=True)
        self.assertIn("status=PASS", res.stdout)

    def test_seq_dll_score_choices_and_ablation(self):
        nat = NativeSeqModelHandle.create(self.lib, d_model=32, d_ff=64, max_k=3, max_seq=64, seed=12801)
        bridge = Xavier12SeqCppBridge(nat).eval()
        h0 = nat.weight_hash()
        s_clean = bridge.score_choices(["x0=2 ; ops=add2"], [["ANSWER:4", "ANSWER:5"]], ablation_mode=0)[0]["ANSWER:4"]
        s_mute = bridge.score_choices(["x0=2 ; ops=add2"], [["ANSWER:4", "ANSWER:5"]], ablation_mode=1)[0]["ANSWER:4"]
        s_k1 = bridge.score_choices(["x0=2 ; ops=add2"], [["ANSWER:4", "ANSWER:5"]], max_k=1)[0]["ANSWER:4"]
        self.assertGreater(abs(s_clean - s_mute), 1e-6)
        self.assertGreater(abs(s_clean - s_k1), 1e-4)
        self.assertEqual(h0, nat.weight_hash())


if __name__ == "__main__":
    unittest.main()
