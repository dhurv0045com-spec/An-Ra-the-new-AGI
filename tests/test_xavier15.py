"""Comprehensive unit, parity, L10-RESUME, causal-kill & IVIL v3.0.0 gate tests for Xavier 15."""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from anra_v5.palantiri import (
    GauntletBridge,
    HardwareAttestation,
    audit_hardware_precision_honesty,
    audit_true_parameter_count,
    verify_interrupt_resume_bit_exactness,
)
from research.green.xavier15 import (
    Xavier15Config,
    Xavier15ContinualCore,
    Xavier15Torch,
    build_xavier15_ivil_subject,
)
from research.green.xavier15_bridge import (
    X15_BACKEND_CPU_AVX2,
    X15_BACKEND_SCALAR_REF,
    NativeX15Lib,
    X15NativeHandle,
    default_x15_lib_path,
    parse_x15_selftest,
    x15_env,
    x15_exe_path,
)

SCRATCH = Path(r"C:\Users\ankit\.gemini\antigravity\brain\6db0c907-7893-4c42-b770-9ad821490954\scratch")
X15_BUILD = Path(os.environ.get("XAVIER15_BUILD_DIR", str(SCRATCH / "xavier15_build")))


def _write_tiny_x12q(path: Path, n: int = 32) -> None:
    with open(path, "wb") as f:
        f.write(b"X12Q")
        f.write(struct.pack("<II", 1, n))
        for i in range(n):
            a, b = (i % 7) + 1, ((i * 3) % 7) + 1
            pb = f"[V4_CF] a={a} ; b={b} | Q: sum?\nANS: ".encode("utf-8")
            gb = f"ANSWER:{a + b}".encode("utf-8")
            ds = [f"ANSWER:{a + b + 1}".encode("utf-8"), f"ANSWER:{a + b + 2}".encode("utf-8")]
            f.write(struct.pack("<I", len(pb))); f.write(pb)
            f.write(struct.pack("<I", len(gb))); f.write(gb)
            f.write(struct.pack("<I", len(ds)))
            for d in ds:
                f.write(struct.pack("<I", len(d))); f.write(d)


class TestXavier15(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.exe = x15_exe_path(X15_BUILD, "xavier15")
        cls.infer_exe = x15_exe_path(X15_BUILD, "xavier15_infer")
        cls.ubsan_exe = x15_exe_path(X15_BUILD, "xavier15_ubsan")
        cls.lib_path = default_x15_lib_path(X15_BUILD)
        if not cls.exe.is_file() or not cls.infer_exe.is_file() or not cls.lib_path.is_file():
            raise unittest.SkipTest(f"Xavier 15 build not found at {X15_BUILD}")
        cls.lib = NativeX15Lib(cls.lib_path)

    def test_01_selftest_o3_and_ubsan(self) -> None:
        for label, bin_p in [("O3", self.exe), ("UBSan", self.ubsan_exe)]:
            if not bin_p.is_file():
                continue
            proc = subprocess.run([str(bin_p), "--selftest"], capture_output=True, text=True, env=x15_env(), check=True)
            parsed = parse_x15_selftest(proc.stdout.strip().splitlines()[-1])
            self.assertEqual(parsed["status"], "PASS", f"{label}: {proc.stdout}\n{proc.stderr}")
            self.assertGreaterEqual(float(parsed["min_cos"]), 0.999)
            self.assertEqual(float(parsed["max_future_leak"]), 0.0)
            self.assertLessEqual(float(parsed["sfpe_12task_drift"]), 1e-12)
            self.assertLessEqual(float(parsed["orth_err"]), 1e-12)
            self.assertLessEqual(float(parsed["kv_erase"]), 1e-14)
            self.assertEqual(parsed["hash_eq"], 1)
            self.assertEqual(parsed["corrupt_caught"], 1)

    def test_02_c17_pytorch_cuda_x15m_parity_and_param_audit(self) -> None:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(15002)
        cfg = Xavier15Config.compact()
        tm = Xavier15Torch(cfg).to(dev).eval()
        with tempfile.TemporaryDirectory() as td:
            xp = Path(td) / "twin.x15m"
            tm.export_x15m(xp)
            nh = X15NativeHandle.load_x15m(self.lib, xp, vocab_size=cfg.vocab_size)
            self.assertEqual(tm.param_count(), nh.param_count())
            audit = audit_true_parameter_count(tm.param_count(), reported_param_count=nh.param_count())
            self.assertTrue(audit["passed"], audit)

            toks = np.array([ord(c) for c in "a=3;b=5;a+b="], dtype=np.int32)
            with torch.inference_mode():
                t_meta = tm.forward_with_meta(torch.from_numpy(toks[None]).long().to(dev))
                t_lg = t_meta["logits"][0].float().cpu().numpy()
                t_cf = t_meta["conf"][0].float().cpu().numpy()
            c_lg, c_cf, c_k, c_ek = nh.forward_logits(toks, backend=X15_BACKEND_CPU_AVX2)
            r_lg, _, _, _ = nh.forward_logits(toks, backend=X15_BACKEND_SCALAR_REF)
            max_diff_pt = float(np.abs(t_lg - c_lg).max())
            max_diff_cf = float(np.abs(t_cf - c_cf).max())
            max_diff_ref = float(np.abs(r_lg - c_lg).max())
            self.assertLess(max_diff_pt, 1e-4, f"PyTorch({dev}) vs C17 logit diff={max_diff_pt}")
            self.assertLess(max_diff_cf, 1e-5, f"PyTorch({dev}) vs C17 conf diff={max_diff_cf}")
            self.assertLess(max_diff_ref, 1e-4, f"Scalar vs AVX2 logit diff={max_diff_ref}")
            self.assertEqual(c_k, cfg.max_thought_steps)
            self.assertAlmostEqual(float(t_meta["exp_steps"].mean().item()), c_ek, places=4)

            # Verify Xavier15Torch.load_x15m roundtrip
            tm2 = Xavier15Torch.load_x15m(xp, device=dev).eval()
            with torch.inference_mode():
                y2 = tm2(torch.from_numpy(toks[None]).long().to(dev))[0].float().cpu().numpy()
            self.assertLess(float(np.abs(t_lg - y2).max()), 1e-6)

            # Verify scale_20m preset hits ~20M true params
            p20 = Xavier15Torch(Xavier15Config.scale_20m()).param_count()
            self.assertGreater(p20, 18_000_000)
            self.assertLess(p20, 23_000_000)

    def test_03_stage0_causal_kill_gate_and_ivil_v3_hook_preflight(self) -> None:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        tm = Xavier15Torch(Xavier15Config.compact()).to(dev).eval()
        subj = build_xavier15_ivil_subject(tm, build_dir=X15_BUILD, device=dev)

        kill = GauntletBridge.run_ivil_stage0_kill_gate(subj, require_causal_mask=True, fail_fast=True)
        self.assertTrue(kill["passed"], f"Stage-0 kill gate failed: {kill}")

        hv = GauntletBridge.validate_ivil_subject_hooks(subj)
        self.assertTrue(hv["passed"], f"Hook schema errors: {hv['hook_errors']}")
        self.assertEqual(hv["adapter_error_count"], 0, hv)

    def test_04_l10_resume_bit_exact_cold_process(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            corp = tdir / "tiny.x12q"
            _write_tiny_x12q(corp, n=32)
            full_p, mid_p, res_p = tdir / "full12.x15m", tdir / "mid6.x15m", tdir / "res12.x15m"
            common = [
                "--corpus", str(corp), "--batch", "4", "--threads", "2", "--lr", "3e-3",
                "--seed", "15711", "--total-steps", "12", "--backend", "avx2",
            ]
            pf = subprocess.run([str(self.exe), "--train-seq", *common, "--steps", "12", "--out-x15m", str(full_p)], capture_output=True, text=True, env=x15_env(), check=True)
            pa = subprocess.run([str(self.exe), "--train-seq", *common, "--steps", "6", "--out-x15m", str(mid_p)], capture_output=True, text=True, env=x15_env(), check=True)
            pb = subprocess.run([str(self.exe), "--train-seq", *common, "--resume", str(mid_p), "--steps", "6", "--out-x15m", str(res_p)], capture_output=True, text=True, env=x15_env(), check=True)
            rf = json.loads(pf.stdout.strip().splitlines()[-1])
            ra = json.loads(pa.stdout.strip().splitlines()[-1])
            rb = json.loads(pb.stdout.strip().splitlines()[-1])
            self.assertEqual(ra["end_step"], 6)
            self.assertEqual(rb["start_step"], 6)
            self.assertEqual(rb["end_step"], 12)
            self.assertEqual(rf["weight_hash"], rb["weight_hash"])
            self.assertEqual(rf["data_cursor"], rb["data_cursor"])
            self.assertAlmostEqual(rf["last_loss"], rb["last_loss"], places=6)

        # Run Palantiri L10 official L10-RESUME shield directly on the REAL C17 binary!
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            corp = tdir / "l10_res.x12q"
            _write_tiny_x12q(corp, n=32)

            def _c17_runner(*, total_steps: int, resume_at_step: int | None) -> dict:
                base = [
                    str(self.exe), "--train-seq", "--corpus", str(corp),
                    "--batch", "4", "--threads", "2", "--lr", "3e-3",
                    "--seed", "15888", "--total-steps", str(total_steps), "--backend", "avx2",
                ]
                if resume_at_step is None:
                    out_p = tdir / "unint.x15m"
                    p = subprocess.run([*base, "--steps", str(total_steps), "--out-x15m", str(out_p)], capture_output=True, text=True, env=x15_env(), check=True)
                    r = json.loads(p.stdout.strip().splitlines()[-1])
                else:
                    mid_p = tdir / "mid.x15m"
                    end_p = tdir / "end.x15m"
                    subprocess.run([*base, "--steps", str(resume_at_step), "--out-x15m", str(mid_p)], capture_output=True, text=True, env=x15_env(), check=True)
                    p = subprocess.run([*base, "--resume", str(mid_p), "--steps", str(total_steps - resume_at_step), "--out-x15m", str(end_p)], capture_output=True, text=True, env=x15_env(), check=True)
                    r = json.loads(p.stdout.strip().splitlines()[-1])
                return {
                    "weight_hash": str(r["weight_hash"]),
                    "opt_step": int(r["end_step"]),
                    "data_cursor": int(r["data_cursor"]),
                    "last_loss": float(r["last_loss"]),
                }

            lr_chk = verify_interrupt_resume_bit_exactness(_c17_runner, total_steps=12, resume_at_step=6)
            self.assertTrue(lr_chk["passed"], lr_chk)

    def test_05_standalone_infer_verify_and_corruption(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            xp = tdir / "m.x15m"
            nh = X15NativeHandle.create_compact(self.lib, seed=15909)
            nh.save_x15m(xp)
            scores = {}
            for k in (1, 2, 3):
                pr = subprocess.run([str(self.infer_exe), "--ckpt", str(xp), "--prompt", "a=3;b=5;a", "--cand", "3", "--max-k", str(k)], capture_output=True, text=True, check=True)
                j = json.loads(pr.stdout.strip())
                self.assertEqual(j["status"], "OK")
                self.assertEqual(j["steps_exec"], k)
                scores[k] = j["score"]
            self.assertNotEqual(scores[1], scores[3])

            pv = subprocess.run([str(self.infer_exe), "--ckpt", str(xp), "--prompt", "a=3;b=5;a", "--cand", "3", "--verify"], capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(pv.stdout.strip())["status"], "OK")

            pa = subprocess.run([str(self.infer_exe), "--ckpt", str(xp), "--prompt", "a=3;b=5;a", "--cand", "3", "--ablate", "1"], capture_output=True, text=True, check=True)
            self.assertNotEqual(json.loads(pa.stdout.strip())["score"], scores[3])

            pg = subprocess.run([str(self.infer_exe), "--ckpt", str(xp), "--prompt", "a=3;", "--gen", "8"], capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(pg.stdout.strip())["generated_len"], 8)

            bad = tdir / "bad.x15m"
            raw = bytearray(xp.read_bytes())
            raw[len(raw) // 2] ^= 0xFF
            bad.write_bytes(raw)
            pb = subprocess.run([str(self.infer_exe), "--ckpt", str(bad), "--prompt", "a=3;", "--cand", "3"], capture_output=True, text=True)
            self.assertNotEqual(pb.returncode, 0)

    def test_06_continual_12_tasks_and_tombstone_kv(self) -> None:
        core = Xavier15ContinualCore(16, 16, 16, seed=15011)
        x0 = np.eye(16, dtype=np.float64)[:4]
        y0 = core.forward(x0)
        for t in range(12):
            d = core.w.shape[1]
            xt = np.zeros((4, d), dtype=np.float64)
            for s in range(4):
                xt[s, s if t == 0 else (d - 4 + s)] = 1.0
            oe = core.consolidate(xt, max_new=4)
            self.assertLessEqual(oe, 1e-12)
            core.expand_sfpe(2, 2)
            x0e = np.pad(x0, ((0, 0), (0, core.w.shape[1] - 16)))
            self.assertLessEqual(float(np.abs(core.forward(x0e)[:, :16] - y0).max()), 1e-12)

        rng = np.random.default_rng(15099)
        Q, _ = np.linalg.qr(rng.standard_normal((16, 16)))
        v0, v1 = rng.standard_normal(16), rng.standard_normal(16)
        core.kv_write(Q[:, 0], v0, 1.0)
        core.kv_write(Q[:, 1], v1, 1.0)
        self.assertLessEqual(core.kv_erase(Q[:, 0]), 1e-14)
        self.assertLessEqual(float(np.linalg.norm(core.kv_query(Q[:, 1]) - v1)), 1e-14)

    def test_07_hardware_precision_honesty(self) -> None:
        t4 = HardwareAttestation(device_name="Tesla T4", sm=75, fp16_tc=True, bf16=False, fp8=False, fp4=False)
        bad = audit_hardware_precision_honesty(t4, ["fp32", "bf16", "fp4"])
        self.assertFalse(bad["passed"])
        good = audit_hardware_precision_honesty(t4, ["fp32", "fp16_tc"])
        self.assertTrue(good["passed"], good)


if __name__ == "__main__":
    unittest.main()
