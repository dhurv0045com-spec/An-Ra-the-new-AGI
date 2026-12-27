"""Unit, parity, cold-resume, standalone-inference, and CUDA tests for Xavier Musk C17."""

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

from research.green.xavier_musk_bridge import (
    MUSK_BACKEND_CPU_AVX2,
    MUSK_BACKEND_SCALAR_REF,
    MuskConceptNetHandle,
    MuskSeqHandle,
    NativeMuskLib,
    default_musk_lib_path,
    parse_musk_selftest,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRATCH_ROOT = Path(
    r"C:\Users\ankit\.gemini\antigravity\brain\6db0c907-7893-4c42-b770-9ad821490954\scratch"
)
MUSK_BUILD = Path(os.environ.get("XAVIER_MUSK_BUILD_DIR", str(SCRATCH_ROOT / "xavier_musk_build")))
CPP_BUILD = Path(os.environ.get("XAVIER12_CPP_BUILD_DIR", str(SCRATCH_ROOT / "xavier12_cpp_build")))


def _musk_env() -> dict[str, str]:
    env = dict(os.environ)
    tlib = Path(torch.__file__).resolve().parent / "lib"
    if tlib.is_dir():
        key = "PATH" if sys.platform.startswith("win") else "LD_LIBRARY_PATH"
        env[key] = str(tlib) + (os.pathsep + env[key] if env.get(key) else "")
    return env


def _write_tiny_x12q(path: Path, n: int = 32) -> None:
    with open(path, "wb") as f:
        f.write(b"X12Q")
        f.write(struct.pack("<II", 1, n))
        for i in range(n):
            a = (i % 7) + 1
            b = ((i * 3) % 7) + 1
            pb = f"[V4_CF] a={a} ; b={b} | Q: sum?\nANS: ".encode("utf-8")
            gb = f"ANSWER:{a + b}".encode("utf-8")
            ds = [f"ANSWER:{a + b + 1}".encode("utf-8"), f"ANSWER:{a + b + 2}".encode("utf-8")]
            f.write(struct.pack("<I", len(pb))); f.write(pb)
            f.write(struct.pack("<I", len(gb))); f.write(gb)
            f.write(struct.pack("<I", len(ds)))
            for d in ds:
                f.write(struct.pack("<I", len(d))); f.write(d)


def _exe(build_dir: Path, stem: str) -> Path:
    return build_dir / (f"{stem}.exe" if sys.platform.startswith("win") else stem)


class TestXavierMuskC17(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.exe = _exe(MUSK_BUILD, "xavier_musk")
        cls.infer_exe = _exe(MUSK_BUILD, "xavier_musk_infer")
        cls.ubsan_exe = _exe(MUSK_BUILD, "xavier_musk_ubsan")
        cls.lib_path = default_musk_lib_path(MUSK_BUILD)
        if not cls.exe.is_file() or not cls.infer_exe.is_file() or not cls.lib_path.is_file():
            raise unittest.SkipTest(f"Xavier Musk build not found at {MUSK_BUILD}")
        cls.lib = NativeMuskLib(cls.lib_path)

    def test_01_selftest_o3_and_ubsan(self) -> None:
        for label, bin_p in [("O3", self.exe), ("UBSan", self.ubsan_exe)]:
            if not bin_p.is_file():
                continue
            proc = subprocess.run([str(bin_p), "--selftest"], capture_output=True, text=True, env=_musk_env(), check=True)
            parsed = parse_musk_selftest(proc.stdout.strip().splitlines()[-1])
            self.assertEqual(parsed["status"], "PASS", f"{label} selftest failed: {proc.stdout}\n{proc.stderr}")
            self.assertGreaterEqual(float(parsed["min_cos"]), 0.999)
            self.assertLessEqual(float(parsed["sfpe_drift"]), 1e-13)
            self.assertLessEqual(float(parsed["gnp_drift"]), 1e-12)
            self.assertLessEqual(float(parsed["kv_erase"]), 1e-14)
            self.assertLessEqual(float(parsed["kv_unrelated"]), 1e-14)
            self.assertEqual(parsed["hash_eq"], 1)
            self.assertEqual(parsed["corrupt_caught"], 1)

    def test_02_x12s_interop_and_parity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            xp = Path(td) / "shared.x12s"
            m = MuskSeqHandle.create(self.lib, d_model=64, n_heads=4, d_kv=16, d_ff=128, max_k=3, max_seq=320, seed=12801)
            self.assertEqual(m.param_count(), 124485)
            m.save_x12s(xp)
            m_re = MuskSeqHandle.load_x12s(self.lib, xp)
            self.assertEqual(m.weight_hash(), m_re.weight_hash())
            p = "[V4_COMPOSITION] x0=3 ; ops=add2,mul2 | Q: final?\nANS: "
            c = "ANSWER:10"
            s_ref, _, _ = m_re.score_candidate(p, c, backend=MUSK_BACKEND_SCALAR_REF)
            s_avx, _, _ = m_re.score_candidate(p, c, backend=MUSK_BACKEND_CPU_AVX2)
            self.assertLess(abs(s_ref - s_avx), 1e-4)

            cpp_dll = CPP_BUILD / ("xavier12_cpp.dll" if sys.platform.startswith("win") else "libxavier12_cpp.so")
            if cpp_dll.is_file():
                from research.green.xavier12_cpp_bridge import NativeSeqModelHandle, NativeXavier12Lib
                clib = NativeXavier12Lib(cpp_dll)
                cm = NativeSeqModelHandle.load(clib, xp)
                self.assertEqual(cm.param_count(), 124485)
                s_cpp, _, _ = cm.score_candidate(p, c)
                self.assertLess(abs(s_avx - s_cpp), 1e-4, f"C17={s_avx} vs C++20={s_cpp}")

    def test_03_cold_process_xmsk_resume_bit_exact(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            corp = tdir / "tiny.x12q"
            _write_tiny_x12q(corp, n=32)
            full_ckpt = tdir / "full12.xmsk"
            mid_ckpt = tdir / "mid6.xmsk"
            res_ckpt = tdir / "res12.xmsk"
            common = [
                "--corpus", str(corp), "--d-model", "32", "--d-ff", "48", "--max-k", "3", "--max-seq", "96",
                "--batch", "4", "--threads", "2", "--lr", "3e-3", "--seed", "7711", "--total-steps", "12",
                "--backend", "avx2",
            ]
            p_full = subprocess.run(
                [str(self.exe), "--train-seq", *common, "--steps", "12", "--out-xmsk", str(full_ckpt)],
                capture_output=True, text=True, env=_musk_env(), check=True,
            )
            p_a = subprocess.run(
                [str(self.exe), "--train-seq", *common, "--steps", "6", "--out-xmsk", str(mid_ckpt)],
                capture_output=True, text=True, env=_musk_env(), check=True,
            )
            p_b = subprocess.run(
                [str(self.exe), "--train-seq", *common, "--resume", str(mid_ckpt), "--steps", "6", "--out-xmsk", str(res_ckpt)],
                capture_output=True, text=True, env=_musk_env(), check=True,
            )
            r_full = json.loads(p_full.stdout.strip().splitlines()[-1])
            r_a = json.loads(p_a.stdout.strip().splitlines()[-1])
            r_b = json.loads(p_b.stdout.strip().splitlines()[-1])
            self.assertEqual(r_a["end_step"], 6)
            self.assertEqual(r_b["start_step"], 6)
            self.assertEqual(r_b["end_step"], 12)
            self.assertEqual(r_full["weight_hash"], r_b["weight_hash"])
            self.assertAlmostEqual(r_full["last_loss"], r_b["last_loss"], places=6)

    def test_04_standalone_infer_engine_and_corruption(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            xmsk = tdir / "m.xmsk"
            x12s = tdir / "m.x12s"
            m = MuskSeqHandle.create(self.lib, d_model=32, n_heads=4, d_kv=8, d_ff=48, max_k=3, max_seq=96, seed=909)
            m.save_xmsk(xmsk)
            m.save_x12s(x12s)
            scores = {}
            for ck in (xmsk, x12s):
                for k in (1, 2, 3):
                    proc = subprocess.run(
                        [str(self.infer_exe), "--ckpt", str(ck), "--prompt", "a=3;b=5;a", "--cand", "3", "--max-k", str(k)],
                        capture_output=True, text=True, check=True,
                    )
                    j = json.loads(proc.stdout.strip())
                    self.assertEqual(j["status"], "OK")
                    self.assertEqual(j["steps_exec"], k)
                    scores[(ck.suffix, k)] = j["score"]
            self.assertAlmostEqual(scores[(".xmsk", 3)], scores[(".x12s", 3)], places=6)
            self.assertNotEqual(scores[(".xmsk", 1)], scores[(".xmsk", 3)])

            # Ablation check
            p_mute = subprocess.run(
                [str(self.infer_exe), "--ckpt", str(xmsk), "--prompt", "a=3;b=5;a", "--cand", "3", "--ablate", "1"],
                capture_output=True, text=True, check=True,
            )
            self.assertNotEqual(json.loads(p_mute.stdout.strip())["score"], scores[(".xmsk", 3)])

            # Greedy generation
            p_gen = subprocess.run(
                [str(self.infer_exe), "--ckpt", str(xmsk), "--prompt", "a=3;", "--gen", "8"],
                capture_output=True, text=True, check=True,
            )
            self.assertEqual(json.loads(p_gen.stdout.strip())["generated_len"], 8)

            # Corrupt checkpoint must fail with nonzero exit code
            bad = tdir / "bad.xmsk"
            raw = bytearray(xmsk.read_bytes())
            raw[len(raw) // 2] ^= 0xFF
            bad.write_bytes(raw)
            p_bad = subprocess.run(
                [str(self.infer_exe), "--ckpt", str(bad), "--prompt", "a=3;", "--cand", "3"],
                capture_output=True, text=True,
            )
            self.assertNotEqual(p_bad.returncode, 0)

    def test_05_cuda_cnet_parity_and_honest_caps(self) -> None:
        caps = self.lib.cuda_caps()
        if not caps["available"]:
            self.skipTest("CUDA unavailable on this host")
        self.assertFalse(caps["supports_fp4"])  # honest for sm_75 and sm_89
        rng = np.random.default_rng(12901)
        x = rng.standard_normal((256, 16)).astype(np.float32)
        y = ((x[:, 0] + 0.65 * x[:, 1] * x[:, 2]) > 0).astype(np.int64)
        nc = MuskConceptNetHandle.create(self.lib, seed=12001)
        ng = MuskConceptNetHandle.create(self.lib, seed=12001)
        nc.train_cls(x, y, steps=80, lr=5e-3, wd=0.015, backend=MUSK_BACKEND_CPU_AVX2)
        timings = ng.train_cls_cuda(x, y, steps=80, lr=5e-3, wd=0.015)
        self.assertGreater(timings["train_ms"], 0.0)
        oc = nc.forward_np(x)
        og = ng.forward_np(x)
        self.assertLess(float(np.abs(oc - og).max()), 1e-3)
        self.assertEqual(float((oc.argmax(1) == y).mean()), float((og.argmax(1) == y).mean()))


if __name__ == "__main__":
    unittest.main()
