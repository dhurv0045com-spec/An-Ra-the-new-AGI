"""Comprehensive Test Suite for Xavier 16 Cornerstone.

Covers:
  1. Legacy 900/900 shortcut reproduction + repaired shortcut-free benchmark & 7 adversarial controls
  2. Model scale (`20–24M`), `100%` grad connectivity, `ARCH05=0.0` at `K=1,2,4,8`, CUDA `I02` bit-exact
  3. GAUNTLET v4.0 Stage-0 + IVIL v3.0.0 `0` `ADAPTER_ERROR`s + `IVIL-ALG11=PASS`
  4. BALAH symbolic suites (`DIA-33B`, `DIA-34`, proposed `DIA-34B`, `DIA-13/15`, `Janus B=1731`, `DIA-19D`, `DIA-29/30/31`)
  5. Rust `x16_state` & pure C17 `x16c_infer` TRUE `Xavier16Cornerstone` parity + perturbed-weight MUST FAIL controls
  6. Atomic checkpoint resume, structural dedup, clustered bootstrap CI, and historical 23 replay
"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from anra_v5.palantiri import GauntletBridge
from gauntlet.ivil import run_ivil_suite
from research.green.xavier16_cornerstone.balah_suite import (
    run_dia13_18_janus_carry_suite,
    run_dia19_30_suite,
    run_dia33_34_suite,
)
from research.green.xavier16_cornerstone.benchmark import (
    clustered_bootstrap_ci,
    make_split_dataset,
    replay_historical_23_failures,
    reproduce_legacy_900_shortcut,
    run_adversarial_controls,
    verify_structural_dedup,
)
from research.green.xavier16_cornerstone.c17_infer.c17_bridge import verify_c17_cornerstone_parity
from research.green.xavier16_cornerstone.model import (
    Xavier16Cornerstone,
    Xavier16CornerstoneConfig,
    audit_cornerstone_grad_connectivity,
    build_cornerstone_ivil_subject,
    build_cornerstone_v4_hooks,
    cornerstone_loss,
    load_cornerstone_checkpoint,
    save_cornerstone_checkpoint,
)
from research.green.xavier16_cornerstone.rust_state.rust_bridge import verify_rust_state_parity

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCRATCH = Path(os.environ.get("X16C_SCRATCH", r"C:\Users\ankit\.gemini\antigravity\brain\6db0c907-7893-4c42-b770-9ad821490954\scratch"))


class TestXavier16Cornerstone(unittest.TestCase):
    def test_01_legacy_900_repro_and_repaired_controls(self) -> None:
        rep = reproduce_legacy_900_shortcut()
        self.assertTrue(rep["flaw_reproduced"], f"Expected 900/900 repro: {rep}")
        self.assertEqual(rep["total_hits"], 900)

        a = make_split_dataset("A", n_per_family=6, seed=1)
        b = make_split_dataset("B", n_per_family=6, seed=2)
        d = make_split_dataset("D_unseen_rules", n_per_family=12, seed=3)
        dedup = verify_structural_dedup(a + b, d)
        self.assertTrue(dedup["passed"], f"Overlap detected: {dedup}")

        m = Xavier16Cornerstone(Xavier16CornerstoneConfig.compact()).eval()
        adv = run_adversarial_controls(m, d, torch.device("cpu"))
        self.assertTrue(adv["passed"], f"Adversarial shortcut alert: {adv}")

        ci = clustered_bootstrap_ci({"h1": 1.0, "h2": 1.0, "h3": 1.0, "h4": 0.5}, {"h1": 0.0, "h2": 0.0, "h3": 0.5, "h4": 0.0})
        self.assertTrue(ci["strictly_positive"])

    def test_02_scale_22m_grads_arch05_and_cuda_i02(self) -> None:
        m22 = Xavier16Cornerstone(Xavier16CornerstoneConfig.scale_22m())
        n = m22.param_count()
        self.assertGreaterEqual(n, 20_000_000)
        self.assertLessEqual(n, 24_000_000)

        mc = Xavier16Cornerstone(Xavier16CornerstoneConfig.compact())
        ga = audit_cornerstone_grad_connectivity(mc, "cpu")
        self.assertEqual(ga["connected_fraction"], 1.0, f"Disconnected: {ga['disconnected_names']}")
        self.assertEqual(ga["nonzero_grad_fraction"], 1.0, f"Zero grad: {ga['disconnected_names']}")

        mc.eval()
        ta = torch.randint(33, 120, (2, 24))
        tb = ta.clone(); tb[:, 14:] = (tb[:, 14:] + 21) % 90 + 33
        for k in (1, 2, 4, 8):
            with torch.inference_mode():
                leak = float((mc(ta, max_k=k)[:, :14] - mc(tb, max_k=k)[:, :14]).abs().max().item())
            self.assertEqual(leak, 0.0, f"ARCH05 leak at K={k}: {leak}")

        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        mc = mc.to(dev).eval()
        ps = ["CF(A) p0=2;q1=5=>p0?", "COMP(A) f=2*t+1%7;g=t+3%7;x=1;f(g(x))?"]
        cs = [["2", "5", "0", "3"], ["2", "4", "6", "1"]]
        batched = mc.choices(ps, cs)
        serial = [mc.choices([p], [c])[0] for p, c in zip(ps, cs, strict=True)]
        for b, s in zip(batched, serial, strict=True):
            self.assertEqual(b, s)

    def test_03_atomic_resume_and_historical_23_replay(self) -> None:
        m = Xavier16Cornerstone(Xavier16CornerstoneConfig.compact())
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        toks = torch.randint(33, 120, (2, 16))
        tgts = torch.randint(33, 120, (2, 16))
        rank = m.consolidate_all(toks, max_rank=8)
        self.assertGreater(rank, 0)
        loss, _ = cornerstone_loss(m.forward_with_meta(toks), tgts, torch.ones(2, 16))
        loss.backward()
        res = m.protected_step(opt)
        self.assertLess(res, 1e-5)

        with tempfile.TemporaryDirectory() as td:
            cp = Path(td) / "x16c.pt"
            sha = save_cornerstone_checkpoint(cp, m, optimizer=opt, step=3, tokens_seen=96, data_cursor=6, stage="B", seed=16201)
            self.assertEqual(len(sha), 64)
            m.eval()
            with torch.inference_mode():
                y0 = m(toks)
            m2, pl = load_cornerstone_checkpoint(cp, device="cpu")
            self.assertEqual(pl["data_cursor"], 6)
            self.assertEqual(m2.global_block.consolidated_rank, rank)
            with torch.inference_mode():
                y1 = m2(toks)
            self.assertEqual(float((y0 - y1).abs().max().item()), 0.0)

        h23 = replay_historical_23_failures(m, torch.device("cpu"), REPO_ROOT)
        self.assertEqual(h23["historical_previous_failed_count"], 23)
        self.assertEqual(h23["historical_x142_full_failed_count"], 24)
        self.assertTrue(h23["separate_xavier141_historical_ref"]["available"])

    def test_04_balah_dia_suites(self) -> None:
        d33 = run_dia33_34_suite(fast=True, seed=33001)
        self.assertGreater(d33["dia33b"]["arms"]["hybrid_fwd_rev"]["exact_rate"], d33["dia33b"]["arms"]["wider_forward"]["exact_rate"])
        self.assertEqual(d33["dia33b"]["arms"]["shuffled_labels"]["exact_rate"], 0.0)
        d13 = run_dia13_18_janus_carry_suite(fast=True)
        self.assertEqual(d13["janus_unified_b"]["exact_param_count"], 1731)
        self.assertGreater(d13["switch_last_minus_all_pp"], 0.0)
        d19 = run_dia19_30_suite(fast=True)
        self.assertTrue(d19["dia19d_noisy_2pp_guard"]["confirm_gated_repair"])

    def test_05_native_rust_and_c17_actual_x16c_parity(self) -> None:
        rust_dir = Path(os.environ.get("X16C_RUST_DIR", str(DEFAULT_SCRATCH / "x16c_rust")))
        c17_dir = Path(os.environ.get("X16C_C17_DIR", str(DEFAULT_SCRATCH / "x16c_c17")))
        if rust_dir.is_dir():
            rr = verify_rust_state_parity(rust_dir)
            self.assertEqual(rr["status"], "VERIFIED", f"Rust parity failed: {rr}")
            self.assertTrue(rr["perturbed_control_failed_as_expected"])
            self.assertTrue(rr["rare_skill_ring_protected"])
        if c17_dir.is_dir():
            torch.manual_seed(16201)
            m = Xavier16Cornerstone(Xavier16CornerstoneConfig.compact()).eval()
            cr = verify_c17_cornerstone_parity(m, c17_dir, tol=1e-4)
            self.assertEqual(cr["status"], "VERIFIED", f"C17 X16C parity failed: {cr}")
            self.assertTrue(cr["argmax_exact_match"])
            self.assertTrue(cr["perturbed_control_failed_as_expected"])

    def test_06_gauntlet_stage0_and_ivil_v3_zero_adapter_errors(self) -> None:
        m = Xavier16Cornerstone(Xavier16CornerstoneConfig.compact()).eval()
        hooks = build_cornerstone_v4_hooks(m, device="cpu")
        tp = int(hooks["true_param_count"])
        adp = GauntletBridge.build_live_adapter(
            model_id="x16c_ut", architecture_id="Xavier16Cornerstone", io_contract="choice_scorer",
            module=hooks["module"], device="cpu",
            score_choices_fn=hooks["score_choices_fn"], forward_logits_fn=hooks["forward_logits_fn"],
            ablate_fn=hooks["ablate_fn"], stopping_diag_fn=hooks["stopping_diag_fn"],
            true_param_count=tp, param_count_fn=lambda tp=tp: tp, is_native_runtime=True,
        )
        with tempfile.TemporaryDirectory() as td:
            s0 = GauntletBridge.run_v4_stage0_preflight(
                adp, fail_fast=False, out_dir=Path(td) / "s0",
                loss_fn=lambda w: torch.nn.functional.cross_entropy(w[None], w.new_tensor([1], dtype=torch.long)),
            )
            self.assertEqual(s0.get("counts", {}).get("ADAPTER_ERROR", 0), 0)
            rep = run_ivil_suite(
                [build_cornerstone_ivil_subject(m, subject_id="x16c_ut", device="cpu")],
                out_dir=Path(td) / "ivil", batch_sizes=(1, 4), bench_repeats=1, run_cross_runtime=False,
            )
        aes = [p["probe_id"] for sr in rep["subjects"] for p in sr["probes"] if str(p["status"]).upper() == "ADAPTER_ERROR"]
        self.assertEqual(aes, [], f"IVIL ADAPTER_ERRORs: {aes}")
        alg11 = [p for sr in rep["subjects"] for p in sr["probes"] if p["probe_id"] == "IVIL-ALG11"][0]
        self.assertEqual(alg11["status"], "PASS", f"IVIL-ALG11 failed: {alg11}")


if __name__ == "__main__":
    unittest.main()
