"""Unit, Causality, Parity, DIA-10..13, Continual Store & IVIL v3.0.0 Tests for Xavier 16."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from anra_v5.palantiri import GauntletBridge
from gauntlet.ivil import run_ivil_suite
from research.green.xavier16.experiments_e01_e32 import evaluate_previous_23_ledger
from research.green.xavier16.memory_and_dia import Xavier16ContinualStore, run_dia_autonomous_suite
from research.green.xavier16.model import (
    Xavier16,
    Xavier16Config,
    audit_grad_connectivity,
    build_xavier16_ivil_subject,
    build_xavier16_v4_hooks,
    load_x16_checkpoint,
    save_x16_checkpoint,
    x16_composite_loss,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestXavier16(unittest.TestCase):
    def test_scale_22m_param_budget_in_20_to_24m(self) -> None:
        m = Xavier16(Xavier16Config.scale_22m())
        n = m.param_count()
        self.assertGreaterEqual(n, 20_000_000, f"scale_22m too small: {n}")
        self.assertLessEqual(n, 24_000_000, f"scale_22m too large: {n}")

    def test_grad_connectivity_100pct_and_finite(self) -> None:
        m = Xavier16(Xavier16Config.compact())
        audit = audit_grad_connectivity(m, "cpu")
        self.assertEqual(audit["connected_fraction"], 1.0, f"Disconnected: {audit['disconnected_names']}")
        self.assertEqual(audit["nonzero_grad_fraction"], 1.0, f"Zero-grad: {audit['disconnected_names']}")

    def test_arch05_zero_future_leak_k1_2_4_8(self) -> None:
        torch.manual_seed(16005)
        m = Xavier16(Xavier16Config.compact()).eval()
        ta = torch.randint(33, 120, (2, 24))
        tb = ta.clone()
        tb[:, 14:] = (tb[:, 14:] + 23) % 90 + 33
        for k in (1, 2, 4, 8):
            with torch.inference_mode():
                leak = float((m(ta, max_k=k)[:, :14, :] - m(tb, max_k=k)[:, :14, :]).abs().max().item())
            self.assertEqual(leak, 0.0, f"Future leak detected at K={k}: {leak}")

    def test_cuda_i02_bit_exact_choices_and_ablation(self) -> None:
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(16006)
        m = Xavier16(Xavier16Config.compact()).to(dev).eval()
        ps = ["CF(A) p0=2;q1=5 => p0?", "COMP(A) f=2t+1%7;g=t+3%7;x=1;f(g(x))?"]
        cs = [["2", "5", "0"], ["2", "4", "6"]]
        batched = m.choices(ps, cs, mode=0)
        serial = [m.choices([p], [c], mode=0)[0] for p, c in zip(ps, cs, strict=True)]
        for b, s in zip(batched, serial, strict=True):
            for k in b:
                self.assertEqual(b[k], s[k], f"Serial vs batched mismatch on {dev}: {b[k]} vs {s[k]}")
        muted = m.choices([ps[0]], [cs[0]], mode=1)[0]
        shammed = m.choices([ps[0]], [cs[0]], mode=2)[0]
        self.assertGreater(abs(batched[0]["2"] - muted["2"]), 1e-6)
        self.assertGreater(abs(batched[0]["2"] - shammed["2"]), 1e-6)

    def test_atomic_checkpoint_and_gnp_resume(self) -> None:
        m = Xavier16(Xavier16Config.compact())
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        toks = torch.randint(33, 120, (2, 20))
        tgts = torch.randint(33, 120, (2, 20))
        msk = torch.ones(2, 20)
        rank = m.consolidate_all(toks, max_rank=8)
        self.assertGreater(rank, 0)
        meta = m.forward_with_meta(toks)
        loss, _ = x16_composite_loss(meta, tgts, msk)
        loss.backward()
        res = m.protected_step(opt)
        self.assertLess(res, 1e-5)

        with tempfile.TemporaryDirectory() as td:
            cp = Path(td) / "x16.pt"
            digest = save_x16_checkpoint(cp, m, optimizer=opt, step=1, tokens_seen=40, stage="A", seed=16101)
            self.assertEqual(len(digest), 64)
            m.eval()
            with torch.inference_mode():
                y0 = m(toks)
            m2, payload = load_x16_checkpoint(cp, device="cpu")
            self.assertEqual(payload["step"], 1)
            self.assertEqual(m2.global_block.consolidated_rank, rank)
            with torch.inference_mode():
                y1 = m2(toks)
            self.assertEqual(float((y0 - y1).abs().max().item()), 0.0)

    def test_continual_store_and_dia_suite(self) -> None:
        st = Xavier16ContinualStore(16, 16, 16, seed=16001)
        rng = np.random.default_rng(16001)
        Q, _ = np.linalg.qr(rng.standard_normal((16, 16)))
        v0, v1 = rng.standard_normal(16), rng.standard_normal(16)
        st.kv_write(Q[:, 0], v0, key_id="a")
        st.kv_write(Q[:, 1], v1, key_id="b")
        er = st.kv_erase(Q[:, 0], key_id="a")
        self.assertLess(er, 1e-13)
        self.assertLess(float(np.linalg.norm(st.kv_query(Q[:, 1], key_id="b") - v1)), 1e-13)

        dia = run_dia_autonomous_suite(seed=16101, fast=True)
        self.assertGreaterEqual(dia["E08_rule_discovery"]["exact_discovery_rate"], 0.99)
        self.assertGreater(
            dia["E10_E19_exploration_eig"]["strategies"]["dia12_eig"]["unqueried_accuracy"],
            dia["E10_E19_exploration_eig"]["strategies"]["passive"]["unqueried_accuracy"],
        )
        self.assertLess(dia["E12_continual_32task"]["max_old_drift"], 1e-11)
        self.assertLess(dia["e11_e21_world_repair"]["collateral_forgetting"], 1e-13)
        self.assertGreater(dia["dia13_negative_evidence"]["dia13_elim_success"], dia["dia13_negative_evidence"]["hit_only_success"])
        self.assertGreater(dia["dia11_rare_skill_floor"]["preserved_correct"], dia["dia11_rare_skill_floor"]["suppressed_correct"])
        self.assertTrue(dia["e27_persistent_recovery"]["exact"])

    def test_previous_23_ledger_reads_repo_json(self) -> None:
        m = Xavier16(Xavier16Config.compact()).eval()
        led = evaluate_previous_23_ledger(m, torch.device("cpu"), REPO_ROOT)
        self.assertEqual(led["prior_previous_failure_count"], 23)
        self.assertEqual(led["prior_x142_full_failure_count"], 24)
        self.assertTrue(led["all_in_v4_fewshot_adapt"])
        self.assertTrue(led["separate_xavier141_reference"]["available"])

    def test_gauntlet_stage0_and_ivil_v3_zero_adapter_errors(self) -> None:
        m = Xavier16(Xavier16Config.compact()).eval()
        hooks = build_xavier16_v4_hooks(m, device="cpu")
        tp = int(hooks["true_param_count"])
        adp = GauntletBridge.build_live_adapter(
            model_id="x16_ut",
            architecture_id="Xavier16",
            io_contract="choice_scorer",
            module=hooks["module"],
            device="cpu",
            score_choices_fn=hooks["score_choices_fn"],
            forward_logits_fn=hooks["forward_logits_fn"],
            ablate_fn=hooks["ablate_fn"],
            stopping_diag_fn=hooks["stopping_diag_fn"],
            true_param_count=tp,
            param_count_fn=lambda tp=tp: tp,
            is_native_runtime=True,
        )
        with tempfile.TemporaryDirectory() as td:
            s0 = GauntletBridge.run_v4_stage0_preflight(
                adp,
                fail_fast=False,
                out_dir=Path(td) / "stage0",
                loss_fn=lambda w: torch.nn.functional.cross_entropy(w[None], w.new_tensor([1], dtype=torch.long)),
            )
            self.assertEqual(s0.get("counts", {}).get("ADAPTER_ERROR", 0), 0, f"Stage0 AE: {s0}")
            subj = build_xavier16_ivil_subject(m, subject_id="x16_ut", device="cpu")
            rep = run_ivil_suite([subj], out_dir=Path(td) / "ivil", batch_sizes=(1, 4), bench_repeats=1, run_cross_runtime=False)
        aes = [
            p["probe_id"]
            for sr in rep.get("subjects", [])
            for p in sr.get("probes", [])
            if str(p.get("status", "")).upper() == "ADAPTER_ERROR"
        ]
        self.assertEqual(aes, [], f"IVIL v3 ADAPTER_ERRORs: {aes}")


if __name__ == "__main__":
    unittest.main()
