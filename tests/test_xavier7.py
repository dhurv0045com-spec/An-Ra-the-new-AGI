"""Fast unit & observatory-integration tests for Xavier 7 (< 15s total)."""

from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from anra_v5.palantiri import GauntletBridge
from research.green.xavier import Xavier
from research.green.xavier7 import HuberWalshResidualDynamics, Tracker7, Xavier7
from research.green.xavier7_core import (
    FactoredVoCHead,
    HexCoreMuonV4Torch,
    SubspaceLinearV7,
    Xavier7Core,
    parallel_contractive_scan,
    sequential_contractive_scan,
)
from research.green.xavier7_experiences import (
    _build_rule_table,
    _build_sparse_table,
    exp3_paid_active_voi_counterfactual,
    sensor_v7,
    weight_digest,
)


class TestXavier7(unittest.TestCase):
    def test_20m_parameter_parity_and_single_backbone_savings(self):
        x5_core = sum(p.numel() for p in Xavier().core.parameters())
        x7 = Xavier7Core(scale="20m")
        summary = x7.param_summary()
        self.assertGreaterEqual(summary["trainable_params"], 20_000_000)
        self.assertLessEqual(summary["trainable_params"], 23_000_000)
        ratio = summary["trainable_params"] / x5_core
        self.assertGreaterEqual(ratio, 0.97)
        self.assertLessEqual(ratio, 1.03)
        # Single unified backbone saves ~50% vs Xavier 5 dual core+stream copy
        self.assertLess(summary["total_params"], 0.55 * (x5_core * 2))

    def test_parallel_contractive_scan_matches_sequential(self):
        torch.manual_seed(7)
        a = torch.sigmoid(torch.randn(4, 16, 12))
        b = torch.randn(4, 16, 12)
        s_par = parallel_contractive_scan(a, b)
        s_seq = sequential_contractive_scan(a, b)
        self.assertLess(float((s_par - s_seq).abs().max().item()), 1e-5)

    def test_subspace_post_preconditioning_and_sfpe_zero_drift(self):
        torch.manual_seed(11)
        layer = SubspaceLinearV7(16, 8, rank=4, max_prot_rank=8, use_adapter=True)
        acts = torch.randn(64, 16)
        r = layer.set_subspace(acts, energy_threshold=0.80)
        self.assertGreater(r, 0)

        a_prev = layer.a_fast.detach().clone()
        # Simulate diagonal preconditioning update pushing into span(Q1)
        with torch.no_grad():
            layer.a_fast.add_(torch.randn_like(layer.a_fast) * 0.1)
        layer.project_post_step_update_(a_prev)
        delta = layer.a_fast.detach() - a_prev
        leak = float((delta @ layer.q1).abs().max().item())
        self.assertLess(leak, 1e-5)

        x = torch.randn(8, 16)
        y_before = layer(x).detach()
        grown = layer.expand_if_saturated(add_rank=4, force=True, max_total_rank=16)
        self.assertEqual(grown, 4)
        y_after = layer(x).detach()
        self.assertEqual(float((y_before - y_after).abs().max().item()), 0.0)

    def test_hexcore_muon_v4_spectral_cap_and_decoupled_groups(self):
        torch.manual_seed(13)
        model = Xavier7Core(scale="tiny")
        opt = HexCoreMuonV4Torch(model, lr_muon=0.05, lr_adamw=1e-3, lr_gate=2e-3, weyl_check_every=1)
        kinds = {g["kind"] for g in opt.param_groups}
        self.assertIn("muon_state", kinds)
        self.assertIn("muon_attn", kinds)
        self.assertIn("muon_ffn", kinds)
        self.assertIn("gate_adamw", kinds)
        self.assertIn("aux_adamw", kinds)

        x = torch.randn(8, 16)
        y = torch.randint(0, 4, (8, 4))
        out = model(x).reshape(8, 4, 5)[:, :, :4]
        loss = F.cross_entropy(out.flatten(0, 1), y.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        self.assertGreater(opt.weyl_checks, 0)
        # Verify state_scan matrices satisfy strict contraction ||W||_2 <= 1.0 + eps
        for name, p in model.named_parameters():
            if "state_scan" in name and p.ndim == 2 and "gate" not in name:
                sigma = float(torch.linalg.matrix_norm(p.float(), ord=2).item())
                self.assertLessEqual(sigma, 1.0 + 1e-4)

    def test_causal_ablation_weight_immutability_and_viterbi(self):
        torch.manual_seed(19)
        model = Xavier7Core(scale="tiny").eval()
        g = torch.Generator().manual_seed(20)
        tbl = _build_sparse_table(77)
        states = [12]
        acts = []
        for _ in range(15):
            a = int(torch.randint(8, (1,), generator=g).item())
            acts.append(a)
            states.append(int(tbl[states[-1], a]))
        sx = sensor_v7(torch.tensor(states), g, "gain_crosstalk")
        model.calibrator.observe_batch(sx)
        sha0 = weight_digest(model)
        with model.causal_ablation_context(disable_state_scan=True, disable_whitening=True):
            _ = model(sx)
        sha1 = weight_digest(model)
        self.assertEqual(sha0, sha1)

        path = model.decode_viterbi_sequence(sx, acts, tbl)
        self.assertEqual(tuple(path.shape), (len(states),))
        self.assertTrue(((path >= 0) & (path < 256)).all())

    def test_tracker7_tombstone_and_huber_walsh_dynamics(self):
        tbl = _build_rule_table("xor_parity", seed=123)
        rng = random.Random(456)
        rows = []
        s = rng.randrange(256)
        for _ in range(240):
            a = rng.randrange(8)
            t = int(tbl[s, a])
            rows.append((s, a, t))
            s = t
        dyn = HuberWalshResidualDynamics()
        ok = dyn.fit_transitions(rows, device="cpu", steps=140, mlp_steps=80)
        self.assertTrue(ok)
        acc = float((dyn.render_table() == tbl).mean())
        self.assertGreaterEqual(acc, 0.90)

        # Tombstone invalidation: 0 ghost recall
        tr = Tracker7(capacity=16, use_neural_fallback=False, device="cpu")
        sp = _build_sparse_table(88)
        s = rng.randrange(256)
        tr.previous = s
        for _ in range(180):
            a = rng.randrange(8)
            t = int(sp[s, a])
            tr.update(a, t)
            s = t
        self.assertGreaterEqual(len(tr.schemas), 1)
        idx = tr.active
        self.assertTrue(tr.tombstone_world(idx, reason="test_revoke"))
        self.assertEqual(tr.active, -1)
        for _ in range(48):
            a = rng.randrange(8)
            t = int(sp[s, a])
            tr.update(a, t)
            s = t
            if tr.active >= 0:
                self.assertFalse(tr.schemas[tr.active].tombstoned)

        # Active EIG action valid
        self.assertIn(tr.explore_action_eig(), range(8))

    def test_voi_counterfactual_and_save_load(self):
        core = Xavier7Core(scale="tiny")
        res = exp3_paid_active_voi_counterfactual(core, preset="quick", device="cpu")
        self.assertTrue(res["firewall_zero_overlap"])
        self.assertGreater(
            res["policies"]["xavier7_voc"]["mean_realized_utility"],
            res["policies"]["always_query"]["mean_realized_utility"] - 0.5,
        )
        agent = Xavier7(core=core, device="cpu", use_neural_fallback=False)
        agent.tracker.previous = 5
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "x7.pt"
            agent.save(p)
            loaded = Xavier7.load(p, device="cpu")
            x = torch.randn(4, 16)
            self.assertTrue(torch.equal(agent.read(x), loaded.read(x)))
            self.assertEqual(loaded.tracker.previous, 5)

    def test_gauntlet_v4_stage0_preflight_on_xavier7(self):
        model = Xavier7Core(scale="tiny")
        g = torch.Generator().manual_seed(99)
        y_tr = torch.randint(256, (16,), generator=g)
        x_tr = sensor_v7(y_tr, g, "moderate")
        y_ev = torch.randint(256, (8,), generator=g)
        x_ev = sensor_v7(y_ev, g, "stress")
        dataset = {
            "train": [{"facts": v, "parent_id": f"tr{i}", "gold": str(t)} for i, (v, t) in enumerate(zip(x_tr.tolist(), y_tr.tolist()))],
            "eval": [{"facts": v, "parent_id": f"ev{i}", "gold": str(t)} for i, (v, t) in enumerate(zip(x_ev.tolist(), y_ev.tolist()))],
        }
        adapter = GauntletBridge.build_live_adapter(
            model_id="xavier7_tiny_test",
            architecture_id="Xavier7Core",
            module=model,
            io_contract="numeric_readout",
            device="cpu",
            predict_numeric_fn=lambda prompts: model.decode(
                torch.tensor([list(p.encode()[:16].ljust(16, b"\0")) for p in prompts])
            )[0].tolist(),
        )
        with tempfile.TemporaryDirectory() as tmp:
            gate = GauntletBridge.run_v4_stage0_preflight(
                adapter,
                fail_fast=True,
                dataset=dataset,
                out_dir=Path(tmp) / "gate",
                loss_fn=lambda w: F.cross_entropy(w[None], w.new_tensor([1], dtype=torch.long)),
            )
        self.assertTrue(gate["preflight_passed"], msg=str(gate["verdicts"]))
        self.assertFalse(gate["has_adapter_error"])

    def test_load_xavier7_stream_handles_context_widths_32_and_64(self):
        from torch import nn
        from research.green.neural_memory import encoder
        from research.green.xavier7_core import load_xavier7_stream

        x = torch.randn(4, 16)
        ctx_32 = encoder()  # Real Xavier2().memory.bank.net (16 -> 32 -> 12)
        ctx_64 = nn.Sequential(nn.Linear(16, 64), nn.Tanh(), nn.Linear(64, 12)).requires_grad_(False)
        with tempfile.TemporaryDirectory() as tmp:
            for tag, ctx_net in (("w32", ctx_32), ("w64", ctx_64)):
                model = Xavier7Core(scale="tiny", context_net=ctx_net).eval()
                ckpt = Path(tmp) / f"x7_{tag}.pt"
                torch.save(model.export_state(), ckpt)
                loaded = load_xavier7_stream(ckpt, device="cpu", io_contract="numeric_readout")
                self.assertIsInstance(loaded, dict)
                self.assertIn("module", loaded)
                self.assertIn("predict_numeric_fn", loaded)
                with torch.no_grad():
                    self.assertTrue(torch.equal(model(x), loaded["module"](x)))

    def test_polarity_flip_whitening_recovery_and_clean_passthrough(self):
        from research.green.xavier7_core import OnlineSensorCalibrator, _CANONICAL_PATTERN

        g = torch.Generator().manual_seed(42)
        y = torch.randint(256, (128,), generator=g)
        digits = ((y[:, None] >> torch.tensor([6, 4, 2, 0])) & 3).reshape(-1)

        # Clean pilot must stay unflipped (+1, +1, +1, +1)
        cal_clean = OnlineSensorCalibrator()
        x_pilot = sensor_v7(y, g, "pilot")
        cal_clean.observe_batch(x_pilot)
        self.assertTrue(torch.equal(cal_clean.best_sign, torch.ones(4)))

        # Adversarial polarity flip must recover >= 95% nearest-prototype digit accuracy
        cal_pol = OnlineSensorCalibrator()
        x_pol = sensor_v7(y, g, "adversarial_polarity_flip")
        cal_pol.observe_batch(x_pol)
        self.assertTrue(bool((cal_pol.best_sign < 0).any().item()))
        x_fix = cal_pol.apply(x_pol).reshape(-1, 4)
        acc_fix = (torch.cdist(x_fix, _CANONICAL_PATTERN).argmin(1) == digits).float().mean().item()
        self.assertGreaterEqual(acc_fix, 0.95)
        # Clean archive batch must pass through untouched even while polarity flip is active
        self.assertTrue(torch.equal(cal_pol.apply(x_pilot), x_pilot))

    def test_handoff_bundle_cold_eval_passes_i02_serial_batch_parity(self):
        model = Xavier7Core(scale="tiny").eval()
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "x7.pt"
            bundle = Path(tmp) / "x7_handoff.zip"
            torch.save(model.export_state(), ckpt)
            GauntletBridge.export_v4_handoff_bundle(
                out_path=bundle,
                model_id="xavier7_i02_test",
                architecture_id="Xavier7Core",
                source_commit_sha="0" * 40,
                checkpoint_path=ckpt,
                io_contract="numeric_readout",
                loader_entrypoint="research.green.xavier7_core:load_xavier7_stream",
                snapshot_files=[Path("research/green/xavier7_core.py")],
            )
            cold = GauntletBridge.evaluate_v4_handoff_bundle(
                bundle, out_dir=Path(tmp) / "cold_eval", device="cpu"
            )
            self.assertFalse(cold.get("has_adapter_error"))
            self.assertEqual(cold["counts"]["FAIL"], 0, msg=str(cold))
            self.assertEqual(cold["counts"]["PASS"], 4, msg=str(cold))

    def test_obligation_ledger_7_obligations_complete_cleanly(self):
        from anra_v5.palantiri import ObligationStatus, ScientificObligationLedger
        from research.green.xavier7_campaign import _register_obligations

        with tempfile.TemporaryDirectory() as tmp:
            ledger = ScientificObligationLedger(Path(tmp) / "obl.json", program="XAVIER7_TEST")
            _register_obligations(ledger)
            self.assertEqual(len(ledger.obligations), 7)
            for oid in ledger.obligations:
                ledger.transition(oid, ObligationStatus.COMPLETED, evidence_sha256="abc", note="ok")
            jobs = [
                "exp1_matched_20m", "exp2_online_drift", "exp3_active_voi",
                "exp4_unfamiliar_eig", "exp5_memory_tombstone", "exp6_causal_ablations", "sealed_confirm",
            ]
            ev = {
                "stream_sha256": "s", "mcnemar_exp1": {"p_value": 0.01},
                "sfpe_exact_logit_drift": 1e-6, "regimes": {"g": 1},
                "firewall_zero_overlap": True, "mcnemar_voi": {"p_value": 1e-9},
                "families": {"f": 1}, "exploration_ablation": {"a": 1},
                "memory_and_tombstones": {"x7": 1}, "compositional_planning": {"d2": 1},
                "weights_immutable_verified": True, "confirm_receipt": {"ok": True},
            }
            comp = ledger.evaluate_completion(
                completed_job_ids=jobs,
                total_registered_jobs=len(jobs),
                confirmed_job_ids=("sealed_confirm",),
                confirmation_executed=True,
                verified_evidence=ev,
                delivery_verified=True,
            )
            self.assertTrue(comp["scientifically_complete"], msg=str(comp["defects"]))
            self.assertEqual(comp["defects"], [])

    def test_ergodic_sparse_table_and_tracker7_acquisition(self):
        tbl = _build_sparse_table(1017)
        rng = random.Random(2025)
        tr = Tracker7(capacity=16, robust=True, use_neural_fallback=False, device="cpu")
        s = rng.randrange(256)
        tr.previous = s
        for _ in range(256):
            a = tr.explore_action_eig()
            t = int(tbl[s, a])
            tr.update(a, t)
            s = t
        self.assertIsNotNone(tr.table)
        self.assertGreaterEqual(float((tr.table == tbl).mean()), 0.90)


if __name__ == "__main__":
    unittest.main()
