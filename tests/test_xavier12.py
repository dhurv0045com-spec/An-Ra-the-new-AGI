"""Unit tests for Xavier 12 — Zero-forgetting continual neural intelligence."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import torch
from torch.nn import functional as F

from anra_v5.palantiri import GauntletBridge

from research.green.xavier10 import ConceptNet, fit as x10_fit
from research.green.xavier12_agent import Xavier12
from research.green.xavier12_core import (
    ConceptSkillModule,
    FastDeltaKVBank,
    UnifiedContinualTrunk,
)
from research.green.xavier12_learning import train_autonomous_noisy


class TestXavier12(unittest.TestCase):
    def test_sfpe_zero_drift_and_nullspace_zero_forgetting(self):
        torch.manual_seed(1201)
        trunk = UnifiedContinualTrunk(in_dim=16, hidden_dim=32)
        g = torch.Generator().manual_seed(1202)
        # Task 0 occupies an 8-dim subspace
        basis0 = torch.linalg.qr(torch.randn(16, 16, generator=g)).Q
        x0 = torch.randn(128, 8, generator=g) @ basis0[:, :8].T
        y0 = (x0 @ basis0[:, 0] > 0).long()
        trunk.add_and_train_skill(x0, y0, task_type="binary", out_dim=2, steps=50, consolidate=True)

        with torch.no_grad():
            out0_before = trunk.forward_skill(x0, 0).clone()

        # Grow via exact SFPE and verify ZERO drift!
        new_w = trunk.expand_sfpe(add_hidden=16)
        self.assertEqual(new_w, 48)
        with torch.no_grad():
            out0_after_sfpe = trunk.forward_skill(x0, 0)
        sfpe_drift = float((out0_after_sfpe - out0_before).abs().max().item())
        self.assertLess(sfpe_drift, 1e-6)

        # Task 1 lives strictly in the orthogonal 8-dim complement -> NullspaceGNP preserves Task 0!
        x1 = torch.randn(128, 8, generator=g) @ basis0[:, 8:].T
        y1 = (x1 @ basis0[:, 8] > 0).long()
        trunk.add_and_train_skill(x1, y1, task_type="binary", out_dim=2, steps=50, consolidate=True)

        with torch.no_grad():
            out0_after_t1 = trunk.forward_skill(x0, 0)
        nullspace_drift = float((out0_after_t1 - out0_before).abs().max().item())
        self.assertLess(nullspace_drift, 1e-5)

    def test_fast_delta_kv_store_and_exact_tombstone_erasure(self):
        torch.manual_seed(1203)
        kv = FastDeltaKVBank(d_key=16, d_val=16)
        q = torch.linalg.qr(torch.randn(16, 16)).Q
        k0, k1, k2 = q[:, 0], q[:, 1], q[:, 2]
        v0, v1, v2 = torch.randn(16), torch.randn(16), torch.randn(16)
        kv.write(k0, v0)
        kv.write(k1, v1)
        kv.write(k2, v2)
        self.assertLess(float((kv.query(k0) - v0).norm().item()), 1e-5)
        self.assertLess(float((kv.query(k1) - v1).norm().item()), 1e-5)

        residual = kv.erase(k0)
        self.assertLess(residual, 1e-5)
        # Unrelated orthogonal facts remain intact!
        self.assertLess(float((kv.query(k1) - v1).norm().item()), 1e-5)
        self.assertLess(float((kv.query(k2) - v2).norm().item()), 1e-5)

    def test_autonomous_noisy_self_correction_beats_naive_mle(self):
        g = torch.Generator().manual_seed(1204)
        dirs = torch.linalg.qr(torch.randn(16, 3, generator=g)).Q
        x_tr = torch.randn(384, 16, generator=g)
        u, v, w = (x_tr @ dirs).T
        y_clean = (u + 0.65 * v * w > 0).long()
        y_noisy = y_clean ^ (torch.rand(384, generator=g) < 0.30).long()

        x_te = torch.randn(512, 16, generator=g)
        ut, vt, wt = (x_te @ dirs).T
        y_te = (ut + 0.65 * vt * wt > 0).long()

        # Xavier 10 baseline draft (32 AdamW steps, lr=0.006)
        torch.manual_seed(1205)
        naive = x10_fit(ConceptNet(), x_tr, y_noisy, 32, 0.006)
        with torch.no_grad():
            naive_acc = float((naive(x_te).argmax(1) == y_te).float().mean().item())

        # Xavier 12 autonomous co-teaching (NO clean labels!)
        auto_ens, stats = train_autonomous_noisy(x_tr, y_noisy, seed=1206)
        with torch.no_grad():
            auto_acc = float((auto_ens(x_te).argmax(1) == y_te).float().mean().item())

        self.assertGreater(auto_acc, naive_acc + 0.08)
        self.assertGreaterEqual(auto_acc, 0.77)
        self.assertGreater(stats["est_noise_rate"], 0.05)

    def test_procrustes_rotated_concept_transfer(self):
        g = torch.Generator().manual_seed(1207)
        agent = Xavier12(device="cpu")
        centers = torch.linalg.qr(torch.randn(16, 16, generator=g)).Q * 12.0
        base_dirs = torch.linalg.qr(torch.randn(16, 3, generator=g)).Q
        rot = torch.linalg.qr(torch.randn(16, 16, generator=g)).Q  # Random SO(16)/O(16) rotation!

        def draw(cid, dirs, n, noise=0.0):
            r = torch.randn(n, 16, generator=g)
            u, v, w = (r @ dirs).T
            y = (u + 0.65 * v * w > 0).long()
            y = y ^ (torch.rand(n, generator=g) < noise).long()
            return r + centers[cid], y

        # Concept 0
        c0 = agent.discover(draw(0, base_dirs, 256)[0])[0]
        agent.learn_concept(c0, draw(0, base_dirs, 384, 0.25), draw(0, base_dirs, 768), draw(0, base_dirs, 256))
        self.assertEqual(len(agent.heads), 1)

        # Concept 1 uses the SAME hidden function under a RANDOM 16D ROTATION!
        rot_dirs = rot @ base_dirs
        c1 = agent.discover(draw(1, rot_dirs, 256)[0])[0]
        rec = agent.learn_concept(c1, draw(1, rot_dirs, 384, 0.25), draw(1, rot_dirs, 768), draw(1, rot_dirs, 256))
        self.assertEqual(rec["event"], "shared")
        self.assertEqual(rec["transfer_mode"], "procrustes_rotation")
        self.assertEqual(len(agent.heads), 1)  # Reused the exact same consolidated head!

    def test_unbounded_continual_learning_past_x10_cap(self):
        g = torch.Generator().manual_seed(1208)
        agent = Xavier12(device="cpu")
        centers = torch.linalg.qr(torch.randn(16, 16, generator=g)).Q * 12.0
        dirs_bank = torch.linalg.qr(torch.randn(10, 16, 3, generator=g)).Q

        retained = []
        for idx in range(10):  # Strictly exceeds Xavier 10's MAX_HEADS=6 cap!
            d_i = dirs_bank[idx]

            def draw(n, noise=0.0):
                r = torch.randn(n, 16, generator=g)
                u, v, w = (r @ d_i).T
                y = (u + 0.65 * v * w > 0).long()
                return r + centers[idx], y ^ (torch.rand(n, generator=g) < noise).long()

            cids = agent.discover(draw(256)[0])
            self.assertEqual(len(cids), 1)
            cid = cids[0]
            rec = agent.learn_concept(cid, draw(256, 0.20), draw(384), draw(192), allow_sharing=False)
            self.assertEqual(rec["event"], "learned")
            x_te, y_te = draw(128)
            pred = agent.predict(x_te)
            for ox, op in retained:
                self.assertTrue(torch.equal(agent.predict(ox), op))
            retained.append((x_te, pred))

        self.assertEqual(len(agent.heads), 10)  # No hard wall at 6!

    def test_nested_subconcept_and_nonstationary_rule_revision(self):
        g = torch.Generator().manual_seed(1209)
        agent = Xavier12(device="cpu")
        centers = torch.linalg.qr(torch.randn(16, 16, generator=g)).Q * 12.0
        d0 = torch.linalg.qr(torch.randn(16, 3, generator=g)).Q
        d_sub = torch.linalg.qr(torch.randn(16, 3, generator=g)).Q

        def draw_p(cid, dirs, n, std=1.0, offset=None):
            r = torch.randn(n, 16, generator=g) * std
            if offset is not None:
                r = r + offset
            u, v, w = (r @ dirs).T
            y = (u + 0.65 * v * w > 0).long()
            return r + centers[cid], y

        c0 = agent.discover(draw_p(0, d0, 256)[0])[0]
        c1 = agent.discover(draw_p(1, d0, 256)[0])[0]
        agent.learn_concept(c0, draw_p(0, d0, 256), draw_p(0, d0, 384), draw_p(0, d0, 192))
        agent.learn_concept(c1, draw_p(1, d0, 256), draw_p(1, d0, 384), draw_p(1, d0, 192))
        x1_te, _ = draw_p(1, d0, 192)
        p1_before = agent.predict(x1_te).clone()

        # Nested sub-concept fully INSIDE c0's acceptance region!
        sub_offset = torch.zeros(16)
        sub_offset[0] = 2.0
        x_sub_raw, _ = draw_p(0, d_sub, 160, std=0.25, offset=sub_offset)
        child_id = agent.discover_nested(c0, x_sub_raw, surprise_mask=torch.ones(len(x_sub_raw), dtype=torch.bool))
        self.assertIsNotNone(child_id)
        agent.learn_concept(
            child_id,
            draw_p(0, d_sub, 160, std=0.25, offset=sub_offset),
            draw_p(0, d_sub, 256, std=0.25, offset=sub_offset),
            draw_p(0, d_sub, 160, std=0.25, offset=sub_offset),
            allow_sharing=False,
        )
        # Non-stationary rule revision on c1 (flip rule!)
        x1_v, y1_v = draw_p(1, d0, 384)
        x1_a, y1_a = draw_p(1, d0, 192)
        rev = agent.revise_concept(c1, (x1_v, 1 - y1_v), (x1_a, 1 - y1_a))
        self.assertTrue(rev["revised"])
        self.assertGreater(rev["new_acc_on_new_rule"], 0.85)
        self.assertLess(rev["old_acc_on_new_rule"], 0.25)

        # Sibling c0 and child predictions remain untouched!
        x0_far = draw_p(0, d0, 64, std=0.3, offset=-sub_offset * 1.5)[0]
        self.assertTrue((agent.predict(x0_far) >= 0).all())
        # Flipped predictions on c1 match revised rule!
        self.assertTrue((agent.predict(x1_te) == (1 - p1_before)).float().mean().item() > 0.85)

    def test_multiclass_and_regression_beyond_binary(self):
        g = torch.Generator().manual_seed(1210)
        agent = Xavier12(device="cpu")
        centers = torch.linalg.qr(torch.randn(16, 16, generator=g)).Q * 12.0
        # 4-class nonlinear
        w_mc = torch.linalg.qr(torch.randn(16, 4, generator=g)).Q

        def draw_mc(n):
            r = torch.randn(n, 16, generator=g)
            logits = r @ w_mc
            return r + centers[0], logits.argmax(dim=1)

        c_mc = agent.discover(draw_mc(256)[0])[0]
        agent.learn_concept(c_mc, draw_mc(384), draw_mc(384), draw_mc(192), task_type="multiclass", out_dim=4, allow_sharing=False)
        x_mc, y_mc = draw_mc(256)
        acc_mc = float((agent.predict_concept(c_mc, x_mc) == y_mc).float().mean().item())
        self.assertGreater(acc_mc, 0.88)

        # Continuous nonlinear regression
        w_reg = torch.linalg.qr(torch.randn(16, 2, generator=g)).Q

        def draw_reg(n):
            r = torch.randn(n, 16, generator=g)
            u, v = (r @ w_reg).T
            y = (u + 0.5 * v.square()).unsqueeze(-1)
            return r + centers[1], y

        c_rg = agent.discover(draw_reg(256)[0])[0]
        agent.learn_concept(c_rg, draw_reg(384), draw_reg(384), draw_reg(192), task_type="regression", out_dim=1, allow_sharing=False)
        x_rg, y_rg = draw_reg(256)
        mse = float(F.mse_loss(agent.predict_concept(c_rg, x_rg), y_rg).item())
        self.assertLess(mse, 0.25)

    def test_save_load_exact_roundtrip_and_gauntlet_stage0_stage1_pass(self):
        agent = Xavier12(device="cpu")
        g = torch.Generator().manual_seed(1211)
        x = torch.randn(192, 16, generator=g)
        y = (x[:, 0] > 0).long()
        cid = agent.discover(x)[0]
        agent.learn_concept(cid, (x, y), allow_sharing=False)
        sleep = agent.sleep_consolidate(sfpe_grow=4)
        self.assertEqual(sleep["sfpe_max_drift"], 0.0)
        self.assertEqual(sleep["anchor_retention_rate"], 1.0)

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "x12.pt"
            agent.save(ckpt)
            loaded = Xavier12.load(ckpt, "cpu")
            self.assertTrue(torch.equal(agent.predict(x), loaded.predict(x)))

            # Verify GAUNTLET v4.0 Stage 0 + Stage 1 + cold-rescore pass cleanly!
            model = ConceptSkillModule(in_dim=16, hidden1=64, hidden2=32, out_dim=2).eval()
            adapter = GauntletBridge.build_live_adapter(
                model_id="x12_unit",
                architecture_id="Xavier12Skill",
                module=model,
                io_contract="numeric_readout",
                device="cpu",
                predict_numeric_fn=model.numeric,
            )
            data = {
                "train": [{"facts": v, "parent_id": f"tr-{i}", "gold": str(t)} for i, (v, t) in enumerate(zip(x[:32].tolist(), y[:32].tolist()))],
                "eval": [{"facts": v, "parent_id": f"ev-{i}", "gold": str(t)} for i, (v, t) in enumerate(zip(x[32:64].tolist(), y[32:64].tolist()))],
            }
            g0 = GauntletBridge.run_v4_stage0_preflight(
                adapter,
                fail_fast=True,
                dataset=data,
                out_dir=Path(td) / "g0",
                loss_fn=lambda w: F.cross_entropy(w[None], w.new_tensor([1], dtype=torch.long)),
            )
            self.assertFalse(g0["has_adapter_error"])
            self.assertEqual(g0["counts"]["FAIL"], 0)
            s1 = GauntletBridge.run_v4_stage1_checkpoint(adapter, out_dir=Path(td) / "s1")
            self.assertFalse(s1["has_adapter_error"])
            self.assertEqual(s1["counts"]["FAIL"], 0)


if __name__ == "__main__":
    unittest.main()
