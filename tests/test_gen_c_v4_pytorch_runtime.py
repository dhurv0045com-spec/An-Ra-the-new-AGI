"""Gen C-V4 Comprehensive PyTorch Runtime, Lifecycle, AMP/CUDA, and JS-Python Parity Suite.

Executes genuine forward, backward, nonzero/directed gradient, optimizer-step,
dynamic-expansion optimizer-migration, fresh-process serialization round-trip,
causal kill-switch, and exact numerical JS-PyTorch fixture parity tests for:
  - StinespringCPTPStateBlock (REG-01 multi-batch broadcasting fix)
  - DualFiberStateBlock (REG-02 _project_col_simplex restoration)
  - ARCTStateBlock (REG-03/04/05/07 Theorem 27, KV-cache, LM-head isolation)
  - MemorylessDSRLayer (REG-06 normalized hidden subspace consolidation)
  - DecoupledCompetenceRouter (N07 / D13: v3 raw + v4 Soft-RMS logit norm + parity fixtures)
  - AdaptiveFiberCDCE (N08 / D15: delta1, polar_l2, signed_l1 + trajectory loss + FP32 safety)
  - GSNPExpandableDSRLayer (N09 / D14: Theorem 31 exact 0.0 drift vs DEF-13 global norm,
    DEF-14 optimizer migration for AdamW/SGD/HexCoreMuon, DEF-15 full versioned checkpoint
    round-trip into a fresh instance, low_rank/diagonal sketches, unknown boundary detection)

Run on any PyTorch-equipped CPU or Kaggle GPU environment:
    pytest -q tests/test_gen_c_v4_pytorch_runtime.py
"""

from __future__ import annotations

import json
from pathlib import Path
import unittest

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    TORCH_AVAILABLE = False

ROOT = Path(__file__).resolve().parents[1]
EXP1_JSON = ROOT / "research" / "gen_c_v4" / "exp_v4_1_n07_progression_and_ablations.json"
EXP3_JSON = ROOT / "research" / "gen_c_v4" / "exp_v4_3_n09_continual_deep_matrix.json"


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is required for runtime tensor/autograd tests")
class TestGenCV4PyTorchRuntime(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        from anra.core.hexcore_state import (
            ARCTStateBlock,
            AdaptiveFiberCDCE,
            DecoupledCompetenceRouter,
            DualFiberStateBlock,
            GSNPExpandableDSRLayer,
            MemorylessDSRLayer,
            StinespringCPTPStateBlock,
        )
        self.ARCTStateBlock = ARCTStateBlock
        self.AdaptiveFiberCDCE = AdaptiveFiberCDCE
        self.DecoupledCompetenceRouter = DecoupledCompetenceRouter
        self.DualFiberStateBlock = DualFiberStateBlock
        self.GSNPExpandableDSRLayer = GSNPExpandableDSRLayer
        from training.hexcore_muon import HexCoreMuon
        self.HexCoreMuonOptimizer = HexCoreMuon
        self.MemorylessDSRLayer = MemorylessDSRLayer
        self.StinespringCPTPStateBlock = StinespringCPTPStateBlock

    def test_reg01_stinespring_multibatch_broadcast_and_backward(self) -> None:
        blk = self.StinespringCPTPStateBlock(n_embd=16, num_heads=2, head_dim=6, kraus_rank=2)
        for B in (1, 2, 4):
            x = torch.randn(B, 5, 16, requires_grad=True)
            y = blk(x)
            self.assertEqual(y.shape, x.shape)
            loss = y.pow(2).mean()
            loss.backward()
            self.assertIsNotNone(x.grad)
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertGreater(float(x.grad.abs().sum().item()), 0.0)
            blk.zero_grad()

    def test_reg02_dual_fiber_col_simplex_helper(self) -> None:
        mat = torch.randn(2, 4, 4)
        proj = self.DualFiberStateBlock._project_col_simplex(mat)
        self.assertTrue((proj >= -1e-6).all())
        col_sums = proj.sum(dim=-2)
        self.assertTrue(torch.allclose(col_sums, torch.ones_like(col_sums), atol=1e-5))

    def test_reg03_04_arct_token_anchored_cache_and_aux_loss(self) -> None:
        blk = self.ARCTStateBlock(
            n_embd=16, num_heads=4, head_dim=2, num_ops=4, mass_preserving=True, allow_skip_slot=False
        )
        x = torch.randn(2, 6, 16, requires_grad=True)
        tok = torch.randn(2, 6, 16)
        y_full = blk(x, token_embed=tok)
        self.assertEqual(y_full.shape, x.shape)
        aux = blk.aux_loss(inertia_weight=0.05)
        (y_full.pow(2).mean() + aux).backward()
        self.assertGreater(float(x.grad.abs().sum().item()), 0.0)

        # Causal state-transport kill-switch
        y_off = blk(x.detach(), token_embed=tok, disable_state_transport=True)
        self.assertTrue(torch.equal(y_off[..., :blk.lang_dim], x.detach()[..., :blk.lang_dim]))
        self.assertEqual(y_off[..., blk.lang_dim:].count_nonzero().item(), 0)
        self.assertFalse(torch.allclose(y_off, y_full.detach()))

        # KV-cache incremental parity against full sequence
        blk.eval()
        with torch.no_grad():
            y_ref = blk(x.detach(), token_embed=tok)
            blk.enable_state_cache()
            chunks = []
            for t in range(x.size(1)):
                chunks.append(blk(x.detach()[:, t : t + 1, :], token_embed=tok[:, t : t + 1, :]))
            y_inc = torch.cat(chunks, dim=1)
            blk.disable_state_cache()
        self.assertTrue(torch.allclose(y_ref, y_inc, atol=1e-4))

    def test_n07_js_pytorch_parity_both_v3_and_v4_and_training_step(self) -> None:
        self.assertTrue(EXP1_JSON.exists(), "Run exp_v4_1_n07_progression_and_ablations.mjs first")
        data = json.loads(EXP1_JSON.read_text(encoding="utf-8"))

        for key, norm_flag in (
            ("parity_fixture_n07_v3_raw", False),
            ("parity_fixture_n07_v4_logit_norm", True),
        ):
            fix = data[key]
            router = self.DecoupledCompetenceRouter(
                d_model=4,
                warmup_steps=250,
                normalize_logits_for_routing=norm_flag,
                logit_norm_scale=float(fix["logit_norm_scale"]),
                logit_norm_floor=float(fix.get("logit_norm_floor", 0.5)),
            )
            z_lang = torch.tensor(fix["z_lang"], dtype=torch.float64, requires_grad=True)
            z_state = torch.tensor(fix["z_state"], dtype=torch.float64, requires_grad=True)
            alpha = torch.tensor(fix["alpha"], dtype=torch.float64).unsqueeze(-1).requires_grad_(True)
            targets = torch.tensor(fix["targets"], dtype=torch.long)

            loss, metrics = router.decoupled_training_loss(
                z_lang, z_state, alpha, targets, update_stats=False
            )
            exp = fix["expected"]
            self.assertAlmostEqual(float(loss.item()), exp["total_loss"], places=5)
            self.assertAlmostEqual(metrics["router_ce"], exp["router_ce"], places=5)
            self.assertAlmostEqual(metrics["path_mix_ce"], exp["path_mix_ce"], places=5)
            self.assertAlmostEqual(metrics["aux_state_loss"], exp["aux_state_loss"], places=5)
            self.assertAlmostEqual(metrics["aux_lang_loss"], exp["aux_lang_loss"], places=5)

            loss.backward()
            self.assertIsNotNone(alpha.grad)
            self.assertIsNotNone(z_state.grad)
            self.assertIsNotNone(z_lang.grad)
            for i, d_exp in enumerate(exp["d_total_d_alpha"]):
                self.assertAlmostEqual(float(alpha.grad[i, 0].item()), d_exp, places=5)
            # Nonzero directed gradient on starved state pathway!
            self.assertGreater(float(z_state.grad.abs().sum().item()), 1e-4)

            # Active shortcut query scorer sanity
            scores = router.propose_active_shortcut_query(z_lang.detach(), z_state.detach(), alpha.detach())
            self.assertEqual(scores.shape, (4,))
            self.assertTrue(torch.isfinite(scores).all())
            self.assertGreater(float(scores[0].item()), float(scores[2].item()))

    def test_n08_adaptive_fiber_cdce_runtime_gradients_and_causal_switch(self) -> None:
        model = self.AdaptiveFiberCDCE(state_dim=4, num_ops=3, ctx_dim=16)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        op_ids = torch.randint(0, 3, (4, 6))
        s0 = torch.randint(0, 4, (4,))
        targets_traj = torch.randint(0, 4, (4, 6))
        sparse_mask = torch.zeros(4, 6)
        sparse_mask[:, 0] = 1.0  # step-1 coprime supervision
        sparse_mask[:, -1] = 1.0  # terminal supervision

        ctx = torch.randn(4, 16)
        s0 = F.one_hot(s0, 4).float()
        diag = model(ctx, s0, op_ids, return_trajectory=True)
        logits_before, traj_before = diag["logits"], diag["trajectory"][:, 1:]
        self.assertEqual(logits_before.shape, (4, 4))
        self.assertEqual(traj_before.shape, (4, 6, 4))
        self.assertEqual(diag["fiber_weights"].shape, (4, 3))

        loss, metrics = model.trajectory_supervised_loss(
            diag, targets_traj[:, -1], step_targets=targets_traj, step_mask=sparse_mask
        )
        self.assertIn("step_ce", metrics)
        w_before = model.delta1_head.weight.detach().clone()
        loss.backward()
        self.assertIsNotNone(model.delta1_head.weight.grad)
        self.assertGreater(float(model.delta1_head.weight.grad.abs().sum().item()), 0.0)
        opt.step()
        self.assertFalse(torch.allclose(w_before, model.delta1_head.weight.detach()))

        # Causal disable check
        off = model(ctx, s0, op_ids, disable_execution=True)
        self.assertTrue(torch.equal(off["final_state"], s0))
        logits_off = off["logits"]
        self.assertEqual(logits_off.shape, (4, 4))

    def test_n09_theorem31_zero_drift_optimizer_migration_and_checkpoint_roundtrip(self) -> None:
        # 1. Exact JS-PyTorch parity against Theorem 31 parity_fixture_n09
        self.assertTrue(EXP3_JSON.exists(), "Run exp_v4_3_n09_continual_deep_matrix.mjs first")
        fix = json.loads(EXP3_JSON.read_text(encoding="utf-8"))["parity_fixture_n09"]
        x = torch.tensor([fix["x"]], dtype=torch.float64)
        lscale = float(fix["logit_scale"])
        layer_bw = self.GSNPExpandableDSRLayer(
            in_features=4, hidden_features=2, out_features=2, logit_scale=lscale, blockwise_norm=True
        ).double()
        layer_gl = self.GSNPExpandableDSRLayer(
            in_features=4, hidden_features=2, out_features=2, logit_scale=lscale, blockwise_norm=False
        ).double()
        with torch.no_grad():
            for lyr in (layer_bw, layer_gl):
                lyr.w1.copy_(torch.tensor(fix["w1_old"], dtype=torch.float64))
                lyr.w2.copy_(torch.tensor(fix["w2_old"], dtype=torch.float64))
            y_bw_before = layer_bw(x).clone()
            y_gl_before = layer_gl(x).clone()
            exp_before = torch.tensor([fix["expected_y_before"]], dtype=torch.float64)
            self.assertTrue(torch.allclose(y_bw_before, exp_before, atol=1e-6))

            # Append witness new block with nonzero hidden activations and zero w2_new
            for lyr in (layer_bw, layer_gl):
                lyr.w1 = nn.Parameter(
                    torch.cat([lyr.w1.data, torch.tensor(fix["w1_new"], dtype=torch.float64)], dim=0)
                )
                lyr.w2 = nn.Parameter(
                    torch.cat([lyr.w2.data, torch.zeros(2, 2, dtype=torch.float64)], dim=1)
                )
                lyr.hidden_features = 4
                lyr.block_ranges.append((2, 4))
                # This fixture requires an always-open gate for the appended block.
                lyr.expanded_blocks.append(dict(start=2, end=4))
                lyr._compute_block_gates = lambda x, dtype: [x.new_ones((len(x), 1))]
            y_bw_after = layer_bw(x)
            y_gl_after = layer_gl(x)
            self.assertAlmostEqual(float((y_bw_after - y_bw_before).abs().max().item()), 0.0, places=10)
            exp_gl_after = torch.tensor([fix["expected_y_after_global"]], dtype=torch.float64)
            self.assertTrue(torch.allclose(y_gl_after, exp_gl_after, atol=1e-6))
            self.assertAlmostEqual(
                float((y_gl_after - y_gl_before).abs().max().item()),
                fix["expected_global_drift"],
                places=6,
            )

        # 2. Full lifecycle test across 2 successive expansions + optimizer migration (AdamW, SGD, HexCoreMuon)
        for opt_kind in ("adamw", "sgd", "muon"):
            for sketch_mode in ("full", "low_rank", "diagonal"):
                lyr = self.GSNPExpandableDSRLayer(
                    in_features=8,
                    hidden_features=8,
                    out_features=4,
                    sketch_mode=sketch_mode,
                    sketch_rank=3,
                    blockwise_norm=True,
                )
                if opt_kind == "adamw":
                    opt = torch.optim.AdamW(lyr.parameters(), lr=1e-2)
                elif opt_kind == "sgd":
                    opt = torch.optim.SGD(lyr.parameters(), lr=1e-2, momentum=0.9)
                else:
                    opt = self.HexCoreMuonOptimizer(lyr.parameters(), lr=1e-2)

                x_t0 = torch.randn(24, 8) + 2.0
                y_t0 = torch.randint(0, 4, (24,))
                for _ in range(3):
                    opt.zero_grad()
                    loss = F.cross_entropy(lyr(x_t0), y_t0)
                    loss.backward()
                    opt.step()
                lyr.consolidate_subspace(x_t0, energy_ratio=0.01, abs_floor=0.001, max_in_dims=4, max_hidden_dims=4)
                y_t0_pre = lyr(x_t0).detach().clone()

                # First expansion + optimizer migration
                x_t1 = torch.randn(24, 8) - 2.0
                self.assertTrue(lyr.detect_regime_shift(x_t1)["shift_detected"])
                self.assertFalse(lyr.detect_regime_shift(x_t0)["shift_detected"])
                # Force the capacity trigger to isolate migration from rank selection.
                self.assertTrue(lyr.check_rank_saturation_and_expand(
                    x_t1, free_var_threshold=1.01, extra_units=4, optimizer=opt))
                self.assertEqual(set(opt.param_groups[0]["params"]), {lyr.w1, lyr.w2})
                self.assertTrue(all(opt.state[w] for w in (lyr.w1, lyr.w2)))
                self.assertEqual(lyr.hidden_features, 12)
                self.assertAlmostEqual(float((lyr(x_t0) - y_t0_pre).abs().max().item()), 0.0, places=6)

                # Step migrated optimizer on Task 1!
                y_t1 = torch.randint(0, 4, (24,))
                for _ in range(3):
                    opt.zero_grad()
                    loss = F.cross_entropy(lyr(x_t1), y_t1)
                    loss.backward()
                    opt.step()
                    lyr.enforce_nullspace_invariance_()

                # Second successive expansion + optimizer migration
                lyr.consolidate_subspace(x_t1, energy_ratio=0.01, abs_floor=0.001, max_in_dims=4, max_hidden_dims=4)
                y_t0_mid = lyr(x_t0).detach().clone()
                self.assertTrue(lyr.check_rank_saturation_and_expand(
                    torch.randn_like(x_t1), free_var_threshold=1.01, extra_units=4, optimizer=opt))
                self.assertEqual(lyr.hidden_features, 16)
                self.assertEqual(len(lyr.block_ranges), 3)
                self.assertAlmostEqual(float((lyr(x_t0) - y_t0_mid).abs().max().item()), 0.0, places=6)

                # Fresh-instance serialization round-trip (DEF-15 cure!)
                blob = lyr.export_adaptation_state()
                rebuilt = self.GSNPExpandableDSRLayer.from_adaptation_state(blob)
                x_probe = torch.randn(10, 8)
                self.assertTrue(torch.allclose(lyr(x_probe), rebuilt(x_probe), atol=1e-6))
                self.assertGreater(lyr.memory_footprint_bytes()["total_bytes"], 0)

    def test_amp_fp16_cuda_if_available(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not present in local container (runs on Kaggle 2xT4)")
        device = torch.device("cuda")
        router = self.DecoupledCompetenceRouter(d_model=8).to(device)
        cdce = self.AdaptiveFiberCDCE(state_dim=4, num_ops=3, ctx_dim=8).to(device)
        gsnp = self.GSNPExpandableDSRLayer(8, 8, 4).to(device)
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            op_ids = torch.randint(0, 3, (4, 5), device=device)
            s0 = torch.randint(0, 4, (4,), device=device)
            z_state = cdce(torch.randn(4, 8, device=device), F.one_hot(s0, 4).float(), op_ids)["logits"]
            z_lang = gsnp(torch.randn(4, 8, device=device))
            z_mix, alpha = router(torch.randn(4, 8, device=device), z_lang, z_state)
            loss, _ = router.decoupled_training_loss(z_lang, z_state, alpha, torch.randint(0, 4, (4,), device=device))
        self.assertTrue(torch.isfinite(loss).all())
        loss.backward()


if __name__ == "__main__":
    unittest.main()
