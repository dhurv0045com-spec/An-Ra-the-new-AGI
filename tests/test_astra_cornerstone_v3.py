"""Regression & Verification Suite for ASTRA • Xavier 16 Cornerstone v3 (`astra-cornerstone-v3`)."""

from __future__ import annotations

from pathlib import Path
import random
import tempfile
import unittest

import torch

from gauntlet.ivil import run_ivil_suite
from research.green.xavier16_cornerstone.astra_v3.benchmarks_and_language import (
    audit_split_against_exposure,
    build_clean_episodes,
    make_sealed_confirm_cases,
    raw_bytes_sha256,
    run_clean_continuous_env,
)
from research.green.xavier16_cornerstone.astra_v3.cold_importer import verify_and_import_astra_v3
from research.green.xavier16_cornerstone.astra_v3.mech_interp import (
    compute_objective_grad_conflicts,
    fit_internal_probes,
    run_causal_patching,
)
from research.green.xavier16_cornerstone.astra_v3.model_v3 import (
    AstraCornerstoneV3,
    AstraCornerstoneV3Config,
    astra_v3_loss,
    build_astra_v3_ivil_subject,
    load_astra_v3_checkpoint,
    save_astra_v3_checkpoint,
    voi_optimal_action_env,
)
from research.green.xavier16_cornerstone.astra_v3.utf8_packing import (
    BOS,
    EOS,
    PAD,
    SEP,
    build_intact_shard,
    decode_utf8_strict,
    encode_utf8_bytes,
)
from research.green.xavier16_cornerstone.astra_v3.x16_audit import run_full_wave0_audit


class TestAstraCornerstoneV3(unittest.TestCase):
    def test_01_wave0_reproduces_all_6_legacy_findings(self) -> None:
        rep = run_full_wave0_audit()
        self.assertTrue(rep["all_6_legacy_findings_reproduced"], f"Wave 0 mismatch: {rep['findings']}")

    def test_02_lossless_utf8_and_specials_outside_byte_range(self) -> None:
        self.assertGreaterEqual(PAD, 256)
        self.assertGreaterEqual(BOS, 256)
        self.assertGreaterEqual(EOS, 256)
        self.assertGreaterEqual(SEP, 256)
        for txt in ("hello\x00world", "मीरा की नीली चाबी 🔑", "café naïve résumé", "a\nb\tc"):
            enc = encode_utf8_bytes(txt)
            dec = decode_utf8_strict(enc + [EOS])
            self.assertTrue(dec["valid_utf8"])
            self.assertEqual(dec["text"], txt)
        bad = decode_utf8_strict([0xFF, 0xFE, EOS])
        self.assertFalse(bad["valid_utf8"])
        self.assertEqual(bad["error"], "INVALID_UTF8")
        trunc = decode_utf8_strict(encode_utf8_bytes("abc"))
        self.assertFalse(trunc["saw_eos"])
        self.assertEqual(trunc["error"], "NO_EOS_TRUNCATED")

    def test_03_intact_packing_zero_frag_and_zero_overlap(self) -> None:
        tr = build_clean_episodes("A", n_episodes=48, seed=16201)
        tr_h = {raw_bytes_sha256(e.prompt) for e in tr}
        sh = build_intact_shard(tr, stage="A", fmt="direct", packing_mode="intact_block_masked", n_rows=32, seq_len=192, seed=16201)
        self.assertEqual(sh.fragmentation_rate, 0.0)
        ev = build_clean_episodes("A", n_episodes=24, seed=91001, exclude_raw_hashes=tr_h)
        sealed = make_sealed_confirm_cases(n_episodes=16, seed=990019)
        self.assertTrue(audit_split_against_exposure(sh, ev)["passed"])
        self.assertTrue(audit_split_against_exposure(sh, sealed)["passed"])
        # Verify zero CORR/S4 or split-name tags in prompts
        for e in tr + ev + sealed:
            self.assertNotIn("CORR", e.prompt)
            self.assertNotIn("S4", e.prompt)
            self.assertNotIn("(A)", e.prompt)

    def test_04_model_scale_doc_mask_dispatched_moe_early_exit_belief_voi(self) -> None:
        m22 = AstraCornerstoneV3(AstraCornerstoneV3Config.scale_22m())
        self.assertGreaterEqual(m22.param_count(), 20_000_000)
        self.assertLessEqual(m22.param_count(), 24_000_000)

        mc = AstraCornerstoneV3(AstraCornerstoneV3Config.compact()).eval()
        # Verify zero cross-doc leakage under block-diagonal doc_ids!
        t1 = torch.randint(33, 120, (1, 20))
        t2 = t1.clone(); t2[:, 10:] = (t2[:, 10:] + 17) % 90 + 33
        docs = torch.tensor([[0] * 10 + [1] * 10], dtype=torch.long)
        with torch.inference_mode():
            y1 = mc.forward_with_meta(t1, doc_ids=docs)["logits"][:, :10]
            y2 = mc.forward_with_meta(t2, doc_ids=docs)["logits"][:, :10]
            self.assertLess(float((y1 - y2).abs().max().item()), 1e-5)

        # Verify zero future leak for K=1,2,4,8 (strict BLAS-free tolerance <= 1e-5 for dispatched_top2)
        for k in (1, 2, 4, 8):
            with torch.inference_mode():
                l1 = mc.forward_with_meta(t1, max_k=k)["logits"][:, :10]
                l2 = mc.forward_with_meta(t2, max_k=k)["logits"][:, :10]
                self.assertLess(float((l1 - l2).abs().max().item()), 1e-5, f"ARCH05 leak at K={k}")

        # Verify real dispatched top-2 routes exactly B*T*top_k tokens per step
        with torch.inference_mode():
            meta = mc.forward_with_meta(t1)
        self.assertEqual(meta["total_bytes_routed"], 1 * 20 * 2 * 4)

        # Verify true early exit halts early when halt bias is strongly positive
        me = AstraCornerstoneV3(AstraCornerstoneV3Config.compact(depth_mode="true_early_exit", exit_threshold=0.90)).eval()
        with torch.no_grad():
            me.halt_w.bias.fill_(10.0)
        with torch.inference_mode():
            em = me.forward_with_meta(t1)
        self.assertLess(em["executed_steps"], 4)

        # Verify carryable belief changes output vs zero belief
        with torch.inference_mode():
            b0 = torch.zeros(1, 20, mc.cfg.d_belief)
            b1 = torch.ones(1, 20, mc.cfg.d_belief) * 2.0
            o0 = mc.forward_with_meta(t1, init_belief=b0)["logits"]
            o1 = mc.forward_with_meta(t1, init_belief=b1)["logits"]
        self.assertGreater(float((o0 - o1).abs().max().item()), 1e-4)

        # Verify all 5 VOI actions are uniquely optimal in their regimes
        self.assertTrue(voi_optimal_action_env()["all_5_actions_uniquely_optimal"])

    def test_05_clean_env_blocks_copy_dummy_and_mech_interp(self) -> None:
        m = AstraCornerstoneV3(AstraCornerstoneV3Config.compact()).eval()
        env = run_clean_continuous_env(m, torch.device("cpu"), n_steps=24)
        self.assertTrue(env["copy_dummy_blocked"], f"Copy dummy leaked: {env}")
        self.assertFalse(env["contains_swap_or_bad_src_cues"])
        p = run_causal_patching(m, torch.device("cpu"))
        self.assertIn("matched_norm_random", p["controls"])
        pr = fit_internal_probes(m, torch.device("cpu"))
        self.assertIn("heldout_acc", pr)
        inp = torch.randint(33, 120, (2, 16))
        tgt = torch.randint(33, 120, (2, 16))
        wt = torch.ones(2, 16)
        gc = compute_objective_grad_conflicts(m, inp, tgt, wt, wt)
        self.assertIn("ce", gc["pairwise_grad_cosine"])

    def test_06_bit_exact_interrupted_resume_and_honest_ivil(self) -> None:
        torch.manual_seed(16601)
        m_full = AstraCornerstoneV3(AstraCornerstoneV3Config.compact())
        opt_full = torch.optim.AdamW(m_full.parameters(), lr=1e-3)
        x1 = torch.randint(33, 120, (2, 16)); y1 = torch.randint(33, 120, (2, 16))
        x2 = torch.randint(33, 120, (2, 16)); y2 = torch.randint(33, 120, (2, 16))
        wt = torch.ones(2, 16)

        # Uninterrupted: step 1 -> step 2
        l1, _ = astra_v3_loss(m_full.forward_with_meta(x1), y1, wt)
        l1.backward(); opt_full.step(); opt_full.zero_grad(set_to_none=True)
        with tempfile.TemporaryDirectory() as td:
            cp = Path(td) / "ckpt.pt"
            save_astra_v3_checkpoint(cp, m_full, optimizer=opt_full, step=1, tokens_seen=32, data_cursor=2, stage="A", seed=16601)
            l2_un, _ = astra_v3_loss(m_full.forward_with_meta(x2), y2, wt)
            l2_un.backward(); opt_full.step(); opt_full.zero_grad(set_to_none=True)

            # Interrupted: reload cp -> step 2
            m_res, pl = load_astra_v3_checkpoint(cp, device="cpu", restore_rng=True)
            m_res.train()
            opt_res = torch.optim.AdamW(m_res.parameters(), lr=1e-3)
            opt_res.load_state_dict(pl["opt_state"])
            l2_re, _ = astra_v3_loss(m_res.forward_with_meta(x2), y2, wt)
            l2_re.backward(); opt_res.step(); opt_res.zero_grad(set_to_none=True)

        self.assertEqual(float(l2_un.detach().item()), float(l2_re.detach().item()))
        for (na, pa), (nb, pb) in zip(m_full.named_parameters(), m_res.named_parameters()):
            self.assertEqual(float((pa - pb).abs().max().item()), 0.0, f"Resume drift on {na}")

        # Honest IVIL v3.0.0: zero ADAPTER_ERRORs & IVIL-ALG11=PASS
        with tempfile.TemporaryDirectory() as td:
            rep = run_ivil_suite(
                [build_astra_v3_ivil_subject(m_full.eval(), subject_id="astra_ut", device="cpu")],
                out_dir=Path(td), batch_sizes=(1, 4), bench_repeats=1, run_cross_runtime=False,
            )
        aes = [p["probe_id"] for sr in rep["subjects"] for p in sr["probes"] if str(p["status"]).upper() == "ADAPTER_ERROR"]
        self.assertEqual(aes, [], f"IVIL ADAPTER_ERRORs: {aes}")
        alg11 = [p for sr in rep["subjects"] for p in sr["probes"] if p["probe_id"] == "IVIL-ALG11"][0]
        self.assertEqual(alg11["status"], "PASS")

    def test_07_safe_delta_read_moe_parity_and_resume_opt_binding(self) -> None:
        from concurrent.futures import ThreadPoolExecutor
        import json
        import subprocess
        import sys
        import torch.nn.functional as F
        from research.green.xavier16_cornerstone.astra_v3.campaign_v3 import _save_shards, _train_one_cell
        from research.green.xavier16_cornerstone.astra_v3.model_v3 import _safe_delta_read

        # 1) Thread-safe _safe_delta_read under 2 concurrent threads (CUDA if available)
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        def _thr(_: int) -> float:
            q = torch.randn(4, 16, 8, device=dev)
            k = torch.randn(4, 16, 8, device=dev)
            q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            k = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            v = torch.randn(4, 16, 8, device=dev)
            lam = torch.full((4, 16), 0.9, device=dev)
            beta = torch.full((4, 16), 0.2, device=dev)
            return float(_safe_delta_read(q, k, v, lam, beta).abs().sum().item())
        with ThreadPoolExecutor(max_workers=2) as pool:
            vals = list(pool.map(_thr, [0, 1]))
        self.assertEqual(len(vals), 2)

        # 2) Exact dispatched_top2 bmm parity vs naive reference loop
        m = AstraCornerstoneV3(AstraCornerstoneV3Config.compact()).eval()
        rb = m.reasoner
        x = torch.randn(2, 10, m.cfg.d_model)
        bel = torch.zeros(2, 10, m.cfg.d_belief)
        with torch.no_grad():
            y_bmm, _, _, br = rb(x, bel, m.rope_cos, m.rope_sin)
            self.assertEqual(br, 2 * 10 * 2)
            # Recompute naive loop MoE output using exact same mid/n2/routing
            D, E, top_k = m.cfg.d_model, m.cfg.n_experts, m.cfg.top_k
            from research.green.xavier16_cornerstone.astra_v3.model_v3 import _rmsnorm, _rope_apply
            n1 = _rmsnorm(x, rb.norm1, m.cfg.eps)
            H, hd = m.cfg.n_heads, D // m.cfg.n_heads
            q = _rope_apply(_rmsnorm(rb.wq(n1).view(2, 10, H, hd), rb.q_norm, m.cfg.eps), m.rope_cos, m.rope_sin).transpose(1, 2)
            k = _rope_apply(_rmsnorm(rb.wk(n1).view(2, 10, H, hd), rb.k_norm, m.cfg.eps), m.rope_cos, m.rope_sin).transpose(1, 2)
            v = rb.wv(n1).view(2, 10, H, hd).transpose(1, 2)
            attn_out = rb.wo(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous().view(2, 10, D))
            Hkv, K = m.cfg.n_kv_heads, m.cfg.d_kv
            mqr = rb.mk_q(n1).float().view(2, 10, Hkv, K); mkr = rb.mk_k(n1).float().view(2, 10, Hkv, K); mv = rb.mk_v(n1).float().view(2, 10, Hkv, K)
            mg = rb.mk_g(n1).float().view(2, 10, Hkv, 2)
            mq = mqr / torch.sqrt((mqr * mqr).sum(-1, keepdim=True) + 1e-6)
            mk = mkr / torch.sqrt((mkr * mkr).sum(-1, keepdim=True) + 1e-6)
            lm = (0.5 + 0.49 * torch.sigmoid(mg[..., 0])) * torch.sigmoid(rb.mk_reset(n1).float())
            bt = torch.sigmoid(mg[..., 1])
            my = _safe_delta_read(mq.transpose(1, 2).reshape(2 * Hkv, 10, K), mk.transpose(1, 2).reshape(2 * Hkv, 10, K), mv.transpose(1, 2).reshape(2 * Hkv, 10, K), lm.transpose(1, 2).reshape(2 * Hkv, 10), bt.transpose(1, 2).reshape(2 * Hkv, 10)).view(2, Hkv, 10, K).transpose(1, 2)
            mo = rb.mk_o(my.reshape(2, 10, Hkv * K).type_as(x))
            bc = torch.tanh(rb.belief_in(n1)); bg = torch.sigmoid(rb.belief_gate(torch.cat([bel, n1], dim=-1)))
            bo = rb.belief_o((1.0 - bg) * bel + bg * bc)
            mid = x + attn_out + mo + bo
            n2 = _rmsnorm(mid, rb.norm2, m.cfg.eps)
            p_raw = F.softmax(F.linear(n2.float(), rb.centroids.float()) * (1.0 / (D ** 0.5)), dim=-1)
            tv, ti = torch.topk(p_raw, k=top_k, dim=-1)
            tv = (tv / tv.sum(-1, keepdim=True).clamp_min(1e-6)).type_as(n2)
            fx, fi, fw = n2.reshape(20, D), ti.reshape(20, top_k), tv.reshape(20, top_k)
            out_ref = torch.zeros_like(fx)
            for e in range(E):
                for s in range(top_k):
                    sel = (fi[:, s] == e).nonzero(as_tuple=False).squeeze(-1)
                    if sel.numel() == 0:
                        continue
                    xs = fx.index_select(0, sel); ws = fw.index_select(0, sel)[:, s:s+1]
                    fe = F.linear(F.silu(F.linear(xs, rb.w_gate[e])) * F.linear(xs, rb.w_up[e]), rb.w_down[e])
                    out_ref.index_add_(0, sel, fe * ws)
            y_ref = mid + out_ref.view(2, 10, D)
            self.assertLess(float((y_bmm - y_ref).abs().max().item()), 1e-5)

        # 3) _train_one_cell resume binds optimizer to loaded model & updates weights!
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            eps = {st: build_clean_episodes(st, n_episodes=16, seed=16901 + i) for i, st in enumerate(("A", "B", "C"))}
            shs = {st: build_intact_shard(eps[st], stage=st, fmt="direct", packing_mode="intact_block_masked", n_rows=8, seq_len=96, seed=16901 + i) for i, st in enumerate(("A", "B", "C"))}
            r1 = _train_one_cell(arm="C01_AstraV3", seed=16901, mode="smoke", shards=shs, stage_steps={"A": 2, "B": 0, "C": 0}, eff_batch=2, microbatch=2, lr=1e-3, dev=torch.device("cpu"), state_dir=tdp, deadline_ts=1e18)
            cp1 = Path(r1["checkpoint"]["path"])
            m_before, _ = load_astra_v3_checkpoint(cp1, device="cpu")
            w_before = m_before.lm_head.weight.detach().clone()
            r2 = _train_one_cell(arm="C01_AstraV3", seed=16901, mode="smoke", shards=shs, stage_steps={"A": 2, "B": 0, "C": 0}, eff_batch=2, microbatch=2, lr=1e-3, dev=torch.device("cpu"), state_dir=tdp, deadline_ts=1e18, resume_ckpt=cp1)
            m_after, _ = load_astra_v3_checkpoint(r2["checkpoint"]["path"], device="cpu")
            self.assertGreater(float((m_after.lm_head.weight - w_before).abs().max().item()), 1e-6)

            # 4) Isolated subprocess --worker-mode executes cleanly end-to-end
            sp_path = tdp / "shared_shards.pt"; _save_shards(sp_path, shs)
            res_json = tdp / "worker_res.json"
            proc = subprocess.run([
                sys.executable, "-B", "-m", "research.green.xavier16_cornerstone.astra_v3.campaign_v3",
                "--worker-mode", "--worker-gpu", "0", "--worker-shards", str(sp_path),
                "--worker-stage-steps", json.dumps({"A": 1, "B": 1, "C": 0}),
                "--worker-jobs", json.dumps([["C01_AstraV3", 16902]]),
                "--worker-result", str(res_json), "--worker-deadline-epoch", str(1e12),
                "--mode", "smoke", "--eff-batch", "2", "--microbatch", "2", "--lr", "1e-3",
                "--raw-out", str(tdp / "raw"), "--out-dir", str(tdp / "out"), "--export-dir", str(tdp / "exp"),
            ], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            payload = json.loads(res_json.read_text(encoding="utf-8"))
            self.assertEqual(payload["cells"][0]["status"], "COMPLETED")


if __name__ == "__main__":
    unittest.main()
