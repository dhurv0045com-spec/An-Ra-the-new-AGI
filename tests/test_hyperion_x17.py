"""Regression & Verification Suite for Hyperion X17 (`hyperion-x17-v1`)."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

import torch

from gauntlet.ivil import run_ivil_suite
from research.green.hyperion_x17.benchmarks_x17 import (
    PAD,
    STAGES_8,
    audit_split_against_exposure,
    build_8stage_shards,
    build_depth_gen_suite,
    make_hyperion_sealed_cases,
    run_active_voi_benchmark,
    run_hyperion_continuous_env,
)
from research.green.hyperion_x17.chunk_delta import (
    chunk_delta_read,
    delta_state_step,
)
from research.green.hyperion_x17.mech_interp_x17 import (
    OBJECTIVE_NAMES,
    compute_hyperion_grad_conflicts,
    probe_depth_difficulty_correlation,
    probe_expert_specialization,
    probe_hypothesis_bank,
    run_hyperion_causal_patching,
)
from research.green.hyperion_x17.model_x17 import (
    HyperionX17,
    HyperionX17Config,
    build_hyperion_x17_ivil_subject,
    hyperion_x17_loss,
    load_hyperion_x17_checkpoint,
    save_hyperion_x17_checkpoint,
    voi_optimal_action_env,
)
from research.green.hyperion_x17.optimizer_continual import (
    HierarchicalContinualGuard,
    HyperionMuonHybrid,
    SurpriseReplayBuffer,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
X17_DIR = REPO_ROOT / "research" / "green" / "hyperion_x17"


def _sequential_delta_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    lam: torch.Tensor,
    beta: torch.Tensor,
    init_state: torch.Tensor | None = None,
    doc_reset: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference sequential rollout built directly on `delta_state_step`."""
    T = int(q.size(-2))
    s = init_state
    ys: list[torch.Tensor] = []
    for t in range(T):
        rst_t = None if doc_reset is None else doc_reset[..., t]
        y_t, s = delta_state_step(
            q[..., t, :], k[..., t, :], v[..., t, :], lam[..., t], beta[..., t], s, doc_reset=rst_t
        )
        ys.append(y_t)
    assert s is not None
    return torch.stack(ys, dim=-2), s


def _ast_calls_solve_triangular(py_path: Path) -> list[int]:
    """Return line numbers of any executable `solve_triangular` call or attribute reference."""
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    hits: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "solve_triangular":
            hits.append(int(node.lineno))
        elif isinstance(node, ast.Name) and node.id == "solve_triangular":
            hits.append(int(node.lineno))
    return hits


def _has_c17_toolchain() -> bool:
    try:
        r = subprocess.run(
            [sys.executable, "-m", "ziglang", "cc", "--version"],
            capture_output=True,
            text=True,
            check=False,
        )
        if r.returncode == 0:
            return True
    except OSError:
        pass
    return bool(shutil.which("gcc") or shutil.which("clang"))


def _has_cargo_toolchain() -> bool:
    return bool(shutil.which("cargo"))


class TestHyperionX17(unittest.TestCase):
    def test_01_chunk_delta_exact_parity_and_doc_reset(self) -> None:
        # 1) Static AST check: chunk_delta.py must NEVER call torch.linalg.solve_triangular.
        chunk_py = X17_DIR / "chunk_delta.py"
        hits = _ast_calls_solve_triangular(chunk_py)
        self.assertEqual(hits, [], f"Forbidden solve_triangular reference in chunk_delta.py at lines {hits}")

        torch.manual_seed(17011)
        B, T, K, V = 3, 37, 12, 12
        q = torch.randn(B, T, K)
        k = torch.randn(B, T, K)
        k = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        v = torch.randn(B, T, V)
        lam = 0.5 + 0.49 * torch.rand(B, T)
        beta = torch.rand(B, T)
        s0 = torch.randn(B, V, K) * 0.25
        doc_reset = torch.zeros(B, T, dtype=torch.bool)
        doc_reset[:, 0] = True
        doc_reset[:, 11] = True
        doc_reset[:, 32] = True

        # 2) Forward parity across multiple chunk sizes, init_state, and doc_reset.
        for csz in (8, 16, 32):
            y_seq, s_seq = _sequential_delta_ref(q, k, v, lam, beta, init_state=s0, doc_reset=doc_reset)
            y_chk, s_chk = chunk_delta_read(
                q, k, v, lam, beta,
                chunk_size=csz,
                init_state=s0,
                return_final_state=True,
                doc_reset=doc_reset,
            )
            self.assertLess(float((y_chk - y_seq).abs().max().item()), 1e-5, f"output mismatch chunk_size={csz}")
            self.assertLess(float((s_chk - s_seq).abs().max().item()), 1e-5, f"final_state mismatch chunk_size={csz}")

        # 3) Zero cross-doc leak after doc_reset boundary.
        q_alt, k_alt, v_alt = q.clone(), k.clone(), v.clone()
        q_alt[:, :11] = torch.randn_like(q_alt[:, :11])
        k_alt[:, :11] = torch.randn_like(k_alt[:, :11])
        v_alt[:, :11] = torch.randn_like(v_alt[:, :11])
        y_a, s_a = chunk_delta_read(q, k, v, lam, beta, chunk_size=16, init_state=s0, return_final_state=True, doc_reset=doc_reset)
        y_b, s_b = chunk_delta_read(q_alt, k_alt, v_alt, lam, beta, chunk_size=16, init_state=s0, return_final_state=True, doc_reset=doc_reset)
        self.assertLess(float((y_a[:, 11:] - y_b[:, 11:]).abs().max().item()), 1e-6)
        self.assertLess(float((s_a - s_b).abs().max().item()), 1e-6)

        # 4) Degenerate all-identical keys (lam=1, beta=1) edge case.
        k_same = k[:2, :1, :].expand(2, 19, K).clone()
        q_same = k_same.clone()
        v_same = torch.randn(2, 19, V)
        ones = torch.ones(2, 19)
        y_id_seq, s_id_seq = _sequential_delta_ref(q_same, k_same, v_same, ones, ones)
        y_id_chk, s_id_chk = chunk_delta_read(q_same, k_same, v_same, ones, ones, chunk_size=8, return_final_state=True)
        self.assertLess(float((y_id_chk - y_id_seq).abs().max().item()), 1e-5)
        self.assertLess(float((s_id_chk - s_id_seq).abs().max().item()), 1e-5)

        # 5) Autograd gradient parity & finiteness (incl. init_state and doc_reset).
        def _grad_pack(use_chunk: bool) -> list[torch.Tensor]:
            qg = q.clone().detach().requires_grad_(True)
            kg = k.clone().detach().requires_grad_(True)
            vg = v.clone().detach().requires_grad_(True)
            lg = lam.clone().detach().requires_grad_(True)
            bg = beta.clone().detach().requires_grad_(True)
            sg = s0.clone().detach().requires_grad_(True)
            if use_chunk:
                yo, so = chunk_delta_read(
                    qg, kg, vg, lg, bg,
                    chunk_size=16, init_state=sg, return_final_state=True, doc_reset=doc_reset,
                )
            else:
                yo, so = _sequential_delta_ref(qg, kg, vg, lg, bg, init_state=sg, doc_reset=doc_reset)
            loss = (yo * torch.linspace(-1.0, 1.0, yo.numel()).view_as(yo)).sum() + 0.5 * (so * so).sum()
            loss.backward()
            return [qg.grad, kg.grad, vg.grad, lg.grad, bg.grad, sg.grad]

        g_seq = _grad_pack(use_chunk=False)
        g_chk = _grad_pack(use_chunk=True)
        for name, gs, gc in zip(("q", "k", "v", "lam", "beta", "init_state"), g_seq, g_chk):
            self.assertTrue(torch.isfinite(gc).all(), f"Non-finite gradient on {name}")
            self.assertLess(float((gc - gs).abs().max().item()), 2e-4, f"Grad mismatch on {name}")

        # 6) Regression check: inference_mode -> train transition must NOT poison _MASK_CACHE.
        q_c = torch.randn(2, 64, 8)
        k_c = torch.randn(2, 64, 8)
        v_c = torch.randn(2, 64, 8)
        lam_c = torch.full((2, 64), 0.9)
        beta_c = torch.full((2, 64), 0.25)
        with torch.inference_mode():
            y_inf = chunk_delta_read(q_c, k_c, v_c, lam_c, beta_c, chunk_size=24)
            self.assertTrue(torch.isfinite(y_inf).all())
        q_tr = q_c.clone().requires_grad_(True)
        k_tr = k_c.clone().requires_grad_(True)
        v_tr = v_c.clone().requires_grad_(True)
        y_tr = chunk_delta_read(q_tr, k_tr, v_tr, lam_c, beta_c, chunk_size=24)
        y_tr.sum().backward()
        self.assertTrue(torch.isfinite(q_tr.grad).all())
        self.assertTrue(torch.isfinite(k_tr.grad).all())
        self.assertTrue(torch.isfinite(v_tr.grad).all())

    def test_02_hyperion_scale_causality_induction_and_token_adaptive(self) -> None:
        # 1) Exact scale_22m parameter envelope.
        m22 = HyperionX17(HyperionX17Config.scale_22m())
        pc = m22.param_count()
        self.assertGreaterEqual(pc, 20_500_000, f"scale_22m param count too low: {pc}")
        self.assertLessEqual(pc, 23_800_000, f"scale_22m param count too high: {pc}")

        # 2) ARCH05 strict causality <= 1e-5 across K=1,2,4,8 for both induction bias True/False.
        torch.manual_seed(17021)
        t1 = torch.randint(33, 120, (1, 20))
        t2 = t1.clone()
        t2[:, 10:] = (t2[:, 10:] + 17) % 90 + 33
        for ind in (True, False):
            mc = HyperionX17(HyperionX17Config.compact(use_induction_bias=ind)).eval()
            for k in (1, 2, 4, 8):
                with torch.inference_mode():
                    l1 = mc.forward_with_meta(t1, max_k=k)["logits"][:, :10].float()
                    l2 = mc.forward_with_meta(t2, max_k=k)["logits"][:, :10].float()
                leak = float((l1 - l2).abs().max().item())
                self.assertLessEqual(leak, 1e-5, f"ARCH05 leak={leak:.3e} at K={k}, induction={ind}")

        # 3) Zero cross-document leakage under doc_ids.
        mc = HyperionX17(HyperionX17Config.compact(use_induction_bias=True, n_hypotheses=4)).eval()
        docs = torch.tensor([[0] * 10 + [1] * 10], dtype=torch.long)
        with torch.inference_mode():
            y1 = mc.forward_with_meta(t1, doc_ids=docs)["logits"][:, :10].float()
            y2 = mc.forward_with_meta(t2, doc_ids=docs)["logits"][:, :10].float()
        self.assertLess(float((y1 - y2).abs().max().item()), 1e-5)

        # 4) token_adaptive depth saves compute when halt bias is strongly positive.
        mt = HyperionX17(HyperionX17Config.compact(depth_mode="token_adaptive", exit_threshold=0.90)).eval()
        with torch.no_grad():
            mt.halt_w.bias.fill_(10.0)
        with torch.inference_mode():
            tmeta = mt.forward_with_meta(t1)
        self.assertGreater(float(tmeta["compute_saved_frac"]), 0.0, f"Expected compute saved > 0, got {tmeta['compute_saved_frac']}")
        self.assertLess(int(tmeta["executed_steps"]), mt.cfg.max_thought_steps)

        # 5) M=4 multi-hypothesis belief & carryable final_delta_state change outputs.
        with torch.inference_mode():
            base_m = mc.forward_with_meta(t1)
            self.assertEqual(int(base_m["final_hypotheses"].size(-2)), 4)
            H0 = torch.zeros_like(base_m["final_hypotheses"])
            lw0 = torch.zeros_like(base_m["final_hyp_log_w"])
            H1 = torch.ones_like(H0) * 1.5
            lw1 = torch.tensor([[[3.0, -2.0, -2.0, -2.0]]]).expand_as(lw0).clone()
            out_h0 = mc.forward_with_meta(t1, init_belief={"H": H0, "log_w": lw0})["logits"].float()
            out_h1 = mc.forward_with_meta(t1, init_belief={"H": H1, "log_w": lw1})["logits"].float()
            self.assertGreater(float((out_h0 - out_h1).abs().max().item()), 1e-4)

            sg0 = torch.zeros_like(base_m["final_delta_state"]["global"])
            sr0 = torch.zeros_like(base_m["final_delta_state"]["reasoner"])
            sg1 = torch.randn_like(sg0) * 0.75
            sr1 = torch.randn_like(sr0) * 0.75
            out_s0 = mc.forward_with_meta(t1, init_delta_state={"global": sg0, "reasoner": sr0})["logits"].float()
            out_s1 = mc.forward_with_meta(t1, init_delta_state={"global": sg1, "reasoner": sr1})["logits"].float()
            self.assertGreater(float((out_s0 - out_s1).abs().max().item()), 1e-4)

        # 6) All 5 VOI actions uniquely optimal in their regimes.
        self.assertTrue(voi_optimal_action_env()["all_5_actions_uniquely_optimal"])

    def test_03_muon_hybrid_guard_and_replay_bit_exact_resume(self) -> None:
        torch.manual_seed(17031)
        cfg = HyperionX17Config.compact()
        m_full = HyperionX17(cfg)
        opt_full = HyperionMuonHybrid(m_full, lr=1e-3, muon_lr=1e-3)
        gs = opt_full.group_summary()
        self.assertIn("muon_2d", gs)
        self.assertIn("muon_3d_experts", gs)

        guard_full = HierarchicalContinualGuard(pad_token_id=PAD, ortho_tol=1e-12, lambda_ewc=0.5)
        buf_full = SurpriseReplayBuffer(max_items=24, seed=17031, pad_token_id=PAD)

        x1 = torch.randint(33, 120, (2, 16))
        y1 = torch.randint(33, 120, (2, 16))
        x2 = torch.randint(33, 120, (2, 16))
        y2 = torch.randint(33, 120, (2, 16))
        wt = torch.ones(2, 16)
        am = torch.ones(2, 16)
        doc = torch.zeros(2, 16, dtype=torch.long)

        # 1) Consolidate Stage S1 and check ||U^T U - I|| < 1e-12 across all 3 blocks.
        c_rep = guard_full.consolidate_stage(m_full, x1, stage_id="S1", doc_ids=doc, max_rank_per_stage=8)
        self.assertEqual(set(c_rep["ranks"].keys()), {"local_block", "global_block", "reasoner"})
        for bname, oerr in c_rep["ortho_errors"].items():
            self.assertLess(float(oerr), 1e-12, f"Ortho error on {bname}: {oerr}")
        for bname, u in guard_full.bases.items():
            gram = u.T @ u
            eye = torch.eye(u.size(1), dtype=torch.float64)
            self.assertLess(float((gram - eye).abs().max().item()), 1e-12, f"Basis non-orthonormal on {bname}")

        # 2) Populate replay buffer with rare-stage preservation check.
        buf_full.add_batch(
            torch.randint(33, 120, (2, 12)),
            torch.ones(2, 12),
            torch.ones(2, 12, dtype=torch.uint8),
            torch.zeros(2, 12, dtype=torch.long),
            stage_id="RARE",
            surprise_scores=[5.0, 4.5],
        )
        for idx in range(25):
            buf_full.add_batch(
                torch.randint(33, 120, (2, 12)),
                torch.ones(2, 12),
                torch.ones(2, 12, dtype=torch.uint8),
                torch.zeros(2, 12, dtype=torch.long),
                stage_id="MAJOR",
                surprise_scores=[0.2, 0.3 + 0.01 * idx],
            )
        sc = buf_full.stage_counts()
        self.assertIn("RARE", sc, f"Rare stage starved: {sc}")
        self.assertGreater(sc["RARE"], 0)
        self.assertLessEqual(len(buf_full), 24)

        # 3) Step 1 with protected_step (assert nullspace drift < 1e-6).
        loss1, _ = hyperion_x17_loss(m_full.forward_with_meta(x1, doc_ids=doc), y1, wt, answer_mask=am)
        (loss1 + guard_full.ewc_penalty(m_full)).backward()
        p_metrics1 = guard_full.protected_step(m_full, opt_full)
        opt_full.zero_grad(set_to_none=True)
        self.assertLess(float(p_metrics1["max_drift"]), 1e-6, f"Nullspace drift too high: {p_metrics1}")

        # 4) Bit-exact save/resume across model + HyperionMuonHybrid + HierarchicalContinualGuard + SurpriseReplayBuffer.
        with tempfile.TemporaryDirectory() as td:
            cp = Path(td) / "x17_resume.pt"
            save_hyperion_x17_checkpoint(
                cp,
                m_full,
                optimizer=opt_full,
                step=1,
                tokens_seen=32,
                data_cursor=2,
                stage="S1",
                seed=17031,
                extra={
                    "guard_state": guard_full.state_dict(),
                    "replay_state": buf_full.state_dict(),
                },
            )

            # Uninterrupted step 2
            samp_un = buf_full.sample_mix(4, device="cpu")
            loss2_un, _ = hyperion_x17_loss(m_full.forward_with_meta(x2, doc_ids=doc), y2, wt, answer_mask=am)
            tot2_un = loss2_un + guard_full.ewc_penalty(m_full)
            tot2_un.backward()
            p_metrics2_un = guard_full.protected_step(m_full, opt_full)
            opt_full.zero_grad(set_to_none=True)
            self.assertLess(float(p_metrics2_un["max_drift"]), 1e-6)

            # Resumed step 2
            m_res, payload = load_hyperion_x17_checkpoint(cp, device="cpu", restore_rng=True)
            m_res.train()
            opt_res = HyperionMuonHybrid(m_res, lr=1e-3, muon_lr=1e-3)
            opt_res.load_state_dict(payload["opt_state"])
            guard_res = HierarchicalContinualGuard(pad_token_id=PAD, ortho_tol=1e-12, lambda_ewc=0.5)
            guard_res.load_state_dict(payload["extra"]["guard_state"], device="cpu")
            buf_res = SurpriseReplayBuffer(max_items=24, seed=999, pad_token_id=PAD)
            buf_res.load_state_dict(payload["extra"]["replay_state"])

            samp_re = buf_res.sample_mix(4, device="cpu")
            self.assertTrue(torch.equal(samp_un["tokens"], samp_re["tokens"]))
            self.assertEqual(samp_un["stage_ids"], samp_re["stage_ids"])

            loss2_re, _ = hyperion_x17_loss(m_res.forward_with_meta(x2, doc_ids=doc), y2, wt, answer_mask=am)
            tot2_re = loss2_re + guard_res.ewc_penalty(m_res)
            tot2_re.backward()
            p_metrics2_re = guard_res.protected_step(m_res, opt_res)
            opt_res.zero_grad(set_to_none=True)
            self.assertLess(float(p_metrics2_re["max_drift"]), 1e-6)

        self.assertEqual(float(tot2_un.detach().item()), float(tot2_re.detach().item()))
        for (na, pa), (nb, pb) in zip(m_full.named_parameters(), m_res.named_parameters(), strict=True):
            self.assertEqual(float((pa - pb).abs().max().item()), 0.0, f"Bit-exact resume drift on {na}")

    def test_04_benchmarks_8stage_noncomm_continuous_voi_sealed(self) -> None:
        # 1) 8-stage curriculum: fragmentation_rate == 0.0 and 0 train/eval raw overlap.
        curr = build_8stage_shards(
            n_train_per_stage=32,
            n_eval_per_stage=12,
            n_rows=24,
            seq_len=192,
            seed=17401,
        )
        self.assertEqual(tuple(curr["stages"]), STAGES_8)
        self.assertTrue(curr["all_fragmentation_zero"])
        for st in STAGES_8:
            self.assertEqual(curr["shards"][st].fragmentation_rate, 0.0, f"Fragmentation > 0 on {st}")
            self.assertEqual(curr["dedup_audit"][st]["raw_overlap_count"], 0, f"Overlap on {st}")
        self.assertTrue(curr["all_dedup_passed"])

        # 2) Depth-gen noncommutative suite: 100% programmatically verified & 0 overlap.
        dg = build_depth_gen_suite(
            n_train_per_depth=12,
            n_eval_per_depth=8,
            n_rows=16,
            seq_len=192,
            seed=17451,
        )
        self.assertEqual(dg["noncomm_verified_rate"], 1.0)
        self.assertEqual(dg["train_eval_raw_overlap"], 0)
        self.assertEqual(dg["train_shard_fragmentation_rate"], 0.0)

        # 3) Opaque poisoned-source continuous env blocks BOTH copy_dummy & majority_dummy (< 0.35).
        m = HyperionX17(HyperionX17Config.compact()).eval()
        env = run_hyperion_continuous_env(m, torch.device("cpu"), n_steps=24, seed=17800)
        self.assertFalse(env["contains_lexical_cues"])
        self.assertTrue(env["copy_dummy_blocked"])
        self.assertTrue(env["majority_dummy_blocked"])
        self.assertLess(float(env["copy_dummy_acc"]), 0.35)
        self.assertLess(float(env["majority_dummy_acc"]), 0.35)

        # 4) Active VOI oracle beats random.
        voi = run_active_voi_benchmark(m, torch.device("cpu"), n_trials=16, seed=17900)
        self.assertTrue(voi["oracle_beats_random"], f"VOI oracle did not beat random: {voi}")

        # 5) D_SEALED has 0 overlap with ALL 8 training shards.
        sealed = make_hyperion_sealed_cases(n_episodes=20, seed=991717)
        s_audit = audit_split_against_exposure(curr["shards"], sealed)
        self.assertTrue(s_audit["passed"], f"D_SEALED overlap audit failed: {s_audit}")
        self.assertEqual(s_audit["raw_overlap_count"], 0)

    def test_05_mech_interp_5site_patching_and_probes(self) -> None:
        m = HyperionX17(HyperionX17Config.compact(n_hypotheses=4, n_experts=4)).eval()
        dev = torch.device("cpu")

        # 1) Multi-site causal patching (h_glob, step_0, step_last, init_state, init_hyp).
        patch = run_hyperion_causal_patching(m, dev)
        for site in ("h_glob", "step_0", "step_last"):
            self.assertIn(site, patch["activation_sites"])
            self.assertTrue(patch["activation_sites"][site]["supported"], f"Site {site} unsupported")
            self.assertIn("matched_norm_random", patch["activation_sites"][site]["controls"])
            self.assertIn("wrong_source", patch["activation_sites"][site]["controls"])
        for sk in ("init_state", "init_hyp"):
            self.assertIn(sk, patch["state_swaps"])
            self.assertTrue(patch["state_swaps"][sk]["supported"], f"State swap {sk} unsupported")
            self.assertIn("matched_norm_random", patch["state_swaps"][sk]["controls"])
            self.assertIn("wrong_source", patch["state_swaps"][sk]["controls"])

        # 2) Hypothesis bank probe.
        hb = probe_hypothesis_bank(m, dev)
        self.assertTrue(hb["supported"])
        self.assertEqual(hb["n_slots"], 4)
        self.assertIn("jsd_bits_clean_vs_conflicting", hb)
        self.assertIn("jsd_bits_clean_vs_shifted", hb)

        # 3) Adaptive depth vs difficulty correlation probe.
        dd = probe_depth_difficulty_correlation(m, dev, n_per_depth=4, depths=(2, 4, 8))
        self.assertIn("pearson_r_depth_vs_query_exp_steps", dd)
        self.assertIn("spearman_rho_depth_vs_query_exp_steps", dd)
        self.assertEqual(set(dd["per_depth"].keys()), {"2", "4", "8"})

        # 4) Expert specialization probe.
        es = probe_expert_specialization(m, dev, n_per_stage=2)
        self.assertTrue(es["supported"])
        self.assertEqual(es["n_experts"], 4)
        self.assertEqual(es["n_stages"], len(STAGES_8))
        self.assertIn("generalized_stage_jsd_bits", es)

        # 5) 7-objective gradient conflict matrix.
        inp = torch.randint(33, 120, (2, 16))
        tgt = torch.randint(33, 120, (2, 16))
        wt = torch.ones(2, 16)
        am = torch.ones(2, 16)
        gc = compute_hyperion_grad_conflicts(m, inp, tgt, wt, am)
        self.assertEqual(tuple(gc["objectives"]), OBJECTIVE_NAMES)
        for o in OBJECTIVE_NAMES:
            self.assertIn(o, gc["pairwise_grad_cosine"])
        self.assertGreater(float(gc["effective_rank"]), 0.0)

    def test_06_honest_ivil_v3_zero_adapter_errors(self) -> None:
        m = HyperionX17(HyperionX17Config.compact()).eval()
        with tempfile.TemporaryDirectory() as td:
            rep = run_ivil_suite(
                [build_hyperion_x17_ivil_subject(m, subject_id="hyperion_x17_ut", device="cpu")],
                out_dir=Path(td),
                batch_sizes=(1, 4),
                bench_repeats=1,
                run_cross_runtime=False,
            )
        aes = [
            p["probe_id"]
            for sr in rep["subjects"]
            for p in sr["probes"]
            if str(p["status"]).upper() == "ADAPTER_ERROR"
        ]
        self.assertEqual(aes, [], f"IVIL ADAPTER_ERRORs: {aes}")
        alg11 = [p for sr in rep["subjects"] for p in sr["probes"] if p["probe_id"] == "IVIL-ALG11"][0]
        self.assertEqual(alg11["status"], "PASS")

    def test_07_c17_and_rust_native_parity(self) -> None:
        ran_any = False
        sub_env = dict(os.environ)
        sub_env["PYTHONPATH"] = str(REPO_ROOT)

        if _has_c17_toolchain():
            ran_any = True
            c17_script = X17_DIR / "c17_engine" / "build_and_verify.py"
            proc = subprocess.run(
                [sys.executable, "-B", str(c17_script)],
                cwd=str(REPO_ROOT),
                env=sub_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"c17 build_and_verify failed:\n{proc.stdout}\n{proc.stderr}")
            self.assertIn("VERIFIED", proc.stdout)
            payload = json.loads(proc.stdout)
            self.assertEqual(payload.get("status"), "VERIFIED")
            self.assertTrue(payload.get("checks", {}).get("zero_binaries_in_workspace", False))

        if _has_cargo_toolchain():
            ran_any = True
            rust_script = X17_DIR / "rust_memory" / "verify_rust.py"
            proc = subprocess.run(
                [sys.executable, "-B", str(rust_script)],
                cwd=str(REPO_ROOT),
                env=sub_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"rust verify_rust failed:\n{proc.stdout}\n{proc.stderr}")
            self.assertIn("VERIFIED", proc.stdout)
            payload = json.loads(proc.stdout)
            self.assertEqual(payload.get("status"), "VERIFIED")
            self.assertTrue(payload.get("workspace_clean_zero_binaries", False))

        if not ran_any:
            self.skipTest("Neither C17 toolchain (ziglang/gcc/clang) nor Rust cargo is available")

    def test_08_campaign_subprocess_worker_and_smoke_cold_import(self) -> None:
        campaign_py = X17_DIR / "campaign_x17.py"
        importer_py = X17_DIR / "cold_importer_x17.py"
        self.assertTrue(campaign_py.is_file(), f"Missing {campaign_py}")
        self.assertTrue(importer_py.is_file(), f"Missing {importer_py}")

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            raw_out = tdp / "raw"
            out_dir = tdp / "out"
            export_dir = tdp / "export"

            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "research.green.hyperion_x17.campaign_x17",
                    "--mode",
                    "smoke",
                    "--seeds",
                    "17001",
                    "--raw-out",
                    str(raw_out),
                    "--out-dir",
                    str(out_dir),
                    "--export-dir",
                    str(export_dir),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"campaign_x17 smoke failed:\n{proc.stdout}\n{proc.stderr}")

            manifest_path = out_dir / "RUN_MANIFEST.json"
            self.assertTrue(manifest_path.is_file(), f"Missing {manifest_path}")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(int(manifest.get("ivil_adapter_errors", -1)), 0)
            if "dedup_all_passed" in manifest:
                self.assertTrue(bool(manifest["dedup_all_passed"]))
            else:
                self.assertTrue(all(v.get("passed", False) for v in manifest.get("dedup_audit", {}).values()))

            zips = sorted(export_dir.glob("*.zip"))
            analysis_zips = [z for z in zips if "analysis" in z.name.lower()]
            state_zips = [z for z in zips if "state" in z.name.lower()]
            self.assertTrue(analysis_zips, f"No analysis zip found in {export_dir}: {zips}")
            self.assertTrue(state_zips, f"No state zip found in {export_dir}: {zips}")

            imp_proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "research.green.hyperion_x17.cold_importer_x17",
                    "--analysis-zip",
                    str(analysis_zips[0]),
                    "--state-zip",
                    str(state_zips[0]),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(imp_proc.returncode, 0, f"cold_importer_x17 failed:\n{imp_proc.stdout}\n{imp_proc.stderr}")
            imp = json.loads(imp_proc.stdout)
            self.assertTrue(bool(imp.get("passed", False)), f"Cold import failed: {imp}")
            self.assertTrue(bool(imp.get("cold_checkpoint_replay_ok", False)), f"Cold replay failed: {imp}")
            self.assertEqual(int(imp.get("ivil_adapter_errors", -1)), 0, f"IVIL errors in cold import: {imp}")


if __name__ == "__main__":
    unittest.main()
