#!/usr/bin/env python3
"""
Pure-Python unit tests for HEXCORE Gen C-V9 (Theorems 55–57, Counterexamples CE-58..61,
Donors D22 & D23, PyTorch DifferentiableTombstoneStackGraphBlock AST contract,
GAUNTLET V9 pack HX17–HX19, and 5-seed experiment results).
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
V9_DIR = REPO_ROOT / "research" / "gen_c_v9_nonmarkovian_semigroup"

from research.gen_c_v9_nonmarkovian_semigroup.gauntlet_hexcore_v9_pack import (
    run_all as run_gauntlet_v9,
)
from research.gen_c_v9_nonmarkovian_semigroup.hexcore_dtsg_and_semigroup import (
    DifferentiableTombstoneStackGraphCore,
    detect_purely_singular_barrier,
    group_catalyzed_semigroup_recover,
)
from research.gen_c_v9_nonmarkovian_semigroup.hexcore_replication_ledger import (
    CanonicalReceipt,
    ReplicationAccountingLedger,
    effective_sample_size_cluster,
    se_underestimation_factor,
)


def _mat_mul(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    n = len(A)
    return [[sum(A[i][k] * B[k][j] for k in range(n)) for j in range(n)] for i in range(n)]


def _mat_pow(A: list[list[float]], e: int) -> list[list[float]]:
    n = len(A)
    res = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(e):
        res = _mat_mul(res, A)
    return res


def _frob_diff(A: list[list[float]], B: list[list[float]]) -> float:
    return math.sqrt(sum((A[i][j] - B[i][j]) ** 2 for i in range(len(A)) for j in range(len(A[0]))))


def _one_hot(idx: int, dim: int = 8) -> list[float]:
    v = [0.0] * dim
    v[idx] = 1.0
    return v


def _argmax(vec: list[float] | None) -> int | None:
    if vec is None:
        return None
    return max(range(len(vec)), key=lambda i: vec[i])


def _receipt(**overrides) -> CanonicalReceipt:
    base = dict(
        treatment={
            "architecture": "anra_s20",
            "loss_terms": "ce_state",
            "optimizer_groups": "muon_v2",
            "recipe": "v9",
            "precision": "bf16",
            "exposure": "100k",
        },
        stochastic_ancestry={
            "init_param_digest": "init_sha_1",
            "init_rng_seed": 41,
            "data_order_stream": "stream_a",
            "world_generator": "gen_v9",
            "parent_id": "root",
        },
        sampling={
            "latent_world_root": "w_root_1",
            "renderer_orbit": "canon",
            "transformed_input_digest": "prompt_1",
        },
        evaluation={
            "panel_id": "gauntlet_v21",
            "task_commitment": "exact",
            "decoder": "greedy",
            "scorer": "strict",
            "budget": "128",
        },
        execution={
            "job_id": "job_1",
            "attempt_id": "att_1",
            "worker_id": "w0",
            "hardware": "h100",
            "timestamp": "2026-12-12T00:00:00Z",
            "abs_path": "/tmp/j1",
        },
        selection={"decision_rule": "primary", "consulted_panels": ["gauntlet_v21"]},
        score=0.85,
    )
    for sec, updates in overrides.items():
        if isinstance(updates, dict) and isinstance(base.get(sec), dict):
            base[sec] = {**base[sec], **updates}
        else:
            base[sec] = updates
    return CanonicalReceipt(**base)


class TestGenCV9Pure(unittest.TestCase):
    def test_exact_rational_proofs_json(self) -> None:
        proof_path = V9_DIR / "proof_gen_c_v9_theorems.json"
        self.assertTrue(proof_path.exists())
        data = json.loads(proof_path.read_text(encoding="utf-8"))
        self.assertTrue(data["all_verified"])
        self.assertEqual(data["count"], 3)
        self.assertEqual(len(data["results"]), 3)
        for item in data["results"]:
            self.assertTrue(item["verified"], f"Unverified theorem: {item.get('theorem')}")

    def test_donor_d22a_group_catalyzed_semigroup_recovery(self) -> None:
        T1 = [[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        T2 = [[1.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]
        G_perm = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]

        # Coprime pairs (2,3), (3,4), (3,5) with orthogonal catalyst
        for a, b in ((2, 3), (3, 4), (3, 5)):
            for T in (T1, T2):
                rec = group_catalyzed_semigroup_recover(
                    catalyst_pow_a=_mat_pow(G_perm, a),
                    a=a,
                    catalyst_pow_b=_mat_pow(G_perm, b),
                    b=b,
                    catalyzed_word=_mat_mul(G_perm, T),
                    orthogonal_catalyst=True,
                )
                self.assertTrue(rec["recoverable"])
                self.assertLess(_frob_diff(rec["T_hat"], T), 1e-11)

        # Non-orthogonal general invertible catalyst via Gauss-Jordan
        G_gen = [[2.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 0.0, 2.0]]
        rec_gen = group_catalyzed_semigroup_recover(
            catalyst_pow_a=_mat_pow(G_gen, 2),
            a=2,
            catalyst_pow_b=_mat_pow(G_gen, 3),
            b=3,
            catalyzed_word=_mat_mul(G_gen, T2),
            orthogonal_catalyst=False,
        )
        self.assertTrue(rec_gen["recoverable"])
        self.assertLess(_frob_diff(rec_gen["T_hat"], T2), 1e-10)

        # CE-58 purely-singular barrier detector
        ce58 = detect_purely_singular_barrier([T1, T2])
        self.assertTrue(ce58["ce58_singular_barrier_active"])
        self.assertFalse(ce58["has_invertible_catalyst"])

    def test_donor_d22b_dtsg_core_stack_and_shuffled_graph(self) -> None:
        core = DifferentiableTombstoneStackGraphCore()
        # Deep LIFO push/pop/re-push without Pop-Ghost interference
        for i in range(20):
            core.stack_push(_one_hot(i % 8))
        for _ in range(11):
            core.stack_pop()
        # 9 items remain (indices 0..8 -> top is 8%8 = 0)
        top_v, live_m = core.stack_top()
        self.assertEqual(_argmax(top_v), 0)
        self.assertGreater(live_m, 0.99)
        # Re-push into slot 10 and pop it -> slot 9 must stay 0 with zero ghost bleed
        core.stack_push(_one_hot(5))
        core.stack_pop()
        top_v2, live_m2 = core.stack_top()
        self.assertEqual(_argmax(top_v2), 0)
        self.assertGreater(live_m2, 0.99)

        # KV overwrite + tombstone deletion (< 1e-3 deleted live mass!)
        k0, k1, v1, v2 = _one_hot(0), _one_hot(1), _one_hot(2), _one_hot(3)
        core.reset()
        core.kv_write(k0, v1)
        core.kv_write(k1, v1)
        core.kv_write(k0, v2)  # overwrite k0
        rd_ow, m_ow = core.kv_read(k0)
        self.assertEqual(_argmax(rd_ow), 3)
        self.assertGreater(m_ow, 0.99)
        self.assertLess(rd_ow[2], 1e-3)  # zero stale v1 bleed!

        core.kv_delete(k0)
        rd_del, m_del = core.kv_read(k0)
        self.assertIsNone(rd_del)
        self.assertLess(m_del, 1e-3)
        # Unrelated k1 untouched
        rd_k1, m_k1 = core.kv_read(k1)
        self.assertEqual(_argmax(rd_k1), 2)
        self.assertGreater(m_k1, 0.99)

    def test_donor_d23_palantiri_v9_all_5_fixtures_and_cache(self) -> None:
        # Exact math checks
        self.assertAlmostEqual(effective_sample_size_cluster([2, 2], rho=1.0), 2.0, places=12)
        self.assertAlmostEqual(se_underestimation_factor(2, 1.0), math.sqrt(2.0), places=12)

        # Fixture 1: A15/G-CORR replay
        led = ReplicationAccountingLedger("a15")
        r1 = _receipt(execution={"job_id": "j1", "attempt_id": "a1"}, stochastic_ancestry={"init_param_digest": "iA", "init_rng_seed": 1})
        r2 = _receipt(execution={"job_id": "j2", "attempt_id": "a2", "abs_path": "/other"}, stochastic_ancestry={"init_param_digest": "iA", "init_rng_seed": 1})
        r3 = _receipt(execution={"job_id": "j3", "attempt_id": "a3"}, stochastic_ancestry={"init_param_digest": "iB", "init_rng_seed": 2})
        r4 = _receipt(execution={"job_id": "j4", "attempt_id": "a4"}, stochastic_ancestry={"init_param_digest": "iB", "init_rng_seed": 2})
        for r in (r1, r2, r3, r4):
            led.reserve_and_publish(r)
        s = led.summarize_accounting(rho_within_seed=1.0)
        self.assertEqual(s["completed_jobs"], 4)
        self.assertEqual(s["independent_init_groups"], 2)
        self.assertEqual(s["unique_eval_panels"], 1)
        self.assertAlmostEqual(s["effective_sample_size_rho"], 2.0, places=6)

        # Fixture 2: Fork checkpoint + spoofed seed name
        led2 = ReplicationAccountingLedger("fork")
        led2.reserve_and_publish(_receipt(execution={"attempt_id": "a1"}, stochastic_ancestry={"init_param_digest": "ckpt_0", "init_rng_seed": 11, "data_order_stream": "d1", "parent_id": "ckpt_0"}))
        led2.reserve_and_publish(_receipt(execution={"attempt_id": "a2"}, stochastic_ancestry={"init_param_digest": "ckpt_0", "init_rng_seed": 99, "data_order_stream": "d2", "parent_id": "ckpt_0"}))
        s2 = led2.summarize_accounting(rho_within_seed=1.0)
        self.assertEqual(s2["independent_init_groups"], 1)
        self.assertEqual(s2["unique_data_streams"], 2)
        self.assertTrue(s2["copied_init_with_varied_seed_detected"])

        # Fixture 3: CAS crash-resume
        led3 = ReplicationAccountingLedger("cas")
        p1 = led3.reserve_and_publish(_receipt(execution={"job_id": "j1", "attempt_id": "w1"}))
        p2 = led3.reserve_and_publish(_receipt(execution={"job_id": "j2", "attempt_id": "w2"}))
        self.assertEqual(p1["reservation_key"], p2["reservation_key"])
        rec = led3.reconcile_after_crash()
        self.assertEqual(len(rec), 1)
        rej = led3.select_winner_cas(p2["reservation_key"], "w2")
        self.assertFalse(rej["selected"])
        self.assertEqual(rej["reason"], "already_selected_cas")

        # Fixture 4: Eval swap rejection
        r_a = _receipt(evaluation={"decoder": "greedy"})
        r_b = _receipt(evaluation={"decoder": "sample_t08"})
        cmp_ab = ReplicationAccountingLedger.assert_comparable(r_a, r_b)
        self.assertFalse(cmp_ab["comparable"])
        self.assertEqual(cmp_ab["reason"], "evaluation_mismatch_task_or_decoder")

        # Fixture 5: Missing anchor -> UNKNOWN_DEPENDENCE
        led5 = ReplicationAccountingLedger("missing")
        r_bad = _receipt(stochastic_ancestry={"init_param_digest": ""})
        res_bad = led5.reserve_and_publish(r_bad)
        self.assertEqual(res_bad["status"], "UNKNOWN_DEPENDENCE")
        self.assertTrue(led5.summarize_accounting()["claim_unresolved"])

        # A13 deduplicated inference cache
        calls = 0
        def fake_eval(txt: str) -> str:
            nonlocal calls
            calls += 1
            return f"ans:{txt}"
        for i in range(88):
            _, _ = led.cache_lookup_or_compute(
                checkpoint_digest="ckpt_a13",
                precision="bf16",
                decoder="greedy",
                transformed_text=f"prompt_{i % 32}",
                compute_fn=fake_eval,
            )
        self.assertEqual(calls, 32)
        self.assertEqual(led.summarize_accounting()["inference_cache_unique_entries"], 32)

    def test_pytorch_dtsg_block_ast_and_default_use_hexcore_false(self) -> None:
        state_src = (REPO_ROOT / "anra" / "core" / "hexcore_state.py").read_text(encoding="utf-8")
        tree = ast.parse(state_src)
        cls_names = {node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}
        self.assertIn("DifferentiableTombstoneStackGraphBlock", cls_names)
        self.assertIn("F.logsigmoid", state_src)

        brain_src = (REPO_ROOT / "anra_brain.py").read_text(encoding="utf-8")
        self.assertIn("use_hexcore: bool = False", brain_src)

    def test_gauntlet_v9_pack_3_of_3_pass(self) -> None:
        res = run_gauntlet_v9()
        self.assertTrue(res["all_passed"])
        self.assertEqual(res["passed_count"], 3)
        self.assertEqual([t["id"] for t in res["testers"]], ["HX17", "HX18", "HX19"])

    def test_three_controlled_v9_experiments_json(self) -> None:
        e1 = json.loads((V9_DIR / "exp_v9_1_results.json").read_text(encoding="utf-8"))
        self.assertEqual(e1["ce52_monogenic_identifiable_mean"], 0.0)
        self.assertEqual(e1["ce58_word_collision_mean"], 1.0)
        self.assertEqual(e1["ce58_barrier_detection_mean"], 1.0)
        self.assertLess(e1["gd_no_catalyst"]["l1_exact_acc_mean"], 0.25)
        self.assertEqual(e1["group_catalyzed_d22a"]["sigma_0.00"]["l1_exact_acc_mean"], 1.0)
        self.assertEqual(e1["group_catalyzed_d22a"]["sigma_0.15"]["l1_exact_acc_mean"], 1.0)

        e2 = json.loads((V9_DIR / "exp_v9_2_results.json").read_text(encoding="utf-8"))
        self.assertEqual(e2["suite_a_stack_mean"]["fixed_dim_linear_state_ce59a"]["depth_16"], 0.0)
        self.assertLess(e2["suite_a_stack_mean"]["recency_softmax_no_tombstone_ce59b"]["depth_16"], 0.30)
        self.assertEqual(e2["suite_a_stack_mean"]["dtsg_core_soft_beta12"]["depth_32"], 1.0)
        self.assertEqual(e2["suite_c_gauntlet_v21_mean"]["stale_evidence_mirage_ce60"]["aggregate_view_acc"], 0.75)
        self.assertEqual(e2["suite_c_gauntlet_v21_mean"]["stale_evidence_mirage_ce60"]["rel_edit_responsiveness"], 0.0)
        self.assertEqual(e2["suite_c_gauntlet_v21_mean"]["dtsg_core_soft_beta12"]["rel_edit_responsiveness"], 1.0)

        e3 = json.loads((V9_DIR / "exp_v9_3_results.json").read_text(encoding="utf-8"))
        a15 = e3["cluster_pseudoreplication_mean"]["a15_gcorr_n2_m2"]["rho_1.0"]
        self.assertGreater(a15["naive_z_fpr_mean"], 0.14)
        self.assertLess(abs(a15["cluster_corrected_z_fpr_mean"] - 0.05), 0.015)
        self.assertGreater(a15["naive_empirical_t_fpr_mean"], 0.25)
        self.assertLess(abs(a15["cluster_level_t_fpr_mean"] - 0.05), 0.015)
        self.assertEqual(e3["a13_dedup_cache_audit"]["unique_prompt_evaluations"], 32)
        self.assertTrue(e3["a13_dedup_cache_audit"]["inflated_n_prevented"])


if __name__ == "__main__":
    unittest.main()
