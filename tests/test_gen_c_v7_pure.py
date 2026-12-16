#!/usr/bin/env python3
"""
Pure-Python unit tests for HEXCORE Gen C-V7 Breakthroughs (Theorems 48–50, CE-51..CE-53,
Donors D18 & D19, GAUNTLET HX11–HX13, and all 4 verified JSON artifacts).
"""

import json
from pathlib import Path
import unittest

from research.gen_c_v7_breakthroughs.gauntlet_hexcore_v7_pack import run_all_hx_v7
from research.gen_c_v7_breakthroughs.hexcore_v7_mechanisms import (
    LayerwiseCSBGSNPAdapter,
    PDTAMEvent,
    ProjectiveDeltaTombstoneMemory,
    RecencySinkSoftmaxMemory,
    bezout_transpose_factorize,
    check_coprime_depth_identifiability,
    detect_semigroup_absorption_risk,
)

V7_DIR = Path(__file__).resolve().parent.parent / "research" / "gen_c_v7_breakthroughs"


class TestGenCV7Breakthroughs(unittest.TestCase):
    def test_pdtam_parallel_scan_and_multihop_erasure(self) -> None:
        d = 4
        e = [[1.0 if i == j else 0.0 for j in range(d)] for i in range(d)]
        events = [
            PDTAMEvent(key=e[0], value=e[3]),
            PDTAMEvent(key=e[1], value=e[2]),
            PDTAMEvent(key=e[0], value=e[1]),  # conflict_last_write: A -> B
            PDTAMEvent(key=e[2], value=e[3]),
            PDTAMEvent(key=e[1], erase=True),  # erase_relevant: ERASE B
        ]
        seq = ProjectiveDeltaTombstoneMemory(dim=d)
        for ev in events:
            seq.apply_event(ev)
        par = ProjectiveDeltaTombstoneMemory(dim=d)
        par.load_parallel_scan(events)

        for r in range(d):
            self.assertAlmostEqual(seq.c[r], par.c[r], places=12)
            for c in range(d):
                self.assertAlmostEqual(seq.M[r][c], par.M[r][c], places=12)

        self.assertEqual(par.query_entity(e[0], e)[0], 1)
        self.assertIsNone(par.query_entity(e[1], e)[0])
        self.assertEqual(par.query_entity(e[2], e)[0], 3)
        self.assertIsNone(par.query_entity(e[3], e)[0])
        mh_ent, _, mh_present = par.multihop_query(e[0], hops=2, entity_embeddings=e)
        self.assertIsNone(mh_ent)
        self.assertFalse(mh_present)

    def test_recency_sink_softmax_memory(self) -> None:
        d = 4
        e = [[1.0 if i == j else 0.0 for j in range(d)] for i in range(d)]
        rs = RecencySinkSoftmaxMemory()
        entries = [(e[0], 3), (e[1], 2), (e[0], 1), (e[2], 3), (e[1], None)]
        self.assertEqual(rs.read(e[0], entries, d)[0], 1)
        self.assertIsNone(rs.read(e[1], entries, d)[0])
        self.assertEqual(rs.read(e[2], entries, d)[0], 3)
        self.assertIsNone(rs.read(e[3], entries, d)[0])

    def test_coprime_depth_bezout_transpose_and_ce52(self) -> None:
        self.assertTrue(check_coprime_depth_identifiability([2, 3])["identifiable_for_groups"])
        self.assertFalse(check_coprime_depth_identifiability([3, 6])["identifiable_for_groups"])

        n = 6
        for shift in [1, 2, 3, 4, 5]:
            P2 = [[1.0 if r == (c + 2 * shift) % n else 0.0 for c in range(n)] for r in range(n)]
            P3 = [[1.0 if r == (c + 3 * shift) % n else 0.0 for c in range(n)] for r in range(n)]
            T_hat = bezout_transpose_factorize(P2, P3)
            for c in range(n):
                pred = max(range(n), key=lambda r: T_hat[r][c])
                self.assertEqual(pred, (c + shift) % n)

        ce52 = detect_semigroup_absorption_risk([1, 2, 2])
        self.assertFalse(ce52["is_bijective"])
        self.assertTrue(ce52["ce52_absorption_risk"])

    def test_layerwise_csb_gsnp_zero_drift_and_sublinear_growth(self) -> None:
        d = 8
        adapter = LayerwiseCSBGSNPAdapter(d_in=d, d_out=d, novelty_energy_threshold=0.08, max_atoms=8)
        B1 = [[1.0 if i == 0 and j == 0 else 0.0 for j in range(d)] for i in range(d)]
        B2 = [[1.0 if i == 1 and j == 1 else 0.0 for j in range(d)] for i in range(d)]

        def make_delta(a: float, b: float):
            return [[a * B1[i][j] + b * B2[i][j] for j in range(d)] for i in range(d)]

        adapter.consolidate_task_delta(0, make_delta(1.0, -0.5))
        x0 = [2.0, -1.0] + [0.0] * (d - 2)
        y0_init = adapter.forward_delta(x0, task_id=0)

        for tid in range(1, 16):
            adapter.consolidate_task_delta(tid, make_delta(0.2 * tid, 0.3 * tid))

        y0_final = adapter.forward_delta(x0, task_id=0)
        for a, b in zip(y0_init, y0_final):
            self.assertAlmostEqual(a, b, places=12)
        self.assertEqual(len(adapter.atoms), 2)
        self.assertLess(adapter.param_count(), 16 * d * d // 4)

    def test_gauntlet_v7_extension_pack(self) -> None:
        results = run_all_hx_v7()
        self.assertEqual(len(results), 3)
        for r in results:
            self.assertTrue(r["passed"], f"GAUNTLET V7 failed: {r}")

    def test_v7_proof_and_experiment_artifacts(self) -> None:
        proofs = json.loads((V7_DIR / "proof_gen_c_v7_theorems.json").read_text(encoding="utf-8"))
        self.assertTrue(proofs["all_verified"])
        self.assertEqual(proofs["count"], 3)

        e1 = json.loads((V7_DIR / "exp_v7_1_nonmonotonic_memory_pdtam.json").read_text(encoding="utf-8"))
        self.assertEqual(e1["pdtam_parallel_vs_sequential_max_abs_diff"], 0)
        self.assertEqual(e1["summary"]["y8b_content_softmax"]["erase_relevant"], 0)
        self.assertEqual(e1["summary"]["pdtam_ortho"]["overall"], 1)
        self.assertEqual(e1["summary"]["recency_sink_softmax"]["overall"], 1)
        self.assertGreaterEqual(e1["summary"]["pdtam_dense_learned"]["overall"], 0.99)

        e2 = json.loads((V7_DIR / "exp_v7_2_unsupervised_coprime_depth.json").read_text(encoding="utf-8"))
        self.assertEqual(e2["part_a_invertible_z6_zero_step_labels"]["bezout_transpose_cd_n08"]["L32"], 1)
        self.assertLess(e2["part_a_invertible_z6_zero_step_labels"]["noncoprime_terminal_L3_L6"]["L32"], 0.35)
        self.assertLess(e2["part_b_ce52_noninvertible_semigroup"]["ce52_coprime_L2_L3_L5_no_L1"]["L1"], 0.75)
        self.assertEqual(e2["part_b_ce52_noninvertible_semigroup"]["ce52_with_L1_anchor"]["L1"], 1)

        e3 = json.loads((V7_DIR / "exp_v7_3_layerwise_csb_gsnp_deep_continual.json").read_text(encoding="utf-8"))
        n09v6 = e3["summary"]["layerwise_csb_gsnp_n09v6"]
        self.assertEqual(n09v6["avgForget"], 0)
        self.assertEqual(n09v6["layer1Drift"], 0)
        self.assertGreater(n09v6["avg20"], e3["summary"]["equal_param_replay"]["avg20"] + 0.3)
        self.assertGreater(n09v6["avg20"], e3["summary"]["unfrozen_shared_lora"]["avg20"] + 0.1)


if __name__ == "__main__":
    unittest.main()
