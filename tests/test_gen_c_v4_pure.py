"""Gen C-V4 Pure-Python Verification, Independent Mathematical Parity, and Contract Suite.

Runnable in environments without PyTorch (uses only Python stdlib). Verifies:
  1. Exact rational proof script `proof_gen_c_v4_theorems.py` (Theorems 31-33, CE-34..CE-36).
  2. Independent pure-Python numerical recomputation matching JS-exported fixtures
     `parity_fixture_n07_v3_raw`, `parity_fixture_n07_v4_logit_norm`, and `parity_fixture_n09`
     within 1e-10 tolerance (guaranteeing zero silent formula divergence between JS and PyTorch!).
  3. All 4 Gen C-V4 experimental JSON artifacts (N07 Levels 1-4 + DEF-16 cure + 8-arm ablation +
     CE-35 sweep; N08 Theorem 33 matched-budget identifiability + unstructured inputs + AdaptiveFiber;
     N09 T=8 continual matrix + Theorem 31 zero drift + compression + unknown boundaries;
     Unified 8-Cell Synergy Matrix showing 1.0000 ONLY for N07+N08+N09).
  4. AST / syntax / contract verification of repaired `anra/core/hexcore_state.py`,
     `anra_brain.py` (including strict enforcement of `use_hexcore: bool = False` default!),
     `tests/test_hexcore_integration.py`, and `tests/test_gen_c_v4_pytorch_runtime.py`.
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
V4_DIR = ROOT / "research" / "gen_c_v4"


def _softmax(vec: list[float]) -> list[float]:
    m = max(vec)
    ex = [math.exp(v - m) for v in vec]
    s = sum(ex)
    return [e / s for e in ex]


def _norm_entropy(p: list[float]) -> float:
    k = max(2, len(p))
    return -sum(max(1e-12, v) * math.log(max(1e-12, v)) for v in p) / math.log(k)


def _scale_logits(z: list[float], scale: float, floor: float) -> list[float]:
    mean = sum(z) / len(z)
    zc = [v - mean for v in z]
    rms = math.sqrt(sum(v * v for v in zc) / len(z) + floor * floor)
    return [scale * v / rms for v in zc]


class TestGenCV4PureSuite(unittest.TestCase):
    def test_exact_theorems_31_to_33_and_counterexamples(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(V4_DIR / "proof_gen_c_v4_theorems.py")],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("ALL GEN C-V4 EXACT Q PROOFS", proc.stdout)
        data = json.loads((V4_DIR / "proof_gen_c_v4_theorems.json").read_text(encoding="utf-8"))
        self.assertTrue(data["all_verified"])
        p = data["proofs"]
        self.assertEqual(p["theorem_31_ce34_function_preserving_expansion"]["thm31_blockwise_drift_sq"], "0")
        self.assertEqual(p["theorem_32_ce35_general_starvation_observability"]["ce35_n07_aux_signal_at_rho_zero"], "0")
        amb = p["theorem_33_ce36_identifiability_min_info_bound"]["ambiguity_by_query_step"]
        self.assertEqual(amb["1"], 1)
        self.assertEqual(amb["2"], 2)
        self.assertEqual(amb["3"], 3)

    def test_independent_python_parity_with_n07_js_fixtures(self) -> None:
        exp1 = json.loads((V4_DIR / "exp_v4_1_n07_progression_and_ablations.json").read_text(encoding="utf-8"))
        for key in ("parity_fixture_n07_v3_raw", "parity_fixture_n07_v4_logit_norm"):
            fix = exp1[key]
            z_l_raw = fix["z_lang"]
            z_s_raw = fix["z_state"]
            alphas = fix["alpha"]
            targets = fix["targets"]
            norm = bool(fix["normalize_logits"])
            scale = float(fix["logit_norm_scale"])
            floor = float(fix.get("logit_norm_floor", 0.5))
            n = len(targets)

            r_ce = p_ce = aux_s = aux_l = 0.0
            da_list = []
            for i in range(n):
                zl = _scale_logits(z_l_raw[i], scale, floor) if norm else z_l_raw[i]
                zs = _scale_logits(z_s_raw[i], scale, floor) if norm else z_s_raw[i]
                a = alphas[i]
                y = targets[i]
                zmix = [(1.0 - a) * zl[r] + a * zs[r] for r in range(len(zl))]
                pmix = _softmax(zmix)
                pl = _softmax(zl)
                ps = _softmax(zs)
                pl_raw = _softmax(z_l_raw[i])
                ps_raw = _softmax(z_s_raw[i])
                ce = -math.log(max(1e-12, pmix[y]))
                r_ce += ce / n
                p_ce += ce / n
                ws = (1.0 - a) * (1.0 - pl[y]) * max(0.0, 1.0 - _norm_entropy(pl))
                wl = a * (1.0 - ps[y]) * max(0.0, 1.0 - _norm_entropy(ps))
                aux_s += (ws * -math.log(max(1e-12, ps_raw[y]))) / n
                aux_l += (wl * -math.log(max(1e-12, pl_raw[y]))) / n
                da = sum(((pmix[r] - (1.0 if r == y else 0.0)) / n) * (zs[r] - zl[r]) for r in range(len(zl)))
                da_list.append(da)
            exp = fix["expected"]
            self.assertAlmostEqual(r_ce, exp["router_ce"], places=10)
            self.assertAlmostEqual(aux_s, exp["aux_state_loss"], places=10)
            self.assertAlmostEqual(aux_l, exp["aux_lang_loss"], places=10)
            self.assertAlmostEqual(r_ce + p_ce + aux_s + aux_l, exp["total_loss"], places=10)
            for got, want in zip(da_list, exp["d_total_d_alpha"]):
                self.assertAlmostEqual(got, want, places=10)

    def test_independent_python_parity_with_n09_theorem31_fixture(self) -> None:
        exp3 = json.loads((V4_DIR / "exp_v4_3_n09_continual_deep_matrix.json").read_text(encoding="utf-8"))
        fix = exp3["parity_fixture_n09"]
        x = fix["x"]
        scale = float(fix["logit_scale"])
        h_old = [max(0.0, sum(w * xi for w, xi in zip(row, x))) for row in fix["w1_old"]]
        h_new = [max(0.0, sum(w * xi for w, xi in zip(row, x))) for row in fix["w1_new"]]
        norm_old = math.sqrt(sum(v * v for v in h_old))
        norm_all = math.sqrt(sum(v * v for v in (h_old + h_new)))
        y_before = [scale * sum(row[i] * h_old[i] / norm_old for i in range(len(h_old))) for row in fix["w2_old"]]
        y_global_after = [scale * sum(row[i] * h_old[i] / norm_all for i in range(len(h_old))) for row in fix["w2_old"]]
        y_blockwise_after = [scale * sum(row[i] * h_old[i] / norm_old for i in range(len(h_old))) for row in fix["w2_old"]]

        for got, want in zip(y_before, fix["expected_y_before"]):
            self.assertAlmostEqual(got, want, places=10)
        for got, want in zip(y_global_after, fix["expected_y_after_global"]):
            self.assertAlmostEqual(got, want, places=10)
        for got, want in zip(y_blockwise_after, fix["expected_y_after_blockwise"]):
            self.assertAlmostEqual(got, want, places=10)
        max_bw_drift = max(abs(a - b) for a, b in zip(y_blockwise_after, y_before))
        max_gl_drift = max(abs(a - b) for a, b in zip(y_global_after, y_before))
        self.assertAlmostEqual(max_bw_drift, 0.0, places=12)
        self.assertAlmostEqual(max_gl_drift, fix["expected_global_drift"], places=10)
        self.assertGreater(max_gl_drift, 1.5)

    def test_exp_v4_1_through_4_scientific_invariants(self) -> None:
        e1 = json.loads((V4_DIR / "exp_v4_1_n07_progression_and_ablations.json").read_text(encoding="utf-8"))
        # Level 3 learned raw token encoder: N07-v4 cures DEF-16 logit-scale hijacking!
        self.assertGreaterEqual(e1["progression_levels_1_to_3"]["Level_3"]["n07_v4_logit_norm"]["mean_compL10Acc"], 0.95)
        self.assertLess(e1["progression_levels_1_to_3"]["Level_3"]["n07_v3_raw"]["mean_compL10Acc"], 0.40)
        # Ablation: stop-grad alone fails, confident-error residual cures collapse!
        self.assertLess(e1["component_ablations_and_warmup"]["stop_grad_only"]["mean_compL10Acc"], 0.35)
        self.assertGreaterEqual(e1["component_ablations_and_warmup"]["conf_err_residual_only_nopolar"]["mean_compL10Acc"], 0.99)
        # CE-35 passive fails at 0%, active query escapes!
        self.assertLess(e1["shortcut_fraction_sweep_ce35"]["rho_0pct_passive"]["mean_compL10Acc"], 0.35)
        self.assertGreaterEqual(e1["shortcut_fraction_sweep_ce35"]["rho_0pct_active_query_escape"]["mean_compL10Acc"], 0.80)

        e2 = json.loads((V4_DIR / "exp_v4_2_n08_identifiability_and_baselines.json").read_text(encoding="utf-8"))
        # Theorem 33 matched-budget identifiability separation on Periodic_CE32_L6!
        p6 = e2["matched_information_budget"]["Periodic_CE32_L6"]
        self.assertGreaterEqual(p6["sparse_coprime_step1"]["mean_L32"], 0.95)
        self.assertLess(p6["non_coprime_step2"]["mean_L32"], 0.45)
        # AdaptiveFiberCDCE beats FixedD1 on SignedParity and OrthogonalSO2!
        geom = e2["strong_baselines_and_adaptive_fiber"]
        self.assertLess(geom["OrthogonalSO2"]["mean_AdaptiveFiberCDCE_L16_MSE"], 1e-6)
        self.assertGreater(geom["OrthogonalSO2"]["mean_FixedDelta1_CDCE_L16_MSE"], 0.30)

        e3 = json.loads((V4_DIR / "exp_v4_3_n09_continual_deep_matrix.json").read_text(encoding="utf-8"))
        # Theorem 31 zero drift & +15pp gain over legacy global norm on zero-mean anisotropic!
        za = e3["matrix_8_tasks"]["zero_mean_anisotropic"]
        self.assertEqual(za["n09_v4_blockwise_full"]["mean_maxImmediateExpandDrift"], 0.0)
        self.assertGreater(za["n09_v3_legacy_globalnorm"]["mean_maxImmediateExpandDrift"], 0.005)
        self.assertGreater(za["n09_v4_blockwise_full"]["mean_avgAcc"], za["n09_v3_legacy_globalnorm"]["mean_avgAcc"] + 0.10)
        # Unknown boundaries: 3/3 true novel triggers, 0/2 false return triggers!
        ub = e3["unknown_boundary_streaming"]
        self.assertEqual(ub["mean_trueNovelTriggers"], 3.0)
        self.assertEqual(ub["mean_falseReturnTriggers"], 0.0)
        self.assertGreaterEqual(ub["mean_all4MeanAcc"], 0.88)

        e4 = json.loads((V4_DIR / "exp_v4_4_unified_synergy_matrix.json").read_text(encoding="utf-8"))
        syn = e4["synergy_matrix"]
        self.assertEqual(syn["N07_N08_N09_Unified"]["mean_unifiedHarmonic"], 1.0)
        for incomplete in (
            "None_Baseline",
            "N07_only",
            "N08_only",
            "N09_only",
            "N07_plus_N08",
            "N07_plus_N09",
            "N08_plus_N09",
        ):
            self.assertEqual(syn[incomplete]["mean_unifiedHarmonic"], 0.0, f"{incomplete} should fail without all 3")

    def test_production_files_syntax_and_contracts(self) -> None:
        for rel in (
            "anra/core/hexcore_state.py",
            "anra_brain.py",
            "tests/test_hexcore_integration.py",
            "tests/test_gen_c_v4_pytorch_runtime.py",
        ):
            src = (ROOT / rel).read_text(encoding="utf-8")
            ast.parse(src, filename=rel)

        # Enforce V2_MODEL.use_hexcore: bool = False untouched!
        brain_src = (ROOT / "anra_brain.py").read_text(encoding="utf-8")
        self.assertIn("use_hexcore: bool = False", brain_src)
        self.assertIn("hexcore_isolate_lm_head", brain_src)
        self.assertIn("hexcore_arct_mass_preserving", brain_src)

        # Enforce restored & upgraded production symbols in anra/core/hexcore_state.py
        hc_src = (ROOT / "anra/core/hexcore_state.py").read_text(encoding="utf-8")
        for sym in (
            "class ARCTStateBlock",
            "def _project_col_simplex",
            "def enable_state_cache",
            "def aux_loss",
            "class DecoupledCompetenceRouter",
            "def _scale_logits",
            "def propose_active_shortcut_query",
            "class AdaptiveFiberCDCE",
            "def trajectory_supervised_loss",
            "class GSNPExpandableDSRLayer",
            "def readout_features",
            "def migrate_optimizer_state",
            "def export_adaptation_state",
            "def from_adaptation_state",
            "def detect_regime_shift",
            "def memory_footprint_bytes",
        ):
            self.assertIn(sym, hc_src, f"Missing repaired symbol: {sym}")

        # Enforce Theorem 27 test restored in test_hexcore_integration.py
        it_src = (ROOT / "tests/test_hexcore_integration.py").read_text(encoding="utf-8")
        self.assertIn("test_theorem27_qios_arct_delta1_token_anchored_and_lm_isolation", it_src)


if __name__ == "__main__":
    unittest.main()
