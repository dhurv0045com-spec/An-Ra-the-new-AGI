"""Run existing Hexcore fixture gates; these are not model qualification runs."""
from __future__ import annotations
import importlib
import random
import sys
from pathlib import Path


def run(seed: int, smoke: bool, device: str) -> dict:
    random.seed(seed)
    from research.gen_c_v5_neural_bridge.gauntlet_hexcore_pack import run_all_hexcore_diagnostics
    from research.gen_c_v7_breakthroughs.gauntlet_hexcore_v7_pack import run_all_hx_v7
    from research.gen_c_v8_decision_voc.gauntlet_hexcore_v8_pack import run_hx14_policy_observability, run_hx15_crn_and_single_class_bce, run_hx16_factored_voc_and_bellman
    from research.gen_c_v9_nonmarkovian_semigroup.gauntlet_hexcore_v9_pack import run_all
    results = {"hx01_10": run_all_hexcore_diagnostics(), "hx11_13": run_all_hx_v7(),
               "hx14_16": [f() for f in (run_hx14_policy_observability, run_hx15_crn_and_single_class_bce, run_hx16_factored_voc_and_bellman)],
               "hx17_19": run_all()}
    # V10 modules use local absolute imports; restore path on exit and never call
    # main(), which writes to an unrelated hard-coded path.
    v10_path = str(Path(__file__).resolve().parents[1] / 'gen_c_v10_nextgen')
    sys.path.insert(0, v10_path)
    try:
        v = importlib.import_module('verify_gen_c_v10_all_gates')
        g1 = v.verify_g1_hexblock_v8(); g2 = v.verify_g2_latent_depth_extrapolation()
        g3 = v.verify_g3_fast_delta_kv_memory(); g4 = v.verify_g4_multilayer_sfpe()
        g5 = v.verify_g5_muon_v4_and_rlvr(); g6 = v.verify_g6_curator_v3()
        g7 = v.verify_g7_continual_learning()
        g89 = v.verify_g8_g9_grounded_voc_and_gauntlet(g1, g2, g3, g4, g5, g7)
        results['v10'] = dict(G1=g1, G2=g2, G3=g3, G4=g4, G5=g5, G6=g6, G7=g7,
                              G8=g89['g8_grounded_voc'], G9=g89['g9_gauntlet_v2_scorecard'])
    finally:
        sys.path.remove(v10_path)
    return {"seed": seed, "smoke": smoke, "device_requested": device, "results": results,
            "limits": ["Existing deterministic fixture suites, not independent replications or GPU training; V10 uses its own fixed seeds.",
                       "Device and smoke flags do not alter these CPU reference fixtures.",
                       "HX19 covers the replication ledger; passing fixtures is not GAUNTLET qualification of a model."]}
