"""Structured Cross-Branch Evidence Registry, Shortcut Audit & Challenger Manifest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

BASELINE_SNAPSHOTS: dict[str, dict[str, str]] = {
    "anra-hexcore": {
        "commit": "18c8e276bf1b447ce64ecc7d46168ce1fbf38a03",
        "role": "Frozen Xavier 16 baseline (preserved untouched)",
    },
    "origin/BALAH": {
        "commit": "7a9c41d6a3ca57a1d8af393c11f0e1db1561464d",
        "role": "DIA-01..DIA-34, Janus Unified/B, Meridian/United (20,061,979 params)",
    },
    "origin/Elendril": {
        "commit": "4bfa8346",
        "role": "V10 Briareus V4 (54/54 Kaggle 2xT4 fits, T1 100%, T4 98.57%)",
    },
    "origin/hitchhiker": {
        "commit": "55d8a9cd",
        "role": "Y8B cosine+log-domain fix, Y10 step supervision, Y11 1-hop vs composition gap",
    },
    "origin/palantiri": {
        "commit": "59f8221d",
        "role": "PLANTHIR_LEVEL = 10 (byte-identical on anra-hexcore)",
    },
    "origin/gauntlet": {
        "commit": "acfbc265",
        "role": "IVIL v3.0.0 36 probes (note: gauntlet/v3/ on HEAD is ca1ceb43 vs fedaea5f/b5f8426a — flagged read-only)",
    },
}

SHORTCUT_AUDIT_LOCATIONS: list[dict[str, Any]] = [
    {"file": "research/green/xavier16/experiments_e01_e32.py", "lines": "96-97,101-102,104-105,181,272-273", "kind": "cyclic_arc_4choice", "impact": "Dummy ignores prompt and scores 900/900 on A/B/C"},
    {"file": "research/green/agi_frontier_suite.py", "lines": "117,127,162,168,172,203,209", "kind": "cyclic_arc_plus_1_to_4", "impact": "Cyclic distractors uniquely expose answer"},
    {"file": "research/green/agi_frontier_suite.py", "lines": "189-190,214,363-367,385-387", "kind": "fixed_prefix_unshuffled", "impact": "Answer at index 0 or outside fixed prefix"},
    {"file": "research/green/agi_frontier_suite.py", "lines": "406-407,422-429,445-447,456,468,471,490-495,513-514", "kind": "inherits_cyclic_unshuffled", "impact": "Affects L_EXTRAP, ICL_NEG, MECH_CAUSAL, TTC_SCALING, TTT_ADAPT"},
    {"file": "research/green/ivil_5model_20m.py", "lines": "937,949,965-966,981,984,1513,1520", "kind": "cyclic_and_fixed_prefix", "impact": "Legacy evaluation shortcut"},
    {"file": "research/green/xavier_trilogy_20m_campaign.py", "lines": "466-467", "kind": "inherits_agi_frontier_suite", "impact": "Legacy Trilogy pilot CF_4V=100% subject to caveat"},
    {"file": "research/green/xavier15_eval.py", "lines": "99,104,122,126", "kind": "offset_distractor", "impact": "3-way distractor uses +1/+2 offsets"},
]

MECHANISM_REGISTRY: list[dict[str, Any]] = [
    {"id": "M01_causal_conv", "source": "Elendril V10/X14/X15", "evidence": "disable_local=-64.06pp on T1", "status": "INCLUDED", "ablation": None},
    {"id": "M02_rope_sdpa_qknorm", "source": "Elendril V10/X15", "evidence": "-406MB VRAM at K=4, fused causal", "status": "INCLUDED", "ablation": None},
    {"id": "M03_relational_bilinear_gate", "source": "Elendril V10 v10_r2_rel_post", "evidence": "disable_relational=-20.31pp, 100% T1 overwrite", "status": "INCLUDED", "ablation": "C04_NoRelGate"},
    {"id": "M04_gnp_float64_projection", "source": "X12/X14/X15", "evidence": "0.00% Stage-A drop, <1e-13 drift", "status": "INCLUDED", "ablation": None},
    {"id": "M05_trust_reset_deltakv", "source": "X14/X15/BALAH DIA-15,24,30", "evidence": "105x parallel delta_read + surprise reset", "status": "INCLUDED", "ablation": "C02_NoTrustReset"},
    {"id": "M06_recurrent_belief_state", "source": "BALAH DIA-13..18/Janus B", "evidence": "Updates from observations/actions/feedback", "status": "INCLUDED", "ablation": "zero_memory_env"},
    {"id": "M07_moe_top2_dia11_floor", "source": "X10/X16/BALAH DIA-11", "evidence": "Preserves rare skills (14x vs 49x rank drop)", "status": "INCLUDED", "ablation": None},
    {"id": "M08_verifier_causal_halt", "source": "Hexcore NB2/X14/X15", "evidence": "NB2 100% stop acc vs 33.3% adversarial conf", "status": "INCLUDED", "ablation": "C03_FixedDepth"},
    {"id": "M09_cosine_uncoupled_lm_head", "source": "Hitchhiker Y8B", "evidence": "Cured width collapse 10->384/384", "status": "INCLUDED", "ablation": None},
    {"id": "M10_dia_f4_voi_head", "source": "BALAH DIA-01 F4", "evidence": "288/288 paired flips, regret 0.0", "status": "INCLUDED", "ablation": None},
    {"id": "M11_action_world_model", "source": "X16/BALAH DIA-19D", "evidence": "Action-conditioned surprise & repair", "status": "INCLUDED", "ablation": None},
    {"id": "M12_fixed_iso_reg", "source": "X15 vs X15-NoIso", "evidence": "NoIso beat X15 on B (60.7 vs 55.4%) & C (44.6 vs 41.1%)", "status": "EXCLUDED", "ablation": "legacy_ref"},
    {"id": "M13_structured_task_parsers", "source": "X13 Hybrid / X14.1", "evidence": "14/14 used parser; raw dropped to 38/160", "status": "EXCLUDED_NEURAL_TRACK", "ablation": "separate_ref"},
    {"id": "M14_dia28_template_period", "source": "BALAH DIA-28", "evidence": "Failed twice on long runs (+0.006pp, -0.009pp)", "status": "EXCLUDED_NEGATIVE", "ablation": None},
    {"id": "M15_dia18_robust_buyers", "source": "BALAH DIA-18", "evidence": "All 3 breached 2pp late-change guard vs DIA-17", "status": "EXCLUDED_NEGATIVE", "ablation": None},
    {"id": "M16_nondiluted_router_cdce", "source": "Hexcore NB3/NB4", "evidence": "alpha->0 collapse, -2.08pp confirm", "status": "EXCLUDED_NEGATIVE", "ablation": None},
    {"id": "M17_dia34b_committee_refresh", "source": "BALAH DIA-34B proposal", "evidence": "PROPOSED_UNVERIFIED — tested vs matched search", "status": "EXPERIMENTAL", "ablation": "matched_search_control"},
]

CHALLENGER_REGISTRY: list[dict[str, Any]] = [
    {"arm_id": "C01_Cornerstone", "family": "Xavier16Cornerstone", "track": "neural_raw_byte", "target_params": "21.8M", "source": "anra-hexcore corner", "extra_tools": "none"},
    {"arm_id": "B01_Xavier16_Orig", "family": "Xavier16", "track": "neural_raw_byte", "target_params": "21.66M", "source": "18c8e276", "extra_tools": "none"},
    {"arm_id": "B02_Xavier15_NoIso", "family": "Xavier15Torch", "track": "neural_raw_byte", "target_params": "20.07M", "source": "anra-hexcore", "extra_tools": "none"},
    {"arm_id": "B03_Xavier14", "family": "Xavier14", "track": "neural_raw_byte", "target_params": "20.00M", "source": "anra-hexcore", "extra_tools": "none"},
    {"arm_id": "B04_DenseControl", "family": "Xavier15DenseControl", "track": "neural_raw_byte", "target_params": "20.16M", "source": "anra-hexcore", "extra_tools": "none"},
    {"arm_id": "C02_NoTrustReset", "family": "Xavier16Cornerstone", "track": "neural_ablation", "target_params": "21.8M", "source": "cornerstone", "extra_tools": "none"},
    {"arm_id": "C03_FixedDepth", "family": "Xavier16Cornerstone", "track": "neural_ablation", "target_params": "21.8M", "source": "cornerstone", "extra_tools": "none"},
    {"arm_id": "C04_NoRelGate", "family": "Xavier16Cornerstone", "track": "neural_ablation", "target_params": "21.8M", "source": "cornerstone", "extra_tools": "none"},
    {"arm_id": "REF_BALAH_DIA33B_34_34B", "family": "SymbolicBooleanSearch", "track": "symbolic_reference", "target_params": "0", "source": "7a9c41d6", "extra_tools": "exact_truth_table_search"},
    {"arm_id": "REF_BALAH_Janus_B", "family": "UnifiedConditioned", "track": "hybrid_reference", "target_params": "1731", "source": "7a9c41d6", "extra_tools": "exact_bijection_conditioner"},
    {"arm_id": "REF_X141_Historical", "family": "Xavier14.1", "track": "historical_assisted_readonly", "target_params": "21.05M", "source": "XAVIER14_NEURAL.json", "extra_tools": "structured_parser"},
]


def export_evidence_registry(out_path: str | Path) -> dict[str, Any]:
    payload = {
        "schema": "xavier16-cornerstone-evidence-registry-v2",
        "baseline_snapshots": BASELINE_SNAPSHOTS,
        "shortcut_audit_locations": SHORTCUT_AUDIT_LOCATIONS,
        "mechanism_registry": MECHANISM_REGISTRY,
        "challenger_registry": CHALLENGER_REGISTRY,
    }
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
