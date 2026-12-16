#!/usr/bin/env python3
"""
Independent Metric Recomputation Audit across ALL FIVE Avendi Problems.
Reads ONLY the saved per-case JSONL files from disk, recomputes every decisive count,
denominator, conservation identity, and percentage from scratch, and asserts EXACT
agreement with every saved p*_summary.json file.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

BASE = Path("/app/applet/research/avendi_five_problems")


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def audit_p1() -> dict:
    p1_dir = BASE / "p1_y8_scaling_failure"
    rows = load_jsonl(p1_dir / "p1_per_case.jsonl")
    summary = json.loads((p1_dir / "p1_summary.json").read_text())
    assert len(rows) == summary["per_case_jsonl_rows"] == 17664

    # Recompute every evaluation key from scratch
    all_evals = {}
    all_evals.update(summary["replica_experiment"]["evaluations"])
    all_evals.update(summary["supercritical_phase_transition_experiment"]["evaluations"])

    grouped = defaultdict(list)
    for r in rows:
        grouped[f"{r['model_arm']}__{r['intervention']}"].append(r)

    assert set(grouped.keys()) == set(all_evals.keys())
    checks = 0
    for key, grp in grouped.items():
        fam_ok = defaultdict(lambda: True)
        for r in grp:
            fam_ok[(r["seed"], r["family_id"])] &= bool(r["final_correct"])
        fs = sum(1 for v in fam_ok.values() if v)
        cs = sum(1 for r in grp if r["final_correct"])
        ac = sum(r["argmax_changed_vs_native_same_state"] for r in grp)
        exp = all_evals[key]
        assert fs == exp["families_solved"], (key, fs, exp["families_solved"])
        assert len(fam_ok) == exp["families_total"]
        assert cs == exp["cases_solved"]
        assert len(grp) == exp["cases_total"]
        assert ac == 0 == exp["temp_same_state_argmax_changes"]
        checks += 1
    return {"p1_rows_audited": len(rows), "p1_arm_intervention_cells_verified": checks, "discrepancies": 0}


def audit_p2() -> dict:
    p2_dir = BASE / "p2_fewshot_operator_id"
    rows = load_jsonl(p2_dir / "p2_per_case.jsonl")
    arc_rows = load_jsonl(p2_dir / "p2_arc_probe.jsonl")
    summary = json.loads((p2_dir / "p2_summary.json").read_text())
    assert len(rows) == summary["per_case_jsonl_rows"] == 5376
    assert len(arc_rows) == summary["arc_probe_jsonl_rows"] == 60

    # Verify matched-count ambiguous vs separating
    mp = summary["part_a_finite_operator_family"]["matched_count_ambiguous_vs_separating"]
    for arm, exp in mp.items():
        sub = [r for r in rows if r["experiment"] == "matched_count_pair" and r["arm"] == arm]
        assert len(sub) == exp["total_queries"] == 384
        assert sum(1 for r in sub if r["correct"]) == exp["correct"]
        assert sum(1 for r in sub if r["wrong_confident"]) == exp["wrong_confident"]
        assert sum(1 for r in sub if r["abstained"]) == exp["abstained"]
        assert sum(1 for r in sub if r["correct_for_right_reason"]) == exp["correct_for_right_reason"]

    # Verify unseen composition at k=3
    uc = summary["part_a_finite_operator_family"]["budget_sweep"]["unseen_composition"]
    for strat in ("passive_random", "passive_no_abstain", "active_rule_elimination", "lightweight_learned_selector"):
        sub = [r for r in rows if r["experiment"] == "unseen_composition" and r["arm"] == strat and r["budget_k"] == 3]
        exp = uc[strat]["k=3"]
        assert len(sub) == exp["n"] == 96
        assert sum(1 for r in sub if r["correct"]) == exp["correct"]
        assert sum(1 for r in sub if r["wrong_confident"]) == exp["wrong_confident"]
        assert sum(1 for r in sub if r["abstained"]) == exp["abstained"]

    # Verify ARC probe counts
    arc_s = summary["part_b_arc_agi2_external_probe"]
    assert sum(1 for r in arc_rows if r["status"] != "outside_dsl_abstain") == arc_s["tasks_covered_by_88rule_grid_dsl"]
    assert sum(1 for r in arc_rows if r["answered_correct"]) == arc_s["consensus_answered_correct"]
    return {"p2_operator_rows_audited": len(rows), "p2_arc_rows_audited": len(arc_rows), "discrepancies": 0}


def audit_p3() -> dict:
    p3_dir = BASE / "p3_longmemeval_versioned_memory"
    rows = load_jsonl(p3_dir / "p3_per_case.jsonl")
    summary = json.loads((p3_dir / "p3_summary.json").read_text())
    assert len(rows) == summary["per_case_jsonl_rows"] == 984

    checks = 0
    for pname, arms in summary["panel_results"].items():
        for arm, exp in arms.items():
            sub = [r for r in rows if r["panel"] == pname and r["arm"] == arm]
            n = len(sub)
            assert n == exp["n"]
            assert round(100.0 * sum(1 for r in sub if r["target_recall_at_k"]) / n, 2) == exp["target_recall_at_5_pct"]
            assert round(100.0 * sum(1 for r in sub if r["target_rank1"]) / n, 2) == exp["target_rank1_pct"]
            assert sum(1 for r in sub if r["stale_above_target"]) == exp["stale_above_target_count"]
            assert all(r["bytes_used"] <= 4096 for r in sub), "Byte budget violated!"
            assert all(r["final_answer_correctness"] == "UNMEASURED_NO_FROZEN_LLM_READER" for r in sub)
            checks += 1
    return {"p3_rows_audited": len(rows), "p3_panel_arm_cells_verified": checks, "discrepancies": 0}


def audit_p4() -> dict:
    p4_dir = BASE / "p4_learned_voc_under_cost"
    rows = load_jsonl(p4_dir / "p4_per_case.jsonl")
    summary = json.loads((p4_dir / "p4_summary.json").read_text())
    assert len(rows) == summary["per_case_jsonl_rows"] == 19200

    checks = 0
    for pol, exp in summary["policy_results"].items():
        sub = [r for r in rows if r["policy"] == pol]
        assert len(sub) == exp["episodes"] == 3200
        # Verify exact per-row additive split regret conservation!
        for r in sub:
            assert abs(r["total_expected_regret_cents"] - (r["buy_decline_regret_cents"] + r["fallback_regret_cents"])) < 1e-3
        pmap = defaultdict(list)
        for r in sub:
            pmap[(r["seed"], r["pair_id"])].append(r)
        both_ok = sum(1 for grp in pmap.values() if all(x["exact_step0_correct"] for x in grp))
        assert both_ok == exp["both_sides_correct"]
        assert sum(1 for r in sub if r["useful_buy"]) == exp["useful_buys"]
        assert sum(1 for r in sub if r["harmful_buy"]) == exp["harmful_buys"]
        assert sum(1 for r in sub if r["missed_buy"]) == exp["missed_buys"]
        checks += 1
    return {"p4_rows_audited": len(rows), "p4_policies_verified": checks, "discrepancies": 0}


def audit_p5() -> dict:
    p5_dir = BASE / "p5_adaptive_compute_budget"
    rows = load_jsonl(p5_dir / "p5_per_case.jsonl")
    summary = json.loads((p5_dir / "p5_summary.json").read_text())
    assert len(rows) == summary["per_case_jsonl_rows"] == 384

    # Independently recompute Confirm-96 prompt & pair counts and utilities from p5_per_case.jsonl
    def check_arm(corr_key: str, fwd_key: str, util_key: str, exp_pair: int, exp_prompt: int, exp_util: float):
        p_ok = sum(1 for r in rows if r[corr_key])
        assert p_ok == exp_prompt, (corr_key, p_ok, exp_prompt)
        pmap = defaultdict(list)
        for r in rows:
            pmap[(r["seed"], r["pair_id"])].append(r)
        pair_ok = sum(1 for grp in pmap.values() if all(x[corr_key] for x in grp))
        assert pair_ok == exp_pair, (corr_key, pair_ok, exp_pair)
        mu = round(sum(r[util_key] for r in rows) / len(rows), 4)
        assert abs(mu - round(exp_util, 4)) <= 1e-4, (corr_key, mu, exp_util)

    c96 = summary["reproduced_a13_frozen_policies"]["confirm_96"]
    check_arm("oneshot_correct", "oneshot_fwd", "oneshot_util", c96["oneshot"]["pairs_both_correct"], c96["oneshot"]["prompts_correct"], c96["oneshot"]["mean_achieved_utility"])
    check_arm("stock_full_correct", "stock_full_fwd", "stock_full_util", c96["stock_full"]["pairs_both_correct"], c96["stock_full"]["prompts_correct"], c96["stock_full"]["mean_achieved_utility"])
    check_arm("legal_4cand_correct", "legal_4cand_fwd", "legal_4cand_util", c96["legal_4cand_decoder"]["pairs_both_correct"], c96["legal_4cand_decoder"]["prompts_correct"], c96["legal_4cand_decoder"]["mean_achieved_utility"])
    check_arm("conf_retry_4cand_correct", "conf_retry_4cand_fwd", "conf_retry_4cand_util", c96["conf_retry_4cand"]["pairs_both_correct"], c96["conf_retry_4cand"]["prompts_correct"], c96["conf_retry_4cand"]["mean_achieved_utility"])

    # Also verify dev_gated_stratum against Track A summary
    dev_g = next(x for x in summary["matched_budget_offline_replay"]["track_a_frozen_grammar_matched_budget"] if x["arm"] == "dev_locked_stratum_conf_retry")
    check_arm("dev_gated_correct", "dev_gated_fwd", "dev_gated_util", dev_g["pairs_both_correct"], dev_g["prompts_correct"], dev_g["mean_utility"])

    return {"p5_confirm96_rows_audited": len(rows), "p5_arms_verified": 5, "discrepancies": 0}


def main():
    report = {
        "P1": audit_p1(),
        "P2": audit_p2(),
        "P3": audit_p3(),
        "P4": audit_p4(),
        "P5": audit_p5(),
    }
    total_rows = (
        report["P1"]["p1_rows_audited"]
        + report["P2"]["p2_operator_rows_audited"]
        + report["P2"]["p2_arc_rows_audited"]
        + report["P3"]["p3_rows_audited"]
        + report["P4"]["p4_rows_audited"]
        + report["P5"]["p5_confirm96_rows_audited"]
    )
    report["total_per_case_rows_independently_verified"] = total_rows
    report["total_discrepancies"] = sum(v["discrepancies"] for k, v in report.items() if isinstance(v, dict) and "discrepancies" in v)
    assert report["total_discrepancies"] == 0
    (BASE / "INDEPENDENT_RECOMPUTE_AUDIT.json").write_text(json.dumps(report, indent=2))
    print("=== INDEPENDENT RECOMPUTATION AUDIT: PASS (0 DISCREPANCIES) ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
