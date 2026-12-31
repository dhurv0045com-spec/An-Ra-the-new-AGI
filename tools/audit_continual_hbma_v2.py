"""Cold audit, 9-world replay verification, paired bootstraps & curated DIA77.json writer."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np

from anra_v5.palantiri import GauntletBridge
from experiments.nova.continual_hbma import calibrated_meta_bma
from experiments.nova.continual_hbma_v2 import (
    V2_ABSTAIN_THRESH,
    V2_CP_P_SWITCH,
    V2_CP_SPLITS,
    V2_GATE_THRESH,
    V2_NULL_PRIOR,
    V2_ROLLBACK_MAX_W_NULL,
    V2_ROLLBACK_TAU,
    V2_SKILL_MAX_W_NULL,
    V2_SKILL_TAU,
    BayesianSkillBankV2,
)
from tools.study_continual_hbma import SKILL_FAMILIES
from tools.study_hbma import _draw_disjoint_rows, build_world
from tools.study_hbma_v2 import ALL_74B
from tools.study_meta_hbma import DRIFT_FAMILIES

DEST_DEFAULT = Path(__file__).resolve().parents[1] / "Experiment Result" / "BALAH" / "DIA77.json"


def _bootstrap_ci(diffs: np.ndarray, *, n_boot: int = 5000, seed: int = 77077) -> list[float]:
    arr = np.asarray(diffs, dtype=np.float64)
    if len(arr) == 0:
        return [0.0, 0.0, 0.0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    lo, hi = np.quantile(arr[idx].mean(axis=1), [0.025, 0.975])
    return [round(float(arr.mean()), 5), round(float(lo), 5), round(float(hi), 5)]


def _read_gz(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _agg(items: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(items))
    out: dict[str, Any] = {
        "acc": round(100.0 * sum(d["correct"] / d["n_q"] for d in items) / n, 4),
        "perfect": round(100.0 * sum(d["exact"] for d in items) / n, 4),
        "brier": round(sum(d["squared"] / d["n_q"] for d in items) / n, 5),
        "mean_w_null": round(sum(d["w_null"] for d in items) / n, 4),
        "abstain_pct": round(100.0 * sum(int(d["abstain"]) for d in items) / n, 2),
        "abstain_at_50_pct": round(100.0 * sum(int(d.get("abstain_at_50", d["w_null"] > 0.50)) for d in items) / n, 2),
        "eps_hat": round(sum(d["eps_hat"] for d in items) / n, 5),
    }
    for key, out_key in (
        ("explore_steps", "mean_explore_steps"),
        ("eig_steps", "mean_eig_steps"),
    ):
        vals = [d[key] for d in items if key in d]
        if vals:
            out[out_key] = round(sum(vals) / len(vals), 2)
    for key, out_key in (
        ("switched", "flag_rate_pct"),
        ("recalled", "recall_rate_pct"),
        ("correct_slot", "correct_slot_pct"),
        ("late_recalled", "late_recall_pct"),
        ("rolled_back", "rollback_pct"),
    ):
        vals = [int(d[key]) for d in items if key in d]
        if vals:
            out[out_key] = round(100.0 * sum(vals) / len(vals), 2)
    da = [d["detect_at"] for d in items if d.get("detect_at", 0) > 0]
    if da:
        out["mean_detect_at"] = round(sum(da) / len(da), 1)
    return out


def _cold_replay(
    r_a: list[dict[str, Any]],
    r_b: list[dict[str, Any]],
    r_c: list[dict[str, Any]],
) -> dict[str, Any]:
    max_diff = 0.0
    for r in (r_a[0], r_a[32], r_a[72]):
        x, y, q64, t64, _ = build_world(int(r["sid"]), r["kind"], 0.15, 96)
        res = calibrated_meta_bma(x, y, q64, use_retrieval=True)
        corr = int(((res["p"] >= 0.5).astype(np.intp) == t64).sum())
        sq = float(((res["p"] - t64) ** 2).sum())
        rec = r["arms"]["passive96_meta"]
        max_diff = max(max_diff, abs(corr - rec["correct"]), abs(sq - rec["squared"]), abs(res["w_null"] - rec["w_null"]))

    b_st = [r for r in r_b if r["condition"] == "stable"]
    for r in (b_st[0], b_st[16], b_st[32]):
        sid = int(r["sid"])
        x96, y_b, q64, t64, co_b = build_world(sid, r["kind_b"], 0.15, 96)
        rng_e = np.random.default_rng(sid * 37 + 9)
        excl = {tuple(row.tolist()) for row in x96} | {tuple(row.tolist()) for row in q64}
        x_ex = _draw_disjoint_rows(rng_e, 32, excl)
        y_ex = np.array([int(co_b(row) ^ int(rng_e.random() < 0.15)) for row in x_ex], dtype=np.intp)
        res = calibrated_meta_bma(np.vstack([x96, x_ex]), np.concatenate([y_b, y_ex]), q64, use_retrieval=False)
        corr = int(((res["p"] >= 0.5).astype(np.intp) == t64).sum())
        sq = float(((res["p"] - t64) ** 2).sum())
        rec = r["arms"]["full_passive"]
        max_diff = max(max_diff, abs(corr - rec["correct"]), abs(sq - rec["squared"]), abs(res["w_null"] - rec["w_null"]))

    c_ret = [r for r in r_c if r["condition"] == "returning"]
    for r in (c_ret[0], c_ret[16], c_ret[32]):
        sid = int(r["sid"])
        xA, yA, qA, tA, _ = build_world(sid, r["fam_a"], 0.15, 96)
        xB, yB, _, _, _ = build_world(sid + 100000, r["fam_b"], 0.15, 64)
        bank = BayesianSkillBankV2(
            max_slots=4,
            tau_recall=V2_SKILL_TAU,
            max_w_null_pool=V2_SKILL_MAX_W_NULL,
            rollback_tau=V2_ROLLBACK_TAU,
            rollback_max_w_null=V2_ROLLBACK_MAX_W_NULL,
            null_prior=V2_NULL_PRIOR,
            abstain_thresh=V2_ABSTAIN_THRESH,
            gate_thresh=V2_GATE_THRESH,
            use_retrieval=False,
        )
        bank.archive(xA[:64], yA[:64], label="A", max_rows=64)
        bank.archive(xB[:64], yB[:64], label="B", max_rows=64)
        qres = bank.query_recall(xA[64:96], yA[64:96], qA, naive_pool=False)
        p = qres["pred"]["p"]
        corr = int(((p >= 0.5).astype(np.intp) == tA).sum())
        sq = float(((p - tA) ** 2).sum())
        rec = r["arms"]["skillbank_v2_passive32"]
        assert bool(qres["recalled"]) == bool(rec["recalled"]), f"Replay recall mismatch sid={sid}"
        max_diff = max(max_diff, abs(corr - rec["correct"]), abs(sq - rec["squared"]), abs(qres["pred"]["w_null"] - rec["w_null"]))

    assert max_diff < 1e-4, f"Cold replay mismatch: {max_diff}"
    return {"worlds_replayed": 9, "max_score_diff": round(max_diff, 8), "passed": True}


def audit(raw_dir: Path, dest: Path) -> dict[str, Any]:
    r_a = _read_gz(raw_dir / "dia77a" / "rows.jsonl.gz")
    r_b = _read_gz(raw_dir / "dia77b" / "rows.jsonl.gz")
    r_c = _read_gz(raw_dir / "dia77c" / "rows.jsonl.gz")

    replay = _cold_replay(r_a, r_b, r_c)

    # DIA-77A
    arms_a = ("passive96_meta", "active96_ungated_v2", "active96_meta", "bernoulli96_meta", "shuffled96_meta")
    hi_a = [r for r in r_a if r["is_higher"]]
    gd_a = [r for r in r_a if not r["is_higher"]]
    a_sum = {
        "all": {a: _agg([r["arms"][a] for r in r_a]) for a in arms_a},
        "higher_order": {a: _agg([r["arms"][a] for r in hi_a]) for a in arms_a},
        "guards": {a: _agg([r["arms"][a] for r in gd_a]) for a in arms_a},
        "by_family": {
            fk: {a: _agg([r["arms"][a] for r in r_a if r["kind"] == fk]) for a in arms_a[:3]}
            for fk in ALL_74B
        },
        "paired": {
            "all_meta_minus_passive_pp": _bootstrap_ci(
                np.array([100.0 * (r["arms"]["active96_meta"]["correct"] - r["arms"]["passive96_meta"]["correct"]) / 64.0 for r in r_a])
            ),
            "all_meta_minus_ungated_pp": _bootstrap_ci(
                np.array([100.0 * (r["arms"]["active96_meta"]["correct"] - r["arms"]["active96_ungated_v2"]["correct"]) / 64.0 for r in r_a])
            ),
            "higher_meta_minus_passive_pp": _bootstrap_ci(
                np.array([100.0 * (r["arms"]["active96_meta"]["correct"] - r["arms"]["passive96_meta"]["correct"]) / 64.0 for r in hi_a])
            ),
        },
    }

    # DIA-77B
    arms_b = ("full_passive", "recent48_passive", "meta_cp_passive", "meta_cp_oneshot_active", "meta_cp_online_v2")
    b_st = [r for r in r_b if r["condition"] == "stable"]
    b_sw = [r for r in r_b if r["condition"] == "switched"]
    b_sum = {
        "stable": {a: _agg([r["arms"][a] for r in b_st]) for a in arms_b},
        "switched": {a: _agg([r["arms"][a] for r in b_sw]) for a in arms_b},
        "by_family_switched": {
            fk: {a: _agg([r["arms"][a] for r in b_sw if r["kind_b"] == fk]) for a in arms_b}
            for fk in DRIFT_FAMILIES
        },
        "paired": {
            "switched_online_minus_full_pp": _bootstrap_ci(
                np.array([100.0 * (r["arms"]["meta_cp_online_v2"]["correct"] - r["arms"]["full_passive"]["correct"]) / 64.0 for r in b_sw])
            ),
            "switched_online_minus_cp_passive_pp": _bootstrap_ci(
                np.array([100.0 * (r["arms"]["meta_cp_online_v2"]["correct"] - r["arms"]["meta_cp_passive"]["correct"]) / 64.0 for r in b_sw])
            ),
            "switched_online_minus_oneshot_pp": _bootstrap_ci(
                np.array([100.0 * (r["arms"]["meta_cp_online_v2"]["correct"] - r["arms"]["meta_cp_oneshot_active"]["correct"]) / 64.0 for r in b_sw])
            ),
            "stable_online_minus_full_pp": _bootstrap_ci(
                np.array([100.0 * (r["arms"]["meta_cp_online_v2"]["correct"] - r["arms"]["full_passive"]["correct"]) / 64.0 for r in b_st])
            ),
        },
    }

    # DIA-77C
    arms_c = (
        "fresh_passive32",
        "naive_bank_passive32",
        "skillbank_v2_passive32",
        "fresh_active64",
        "naive_bank_active64",
        "skillbank_v2_active64",
    )
    c_ret = [r for r in r_c if r["condition"] == "returning"]
    c_nov = [r for r in r_c if r["condition"] == "novel"]
    c_sum = {
        "returning": {a: _agg([r["arms"][a] for r in c_ret]) for a in arms_c},
        "novel": {a: _agg([r["arms"][a] for r in c_nov]) for a in arms_c},
        "by_family_returning": {
            fk: {a: _agg([r["arms"][a] for r in c_ret if r["fam_cur"] == fk]) for a in arms_c}
            for fk in SKILL_FAMILIES
        },
        "paired": {
            "returning_bank64_minus_fresh64_pp": _bootstrap_ci(
                np.array([100.0 * (r["arms"]["skillbank_v2_active64"]["correct"] - r["arms"]["fresh_active64"]["correct"]) / 64.0 for r in c_ret])
            ),
            "returning_bank32_minus_fresh32_pp": _bootstrap_ci(
                np.array([100.0 * (r["arms"]["skillbank_v2_passive32"]["correct"] - r["arms"]["fresh_passive32"]["correct"]) / 64.0 for r in c_ret])
            ),
            "novel_bank64_minus_fresh64_pp": _bootstrap_ci(
                np.array([100.0 * (r["arms"]["skillbank_v2_active64"]["correct"] - r["arms"]["fresh_active64"]["correct"]) / 64.0 for r in c_nov])
            ),
            "novel_naive64_minus_fresh64_pp": _bootstrap_ci(
                np.array([100.0 * (r["arms"]["naive_bank_active64"]["correct"] - r["arms"]["fresh_active64"]["correct"]) / 64.0 for r in c_nov])
            ),
        },
    }

    stage2_dir = raw_dir / "stage2"
    stage2_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for arm in ("active96_meta", "passive96_meta", "active96_ungated_v2"):
        reports.append({
            "model_id": arm,
            "device": "cpu",
            "case_outcomes": {str(r["sid"]): bool(r["arms"][arm]["exact"]) for r in r_a},
            "training_metadata": {
                "seed": 77,
                "n_seeds": 1,
                "effective_batch_size": 1,
                "attempted_updates": 96,
                "successful_updates": 96,
            },
        })
    s2 = GauntletBridge.run_v4_stage2_campaign(reports, out_dir=stage2_dir)
    assert not s2["has_adapter_error"], "GAUNTLET Stage 2 ADAPTER_ERROR!"

    bern = a_sum["all"]["bernoulli96_meta"]
    c1_pass = (
        a_sum["paired"]["all_meta_minus_passive_pp"][1] > 2.0
        and a_sum["paired"]["all_meta_minus_ungated_pp"][1] >= -1.5
        and a_sum["paired"]["all_meta_minus_ungated_pp"][0] >= -0.5
        and bern["brier"] <= 0.270
        and bern["abstain_pct"] >= 80.0
        and a_sum["all"]["active96_meta"]["abstain_pct"] <= 15.0
    )
    c2_pass = (
        b_sum["paired"]["switched_online_minus_full_pp"][1] > 2.0
        and b_sum["paired"]["switched_online_minus_cp_passive_pp"][0] > 0.0
        and b_sum["paired"]["switched_online_minus_oneshot_pp"][0] > 0.0
        and b_sum["stable"]["meta_cp_online_v2"]["flag_rate_pct"] <= 5.0
        and b_sum["paired"]["stable_online_minus_full_pp"][1] >= -1.0
    )
    c3_pass = (
        c_sum["paired"]["returning_bank64_minus_fresh64_pp"][1] > 5.0
        and c_sum["paired"]["returning_bank32_minus_fresh32_pp"][1] > 5.0
        and c_sum["novel"]["skillbank_v2_active64"]["recall_rate_pct"] <= 5.0
        and c_sum["paired"]["novel_bank64_minus_fresh64_pp"][1] >= -1.5
    )
    c4_pass = (
        45.0 <= bern["acc"] <= 55.0
        and replay["passed"]
        and (not s2["has_adapter_error"])
    )
    decision = "ADOPT_CONTINUAL_META_RESEARCH_DEFAULT" if (c1_pass and c2_pass and c3_pass and c4_pass) else "HOLD"

    out = {
        "schema": "balah-dia77-curated-v1",
        "decision": decision,
        "criteria": {
            "c1_calibration_and_core_active": bool(c1_pass),
            "c2_online_drift_recovery": bool(c2_pass),
            "c3_continual_skillbank_v2": bool(c3_pass),
            "c4_integrity_and_gauntlet": bool(c4_pass),
        },
        "params": {
            "null_prior": V2_NULL_PRIOR,
            "abstain_thresh": V2_ABSTAIN_THRESH,
            "gate_thresh": V2_GATE_THRESH,
            "cp_splits": list(V2_CP_SPLITS),
            "cp_p_switch": V2_CP_P_SWITCH,
            "skill_tau": V2_SKILL_TAU,
            "skill_max_w_null": V2_SKILL_MAX_W_NULL,
            "rollback_tau": V2_ROLLBACK_TAU,
            "rollback_max_w_null": V2_ROLLBACK_MAX_W_NULL,
        },
        "replay_check": replay,
        "stage2_counts": s2["counts"],
        "stage2_has_adapter_error": bool(s2["has_adapter_error"]),
        "dia77a": a_sum,
        "dia77b": b_sum,
        "dia77c": c_sum,
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw_dir", type=Path)
    ap.add_argument("--dest", type=Path, default=DEST_DEFAULT)
    args = ap.parse_args()
    out = audit(args.raw_dir, args.dest)
    print(json.dumps({
        "decision": out["decision"],
        "criteria": out["criteria"],
        "replay_check": out["replay_check"],
        "stage2_counts": out["stage2_counts"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
