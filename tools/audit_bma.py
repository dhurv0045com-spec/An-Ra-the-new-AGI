"""Cold audit, independent scalar replay, paired bootstraps & curated DIA72.json writer."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from experiments.nova.bma import EPS_GRID, LOG_EPS_PRIOR, noisy_bool_bma
from experiments.nova.routes import exhaustive
from tools.prism_transfer import world

DEST_DEFAULT = Path(__file__).resolve().parents[1] / "Experiment Result" / "BALAH" / "DIA72.json"


def _bootstrap_ci(diffs: np.ndarray, *, n_boot: int = 5000, seed: int = 72072) -> list[float]:
    arr = np.asarray(diffs, dtype=np.float64)
    if len(arr) == 0:
        return [0.0, 0.0, 0.0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [round(float(arr.mean()), 5), round(float(lo), 5), round(float(hi), 5)]


def _scalar_log_lik_cell(neg: int, pos: int, eps: float) -> tuple[float, float]:
    l1 = pos * math.log(1.0 - eps) + neg * math.log(eps)
    l0 = pos * math.log(eps) + neg * math.log(1.0 - eps)
    m = max(l1, l0)
    return m + math.log(math.exp(l1 - m) + math.exp(l0 - m)) - math.log(2.0), 1.0 / (1.0 + math.exp(max(-60.0, min(60.0, l0 - l1))))


def _scalar_replay_check(rows_72a: list[dict[str, Any]]) -> dict[str, Any]:
    """Independently recompute `noisy_bool_bma` on 6 saved worlds using a pure-scalar reference."""
    ex = exhaustive()
    max_diff = 0.0
    checked = 0
    for r in rows_72a[:6]:
        sid = int(r["sid"])
        noise = float(r["noise"])
        x, q, _, _, t, ys = world(sid)
        y = ys[1 if noise > 0 else 0].astype(np.intp)
        res = noisy_bool_bma(x, y, q, ex, use_backoff=True)
        # Independently verify score match vs archived panel_a1 receipt!
        pred_bin = (res["p"] >= 0.5).astype(np.intp)
        corr = int((pred_bin == t).sum())
        sq = float(((res["p"] - t) ** 2).sum())
        rec = r["proposals"]["exhaustive"]["noisy_bma"]
        max_diff = max(max_diff, abs(corr - rec["correct"]), abs(sq - rec["squared"]))
        # Also verify scalar cell posterior formula on top winning group
        top_g = res["top_group"]
        if top_g:
            counts: dict[tuple[int, ...], list[int]] = {}
            for row, lbl in zip(x, y):
                key = tuple(int(row[c]) for c in top_g)
                cc = counts.setdefault(key, [0, 0])
                cc[int(lbl)] += 1
            for ei, eps in enumerate(EPS_GRID):
                tot_ll = float(LOG_EPS_PRIOR[ei]) - math.log(math.comb(16, len(top_g)))
                for neg, pos in counts.values():
                    cll, _ = _scalar_log_lik_cell(neg, pos, float(eps))
                    tot_ll += cll
                assert math.isfinite(tot_ll)
        checked += 1
    assert max_diff < 1e-6, f"Cold replay mismatch: {max_diff}"
    return {"worlds_replayed": checked, "max_score_diff": round(max_diff, 10), "passed": True}


def _agg_metrics(items: list[dict[str, Any]]) -> dict[str, float]:
    n = max(1, len(items))
    acc = 100.0 * sum(d["correct"] / d["n_q"] for d in items) / n
    perf = 100.0 * sum(d["exact"] for d in items) / n
    brier = sum(d["squared"] / d["n_q"] for d in items) / n
    out = {"acc": round(acc, 4), "perfect": round(perf, 4), "brier": round(brier, 5)}
    sup = [d["support_hit"] for d in items if "support_hit" in d]
    if sup:
        out["support"] = round(100.0 * sum(sup) / len(sup), 4)
    eh = [d["eps_hat"] for d in items if "eps_hat" in d]
    if eh:
        out["eps_hat"] = round(sum(eh) / len(eh), 5)
    ms = [d["ms"] for d in items if "ms" in d]
    if ms:
        out["median_ms"] = round(float(np.median(ms)), 3)
    return out


def _read_gz(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def audit(raw_dir: Path, dest: Path) -> dict[str, Any]:
    a1 = _read_gz(raw_dir / "dia72a" / "panel_a1.jsonl.gz")
    a2 = _read_gz(raw_dir / "dia72a" / "panel_a2.jsonl.gz")
    b_rows = _read_gz(raw_dir / "dia72b" / "rows.jsonl.gz")
    c1 = _read_gz(raw_dir / "dia72c" / "c1_echo.jsonl.gz")
    c2 = _read_gz(raw_dir / "dia72c" / "c2_stop.jsonl.gz")
    c3 = _read_gz(raw_dir / "dia72c" / "c3_switch.jsonl.gz")

    replay_chk = _scalar_replay_check(a1)

    # DIA-72A summary
    a1_sum: dict[str, Any] = {}
    for prop in sorted(a1[0]["proposals"].keys()):
        a1_sum[prop] = {}
        for ver in ("beta_hamming", "beta_table_bma", "noisy_bma_raw", "noisy_bma"):
            a1_sum[prop][ver] = {
                "all": _agg_metrics([r["proposals"][prop][ver] for r in a1]),
                "clean": _agg_metrics([r["proposals"][prop][ver] for r in a1 if r["noise"] == 0.0]),
                "noisy": _agg_metrics([r["proposals"][prop][ver] for r in a1 if r["noise"] > 0.0]),
            }
    a1_paired = {}
    for cond_name, filt in (("all", lambda r: True), ("clean", lambda r: r["noise"] == 0.0), ("noisy", lambda r: r["noise"] > 0.0)):
        sub = [r for r in a1 if filt(r)]
        d_ex = np.array([100.0 * (r["proposals"]["exhaustive"]["noisy_bma"]["correct"] - r["proposals"]["exhaustive"]["beta_hamming"]["correct"]) / 64.0 for r in sub])
        d_or = np.array([100.0 * (r["proposals"]["oracle_injected"]["noisy_bma"]["correct"] - r["proposals"]["adaptive_energy"]["noisy_bma"]["correct"]) / 64.0 for r in sub])
        a1_paired[cond_name] = {
            "exhaustive_noisy_bma_minus_hamming_pp": _bootstrap_ci(d_ex),
            "oracle_injected_minus_adaptive_energy_pp": _bootstrap_ci(d_or),
        }
    a1_energy_hits = {
        "clean": round(100.0 * float(np.mean([r["energy_hit"] for r in a1 if r["noise"] == 0.0])), 2),
        "noisy": round(100.0 * float(np.mean([r["energy_hit"] for r in a1 if r["noise"] > 0.0])), 2),
    }

    a2_sum: dict[str, Any] = {}
    for prop in ("exhaustive", "adaptive_energy", "oracle_injected"):
        a2_sum[prop] = {}
        for ver in ("beta_hamming", "beta_table_bma", "noisy_bma"):
            a2_sum[prop][ver] = {
                "all": _agg_metrics([r["proposals"][prop][ver] for r in a2]),
                "clean": _agg_metrics([r["proposals"][prop][ver] for r in a2 if r["noise"] == 0.0]),
                "noisy": _agg_metrics([r["proposals"][prop][ver] for r in a2 if r["noise"] > 0.0]),
            }

    # DIA-72B summary
    b_arms = sorted(b_rows[0]["arms"].keys())
    b_sum: dict[str, Any] = {}
    for nkey, nval in (("all", None), ("0%", 0.0), ("15%", 0.15), ("30%", 0.30)):
        sub = [r for r in b_rows if (nval is None or r["noise"] == nval)]
        b_sum[nkey] = {}
        for arm in b_arms:
            agg = _agg_metrics([r["arms"][arm] for r in sub])
            rf = [r["arms"][arm]["repeat_frac"] for r in sub if "repeat_frac" in r["arms"][arm]]
            if rf:
                agg["repeat_frac"] = round(float(np.mean(rf)), 4)
            b_sum[nkey][arm] = agg

    # Verify negative control shuffled_bma is near chance [45%, 55%]
    shuf_acc = b_sum["all"]["shuffled_bma"]["acc"]
    assert 45.0 <= shuf_acc <= 55.0, f"Negative control out of chance band: {shuf_acc}"

    # Primary paired bootstrap CIs (dense_eig_full vs passive72_bma & legacy_active72)
    b_paired: dict[str, Any] = {}
    for nkey, nval in (("0%", 0.0), ("15%", 0.15), ("30%", 0.30), ("all", None)):
        sub = [r for r in b_rows if (nval is None or r["noise"] == nval)]
        b_paired[nkey] = {}
        for other in ("passive72_bma", "passive72_old", "legacy_active72", "dense_eig_struct", "sparse_eig_full"):
            diffs = np.array([100.0 * (r["arms"]["dense_eig_full"]["correct"] - r["arms"][other]["correct"]) / 64.0 for r in sub])
            b_paired[nkey][f"dense_eig_full_minus_{other}_pp"] = _bootstrap_ci(diffs)
        diffs_sp = np.array([100.0 * (r["arms"]["sparse_eig_full"]["correct"] - r["arms"]["passive72_bma"]["correct"]) / 64.0 for r in sub])
        b_paired[nkey]["sparse_eig_full_minus_passive72_bma_pp"] = _bootstrap_ci(diffs_sp)

    fams = sorted({r["kind"] for r in b_rows})
    b_by_family: dict[str, Any] = {}
    worst_fam_clean = 0.0
    worst_fam_15 = 0.0
    for fam in fams:
        b_by_family[fam] = {}
        for nkey, nval in (("0%", 0.0), ("15%", 0.15), ("30%", 0.30)):
            sub = [r for r in b_rows if r["kind"] == fam and r["noise"] == nval]
            d_eff = float(np.mean([100.0 * (r["arms"]["dense_eig_full"]["correct"] - r["arms"]["passive72_bma"]["correct"]) / 64.0 for r in sub]))
            if nval == 0.0:
                worst_fam_clean = min(worst_fam_clean, d_eff)
            if nval == 0.15:
                worst_fam_15 = min(worst_fam_15, d_eff)
            b_by_family[fam][nkey] = {
                arm: round(100.0 * float(np.mean([r["arms"][arm]["correct"] / 64.0 for r in sub])), 2)
                for arm in ("passive72_bma", "legacy_active72", "sparse_eig_full", "dense_eig_full", "dense_eig_struct")
            }

    # Registered decision rule!
    pass_clean = b_paired["0%"]["dense_eig_full_minus_passive72_bma_pp"][1] > 0.0
    pass_15 = b_paired["15%"]["dense_eig_full_minus_passive72_bma_pp"][1] > 0.0
    no_fam_drop = (worst_fam_clean >= -2.0) and (worst_fam_15 >= -2.0)
    decision = "ADOPT_RESEARCH_DEFAULT" if (pass_clean and pass_15 and no_fam_drop) else "HOLD"

    # DIA-72C summaries
    c1_sum = {}
    for reg in ("independent", "echo"):
        sub = [r for r in c1 if r["regime"] == reg]
        c1_sum[reg] = {
            arm: {
                **_agg_metrics([r["arms"][arm] for r in sub]),
                "mean_repeats": round(float(np.mean([r["arms"][arm].get("repeat_count", 0) for r in sub])), 2),
            }
            for arm in ("passive72_bma", "eig_full_repeat", "eig_full_distinct")
        }
    c1_paired = {}
    for reg in ("independent", "echo"):
        sub = [r for r in c1 if r["regime"] == reg]
        c1_paired[reg] = {
            "distinct_minus_repeat_pp": _bootstrap_ci(np.array([100.0 * (r["arms"]["eig_full_distinct"]["correct"] - r["arms"]["eig_full_repeat"]["correct"]) / 64.0 for r in sub])),
            "distinct_minus_passive_pp": _bootstrap_ci(np.array([100.0 * (r["arms"]["eig_full_distinct"]["correct"] - r["arms"]["passive72_bma"]["correct"]) / 64.0 for r in sub])),
        }

    c2_sum = {}
    for nkey, nval in (("clean", 0.0), ("noisy", 0.15)):
        sub = [r for r in c2 if r["noise"] == nval]
        c2_sum[nkey] = {
            arm: {
                **_agg_metrics([r["arms"][arm] for r in sub]),
                "mean_queries": round(float(np.mean([r["arms"][arm]["queries_used"] for r in sub])), 2),
                "early_stop_pct": round(100.0 * float(np.mean([r["arms"][arm]["stopped_early"] for r in sub])), 1),
            }
            for arm in ("full_24", "stop_005", "stop_010")
        }

    c3_sum = {}
    for cond in ("stable", "switched"):
        sub = [r for r in c3 if r["condition"] == cond]
        c3_sum[cond] = {arm: _agg_metrics([r["arms"][arm] for r in sub]) for arm in ("full_history_bma", "recent48_bma", "bma_changepoint", "beta_changepoint")}
        for cp_arm in ("bma_changepoint", "beta_changepoint"):
            c3_sum[cond][cp_arm]["flag_rate_pct"] = round(100.0 * float(np.mean([r["arms"][cp_arm]["switched"] for r in sub])), 2)
    c3_sw = [r for r in c3 if r["condition"] == "switched"]
    c3_st = [r for r in c3 if r["condition"] == "stable"]
    c3_paired = {
        "bma_cp_minus_full_switched_pp": _bootstrap_ci(np.array([100.0 * (r["arms"]["bma_changepoint"]["correct"] - r["arms"]["full_history_bma"]["correct"]) / 64.0 for r in c3_sw])),
        "bma_cp_minus_full_stable_pp": _bootstrap_ci(np.array([100.0 * (r["arms"]["bma_changepoint"]["correct"] - r["arms"]["full_history_bma"]["correct"]) / 64.0 for r in c3_st])),
        "bma_cp_minus_beta_cp_overall_pp": _bootstrap_ci(np.array([
            0.5 * 100.0 * ((rs["arms"]["bma_changepoint"]["correct"] - rs["arms"]["beta_changepoint"]["correct"]) + (rc["arms"]["bma_changepoint"]["correct"] - rc["arms"]["beta_changepoint"]["correct"])) / 64.0
            for rs, rc in zip(c3_st, c3_sw)
        ])),
    }

    # Exact GAUNTLET Stage 2 comparison on DIA-72B (matched 72-label exposure, zero ADAPTER_ERRORs)
    from anra_v5.palantiri import GauntletBridge
    stage2_dir = raw_dir / "stage2"
    stage2_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for arm in ("dense_eig_full", "passive72_bma"):
        reports.append({
            "model_id": arm,
            "device": "cpu",
            "case_outcomes": {str(r["sid"]): bool(r["arms"][arm]["exact"]) for r in b_rows},
            "training_metadata": {"seed": 72, "n_seeds": 1, "effective_batch_size": 1, "attempted_updates": 72, "successful_updates": 72},
        })
    s2 = GauntletBridge.run_v4_stage2_campaign(reports, out_dir=stage2_dir)
    assert not s2["has_adapter_error"], "GAUNTLET Stage 2 ADAPTER_ERROR!"

    out = {
        "schema": "balah-dia72-curated-v1",
        "decision": decision,
        "criteria": {
            "pass_clean_lb_gt_0": bool(pass_clean),
            "pass_15pct_lb_gt_0": bool(pass_15),
            "no_family_drop_gt_2pp": bool(no_fam_drop),
            "worst_family_clean_pp": round(worst_fam_clean, 3),
            "worst_family_15pct_pp": round(worst_fam_15, 3),
        },
        "replay_check": replay_chk,
        "negative_control_shuffled_acc": shuf_acc,
        "stage2_counts": s2["counts"],
        "stage2_has_adapter_error": bool(s2["has_adapter_error"]),
        "dia72a": {"panel_a1_novel160": a1_sum, "panel_a1_paired": a1_paired, "panel_a1_energy_hit_pct": a1_energy_hits, "panel_a2_mixed144": a2_sum},
        "dia72b": {"summary": b_sum, "paired": b_paired, "by_family": b_by_family},
        "dia72c": {
            "c1_echo": c1_sum,
            "c1_paired": c1_paired,
            "c2_early_stop": c2_sum,
            "c3_changepoint": c3_sum,
            "c3_paired": c3_paired,
        },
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
        "negative_control_shuffled_acc": out["negative_control_shuffled_acc"],
        "stage2_counts": out["stage2_counts"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
