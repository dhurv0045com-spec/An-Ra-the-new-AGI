"""Cold audit, 9-world replay (reloading `.pt` checkpoints), paired bootstraps & DIA78.json writer."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from anra_v5.palantiri import GauntletBridge
from experiments.nova.neuro_bma import (
    HIGHER_WIDE_FAMILIES,
    WIDE_FAMILIES,
    WideSkillBank,
    build_wide_world,
    load_scout,
    neuro_bma_predict,
)

DEST_DEFAULT = Path(__file__).resolve().parents[1] / "Experiment Result" / "BALAH" / "DIA78.json"


def _bootstrap_ci(diffs: np.ndarray, *, n_boot: int = 5000, seed: int = 78078) -> list[float]:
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
    wr = [d["wire_recall"] for d in items if "wire_recall" in d]
    if wr:
        out["wire_recall_pct"] = round(100.0 * sum(wr) / len(wr), 2)
    for k, ok in (
        ("recalled", "recall_rate_pct"),
        ("correct_slot", "correct_slot_pct"),
        ("late_recalled", "late_recall_pct"),
        ("rolled_back", "rollback_pct"),
    ):
        vals = [int(d[k]) for d in items if k in d]
        if vals:
            out[ok] = round(100.0 * sum(vals) / len(vals), 2)
    return out


def _cold_replay(
    raw_dir: Path,
    r_a: list[dict[str, Any]],
    r_b: list[dict[str, Any]],
    r_c: list[dict[str, Any]],
) -> dict[str, Any]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    g0 = load_scout(raw_dir / "models" / "scout_g0.pt", device=device)
    g1 = load_scout(raw_dir / "models" / "scout_g1.pt", device=device)
    max_diff = 0.0

    for r in (r_a[0], r_a[24], r_a[48]):
        x, y, q64, t64, _, _ = build_wide_world(int(r["sid"]), r["kind"], 32, 0.15, 96, 64)
        res = neuro_bma_predict(g0, x, y, q64, k=16, device=device)
        corr = int(((res["p"] >= 0.5).astype(np.intp) == t64).sum())
        sq = float(((res["p"] - t64) ** 2).sum())
        rec = r["arms"]["neuro_g0_passive"]
        max_diff = max(max_diff, abs(corr - rec["correct"]), abs(sq - rec["squared"]), abs(res["w_null"] - rec["w_null"]))

    for r in (r_b[0], r_b[24], r_b[48]):
        x, y, q64, t64, _, _ = build_wide_world(int(r["sid"]), r["kind"], 64, 0.15, 96, 64)
        res = neuro_bma_predict(g1, x, y, q64, k=16, device=device)
        corr = int(((res["p"] >= 0.5).astype(np.intp) == t64).sum())
        sq = float(((res["p"] - t64) ** 2).sum())
        rec = r["arms"]["neuro_g1_passive"]
        max_diff = max(max_diff, abs(corr - rec["correct"]), abs(sq - rec["squared"]), abs(res["w_null"] - rec["w_null"]))

    c_ret = [r for r in r_c if r["condition"] == "returning"]
    for r in (c_ret[0], c_ret[8], c_ret[16]):
        sid = int(r["sid"])
        xA, yA, qA, tA, _, _ = build_wide_world(sid, r["fam_a"], 64, 0.15, 96, 64)
        xB, yB, _, _, _, _ = build_wide_world(sid + 100000, r["fam_b"], 64, 0.15, 64, 16)
        rAa = neuro_bma_predict(g1, xA[:64], yA[:64], None, k=16, device=device)
        rBa = neuro_bma_predict(g1, xB[:64], yB[:64], None, k=16, device=device)
        bank = WideSkillBank(max_slots=4, tau_recall=4.0, max_w_null_pool=0.20, rollback_tau=1.0)
        bank.archive(xA[:64], yA[:64], rAa["cols"], label="A", max_rows=64)
        bank.archive(xB[:64], yB[:64], rBa["cols"], label="B", max_rows=64)
        qr = bank.query_recall(xA[64:96], yA[64:96], qA, scout=g1, device=device)
        p = qr["pred"]["p"]
        corr = int(((p >= 0.5).astype(np.intp) == tA).sum())
        sq = float(((p - tA) ** 2).sum())
        rec = r["arms"]["wide_skillbank_passive32"]
        assert bool(qr["recalled"]) == bool(rec["recalled"]), f"Replay recall mismatch sid={sid}"
        max_diff = max(max_diff, abs(corr - rec["correct"]), abs(sq - rec["squared"]), abs(qr["pred"]["w_null"] - rec["w_null"]))

    assert max_diff < 1e-4, f"Cold replay mismatch: {max_diff}"
    return {"worlds_replayed": 9, "max_score_diff": round(max_diff, 8), "passed": True}


def audit(raw_dir: Path, dest: Path) -> dict[str, Any]:
    r_a = _read_gz(raw_dir / "dia78a" / "rows.jsonl.gz")
    r_b = _read_gz(raw_dir / "dia78b" / "rows.jsonl.gz")
    r_c = _read_gz(raw_dir / "dia78c" / "rows.jsonl.gz")
    train_sum = json.loads((raw_dir / "train_summary.json").read_text(encoding="utf-8"))

    replay = _cold_replay(raw_dir, r_a, r_b, r_c)

    # DIA-78A (D=32)
    arms_a = ("random16_bma", "mi16_passive", "mi16_active", "neuro_g0_passive", "neuro_g0_active", "neuro_g1_active", "bernoulli32_neuro")
    a_sum = {
        "all": {a: _agg([r["arms"][a] for r in r_a]) for a in arms_a},
        "by_family": {
            fk: {a: _agg([r["arms"][a] for r in r_a if r["kind"] == fk]) for a in arms_a[:-1]}
            for fk in WIDE_FAMILIES
        },
        "paired": {
            "g0_active_minus_mi_active_pp": _bootstrap_ci(np.array([100.0 * (r["arms"]["neuro_g0_active"]["correct"] - r["arms"]["mi16_active"]["correct"]) / 64.0 for r in r_a])),
            "g0_active_minus_random_pp": _bootstrap_ci(np.array([100.0 * (r["arms"]["neuro_g0_active"]["correct"] - r["arms"]["random16_bma"]["correct"]) / 64.0 for r in r_a])),
            "g1_active_minus_g0_active_pp": _bootstrap_ci(np.array([100.0 * (r["arms"]["neuro_g1_active"]["correct"] - r["arms"]["neuro_g0_active"]["correct"]) / 64.0 for r in r_a])),
        },
    }

    # DIA-78B (D=64 ZERO-SHOT)
    arms_b = ("random16_bma", "mi16_passive", "mi16_active", "neuro_g1_passive", "neuro_g0_matched_active", "neuro_g1_active", "bernoulli64_neuro")
    b_sum = {
        "all": {a: _agg([r["arms"][a] for r in r_b]) for a in arms_b},
        "by_family": {
            fk: {a: _agg([r["arms"][a] for r in r_b if r["kind"] == fk]) for a in arms_b[:-1]}
            for fk in WIDE_FAMILIES
        },
        "paired": {
            "g1_active_minus_mi_active_pp": _bootstrap_ci(np.array([100.0 * (r["arms"]["neuro_g1_active"]["correct"] - r["arms"]["mi16_active"]["correct"]) / 64.0 for r in r_b])),
            "g1_active_minus_g1_passive_pp": _bootstrap_ci(np.array([100.0 * (r["arms"]["neuro_g1_active"]["correct"] - r["arms"]["neuro_g1_passive"]["correct"]) / 64.0 for r in r_b])),
            "g1_active_minus_g0m_active_pp": _bootstrap_ci(np.array([100.0 * (r["arms"]["neuro_g1_active"]["correct"] - r["arms"]["neuro_g0_matched_active"]["correct"]) / 64.0 for r in r_b])),
            "g1_active_minus_random_pp": _bootstrap_ci(np.array([100.0 * (r["arms"]["neuro_g1_active"]["correct"] - r["arms"]["random16_bma"]["correct"]) / 64.0 for r in r_b])),
        },
    }

    # DIA-78C (D=64 WideSkillBank)
    arms_c = ("fresh_neuro_passive32", "wide_skillbank_passive32", "fresh_neuro_active64", "naive_wide_active64", "wide_skillbank_active64")
    c_ret = [r for r in r_c if r["condition"] == "returning"]
    c_nov = [r for r in r_c if r["condition"] == "novel"]
    c_sum = {
        "returning": {a: _agg([r["arms"][a] for r in c_ret]) for a in arms_c},
        "novel": {a: _agg([r["arms"][a] for r in c_nov]) for a in arms_c},
        "by_family_returning": {
            fk: {a: _agg([r["arms"][a] for r in c_ret if r["fam_cur"] == fk]) for a in arms_c}
            for fk in HIGHER_WIDE_FAMILIES
        },
        "paired": {
            "returning_bank64_minus_fresh64_pp": _bootstrap_ci(np.array([100.0 * (r["arms"]["wide_skillbank_active64"]["correct"] - r["arms"]["fresh_neuro_active64"]["correct"]) / 64.0 for r in c_ret])),
            "returning_bank32_minus_fresh32_pp": _bootstrap_ci(np.array([100.0 * (r["arms"]["wide_skillbank_passive32"]["correct"] - r["arms"]["fresh_neuro_passive32"]["correct"]) / 64.0 for r in c_ret])),
            "novel_bank64_minus_fresh64_pp": _bootstrap_ci(np.array([100.0 * (r["arms"]["wide_skillbank_active64"]["correct"] - r["arms"]["fresh_neuro_active64"]["correct"]) / 64.0 for r in c_nov])),
            "novel_naive64_minus_fresh64_pp": _bootstrap_ci(np.array([100.0 * (r["arms"]["naive_wide_active64"]["correct"] - r["arms"]["fresh_neuro_active64"]["correct"]) / 64.0 for r in c_nov])),
        },
    }

    stage2_dir = raw_dir / "stage2"
    stage2_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for arm in ("neuro_g1_active", "mi16_active", "random16_bma"):
        reports.append({
            "model_id": arm,
            "device": "cpu",
            "case_outcomes": {str(r["sid"]): bool(r["arms"][arm]["exact"]) for r in r_b},
            "training_metadata": {
                "seed": 78,
                "n_seeds": 1,
                "effective_batch_size": 1,
                "attempted_updates": 72,
                "successful_updates": 72,
            },
        })
    s2 = GauntletBridge.run_v4_stage2_campaign(reports, out_dir=stage2_dir)
    assert not s2["has_adapter_error"], "GAUNTLET Stage 2 ADAPTER_ERROR!"

    b32 = a_sum["all"]["bernoulli32_neuro"]
    b64 = b_sum["all"]["bernoulli64_neuro"]
    c1_pass = (
        a_sum["paired"]["g0_active_minus_mi_active_pp"][1] > 10.0
        and a_sum["paired"]["g0_active_minus_random_pp"][1] > 20.0
        and a_sum["all"]["neuro_g0_active"]["wire_recall_pct"] >= 85.0
    )
    c2_pass = (
        b_sum["paired"]["g1_active_minus_mi_active_pp"][1] > 15.0
        and b_sum["paired"]["g1_active_minus_g1_passive_pp"][1] > 2.0
        and b_sum["all"]["neuro_g1_active"]["acc"] >= 80.0
        and b_sum["paired"]["g1_active_minus_g0m_active_pp"][1] >= -1.5
    )
    c3_pass = (
        c_sum["paired"]["returning_bank64_minus_fresh64_pp"][1] > 8.0
        and c_sum["paired"]["returning_bank32_minus_fresh32_pp"][1] > 10.0
        and c_sum["novel"]["wide_skillbank_active64"]["recall_rate_pct"] <= 5.0
        and c_sum["paired"]["novel_bank64_minus_fresh64_pp"][1] >= -1.5
    )
    c4_pass = (
        45.0 <= b32["acc"] <= 55.0
        and 45.0 <= b64["acc"] <= 55.0
        and b32["brier"] <= 0.270
        and b64["brier"] <= 0.270
        and b32["abstain_at_50_pct"] >= 80.0
        and b64["abstain_at_50_pct"] >= 80.0
        and replay["passed"]
        and (not s2["has_adapter_error"])
    )
    decision = "ADOPT_NEURO_BAYESIAN_SCALE_DEFAULT" if (c1_pass and c2_pass and c3_pass and c4_pass) else "HOLD"

    out = {
        "schema": "balah-dia78-curated-v1",
        "decision": decision,
        "criteria": {
            "c1_d32_breakthrough": bool(c1_pass),
            "c2_d64_zeroshot_scale": bool(c2_pass),
            "c3_d64_continual_skillbank": bool(c3_pass),
            "c4_integrity_and_gauntlet": bool(c4_pass),
        },
        "train_summary": train_sum,
        "replay_check": replay,
        "stage2_counts": s2["counts"],
        "stage2_has_adapter_error": bool(s2["has_adapter_error"]),
        "dia78a": a_sum,
        "dia78b": b_sum,
        "dia78c": c_sum,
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
