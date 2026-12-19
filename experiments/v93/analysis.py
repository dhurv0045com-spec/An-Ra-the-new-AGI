"""Paired development outcomes. Keep missing arms visible and withhold promotion."""

import math
from statistics import mean

from anra_v5.planthir.gauntlet_bridge import GauntletBridge

from . import calibration, mix, transfer
from .plan import SEEDS, TOP


def check_identity(job, result):
    if result["arm"] != job.arm or result["seed"] != job.seed:
        raise ValueError("Prediction identity mismatch")


def metrics(job, record):
    r = record["result"]
    check_identity(job, r)
    if job.track == "transfer":
        values = transfer.replay(r)
        mid = job.updates // 2
        history = record["history"]
        probes = {row["update"]: row["probe"] for row in history if "probe" in row}
        required = {mid, mid + 1, 5 * job.updates // 8, 3 * job.updates // 4}
        if set(probes) != required:
            raise ValueError("Incomplete transfer trajectory")
        for step, p in probes.items():
            check_identity(job, p)
            values.update({f"u{step}_{k}": v for k, v in transfer.replay(p).items()})
        values["learned_T"] = values[f"u{mid}_t_distinct"]
        values["boundary_U"] = values[f"u{mid}_u"]
        values["early_U"] = values[f"u{5 * job.updates // 8}_u"]
        values["early_U_gain"] = values["early_U"] - values["boundary_U"]
        values["retained_T"] = values["primitive"] - values[f"u{mid}_primitive"]
        for key, panel in (
            ("initial", history[0]["initial_decision"]),
            ("final", record["final_decision"]),
        ):
            s = GauntletBridge.verify_decision_receipt(panel, pairs_per_stake=8)[
                "by_split"
            ]["fresh"]
            values[key + "_decision"] = s["joint_accuracy"]
            values[key + "_regret"] = s["mean_regret_cents"]
        values["legacy_regret_change"] = (
            values["final_regret"] - values["initial_regret"]
        )
    elif job.track == "calibration":
        if r["tiny"] != (job.scale == "tiny"):
            raise ValueError("Wrong calibration coverage")
        values = calibration.replay(r)
        for k in ("regret_cents", "query_recall", "joint_accuracy"):
            values["change_" + k] = (
                values["test_1.0_calibrated_" + k] - values["test_1.0_default_" + k]
            )
    else:
        if len(r["decision"]["worlds"]) != (4 if job.scale == "tiny" else 192):
            raise ValueError("Mix coverage")
        values = mix.replay(r)
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError("Nonfinite endpoint")
    # Portable decimal report. Raw logits and unrounded observations stay in receipts.
    return {k: round(float(v), 9) for k, v in values.items()}


def report(scores):
    pairs = {}
    for block, arms in (
        (
            "transfer-S20",
            (
                ("weights_only", "reset"),
                ("catalyst", "weights_only"),
                ("catalyst", "hidden"),
                ("direct", "catalyst"),
                ("prefix", "mispaired"),
                ("prefix", "histogram"),
                ("replay", "catalyst"),
                ("donor", "donor_sham"),
                ("donor", "prefix"),
                ("donor", "catalyst"),
            ),
        ),
        (
            "mix-S20",
            [(a + "_combo", a) for a in (*TOP, "numeric")]
            + [("value_combo", "numeric_combo")],
        ),
        (
            "mix-S50",
            [(a + "_combo", a) for a in TOP]
            + [
                ("value" + suffix, a + suffix)
                for suffix in ("", "_combo")
                for a in TOP[1:]
            ],
        ),
        ("S50 minus S20", [(a + s, a + s) for a in TOP for s in ("", "_combo")]),
        ("calibration-S20", [("split_value", a) for a in ("numeric", "value", "raw")]),
    ):
        for t, c in arms:
            by_seed = {}
            for seed in SEEDS:
                left, right = (
                    ("mix-S50", "mix-S20")
                    if block == "S50 minus S20"
                    else (block, block)
                )
                a, b = (
                    scores.get(f"{left}-{t}-{seed}"),
                    scores.get(f"{right}-{c}-{seed}"),
                )
                if a and b:
                    if block.startswith("calibration"):
                        row = {
                            k: a["test_1.0_calibrated_" + k]
                            - b["test_1.0_default_" + k]
                            for k in ("joint_accuracy", "regret_cents", "query_recall")
                        }
                    else:
                        row = {k: v - b[k] for k, v in a.items()}
                    by_seed[str(seed)] = {k: round(v, 9) for k, v in row.items()}
            full = len(by_seed) == len(SEEDS)
            agg = {}
            if full:
                for k in next(iter(by_seed.values())):
                    vals = [r[k] for r in by_seed.values()]
                    agg[k] = {
                        "mean": round(mean(vals), 9),
                        "positive": sum(v > 0 for v in vals),
                        "negative": sum(v < 0 for v in vals),
                        "leave_one_out": [
                            round(mean(vals[:i] + vals[i + 1 :]), 9) for i in range(3)
                        ],
                    }
            pairs[f"{block} {t}" if left != right else f"{block} {t} minus {c}"] = {
                "complete": full,
                "paired": by_seed,
                "summary": agg,
            }
    return {
        "scores": scores,
        "contrasts": pairs,
        "cause": "UNRESOLVED",
        "promotion": False,
        "scope": "Public development cases. Lower regret is better. Independent replication pending.",
    }
