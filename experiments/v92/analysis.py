"""Public prediction replay and paired differences. Never pool unrelated tasks."""

from collections import Counter
from statistics import fmean, mean

from experiments.v9.evaluation import retention

from . import operators, thinking
from .plan import SEEDS
from .rescore import replay_decision


def metrics(job, record):
    r = record["result"]
    if job.track == "decision":
        if (r["seed"], r["arm"], r["gauntlet"]["confirm_fresh"]["n"]) != (
            job.seed,
            job.arm,
            8 if job.scale == "tiny" else 384,
        ):
            raise ValueError("Wrong decision panel")
        replay_decision(r)
        out = {"composition": retention(r["composition"], job.scale == "tiny")}
        from anra_v5.planthir.gauntlet_bridge import GauntletBridge

        v3 = GauntletBridge.verify_decision_receipt(r["gauntlet_v3"], pairs_per_stake=8)
        out["v3_public_fresh_joint"] = v3["by_split"]["fresh"]["joint_accuracy"]
        counts = Counter(tuple(x) for x in r["composition"])
        out["modal_share"] = max(counts.values()) / len(r["composition"])
        out["unique_answers"] = len(counts)
        for name, panel in r["gauntlet"].items():
            out.update(
                {
                    name + "_" + k: panel[k]
                    for k in (
                        "accuracy",
                        "regret_cents",
                        "purchase_regret_cents",
                        "fallback_regret_cents",
                    )
                }
            )
            parents = [
                x for k, x in r["per_parent"].items() if k.startswith(name + ":")
            ]
            out[name + "_joint"] = mean(x["accuracy"] == 1 for x in parents)
        return out
    if job.track == "operators":
        operators.replay(r)
        out = dict(r["metrics"])
        for row in record["history"]:
            if "probe" in row:
                operators.replay(row["probe"])
                out.update(
                    {
                        f"u{row['update']}_{k}": v
                        for k, v in row["probe"]["metrics"].items()
                    }
                )
        out["primitive_change"] = (
            out["primitive"] - out[f"u{job.updates // 2}_primitive"]
        )
        return out
    if job.track == "thinking":
        thinking.replay(r)
        p = r["policies"]
        return {
            **{k: v["utility"] for k, v in p.items()},
            **{
                "adaptive_minus_" + k: r["score"] - v["utility"]
                for k, v in p.items()
                if k != "adaptive"
            },
        }
    rows = r["per_parent"]
    if (
        len({x["parent"] for x in rows}) != 240
        or len(rows) != 240
        or (r["arm"], r["seed"]) != (job.arm, job.seed)
    ):
        raise ValueError("Memory coverage")
    for x in rows:
        y = next(
            (12 if op else v for op, k, v in reversed(x["events"]) if k == x["query"]),
            12,
        )
        if y != x["target"] or (y == x["prediction"]) != x["correct"]:
            raise ValueError("Memory replay")
    out = {}
    for name, n in zip(
        ("length", "unseen_interference", "relevant_edits", "irrelevant_edits"),
        (96, 48, 48, 48),
    ):
        subset = [x for x in rows if x["stratum"] == name]
        if len(subset) != n or subset != r["strata"][name]["per_parent"]:
            raise ValueError("Memory stratum")
        out[name] = mean(x["correct"] for x in subset)
        if out[name] != r["strata"][name]["accuracy"]:
            raise ValueError("Invalid stratum score")
    # Python 3.12 changed floating sum. Accept the two exact reductions only.
    legacy = 0.0
    for value in out.values():
        legacy += value
    if r["score"] not in (legacy / 4, fmean(out.values())):
        raise ValueError("Memory endpoint")
    out["long"] = mean(x["correct"] for x in rows if x["length"] > 9)
    return out


def report(scores):
    pairs = {}
    for task, scale, control, arms in [
        (
            "operators",
            "finite",
            "bound_catalyst",
            (
                "free_catalyst",
                "bound_hidden",
                "bound_direct",
                "bound_prefix",
                "bound_mispaired",
                "bound_replay",
                "bound_reset",
                "bound_muon",
            ),
        ),
        ("operators", "finite", "bound_mispaired", ("bound_prefix",)),
        ("memory", "S9", "learned", ("sham", "dense", "no_match", "recency")),
        *[
            ("decision", s, b, a)
            for s in ("S9", "S20")
            for b, a in [
                (
                    "numeric",
                    (
                        "value",
                        "split_ce",
                        "split_value",
                        "raw",
                        "byte_value",
                        "balanced",
                        "digits",
                        "balanced_digits",
                    ),
                ),
                ("value", ("split_value",)),
                ("split_ce", ("split_value",)),
            ]
        ],
    ]:
        for arm in arms:
            prefix = f"{task}-{scale}-"
            for seed in SEEDS:
                a, b = [scores.get(f"{prefix}{k}-{seed}") for k in (arm, control)]
                if a and b:
                    pairs.setdefault(prefix + arm + " minus " + control, {})[
                        str(seed)
                    ] = {k: a[k] - b[k] for k in a}
    for seed in SEEDS:
        rows = [
            scores.get(f"operators-finite-{a}-{seed}")
            for a in ("bound_catalyst", "bound_hidden", "free_catalyst", "free_hidden")
        ]
        if all(rows):
            a, b, c, d = rows
            pairs.setdefault("binding by catalyst", {})[str(seed)] = {
                k: a[k] - b[k] - c[k] + d[k] for k in a
            }
        for scale in ("S9", "S20"):
            cells = [
                scores.get(f"decision-{scale}-{k}-{seed}")
                for k in ("balanced_digits", "balanced", "digits", "numeric")
            ]
            if all(cells):
                a, b, c, d = cells
                pairs.setdefault(scale + " balance by digit weighting", {})[
                    str(seed)
                ] = {k: a[k] - b[k] - c[k] + d[k] for k in a}
    return {
        "scores": scores,
        "paired": pairs,
        "certificate": operators.certificate(),
        "interpretation": "Public screen only. Negative regret deltas favor treatment. Cause unresolved.",
        "replicated_means": {
            k: {m: mean(v[m] for v in rows.values()) for m in next(iter(rows.values()))}
            for k, rows in pairs.items()
            if len(rows) == len(SEEDS)
        },
    }
