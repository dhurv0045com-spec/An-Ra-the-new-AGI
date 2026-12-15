"""Prespecified paired tests. Families remain nested in independently trained seeds."""
import math
import numpy as np
from anra_v5.palantiri import holm_bonferroni_adjust
from . import SEEDS
from .plan import registry


def contrast(a, b, margin, rng):
    delta = a.astype(float) - b
    diffs = delta.mean(1)
    wins = int((diffs > margin).sum())
    n = len(diffs)
    counts = np.stack([(delta == x).sum(1) for x in (-1, 0, 1)], 1)
    draws = rng.integers(n, size=(4000, n))
    means = np.zeros_like(draws, dtype=float)
    for i, cells in enumerate(counts):
        samples = rng.multinomial(delta.shape[1], cells / delta.shape[1], int((draws == i).sum()))
        means[draws == i] = (samples[:, 2] - samples[:, 0]) / delta.shape[1]
    return dict(
        mean=float(diffs.mean()),
        seed_deltas=diffs.tolist(),
        margin=margin,
        wins=wins,
        tails=[float(diffs.min()), float(diffs.max())],
        paired_cells=counts.tolist(),
        loo=((diffs.sum() - diffs) / (n - 1)).tolist(),
        ci95=np.quantile(means.mean(1), [0.025, 0.975]).tolist(),
        p=sum(math.comb(n, i) for i in range(wins, n + 1)) / 2**n,
    )


def summarize(results):
    index = {(r["job"]["id"], r["split"]): r for r in results}
    if len(index) != len(results) or set(index) != {(j, s) for j in registry() for s in ("confirm", "transfer")}:
        raise ValueError("incomplete or duplicate scoring cohort")
    rng = np.random.default_rng(13091)
    decisions, reports = {}, {}
    for world in ("register", "graph"):
        def data(arm, split="confirm", depths=(12, 16)):
            return [[index[f"Y10-{world}-{arm}-s{s}", split]["depths"][str(d)] for d in depths] for s in SEEDS]

        def families(arm, split="confirm", depths=(12, 16)):
            return np.asarray([sum((z["family_outcomes"] for z in row), []) for row in data(arm, split, depths)])

        d = families("dense")
        tests = {a: contrast(d, families(a), 0.15, rng) for a in ("final-vector", "sham")}
        adj = holm_bonferroni_adjust({k: v["p"] for k, v in tests.items()})
        familiar = float(families("dense", depths=(8,)).mean() - families("final-vector", depths=(8,)).mean())
        passed = d.mean() >= 0.75 and familiar >= -0.02 and all(t["mean"] >= 0.15 for t in tests.values())
        if world == "register":
            pv = sorted(t["p"] for t in tests.values())
            passed = passed and pv[0] <= 0.025 and pv[1] <= 0.05
        order = {a: contrast(families(a), families(a + "-shuffled"), 0.10, rng) for a in ("dense", "final-vector")}
        swap = [r["swaps"] for group in data("dense") for r in group]
        swap = {k: float(np.mean([r[k] for r in swap])) for k in ("changed_accuracy", "preserved_accuracy", "sham_damage")}
        transfer = float(families("dense", "transfer", (24, 32)).mean())
        causal = bool(swap["changed_accuracy"] >= 0.80 and swap["preserved_accuracy"] >= 0.95 and transfer >= 0.60)
        if swap["sham_damage"] > 0.02:
            causal = None
        if world == "register":
            decisions.update(A=bool(passed), A_SWAP=causal)

            def rec(arm, key):
                return float(np.mean([r["recovery"][key] for g in data(arm) for r in g]))

            gain = rec("corrective", "utility") - max(rec("clean", "utility"), *(rec("corrective", k) for k in ("never", "always", "random")))
            clean_delta = rec("corrective", "clean_accuracy") - rec("clean", "clean_accuracy")
            false_restart = rec("corrective", "false_restart")
            decisions["C"] = gain >= 0.10 and clean_delta >= -0.02 and false_restart <= 0.05
            reports["recovery"] = dict(gain=gain, clean_delta=clean_delta, false_restart=false_restart)

            # Block D unfamiliar-syntax surface transfer + original-syntax retention.
            adapt = families("transfer-adapt")
            d_tests = {b: contrast(adapt, families(b), 0.15, rng) for b in ("transfer-scratch", "transfer-random-core")}
            d_adj = holm_bonferroni_adjust({k: v["p"] for k, v in d_tests.items()})
            parent_scores = [float(np.mean(r["family_outcomes"])) for g in data("dense") for r in g]
            ret_scores = [float(r.get("retention_family_accuracy", 0.0)) for g in data("transfer-adapt") for r in g]
            retention_ratio = float(np.mean(ret_scores) / max(1e-6, float(np.mean(parent_scores)))) if np.mean(parent_scores) > 0 else 1.0
            decisions["D"] = all(t["mean"] >= 0.15 for t in d_tests.values()) and retention_ratio >= 0.98
            reports["transfer_adapt"] = dict(tests=d_tests, holm=d_adj, adapt=float(adapt.mean()), retention_mean=float(np.mean(ret_scores)), retention_ratio=retention_ratio)
        else:
            decisions["B"] = bool(passed and causal) if causal is not None else None
        reports[world] = dict(
            primary=tests,
            holm=adj,
            familiar_delta=familiar,
            dense=float(d.mean()),
            swap=swap,
            transfer=transfer,
            order=order,
            interaction=order["dense"]["mean"] - order["final-vector"]["mean"],
        )
    decisions["ORDER"] = all(reports[w]["order"]["dense"]["mean"] >= 0.10 for w in ("register", "graph"))
    return dict(decisions=decisions, reports=reports, seed_order=SEEDS, primary="A", secondary=["A_SWAP", "B", "ORDER", "C", "D"])
