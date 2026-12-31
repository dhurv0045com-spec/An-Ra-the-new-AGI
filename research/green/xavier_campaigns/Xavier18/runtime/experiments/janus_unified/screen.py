"""Fixed-budget teaching and pre-feedback scoring."""

import torch

from .lessons import PANELS, UNSEEN, episode, teach
from .mind import exact as solver
from .mind import fixed

MODES = ("full", "random", "recent", "positive", "single", "always", "fixed")


@torch.no_grad()
def evaluate(model, seed, n, arm):
    model.eval()
    results = {}
    for j, panel in enumerate(PANELS):
        history, pool, answers, queries, gold = episode(
            9000000 + 100 * seed + j, n, panel
        )
        block = {}
        for mode in (
            (*MODES, "exact")
            if arm == "conditioned"
            else MODES
            if arm == "unified"
            else ("meridian",)
        ):
            device = next(model.parameters()).device
            pool, answers, queries, gold = (
                x.to(device) for x in (pool, answers, queries, gold)
            )
            h = history.to(device).clone()
            if mode == "recent":
                h[:, :4] = 0
            if mode == "positive":
                h[h[:, :, 18] < 0] = 0
            used = torch.zeros(n, 8, dtype=torch.bool, device=device)
            choices = []

            def predict(q, h=h, mode=mode):
                return (
                    solver(h, q)
                    if mode == "exact"
                    else fixed(h, q)
                    if mode == "fixed"
                    else model(h, q, mode)
                )

            work = 0
            for turn in range(3):
                p, _, route, _ = predict(pool)
                work += int(route.sum())
                score = (p * (1 - p)).sum(-1)
                if mode == "random":
                    score.zero_()
                pick = score.masked_fill(used, -1).argmax(-1)
                used.scatter_(1, pick[:, None], True)
                choices.append(pick.tolist())
                rows = torch.arange(n, device=device)
                teach(h, turn, pool[rows, pick], answers[rows, pick])
            p, conf, route, fast = predict(queries)
            correct = (p > 0.5) == gold.bool()
            exact = correct.all(-1)
            if not (used.sum(-1) == 3).all() or not torch.isfinite(p).all():
                raise ValueError("budget or probability error")
            block[mode] = {
                "correct": int(exact.sum()),
                "by_history": exact.sum(-1).tolist(),
                "first": exact[:, 0].tolist(),
                "choices": choices,
                "brier": float((p - gold).square().mean()),
                "confidence": float(conf.mean()),
                "fast_accuracy": float(((fast > 0.5) == gold.bool()).float().mean()),
                "refined": work + int(route.sum()),
                "calls": 4 * n,
                "words": 8 * n,
            }
        results[panel] = block
    return results


def summarize(results):
    seeds = sorted(results)
    modes = (*MODES, "exact") if "exact" in results[seeds[0]]["stay"] else MODES
    totals = {}
    checks = {}
    for m in (*modes, "meridian"):
        panels = {k: sum(results[s][k][m]["correct"] for s in seeds) for k in PANELS}
        rows = [results[s][k][m] for k in PANELS for s in seeds]
        wins = [sum(results[s][k][m]["correct"] for k in UNSEEN) for s in seeds]
        totals[m] = {
            "by_panel": panels,
            "unseen": wins,
            "unseen_total": sum(wins),
            **{
                key: sum(r[key] for r in rows) / len(rows)
                for key in ("brier", "confidence", "fast_accuracy")
            },
            "refined": sum(r["refined"] for r in rows),
            "calls": sum(r["calls"] for r in rows),
        }
    n = sum(results[s]["stay"]["full"]["words"] for s in seeds)
    for m in (*modes[1:], "meridian"):
        deltas = [
            a - b
            for a, b in zip(totals["full"]["unseen"], totals[m]["unseen"], strict=True)
        ]
        worst = min(
            totals["full"]["by_panel"][k] - totals[m]["by_panel"][k]
            for k in PANELS
            if k != "independent"
        )
        if m == "always":
            ok = (
                sum(deltas) >= -0.01 * 3 * n
                and totals["full"]["refined"] < totals[m]["refined"]
            )
        else:
            ok = min(deltas) > 0
        checks[m] = {
            "delta": deltas,
            "worst_panel": worst,
            "passed": ok and worst >= -0.02 * n,
        }
    return {
        "totals": totals,
        "checks": checks,
        "seeds": seeds,
        "per_panel": n,
        "decision": "REPLICATE"
        if len(seeds) == 3 and all(r["passed"] for r in checks.values())
        else "HOLD",
        "scientifically_complete": False,
    }
