"""Single-factor comparisons. Keep model families and evaluation panels separate."""
from itertools import combinations

from .plan import LEGACY, JOBS, SEEDS


def effects(records):
    arms, result = {}, []
    for j in JOBS:
        if j.id in records:
            arm = (j.stage, j.mode, j.schedule, j.paired)
            arms.setdefault(arm, {})[j.seed] = records[j.id]["metrics"]
    for a, b in combinations(arms, 2):
        if a[0] != b[0] or (a[1] in LEGACY) != (b[1] in LEGACY):
            continue
        diff = [i for i in range(1, 4) if a[i] != b[i]]
        if len(diff) != 1 or any(set(arms[k]) != set(SEEDS) for k in (a, b)):
            continue
        # Orient every reported contrast as intervention minus reference.
        order = ("old", "remove", "detach", "raw", "cents", "free", "full")
        if diff == [1] and order.index(b[1]) < order.index(a[1]):
            a, b = b, a
        rows = {}
        for s in SEEDS:
            x, y = arms[b][s], arms[a][s]
            if [r["parent"] for r in x["rows"]] != [r["parent"] for r in y["rows"]]:
                raise ValueError("Comparison worlds differ")
            delta = {key: x[key]-y[key] for key in x if type(x[key]) in (float, int)}
            for key, val in x.get("diagnostics", {}).items():
                if type(val) in (float, int):
                    delta[key] = val - y["diagnostics"][key]
            for key, val in x.get("diagnostics", {}).get("normalized_area", {}).items():
                delta["area_"+key] = val - y["diagnostics"]["normalized_area"][key]
            rows[str(s)] = delta
        means = {k: sum(d[k] for d in rows.values())/len(rows) for k in delta}
        result.append(dict(factor=["stage", "readout", "schedule", "paired_loss"][diff[0]],
                           reference=list(a), intervention=list(b), by_seed=rows, mean=means))
    return result
