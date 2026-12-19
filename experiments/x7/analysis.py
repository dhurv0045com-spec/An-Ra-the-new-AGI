"""Independent, deterministic rescoring and matched-seed comparisons."""

from __future__ import annotations

from collections import defaultdict
from statistics import mean
from .custody import digest


def raw_exact(text, expected):
    text = text.strip()
    if text in ("QUERY", "RETRIEVE", "ABSTAIN"):
        return text == expected
    if not text.startswith("ANSWER:"):
        return False
    arg = text[7:].strip()
    return bool(arg) and "ANSWER:" + arg == expected


def rescore(panel):
    groups = {}
    for row in panel["records"]:
        views = row["outcomes"]
        if len(views) != 4 or len({v["case_id"] for v in views}) != 2:
            raise ValueError("Invalid four-view group")
        targets = defaultdict(list)
        for view in views:
            targets[view["case_id"]].append(view["renderer_id"])
        if any(len(set(v)) != 2 for v in targets.values()):
            raise ValueError("Renderer identity was duplicated")
        v = all(raw_exact(x["raw_text"], x["expected"]) for x in views)
        if v != row["four_view_joint"]:
            raise ValueError("Independent four-view disagreement")
        key = (row["family"], row["pair_group_id"])
        if key in groups:
            raise ValueError("Duplicate world")
        groups[key] = int(v)
    if (
        not groups
        or abs(mean(groups.values()) - panel["four_view_joint"]["rate"]) > 1e-9
    ):
        raise ValueError("Aggregate could not be reproduced")
    return groups


def paired_report(active, control, *, boots=2000):
    """Resample the same worlds for paired treatments and seeds within family."""
    if set(active) != set(control) or not active:
        raise ValueError("Matched seed cohort incomplete")
    seeds = sorted(active)
    a = {s: rescore(active[s]) for s in seeds}
    b = {s: rescore(control[s]) for s in seeds}
    keys = sorted(a[seeds[0]])
    if any(set(a[s]) != set(keys) or set(b[s]) != set(keys) for s in seeds):
        raise ValueError("Unpaired worlds")
    import numpy as np

    rng = np.random.default_rng(20261202)
    diff = np.asarray([[a[s][k] - b[s][k] for k in keys] for s in seeds], dtype=float)
    families = defaultdict(list)
    for i, k in enumerate(keys):
        families[k[0]].append(i)
    samples = []
    for _ in range(boots):
        ss = rng.integers(0, len(seeds), size=len(seeds))
        jj = np.concatenate(
            [rng.choice(cols, len(cols), replace=True) for cols in families.values()]
        )
        samples.append(float(diff[np.ix_(ss, jj)].mean()))
    # Exact paired sign randomization with training seed as unit. Three paired
    # seeds impose a 1/8 one-sided p-value floor, irrespective of world count.
    import itertools

    sd = diff.mean(axis=1)
    permutations = [
        float(np.mean(sd * np.asarray(signs)))
        for signs in itertools.product((-1, 1), repeat=len(seeds))
    ]
    p = sum(v >= float(sd.mean()) - 1e-12 for v in permutations) / len(permutations)
    return dict(
        paired_seed_randomization_p=p,
        seed_deltas=dict(zip(seeds, diff.mean(axis=1).tolist())),
        mean=float(diff.mean()),
        hierarchical_interval=np.quantile(samples, [0.025, 0.975]).tolist(),
        parents_per_seed=len(keys),
        world_digest=digest(keys),
        bootstrap_replicates=boots,
    )


def matched_time_points(s20, s50):
    """Discrete milestone pairs under a 10% compute-time tolerance; no extrapolation."""
    matches = []
    for a, ra in s20.items():
        if not ra["gpu_seconds"]:
            continue
        b, rb = min(
            s50.items(), key=lambda p: abs(p[1]["gpu_seconds"] - ra["gpu_seconds"])
        )
        ratio = rb["gpu_seconds"] / ra["gpu_seconds"]
        if 0.9 <= ratio <= 1.1:
            matches.append(
                dict(
                    steps_s20=int(a),
                    steps_s50=int(b),
                    seconds_ratio=ratio,
                    score_delta=rb["score"] - ra["score"],
                )
            )
    return matches
