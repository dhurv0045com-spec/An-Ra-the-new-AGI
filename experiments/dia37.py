"""DIA-37. Test the reliability of observations during partial Boolean rule search."""

from functools import lru_cache
import json
from time import process_time

import numpy as np

from experiments import dia34, dia35, dia36
from experiments.dia03.loom import digest
from experiments.dia33 import FULL

PANELS = dia36.PANELS
ARMS = ("flex", "repair", "trust", "rerank")
CONDITIONS = ("initial", "clean", "purchased")
COMPARISONS = tuple(zip(ARMS[1:], ARMS))
COUNTS = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)


def seeds(panel, cohort):
    return [seed + 100000 for seed in dia36.seeds(panel, cohort)]


@lru_cache(maxsize=1)
def targets():
    excluded = {nodes[-1][2] for nodes in dia35.targets().values()}
    excluded.update(t for _, _, t in dia36.targets().values())
    return dia36.generate_targets(seeds, excluded)


def world(panel, seed):
    expr, _, gold = targets()[panel, seed]
    xs = dia35.order(seed)
    mask = dia34.bits(xs[:24])
    return expr, gold, mask, gold & mask, xs[24:160], xs[160:]


def population(values):
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(values)
    arr = np.ascontiguousarray(values).view(np.uint8).reshape(*values.shape, 8)
    return COUNTS[arr].sum(axis=-1, dtype=np.uint8)


@lru_cache(maxsize=32)
def layout(k, r):
    """Index legal residual feature sets by the inputs already in a subtree."""
    masks = [m for m in range(256) if m.bit_count() == r]
    cells = np.array([[v for v in range(256) if not v & ~m] for m in masks])
    slots = np.zeros((256, sum(not m & ((1 << k) - 1) for m in masks)), dtype=int)
    for used in range(256):
        if used.bit_count() == k:
            slots[used] = [i for i, m in enumerate(masks) if not used & m]
    return np.array(masks), cells, slots


def scorer(mask, labels, purchased, arm):
    """Pack public observations into bits. Each cell has one bit per matching observation."""
    if (
        not 0 < mask <= FULL
        or labels & ~mask
        or purchased & ~mask
        or mask.bit_count() > 64
    ):
        raise ValueError("invalid public observations")
    if arm not in ARMS[:3]:
        raise ValueError("unknown pruning rule")
    xs = np.array([x for x in range(256) if mask >> x & 1])
    bits = np.left_shift(np.uint64(1), np.arange(len(xs), dtype=np.uint64))
    yes = np.array([bool(labels >> int(x) & 1) for x in xs])
    preferred = np.array([bool(purchased >> int(x) & 1) for x in xs])

    def score(nodes):
        k = nodes[0][1].bit_count()
        used = np.fromiter((u for _, u, _ in nodes), dtype=int)
        raw = b"".join(t.to_bytes(32, "little") for _, _, t in nodes)
        predictions = np.unpackbits(
            np.frombuffer(raw, dtype=np.uint8).reshape(-1, 32),
            axis=1,
            bitorder="little",
        )
        output = (predictions[:, xs] @ bits)[:, None, None]
        best = np.full(len(nodes), 100000, dtype=np.int32)
        for size in range(max(4, k), 7):
            residual, cells, index = layout(k, size - k)
            groups = (xs[None, None, :] & residual[:, None, None]) == cells[:, :, None]
            ids = index[used]

            def split(subset):
                packed = groups @ (bits * subset)
                ones = population(packed[ids] & output).astype(np.int16)
                return ones, population(packed)[ids] - ones

            p1, p0 = split(yes)
            n1, n0 = split(~yes)
            if arm == "trust":
                a, b = split(yes & preferred)
                c, d = split(~yes & preferred)
                p1, p0, n1, n0 = p1 + 2 * a, p0 + 2 * b, n1 + 2 * c, n0 + 2 * d
            if arm == "flex":
                cost = p1 * n1 + p0 * n0
            else:
                cost = np.minimum(p1, n1) + np.minimum(p0, n0)
            best = np.minimum(best, 2 * cost.sum(axis=2).min(axis=1) + size)
        return best.tolist()

    return score


def refits(mask, labels, purchased, times=None, rotation=0):
    results = {}
    arms = ARMS[:3]
    for arm in arms[rotation:] + arms[:rotation]:
        start = process_time()
        nodes = dia36.proposals(mask, labels, scorer(mask, labels, purchased, arm))
        if len(nodes) != 5420:
            raise ValueError("proposal count changed")
        tables = {t for _, _, t in nodes}
        results[arm] = (dia36.select(nodes, mask, labels), len(nodes), tables)
        if times is not None:
            times[arm] += process_time() - start
        if arm == "trust":
            start = process_time()
            results["rerank"] = (
                dia36.select(nodes, mask, labels, purchased),
                len(nodes),
                tables,
            )
            if times is not None:
                times["rerank"] += process_time() - start
    return results


def trial(panel, seed, times=None):
    expr, gold, initial, _, pool, test = world(panel, seed)
    purchased = dia34.bits(pool[:12])
    mask = initial | purchased
    labels = mask & gold
    target = targets()[panel, seed]
    cases = {}
    for j, (name, flips) in enumerate(
        (("initial", dia35.order(seed)[:2]), ("clean", []), ("purchased", pool[:2]))
    ):
        y = labels ^ dia34.bits(flips)
        fits = refits(mask, y, purchased, times, (seed + j) % 3)
        cases[name] = dict(
            labels=hex(y),
            outcomes={arm: dia36.judge(fits[arm], target, test) for arm in ARMS},
        )
    return dict(
        panel=panel,
        seed=seed,
        target=expr,
        mask=hex(mask),
        purchased=hex(purchased),
        reserved=hex(dia34.bits(test)),
        cases=cases,
        arms=cases["initial"]["outcomes"],
    )


def timing(times, n):
    allowance = dia36.CPU_ALLOWANCE * n * len(CONDITIONS)
    costs = {**times, "rerank": times["trust"] + times["rerank"]}
    return dict(
        cpu_seconds=times,
        charged=costs,
        budget=allowance,
        passed=all(0 < t <= allowance for t in costs.values()),
    )


def prefix_state(mask, labels, history):
    m, y = dia35.transcript(mask, labels, history)
    fits = refits(m, y, m ^ mask)
    return {
        arm: (node, count, digest(sorted(tables)))
        for arm, (node, count, tables) in fits.items()
    }


def fixture():
    _, gold, mask, labels, pool, _ = world("six", seeds("six", "smoke")[0])
    return mask, labels, [dict(x=x, y=gold >> x & 1) for x in pool[:12]]


def causal_probe():
    mask, labels, h = fixture()
    alternate = [dict(x=q["x"], y=q["y"] ^ int(i >= 6)) for i, q in enumerate(h)]

    def fit(seq, n):
        return prefix_state(mask, labels, seq[:n])

    return dict(
        max_future_leak=float(fit(h, 6) != fit(alternate, 6)),
        future_sensitivity=float(fit(h, 12) != fit(alternate, 12)),
    )


def resume_runner(total_steps, resume_at_step):
    mask, labels, h = fixture()
    h = h[:total_steps]
    if resume_at_step is not None:
        m, y = dia35.transcript(mask, labels, h[:resume_at_step])
        m, y, cursor = json.loads(json.dumps((m, y, resume_at_step)))
        m, y = dia35.transcript(m, y, h[cursor:])
    else:
        m, y = dia35.transcript(mask, labels, h)
    fits = refits(m, y, m ^ mask)
    state = {
        arm: (node, count, digest(sorted(tables)))
        for arm, (node, count, tables) in fits.items()
    }
    return dict(
        weight_hash=digest(state),
        opt_step=len(h),
        data_cursor=(m ^ mask).bit_count(),
        last_loss=((fits["repair"][0][2] & m) ^ y).bit_count() / m.bit_count(),
    )


def summarize(rows):
    report = {}
    for panel in ("primary", *PANELS):
        group = [r for r in rows if panel == "primary" or r["panel"] == panel]
        n = len(group)
        draws = np.random.default_rng(37).integers(n, size=(10000, n))
        report[panel] = dict(n=n)
        for name in CONDITIONS:
            results = [row["cases"][name]["outcomes"] for row in group]
            counts = {
                arm: {
                    key: sum(r[arm][key] for r in results)
                    for key in (
                        "exact",
                        "support_match",
                        "count_match",
                        "correct",
                        "offered",
                    )
                }
                for arm in ARMS
            }
            paired = {}
            for a, b in COMPARISONS:
                delta = np.array([r[a]["exact"] - r[b]["exact"] for r in results]) * 100
                paired[a + "_vs_" + b] = dict(
                    wins=int((delta > 0).sum()),
                    losses=int((delta < 0).sum()),
                    mean=float(delta.mean()),
                    ci=np.percentile(delta[draws].mean(1), [2.5, 97.5]).tolist(),
                    reserved_pp=100
                    * (counts[a]["correct"] - counts[b]["correct"])
                    / (96 * n),
                )
            report[panel][name] = dict(counts=counts, paired=paired)
    report["checks"] = {
        key: value["ci"][0] > 0
        and all(
            report[p][t]["paired"][key]["reserved_pp"] >= -2
            for p in PANELS
            for t in CONDITIONS
        )
        for key, value in report["primary"]["initial"]["paired"].items()
    }
    report["passes"] = report["checks"]["repair_vs_flex"]
    return report


def diagnostics(rows, primary):
    from anra_v5.planthir.discovery_scorecard import (
        compute_iso_quality_cost_to_threshold,
        compute_shortcut_gap,
    )

    trajectories = {}
    gaps = {}
    for arm in ARMS:
        trajectories[arm] = [
            dict(
                step=5420,
                metrics={
                    "exact": primary["initial"]["counts"][arm]["exact"] / len(rows)
                },
                examples_seen=36,
            )
        ]
    for name in ("initial", "purchased"):
        gaps[name] = compute_shortcut_gap(
            [
                dict(
                    arm_id=arm,
                    standard_acc=primary["clean"]["counts"][arm]["exact"] / len(rows),
                    counterfactual_acc=primary[name]["counts"][arm]["exact"]
                    / len(rows),
                    perturbation_kind=name,
                )
                for arm in ARMS
            ]
        )
    return dict(
        iso_quality=compute_iso_quality_cost_to_threshold(
            trajectories, thresholds={"exact": 0.8}
        ),
        shortcut_gap=gaps,
    )


def design(source, cohort):
    from anra_v5.planthir.compiler import CampaignDesignSpec, compile_campaign_plan
    from experiments.dia03.active_campaign import ROOT

    blocks = tuple(
        dict(
            block_id=p, arms=ARMS, updates=36, scale="symbolic", seeds=seeds(p, cohort)
        )
        for p in PANELS
    )
    spec = CampaignDesignSpec(
        campaign_id="BALAH-DIA37-" + cohort,
        source_commit=source,
        question="Do repair counts retain useful partial rules under unreliable observations?",
        rival="A single wrong observation should count once per contradiction.",
        falsifier="No positive paired lower bound vs Flex or a panel loses over two reserved points.",
        focus=("core", "measurement", "transfer", "decisions"),
        arms=tuple(
            dict(arm_id=m, architecture="symbolic", optimizer="none", recipe=m)
            for m in ARMS
        ),
        blocks=blocks,
        seeds=tuple(s for b in blocks for s in b["seeds"]),
        contrasts=tuple(dict(control_arm=m, treatment_arm=a) for a, m in COMPARISONS),
        required_observables=(
            "program",
            "exact",
            "correct",
            "support_match",
            "proposals",
        ),
        interventions=("repairs", "trust", "rerank"),
        decision_gates=(
            {"registration": digest((ROOT / "docs/BALAH/DIA37_PLAN.md").read_text())},
        ),
        exposure={"initial": 24, "purchases": 12, "unseen": 96},
    )
    return json.loads(json.dumps(compile_campaign_plan(spec)))
