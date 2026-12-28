"""DIA-40. Transfer a frozen ranking rule onto a common Guard interview."""

from functools import lru_cache
import json
import random
from time import process_time

import numpy as np

from experiments import dia34, dia35, dia36, dia37, dia38, dia39, dia40_rank as scorer
from experiments.dia03.loom import digest

PANELS = dia39.PANELS
CONDITIONS = dia39.CONDITIONS
ARMS = ("guard", "penalty", "shuffled", "learned")
REGIMES = ("reliable", "independent")
PARAMETERS = len(scorer.FEATURES)


def seeds(panel, cohort):
    return [s + 100000 for s in dia39.seeds(panel, cohort)]


@lru_cache(maxsize=1)
def targets():
    used = {nodes[-1][2] for nodes in dia35.targets().values()}
    for study in (dia36, dia37, dia38, dia39):
        used.update(t for _, _, t in study.targets().values())
    return dia36.generate_targets(seeds, used)


def world(panel, seed):
    expr, _, gold = targets()[panel, seed]
    xs = dia35.order(seed)
    mask = dia34.bits(xs[:24])
    return expr, gold, mask, gold & mask, xs[24:160], xs[160:]


def corruption(seed):
    offset = seed % 1000 % 3
    turn = random.Random(f"DIA40/late/{seed - offset}").sample(range(1, 4), 3)[offset]
    return turn, random.Random(f"DIA40/early/{seed}").randrange(32)


def decide(state, answer, *, search=dia38.fit):
    """Only this function consumes the final public reply for all four arms."""
    result = dia39.finish(state, "guard", answer, search=search)
    prefix = state.mask ^ dia34.bits(x for x, _ in state.history)
    menu = scorer.options(
        prefix,
        state.labels & prefix,
        state.history,
        [node for node, _ in state.survivors],
        state.incumbent,
        result["program"],
        result["x"],
        result["y"],
    )
    return dict(
        x=result["x"], y=result["y"], programs=scorer.rank(menu), options=list(menu[0])
    )


def trial(panel, seed, times=None):
    start = process_time()
    expr, _, gold = targets()[panel, seed]
    xs = dia35.order(seed)
    mask = dia34.bits(xs[:32])
    reserved = dia34.bits(xs[160:])
    turn, early = corruption(seed)
    cached = lru_cache(maxsize=32)(dia38.fit)
    cases = {}
    for t in CONDITIONS:
        flip = 0 if t == "clean" else turn
        labels = (gold & mask) ^ (1 << xs[early] if t == "mixed" else 0)
        calls = []

        def teacher(x):
            if x in calls or x not in xs[32:160] or len(calls) >= 3:
                raise ValueError("invalid prefix")
            calls.append(x)
            return (gold >> x & 1) ^ int(len(calls) == flip)

        state = dia39.prepare(mask, labels, xs[32:160], teacher, search=cached)
        branches = {}
        for name, wrong in (("good", 0), ("bad", 1)):
            branch = decide(state, lambda x: (gold >> x & 1) ^ wrong, search=cached)
            if branch["x"] not in state.remaining:
                raise ValueError("invalid last purchase")
            branch["scores"] = {}
            for a, program in branch["programs"].items():
                diff = dia38.scalar(program) ^ gold
                branch["scores"][a] = dict(
                    program=program,
                    exact=int(diff == 0),
                    correct=96 - (diff & reserved).bit_count(),
                    first=not bool(diff >> xs[160] & 1),
                    changed=int(
                        dia38.scalar(program)
                        != dia38.scalar(branch["programs"]["guard"])
                    ),
                )
            branch["covered"] = int(
                any(dia38.scalar(p) == gold for p in branch["options"])
            )
            branches[name] = branch
        if branches["good"]["x"] != branches["bad"]["x"]:
            raise ValueError("future answer leak")
        cases[t] = dict(
            history=[list(q) for q in state.history],
            labels=hex(labels),
            flip=flip,
            incumbent=state.incumbent,
            **branches,
        )
    if times is not None:
        times["cpu_seconds"] = times.get("cpu_seconds", 0.0) + process_time() - start
    return dict(
        panel=panel,
        seed=seed,
        target=expr,
        cases=cases,
        fits=cached.cache_info().misses,
        arms=cases["late"]["good"]["scores"],
    )


def fixture():
    seed = seeds("six", "smoke")[0]
    return dia35.order(seed), targets()["six", seed][2]


def causal_probe():
    xs, gold = fixture()
    mask = dia34.bits(xs[:32])
    cached = lru_cache(maxsize=64)(dia38.fit)

    def run(start_flip):
        calls = []

        def ask(x):
            calls.append(x)
            return (gold >> x & 1) ^ int(len(calls) >= start_flip)

        state = dia39.prepare(mask, gold & mask, xs[32:160], ask, search=cached)
        result = decide(state, ask, search=cached)
        return calls, result

    calls, base = run(5)
    leaks = changes = 0
    for k in range(1, 5):
        new, altered = run(k)
        leaks += int(new[:k] != calls[:k])
        changes += sum(altered["programs"][a] != base["programs"][a] for a in ARMS)
    return dict(
        max_future_leak=float(leaks > 0), future_sensitivity=changes / (4 * len(ARMS))
    )


def resume_runner(total_steps, resume_at_step):
    if total_steps != 12:
        raise ValueError("12 paid answers")
    xs, gold = fixture()
    calls = []

    def ask(x):
        calls.append(x)
        return (gold >> x & 1) ^ int(len(calls) == 10)

    h = []
    for x in xs[24:32]:
        h.append(dict(x=x, y=ask(x)))
        if len(h) == resume_at_step:
            h = json.loads(json.dumps(h))
    m = dia34.bits(xs[:24])
    m, y = dia35.transcript(m, gold & m, h)
    prior = []
    if resume_at_step and resume_at_step > 8:
        prior = dia38.session(m, y, xs[32:160], "guard", ask, stop=resume_at_step - 8)[
            0
        ]
        prior = json.loads(json.dumps(prior))
    state = dia39.prepare(m, y, xs[32:160], ask, prior=prior)
    decision = decide(state, ask)
    if len(calls) != len(set(calls)) or len(calls) != 12:
        raise ValueError("repurchased reply")
    return dict(
        weight_hash=digest(
            [h, state.history, decision, json.loads(scorer.WEIGHTS.read_bytes())]
        ),
        opt_step=12,
        data_cursor=12,
    )


def expectation(case, regime, arm, key):
    p = 0.25 if regime == "independent" else 0.0
    return sum(
        w * b["scores"][arm][key] for b, w in ((case["good"], 1 - p), (case["bad"], p))
    )


def aggregate(cases):
    results = {"n": len(cases)}
    for reg in REGIMES:
        p = 0.25 if reg == "independent" else 0.0
        stats = {
            "covered": sum(
                (1 - p) * c["good"]["covered"] + p * c["bad"]["covered"] for c in cases
            )
        }
        for a in ARMS:
            totals = {
                key: sum(expectation(c, reg, a, key) for c in cases)
                for key in ("exact", "correct", "changed")
            }
            gains = losses = 0.0
            for case in cases:
                for branch, w in (("good", 1 - p), ("bad", p)):
                    scores = case[branch]["scores"]
                    delta = scores[a]["exact"] - scores["guard"]["exact"]
                    gains += w * max(0, delta)
                    losses += w * max(0, -delta)
            stats[a] = dict(
                **totals,
                repaired=gains,
                damaged=losses,
                reserved_acc=totals["correct"] / (96 * len(cases)),
            )
        results[reg] = stats
    return results


def summarize(rows):
    def summarize_group(group):
        return {t: aggregate([r["cases"][t] for r in group]) for t in CONDITIONS}

    primary = summarize_group(rows)
    panels = {p: summarize_group([r for r in rows if r["panel"] == p]) for p in PANELS}
    n = len(rows)
    boot = np.random.default_rng(40).integers(n, size=(10000, n))
    paired = {}
    for arm in ARMS:
        if arm == "learned":
            continue
        differences = np.array(
            [
                sum(
                    expectation(c, "independent", "learned", "exact")
                    - expectation(c, "independent", arm, "exact")
                    for c in r["cases"].values()
                )
                / 3
                for r in rows
            ]
        )
        ci = np.percentile(100 * differences[boot].mean(axis=1), [2.5, 97.5]).tolist()
        changes = {
            f"{p}/{t}/{reg}": 100
            * (s[reg]["learned"]["reserved_acc"] - s[reg][arm]["reserved_acc"])
            for p, d in panels.items()
            for t, s in d.items()
            for reg in REGIMES
        }
        worst = min(changes, key=changes.get)
        paired[arm] = dict(
            delta_pp=float(100 * differences.mean()),
            ci95_pp=ci,
            worst_cell=worst,
            worst_reserved_pp=changes[worst],
            passes=ci[0] > 0 and changes[worst] >= -2 - 1e-10,
        )
    return dict(
        primary=primary,
        panels=panels,
        paired=paired,
        passes=all(s["passes"] for s in paired.values()),
        distinct_fits=sum(r["fits"] for r in rows),
        logical_fits=n * len(ARMS) * len(CONDITIONS) * 5,
        calibration=digest(json.loads(scorer.WEIGHTS.read_bytes())),
    )


def diagnostics(rows, primary):
    from anra_v5.planthir.discovery_scorecard import (
        compute_iso_quality_cost_to_threshold,
        compute_shortcut_gap,
    )

    n = len(rows)
    quality = {}
    gaps = {}
    for t, stats in primary.items():
        scores = {a: stats["independent"][a]["exact"] / n for a in ARMS}
        quality[t] = compute_iso_quality_cost_to_threshold(
            {
                a: [dict(step=36, examples_seen=36, metrics={"exact": v})]
                for a, v in scores.items()
            },
            thresholds={"exact": 0.8},
        )
        if t != "clean":
            gaps[t] = compute_shortcut_gap(
                [
                    dict(
                        arm_id=a,
                        standard_acc=primary["clean"]["independent"][a]["exact"] / n,
                        counterfactual_acc=scores[a],
                        perturbation_kind=t,
                    )
                    for a in ARMS
                ]
            )
    return dict(iso_quality=quality, shortcut_gap=gaps)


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
        campaign_id="BALAH-DIA40-" + cohort,
        source_commit=source,
        question="Do old corrections improve selection of a rule on new worlds?",
        rival="The same changes follow from arbitrary supervision or an equal penalty for each mistake.",
        falsifier="Any non-positive lower bound or reserved regression over two points.",
        focus=("core", "measurement", "transfer", "decisions"),
        arms=tuple(
            dict(arm_id=m, architecture="symbolic", optimizer="none", recipe=m)
            for m in ARMS
        ),
        blocks=blocks,
        seeds=tuple(s for b in blocks for s in b["seeds"]),
        contrasts=tuple(
            dict(control_arm=m, treatment_arm="learned") for m in ARMS if m != "learned"
        ),
        required_observables=("program", "exact", "correct", "changed"),
        interventions=("late", "mixed", "shuffled"),
        decision_gates=(
            {"registration": digest((ROOT / "docs/BALAH/DIA40_PLAN.md").read_text())},
            {"calibration": digest(json.loads(scorer.WEIGHTS.read_bytes()))},
        ),
        exposure={"initial": 24, "purchases": 12, "unseen": 96},
    )
    return json.loads(json.dumps(compile_campaign_plan(spec)))
