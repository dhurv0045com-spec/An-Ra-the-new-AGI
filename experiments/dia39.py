"""DIA-39. A decision about verification after 35 observations, before any last answer."""

from dataclasses import dataclass
from functools import lru_cache
import json
import random
from time import process_time

import numpy as np

from experiments import dia34, dia34b, dia35, dia36, dia37, dia38
from experiments.dia03.loom import digest

PANELS = dia38.PANELS
CONDITIONS = dia38.CONDITIONS
ARMS = ("split", "isolate", "random", "repeat", "hold", "guard")
MATCHED = ("split", "random", "repeat")
VERIFIERS = ("reliable", "independent", "echo")
PROPOSALS = dia38.PROPOSALS


def seeds(panel, cohort):
    start = 1010000 + 1000 * PANELS.index(panel) + dia35.OFFSETS[cohort]
    return list(range(start, start + (3 if cohort == "smoke" else 36)))


@lru_cache(maxsize=1)
def targets():
    used = {nodes[-1][2] for nodes in dia35.targets().values()}
    for study in (dia36, dia37, dia38):
        used.update(t for _, _, t in study.targets().values())
    return dia36.generate_targets(seeds, used)


def world(panel, seed):
    expr, _, gold = targets()[panel, seed]
    xs = dia35.order(seed)
    mask = dia34.bits(xs[:24])
    return expr, gold, mask, gold & mask, xs[24:160], xs[160:]


def corruption(seed):
    offset = seed % 1000 % 3
    turn = random.Random(4900000 + seed - offset).sample(range(1, 4), 3)[offset]
    early = random.Random(f"DIA39/early/{seed}").randrange(32)
    return turn, early


@dataclass(frozen=True)
class Decision:
    """A committed action. No final label, teacher or true program is available."""

    incumbent: str
    history: tuple
    survivors: tuple
    flag: int
    remaining: tuple
    mask: int
    labels: int
    committee: tuple


def prepare(mask, labels, pool, answer, *, prior=(), search=dia38.fit):
    """Run the same Guard interview for all arms through observation 35."""
    pool = tuple(pool)
    # The final committee also drives the fallback in the original Guard policy.
    cached = lru_cache(maxsize=4)(search)
    h, points, candidates = dia38.session(
        mask, labels, pool, "guard", answer, prior=prior, stop=3, search=cached
    )
    m, y = dia35.transcript(mask, labels, h)
    recent = tuple((q["x"], q["y"]) for q in h)
    survivors = []
    for node in candidates:
        wrong = [
            i for i, (x, value) in enumerate(recent, 1) if (node[2] >> x & 1) != value
        ]
        if len(wrong) <= 1:
            survivors.append((node, wrong[0] if wrong else 0))
    point = points[-1]
    if point["remaining"] != len(survivors):
        raise ValueError("survivor drift")
    return Decision(
        point["reviewed"],
        recent,
        tuple(survivors),
        point["flag"],
        tuple(x for x in pool if not m >> x & 1),
        m,
        y,
        cached(m, y)[1],
    )


def select(state, arm):
    if arm not in ARMS:
        raise ValueError("unknown policy")
    if arm == "guard":
        x = dia38.choose(state.survivors, state.remaining, 4)
        if x is None:
            x = dia34b.next_query(state.committee, state.remaining, "frozen", 4)["x"]
        return x
    nodes = [node for node, _ in state.survivors]
    n = len(nodes)
    if arm == "hold" or n < 2:
        return None

    def minority(x):
        ones = sum(node[2] >> x & 1 for node in nodes)
        return min(n - ones, ones)

    def alternatives(x):
        groups = [[], []]
        for node in nodes:
            groups[node[2] >> x & 1].append(node[2])
        incumbent = dia38.scalar(state.incumbent)
        return sum(len(g) == 1 and g[0] != incumbent for g in groups)

    if arm == "isolate":
        x = max(state.remaining, key=alternatives)
        return x if alternatives(x) else None
    best = max(state.remaining, key=minority)
    if not minority(best):
        return None
    if arm == "repeat":
        return max((x for x, _ in state.history), key=minority)
    return best if arm == "split" else state.remaining[0]


def resolve(state, arm, x, y, *, search=dia38.fit):
    """Consume only the selected reply. A repeat is never written over its original."""
    if x is None:
        if y is not None:
            raise ValueError("answer on a stopped interview")
        return state.incumbent
    if type(y) is not int or y not in (0, 1):
        raise ValueError("binary answer required")
    if arm == "guard":
        winner, _, _ = search(state.mask | (1 << x), state.labels | (y << x))
        kept = [
            node for node, err in state.survivors if not err or node[2] >> x & 1 == y
        ]
        return kept[0][0] if len(kept) == 1 else winner[0]
    kept = [node for node, _ in state.survivors if node[2] >> x & 1 == y]
    return kept[0][0] if len(kept) == 1 else state.incumbent


def finish(state, arm, answer, *, search=dia38.fit):
    x = select(state, arm)
    y = answer(x) if x is not None else None
    return dict(x=x, y=y, program=resolve(state, arm, x, y, search=search))


def evaluate(state, arm, gold, reserved, first, search):
    # Fork after selection. Each branch receives just one bit (none after stopping).
    x = select(state, arm)
    before = dia38.scalar(state.incumbent)

    def branch(bit):
        program = resolve(state, arm, x, bit, search=search)
        table = dia38.scalar(program)
        wrong = table ^ gold
        return dict(
            program=program,
            exact=int(wrong == 0),
            correct=96 - (wrong & reserved).bit_count(),
            first=not bool(wrong >> first & 1),
            changed=int(table != before),
        )

    true_bit = None if x is None else gold >> x & 1
    good = branch(true_bit)
    bad = good if x is None else branch(true_bit ^ 1)
    echo = dict(state.history).get(x)
    return dict(
        x=x,
        truth=true_bit,
        echo=echo,
        good=good,
        bad=bad,
        fits=4 + int(arm == "guard"),
        labels=35 + int(x is not None),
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
    for condition in CONDITIONS:
        flip = 0 if condition == "clean" else turn
        labels = (gold & mask) ^ (1 << xs[early] if condition == "mixed" else 0)
        calls = []

        def teacher(x):
            if x not in xs[32:160] or x in calls or len(calls) >= 3:
                raise ValueError("invalid prefix purchase")
            calls.append(x)
            return (gold >> x & 1) ^ int(len(calls) == flip)

        state = prepare(mask, labels, xs[32:160], teacher, search=cached)
        outcomes = {
            a: evaluate(state, a, gold, reserved, xs[160], cached) for a in ARMS
        }
        if len({outcomes[a]["labels"] for a in MATCHED}) != 1:
            raise ValueError("unmatched query gate")
        cases[condition] = dict(
            labels=hex(labels),
            flip=flip,
            history=[list(q) for q in state.history],
            survivors=len(state.survivors),
            flag=state.flag,
            incumbent=state.incumbent,
            outcomes=outcomes,
        )
    if times is not None:
        times["cpu_seconds"] = times.get("cpu_seconds", 0.0) + process_time() - start
    return dict(
        panel=panel,
        seed=seed,
        target=expr,
        mask=hex(mask),
        reserved=hex(reserved),
        cases=cases,
        fits=cached.cache_info().misses,
        arms={arm: v["good"] for arm, v in cases["late"]["outcomes"].items()},
    )


def fixture():
    seed = seeds("six", "smoke")[0]
    return dia35.order(seed), targets()["six", seed][2]


def causal_probe():
    xs, gold = fixture()
    mask = dia34.bits(xs[:32])
    cached = lru_cache(maxsize=64)(dia38.fit)

    def replay(change):
        calls = []

        def teacher(x):
            calls.append(x)
            return (gold >> x & 1) ^ int(len(calls) >= change)

        state = prepare(mask, gold & mask, xs[32:160], teacher, search=cached)
        return state

    base = replay(5)
    leaks = changed = 0
    for k in range(1, 4):
        altered = replay(k)
        leaks += int(
            base.history[: k - 1] != altered.history[: k - 1]
            or base.history[k - 1][0] != altered.history[k - 1][0]
        )
    for a in ARMS:
        v = finish(base, a, lambda x: 0, search=cached)
        w = finish(base, a, lambda x: 1, search=cached)
        leaks += int(v["x"] != w["x"])
        changed += int(v["program"] != w["program"])
    return dict(
        max_future_leak=float(leaks > 0), future_sensitivity=changed / len(ARMS)
    )


def resume_runner(total_steps, resume_at_step):
    if total_steps != 12:
        raise ValueError("12 purchase ceiling required")
    xs, gold = fixture()
    states = {}
    paid = 0
    for arm in ARMS:
        calls = []

        def ask(x):
            calls.append(x)
            return (gold >> x & 1) ^ int(len(calls) == 10)

        h = []
        for x in xs[24:32]:
            h.append(dict(x=x, y=ask(x)))
            if len(h) == resume_at_step:
                h = json.loads(json.dumps(h))
        m, y = dia35.transcript(dia34.bits(xs[:24]), gold & dia34.bits(xs[:24]), h)
        prior = []
        if resume_at_step and resume_at_step > 8:
            prefix = dia38.session(
                m, y, xs[32:160], "guard", ask, stop=resume_at_step - 8
            )[0]
            prior = json.loads(json.dumps(prefix))
        state = prepare(m, y, xs[32:160], ask, prior=prior)
        decision = finish(state, arm, ask)
        if len(calls) != 11 + int(decision["x"] is not None):
            raise ValueError("duplicate or missing reply")
        paid += len(calls)
        states[arm] = [h, state.history, state.incumbent, state.flag, decision]
    return dict(weight_hash=digest(states), opt_step=paid, data_cursor=paid)


def bad_probability(outcome, regime):
    if regime not in VERIFIERS:
        raise ValueError("unknown verifier")
    if regime == "reliable" or outcome["x"] is None:
        return 0.0
    if regime == "echo" and outcome["echo"] is not None:
        return float(outcome["truth"] != outcome["echo"])
    return 0.25


def expected(outcome, regime, key):
    p = bad_probability(outcome, regime)
    return (1 - p) * outcome["good"][key] + p * outcome["bad"][key]


def aggregate(cases):
    count = len(cases)
    stats = dict(
        n=count,
        ambiguous=sum(c["survivors"] > 1 for c in cases),
        empty=sum(c["survivors"] == 0 for c in cases),
        localized=sum(bool(c["flag"]) and c["flag"] == c["flip"] for c in cases),
        missed=sum(bool(c["flip"]) and c["flag"] != c["flip"] for c in cases),
        false_alarm=sum(bool(c["flag"]) and c["flag"] != c["flip"] for c in cases),
    )
    for regime in VERIFIERS:
        scores = {}
        for arm in ARMS:
            outcomes = [c["outcomes"][arm] for c in cases]
            buys = sum(v["x"] is not None for v in outcomes)
            switched = sum(expected(v, regime, "changed") for v in outcomes)
            exact = [expected(v, regime, "exact") for v in outcomes]
            gain = [
                v - c["outcomes"]["hold"]["good"]["exact"] for c, v in zip(cases, exact)
            ]
            correct = sum(expected(v, regime, "correct") for v in outcomes)
            scores[arm] = dict(
                exact=sum(exact),
                correct=correct,
                reserved_acc=correct / (96 * count),
                buys=buys,
                labels=count * 35 + buys,
                fits=sum(v["fits"] for v in outcomes),
                switches=switched,
                wasted=buys - switched,
                repaired=sum(max(0, v) for v in gain),
                damaged=sum(max(0, -v) for v in gain),
            )
        stats[regime] = scores
    return stats


def summarize(rows):
    primary = {t: aggregate([r["cases"][t] for r in rows]) for t in CONDITIONS}
    panels = {
        p: {
            t: aggregate([r["cases"][t] for r in rows if r["panel"] == p])
            for t in CONDITIONS
        }
        for p in PANELS
    }
    n = len(rows)
    boot = np.random.default_rng(39).integers(n, size=(10000, n))
    paired = {}
    for arm in ARMS:
        if arm == "isolate":
            continue
        d = []
        for row in rows:
            v = row["cases"]["late"]["outcomes"]
            d.append(
                expected(v["isolate"], "independent", "exact")
                - expected(v[arm], "independent", "exact")
            )
        lower, upper = np.quantile(np.array(d)[boot].mean(axis=1), [0.025, 0.975])
        delta = {
            f"{p}/{t}/{reg}": 100
            * (stats[reg]["isolate"]["reserved_acc"] - stats[reg][arm]["reserved_acc"])
            for p, section in panels.items()
            for t, stats in section.items()
            for reg in VERIFIERS
        }
        worst = min(delta, key=delta.get)
        no_extra = all(
            section[t]["independent"]["isolate"][key]
            <= section[t]["independent"][arm][key]
            for section in panels.values()
            for t in CONDITIONS
            for key in ("labels", "fits")
        )
        paired[arm] = dict(
            delta_pp=100 * sum(d) / n,
            ci95_pp=[float(lower * 100), float(upper * 100)],
            better=sum(x > 0 for x in d),
            worse=sum(x < 0 for x in d),
            tied=d.count(0.0),
            worst_cell=worst,
            worst_reserved_pp=delta[worst],
            no_extra_cost=no_extra,
            passes=bool(lower > 0 and delta[worst] >= -2 - 1e-10),
        )
    sensitivity = {}
    for t in CONDITIONS:
        sensitivity[t] = {}
        for arm in ARMS:
            good = primary[t]["reliable"][arm]["exact"]
            slope = 4 * (primary[t]["independent"][arm]["exact"] - good)
            sensitivity[t][arm] = [good + p * slope for p in (0, 0.1, 0.25, 0.4, 0.5)]
    return dict(
        primary=primary,
        panels=panels,
        paired=paired,
        independent_error_rates=[0, 0.1, 0.25, 0.4, 0.5],
        expected_exact=sensitivity,
        passes=paired["split"]["passes"],
        distinct_fits=sum(r["fits"] for r in rows),
        logical_fits=sum(
            s["fits"]
            for stats in primary.values()
            for s in stats["independent"].values()
        ),
    )


def diagnostics(rows, primary):
    from anra_v5.planthir.discovery_scorecard import (
        compute_iso_quality_cost_to_threshold,
        compute_shortcut_gap,
    )

    quality = {}
    gaps = {}
    n = len(rows)
    for t in CONDITIONS:
        scores = primary[t]["independent"]
        trajectories = {
            arm: [
                dict(
                    step=35,
                    examples_seen=35,
                    metrics={"exact": scores["hold"]["exact"] / n},
                ),
                dict(
                    step=36,
                    examples_seen=s["labels"] / n,
                    metrics={"exact": s["exact"] / n},
                ),
            ]
            for arm, s in scores.items()
        }
        quality[t] = compute_iso_quality_cost_to_threshold(
            trajectories, thresholds={"exact": 0.8}
        )
        if t != "clean":
            gaps[t] = compute_shortcut_gap(
                [
                    dict(
                        arm_id=a,
                        standard_acc=primary["clean"]["independent"][a]["exact"] / n,
                        counterfactual_acc=scores[a]["exact"] / n,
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
        campaign_id="BALAH-DIA39-" + cohort,
        source_commit=source,
        question="Can a final question isolate a rival under unreliable verification?",
        rival="An even split is sufficient.",
        falsifier="No positive paired lower bound vs Split or a panel loses over two reserved points.",
        focus=("core", "measurement", "transfer", "decisions"),
        arms=tuple(
            dict(arm_id=m, architecture="symbolic", optimizer="none", recipe=m)
            for m in ARMS
        ),
        blocks=blocks,
        seeds=tuple(s for b in blocks for s in b["seeds"]),
        contrasts=tuple(
            dict(control_arm=m, treatment_arm="isolate") for m in ARMS if m != "isolate"
        ),
        required_observables=(
            "program",
            "exact",
            "correct",
            "changed",
        ),
        interventions=("late", "mixed", "verification"),
        decision_gates=(
            {"registration": digest((ROOT / "docs/BALAH/DIA39_PLAN.md").read_text())},
            {
                "correction": digest(
                    (ROOT / "docs/BALAH/DIA39_CORRECTION.md").read_text()
                )
            },
        ),
        exposure={
            "initial": 24,
            "min_purchases": 11,
            "max_purchases": 12,
            "unseen": 96,
        },
    )
    return json.loads(json.dumps(compile_campaign_plan(spec)))
