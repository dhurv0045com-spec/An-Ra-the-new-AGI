"""DIA-38. Track competing symbolic hypotheses through a possible late error."""

from functools import lru_cache
import json
import random
from time import process_time

import numpy as np

from experiments import dia34, dia34b, dia35, dia36, dia37
from experiments.dia03.loom import digest
from experiments.dia33 import FULL, execute

PANELS = dia36.PANELS
ARMS = ("fixed", "last", "active", "review", "guard")
CONDITIONS = ("late", "clean", "mixed")
COMPARISONS = (
    ("guard", "active"),
    ("active", "fixed"),
    ("active", "last"),
    ("review", "active"),
    ("guard", "review"),
)
PROPOSALS = 5420


def seeds(panel, cohort):
    start = 910000 + 1000 * PANELS.index(panel) + dia35.OFFSETS[cohort]
    return list(range(start, start + (4 if cohort == "smoke" else 24)))


@lru_cache(maxsize=1)
def targets():
    excluded = {nodes[-1][2] for nodes in dia35.targets().values()}
    excluded.update(t for _, _, t in dia36.targets().values())
    excluded.update(t for _, _, t in dia37.targets().values())
    return dia36.generate_targets(seeds, excluded)


def world(panel, seed):
    expr, _, gold = targets()[panel, seed]
    xs = dia35.order(seed)
    initial = dia34.bits(xs[:24])
    return expr, gold, initial, gold & initial, xs[24:160], xs[160:]


def corruption(seed):
    block, offset = divmod(seed, 4)
    turn = random.Random(3800000 + block).sample(range(1, 5), 4)[offset]
    early = random.Random(3900000 + seed).randrange(32)
    return turn, early


def fit(mask, labels):
    """No source weighting. Compress equivalent predictions within each public fit."""
    nodes = dia36.proposals(mask, labels, dia37.scorer(mask, labels, 0, "repair"))
    if len(nodes) != PROPOSALS:
        raise ValueError("proposal drift")

    def rank(node):
        expr, _, table = node
        gates = len(expr) // 2
        return 2 * ((table & mask) ^ labels).bit_count() + gates, gates, expr

    ordered = sorted(nodes, key=rank)
    committee = {}
    minimum = {}
    errors = mask.bit_count() + 1
    for node in ordered:
        table = node[2]
        misses = ((table & mask) ^ labels).bit_count()
        if len(committee) < 64:
            committee.setdefault(table, 2 * misses + len(node[0]) // 2)
        if misses < errors:
            errors = misses
            minimum.clear()
        if misses == errors:
            minimum.setdefault(table, node)
    return ordered[0], tuple(committee.items()), tuple(minimum.values())


def choose(survivors, remaining, turn):
    """Allocate a larger vote to a candidate that can still tolerate a mistake."""
    weights = [6 - turn if not error else 1 for _, error in survivors]
    total = sum(weights)

    def minority(x):
        yes = sum(w for w, (node, _) in zip(weights, survivors) if node[2] >> x & 1)
        return min(yes, total - yes)

    if len(survivors) < 2:
        return None
    x = max(remaining, key=minority)
    return x if minority(x) > 0 else None


def session(mask, labels, pool, policy, answer, *, prior=(), stop=4, search=fit):
    """The caller provides 32 observed bits and up to four paid binary replies."""
    pool = list(pool)
    if (
        policy not in ARMS
        or not 0 < mask <= FULL
        or mask.bit_count() != 32
        or labels & ~mask
        or type(stop) is not int
        or not 0 <= len(prior) <= stop <= 4
        or len(pool) < 4
        or any(type(x) is not int or not 0 <= x < 256 or mask >> x & 1 for x in pool)
        or len(pool) != len(set(pool))
    ):
        raise ValueError("invalid interview")
    history = []
    checkpoints = []
    for turn in range(5):
        winner, committee, candidates = search(mask, labels)
        if turn == 0:
            prefix = candidates
            survivors = [(node, 0) for node in prefix]
        unique = len(survivors) == 1
        reviewed, suspect = survivors[0] if unique else (winner, 0)
        checkpoints.append(
            dict(
                ordinary=winner[0],
                reviewed=reviewed[0],
                flag=suspect,
                remaining=len(survivors),
            )
        )
        if turn == stop:
            break
        fixed = policy == "fixed" or (policy == "last" and turn < 3)
        x = pool[0] if fixed else None
        if policy == "guard":
            x = choose(survivors, pool, turn + 1)
        if x is None:
            x = dia34b.next_query(committee, pool, "frozen", turn + 1)["x"]
        if turn < len(prior):
            q = prior[turn]
            if not isinstance(q, dict) or q.get("x") != x or "y" not in q:
                raise ValueError("saved question drift")
            y = q["y"]
        else:
            y = answer(x)
        if type(y) is not int or y not in (0, 1):
            raise ValueError("invalid teacher answer")
        history.append(dict(x=x, y=y))
        survivors = [
            (node, error if (node[2] >> x & 1) == y else turn + 1)
            for node, error in survivors
            if not error or (node[2] >> x & 1) == y
        ]
        mask |= 1 << x
        labels |= y << x
        pool.remove(x)
    return history, checkpoints, prefix


@lru_cache(maxsize=4096)
def scalar(expr):
    return dia34.bits(x for x in range(256) if execute(expr, x))


def judge(session_result, policy, gold, test, flipped):
    history, points, prefix = session_result
    review = policy in ("review", "guard")
    key = "reviewed" if review else "ordinary"
    programs = [p[key] for p in points]
    predictions = [scalar(expr) for expr in programs]
    curve = [int(t == gold) for t in predictions]
    flags = [p["flag"] if review else 0 for p in points]
    final = predictions[-1]
    return dict(
        program=programs[-1],
        exact=curve[-1],
        curve=curve,
        programs=programs,
        flags=flags,
        history=history,
        survivors=[p["remaining"] for p in points],
        prefix_hit=int(any(t == gold for _, _, t in prefix)),
        flag=flags[-1],
        localized=int(bool(flipped) and flags[-1] == flipped),
        false_flag=int(bool(flags[-1]) and flags[-1] != flipped),
        changed=int(bool(flipped) and predictions[flipped] != final),
        eligible=int(0 < flipped < 4 and not curve[flipped]),
        recovered=int(0 < flipped < 4 and not curve[flipped] and curve[-1]),
        first=not bool((final ^ gold) >> test[0] & 1),
        correct=96 - ((final ^ gold) & dia34.bits(test)).bit_count(),
        proposals=len(points) * PROPOSALS,
    )


def trial(panel, seed, times=None):
    expr, _, gold = targets()[panel, seed]
    xs = dia35.order(seed)
    mask = dia34.bits(xs[:32])
    turn, early = corruption(seed)
    start = process_time()
    cached = lru_cache(maxsize=64)(fit)
    cases = {}
    for condition in CONDITIONS:
        labels = (mask & gold) ^ (1 << xs[early] if condition == "mixed" else 0)
        flipped = turn if condition != "clean" else 0
        results = {}
        for policy in ARMS:
            if policy == "review":
                continue
            asked = []

            def buy(x):
                if x not in xs[32:160] or x in asked:
                    raise ValueError("unauthorized purchase")
                asked.append(x)
                return (gold >> x & 1) ^ int(len(asked) == flipped)

            output = session(mask, labels, xs[32:160], policy, buy, search=cached)
            if len(asked) != 4:
                raise ValueError("missing purchase")
            if policy == "active":
                results["review"] = judge(output, "review", gold, xs[160:], flipped)
            results[policy] = judge(output, policy, gold, xs[160:], flipped)
        cases[condition] = dict(labels=hex(labels), flip=flipped, outcomes=results)
    if times is not None:
        times["world_cpu"] = times.get("world_cpu", 0.0) + process_time() - start
    return dict(
        seed=seed,
        panel=panel,
        target=expr,
        mask=hex(mask),
        reserved=hex(dia34.bits(xs[160:])),
        cases=cases,
        arms=cases["late"]["outcomes"],
        fits=cached.cache_info().misses,
    )


def fixture():
    panel = "five"
    seed = seeds(panel, "smoke")[0]
    _, gold, _, _, _, _ = world(panel, seed)
    return dia35.order(seed), gold


def causal_probe():
    xs, gold = fixture()
    mask = dia34.bits(xs[:32])
    cached = lru_cache(maxsize=128)(fit)

    def probe(policy, k):
        seen = []

        def answer(x):
            seen.append(x)
            return (gold >> x & 1) ^ int(len(seen) >= k)

        return session(mask, gold & mask, xs[32:160], policy, answer, search=cached)

    leaks = changed = 0
    for policy in ARMS:
        h, points, _ = probe(policy, 5)
        for k in range(1, 5):
            other, trace, _ = probe(policy, k)
            leaks += int(
                points[:k] != trace[:k]
                or h[: k - 1] != other[: k - 1]
                or h[k - 1]["x"] != other[k - 1]["x"]
            )
            changed += int(points[k:] != trace[k:])
    return dict(
        max_future_leak=float(leaks > 0), future_sensitivity=changed / (4 * len(ARMS))
    )


def resume_runner(total_steps, resume_at_step):
    if total_steps != 12:
        raise ValueError("fixed 12 purchases")
    xs, gold = fixture()
    states = {}
    for policy in ARMS:
        calls = []

        def buy(x):
            calls.append(x)
            return (gold >> x & 1) ^ int(len(calls) == 10)

        h = []
        for x in xs[24:32]:
            h.append(dict(x=x, y=buy(x)))
            if resume_at_step == len(h):
                h = json.loads(json.dumps(h))
        initial = dia34.bits(xs[:24])
        mask, labels = dia35.transcript(initial, gold & initial, h)
        prior = []
        if resume_at_step and resume_at_step > 8:
            saved = session(
                mask, labels, xs[32:160], policy, buy, stop=resume_at_step - 8
            )
            prior = json.loads(json.dumps(saved[0]))
        out = session(mask, labels, xs[32:160], policy, buy, prior=prior)
        if len(calls) != 12 or len(set(calls)) != 12:
            raise ValueError("resume purchases")
        states[policy] = [h, out]
    return dict(weight_hash=digest(states), opt_step=len(calls), data_cursor=len(calls))


def summarize(rows):
    report = {}
    for panel in ("primary", *PANELS):
        group = [r for r in rows if panel == "primary" or r["panel"] == panel]
        n = len(group)
        draws = np.random.default_rng(38).integers(n, size=(10000, n))
        report[panel] = dict(n=n)
        for condition in CONDITIONS:
            data = [r["cases"][condition] for r in group]
            counts = {}
            for arm in ARMS:
                values = [d["outcomes"][arm] for d in data]
                stats = {
                    key: sum(v[key] for v in values)
                    for key in (
                        "exact",
                        "correct",
                        "prefix_hit",
                        "localized",
                        "false_flag",
                        "changed",
                        "eligible",
                        "recovered",
                    )
                }
                stats["curve"] = [sum(v["curve"][k] for v in values) for k in range(5)]
                if condition != "clean":
                    stats["per_turn"] = {
                        str(k): sum(
                            d["outcomes"][arm]["exact"] for d in data if d["flip"] == k
                        )
                        for k in range(1, 5)
                    }
                counts[arm] = stats
            paired = {}
            for a, b in COMPARISONS:
                diff = (
                    np.array(
                        [
                            d["outcomes"][a]["exact"] - d["outcomes"][b]["exact"]
                            for d in data
                        ]
                    )
                    * 100
                )
                paired[a + "_vs_" + b] = dict(
                    wins=int((diff > 0).sum()),
                    losses=int((diff < 0).sum()),
                    mean=float(diff.mean()),
                    ci=np.percentile(diff[draws].mean(1), [2.5, 97.5]).tolist(),
                    reserved_pp=100
                    * (counts[a]["correct"] - counts[b]["correct"])
                    / (96 * n),
                )
            report[panel][condition] = dict(counts=counts, paired=paired)
    report["checks"] = {
        key: value["ci"][0] > 0
        and all(
            report[p][t]["paired"][key]["reserved_pp"] >= -2
            for p in PANELS
            for t in CONDITIONS
        )
        for key, value in report["primary"]["late"]["paired"].items()
    }
    report["passes"] = report["checks"]["guard_vs_active"]
    report["work"] = dict(
        actual_fits=sum(r["fits"] for r in rows),
        logical_fits=len(rows) * len(CONDITIONS) * len(ARMS) * 5,
        proposals_per_interview=5 * PROPOSALS,
    )
    return report


def diagnostics(rows, primary):
    from anra_v5.planthir.discovery_scorecard import (
        compute_iso_quality_cost_to_threshold,
        compute_shortcut_gap,
    )

    quality = {}
    gaps = {}
    for condition in CONDITIONS:
        trajectories = {
            a: [
                dict(
                    step=32 + i, examples_seen=32 + i, metrics={"exact": v / len(rows)}
                )
                for i, v in enumerate(primary[condition]["counts"][a]["curve"])
            ]
            for a in ARMS
        }
        quality[condition] = compute_iso_quality_cost_to_threshold(
            trajectories, thresholds={"exact": 0.8}
        )
        if condition != "clean":
            gaps[condition] = compute_shortcut_gap(
                [
                    dict(
                        arm_id=a,
                        standard_acc=primary["clean"]["counts"][a]["exact"] / len(rows),
                        counterfactual_acc=primary[condition]["counts"][a]["exact"]
                        / len(rows),
                        perturbation_kind=condition,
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
        campaign_id="BALAH-DIA38-" + cohort,
        source_commit=source,
        question="Can checking surviving rules repair a late contradiction?",
        rival="Ordinary adaptive refitting suffices.",
        falsifier="No positive paired lower bound vs Active or a panel loses over two reserved points.",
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
            "localized",
            "proposals",
        ),
        interventions=("late", "mixed", "review"),
        decision_gates=(
            {"registration": digest((ROOT / "docs/BALAH/DIA38_PLAN.md").read_text())},
        ),
        exposure={"initial": 24, "purchases": 12, "unseen": 96},
    )
    return json.loads(json.dumps(compile_campaign_plan(spec)))
