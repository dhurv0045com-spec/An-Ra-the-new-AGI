"""DIA-35. Prune Boolean partial programs by necessary conditions on public data."""

from functools import lru_cache
from itertools import combinations, product
import json
import random
from time import process_time

import numpy as np

from experiments import dia34, dia34b
from experiments.dia03.loom import digest
from experiments.dia33 import FULL, LEAVES, OPS, PAIRS, execute, join
from experiments.dia33b import reverse

PANELS = ("chain", "fork", "split", "stress")
ARMS = ("current", "wide", "distinct", "context")
OFFSETS = {"smoke": 10000, "study": 0, "repeat": 20000}
PATTERNS = [p for p in product(OPS, repeat=4) if len(set(p)) == 3]
STRESS = [p for p in PATTERNS if p[-1] == "^" and len(set(p[:3])) == 3]


def seeds(panel, cohort):
    start = 610000 + 1000 * PANELS.index(panel) + OFFSETS[cohort]
    return list(range(start, start + (4 if cohort == "smoke" else 64)))


def make_target(panel, rng):
    a, b, c, d, e = rng.sample(LEAVES, 5)
    ops = iter(rng.choice(STRESS if panel == "stress" else PATTERNS))
    nodes = []

    def combine(x, y):
        result = join(x, y, next(ops))
        nodes.append(result)
        return result

    left = combine(a, b)
    if panel == "chain":
        combine(combine(combine(left, c), d), e)
    elif panel == "fork":
        combine(combine(left, combine(c, d)), e)
    elif panel in ("split", "stress"):
        combine(combine(left, c), combine(d, e))
    else:
        raise ValueError(panel)
    return tuple(nodes)


@lru_cache(maxsize=1)
def targets():
    taken = set()
    result = {}
    for cohort in OFFSETS:
        for panel in PANELS:
            for seed in seeds(panel, cohort):
                rng = random.Random(seed)
                for _ in range(1000):
                    nodes = make_target(panel, rng)
                    if nodes[-1][2] not in taken:
                        taken.add(nodes[-1][2])
                        result[panel, seed] = nodes
                        break
                else:
                    raise ValueError("function space exhausted")
    return result


def order(seed):
    return random.Random(seed + 5000000).sample(range(256), 256)


def world(panel, seed):
    expr, _, gold = targets()[panel, seed][-1]
    xs = order(seed)
    mask = dia34.bits(xs[:24])
    return expr, gold, mask, mask & gold, xs[24:160], xs[160:]


@lru_cache(maxsize=256)
def residuals(used):
    return tuple(
        sum(c)
        for c in combinations(
            [1 << i for i in range(8) if not used >> i & 1], 5 - used.bit_count()
        )
    )


def contradictions(mask, labels, candidates):
    """Bit j represents a public positive/negative pair. A collision forces an error."""
    if labels & ~mask:
        raise ValueError("private labels")
    pos = [x for x in range(256) if labels >> x & 1]
    neg = [x for x in range(256) if (mask ^ labels) >> x & 1]
    if not pos or not neg:
        return [0] * len(candidates)
    i = np.repeat(pos, len(neg))
    j = np.tile(neg, len(pos))
    delta = i ^ j

    @lru_cache(maxsize=256)
    def agree(rest):
        return int.from_bytes(np.packbits((delta & rest) == 0), "little")

    raw = b"".join(t.to_bytes(32, "little") for _, _, t in candidates)
    tables = np.unpackbits(
        np.frombuffer(raw, dtype=np.uint8).reshape(-1, 32), axis=1, bitorder="little"
    )
    equal = np.packbits(tables[:, i] == tables[:, j], axis=1)
    scores = []
    for row, (_, used, _) in zip(equal, candidates):
        same = int.from_bytes(row.tobytes(), "little")
        scores.append(min((same & agree(rest)).bit_count() for rest in residuals(used)))
    return scores


def search(mask, labels, arm):
    """Only the public transcript enters search. Return traces for the external judge."""
    if arm not in ARMS or not 0 < mask <= FULL or labels & ~mask:
        raise ValueError("invalid search input")

    def rank(node):
        expr, _, table = node
        gates = len(expr) // 2
        return 2 * ((table & mask) ^ labels).bit_count() + gates, gates, expr

    pools = {2: PAIRS.copy(), 3: [], 4: [], 5: []}
    selected = {}
    width = 16 if arm == "current" else 32
    for size in (2, 3, 4):
        candidates = sorted(pools[size], key=rank)
        if arm in ("distinct", "context"):
            unique = {}
            for node in candidates:
                unique.setdefault(node[2], node)
            candidates = list(unique.values())
        if arm == "context":
            costs = contradictions(mask, labels, candidates)
            candidates = [
                node
                for _, node in sorted(zip(costs, candidates), key=lambda pair: pair[0])
            ]
        beam = candidates[:width]
        if len(beam) != width:
            raise ValueError("incomplete beam")
        selected[size] = {node[2] for node in beam}
        for step, atoms in ((1, LEAVES), (2, PAIRS)):
            if size + step <= 5:
                out = pools[size + step]
                for left in beam:
                    for right in atoms:
                        if not left[1] & right[1]:
                            out.extend(join(left, right, op) for op in OPS)
    forward = min(
        [min(LEAVES, key=rank)] + [min(p, key=rank) for p in pools.values()], key=rank
    )
    n = len(LEAVES) + sum(map(len, pools.values()))
    extra = []
    final, attempts = reverse(mask, labels, forward, collect=extra)
    offered = {size: {t for _, _, t in pool} for size, pool in pools.items()}
    offered[5].update(t for _, u, t in extra if u.bit_count() == 5)
    return forward, final, [n, n + attempts], offered, selected


def transcript(mask, labels, history):
    for q in history:
        x, y = q["x"], q["y"]
        if type(x) is not int or not 0 <= x < 256 or mask >> x & 1 or y not in (0, 1):
            raise ValueError("invalid transcript")
        mask |= 1 << x
        labels |= y << x
    return mask, labels


def judge(result, mask, labels, nodes, test):
    forward, final, counts, offered, selected = result
    expr, _, table = final
    target, _, gold = nodes[-1]
    if any(execute(expr, x) != (table >> x & 1) for x in range(256)):
        raise ValueError("scalar mismatch")

    def key(e, t):
        return (2 * ((t & mask) ^ labels).bit_count() + len(e) // 2, len(e) // 2)

    partial = []
    for _, used, t in nodes[:-1]:
        k = used.bit_count()
        partial.append([k, int(t in offered[k]), int(t in selected[k])])
    return dict(
        program=expr,
        exact=int(table == gold),
        first=bool(not ((table ^ gold) >> test[0] & 1)),
        correct=96 - ((table ^ gold) & dia34.bits(test)).bit_count(),
        forward_exact=int(forward[2] == gold),
        proposals=counts,
        partial=partial,
        offered=gold in offered[5],
        better_target=key(target, gold) < key(expr, table),
    )


def trial(panel, seed, times=None):
    target, gold, initial, public, pool, test = world(panel, seed)
    _, committee = dia34.committee(initial, public)

    def answer(x):
        if x not in pool:
            raise ValueError("private input")
        return gold >> x & 1

    history = dia34.acquire("adaptive", committee, pool, answer)
    mask, labels = transcript(initial, public, history)
    nodes = targets()[panel, seed]

    def evaluate(y):
        results = {}
        for arm in ARMS:
            start = process_time()
            result = search(mask, y, arm)
            if times is not None:
                times[arm] += process_time() - start
            results[arm] = judge(result, mask, y, nodes, test)
        if len({tuple(results[m]["proposals"]) for m in ARMS[1:]}) != 1:
            raise ValueError("unequal proposal counts")
        return results

    arms = evaluate(labels)
    noise = evaluate(labels ^ dia34.bits(order(seed)[:2])) if seed % 1000 < 16 else {}
    return dict(
        panel=panel,
        seed=seed,
        target=target,
        mask=hex(mask),
        labels=hex(labels),
        reserved=hex(dia34.bits(test)),
        history=history,
        arms=arms,
        noise=noise,
    )


def causal_probe():
    _, gold, mask, labels, pool, _ = world("split", seeds("split", "smoke")[0])
    _, rules = dia34.committee(mask, labels)

    def ask(change_at):
        asked = []

        def answer(x):
            asked.append(x)
            return (gold >> x & 1) ^ int(len(asked) >= change_at)

        return dia34.acquire("adaptive", rules, pool, answer)

    original = ask(13)
    leak = 0
    sensitivity = 0
    for k in (4, 8):
        altered = ask(k + 1)
        leak += int(original[:k] != altered[:k])
        for arm in ARMS:

            def fit(h):
                return search(*transcript(mask, labels, h), arm)[1][2]

            leak += int(fit(original[:k]) != fit(altered[:k]))
            sensitivity += int(fit(original) != fit(altered))
    return dict(max_future_leak=float(leak > 0), future_sensitivity=sensitivity / 8)


def resume_runner(total_steps, resume_at_step):
    _, gold, mask, labels, pool, _ = world("fork", seeds("fork", "smoke")[0])

    def answer(x):
        return gold >> x & 1

    prior = []
    if resume_at_step is not None:
        prefix, _ = dia34b.session(
            mask, labels, pool, "frozen", answer, stop=resume_at_step
        )
        prior = json.loads(json.dumps(prefix))
    history, _ = dia34b.session(
        mask, labels, pool, "frozen", answer, prior=prior, stop=total_steps
    )
    refits = [search(*transcript(mask, labels, history), arm)[:3] for arm in ARMS]
    return dict(
        weight_hash=digest([history, refits]),
        opt_step=len(history),
        data_cursor=len(history),
        last_loss=(history[-1]["p"] - history[-1]["y"]) ** 2,
    )


def summarize(rows):
    report = {}
    for panel in ("primary", *PANELS):
        group = [r for r in rows if panel == "primary" or r["panel"] == panel]
        n = len(group)
        counts = {}
        for arm in ARMS:
            results = [r["arms"][arm] for r in group]
            totals = {
                k: sum(a[k] for a in results)
                for k in (
                    "exact",
                    "forward_exact",
                    "correct",
                    "offered",
                    "better_target",
                )
            }
            partial = [p for a in results for p in a["partial"]]
            totals["subtrees"] = {
                str(k): [
                    sum(1 for t in partial if t[0] == k),
                    sum(t[1] for t in partial if t[0] == k),
                    sum(t[2] for t in partial if t[0] == k),
                ]
                for k in (2, 3, 4)
            }
            totals["proposals"] = results[0]["proposals"]
            if any(a["proposals"] != totals["proposals"] for a in results):
                raise ValueError("budget drift")
            counts[arm] = totals
        draws = np.random.default_rng(35).integers(n, size=(10000, n))
        paired = {}
        for arm in ARMS[:-1]:
            diff = (
                np.array(
                    [
                        r["arms"]["context"]["exact"] - r["arms"][arm]["exact"]
                        for r in group
                    ]
                )
                * 100
            )
            paired[arm] = dict(
                wins=int((diff > 0).sum()),
                losses=int((diff < 0).sum()),
                mean=float(diff.mean()),
                ci=np.percentile(diff[draws].mean(1), [2.5, 97.5]).tolist(),
                reserved_pp=100
                * (counts["context"]["correct"] - counts[arm]["correct"])
                / (96 * n),
            )
        report[panel] = dict(n=n, counts=counts, paired=paired)
    report["checks"] = {
        arm: report["primary"]["paired"][arm]["ci"][0] > 0
        and all(report[p]["paired"][arm]["reserved_pp"] >= -2 for p in PANELS)
        for arm in ARMS[:-1]
    }
    report["passes"] = report["checks"]["wide"]
    return report


def diagnostics(rows, primary):
    from anra_v5.planthir.discovery_scorecard import (
        compute_iso_quality_cost_to_threshold,
        compute_shortcut_gap,
    )

    noise = [r for r in rows if r["noise"]]
    trajectories = {}
    pairs = []
    for arm in ARMS:
        a = primary["counts"][arm]
        trajectories[arm] = [
            dict(step=step, metrics={"exact": a[key] / len(rows)}, examples_seen=36)
            for step, key in zip(a["proposals"], ("forward_exact", "exact"))
        ]
        pairs.append(
            dict(
                arm_id=arm,
                perturbation_kind="two initial flips",
                standard_acc=sum(r["arms"][arm]["exact"] for r in noise) / len(noise),
                counterfactual_acc=sum(r["noise"][arm]["exact"] for r in noise)
                / len(noise),
            )
        )
    return dict(
        iso_quality=compute_iso_quality_cost_to_threshold(
            trajectories, thresholds={"exact": 0.8}
        ),
        shortcut_gap=compute_shortcut_gap(pairs),
        noise_n=len(noise),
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
        campaign_id="BALAH-DIA35-" + cohort,
        source_commit=source,
        question="Do conditional contradictions improve pruning on mixed compositions?",
        rival="Wider search or eliminating duplicate functions suffices.",
        falsifier="No positive paired lower bound vs Wide or a panel loses over two reserved points.",
        focus=("core", "measurement", "transfer", "decisions"),
        arms=tuple(
            dict(arm_id=m, architecture="symbolic", optimizer="none", recipe=m)
            for m in ARMS
        ),
        blocks=blocks,
        seeds=tuple(s for b in blocks for s in b["seeds"]),
        contrasts=tuple(
            dict(control_arm=m, treatment_arm="context") for m in ARMS[:-1]
        ),
        required_observables=("program", "exact", "correct", "partial", "proposals"),
        interventions=("pruning", "noise", "composition"),
        decision_gates=(
            {"registration": digest((ROOT / "docs/BALAH/DIA35_PLAN.md").read_text())},
        ),
        exposure={"initial": 24, "purchases": 12, "unseen": 96},
    )
    return json.loads(json.dumps(compile_campaign_plan(spec)))
