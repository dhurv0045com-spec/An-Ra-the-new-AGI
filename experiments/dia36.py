"""DIA-36. Infer read-once mixed rules without access to the target input count."""

from functools import lru_cache
from itertools import combinations, product
import json
import random
from time import process_time

import numpy as np

from experiments import dia34, dia34b, dia35
from experiments.dia03.loom import digest
from experiments.dia33 import FULL, LEAVES, OPS, PAIRS, execute, join

PANELS = ("four", "five", "six")
SIZES = (4, 5, 6)
ARMS = ("five", "six", "flex", "last")
COMPARISONS = (("flex", "five"), ("flex", "six"), ("last", "flex"))
CPU_ALLOWANCE = 0.25


def seeds(panel, cohort):
    start = 710000 + 1000 * PANELS.index(panel) + dia35.OFFSETS[cohort]
    return list(range(start, start + (4 if cohort == "smoke" else 32)))


@lru_cache(maxsize=1)
def targets():
    seen = {nodes[-1][2] for nodes in dia35.targets().values()}
    return generate_targets(seeds, seen)


def generate_targets(seed_list, excluded):
    seen = set(excluded)
    result = {}
    for cohort in dia35.OFFSETS:
        for panel, n in zip(PANELS, SIZES):
            patterns = [p for p in product(OPS, repeat=n - 1) if len(set(p)) == 3]
            for seed in seed_list(panel, cohort):
                rng = random.Random(seed)
                for _ in range(1000):
                    leaves = rng.sample(LEAVES, n)
                    ops = iter(rng.choice(patterns))
                    node = leaves[0]
                    for leaf in leaves[1 : n - 2 if seed % 2 else n]:
                        node = join(node, leaf, next(ops))
                    if seed % 2:
                        right = join(leaves[-2], leaves[-1], next(ops))
                        node = join(node, right, next(ops))
                    if node[2] not in seen:
                        result[panel, seed] = node
                        seen.add(node[2])
                        break
                else:
                    raise ValueError("duplicate targets")
    return result


def world(panel, seed):
    expr, _, gold = targets()[panel, seed]
    xs = dia35.order(seed)
    mask = dia34.bits(xs[:24])
    return expr, gold, mask, mask & gold, xs[24:160], xs[160:]


@lru_cache(maxsize=256)
def complements(used):
    unused = [bit for _, bit, _ in LEAVES if not bit & used]
    return tuple(
        tuple(sum(c) for c in combinations(unused, max(0, n - used.bit_count())))
        for n in SIZES
    )


def pair_scorer(mask, labels):
    """Index every positive/negative pair once for all partial-rule sizes."""
    if not 0 < mask <= FULL or labels & ~mask:
        raise ValueError("invalid observations")
    pos = [x for x in range(256) if labels >> x & 1]
    neg = [x for x in range(256) if (mask ^ labels) >> x & 1]
    i = np.repeat(np.asarray(pos, dtype=int), len(neg))
    j = np.tile(np.asarray(neg, dtype=int), len(pos))
    delta = i ^ j

    @lru_cache(maxsize=256)
    def agree(rest):
        return int.from_bytes(np.packbits((delta & rest) == 0), "little")

    @lru_cache(maxsize=256)
    def groups(used):
        return tuple(tuple(agree(r) for r in rs) for rs in complements(used))

    def score(nodes):
        raw = b"".join(t.to_bytes(32, "little") for _, _, t in nodes)
        tables = np.unpackbits(
            np.frombuffer(raw, dtype=np.uint8).reshape(-1, 32),
            axis=1,
            bitorder="little",
        )
        equal = np.packbits(tables[:, i] == tables[:, j], axis=1)
        out = []
        for row, (_, used, _) in zip(equal, nodes):
            same = int.from_bytes(row.tobytes(), "little")
            a, b, c = [
                min((same & m).bit_count() for m in group) for group in groups(used)
            ]
            flex = min(
                (2 * a + 4, 2 * b + 5, 2 * c + 6)[max(0, used.bit_count() - 4) :]
            )
            out.append((b, c, flex))
        return out

    return score


def search(mask, labels, arm="flex"):
    """The learner only receives public observations and a fixed selection policy."""
    policy = ARMS[:3].index(arm)
    score = pair_scorer(mask, labels)

    nodes = proposals(
        mask, labels, lambda candidates: [s[policy] for s in score(candidates)]
    )
    return select(nodes, mask, labels), len(nodes), {t for _, _, t in nodes}


def select(nodes, mask, labels, preferred=0):
    def rank(node):
        expr, _, table = node
        errors = (table & mask) ^ labels
        weighted = errors.bit_count() + 2 * (errors & preferred).bit_count()
        gates = len(expr) // 2
        return 2 * weighted + gates, gates, expr

    return min(nodes, key=rank)


def proposals(mask, labels, score):
    """Generate a width-16 beam, using the supplied partial-rule scores."""

    def rank(node):
        expr, _, table = node
        gates = len(expr) // 2
        return 2 * ((table & mask) ^ labels).bit_count() + gates, gates, expr

    pools = {k: [] for k in range(2, 7)}
    pools[2].extend(PAIRS)
    for size in range(2, 6):
        unique = {}
        for node in sorted(pools[size], key=rank):
            unique.setdefault(node[2], node)
        candidates = list(unique.values())
        scores = score(candidates)
        beam = sorted(range(len(candidates)), key=lambda i: scores[i])[:16]
        if len(beam) != 16:
            raise ValueError("short beam")
        for step, atoms in ((1, LEAVES), (2, PAIRS)):
            if size + step <= 6:
                out = pools[size + step]
                for idx in beam:
                    left = candidates[idx]
                    for right in atoms:
                        if not left[1] & right[1]:
                            for op in OPS:
                                out.append(join(left, right, op))
    return LEAVES + [node for p in pools.values() for node in p]


def choose(mask, labels, pool, fallback):
    if (
        not pool
        or fallback not in pool
        or len(set(pool)) != len(pool)
        or any(type(x) is not int or not 0 <= x < 256 or mask >> x & 1 for x in pool)
    ):
        raise ValueError("invalid purchase pool")
    _, count, tables = search(mask, labels)
    consistent = [t for t in tables if t & mask == labels]

    def minority(x):
        ones = sum(t >> x & 1 for t in consistent)
        return min(ones, len(consistent) - ones)

    x = max(pool, key=minority)
    split = minority(x)
    return dict(
        x=x if split else fallback,
        consistent=len(consistent),
        minority=split,
        proposals=count,
    )


def interview(mask, labels, pool, answer, *, prior=(), stop=12):
    """Replay saved public answers, then request only the missing observations."""
    if prior or stop != 12:
        return dia34b.session(
            mask, labels, pool, "frozen", answer, prior=prior, stop=stop
        )[0]
    _, rules = dia34.committee(mask, labels)
    return [
        dict(q, turn=i, fallback=False)
        for i, q in enumerate(dia34.acquire("adaptive", rules, pool, answer), 1)
    ]


def redirected(mask, labels, pool, prefix, fallback, answer):
    if len(prefix) != 11 or any(q["x"] not in pool for q in prefix):
        raise ValueError("invalid prefix")
    m, y = dia35.transcript(mask, labels, prefix)
    remaining = [x for x in pool if not m >> x & 1]
    choice = choose(m, y, remaining, fallback)
    choice["y"] = answer(choice["x"])
    return choice


def judge(result, target, test):
    (expr, used, table), n, offered = result
    _, support, gold = target
    if any(execute(expr, x) != (table >> x & 1) for x in range(256)):
        raise ValueError("scalar mismatch")
    return dict(
        program=expr,
        exact=int(table == gold),
        input_count=used.bit_count(),
        count_match=int(used.bit_count() == support.bit_count()),
        support_match=int(used == support),
        first=not bool((table ^ gold) >> test[0] & 1),
        correct=96 - ((table ^ gold) & dia34.bits(test)).bit_count(),
        offered=int(gold in offered),
        proposals=n,
    )


def trial(panel, seed, times=None):
    expr, gold, mask, labels, pool, test = world(panel, seed)
    target = targets()[panel, seed]

    def buy(x):
        if x not in pool:
            raise ValueError("reserved query")
        return gold >> x & 1

    def evaluate(y):
        history = interview(mask, y, pool, buy)
        public = dia35.transcript(mask, y, history)
        results = {}
        # Rotate arm order across worlds to distribute warm-cache effects.
        shift = seed % 4
        for arm in ARMS[shift:] + ARMS[:shift]:
            start = process_time()
            if arm == "last":
                decision = redirected(
                    mask, y, pool, history[:11], history[-1]["x"], buy
                )
                m, z = dia35.transcript(mask, y, history[:11] + [decision])
                result = search(m, z)
            else:
                result = search(*public, arm)
            if times is not None:
                times[arm] += process_time() - start
            results[arm] = judge(result, target, test)
        if (
            len({a["proposals"] for a in results.values()} | {decision["proposals"]})
            != 1
        ):
            raise ValueError("proposal mismatch")
        if decision["x"] == history[-1]["x"] and results["last"] != results["flex"]:
            raise ValueError("fallback drift")
        return results, dict(initial=hex(y), history=history, last=decision)

    arms, clean = evaluate(labels)
    noise, corrupt = evaluate(labels ^ dia34.bits(dia35.order(seed)[:2]))
    return dict(
        seed=seed,
        panel=panel,
        target=expr,
        mask=hex(mask),
        reserved=hex(dia34.bits(test)),
        arms=arms,
        noise=noise,
        clean=clean,
        corrupt=corrupt,
    )


def probe_session(change=13, resume_at_step=None):
    _, gold, mask, labels, pool, _ = world("six", seeds("six", "smoke")[0])
    calls = []

    def buy(x):
        calls.append(x)
        return (gold >> x & 1) ^ int(len(calls) >= change)

    prior = []
    if resume_at_step is not None:
        prior = json.loads(
            json.dumps(interview(mask, labels, pool, buy, stop=resume_at_step))
        )
    h = interview(mask, labels, pool, buy, prior=prior)
    if calls != [q["x"] for q in h] or len(calls) != 12:
        raise ValueError("resume repeated a purchase")
    decision = redirected(
        mask,
        labels,
        pool,
        h[:11],
        h[-1]["x"],
        lambda x: (gold >> x & 1) ^ int(change <= 12),
    )
    fits = {}
    for arm in ARMS:
        seq = h[:11] + [decision] if arm == "last" else h
        fits[arm] = search(
            *dia35.transcript(mask, labels, seq), "flex" if arm == "last" else arm
        )[:2]
    return h, decision, fits


def causal_probe():
    base, d, fit = probe_session()
    leak = changed = 0
    for k in (4, 8, 12):
        other, q, f = probe_session(change=k)
        leak += int(
            base[: k - 1] != other[: k - 1]
            or base[k - 1]["x"] != other[k - 1]["x"]
            or base[k - 1]["p"] != other[k - 1]["p"]
        )
        if k == 12:
            leak += int(
                any(q[key] != d[key] for key in ("x", "consistent", "minority"))
            )
        changed += int(f != fit)
    return dict(max_future_leak=float(leak > 0), future_sensitivity=changed / 3)


def resume_runner(total_steps, resume_at_step):
    if total_steps != 12:
        raise ValueError("fixed 12-question run")
    state = probe_session(resume_at_step=resume_at_step)
    h = state[0]
    return dict(
        weight_hash=digest(state),
        opt_step=len(h),
        data_cursor=len(h),
        last_loss=(h[-1]["p"] - h[-1]["y"]) ** 2,
    )


def summarize(rows):
    result = {}
    for panel in ("primary", *PANELS):
        group = [r for r in rows if panel == "primary" or r["panel"] == panel]
        n = len(group)
        draws = np.random.default_rng(36).integers(n, size=(10000, n))
        result[panel] = dict(n=n)
        for condition, trace in (("arms", "clean"), ("noise", "corrupt")):
            counts = {}
            for arm in ARMS:
                values = [r[condition][arm] for r in group]
                counts[arm] = {
                    key: sum(v[key] for v in values)
                    for key in (
                        "count_match",
                        "support_match",
                        "offered",
                        "exact",
                        "correct",
                    )
                }
                counts[arm]["sizes"] = {
                    str(k): sum(v["input_count"] == k for v in values)
                    for k in range(1, 7)
                }
            paired = {}
            for a, b in COMPARISONS:
                delta = (
                    np.array(
                        [
                            r[condition][a]["exact"] - r[condition][b]["exact"]
                            for r in group
                        ]
                    )
                    * 100
                )
                paired[a + "_vs_" + b] = dict(
                    wins=int((delta > 0).sum()),
                    losses=int((delta < 0).sum()),
                    mean=float(delta.mean()),
                    ci=np.percentile(delta[draws].mean(1), [2.5, 97.5]).tolist(),
                    reserved_pp=100
                    * (counts[a]["correct"] - counts[b]["correct"])
                    / (96 * n),
                )
            result[panel][trace] = dict(
                counts=counts,
                paired=paired,
                changed=sum(
                    r[trace]["history"][-1]["x"] != r[trace]["last"]["x"] for r in group
                ),
                fallback=sum(not r[trace]["last"]["minority"] for r in group),
            )
    result["checks"] = {
        key: value["ci"][0] > 0
        and all(
            result[p][t]["paired"][key]["reserved_pp"] >= -2
            for p in PANELS
            for t in ("clean", "corrupt")
        )
        for key, value in result["primary"]["clean"]["paired"].items()
    }
    result["passes"] = result["checks"]["flex_vs_five"]
    return result


def diagnostics(rows, primary):
    from anra_v5.planthir.discovery_scorecard import (
        compute_iso_quality_cost_to_threshold,
        compute_shortcut_gap,
    )

    pairs = []
    trajectories = {}
    for arm in ARMS:
        clean = primary["clean"]["counts"][arm]["exact"] / len(rows)
        noisy = primary["corrupt"]["counts"][arm]["exact"] / len(rows)
        pairs.append(
            dict(
                arm_id=arm,
                standard_acc=clean,
                counterfactual_acc=noisy,
                perturbation_kind="noisy initial interview",
            )
        )
        attempts = {r[c][arm]["proposals"] for r in rows for c in ("arms", "noise")}
        if len(attempts) != 1:
            raise ValueError("budget drift")
        trajectories[arm] = [
            dict(
                step=attempts.pop() * (2 if arm == "last" else 1),
                metrics={"exact": clean},
                examples_seen=36,
            )
        ]
    return dict(
        iso_quality=compute_iso_quality_cost_to_threshold(
            trajectories, thresholds={"exact": 0.8}
        ),
        shortcut_gap=compute_shortcut_gap(pairs),
        proposal_counts={a: v[0]["step"] for a, v in trajectories.items()},
    )


def timing(times, n):
    budget = {arm: CPU_ALLOWANCE * n * 2 * (2 if arm == "last" else 1) for arm in ARMS}
    return dict(
        cpu_seconds=times,
        budget=budget,
        passed=all(0 < times[m] <= budget[m] for m in ARMS),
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
        campaign_id="BALAH-DIA36-" + cohort,
        source_commit=source,
        question="Can partial rules survive without a supplied target size?",
        rival="A fixed residual size budget suffices.",
        falsifier="No positive paired lower bound vs Five or a panel loses over two reserved points.",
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
        interventions=("pruning", "noise", "composition"),
        decision_gates=(
            {"registration": digest((ROOT / "docs/BALAH/DIA36_PLAN.md").read_text())},
        ),
        exposure={"initial": 24, "purchases": 12, "unseen": 96},
    )
    return json.loads(json.dumps(compile_campaign_plan(spec)))
