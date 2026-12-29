"""DIA-41. Choose a rule selector from delayed, source-specific feedback."""

from functools import lru_cache
import json
import random
from time import process_time

import numpy as np

from experiments import dia34, dia35, dia36, dia37, dia38, dia39, dia40
from experiments.dia03.loom import digest

PANELS = dia40.PANELS
PARAMETERS = dia40.PARAMETERS
ARMS = ("guard", "learned", "recent", "pooled", "lifetime")
CONTROLS = ("guard", "learned", "pooled")
REFERENCES = ("three_checks", "privileged")
REGIMES = {"reliable": 0.0, "independent": 0.25}
LENGTH = 24


class Tracker:
    """The persistent learner sees only source names and released disagreement bits."""

    def __init__(self, history=()):
        self.recent = {}
        self.failed = set()
        self.pooled = []
        for source, miss in history:
            self.observe(source, miss)

    def choices(self, source):
        def choose(noisy):
            return "learned" if noisy else "guard"

        return dict(
            guard="guard",
            learned="learned",
            recent=choose(any(self.recent.get(source, ()))),
            pooled=choose(any(self.pooled)),
            lifetime=choose(source in self.failed),
        )

    def observe(self, source, miss):
        if (
            type(miss) is not int
            or miss not in (0, 1)
            or not isinstance(source, str)
            or not source
        ):
            raise ValueError("expected named source and binary audit")
        self.recent[source] = self.recent.get(source, [])[-1:] + [miss]
        self.pooled = self.pooled[-1:] + [miss]
        if miss:
            self.failed.add(source)


def seeds(panel, cohort):
    start = 1210000 + 1000 * PANELS.index(panel) + dia35.OFFSETS[cohort]
    return list(range(start, start + LENGTH * (1 if cohort == "smoke" else 6)))


@lru_cache(maxsize=1)
def targets():
    used = {nodes[-1][2] for nodes in dia35.targets().values()}
    for study in (dia36, dia37, dia38, dia39, dia40):
        used.update(t for _, _, t in study.targets().values())
    return dia36.generate_targets(seeds, used)


def world(panel, seed):
    expr, _, gold = targets()[panel, seed]
    xs = dia35.order(seed)
    mask = dia34.bits(xs[:24])
    return expr, gold, mask, gold & mask, xs[24:160], xs[160:]


def draw(tag, key, size):
    return random.Random(f"DIA41/{tag}/{key}").randrange(size)


def schedule(seed):
    offset = seed % 1000 % LENGTH
    stream = seed - offset
    first = draw("assignment", stream, 2)
    switch = 5 + draw("switch", stream, 3)
    round_id = offset // 2 + 1
    source = (offset % 2) ^ draw("order", stream + offset // 2, 2)
    noisy = source == (first ^ int(round_id > switch))
    return dict(
        stream=stream,
        source="AB"[source],
        round=round_id,
        switch=switch,
        condition=("mixed" if draw("mixed", seed, 2) else "late") if noisy else "clean",
    )


def interview(mask, labels, pool, teacher, *, prior=(), search=dia38.fit):
    """Ask exactly four adaptive questions. Compute alternatives before the audit."""
    state = dia39.prepare(mask, labels, pool, teacher, prior=prior, search=search)
    x = dia39.select(state, "guard")
    y = teacher(x)
    if type(y) is not int or y not in (0, 1):
        raise ValueError("invalid final reply")

    def branch(value):
        v = dia40.decide(state, lambda q: value, search=search)
        if v["x"] != x:
            raise ValueError("question drift")
        return {a: v["programs"][a] for a in ("guard", "learned")}

    return [list(q) for q in state.history] + [[x, y]], branch(y), branch(1 - y)


class Campaign:
    def __init__(self):
        self.next_seed = None

    def trial(self, panel, seed, times):
        start = process_time()
        meta = schedule(seed)
        source = meta["source"]
        if seed == meta["stream"]:
            self.tracker = Tracker()
            self.full = Tracker()
            self.next_seed = seed
        if seed != self.next_seed:
            raise ValueError("out-of-order interview")
        # Commit selectors before consulting either the teacher or the judge.
        routes = self.tracker.choices(source)
        routes["three_checks"] = self.full.choices(source)["recent"]
        noisy = meta["condition"] != "clean"
        routes["privileged"] = "learned" if noisy else "guard"
        expr, _, gold = targets()[panel, seed]
        xs = dia35.order(seed)
        mask = dia34.bits(xs[:32])
        reserved = dia34.bits(xs[160:])
        flip = 1 + draw("late", seed, 3) if noisy else 0
        labels = gold & mask
        if meta["condition"] == "mixed":
            labels ^= 1 << xs[draw("early", seed, 32)]
        calls = []

        def teacher(x):
            if x in calls or x not in xs[32:160] or len(calls) >= 4:
                raise ValueError("invalid purchase")
            calls.append(x)
            return (gold >> x & 1) ^ int(len(calls) == flip)

        history, good, bad = interview(mask, labels, xs[32:160], teacher)
        if len(calls) != 4:
            raise ValueError("incomplete interview")

        def score(program):
            diff = dia38.scalar(program) ^ gold
            return dict(
                program=program,
                exact=int(diff == 0),
                correct=96 - (diff & reserved).bit_count(),
                first=not bool(diff >> xs[160] & 1),
            )

        branches = {
            k: {a: score(expr) for a, expr in programs.items()}
            for k, programs in (("good", good), ("bad", bad))
        }
        arms = {a: branches["good"][routes[a]] for a in ARMS}
        # Feedback occurs after all decisions. A single audit is shared by the matched arms.
        audit = draw("audit", seed, 3)
        misses = [int(y != gold >> x & 1) for x, y in history[:3]]
        self.tracker.observe(source, misses[audit])
        self.full.observe(source, max(misses))
        self.next_seed += 1
        times["cpu_seconds"] = times.get("cpu_seconds", 0.0) + process_time() - start
        return dict(
            panel=panel,
            seed=seed,
            target=expr,
            labels=hex(labels),
            history=history,
            routes=routes,
            branches=branches,
            arms=arms,
            audit=audit,
            miss=misses[audit],
            **meta,
        )


def causal_probe():
    base = dia40.causal_probe()

    def run(bits):
        tracker = Tracker()
        choices = []
        for i, miss in enumerate(bits):
            name = "AB"[i % 2]
            choices.append(tracker.choices(name))
            tracker.observe(name, miss)
        return choices

    original = run([0] * LENGTH)
    changes = leaks = 0
    for k in range(LENGTH):
        other = run([0] * k + [1] + [0] * (LENGTH - k - 1))
        leaks += int(other[: k + 1] != original[: k + 1])
        changes += int(other != original)
        leaks += sum(
            other[i]["recent"] != original[i]["recent"] for i in range(k + 1, LENGTH, 2)
        )
    return dict(
        max_future_leak=max(base["max_future_leak"], float(leaks > 0)),
        future_sensitivity=changes / LENGTH,
        interview_sensitivity=base["future_sensitivity"],
    )


def resume_runner(total_steps, resume_at_step):
    if total_steps != 12:
        raise ValueError("12 paid answers per world")
    seed = seeds("four", "smoke")[0]
    xs = dia35.order(seed)
    gold = targets()["four", seed][2]
    calls = []

    def ask(x):
        calls.append(x)
        return (gold >> x & 1) ^ int(len(calls) == 10)

    feedback = [["A", 1], ["B", 0], ["A", 0]]
    tracker = Tracker(feedback)
    h = []
    prior = []
    for x in xs[24:32]:
        h.append(dict(x=x, y=ask(x)))
        if len(h) == resume_at_step:
            h, saved = json.loads(json.dumps([h, feedback]))
            tracker = Tracker(saved)
    m = dia34.bits(xs[:24])
    m, y = dia35.transcript(m, gold & m, h)
    if resume_at_step and resume_at_step > 8:
        partial = dia38.session(
            m, y, xs[32:160], "guard", ask, stop=resume_at_step - 8
        )[0]
        prior, saved = json.loads(json.dumps([partial, feedback]))
        tracker = Tracker(saved)
    decision = tracker.choices("A")
    result = interview(m, y, xs[32:160], ask, prior=prior)
    if len(calls) != len(set(calls)) or len(calls) != 12:
        raise ValueError("duplicate or missing answers")
    return dict(
        weight_hash=digest(
            [h, decision, result, json.loads(dia40.scorer.WEIGHTS.read_bytes())]
        ),
        opt_step=12,
        data_cursor=12,
    )


def score(row, arm, p, key="exact"):
    choice = row["routes"][arm]
    b = row["branches"]
    return (1 - p) * b["good"][choice][key] + p * b["bad"][choice][key]


def aggregate(rows):
    n = len(rows)
    data = dict(n=n, audit_hits=sum(r["miss"] for r in rows))
    for reg, p in REGIMES.items():
        stats = {}
        for a in ARMS + REFERENCES:
            outcome = [score(r, a, p) for r in rows]
            correct = sum(score(r, a, p, "correct") for r in rows)
            shifts = {}
            for fixed in ("guard", "learned"):
                delta = [s - score(r, fixed, p) for s, r in zip(outcome, rows)]
                shifts[fixed] = dict(
                    repaired=sum(max(v, 0.0) for v in delta),
                    damaged=sum(max(-v, 0.0) for v in delta),
                )
            stats[a] = dict(
                exact=sum(outcome),
                reserved_correct=correct,
                reserved_acc=correct / (96 * n),
                vs=shifts,
            )
        data[reg] = stats
    return data


def routing(rows):
    out = dict(n=len(rows))
    for a in ARMS + REFERENCES:
        previous = {}
        switches = incorrect = 0
        for r in rows:
            k = r["stream"], r["source"]
            pick = r["routes"][a]
            if k in previous and pick != previous[k]:
                switches += 1
                incorrect += int(pick != r["routes"]["privileged"])
            previous[k] = pick
        out[a] = dict(
            matched=sum(r["routes"][a] == r["routes"]["privileged"] for r in rows),
            chose_learned=sum(r["routes"][a] == "learned" for r in rows),
            switches=switches,
            incorrect_switches=incorrect,
        )
    return out


def summarize(rows):
    primary = aggregate(rows)
    streams = {}
    for r in rows:
        streams.setdefault(r["stream"], []).append(r)
    if any(
        len(group) != LENGTH or [r["seed"] for r in group] != list(range(k, k + LENGTH))
        for k, group in streams.items()
    ):
        raise ValueError("partial or unordered stream")
    panels = {}
    rng = np.random.default_rng(41)
    draws = []
    for panel in PANELS:
        selected = [r for r in rows if r["panel"] == panel]
        panels[panel] = {
            k: aggregate(
                [r for r in selected if (r["condition"] == "clean") == (k == "clean")]
            )
            for k in ("clean", "noisy")
        }
        indexes = [i for i, g in enumerate(streams.values()) if g[0]["panel"] == panel]
        if not indexes:
            raise ValueError("missing size")
        draws.append(rng.choice(indexes, size=(10000, len(indexes))))
    boot = np.concatenate(draws, axis=1)
    paired = {}
    for a in CONTROLS + ("lifetime",):
        changes = {
            f"{panel}/{src}/{reg}": 100
            * (s[reg]["recent"]["reserved_acc"] - s[reg][a]["reserved_acc"])
            for panel, groups in panels.items()
            for src, s in groups.items()
            for reg in REGIMES
        }
        worst = min(changes, key=changes.get)
        delta = np.array(
            [
                sum(score(r, "recent", 0) - score(r, a, 0) for r in group) / LENGTH
                for group in streams.values()
            ]
        )
        ci = np.percentile(100 * delta[boot].mean(axis=1), [2.5, 97.5]).tolist()
        paired[a] = dict(
            delta_pp=float(100 * delta.mean()),
            ci95_pp=ci,
            worst_cell=worst,
            worst_reserved_pp=changes[worst],
            better=int((delta > 0).sum()),
            worse=int((delta < 0).sum()),
            ties=int((delta == 0).sum()),
            passes=ci[0] > 0 and changes[worst] >= -2 - 1e-10,
        )
    phases = {"before": [], "first_two": [], "later": []}
    for r in rows:
        offset = r["round"] - r["switch"]
        phases[
            "before" if offset <= 0 else "first_two" if offset <= 2 else "later"
        ].append(r)
    return dict(
        primary=primary,
        panels=panels,
        paired=paired,
        passes=all(paired[k]["passes"] for k in CONTROLS),
        streams=len(streams),
        routing=routing(rows),
        phases={k: routing(v) for k, v in phases.items()},
        by_condition={
            k: aggregate([r for r in rows if r["condition"] == k])
            for k in dia40.CONDITIONS
            if any(r["condition"] == k for r in rows)
        },
        budget=dict(
            answers=36 * len(rows),
            audit_checks=len(rows),
            realized_searches=5 * len(rows),
            shared_fits_including_counterfactuals=6 * len(rows),
        ),
    )


def diagnostics(rows, primary):
    from anra_v5.planthir.discovery_scorecard import (
        compute_iso_quality_cost_to_threshold,
        compute_shortcut_gap,
    )

    n = len(rows)
    quality = compute_iso_quality_cost_to_threshold(
        {
            a: [
                dict(
                    step=36,
                    examples_seen=36,
                    metrics={"exact": primary["reliable"][a]["exact"] / n},
                )
            ]
            for a in ARMS
        },
        thresholds={"exact": 0.8},
    )
    gaps = compute_shortcut_gap(
        [
            dict(
                arm_id=a,
                standard_acc=primary["reliable"][a]["exact"] / n,
                counterfactual_acc=primary["independent"][a]["exact"] / n,
                perturbation_kind="last_reply_error",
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
        campaign_id="BALAH-DIA41-" + cohort,
        source_commit=source,
        question="Can past audit bits guide a source-specific choice after a silent change?",
        rival="Pooling the last two checks or using a fixed selector suffices.",
        falsifier="Any non-positive lower bound or reserved regression over two points.",
        focus=("core", "measurement", "transfer", "decisions"),
        arms=tuple(
            dict(arm_id=m, architecture="symbolic", optimizer="none", recipe=m)
            for m in ARMS
        ),
        blocks=blocks,
        seeds=tuple(s for b in blocks for s in b["seeds"]),
        contrasts=tuple(
            dict(control_arm=m, treatment_arm="recent") for m in ARMS if m != "recent"
        ),
        required_observables=("program", "exact", "correct", "first"),
        interventions=("source_swap", "pooled_memory", "last_reply_error"),
        decision_gates=(
            {"registration": digest((ROOT / "docs/BALAH/DIA41_PLAN.md").read_text())},
            {"calibration": digest(json.loads(dia40.scorer.WEIGHTS.read_bytes()))},
        ),
        exposure={
            "initial": 24,
            "purchases": 12,
            "unseen": 96,
            "post_decision_checks": 1,
        },
    )
    return json.loads(json.dumps(compile_campaign_plan(spec)))
