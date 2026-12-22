"""Matched sequential development trials. Learners see IDs and query responses only."""

import sys, json, random
from pathlib import Path
from itertools import permutations, product
from collections import Counter
from adaptive_rules import RuleMemory

POLICIES = ("adaptive", "random", "blind", "always_new", "forced", "uniform")


def stream(seed, unrestricted):
    rng = random.Random(seed)
    rules = list(
        product(range(4), repeat=4) if unrestricted else permutations(range(4))
    )
    rng.shuffle(rules)
    initial = dict(enumerate(rules[:4]))
    events = []
    for i in range(24):
        a, b = rng.sample(range(4), 2)
        # Six blocks of a repeated novel operation interleaved with aliases.
        label = ("top", "top", "second", "other")[i % 4]
        truth = (
            initial[a]
            if label == "top"
            else initial[b]
            if label == "second"
            else rules[4 + (i // 4) % 3]
        )
        events.append((100 + i, a, b, truth, label))
    rng.shuffle(events)
    return initial, events


def execute(rule, companion):
    # 64 operations, half use the new entry, all four starts.
    y = tuple(range(4))
    for f in (rule, companion) * 32:
        y = tuple(f[i] for i in y)
    return y


def trial(seed, unrestricted, reverse, noise, budget, policy, threshold=0.98):
    init, events = stream(seed, unrestricted)
    memory = RuleMemory(init, unrestricted)
    saved = {}
    counts = Counter()
    trace = []
    for key, a, b, true, label in events[:: (-1 if reverse else 1)]:
        visits = [0] * 4

        def ask(x):
            # Matched sensor realizations by episode, state and visit, independent of task order.
            rng = random.Random(f"{seed}/{key}/{x}/{visits[x]}")
            visits[x] += 1
            return (
                true[x]
                if rng.random() >= noise
                else (true[x] + rng.randrange(1, 4)) % 4
            )

        was_known = true in memory.pool
        result = memory.acquire(
            key,
            (a, b),
            ask,
            budget=budget,
            noise=noise,
            policy=policy,
            threshold=threshold,
            seed=seed * 1000 + key,
        )
        assert sum(visits) == len(result.evidence) <= budget
        counts["episodes"] += 1
        counts["queries"] += sum(visits)
        counts[result.action] += 1
        counts["correct"] += result.rule == true
        counts["wrong"] += result.rule is not None and result.rule != true
        counts["wrong_reuse"] += result.action == "reuse" and result.rule != true
        counts["novel"] += not was_known
        counts["new_correct"] += not was_known and result.rule == true
        counts["reuse_correct"] += result.action == "reuse" and result.rule == true
        counts["conflicts"] += label != "top"
        counts["reject_conflict"] += label != "top" and result.rejected
        counts["reject_true"] += label == "top" and result.rejected
        if result.rule is not None:
            actual = memory.execute([key, b] * 32)
            assert actual == execute(result.rule, init[b])
            counts["program"] += actual == execute(true, init[b])
            saved[key] = (result.rule, b, actual)
        for old, (rule, companion, answer) in saved.items():
            if old == key:
                continue
            counts["retention_checks"] += 1
            counts["changed"] += (
                memory.lookup(old) != rule
                or execute(memory.lookup(old), memory.lookup(companion)) != answer
            )
        assert all(memory.lookup(k) == v for k, v in init.items())
        if (
            seed == 907
            and not reverse
            and noise == 0.1
            and budget == 4
            and policy == "adaptive"
        ):
            trace.append(
                dict(
                    key=key,
                    label=label,
                    decision=vars(result),
                    correct=result.rule == true,
                )
            )
    assert counts["changed"] == 0 and len(memory.pool) == 4 + counts["grow"]
    counts["utility"] = (
        counts["correct"]
        - counts["wrong"]
        - 0.02 * counts["queries"]
        - 0.05 * counts["grow"]
    )
    return dict(
        seed=seed,
        space="maps" if unrestricted else "permutations",
        reverse=reverse,
        noise=noise,
        budget=budget,
        policy=policy,
        counts=dict(counts),
        trace=trace,
    )


if __name__ == "__main__":
    rows = []
    for seed in (907, 911, 919, 929, 937, 941, 947, 953):
        for args in product(
            (False, True),
            (False, True),
            (0.0, 0.1),
            (0, 1, 2, 3, 4, 8, 16),
            (*POLICIES, "legacy", "no_library"),
        ):
            if args[2] == 0 and args[3] > 4:
                continue
            rows.append(trial(seed, *args))
        print(seed, flush=True)
    Path(sys.argv[1]).write_text(json.dumps(rows, separators=(",", ":")) + "\n")
