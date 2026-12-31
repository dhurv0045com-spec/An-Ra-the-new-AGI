"""Independent finite-world judge. No equivalence feedback reaches Loom."""

import json
import random
from collections import deque
from pathlib import Path
from time import perf_counter

from .loom import Loom, digest, request, run, teach


def machine(rows, labels, alphabet):
    return {"next": rows, "out": list(labels), "alphabet": alphabet}


def meter(n, flip=0, alphabet="ab", phase=0):
    # Counts pulses. A read returns one bit and starts a new count.
    rows = []
    for i in range(n + 1):
        rows.append([(i % n + 1) % n, n if i == phase else 0][:: 1 - 2 * flip])
    return machine(rows, "0" * n + "1", alphabet)


def random_world(seed, n):
    rng = random.Random(seed)
    return machine(
        [[rng.randrange(n) for _ in range(2)] for _ in range(n)],
        ["Y"] + ["N"] * (n - 1),
        "uv",
    )


def value(m, w):
    i = 0
    edge = {a: j for j, a in enumerate(m["alphabet"])}
    for letter in w:
        i = m["next"][i][edge[letter]]
    return m["out"][i]


def reachable(programs):
    queue = deque([((0,) * len(programs), "")])
    seen = set()
    while queue:
        states, w = queue.popleft()
        if states in seen:
            continue
        seen.add(states)
        yield tuple(p["out"][i] for p, i in zip(programs, states)), w
        for a, ch in enumerate(programs[-1]["alphabet"]):
            new = tuple(p["next"][i][a] for p, i in zip(programs, states))
            if new not in seen:
                queue.append((new, w + ch))


def mismatch(a, b):
    return next((w for (y, z), w in reachable([a, b]) if y != z), None)


def outside(bank, target):
    """Certificate against any pointwise decoder of the WHOLE old output tuple."""
    seen = {}
    for result, word in reachable(bank + [target]):
        k, label = result[:-1], result[-1]
        if k in seen and seen[k][0] != label:
            return [seen[k][1], word]
        seen[k] = label, word
    return None


def acquire(mind, world, seed, strategy="reset", budget=80, ask=request):
    mind.start(world["alphabet"], seed, strategy)
    # The algorithm chooses all words without access to the judge's transitions.
    job = mind.live
    first = None
    metrics = {}
    last = None
    checkpoint = budget // 2
    for step in range(budget + 1):
        word = ask(job)
        p = job["candidate"]
        if p and p != last:
            bad = mismatch(p, world)
            if bad is None and first is None:
                first = step
            last = p
        if step in (8, 16, 24, 32, 48, 64, budget):
            metrics[step] = bool(p and mismatch(p, world) is None)
        if step == budget:
            break
        if step == checkpoint:
            new = Loom.restore(mind.dump())
            if ask(new.live) != word:
                raise RuntimeError("cold restore diverged")
            mind.__dict__.update(new.__dict__)
            job = mind.live
        teach(job, value(world, word))
    stats = {
        "first": first,
        "curve": metrics,
        "queries": job["queries"],
        "symbols": job["cost"],
        "checks": job["checks"],
        "learned_tests": job["tests"],
        "refinements": job["refinements"],
        "exact": metrics[budget],
        "states": len(p["out"]) if p else 0,
        "witness": mismatch(p, world) if p else None,
    }
    if p and all(run(p, x) == y for x, y in job["seen"].items()):
        mind.commit()
        stats["committed"] = True
    else:
        mind.live = None
        stats["committed"] = False
    return stats


def challenge(seed, order):
    obj = Loom()
    education = []
    worlds = [meter(i, phase=i // 2) for i in order]
    for i, m in enumerate(worlds):
        education.append(acquire(obj, m, seed * 10 + i, budget=96))
    checkpoint = obj.dump()
    prior = Loom.restore(checkpoint)
    candidates = {
        "new_period": meter(7, 0, "xy", 2),
        "role_swap": meter(7, 1, "xy", 2),
        "unrelated": random_world(seed * 29, 7),
    }
    results = {}
    for kind, m in candidates.items():
        arms = {}
        for mode in (
            "transfer",
            "reset",
            "scrambled",
            "fixed",
            "policy_only",
            "contents_only",
        ):
            fork = Loom.restore(checkpoint)
            if mode == "policy_only":
                fork.bank.clear()
                fork.journal.clear()
            if mode == "contents_only":
                fork.policy.clear()
            strategy = (
                mode if mode not in ("policy_only", "contents_only") else "transfer"
            )
            old = digest(fork.bank)
            n = len(fork.bank)
            stat = acquire(fork, m, 10000 + seed, strategy)
            restored = Loom.restore(fork.dump())
            if old != digest(restored.bank[:n]):
                raise RuntimeError("lost old executable")
            stat["bytes"] = len(fork.dump().encode())
            stat["retained_exact"] = sum(
                mismatch(a, b) is None for a, b in zip(restored.bank[:n], worlds)
            )
            if (
                stat["committed"]
                and (mismatch(restored.bank[-1], m) is None) != stat["exact"]
            ):
                raise RuntimeError("commit changed behavior")
            arms[mode] = stat
        results[kind] = {"arms": arms, "outside_witness": outside(prior.bank, m)}
    return {
        "seed": seed,
        "education": education,
        "order": order,
        "policy": dict(prior.policy),
        "results": results,
    }


def main(out):
    from statistics import mean

    start = perf_counter()
    rows = [
        challenge(s, o) for s in range(11, 21) for o in ([2, 3, 4, 5], [5, 4, 3, 2])
    ]
    summary = {}
    for kind in rows[0]["results"]:
        summary[kind] = {}
        for mode in rows[0]["results"][kind]["arms"]:
            stats = [row["results"][kind]["arms"][mode] for row in rows]
            summary[kind][mode] = {
                "success": sum(d["exact"] for d in stats),
                "censored": sum(d["first"] is None for d in stats),
                "restricted_mean": mean(
                    d["first"] if d["first"] is not None else 80 for d in stats
                ),
                "solved32": sum(d["curve"][32] for d in stats),
                "symbols": mean(d["symbols"] for d in stats),
            }
    print(json.dumps(summary))
    print("seconds", perf_counter() - start)
    Path(out).write_text(
        json.dumps({"summary": summary, "rows": rows}, separators=(",", ":")) + "\n"
    )


if __name__ == "__main__":
    import sys

    main(sys.argv[1])
