"""Cold DIA-12 scoring. Rebuild answers from the inverse map and audit every receipt."""

from .active import Forecast
from .active_study import independent_target, procedure, require
from .adaptive_groups import AdaptiveGroups
from .loom import digest


def score(case, seed, mode, demo, record):
    """Run without the purchase callback or the original live learner."""
    truths = {
        x: independent_target(x, o)
        for x, o in zip(case.words, case.orders, strict=True)
    }
    prior = [[x, truths[x]] for x in case.words[:4]]
    rows = [] if mode == "scratch" else prior[:]
    pool = list(case.pool)
    steps = record["purchases"]
    predictions = record["predictions"]
    require(len(steps) == 3 and len(predictions) == 4, "incomplete trial")
    trajectory = []
    positives = []
    for t, recorded in enumerate(predictions):
        memory = AdaptiveGroups(rows)
        style = {"flat": "single", "episodic": "cold"}.get(mode, "adaptive")
        # Held-out words cannot be literal episodic hits by design.
        require(
            len(recorded) == 8 and all(x not in dict(rows) for x in case.test),
            "leakage",
        )
        for x, rank in zip(case.test, recorded, strict=True):
            require(memory.rank(x, style) == rank, "reference prediction mismatch")
        ranks = [
            r.index(truths[x]) + 1 for x, r in zip(case.test, recorded, strict=True)
        ]
        other = None
        if case.inactive is not None:
            other = sum(
                r[0] == independent_target(x, case.inactive)
                for x, r in zip(case.test, recorded, strict=True)
            )
        trajectory.append(
            {
                "top1": ranks.count(1),
                "top6": sum(r <= 6 for r in ranks),
                "ranks": ranks,
                "inactive": other,
                "stored": len(rows),
            }
        )
        if t == 3:
            break

        step = steps[t]
        word, guesses, scores = Forecast(rows).choose(pool, mode, demo)
        require(step["word"] == word and step["scores"] == scores, "selection mismatch")
        pool.remove(word)
        if demo:
            require(step["queries"] == [] and step["reply"] == truths[word], "bad demo")
            found = True
        else:
            queries = ["", *memory.rank(word, style)[:6]]
            require(
                queries[1:] == guesses
                and queries == step["queries"]
                and len(set(queries)) == 7
                and sum(map(len, queries)) == 48,
                "query mismatch",
            )
            expected = {q: "1" if q == truths[word] else "0" for q in queries}
            require(expected == step["reply"], "reply mismatch")
            found = "1" in expected.values()
        positives.append(int(found))
        if found and mode != "frozen":
            rows.append([word, truths[word]])
        require(step["state_sha256"] == digest(rows), "wrong memory after restart")
        require(rows[: len(prior)] == prior or mode == "scratch", "prior changed")

    answer = truths[case.test[0]]
    trial = record["procedure"]
    replies = trial["replies"]
    # Direct string semantics are independent of the DFA constructor.
    for q, reply in replies:
        positive = q.startswith(answer) if seed % 2 else q.endswith(answer)
        require(reply == str(int(positive)), "procedure reply mismatch")
    labels, symbols = len(replies), sum(len(q) for q, _ in replies)
    require(12 <= labels <= 128 and symbols <= 1024, "procedure cost mismatch")
    require(
        procedure(predictions[-1][0], answer, seed) == trial,
        "procedure replay mismatch",
    )
    first = next((i for i, (_, bit) in enumerate(replies, 1) if bit == "1"), None)
    require(
        set(record["cpu_ns"]) == {"acquisition", "forecast", "procedure"}
        and all(isinstance(t, int) and t >= 0 for t in record["cpu_ns"].values()),
        "bad times",
    )
    return {
        "trajectory": trajectory,
        "positives": positives,
        "choices": [s["word"] for s in steps],
        "teacher_bits": 24 if demo else 21,
        "guess_symbols": 0 if demo else 144,
        "first_hit": first,
        "labels": labels,
        "symbols": symbols,
        "save": trial["status"],
        "cpu_ns": record["cpu_ns"],
    }
