"""Teacher and blind readout. Rules never cross into the learner."""
from random import Random
from statistics import mean
from .mind import digest

KINDS = ("reverse", "left", "right", "neither")


def answer(pair, x):
    a, b = pair
    return int(x[a] > x[b])


def draw(rng, n, count, used):
    result = []
    for _ in range(10000):
        x = tuple(rng.sample(range(n), n))
        if x not in used:
            used.add(x)
            result.append(x)
            if len(result) == count:
                return result
    raise ValueError("insufficient observation space")


def lesson(seed, block, kind):
    """Permute the assignment of an identical post-change corpus."""
    rng = Random(f"lesson/{seed}/{block}")
    order = rng.sample(range(6), 6)
    before = list(zip(order, order[1:] + order[:1]))
    after = [(b, a) for a, b in before]
    shift = (0, -1, 1, 2)[KINDS.index(kind)]
    used = set()
    for phase in range(2):
        for x in draw(rng, 6, 40, used):
            for i in range(6):
                pair = after[(i + shift) % 6] if phase else before[i]
                yield f"door-{block}-{i}", x, answer(pair, x)


def trial(seed, index, kind, n):
    rng = Random(f"test/{seed}/{index}/{n}")
    a, b, c, d = rng.sample(range(n), 4)
    old = a, b
    new = ((b, a), (a, c), (c, b), (c, d), old)[
        (*KINDS, "glitch").index(kind)]
    used = set()
    setup = draw(rng, n, 48, used)
    # A teacher supplies one counterexample. No signal marks a change.
    for x in draw(rng, n, 128, used):
        if kind == "glitch" or answer(old, x) != answer(new, x):
            correction = x, 1 - answer(old, x)
            break
    else:
        raise ValueError("no separating example")
    pool = draw(rng, n, 32, used)
    test = draw(rng, n, 64, used)
    return old, new, setup, correction, pool, test


def audit(support, test):
    if not support or not test or set(support).intersection(test):
        raise ValueError("contaminated or empty split")


def score(mind, cue, rows, pair):
    snapshot = digest(mind.state)
    preds = [mind.predict(cue, x) for x in rows]
    if digest(mind.state) != snapshot:
        raise RuntimeError("readout mutated state")
    # Independent label path via ordering.
    truth = [int(sorted(range(len(x)), key=x.__getitem__).index(pair[0]) >
                 sorted(range(len(x)), key=x.__getitem__).index(pair[1])) for x in rows]
    if truth != [answer(pair, x) for x in rows]:
        raise RuntimeError("oracle disagreement")
    return dict(acc=mean(float((p > .5) == y) if p != .5 else .5
                         for p, y in zip(preds, truth)),
                brier=mean((p-y)**2 for p, y in zip(preds, truth)),
                confidence=mean(max(p, 1-p) for p in preds))


def fixture():
    old, new, setup, correction, pool, test = trial(778, 0, "left", 8)
    audit(setup + [correction[0]] + pool, test)


    def row(x, pair, parent, view="base"):
        return dict(prompt=list(x), gold=str(answer(pair, x)), parent_id=parent,
                    view=view, oracle_expected=str(int(x[pair[1]] < x[pair[0]])))

    train = [row(x, old, f"s{i}") for i, x in enumerate(setup)]
    val = []
    for i, x in enumerate(test):
        alt = list(x)
        a, b = new
        alt[a], alt[b] = alt[b], alt[a]
        val.extend([row(x, new, f"t{i}"), row(alt, new, f"t{i}", "relevant_edit")])
    return dict(train=train, eval=val)
