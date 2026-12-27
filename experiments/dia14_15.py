"""DIA-14 shared search and DIA-15 evidence persistence on the same transcript."""

from collections import Counter
from time import process_time_ns

import numpy as np

from experiments.dia03.active import Forecast, observe
from experiments.dia03.active_study import require
from experiments.dia13 import mappings

ARMS = ("baseline", "positive", "all", "last", "suffix", "filter")


def encode(word):
    require(len(word) == 8 and set(word) == {"r", "s"}, "invalid input word")
    return int(word.translate(str.maketrans("rs", "01")), 2)


def support(prior):
    """Mixture of prior groups, accumulating repeated orders across groups."""
    forecast = Forecast(prior)
    mass = Counter()
    examined = 0
    for ids, rows in forecast.groups.items():
        for order, count in mappings(rows):
            examined += 1
            mass[order] += forecast.weights[ids] / count
    require(bool(mass), "no prior mappings")
    weights = np.array(list(mass.values()))
    return np.array(list(mass), dtype=np.uint8), weights / weights.sum(), examined


def condition(prior, hits, allowed):
    """Rows are complete sets of mappings consistent with one paid reply."""
    last = allowed[-1]
    suffix = last.copy()
    length = int(last.any())
    for row in reversed(allowed[:-1]):
        candidate = suffix & row
        if not candidate.any():
            break
        suffix = candidate
        length += 1
    posterior = prior
    reset_count = 0
    for i, row in enumerate(allowed):
        if i:
            posterior = 0.8 * posterior + 0.2 * prior
        posterior = posterior * row
        if posterior.sum():
            posterior = posterior / posterior.sum()
        elif i < len(allowed) - 1:
            posterior = prior
            reset_count += 1
    return (
        {
            "positive": prior * hits.all(0),
            "all": prior * allowed.all(0),
            "last": prior * last,
            "suffix": prior * suffix,
            "filter": posterior,
        },
        length,
        reset_count,
    )


def predict(prior, transcript, queries):
    require(
        len(prior) == 4 and len(transcript) == 3 and len(queries) == 8,
        "bad history size",
    )
    words = [x for x, _ in prior] + [x for x, _ in transcript] + list(queries)
    require(len(set(words)) == len(words), "repeated input")
    for x, y in prior:
        require(sorted(x) == sorted(y), "invalid prior")
    memory = [list(pair) for pair in prior]
    for x, reply in transcript:
        memory = observe(memory, x, reply, "within")
    start = process_time_ns()
    prior_forecast = Forecast(prior)
    base = Forecast(memory)
    ranks = [[f.predict(x)[0] for x in queries] for f in (base, prior_forecast)]
    orders, weights, examined = support(prior)
    # Build all predictions once. No learner can buy an additional mapping.
    values = np.array([encode(x) for x in words], dtype=np.uint16)
    bits = ((values[:, None] >> np.arange(7, -1, -1)) & 1).astype(np.uint8)
    table = np.packbits(bits[4:, orders], axis=-1).squeeze(-1)
    hits = np.ones((3, len(weights)), dtype=bool)
    allowed = hits.copy()
    for i, (_, reply) in enumerate(transcript):
        for q, bit in reply.items():
            if not q:
                continue
            same = table[i] == encode(q)
            if bit == "1":
                hits[i] &= same
            else:
                allowed[i] &= ~same
    allowed &= hits
    votes, length, resets = condition(weights, hits, allowed)
    shared_ns = process_time_ns() - start
    arms = {}
    for mode in ARMS:
        start = process_time_ns()
        ranking = ranks[int(mode in ("last", "suffix", "filter"))]
        first = [r[0] for r in ranking]
        fallback = False
        survivors = 0
        if mode != "baseline":
            w = votes[mode]
            survivors = int(np.count_nonzero(w))
            fallback = not survivors
            if survivors:
                total = w.sum()
                for j, r in enumerate(ranking):
                    scores = np.bincount(table[3 + j], weights=w, minlength=256) / total
                    first[j] = max(r, key=lambda q: round(float(scores[encode(q)]), 12))
        arms[mode] = {
            "first": first,
            "fallback": fallback,
            "survivors": survivors,
            "examined": examined if mode != "baseline" else 0,
            "cpu_ns": process_time_ns() - start,
        }
    return arms, {
        "shared_ns": shared_ns,
        "orders": len(weights),
        "suffix_length": length,
        "resets": resets,
        "positive_count": int(sum("1" in a.values() for _, a in transcript)),
    }
