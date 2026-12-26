"""Question selection from useful continuations. No judge, target code or labels imported."""

from itertools import product

from .loom import request


def patterns(policy, alphabet):
    """Extract repeatable prefix edits from adjacent useful suffixes.

    Retain both possible renamings. Never assume which symbol plays which role.
    """
    if len(alphabet) != 2:
        raise ValueError("Binary alphabet required")
    votes = {}
    for long, weight in policy.items():
        for cut in range(1, len(long)):
            block, tail = long[:cut], long[cut:]
            if tail not in policy or set(long) - set("01"):
                continue
            # Collapse equivalent chains into the shortest observed representation.
            if any(
                block == block[:i] * (len(block) // i) for i in range(1, len(block))
            ):
                continue
            while tail.startswith(block) and tail[len(block) :] in policy:
                tail = tail[len(block) :]
            for order in (alphabet, alphabet[::-1]):
                a, b = ("".join(order[int(c)] for c in code) for code in (block, tail))
                votes[a, b] = votes.get((a, b), 0.0) + weight / len(long)
    return [list(k) for k in sorted(votes, key=lambda k: (-votes[k], k))[:8]]


def universal(alphabet):
    """Fresh control. No knowledge of the old tasks."""
    return [
        ["".join(x), y]
        for n in (1, 2)
        for x in product(alphabet, repeat=n)
        for y in ("", *alphabet)
        if n == 1 or x[0] != x[1]
    ]


def propose(job):
    """Call only between consistent hypotheses. Rank by changes already seen."""
    seen = job["seen"]
    best = None
    for index, (a, b) in enumerate(job["edits"]):
        replies = []
        for n in range(17):
            w = a * n + b
            if len(w) > 20:
                break
            if w in seen:
                replies.append(seen[w])
                continue
            informative = job["adapt"] and len(set(replies)) > 1
            rank = (n / (3 if informative else 1), index)
            if best is None or rank < best[0]:
                best = (rank, w)
            break
    return best[1] if best else None


def probe(job):
    checks = job["checks"]
    fallback = request(job)
    if job["checks"] == checks:
        return fallback
    # Reserve every third free choice for unrelated behavior.
    if job["checks"] % 3:
        q = propose(job)
        if q is not None:
            job["waiting"] = q
            return q
    return fallback


def begin(mind, alphabet, seed, mode):
    if mode not in ("adaptive", "static", "fresh", "uniform"):
        raise ValueError(mode)
    edits = patterns(mind.policy, alphabet) if mode in ("adaptive", "static") else []
    if not edits:
        edits = universal(alphabet)
    mind.start(alphabet, seed, "reset")
    mind.live.update(edits=edits, adapt=mode in ("adaptive", "fresh"))
