"""Recover informative paths directly from stored procedures, without task IDs."""

from collections import Counter, deque

from .loom import request


def contrast(program):
    """Shortest word that changes the initial answer, if one exists."""
    queue = deque([(0, "")])
    visited = {0}
    while queue:
        state, path = queue.popleft()
        if program["out"][state] != program["out"][0]:
            return path
        for k, other in enumerate(program["next"][state]):
            if other not in visited:
                visited.add(other)
                queue.append((other, path + str(k)))
    return None


def extend(examples, alphabet):
    """Extrapolate insertions between two old words.

    Rank short edits first, with additional credit for successful intermediate
    predictions in the historical data. Equivalent edits vote only once per pair.
    """
    if len(alphabet) != 2:
        raise ValueError("Expected a binary alphabet")
    words = sorted(set(examples), key=lambda w: (len(w), w))
    scores = Counter()
    for a in words:
        for b in words:
            delta = len(b) - len(a)
            if delta <= 0:
                continue
            seen = set()
            for i in range(len(a) + 1):
                block = b[i : i + delta]
                if a[:i] + block + a[i:] != b:
                    continue
                hits = 1
                for copies in range(2, 10):
                    query = a[:i] + block * copies + a[i:]
                    if len(query) > 16:
                        break
                    if query in words:
                        hits += 1
                    elif query not in seen:
                        seen.add(query)
                        scores[query] += hits / (delta * copies)
    mapped = Counter()
    for code, score in scores.items():
        for order in (alphabet, alphabet[::-1]):
            mapped["".join(order[int(i)] for i in code)] += score
    return sorted(mapped, key=lambda q: (-mapped[q], len(q), q))


def prepare(mind, alphabet, seed):
    evidence = [
        contrast(p) for p in mind.bank if "next" in p and len(p["alphabet"]) == 2
    ]
    mind.start(alphabet, seed, "reset")
    mind.live["analogies"] = extend([w for w in evidence if w], alphabet)


def ask_analogy(job):
    checks = job["checks"]
    fallback = request(job)
    if job["checks"] == checks or job["checks"] % 3 == 0:
        return fallback
    # Once the constant explanation has been falsified, let the table refine.
    if len(set(job["seen"].values())) == 1:
        for q in job["analogies"]:
            if q not in job["seen"]:
                job["waiting"] = q
                return q
    return fallback
