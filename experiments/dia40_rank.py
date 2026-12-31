"""DIA-40. Rank a common set of programs using eight public measurements."""

from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from experiments import dia38

FEATURES = (
    "prefix_errors",
    "recent_errors",
    "last_error",
    "gates",
    "survivor",
    "incumbent",
    "guard",
    "consistent35",
)
WEIGHTS = Path(__file__).with_name("dia40_weights.json")


def options(mask, labels, history, survivors, incumbent, guard, x, y):
    """Build a menu from public answers. No scores from the judge are passed in."""
    kept = {node[2] for node in survivors}
    base, final = map(dia38.scalar, (incumbent, guard))
    choices = {final: guard}
    choices.setdefault(base, incumbent)
    for expr, _, table in survivors:
        choices.setdefault(table, expr)
    matrix = []
    for table, expr in choices.items():
        prefix = ((table & mask) ^ labels).bit_count()
        recent = sum(table >> q & 1 != a for q, a in history)
        matrix.append(
            (
                prefix,
                recent,
                int(table >> x & 1 != y),
                len(expr) // 2,
                int(table in kept),
                int(table == base),
                int(table == final),
                int(prefix + recent == 0),
            )
        )
    return tuple(choices.values()), np.asarray(matrix, dtype=float)


@lru_cache(maxsize=1)
def weights():
    data = json.loads(WEIGHTS.read_bytes())
    if tuple(data["features"]) != FEATURES:
        raise ValueError("feature drift")
    result = {}
    for name in ("learned", "shuffled"):
        w = np.asarray(data[name]["coefficients"], dtype=float)
        if w.shape != (len(FEATURES),) or not np.isfinite(w).all():
            raise ValueError("malformed coefficients")
        w.setflags(write=False)
        result[name] = w
    return result


def rank(menu):
    programs, matrix = menu
    scores = {k: int(np.argmax(matrix @ w)) for k, w in weights().items()}
    scores["guard"] = 0
    scores["penalty"] = int(np.argmin(2 * matrix[:, :3].sum(axis=1) + matrix[:, 3]))
    return {k: programs[i] for k, i in scores.items()}
