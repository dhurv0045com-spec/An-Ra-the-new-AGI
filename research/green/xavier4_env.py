"""Private test simulators for Xavier 4."""

from random import Random

from .xavier3_env import environment


def modified(seed, kind):
    rng = Random(seed)
    order = rng.sample(range(8), 8)
    sites = rng.sample(range(4), 4)
    mask = 255 if seed % 2 else 0
    base = environment("panel")

    def step(s, a):
        if kind == "interface":
            return base(s ^ mask, order[a]) ^ mask
        if a < 4:
            return s ^ (1 << a)
        return s ^ (1 << a) if (s & 3) == sites[a - 4] else s

    return step
