"""Counter-addressed permutations. No labels or paths in the context before a query."""

import numpy as np

LENGTH = 128
BATCH = 512
SEEDS = (7, 19)
DEPTHS = (1, 2, 3, 4, 6, 8)
VIEWS = ("random", "reverse", "rename", "sham", "last", "first", "compact")
PANELS = (1, 3, 8, 12)


def graph(rng, n):
    # Uniform sample without replacement. Unique keys and destinations within a graph.
    nodes = rng.random((n, 240)).argsort(1)[:, :48] + 16
    order = rng.random((n, 48)).argsort(1)
    return nodes, order


def render(nodes, order, dest):
    i = np.arange(len(nodes))[:, None]
    return np.stack([nodes[i, order], dest[i, order]], axis=-1).reshape(len(nodes), 96)


def batch(seed, step, n=BATCH):
    rng = np.random.default_rng([1101, seed, step])
    nodes, order = graph(rng, n)
    starts = rng.random((n, 48)).argsort(1)[:, :8]
    depths = rng.choice(DEPTHS, (n, 8))
    i = np.arange(n)[:, None]
    x = np.empty((n, 129), np.int32)
    x[:, 0] = 0
    x[:, 1:97] = render(nodes, order, np.roll(nodes, -1, 1))
    x[:, 97::4], x[:, 98::4] = depths, nodes[i, starts]
    x[:, 99::4], x[:, 100::4] = nodes[i, (starts + depths) % 48], 15
    return x


def panel(depth, view, n=256, split=2):
    # Shared parents across views. Each family changes only query or terminal destinations.
    rng = np.random.default_rng([1102, split, depth])
    nodes, order = graph(rng, n)
    if view == "reverse":
        order = order[:, ::-1]
    elif view == "rename":
        nodes = 16 + (nodes - 16 + 91) % 240
    elif view in ("last", "first", "compact"):
        order = np.concatenate(
            [order[order != depth - 1].reshape(n, 47), np.full((n, 1), depth - 1)], 1
        )
        if view == "first":
            order = order[:, ::-1]
    elif view not in VIEWS:
        raise ValueError(view)
    dest = np.roll(nodes, -1, 1)
    if view == "sham":
        dest[:, [18, 42]] = dest[:, [42, 18]]
    x = np.zeros((n, 4, 128), np.int32)
    y = np.empty((n, 4), np.int32)
    for swap in (0, 1):
        if swap:
            dest[:, [depth - 1, 24 + depth - 1]] = dest[:, [24 + depth - 1, depth - 1]]
        facts = render(nodes, order, dest)
        for q in (0, 1):
            j = 2 * swap + q
            x[:, j, 1:97] = facts
            x[:, j, 97] = depth
            x[:, j, 98] = nodes[:, 24 * q]
            y[:, j] = nodes[:, 24 * (q ^ swap) + depth]
    if view == "compact":
        # Keep just the two paths, in their original relative order. No prefix padding.
        take = order % 24 < depth
        edges = x[:, :, 1:97].reshape(n, 4, 48, 2)
        selected = edges.transpose(0, 2, 1, 3)[take].reshape(n, 2 * depth, 4, 2)
        x = np.concatenate(
            [
                x[:, :, :1],
                selected.transpose(0, 2, 1, 3).reshape(n, 4, 4 * depth),
                x[:, :, 97:99],
            ],
            2,
        )
    return x, y


def oracle(x):
    rows = x.reshape(-1, x.shape[-1])[:, :99]
    keys, vals = rows[:, 1:-2:2], rows[:, 2:-2:2]
    z = rows[:, -1]
    for k in range(int(rows[:, -2].max())):
        match = keys == z[:, None]
        if not (match.sum(1) == 1).all():
            raise ValueError("ambiguous path")
        z = np.where(k < rows[:, -2], vals[np.arange(len(z)), match.argmax(1)], z)
    return z.reshape(x.shape[:-1])
