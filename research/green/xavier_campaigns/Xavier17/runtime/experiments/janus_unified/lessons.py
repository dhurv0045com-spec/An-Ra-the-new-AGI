"""Public transcript plus a private teacher. No rule indices in learner inputs."""

import torch

TRAIN = ("stay", "switch", "two")
UNSEEN = ("rare", "alternating", "third")
PANELS = ("stay", "switch", *UNSEEN, "independent")


def episode(seed, n, kind):
    rng = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.rand(n, *shape, generator=rng)

    ids = rand(127).topk(21).indices + 1
    bits = torch.arange(8)
    x = ((ids[..., None] >> bits) & 1) ^ (rand(21, 1) < 0.5).long()
    rules = rand(18, 8).argsort(-1)
    schedule = {
        "stay": [0, 0, 0, 0],
        "switch": [1, 1, 1, 1],
        "two": [1, 1, 0, 0],
        "rare": [0, 1, 1, 1],
        "alternating": [0, 1, 0, 1],
        "third": [0, 1, 2, 2],
        "independent": [1, 2, 3, 4],
    }[kind]
    order = rules[
        :,
        schedule
        + ([5] + list(range(6, 14)) + [0] * 8 if kind == "independent" else [0] * 17),
    ]
    y = x.gather(-1, order)
    words = (torch.arange(256)[:, None] >> bits) & 1
    valid = words.sum(-1) == x[:, 4].sum(-1, keepdim=True)
    guesses = words[rand(256).masked_fill(~valid, -1).topk(6).indices]
    hits = (guesses == y[:, 4:5]).all(-1)
    h = torch.zeros(n, 13, 20)
    h[:, :4, :8] = 2 * x[:, :4] - 1
    h[:, :4, 8:16] = 2 * y[:, :4] - 1
    h[:, :4, 17] = 1
    h[:, 4:10, :8] = 2 * x[:, 4:5] - 1
    h[:, 4:10, 8:16] = 2 * guesses - 1
    h[:, 4:10, 18] = 2 * hits.float() - 1
    return (
        h,
        2 * x[:, 5:13].float() - 1,
        2 * y[:, 5:13].float() - 1,
        2 * x[:, 13:].float() - 1,
        y[:, 13:].float(),
    )


def teach(h, turn, x, y):
    h[:, 10 + turn, :8] = x
    h[:, 10 + turn, 8:16] = y
    h[:, 10 + turn, 17] = 1


def batch(seed, step, n):
    key = seed * 100000 + step
    h, pool, answers, q, y = episode(key, n, TRAIN[step % 3])
    for i in range(3):
        teach(h, i, pool[:, i], answers[:, i])
    lengths = torch.randint(
        4, (n,), generator=torch.Generator().manual_seed(key + 50000)
    )
    h[:, 10:] *= (torch.arange(3) < lengths[:, None])[..., None]
    return h, q[:, 0:1], y[:, 0:1]
