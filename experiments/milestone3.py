"""DIA-20 to DIA-23. Frozen neural acquisition, online strategy selection, two-step control."""

import torch

from experiments.janus_unified.lessons import teach

READERS = ("janus", "history", "recent", "pooled")
STAGES = ("birth", "ten", "equal", "override", "hundred")
PANELS = ("permutation", "fanout", "reversal")


def apply_rule(x, rule):
    return x.gather(2, rule[:, None, :].expand_as(x))


def generate(seed, n, persistent, fanout):
    g = torch.Generator().manual_seed(seed)

    def rand(*dims):
        return torch.rand(n, *dims, generator=g)

    ids = rand(127).topk(21).indices + 1
    x = (((ids[..., None] >> torch.arange(8)) & 1).float() * 2 - 1) * torch.where(
        rand(21, 1) < 0.5, -1.0, 1.0
    )
    orders = rand(2, 8).argsort(-1)
    if fanout:
        # At least one repeated parent and at least one unused input.
        orders = torch.randint(8, (n, 2, 8), generator=g)
        duplicate = orders.sort(-1).values.diff(dim=-1).eq(0).any(-1)
        orders[:, :, 7] = torch.where(duplicate, orders[:, :, 7], orders[:, :, 0])
    old = orders[:, 0]
    current = old if persistent else orders[:, 1]
    h = torch.zeros(n, 13, 20)
    h[:, :4, :8] = x[:, :4]
    h[:, :4, 8:16] = apply_rule(x[:, :4], old)
    h[:, :4, 17] = 1
    # Candidate generator sees only the input, never the target output.
    words = ((torch.arange(256)[:, None] >> torch.arange(8)) & 1).float() * 2 - 1
    valid = words.sum(-1) == x[:, 4].sum(-1, keepdim=True)
    guesses = words[rand(256).masked_fill(~valid, -1).topk(6).indices]
    h[:, 4:10, :8] = x[:, 4:5]
    h[:, 4:10, 8:16] = guesses
    h[:, 4:10, 18] = (guesses == apply_rule(x[:, 4:5], current)).all(-1).float() * 2 - 1
    pool = x[:, 5:13]
    responses = apply_rule(pool, current)
    corrupt = rand(8, 8) < 0.15
    if persistent:
        responses = responses.masked_scatter(corrupt, -responses[corrupt])
    target = apply_rule(x[:, 13:], current)
    goal = torch.where(rand(8) < 0.5, -1.0, 1.0)
    return h, pool, responses, x[:, 13:], target, current, goal


def edges(h):
    corr = h[:, :, 8:16, None] * h[:, :, None, :8]
    past = corr[:, :4].sum(1)
    recent = corr[:, 10:].sum(1) + (
        corr[:, 4:10] * (h[:, 4:10, 18, None, None] > 0)
    ).sum(1)
    return torch.stack([past, recent, past + recent], 1).mul(3).softmax(-1)


def forecast(model, h, q):
    neural = model(h, q)[0]
    other = (q[:, None] @ edges(h).transpose(-1, -2) + 1) * 0.5
    return torch.cat([neural[:, None], other], 1)


def acquire(model, h, pool, responses, q):
    used = torch.zeros(len(h), 8, dtype=torch.bool)
    rows = torch.arange(len(h))
    choices = []
    answers = []
    for t in range(3):
        p = model(h, pool)[0]
        i = (p * (1 - p)).sum(-1).masked_fill(used, -1).argmax(-1)
        choices.append(i.tolist())
        used[rows, i] = True
        teach(h, t, pool[rows, i], responses[rows, i])
        if t != 1:
            answers.append(forecast(model, h, q))
    return torch.stack(answers, 1), choices


def learn(p, y):
    # Task outcomes become available only after predictions have been made.
    losses = (p - (y[:, None, None] + 1) / 2).square().mean((-1, -2))
    return {
        name: losses[:n].mean(0).argmin(-1).tolist()
        for name, n in (("ten", 10), ("hundred", 100))
    }


def plans(model, h, reader, start, goal):
    flips = 1 - 2 * torch.eye(8)

    def predict(q):
        if reader == 0:
            return 2 * model(h, q)[0] - 1
        return q @ edges(h)[:, reader - 1].transpose(1, 2)

    first = predict(start[:, None] * flips)
    second = predict((first[:, :, None] * flips).flatten(1, 2)).view(-1, 8, 8, 8)
    scores = (second * goal[:, None, None]).sum(-1)
    best = scores.flatten(1).argmax(1)
    greedy = (first * goal[:, None]).sum(-1).argmax(-1)
    rows = torch.arange(len(h))
    return {
        "lookahead": (best // 8, best % 8),
        "greedy": (greedy, scores[rows, greedy].argmax(1)),
    }


def judge(actions, start, goal, rule):
    state = start.clone()
    for a in actions:
        state[torch.arange(len(state)), a] *= -1
        state = state.gather(1, rule)
    return int((state == goal).sum())


def evidence(h, count):
    # Marginalize independently over the eight possible parents of each bit.
    past = h[:, :4, 8:16, None] == h[:, :4, None, :8]
    old = past.all(1).double()
    old = old / old.sum(-1, keepdim=True)
    new = h[:, 10 : 10 + count]
    errors = (new[:, :, 8:16, None] != new[:, :, None, :8]).sum(1).double()
    same = (old * 0.15**errors * 0.85 ** (count - errors)).sum(-1)
    changed = (0.005**errors * 0.995 ** (count - errors)).mean(-1)
    return (same.log() - changed.log()).sum(-1)


@torch.no_grad()
def lifetime(model, i, smoke):
    offset = 150000 if smoke else 50000
    stable = i % 2 == 0
    h, x, y, q, t, _, _ = generate(410000 + offset + i, 100, stable, False)
    p, _ = acquire(model, h, x, y, q)
    selected = learn(p, t)
    result = {"persistent": stable, "selected": selected, "panels": {}}
    for j, panel in enumerate(PANELS):
        h, x, y, q, t, rule, goal = generate(
            420000 + offset + 10000 * j + i, 16, stable != (panel == "reversal"), j > 0
        )
        p, choices = acquire(model, h, x, y, q)
        scores = {}
        for m in (*READERS, *STAGES):
            scores[m] = []
            for k in range(2):
                if m in ("equal", "override"):
                    odds = evidence(h, 1 + 2 * k)
                    if m == "override":
                        odds += torch.log(torch.tensor(4.0)) * (
                            -1 if selected["hundred"][k] == 2 else 1
                        )
                    pred = torch.where(
                        (odds >= 0)[:, None, None], p[:, k, 3], p[:, k, 2]
                    )
                elif m == "birth":
                    pred = p[:, k].mean(1)
                else:
                    idx = READERS.index(m) if m in READERS else selected[m][k]
                    pred = p[:, k, idx]
                exact = ((pred > 0.5) == (t > 0)).all(-1)
                scores[m].append(
                    {
                        "correct": int(exact.sum()),
                        "first": bool(exact[0, 0]),
                        "bits": int(((pred > 0.5) == (t > 0)).sum()),
                    }
                )
        reader = selected["hundred"][1]
        actions = plans(model, h, reader, q[:, 0], goal)
        control = {
            name: judge(pair, q[:, 0], goal, rule) for name, pair in actions.items()
        }
        inferred = edges(h)[:, 1].argmax(-1)
        result["panels"][panel] = {
            "scores": scores,
            "choices": choices,
            "plan": control,
            "parents_correct": int((inferred == rule).sum()),
        }
    return result
