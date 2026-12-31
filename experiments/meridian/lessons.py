"""A fresh latent task per row. Query answers never appear in the features."""

import torch
import torch.nn.functional as F

TRAIN = ("prefix", "suffix", "transform", "rare", "two", "stable", "drift", "elastic")
PANELS = TRAIN + ("three", "independent", "switch", "reversal", "long", "new_length")


def lesson(seed, b, device, kind):
    gen = torch.Generator(device=device).manual_seed(seed)

    def rand(*shape):
        return torch.rand(b, *shape, device=device, generator=gen)

    def perm(n):
        return rand(n, 8).argsort(-1)

    # Sample unique words modulo complements. No held-out copy or inverted twin.
    ids = rand(127).topk(24).indices + 1
    x = (ids[:, :, None] >> torch.arange(8, device=device)) & 1
    x = x ^ (rand(24, 1) < 0.5).long()
    features = torch.zeros(b, 23, 20, device=device)
    query = x[:, 23]
    features[:, -1, :8] = 2 * query - 1
    features[:, -1, 19] = 1
    valid = torch.ones(b, 8, device=device)
    if kind in ("prefix", "suffix", "reversal", "long"):
        n = 4 if kind == "long" else 2
        pattern = (rand(1, n) < 0.5).long()
        head = (x[:, :, :n] == pattern).all(-1)
        tail = (x[:, :, -n:] == pattern).all(-1)
        y = head if kind == "prefix" else tail
        if kind == "reversal":
            y[:, :11] = head[:, :11]
        features[:, :22, :8] = 2 * x[:, :22] - 1
        features[:, :22, 8] = y[:, :22].float() * 2 - 1
        features[:, :, 16] = 1
        valid[:, 1:] = 0
        return features, y[:, -1:].float().expand(-1, 8), valid
    if kind in ("transform", "elastic", "new_length", "drift"):
        order = perm(2)
        o = order[:, :1].expand(-1, 24, -1).clone()
        if kind == "drift":
            o[:, 14:] = order[:, 1:2]
        y = x.gather(2, o)
        if kind in ("elastic", "new_length"):
            width = 5 if kind == "new_length" else 6
            flipped = rand(width).argmax(-1)
            y = y ^ (torch.arange(8, device=device) == flipped[:, None]).long()[:, None]
            valid[:, width:] = 0
        features[:, :22, :8] = 2 * x[:, :22] - 1
        features[:, :22, 8:16] = (2 * y[:, :22] - 1) * valid[:, None]
        features[:, :22, 17] = 1
        return features, y[:, -1].float(), valid
    if kind not in ("stable", "two", "rare", "switch", "three", "independent"):
        raise ValueError(kind)
    rules = perm(8)
    history = {
        "stable": [0] * 4,
        "rare": [1, 1, 1, 0],
        "two": [0, 0, 1, 1],
        "switch": [0, 0, 1, 1],
        "three": [0, 1, 1, 2],
        "independent": [1, 2, 3, 4],
    }[kind]
    idx = torch.tensor(history, device=device)[rand(4).argsort(-1)]
    prior = x[:, :4].gather(-1, rules.gather(1, idx[..., None].expand(-1, -1, 8)))
    features[:, :4, :8] = 2 * x[:, :4] - 1
    features[:, :4, 8:16] = 2 * prior - 1
    features[:, :4, 17] = 1
    # Six public guesses per purchase, uniformly drawn without replacement
    # among the words with this Hamming weight. The original DIA bridge
    # separately tests the acquired within-group policy.
    words = x[:, 4:7]
    choice = (
        torch.arange(256, device=device)[:, None] >> torch.arange(8, device=device)
    ) & 1
    possible = choice.sum(-1) == words.sum(-1, keepdim=True)
    candidates = choice[rand(3, 256).masked_fill(~possible, -1).topk(6).indices]
    teacher = rules[
        :,
        [5, 6, 7]
        if kind == "independent"
        else [1, 1, 0]
        if kind == "switch"
        else [0, 0, 0],
    ]
    hit = (words.gather(-1, teacher)[:, :, None] == candidates).all(-1)
    replies = features[:, 4:22].view(b, 3, 6, 20)
    replies[:, :, :, :8] = 2 * words[:, :, None] - 1
    replies[:, :, :, 8:16] = 2 * candidates - 1
    replies[:, :, :, 18] = hit.float() * 2 - 1
    return features, query.gather(1, rules[:, 0]).float(), valid


def intervene(x, arm):
    if arm == "full":
        return x
    z = x.clone()
    if arm == "positive":
        z[:, :, 8:16].masked_fill_((x[:, :, 18] < 0)[..., None], 0)
    elif arm == "shuffled":
        z[:, :4] = z[:, :4].roll(1, 0)
    elif arm == "recent":
        z[:, :16] = 0
    elif arm == "scratch":
        z[:, :-1] = 0
    else:
        raise ValueError(arm)
    return z


def objective(model, x, y, mask):
    return (
        F.binary_cross_entropy_with_logits(model(x)[:, -1], y, reduction="none") * mask
    ).sum() / mask.sum()


def fixture():
    result = {}
    for name, seed in [("train", 130001), ("eval", 130002)]:
        x, y, _ = lesson(seed, 32, "cpu", "transform")
        # Solve the fully observed column match independently.
        rows = []
        for i, (a, target) in enumerate(zip(x, y, strict=True)):
            source = a[:-1, :8].T.tolist()
            if len({tuple(c) for c in source}) != 8:
                continue
            order = [source.index(col) for col in a[:-1, 8:16].T.tolist()]
            rows.append(
                {
                    "parent_id": f"{name}/{i}",
                    "prompt": a.tolist(),
                    "gold": "".join(str(int(v)) for v in target),
                    "oracle_expected": "".join(str(int(a[-1, j] > 0)) for j in order),
                }
            )
        result[name] = rows
    return result


@torch.no_grad()
def grade(model, seed, n=512):
    device = next(model.parameters()).device
    model.eval()
    result = {}
    for i, kind in enumerate(PANELS):
        rows = {}
        for k in range(0, n, 64):
            x, y, mask = lesson(seed + 100 * i + k // 64, min(n - k, 64), device, kind)
            for mode in ("full", "positive", "shuffled", "recent", "scratch"):
                p = model(intervene(x, mode))[:, -1].sigmoid()
                require_finite = torch.isfinite(p).all()
                if not require_finite:
                    raise FloatingPointError(kind)
                correct = (((p > 0.5) == y.bool()) | ~mask.bool()).all(-1)
                confidence = (
                    torch.where(p > 0.5, p, 1 - p).masked_fill(~mask.bool(), 1).prod(-1)
                )
                accepted = confidence >= 0.8
                scores = torch.stack(
                    [
                        correct.float(),
                        ((p - y).square() * mask).sum(-1) / mask.sum(-1),
                        accepted.float(),
                        (accepted & ~correct).float(),
                        (confidence - correct.float()).square(),
                    ],
                    1,
                )
                rows.setdefault(mode, []).append(scores.cpu())
        result[kind] = {}
        for mode, parts in rows.items():
            vals = torch.cat(parts)
            result[kind][mode] = dict(
                zip(
                    (
                        "exact",
                        "bit_brier",
                        "coverage80",
                        "wrong_accepted_fraction",
                        "confidence_brier",
                    ),
                    vals.mean(0).tolist(),
                    strict=True,
                )
            )
            result[kind][mode]["correct"] = int(vals[:, 0].sum())
    return result


@torch.no_grad()
def active(model, seed, n=128):
    """Three demonstration purchases. Only the chosen answers enter the history."""
    model.eval()
    device = next(model.parameters()).device
    gen = torch.Generator(device=device).manual_seed(seed)
    ids = torch.rand(n, 127, device=device, generator=gen).topk(20).indices + 1
    words = (ids[..., None] >> torch.arange(8, device=device)) & 1
    words = words ^ (torch.rand(n, 20, 1, device=device, generator=gen) < 0.5).long()
    order = torch.rand(n, 8, device=device, generator=gen).argsort(-1)

    def teacher(xs):
        return xs.gather(-1, order[:, None].expand_as(xs))

    results = {}
    for policy in ("random", "uncertain"):
        history = torch.zeros(n, 23, 20, device=device)
        history[:, :4, :8] = 2 * words[:, :4] - 1
        history[:, :4, 8:16] = 2 * teacher(words[:, :4]) - 1
        history[:, :4, 17] = 1
        used = torch.zeros(n, 8, device=device, dtype=torch.bool)

        def predict(candidates, history=history):
            batch = history[:, None].expand(n, 8, 23, 20).clone()
            batch[:, :, -1, :8] = candidates * 2 - 1
            batch[:, :, -1, 19] = 1
            return (
                torch.cat(
                    [model(chunk)[:, -1] for chunk in batch.flatten(0, 1).split(128)]
                )
                .view(n, 8, 8)
                .sigmoid()
            )

        choices = []
        for turn in range(3):
            pool = words[:, 4:12]
            p = predict(pool)
            # Same forward passes, different selection. Pool order is randomized.
            rank = (
                (p * (1 - p)).sum(-1)
                if policy == "uncertain"
                else torch.zeros_like(p[:, :, 0])
            )
            chosen = rank.masked_fill(used, -1).argmax(-1)
            used.scatter_(1, chosen[:, None], True)
            chosen_word = pool[torch.arange(n, device=device), chosen]
            history[:, 4 + turn, :8] = chosen_word * 2 - 1
            history[:, 4 + turn, 8:16] = teacher(chosen_word[:, None])[:, 0] * 2 - 1
            history[:, 4 + turn, 17] = 1
            choices.append(chosen.cpu().tolist())
        correct = (
            ((predict(words[:, 12:]) > 0.5) == teacher(words[:, 12:]).bool())
            .all(-1)
            .sum(-1)
        )
        results[policy] = {
            "choices": choices,
            "by_history": correct.tolist(),
            "total": int(correct.sum()),
            "queries": 8 * n,
        }
    return results


@torch.no_grad()
def bridge(model, n=24):
    """Direct test on new DIA-12 history transcripts. No solution in model inputs."""
    from experiments.dia03.active_study import independent_target, teach, world

    def bits(s):
        return [1 if c == "s" else -1 for c in s]

    result = {}
    device = next(model.parameters()).device
    for index, kind in enumerate(("rare", "recurring", "stable", "independent")):
        for mode in ("within", "random"):
            xs, ys = [], []
            for seed in range(40000 + index * 100, 40000 + index * 100 + n):
                case = world(kind, seed)

                def ask(word, guesses, case=case):
                    truth = independent_target(
                        word, case.orders[case.words.index(word)]
                    )
                    return {q: str(int(q == truth)) for q in guesses}

                steps, _ = teach(case.prior, case.pool, ask, mode, False)
                rows = [bits(x) + bits(y) + [0, 1, 0, 0] for x, y in case.prior]
                for s in steps:
                    for guess in s["queries"][1:]:
                        rows.append(
                            bits(s["word"])
                            + bits(guess)
                            + [0, 0, 2 * int(s["reply"][guess]) - 1, 0]
                        )
                for word in case.test:
                    xs.append(rows + [bits(word) + [0] * 11 + [1]])
                    ys.append(bits(case.answer(word)))
            x = torch.tensor(xs, dtype=torch.float, device=device)
            y = torch.tensor(ys, device=device) > 0
            record = {}
            for arm in ("full", "positive", "recent", "scratch", "shuffled"):
                data = intervene(x, arm)
                if arm == "shuffled":
                    data[:, :4] = x[:, :4].roll(8, 0)
                pred = torch.cat([model(z)[:, -1] for z in data.split(64)])
                score = ((pred > 0) == y).all(-1).view(n, 8).sum(1)
                record[arm] = {
                    "exact": float(score.sum()) / (n * 8),
                    "by_history": score.tolist(),
                }
            result["DIA12_" + kind + "_" + mode] = record
    return result
