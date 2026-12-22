"""Blind online streams. The evaluator owns the latent context and held-out probes."""

import torch, json, sys, random
from pathlib import Path
from collections import Counter
from neural_memory import NeuralMemory, calibrate


def setup(seed):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed * 77)
    rot = torch.linalg.qr(torch.randn(16, 16, generator=g)).Q

    def sense(signal, nuisance, noise):
        return torch.cat([signal + 0.10 * noise, nuisance * 1.5], 1) @ rot

    def views():
        x = torch.randn(64, 8, generator=g)
        return [
            sense(x, torch.randn(64, 8, generator=g), torch.randn(64, 8, generator=g))
            for _ in range(2)
        ]

    return calibrate(views), sense


def trial(seed, net, sense, policy, regime, noise, packed=False):
    rng = random.Random(seed)
    g = torch.Generator().manual_seed(9999 * seed)
    centers = torch.randn(16, 8, generator=g)
    # Two distinct contexts share a function. Paired ambiguous cues differ in function.
    rules = torch.tensor(rng.sample(range(256), 8))
    targets = (rules[:, None] // torch.tensor([1, 4, 16, 64])) % 4
    if regime == "ambiguous":
        centers[1::2] = centers[::2]

    def generate(ids):
        x = centers[ids]
        return sense(
            x,
            torch.randn(x.shape, generator=g),
            torch.randn(x.shape, generator=g) * (3 if regime == "drift" else 1),
        )

    # Random interleaving with revisits. No reset or task IDs passed to the learner.
    order = []
    for size in (8, 12, 16, 16):
        ids = list(range(size)) * 2
        rng.shuffle(ids)
        order.extend(ids)
    stream = generate(order)
    probes = generate(torch.arange(16).repeat_interleave(8))
    truth = targets[torch.arange(16).repeat_interleave(8) % 8]
    m = (
        NeuralMemory.compact(net, policy)
        if packed
        else NeuralMemory(net, policy=policy)
    )
    size = m.nbytes()
    prev = m.predict(probes)
    cnt = Counter()
    cuts = []
    for t, (cid, x) in enumerate(zip(order, stream)):
        y = targets[cid % 8]
        pre = m.predict(x[None])[0]
        cnt["pre"] += int(torch.equal(pre, y))
        calls = [0] * 4

        def ask(i):
            r = random.Random(f"{seed}/{t}/{i}/{calls[i]}")
            calls[i] += 1
            return (
                (int(y[i]) + r.randint(1, 3)) % 4 if r.random() < noise else int(y[i])
            )

        action, q, reject = m.observe(x, ask, budget=16 if noise else 4, noise=noise)
        assert q == sum(calls)
        cnt[action] += 1
        cnt["queries"] += q
        cnt["reject"] += int(reject)
        cnt["wrong_hit"] += int(action == "hit" and not torch.equal(pre, y))
        after = m.predict(x[None])[0]
        cnt["post"] += int(torch.equal(after, y))
        if action in ("reuse", "grow"):
            assert m.nbytes() == size
            new = m.predict(probes)
            was = (prev == truth).all(1)
            cnt["old_correct_checks"] += int(was.sum())
            cnt["lost"] += int((was & ~(new == truth).all(1)).sum())
            cnt["changed"] += int(((prev[:, 0] >= 0) & (prev != new).any(1)).sum())
            prev = new
        if t + 1 in (16, 40, 72, 104):
            cuts.append(
                dict(
                    step=t + 1,
                    capacity=m.cursor.tolist(),
                    correct=int((prev == truth).all(1).sum()),
                )
            )
    cnt["final"] = int((prev == truth).all(1).sum())
    cnt["silent"] = int((prev[:, 0] < 0).sum())
    cnt["wrong"] = 128 - cnt["final"] - cnt["silent"]
    assert policy in ("fifo", "nearest") or cnt["changed"] == 0
    return dict(
        seed=seed,
        policy=policy,
        regime=regime,
        noise=noise,
        packed=packed,
        bytes=size,
        counts=dict(cnt),
        cuts=cuts,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows = []
    for seed in (1103, 1109, 1117, 1123, 1129, 1151, 1153, 1163):
        net, sense = setup(seed)
        for regime in ("separated", "drift", "ambiguous"):
            for noise in (0.0, 0.1):
                for policy in ("protected", "nearest", "private", "fifo", "raw"):
                    rows.append(trial(seed, net, sense, policy, regime, noise))
        print(seed, flush=True)
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=1) + "\n")
