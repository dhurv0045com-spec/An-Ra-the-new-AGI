"""Matched pressure tests on synthetic interleaved streams with held-out probes."""

import torch, random, json, sys
from pathlib import Path
from collections import Counter
from neural_stream import setup
from neural_memory import NeuralMemory
from consolidate import ConsolidatingMemory, ElasticMemory


def run(seed, net, sense, case, mode):
    rng = random.Random(seed)
    g = torch.Generator().manual_seed(8000 * seed)
    contexts, skills, noise = {
        "distinct": (32, 32, 0.0),
        "shared": (40, 8, 0.0),
        "noisy": (32, 24, 0.1),
        "overload": (64, 48, 0.0),
    }[case]
    codes = torch.tensor(rng.sample(range(256), skills))
    labels = (codes[:, None] // torch.tensor([1, 4, 16, 64])) % 4
    latent = torch.randn(contexts, 8, generator=g)

    def views(ids):
        return sense(
            latent[ids],
            torch.randn(len(ids), 8, generator=g),
            torch.randn(len(ids), 8, generator=g),
        )

    ids = []
    for end in range(8, contexts + 1, 8):
        chunk = list(range(end - 8, end)) * 2 + list(range(end))
        rng.shuffle(chunk)
        ids += chunk
    xs = views(ids)
    probes = views(torch.arange(contexts).repeat_interleave(4))
    truth = labels[torch.arange(contexts).repeat_interleave(4) % skills]
    if mode == "elastic":
        m = ElasticMemory(net)
    elif mode in ("merge", "early"):
        m = ConsolidatingMemory(net)
    else:
        m = NeuralMemory.compact(net, mode)
    previous = m.predict(probes)
    cnt = Counter()
    transition = None
    for t, (cid, x) in enumerate(zip(ids, xs)):
        target = labels[cid % skills]
        visits = [0] * 4

        def ask(i):
            rnd = random.Random(f"{seed}/{t}/{i}/{visits[i]}")
            visits[i] += 1
            return (
                (int(target[i]) + rnd.randint(1, 3)) % 4
                if rnd.random() < noise
                else int(target[i])
            )

        merged = getattr(m, "merged", False)
        before = m.cursor.tolist()
        action, q, _ = m.observe(x, ask, 16 if noise else 4, noise)
        assert q == sum(visits)
        cnt[action] += 1
        cnt["queries"] += q
        if mode == "early" and not merged:
            m.consolidate()
        if getattr(m, "merged", False) and not merged:
            transition = dict(step=t + 1, before=before, after=m.cursor.tolist())
        if action in ("grow", "reuse"):
            if transition:
                cnt["since_merge"] += 1
                cnt["correct_since_merge"] += int(
                    torch.equal(m.predict(x[None])[0], target)
                )
            new = m.predict(probes)
            correct = (previous == truth).all(1)
            cnt["checks"] += int(correct.sum())
            cnt["lost"] += int((correct & ~(new == truth).all(1)).sum())
            cnt["changed"] += int(
                ((previous[:, 0] >= 0) & (previous != new).any(1)).sum()
            )
            previous = new
        assert m.nbytes() <= 14336
    if mode != "fifo":
        assert cnt["changed"] == 0
    cnt["exact"] = int((previous == truth).all(1).sum())
    cnt["abstain"] = int((previous[:, 0] < 0).sum())
    cnt["wrong"] = len(previous) - cnt["exact"] - cnt["abstain"]
    cnt["total"] = len(previous)
    return dict(
        seed=seed,
        case=case,
        mode=mode,
        arrival_count=len(ids),
        counts=dict(cnt),
        merge=transition,
        bytes=m.nbytes(),
        occupied=m.cursor.tolist(),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows = []
    for seed in (1409, 1423, 1427, 1429, 1433, 1439, 1447, 1451):
        net, sense = setup(seed)
        for case in ("distinct", "shared", "noisy", "overload"):
            for mode in ("merge", "protected", "early", "fifo", "elastic"):
                rows.append(run(seed, net, sense, case, mode))
        print(seed, flush=True)
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=1) + "\n")
