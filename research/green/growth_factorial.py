"""Factor growth timing, replay and channel initialization under matched streams."""

import json, random, sys, statistics, itertools
from pathlib import Path
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from growth import Learner, batch

SEEDS = (113, 127, 139, 151, 163, 179)
ARMS = list(
    itertools.product(
        ("early", "late", "matched", "fixed"), ("fresh", "prefix", "rotate")
    )
) + [("residual", "rotate"), ("sham", "rotate")]


def schedule(seed, timing):
    # Three activations. All matched schedules have identical channel-step area.
    choices = [x for x in itertools.combinations(range(1, 8), 3) if sum(x) == 12]
    if timing == "matched":
        return random.Random(seed).choice(choices)
    if timing in ("fixed", "wide"):
        return ()
    return (1, 3, 5) if timing == "early" else (2, 4, 6)


def fit(seed, reverse, timing, replay, curriculum=None, activations=None):
    torch.manual_seed(seed)
    m = Learner(8)
    if timing == "wide":
        m.active.fill_(5)
        m.mask[:, :5] = 1
    opt = torch.optim.Adam(m.parameters(), lr=0.01)
    events = schedule(seed, timing)
    order = list(range(8))[:: (-1 if reverse else 1)]

    if curriculum is not None:
        assert sorted(curriculum) == list(range(8))
        order = curriculum
        events = activations

    def sample(task, split, n=16):
        x, y = batch(seed, task, n, split, "cpu")
        return x, y, torch.full((n,), task, dtype=torch.long)

    panels = [sample(i, 900000 + i, 128) for i in range(8)]

    @torch.no_grad()
    def score(i):
        x, y, ids = panels[i]
        return int(((m(x, ids) > 0) == y).sum())

    banks = [sample(i, 400000 + i) for i in range(8)]
    cursors = [0] * 8
    first = {}
    area = 0
    for stage, task in enumerate(order):
        for j in range(128):
            t = stage * 128 + j
            x, y, ids = sample(task, 1000 + t)
            if stage and replay != "fresh":
                old = order[t % stage]
                start = cursors[old] % 16 if replay == "rotate" else 0
                cursors[old] += 4
                x, y, ids = [
                    torch.cat((u[:12], v[start : start + 4]))
                    for u, v in zip((x, y, ids), banks[old])
                ]
            if j == 0 and stage in events:
                with torch.no_grad():
                    k = int(m.active)
                    m.active.add_(1)
                    if timing in ("residual", "sham"):
                        err = y[:12].float() - torch.sigmoid(m(x[:12], ids[:12]))
                        if timing == "sham":
                            err = err[
                                torch.randperm(
                                    12,
                                    generator=torch.Generator().manual_seed(
                                        91 * seed + t
                                    ),
                                )
                            ]
                        direction = err @ x[:12]
                        m.trunk.weight[k].copy_(
                            F.normalize(direction, dim=0) * m.trunk.weight[k].norm()
                        )
                    m.mask[order[stage:], k] = 1
            area += int(m.active)
            opt.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(m(x, ids), y.float()).backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            locked = [p[:2].detach().clone() for p in m.trunk.parameters()]
            opt.step()
            if stage:
                with torch.no_grad():
                    for p, v in zip(m.trunk.parameters(), locked):
                        p[:2].copy_(v)
        first[task] = score(task)
    final = [score(i) for i in range(8)]
    return dict(
        seed=seed,
        reverse=reverse,
        timing=timing,
        replay=replay,
        events=events,
        active_steps=area,
        correct=final,
        after_task=[first[i] for i in range(8)],
        accuracy=sum(final) / 1024,
        shared=sum(final[:6]) / 768,
        novel=sum(final[6:]) / 256,
        forgetting=sum(first[i] - final[i] for i in order[:-1]) / (7 * 128),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    if "--wide" in sys.argv:
        controls = [
            fit(seed, rev, "wide", "rotate") for seed in SEEDS for rev in (False, True)
        ]
        Path(sys.argv[1]).write_text(json.dumps(controls, indent=1) + "\n")
        sys.exit(0)
    rows = []
    for seed in SEEDS:
        for rev in (False, True):
            for a, b in ARMS:
                rows.append(fit(seed, rev, a, b))
            print(seed, rev, len(rows), flush=True)
    Path(sys.argv[1]).write_text(
        json.dumps(dict(torch=str(torch.__version__), steps=1024, rows=rows), indent=1)
        + "\n"
    )
