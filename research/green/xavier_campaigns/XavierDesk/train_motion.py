"""Sequential, outcome-only learning with a fixed reservoir of past transition maps."""

import json
import random
from pathlib import Path

import torch
from torch import nn

from motion_env import GAINS, KINDS, make

BASE = Path(__file__).resolve().parent
device = "cuda"
assert torch.cuda.is_available()


def batch(tables, n, gen, k=None):
    y = tables[torch.randint(len(tables), (n,), device=device, generator=gen)]
    rows = torch.arange(44, device=device)
    keys = torch.rand((n, 44), device=device, generator=gen).argsort(dim=1)
    count = (
        torch.randint(1, 11, (n, 1), device=device, generator=gen) if k is None else k
    )
    mask = keys < count
    x = torch.zeros(n, 484, device=device)
    x.scatter_(1, rows * 11 + y, mask.float())
    return x, y, mask


def train(seed, replay):
    torch.manual_seed(seed)
    rand = random.Random(seed)
    gen = torch.Generator(device=device).manual_seed(seed + 700)
    net = nn.Sequential(
        nn.Linear(484, 96), nn.ReLU(), nn.Linear(96, 96), nn.ReLU(), nn.Linear(96, 484)
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)
    memory = []
    tasks = [torch.tensor([make(k, g) for g in GAINS], device=device) for k in KINDS]
    tests = [
        batch(t, 512, torch.Generator(device=device).manual_seed(5001 + i), 6)
        for i, t in enumerate(tasks)
    ]
    matrix = []
    seen = 0
    for stage, t in enumerate(tasks):
        pool = t if not memory else torch.cat([t, torch.stack(memory)])
        for _ in range(320):
            x, y, _ = batch(pool, 192, gen)
            loss = nn.functional.cross_entropy(net(x).reshape(-1, 11), y.flatten())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            row = []
            for x, y, visible in tests[: stage + 1]:
                pred = net(x).view(-1, 44, 11).argmax(-1)
                row.append(round((pred == y)[~visible].float().mean().item(), 5))
            matrix.append(row)
        if replay:
            for table in t:
                seen += 1
                if len(memory) < 12:
                    memory.append(table.clone())
                else:
                    slot = rand.randrange(seen)
                    if slot < 12:
                        memory[slot] = table.clone()
    if replay and seed == 31:
        export = {k: v.tolist() for k, v in net.state_dict().items()}
        export["support"] = (
            torch.nn.functional.one_hot(torch.cat(tasks), 11).any(0).tolist()
        )
        (BASE / "motion_weights.json").write_text(
            json.dumps(export, separators=(",", ":"))
        )
    return dict(
        seed=seed,
        replay=replay,
        accuracy=matrix,
        forgetting=[round(matrix[i][i] - matrix[-1][i], 5) for i in range(3)],
    )


if __name__ == "__main__":
    metrics = {
        "gpu": torch.cuda.get_device_name(),
        "order": KINDS,
        "steps_per_stage": 320,
        "capacity": 12,
        "runs": [],
    }
    for seed in (31, 47, 83):
        for replay in (False, True):
            r = train(seed, replay)
            print(r, flush=True)
            metrics["runs"].append(r)
            (BASE / "motion_training.json").write_text(json.dumps(metrics, indent=2))
