"""Reproducible Xavier CPU pilot. Run as python -m research.green.xavier_pilot."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .neural_memory import calibrate
from .xavier import ElasticMemory, SourceTrustMemory, Xavier


def draw(n, g):
    labels = torch.randint(4, (n, 4), generator=g)
    # A sensor has a fixed, unknown channel permutation and cross-talk.
    channels = F.one_hot(labels, 4).float() @ torch.tensor(
        [
            [0.0, 1.0, -0.5, 0.2],
            [0.1, -0.2, 1.0, 0.3],
            [-0.5, 0.3, 0.1, 1.0],
            [1.0, 0.1, 0.3, -0.4],
        ]
    )
    return channels.flatten(1), labels


def sample(n, g):
    x, y = draw(n, g)
    return x + 0.30 * torch.randn(x.shape, generator=g), y


@torch.no_grad()
def evaluate(m, x, y):
    out = m.eval()(x)
    return {
        "state_accuracy": float((out.answer == y).float().mean()),
        "exact": int((out.answer == y).all(1).sum()),
        "rows": len(x),
        "neural_exact": int((out.logits.argmax(2) == y).all(1).sum()),
        "hits": int((out.recalled[:, 0] >= 0).sum()),
    }


def run(steps, path, seed):
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed + 1)

    def paired():
        x, _ = draw(64, g)
        return [x + 0.18 * torch.randn(x.shape, generator=g) for _ in range(2)]

    model = Xavier(SourceTrustMemory(ElasticMemory(calibrate(paired), threshold=0.95)))
    opt = torch.optim.AdamW(model.core.parameters(), lr=0.00014, foreach=False)
    x, y = sample(256, torch.Generator().manual_seed(seed + 2))
    stats = {
        "seed": seed,
        "steps": steps,
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "initial": evaluate(model, x, y),
    }
    # Verified anchors are from a separate draw. Replay them in each update.
    anchors, labels = sample(16, g)
    for view, target in zip(anchors, labels):
        model.learn(view, target.tolist().__getitem__)
    stats["with_memory"] = evaluate(model, x, y)
    model.train()
    for step in range(steps):
        views, target = sample(24, g)
        ids = torch.randint(16, (8,), generator=g)
        views = torch.cat((views, anchors[ids]))
        target = torch.cat((target, labels[ids]))
        evidence = torch.where(torch.rand(target.shape, generator=g) < 0.15, target, -1)
        out = model(views, evidence)
        loss = F.cross_entropy(out.logits.flatten(0, 1), target.flatten())
        errors = (out.answer != target).float()
        loss = loss + 0.25 * F.binary_cross_entropy_with_logits(
            out.error_logits, errors
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if not step:
            assert all(
                p.grad is not None and p.grad.abs().max() > 0
                for p in model.core.parameters()
            )
        torch.nn.utils.clip_grad_norm_(
            model.core.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        if (step + 1) % 16 == 0:
            print(step + 1, round(float(loss.detach()), 4), flush=True)
    stats["trained"] = evaluate(model, x, y)
    assert torch.equal(model.memory.predict(anchors), labels)
    stats["retained"] = len(labels)
    stats["memory_bytes"] = model.memory.nbytes()
    stats["frozen"] = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    model.save(path)
    loaded = Xavier.load(path)
    assert torch.equal(loaded(x).answer, model(x).answer)
    assert torch.equal(loaded.memory.predict(anchors), labels)
    stats["reload_ok"] = True
    print(json.dumps(stats), flush=True)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2401)
    args = parser.parse_args()
    if args.steps < 1 or args.checkpoint.resolve() == args.metrics.resolve():
        parser.error("choose positive steps and separate output paths")
    results = run(args.steps, args.checkpoint, args.seed)
    args.metrics.write_text(json.dumps(results, indent=2) + "\n")
