"""Compare uncertainty sampling and random sampling on unseen functions. No formula reaches the learner."""

import json
import sys
from pathlib import Path

import torch

from .xavier13_train import atomic
from .xavier14_neural import Neural14
from .xavier14_neural_train import stage
from .xavier14_online import Online
from .xavier14_train import Bridge, record


def functions():
    return [
        ("oscillation", 1, lambda x: torch.sin(5 * x[:, 0]) + x[:, 1] ** 3),
        ("surface", 1, lambda x: torch.cos(3 * x[:, 0] * x[:, 1]) + x[:, 0] * x[:, 2]),
        (
            "distance",
            1,
            lambda x: (x[:, 0].abs() - x[:, 1].abs()) * torch.tanh(4 * x[:, 2]),
        ),
        ("disk", 2, lambda x: (x[:, 0].square() + x[:, 1].square() < 0.55).long()),
        ("opposite", 2, lambda x: (x[:, 0] * x[:, 1] < 0).long()),
        ("direction", 3, lambda x: x.argmax(1)),
    ]


def exercise(bank, seed, active):
    g = torch.Generator().manual_seed(seed)
    results = {}
    retained = {}
    for i, (name, classes, fn) in enumerate(functions()):
        pool = torch.rand((1024, 3), generator=g) * 2 - 1
        test = torch.rand((512, 3), generator=g) * 2 - 1
        r = bank.discover(
            name, pool, fn, classes=classes, budget=256, seed=seed + i, active=active
        )
        pred = bank.predict(name, test)
        if pred is not None:
            pred = pred.cpu()
            gold = fn(test)
            r["test_n"] = len(test)
            r["test"] = (
                float((pred == gold).float().mean())
                if classes > 1
                else float((pred - gold).square().mean() / gold.var())
            )
            retained[name] = (test, pred)
        results[name] = r
        for key, (x, prior) in retained.items():
            if not torch.equal(bank.predict(key, x).cpu(), prior):
                raise RuntimeError("prediction drift")
    noisy = lambda x: torch.rand(len(x), generator=g).to(x.device)
    results["noise"] = bank.discover(
        "noise", pool, noisy, budget=256, seed=seed + 20, active=active
    )
    return results, retained


def run(root):
    m = Neural14.load(root / "neural.pt", "cuda")
    report = {}
    stage(m, root, "acquisition", report, True)
    seed = 24301
    original = {k: v.clone() for k, v in m.state_dict().items()}
    report["random"], _ = exercise(Online().cuda(), seed, False)
    report["active"], retained = exercise(m.online, seed, True)
    atomic(m.export(), root / "continual.pt")
    fresh = Neural14.load(root / "continual.pt", "cuda")
    if not all(torch.equal(fresh.state_dict()[k], v) for k, v in original.items()):
        raise RuntimeError("old state drift")
    for key, (x, prior) in retained.items():
        if not torch.equal(fresh.online.predict(key, x).cpu(), prior):
            raise RuntimeError("reload drift")
    report["retained"] = list(retained)
    report["additional_parameters"] = sum(p.numel() for p in fresh.online.parameters())
    print(report, flush=True)
    (root / "discovery.json").write_text(json.dumps(report, indent=2) + "\n")
    follow = stage(fresh, root, "continual", report)
    before = json.loads((root / "trained/GAUNTLET_GPU_SCORECARD.json").read_text())[
        "arms"
    ][0]
    record(
        report,
        "paired",
        Bridge.run_v4_stage2_campaign(
            [before, follow], out_dir=root / "continual_paired"
        ),
    )
    after = json.loads((root / "continual/GAUNTLET_GPU_SCORECARD.json").read_text())[
        "arms"
    ][0]
    if after["case_outcomes"] != before["case_outcomes"]:
        raise RuntimeError("changed choice results")
    report["unchanged_cases"] = len(after["case_outcomes"])
    (root / "discovery.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
