"""One paid observation, executed on a separate outcome bank after the stop decision."""

import random
from math import fsum

import torch
from torch import nn
from torch.nn import functional as F

from experiments.x9.donors import _class_ce

ARMS = ("adaptive", "permuted", "fixed", "once")


def build(arm, scale, seed):
    torch.manual_seed(seed)
    # Shared training across policies. Evaluate all policies on the very same weights.
    return nn.Sequential(nn.Linear(5, 48), nn.Tanh(), nn.Linear(48, 3))


def worlds(seed, n, test=False):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        prior = rng.choice((0.55, 0.67, 0.81) if test else (0.53, 0.63, 0.73, 0.83))
        p = prior if rng.randrange(2) else 1 - prior
        reliability = rng.choice((0.72, 0.88) if test else (0.70, 0.80, 0.90))
        fee = rng.choice((0.04, 0.12, 0.25) if test else (0.03, 0.08, 0.16, 0.27))
        # A public probabilistic prior, an independent noisy measurement and actual latent truth.
        truth = int(rng.random() < p)
        signal = truth if rng.random() < reliability else 1 - truth
        rows.append([p, reliability, fee, truth, signal])
    return rows


def run(model, rows):
    x = torch.tensor(rows, device=next(model.parameters()).device, dtype=torch.float32)
    p, r, fee, y, signal = x.unbind(1)
    before = model(torch.stack((p, r, fee, p * 0, p * 0), 1))
    after = model(torch.stack((p, r, fee, p * 0 + 1, 2 * signal - 1), 1))
    return before, after, fee, y.long()


def loss(model, arm, seed, step, batch_size):
    rows = worlds(f"train/{seed}/{step}", batch_size)
    before, after, fee, y = run(model, rows)
    # Realized incremental payoff of current predictions. Separate bank for estimating the
    # effect of the learned policy at evaluation. No gradient through either discrete action.
    gain = (
        (after[:, :2].argmax(1) == y).float()
        - (before[:, :2].argmax(1) == y).float()
        - fee
    )
    return (
        _class_ce(before[:, :2], y)
        + _class_ce(after[:, :2], y)
        + F.mse_loss(before[:, 2], gain)
    )


def summarize(rows, reduce_cost=sum):
    n = len(rows)
    buy = [x["gain"] > 0 for x in rows]
    # Assign exactly the same number of purchases by independent allocation.
    random.Random(1997).shuffle(buy)
    policies = {
        "adaptive": [r["gain"] > 0 for r in rows],
        "permuted": buy,
        "fixed": [True] * n,
        "once": [False] * n,
    }
    results = {}
    for name, mask in policies.items():
        old = [r["initial"] == r["truth"] for r in rows]
        new = [
            r["revised" if m else "initial"] == r["truth"] for r, m in zip(rows, mask)
        ]
        cost = reduce_cost(r["fee"] for r, m in zip(rows, mask) if m)
        results[name] = {
            "bought": sum(mask),
            "accuracy": sum(new) / n,
            "cost": cost / n,
            "utility": (sum(new) - cost) / n,
            "fixed_errors": sum(not a and b for a, b in zip(old, new)),
            "spoiled": sum(a and not b for a, b in zip(old, new)),
        }
    return results


@torch.no_grad()
def evaluate(model, arm, seed):
    rows = worlds("v92/measurement/1", 2048, True)
    # Lock the stop decision before making either potential outcome available.
    device = next(model.parameters()).device
    before = model(
        torch.tensor([[p, r, f, 0, 0] for p, r, f, _, _ in rows], device=device)
    )
    mask = before[:, 2] > 0
    revealed = torch.tensor(
        [[p, r, f, 1, 2 * z - 1] for p, r, f, _, z in rows], device=device
    )
    actual = model(revealed[mask])[:, :2].argmax(1)
    after = model(revealed)
    if not torch.equal(actual, after[mask, :2].argmax(1)):
        raise ValueError("Counterfactual replay differs from realized actions")
    data = [
        {
            "p": p,
            "reliability": r,
            "fee": f,
            "truth": y,
            "signal": z,
            "initial": int(a),
            "revised": int(b),
            "gain": g,
        }
        for (p, r, f, y, z), a, b, g in zip(
            rows,
            before[:, :2].argmax(1).tolist(),
            after[:, :2].argmax(1).tolist(),
            before[:, 2].float().tolist(),
            strict=True,
        )
    ]
    policies = summarize(data)
    return {"score": policies[arm]["utility"], "policies": policies, "episodes": data}


def replay(record):
    rows = record["episodes"]
    gold = worlds("v92/measurement/1", 2048, True)
    if any(
        [r[k] for k in ("p", "reliability", "fee", "truth", "signal")] != x
        for r, x in zip(rows, gold, strict=True)
    ):
        raise ValueError("Measurement bank changed")

    def legacy_sum(values):
        total = 0.0
        for value in values:
            total += value
        return total

    if (
        record["policies"] not in (summarize(rows, fsum), summarize(rows, legacy_sum))
        or record["score"] != record["policies"]["adaptive"]["utility"]
    ):
        raise ValueError("Policy replay mismatch")
