"""DIA-24. Infer task reliability and changing persistence from public demonstrations."""

import numpy as np
import torch

from experiments.milestone3 import acquire, apply_rule, evidence, generate, learn

PANELS = ("stable", "reversal", "gradual", "alternating")
ARMS = ("override", "equal", "grid", "fixed", "cold", "hard", "adaptive")
RATES = torch.arange(7, dtype=torch.double) / 20


def sequence(seed, n, initial, panel):
    g = torch.Generator().manual_seed(seed + 1000000)
    idx = torch.arange(n)
    if panel == "gradual":
        invert = torch.rand(n, generator=g) < idx / (n - 1)
    elif panel == "alternating":
        invert = (idx // 4) % 2 == 1
    else:
        invert = torch.full((n,), panel == "reversal")
    stable = invert ^ initial
    rates = 0.02 + 0.28 * torch.rand(n, generator=g)
    args = panel != "practice"
    h, x, _, q, _, old, _ = generate(seed, n, True, args)
    h2, _, _, _, _, new, _ = generate(seed, n, False, args)
    rule = torch.where(stable[:, None], old, new)
    h[~stable] = h2[~stable]
    y = apply_rule(x, rule)
    y[torch.rand(y.shape, generator=g) < rates[:, None, None]] *= -1
    return h, x, y, q, apply_rule(q, rule), stable, rates


def hypotheses(h, count):
    """Return P(readings|regime), conditional edge weights and mean error rate."""
    prev = (h[:, :4, 8:16, None] == h[:, :4, None, :8]).all(1).double()
    prev /= prev.sum(-1, keepdim=True)
    parents = torch.stack([prev, torch.full_like(prev, 1 / 8)], 1)
    obs = h[:, 10 : 10 + count]
    errors = (obs[:, :, 8:16, None] != obs[:, :, None, :8]).sum(1).double()
    r = RATES[:, None, None]
    weights = (
        parents[:, :, None]
        * r ** errors[:, None, None]
        * (1 - r) ** (count - errors[:, None, None])
    )
    z = weights.sum(-1, keepdim=True)
    joint = z.squeeze(-1).prod(-1)
    post = joint / joint.sum(-1, keepdim=True)
    edges = ((weights / z.clamp_min(1e-30)) * post[..., None, None]).sum(2)
    return joint.mean(-1), edges, post @ RATES


def track(z, start=None):
    """Filter the joint distribution of hazard and regime. No smoothing."""
    state = torch.ones(3, 2, dtype=torch.double) / 6 if start is None else start
    hazard = torch.tensor([0.01, 0.1, 0.5], dtype=torch.double)[:, None]
    filtered = []
    for row in z:
        prior = (1 - hazard) * state + hazard * state.flip(-1)
        state = prior * row
        state = state / state.sum()
        filtered.append(state)
    return torch.stack(filtered)


def predict(h, q, forecast, count, start, prior_choice):
    z, edges, rates = hypotheses(h, count)
    probs = (q[:, None].double() @ edges.transpose(-1, -2) + 1) / 2
    warm = track(z, start)
    cold = track(z)
    mix = {
        "grid": z[:, 0] / z.sum(-1),
        "fixed": warm[:, 1, 0] / warm[:, 1].sum(-1),
        "cold": cold[:, :, 0].sum(-1),
        "adaptive": warm[:, :, 0].sum(-1),
    }
    mix["hard"] = (mix["adaptive"] >= 0.5).double()
    out = {
        m: torch.lerp(probs[:, 1], probs[:, 0], w[:, None, None])
        for m, w in mix.items()
    }
    ratio = evidence(h, count)
    for m, bias in [
        ("equal", 0),
        ("override", np.log(4) * (-1 if prior_choice == 2 else 1)),
    ]:
        out[m] = torch.where(
            (ratio + bias >= 0)[:, None, None], forecast[:, 3], forecast[:, 2]
        )
    w = mix["adaptive"]
    return out, w, torch.lerp(rates[:, 1], rates[:, 0], w), warm[-1].sum(-1)


@torch.no_grad()
def lifetime(model, i, smoke):
    offset = 100000 if smoke else 0
    initial = i % 2 == 0
    h, x, y, q, t, _, _ = sequence(610000 + offset + i, 100, initial, "practice")
    p, _ = acquire(model, h, x, y, q)
    selected = learn(p, t)["hundred"]
    # Each exposure curve uses only its own purchase count throughout.
    starts = [track(hypotheses(h, k)[0])[-1] for k in (1, 3)]
    panels = {}
    for j, panel in enumerate(PANELS):
        h, x, y, q, t, stable, rates = sequence(
            620000 + offset + 1000 * j + i, 32, initial, panel
        )
        p, choices = acquire(model, h, x, y, q)
        scores = {m: [] for m in ARMS}
        for b, count in enumerate((1, 3)):
            pred, w, noise, hazard = predict(
                h, q, p[:, b], count, starts[b], selected[b]
            )
            for m, a in pred.items():
                hit = ((a > 0.5) == (t > 0)).all(-1)
                scores[m].append(
                    {
                        "first": bool(hit[0, 0]),
                        "correct": int(hit.sum()),
                        "trajectory": hit.sum(-1).tolist(),
                        "brier": float((a - (t + 1) / 2).square().mean()),
                    }
                )
        panels[panel] = {
            "scores": scores,
            "choices": choices,
            "noise_mae": float((rates - noise).abs().mean()),
            "detected": int(((w > 0.5) == stable).sum()),
            "hazard": hazard.tolist(),
        }
    return {"panels": panels, "practice_choice": selected}


def summarize(rows):
    result = {}
    for name in (*PANELS, "overall"):
        keys = PANELS if name == "overall" else (name,)
        detail = {}
        for m in ARMS:
            records = [r["panels"][k]["scores"][m] for r in rows for k in keys]
            detail[m] = {
                "correct": [sum(x[b]["correct"] for x in records) for b in range(2)],
                "first4": sum(sum(x[1]["trajectory"][:4]) for x in records),
                "last4": sum(sum(x[1]["trajectory"][-4:]) for x in records),
                "brier": float(np.mean([x[1]["brier"] for x in records])),
            }
        paired = {}
        for m in ARMS[:-1]:
            delta = [
                sum(
                    r["panels"][k]["scores"]["adaptive"][1]["correct"]
                    - r["panels"][k]["scores"][m][1]["correct"]
                    for k in keys
                )
                * 100
                / (256 * len(keys))
                for r in rows
            ]
            sample = np.random.default_rng(24).choice(delta, (10000, len(rows))).mean(1)
            paired[m] = [
                float(v) for v in (np.mean(delta), *np.percentile(sample, [2.5, 97.5]))
            ]
        panels = [r["panels"][k] for r in rows for k in keys]
        result[name] = {
            "n": 256 * len(panels),
            "scores": detail,
            "paired": paired,
            "detection": float(np.mean([p["detected"] / 32 for p in panels])),
            "noise_mae": float(np.mean([p["noise_mae"] for p in panels])),
            "hazard": np.mean([p["hazard"] for p in panels], axis=0).tolist(),
        }
    result["checks"] = {
        m: result["overall"]["paired"][m][1] > 0
        and min(result[k]["paired"][m][0] for k in PANELS) >= -2
        for m in ARMS[:-1]
    }
    return result
