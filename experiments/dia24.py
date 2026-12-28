"""DIA-24. Infer task reliability and changing persistence from public demonstrations."""

import numpy as np
import torch

from experiments.milestone3 import acquire, apply_rule, evidence, generate, learn

PANELS = ("stable", "reversal", "gradual", "alternating")
ARMS = ("override", "equal", "grid", "fixed", "cold", "hard", "adaptive")
RATES = torch.arange(7, dtype=torch.double) / 20


def sequence(seed, n, initial, panel, *, pattern=None, break_at=None):
    g = torch.Generator().manual_seed(seed + 1000000)
    idx = torch.arange(n)
    if pattern is not None:
        invert = pattern
    elif panel == "gradual":
        invert = torch.rand(n, generator=g) < idx / (n - 1)
    elif panel in ("periodic", "variable"):
        lengths = torch.randint(2, 10, (n,), generator=g)
        if panel == "periodic":
            lengths = lengths[0].expand_as(lengths)
        invert = torch.searchsorted(lengths.cumsum(0), idx, right=True) % 2 == 1
    elif panel == "alternating":
        invert = (idx // 4) % 2 == 1
    else:
        invert = torch.full((n,), panel == "reversal")
    if break_at is not None:
        invert = invert ^ (idx >= break_at)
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


def periodic_filter(z):
    # Joint filtering over uncertain dwell length, phase and Markov alternatives.
    regular = torch.full((8, 2), 1 / 32, dtype=z.dtype)
    markov = torch.full((3, 2), 1 / 12, dtype=z.dtype)
    hazard = z.new_tensor([0.01, 0.1, 0.5])[:, None]
    posterior = []
    for t, row in enumerate(z):
        markov = ((1 - hazard) * markov + hazard * markov.flip(-1)) * row
        if t:
            flip = (t % torch.arange(2, 10) == 0)[:, None]
            regular = torch.where(flip, regular.flip(-1), regular)
        regular = regular * row
        total = markov.sum() + regular.sum()
        regular, markov = regular / total, markov / total
        posterior.append(regular[:, 0].sum() + markov[:, 0].sum())
    return torch.stack(posterior)


def predict(h, q, forecast, count, start, prior_choice, reset=False):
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
    if reset:
        initial = start.sum(0).expand(3, 2) / 3
        mix["partial"] = track(z, initial)[:, :, 0].sum(-1)
        mix["periodic"] = periodic_filter(z)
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


RESET_PANELS = (*PANELS[:3], "variable", "periodic")
RESET_ARMS = (*ARMS, "partial", "periodic")
RESET_PAIRS = tuple(
    (a, b) for a in ("partial", "periodic") for b in ("adaptive", "cold")
)


@torch.no_grad()
def lifetime(model, i, smoke, reset=False):
    offset = (100000 if smoke else 0) + (200000 if reset else 0)
    initial = i % 2 == 0
    h, x, y, q, t, _, _ = sequence(610000 + offset + i, 100, initial, "practice")
    p, _ = acquire(model, h, x, y, q)
    selected = learn(p, t)["hundred"]
    # Each exposure curve uses only its own purchase count throughout.
    starts = [track(hypotheses(h, k)[0])[-1] for k in (1, 3)]
    panels = {}
    for j, panel in enumerate(RESET_PANELS if reset else PANELS):
        h, x, y, q, t, stable, rates = sequence(
            620000 + offset + 1000 * j + i, 32, initial, panel
        )
        p, choices = acquire(model, h, x, y, q)
        scores = {m: [] for m in (RESET_ARMS if reset else ARMS)}
        for b, count in enumerate((1, 3)):
            pred, w, noise, hazard = predict(
                h, q, p[:, b], count, starts[b], selected[b], reset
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


def summarize(rows, reset=False):
    panel_names = RESET_PANELS if reset else PANELS
    arms = RESET_ARMS if reset else ARMS
    pairs = RESET_PAIRS if reset else [("adaptive", m) for m in ARMS[:-1]]
    result = {}
    for name in (*panel_names, "overall"):
        keys = panel_names if name == "overall" else (name,)
        detail = {}
        for m in arms:
            records = [r["panels"][k]["scores"][m] for r in rows for k in keys]
            detail[m] = {
                "correct": [sum(x[b]["correct"] for x in records) for b in range(2)],
                "first4": sum(sum(x[1]["trajectory"][:4]) for x in records),
                "last4": sum(sum(x[1]["trajectory"][-4:]) for x in records),
                "brier": float(np.mean([x[1]["brier"] for x in records])),
            }
        paired = {}
        for a, m in pairs:
            delta = [
                sum(
                    r["panels"][k]["scores"][a][1]["correct"]
                    - r["panels"][k]["scores"][m][1]["correct"]
                    for k in keys
                )
                * 100
                / (256 * len(keys))
                for r in rows
            ]
            sample = np.random.default_rng(24).choice(delta, (10000, len(rows))).mean(1)
            paired[a + "_vs_" + m if reset else m] = [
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
        and min(result[k]["paired"][m][0] for k in panel_names) >= -2
        for m in result["overall"]["paired"]
    }
    return result
