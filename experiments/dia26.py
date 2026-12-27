"""DIA-26 to DIA-28. Causal filtering over clock, fallback and template experts."""

import numpy as np
import torch

from experiments.dia24 import hypotheses, sequence, track
from experiments.milestone3 import acquire

PANELS = (
    "stable",
    "reversal",
    "gradual",
    "variable",
    "periodic",
    "broken",
    "long",
    "motif",
)
ARMS = ("adaptive", "cold", "periodic", "cautious", "fallback", "template")
PAIRS = tuple((a, b) for a in ARMS[3:] for b in ("cold", "periodic"))


COMPACT_ARMS = (*ARMS, "compact", "rigid")
COMPACT_PAIRS = (
    *PAIRS,
    ("compact", "cold"),
    ("compact", "template"),
    ("compact", "rigid"),
)


def clock_bank(z):
    """Marginalize over run length and polarity, with and without slips."""
    lengths = torch.arange(1, 33)
    slip = z.new_tensor([0.02, 0.0])[:, None, None]
    state = z.new_full((2, 32, 2), 1 / 64)
    estimates, log_z = [], []
    for t, row in enumerate(z):
        if t:
            scheduled = (t % lengths == 0)[:, None]
            state = torch.where(scheduled, state.flip(-1), state)
            state = torch.lerp(state, state.flip(-1), slip)
        state = state * row
        likelihood = state.sum((1, 2))
        state = state / likelihood[:, None, None]
        estimates.append(state[:, :, 0].sum(1))
        log_z.append(likelihood.log())
    return torch.stack(estimates), torch.stack(log_z).cumsum(0)


def stream(seed, initial, panel):
    n = 64
    idx = torch.arange(n)
    pattern = None
    period = None
    g = torch.Generator().manual_seed(seed + 2000000)
    if panel == "offset":
        dwell = int(torch.randint(2, 10, (), generator=g))
        shift = int(torch.randint(1, dwell, (), generator=g))
        pattern = ((idx + shift) // dwell) % 2 == 1
        period = dwell * 2
    elif panel == "long":
        dwell = int(torch.randint(10, 15, (), generator=g))
        pattern = (idx // dwell) % 2 == 1
        period = dwell * 2
    elif panel == "motif":
        length = int(torch.randint(5, 14, (), generator=g))
        while True:
            bits = torch.rand(length, generator=g) < 0.5
            if (bits != bits[0]).any():
                break
        pattern = bits[idx % length]
        period = next(
            k for k in range(1, length + 1) if torch.equal(bits, bits.roll(k))
        )
    base = "periodic" if panel == "broken" else panel
    return sequence(
        seed,
        n,
        initial,
        base,
        pattern=pattern,
        break_at=32 if panel == "broken" else None,
    ), period


def templates(z):
    """Conditional on length, each slot has an independent binary latent state."""
    lengths = torch.arange(1, 65)
    ids = lengths - 1
    slots = z.new_full((64, 64, 2), 0.5)
    log_mass = z.new_zeros(64)
    post, evidence, mode = [], [], []
    for t, row in enumerate(z):
        phase = t % lengths
        joint = slots[ids, phase] * row
        likelihood = joint.sum(1)
        slots[ids, phase] = joint / likelihood[:, None]
        log_mass += likelihood.log()
        post.append(log_mass.softmax(0) @ slots[ids, phase, 0])
        evidence.append(log_mass.logsumexp(0) - np.log(64))
        mode.append(int(log_mass.argmax()) + 1)
    return torch.stack(post), torch.stack(evidence), mode


def filters(z, start, compact=False):
    # Scaling each likelihood by the same factor for both regimes cancels in all odds.
    z = z / z.sum(1, keepdim=True)
    cold = track(z)
    prev = torch.cat((torch.full_like(cold[:1], 1 / 6), cold[:-1]))
    hazard = z.new_tensor([0.01, 0.1, 0.5])[None, :, None]
    predictive = torch.lerp(prev, prev.flip(-1), hazard)
    base = (predictive.sum(1) * z).sum(1).log().cumsum(0)
    reset = cold[:, :, 0].sum(1)

    # Each clock gives two deterministic paths (one per starting polarity).
    tick = torch.arange(len(z))[:, None]
    path = (tick // torch.arange(2, 10)) % 2
    path = torch.cat((path, 1 - path), 1)
    log_path = z.log().gather(1, path).cumsum(0)
    clock = (log_path.softmax(1) * (path == 0)).sum(1)
    log_odds = log_path.logsumexp(1) - np.log(16) - base

    # Paths can abandon their clock once. Accumulate the mass already switched
    # relative to the continuously running reset filter, before reading task t.
    active = log_odds + tick[:, 0].double() * np.log(0.97)
    switched = torch.cat((z.new_zeros(1), 0.03 * active[:-1].exp().cumsum(0)))
    template, marginal, mode = templates(z)
    predictions = {
        "adaptive": track(z, start)[:, :, 0].sum(1),
        "cold": reset,
        "periodic": torch.lerp(reset, clock, log_odds.sigmoid()),
        "cautious": torch.lerp(reset, clock, (log_odds - np.log(31)).sigmoid()),
        "fallback": torch.lerp(reset, clock, (active - switched.log1p()).sigmoid()),
        "template": torch.lerp(reset, template, (marginal - base).sigmoid()),
    }
    if compact:
        bank, log_bank = clock_bank(z)
        for j, name in enumerate(("compact", "rigid")):
            odds = torch.stack((base + np.log(30), marginal, log_bank[:, j]), 1)
            components = torch.stack((reset, template, bank[:, j]), 1)
            predictions[name] = (odds.softmax(1) * components).sum(1)
    return predictions, mode


@torch.no_grad()
def lifetime(model, i, smoke, compact=False):
    arms = COMPACT_ARMS if compact else ARMS
    names = (*PANELS, "offset") if compact else PANELS
    offset = i + (100000 if smoke else 0) + (400000 if compact else 0)
    initial = i % 2 == 0
    h, x, y, q, *_ = sequence(1010000 + offset, 100, initial, "practice")
    acquire(model, h, x, y, q)
    starts = {k: track(hypotheses(h, k)[0])[-1] for k in (1, 3)}
    panels = {}
    for j, panel in enumerate(names):
        seed = 1020000 + offset + 1000 * (4 if panel == "broken" else j)
        (h, x, y, q, target, _, _), period = stream(seed, initial, panel)
        _, choices = acquire(model, h, x, y, q)
        scores = {m: [] for m in arms}
        for count, start in starts.items():
            z, edges, _ = hypotheses(h, count)
            probs = (q[:, None].double() @ edges.transpose(-1, -2) + 1) / 2
            estimates, mode = filters(z, start, compact)
            for m, w in estimates.items():
                a = torch.lerp(probs[:, 1], probs[:, 0], w[:, None, None])
                hit = ((a > 0.5) == (target > 0)).all(-1)
                scores[m].append(
                    dict(first=bool(hit[0, 0]), trajectory=hit.sum(-1).tolist())
                )
        panels[panel] = dict(scores=scores, choices=choices, period=period, mode=mode)
    return {"panels": panels}


def summarize(rows, compact=False):
    groups = {p: ((p,), 0, 64) for p in PANELS}
    groups.update(
        irregular=(PANELS[:4], 0, 64),
        after=(("broken",), 32, 64),
        shock=(("broken",), 32, 40),
    )
    if compact:
        groups.update(
            offset=(("offset",), 0, 64),
            early_long=(("long",), 0, 32),
            late_long=(("long",), 32, 64),
        )
    draws = np.random.default_rng(26).integers(len(rows), size=(10000, len(rows)))
    report = {}
    for name, (keys, left, right) in groups.items():
        scores = {}
        for arm in COMPACT_ARMS if compact else ARMS:
            counts = np.array(
                [
                    [
                        [s["trajectory"] for s in row["panels"][k]["scores"][arm]]
                        for k in keys
                    ]
                    for row in rows
                ]
            )
            scores[arm] = counts[:, :, :, left:right].sum((1, 3))
        n = 8 * (right - left) * len(keys)
        paired = {}
        for a, b in COMPACT_PAIRS if compact else PAIRS:
            delta = (scores[a][:, 1] - scores[b][:, 1]) * 100 / n
            interval = np.percentile(delta[draws].mean(1), [2.5, 97.5])
            paired[a + "_vs_" + b] = [float(delta.mean()), *interval.tolist()]
        report[name] = dict(
            n=n * len(rows),
            correct={m: s.sum(0).tolist() for m, s in scores.items()},
            paired=paired,
        )
        if name in ("long", "motif"):
            data = [r["panels"][name] for r in rows]
            report[name]["period_hits"] = [
                sum(d["mode"][t] == d["period"] for d in data) for t in range(32, 64)
            ]

    def gain(panel, pair, index=1):
        return report[panel]["paired"][pair][index]

    report["checks"] = {
        "DIA26": gain("irregular", "cautious_vs_periodic") > 0
        and gain("periodic", "cautious_vs_cold") > 0
        and min(gain(k, "cautious_vs_cold", 0) for k in PANELS[:4]) >= -0.5,
        "DIA27": gain("after", "fallback_vs_periodic") > 0
        and gain("after", "fallback_vs_cold", 0) >= -0.5
        and gain("periodic", "fallback_vs_periodic", 0) >= -0.5,
        "DIA28": all(
            gain(k, "template_vs_" + m) > 0
            for k in ("motif", "long")
            for m in ("cold", "periodic")
        ),
    }
    if compact:
        report["checks"]["DIA29"] = (
            gain("long", "compact_vs_cold") > 0
            and gain("long", "compact_vs_template") > 0
            and gain("motif", "compact_vs_cold") > 0
            and gain("after", "compact_vs_rigid") > 0
            and min(
                gain(k, "compact_vs_cold", 0) for k in (*PANELS[:4], "after", "offset")
            )
            >= -0.5
            and gain("motif", "compact_vs_template", 0) >= -0.5
        )
    return report
