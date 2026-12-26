"""Follow-up with no designated target. Grade only unasked coordinates as in G3."""

import json
import sys
from pathlib import Path

import torch

from .paired import NOISY_ACTIVE_RULES, entropy, fit


def expected_remaining(q, obs, clean, blocked):
    # E_y sum_{unasked t != x} max_z p(z_t | y_x), conditional independence given slot.
    h, m, _ = clean.shape
    joint = obs.flatten(1).T @ (q.unsqueeze(-1) * clean.reshape(1, h, m * m))
    success = joint.reshape(-1, m, m, m, m).amax(-1).sum(2)
    excluded = blocked[:, None, :] | torch.eye(m, dtype=torch.bool)
    return success.masked_fill(excluded, 0).sum(-1)


@torch.no_grad()
def evaluate(model, answers, priority, policy, exact):
    clean, obs, _ = model._tables()
    h, m, _ = clean.shape
    tau = (1 + torch.nn.functional.softplus(model.log_tau)).clamp(1, 12)
    if exact:
        obs = 0.85 * clean + 0.15 * (1 - clean) / (m - 1)
        tau = 1.0
    rows = torch.arange(len(answers))
    blocked = torch.zeros_like(answers, dtype=torch.bool)
    logq = torch.zeros(len(rows), h)
    snapshots = []
    for _ in range(4):
        q = logq.softmax(-1)
        if policy == "eig":
            scores = entropy((q @ obs.flatten(1)).view(-1, m, m)) - q @ entropy(obs)
        elif policy == "remaining":
            scores = expected_remaining(q, obs, clean, blocked)
        elif policy == "random":
            scores = priority
        else:
            raise ValueError(policy)
        x = scores.masked_fill(blocked, -torch.inf).argmax(1)
        blocked[rows, x] = True
        logq += tau * obs[:, x, answers[rows, x]].T.log()
        pred = (logq.softmax(-1) @ clean.flatten(1)).view(-1, m, m).argmax(-1)
        snapshots.append((pred, ~blocked))
    return snapshots


def study():
    torch.set_num_threads(1)
    rules = torch.tensor(NOISY_ACTIVE_RULES)
    rows = []
    for seed in (701, 727, 751):
        model = fit(seed, rules)
        for trial in range(16):
            ticket = 5000000 + 1000 * seed + trial
            rng = torch.Generator().manual_seed(ticket)
            changed = torch.rand(rules.shape, generator=rng) < 0.15
            answers = (
                rules + changed * torch.randint(1, 13, rules.shape, generator=rng)
            ) % 13
            priority = torch.rand(rules.shape, generator=rng)
            scores = {}
            for exact in (False, True):
                for policy in ("random", "eig", "remaining"):
                    snapshots = evaluate(model, answers, priority, policy, exact)
                    scores[policy + ("_swap_unit" if exact else "_original")] = [
                        int(((pred == rules) & mask).sum()) for pred, mask in snapshots
                    ]
            rows.append({"seed": seed, "noise_seed": ticket, "correct": scores})
    total = [64 * (13 - k) for k in range(1, 5)]
    return {
        "scope": "known bank, unasked targets, paired noise, no designated target",
        "budgets": [1, 2, 3, 4],
        "n_per_panel": total,
        "panels": rows,
        "accuracy": {
            k: [
                sum(r["correct"][k][j] for r in rows) / (len(rows) * n)
                for j, n in enumerate(total)
            ]
            for k in scores
        },
    }


if __name__ == "__main__":
    result = study()
    print(result["accuracy"])
    Path(sys.argv[1]).write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
