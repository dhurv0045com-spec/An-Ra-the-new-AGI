"""Optimus-2 G3 follow-up. One prespecified blocked target per rule and trial."""

import json
import sys
from pathlib import Path

import torch

from experiments.optimus2.optimus2_model import NoisyActiveBayesLearner
from experiments.optimus2.world_op2 import NOISY_ACTIVE_RULES


def fit(seed, rules):
    torch.manual_seed(seed)
    model = NoisyActiveBayesLearner()
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(450):
        y = rules[torch.randint(len(rules), (64,))]
        opt.zero_grad(set_to_none=True)
        model.em_discovery_loss(torch.arange(13).expand_as(y), y).backward()
        opt.step()
    return model.eval()


def entropy(p):
    return -(p * p.clamp_min(1e-12).log()).sum(-1)


def panel(rules, seed):
    g = torch.Generator().manual_seed(seed)
    m = rules.size(1)
    target = torch.arange(m).repeat(len(rules))
    truth = rules.repeat_interleave(m, 0)
    changed = torch.rand(truth.shape, generator=g) < 0.15
    noisy = (truth + changed * torch.randint(1, m, truth.shape, generator=g)) % m
    rows = torch.arange(len(target))
    gold = truth[rows, target]
    noisy[rows, target] = -1
    return target, gold, noisy, torch.rand(truth.shape, generator=g)


@torch.no_grad()
def play(model, target, answers, priority, policy, exact):
    clean, obs, _ = model._tables()
    h, m, _ = clean.shape
    tau = (1 + torch.nn.functional.softplus(model.log_tau)).clamp(1, 12)
    if exact:
        obs = 0.85 * clean + 0.15 * (1 - clean) / (m - 1)
        tau = 1.0
    rows = torch.arange(len(target))
    blocked = torch.zeros_like(answers, dtype=torch.bool)
    blocked[rows, target] = True
    logq = torch.zeros(len(rows), h)
    given = clean[:, target].transpose(0, 1)
    predictions, questions = [], []
    for _ in range(4):
        q = logq.softmax(-1)
        if policy == "eig":
            # Mutual information between slot identity and the noisy answer.
            scores = entropy((q @ obs.flatten(1)).view(-1, m, m)) - q @ entropy(obs)
        elif policy == "target":
            # Sum over possible replies of max_z P(reply, target=z | history).
            joint = obs.flatten(1).T @ (q.unsqueeze(-1) * given)
            scores = joint.view(-1, m, m, m).amax(-1).sum(-1)
        elif policy == "random":
            scores = priority
        else:
            raise ValueError(policy)
        x = scores.masked_fill(blocked, -torch.inf).argmax(1)
        y = answers[rows, x]
        assert (y >= 0).all() and not blocked[rows, x].any()
        blocked[rows, x] = True
        logq += tau * obs[:, x, y].T.log()
        pred = (logq.softmax(-1).unsqueeze(-1) * given).sum(1)
        predictions.append(pred.argmax(-1))
        questions.append(x)
    return torch.stack(predictions), torch.stack(questions)


def study():
    torch.set_num_threads(1)
    rules = torch.tensor(NOISY_ACTIVE_RULES)
    rows = []
    for seed in (701, 727, 751):
        model = fit(seed, rules)
        for trial in range(4):
            ticket = 1000 * seed + trial
            target, gold, answers, priority = panel(rules, ticket)
            scores = {}
            for exact in (False, True):
                for policy in ("random", "eig", "target"):
                    pred, _ = play(model, target, answers, priority, policy, exact)
                    scores[policy + ("_swap_unit" if exact else "_original")] = (
                        (pred == gold).sum(1).tolist()
                    )
            rows.append({"seed": seed, "noise_seed": ticket, "correct": scores})
    return {
        "scope": "known rule bank, one blocked target, 15% forced swap",
        "budgets": [1, 2, 3, 4],
        "n_per_panel": len(gold),
        "panels": rows,
        "accuracy": {
            k: [
                sum(col) / (len(rows) * len(gold))
                for col in zip(*(r["correct"][k] for r in rows))
            ]
            for k in scores
        },
    }


if __name__ == "__main__":
    result = study()
    print(result["accuracy"])
    Path(sys.argv[1]).write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
