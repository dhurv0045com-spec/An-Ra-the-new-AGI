"""DIA-44. Public three-question trees. No private labels enter these functions."""

import math

import torch

from experiments.united42 import read_binary

BASES = (942000000, 943000000)
RATES = (0, 10, 25)
ERROR = 0.1
COMMITTEE = ("hard", "soft", "plan")
NEURAL = ("paired", "paired_soft", "paired_plan")


def split_score(pool, weight):
    total = weight.sum(1, keepdim=True)
    # A hypothetical branch may be unreachable with a perfect teacher.
    p = (pool * weight[:, None]).sum(2) / total.clamp_min(
        torch.finfo(weight.dtype).tiny
    )
    return p * (1 - p)


def lookahead(pool, weight, used, depth, proposal=None, beam=4, noise=ERROR):
    """Value is unnormalised probability mass of correct final selections.

    For one remaining question each answer contributes the largest joint
    mass for that answer. Earlier turns sum optimal child values. Noisy
    observations preserve nonzero mass for the opposite response.
    """
    n, k, m = pool.shape
    if (
        depth < 1
        or not 0 <= noise < 0.5
        or beam < 1
        or (used.logical_not().sum(1) < depth).any()
    ):
        raise ValueError("invalid planning budget")
    batch = torch.arange(n)
    utility = split_score(pool, weight) if proposal is None else proposal
    order = utility.masked_fill(used, -1).argsort(dim=1, descending=True, stable=True)
    if depth == 1:
        # The most likely program wins on its own answer. On the other
        # answer compare it with the best program predicting the opposite.
        best, idx = weight.max(1)
        differs = pool != pool.gather(2, idx[:, None, None].expand(n, k, 1))
        other = weight[:, None].expand(-1, k, -1).masked_fill(~differs, 0).amax(2)
        values = (1 - noise) * best[:, None] + torch.maximum(
            noise * best[:, None], (1 - noise) * other
        )
        values = values.gather(1, order).masked_fill(used.gather(1, order), -1)
    else:
        b = min(beam, int((~used).sum(1).min()))
        order = order[:, :b]
        ask = pool[batch[:, None], order]
        next_used = used[:, None, :].expand(n, b, k).clone()
        next_used.scatter_(2, order[:, :, None], True)
        agree = ask[:, :, None, :] == torch.arange(2)[None, None, :, None]
        children = weight[:, None, None, :] * (
            noise + agree.to(weight.dtype) * (1 - 2 * noise)
        )
        copies = pool[:, None].expand(n, 2 * b, k, m).reshape(-1, k, m)
        blocked = next_used[:, :, None, :].expand(n, b, 2, k).reshape(-1, k)
        _, score = lookahead(
            copies, children.reshape(-1, m), blocked, depth - 1, beam=beam, noise=noise
        )
        values = score.reshape(n, b, 2).sum(2)
    # Resolve numerical ties by disagreement and then original question order.
    pos = values.round(decimals=11).argmax(1)
    return order[batch, pos], values[batch, pos]


def planned(pool, weight, used, depth, proposal):
    chunks = []
    for a in range(0, len(pool), 16):
        s = slice(a, a + 16)
        score = None if proposal is None else proposal[s]
        idx, _ = lookahead(pool[s].bool(), weight[s].double(), used[s], depth, score)
        chunks.append(idx)
    return torch.cat(chunks)


def build_tree(table, observed, mode, model=None):
    """Return 7 breadth-first question indices and 8 reply-indexed decisions."""
    if (
        mode not in COMMITTEE + NEURAL
        or table.shape != (len(observed), 96, 128)
        or observed.shape[1:] != (32,)
    ):
        raise ValueError("expected 32 public observations and 64 questions")
    n = len(observed)
    pool = table[:, 32:]
    initial = (table[:, :32] != observed[:, :, None]).sum(1)
    paid = torch.zeros_like(initial)
    used = torch.zeros(n, 64, dtype=torch.bool)
    x = table[:, 28:32]
    y = observed[:, 28:32]
    hard = mode in ("hard", "paired")
    picks = []
    for t in range(3):
        if hard:
            valid = paid == paid.amin(1, keepdim=True)
            logits = (-2 * initial.float()).masked_fill(~valid, -torch.inf)
            rank = 33 * paid + initial
        else:
            rank = 2 * initial.double() + math.log((1 - ERROR) / ERROR) * paid.double()
            logits = -rank
        mass = logits.softmax(1)
        neural = mode in ("paired", "paired_soft") or (mode == "paired_plan" and t == 0)
        proposal = None
        if neural:
            if model is None:
                raise ValueError("missing model")
            best = rank.argsort(dim=1, stable=True)[:, :4]
            seq = torch.cat((x, pool), 1)
            features = seq.gather(2, best[:, None].expand(-1, seq.size(1), -1))
            p = read_binary(model, torch.cat((features, 1 - features), 2), y)
            proposal = p * (1 - p)
        if mode in ("plan", "paired_plan"):
            idx = planned(pool, mass, used, 3 - t, proposal)
        else:
            if proposal is None:
                p = (pool * mass[:, None]).sum(-1)
                proposal = p * (1 - p)
            idx = proposal.masked_fill(used, -1).argmax(1)
        picks.append(idx.view(n, -1))
        rows = torch.arange(len(idx))
        used[rows, idx] = True
        opinions = pool[rows, idx]
        x = torch.cat([x, opinions[:, None]], 1).repeat_interleave(2, 0)
        y = torch.cat(
            [y.repeat_interleave(2, 0), torch.arange(2).repeat(len(idx))[:, None]], 1
        )
        paid = paid.repeat_interleave(2, 0) + (
            opinions.repeat_interleave(2, 0) != y[:, -1:]
        )
        initial = initial.repeat_interleave(2, 0)
        used = used.repeat_interleave(2, 0)
        pool = pool.repeat_interleave(2, 0)
    costs = (
        33 * paid + initial
        if hard
        else 2 * initial.double() + math.log((1 - ERROR) / ERROR) * paid.double()
    )
    return {
        "questions": torch.cat(picks, dim=1).tolist(),
        "choices": costs.argmin(1).view(n, 8).tolist(),
    }
