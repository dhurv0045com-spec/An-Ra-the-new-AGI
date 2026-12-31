"""Count compatible mappings by matching equal column signatures."""

import torch


def counts(h):
    # Seven events: all recent demonstrations, then one extra guess per event.
    row = h[:, 10:, :8]
    target = h[:, 10:, 8:16]
    source = torch.cat(
        [
            row[:, None].expand(-1, 7, -1, -1),
            torch.cat([torch.zeros_like(h[:, 4:5, :8]), h[:, 4:10, :8]], 1)[:, :, None],
        ],
        2,
    )
    output = torch.cat(
        [
            target[:, None].expand(-1, 7, -1, -1),
            torch.cat([torch.zeros_like(h[:, 4:5, 8:16]), h[:, 4:10, 8:16]], 1)[
                :, :, None
            ],
        ],
        2,
    )
    match = (output[:, :, :, :, None] == source[:, :, :, None, :]).all(2)
    rows = match.sum(-1)
    cols = match.sum(-2)
    feasible = (
        (rows > 0).all(-1)
        & (cols > 0).all(-1)
        & ((rows.unsqueeze(-1) == cols.unsqueeze(-2)) | ~match).all((-1, -2))
    )
    same = (source[..., None] == source.unsqueeze(-2)).all(2)
    # Within each class, successive positions contribute 1,2,...,k.
    ways = same.tril().sum(-1).prod(-1) * feasible
    weighted = match * (ways[..., None] // rows.clamp_min(1))[..., None]
    positive = h[:, 4:10, 18] > 0
    rejected = h[:, 4:10, 18] < 0
    with_hit = (weighted[:, 1:] * positive[..., None, None]).sum(1)
    # Six distinct proposed outputs for the same input are mutually exclusive.
    misses = weighted[:, 0] - (weighted[:, 1:] * rejected[..., None, None]).sum(1)
    result = torch.where(positive.any(-1)[:, None, None], with_hit, misses)
    if (result < 0).any():
        raise ValueError("overlapping rejected events")
    return weighted[:, 0].float(), result.float()


def condition(h, edges=None):
    base, accepted = counts(h)
    if edges is None:
        edges = torch.full_like(base, 1 / 8)
    support = accepted / base.clamp_min(1)
    mass = edges * support
    norm = mass.sum(-1, keepdim=True)
    return torch.where(norm > 0, mass / norm.clamp_min(1e-25), edges)
