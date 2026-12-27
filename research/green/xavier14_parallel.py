"""Parallel form of the Xavier delta-memory recurrence for raw sequence training."""

import torch


def delta_read(query, key, value, decay, beta):
    # Each write is beta*(value - preceding memory read). Older writes are
    # attenuated by the product of the intervening decay factors.
    with torch.autocast(device_type=query.device.type, enabled=False):
        logs = decay.clamp_min(1e-30).log()
        prefix = logs.cumsum(1)
        past = (prefix - logs)[:, :, None] - prefix[:, None, :]
        # Apply the triangle before exp to avoid overflow on future entries.
        lower = past.tril(-1).exp().tril(-1)
        kt = key.transpose(-1, -2)
        system = lower * (key @ kt) * beta[:, :, None]
        writes = torch.linalg.solve_triangular(
            system, beta[:, :, None] * value, upper=False, unitriangular=True
        )
        carry = (prefix[:, :, None] - prefix[:, None, :]).tril().exp().tril()
        return (carry * (query @ kt)) @ writes


def accelerate(model):
    model.iron.parallel_delta = True
    model.layers[0].parallel_delta = True
    return model
