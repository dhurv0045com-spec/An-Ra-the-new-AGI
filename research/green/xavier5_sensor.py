"""Xavier 5 neural stream encoder. The original Xavier 4 path remains frozen."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F


class StreamEncoder(nn.Module):
    def __init__(self, learner):
        super().__init__()
        self.core = deepcopy(learner.core)
        self.context = deepcopy(learner.memory.bank.net).requires_grad_(False)
        self.register_buffer("place", torch.eye(4))
        self.register_buffer("digits", torch.tensor([64, 16, 4, 1]))

    def forward(self, x):
        # Numeric adapter inputs are byte vectors. Native sensor inputs are floats.
        if not x.is_floating_point():
            x = F.pad(x[:, :16].float() / 128 - 0.5, (0, max(0, 16 - x.shape[1])))
        z = F.normalize(self.context(x), dim=1)
        missing = F.one_hot(
            torch.zeros(len(x), 4, dtype=torch.long, device=x.device), 5
        )
        tokens = torch.cat(
            (
                x.reshape(-1, 4, 4),
                self.place.expand(len(x), -1, -1),
                z[:, None].expand(-1, 4, -1),
                missing,
                missing,
            ),
            -1,
        )
        return self.core(tokens).flatten(1)

    def decode(self, x):
        out = self(x).reshape(-1, 4, 5)
        labels = out[:, :, :4].argmax(2)
        return (labels * self.digits).sum(1), out[:, :, 4].sigmoid().amax(1)


def sensor(states, g, offset=0.55, sigma=0.22):
    """Four independently drifting channels with additive readout noise."""
    digits = (states[:, None] >> torch.tensor([6, 4, 2, 0])) & 3
    pattern = torch.tensor(
        [
            [0.0, 1.0, -0.5, 0.2],
            [0.1, -0.2, 1.0, 0.3],
            [-0.5, 0.3, 0.1, 1.0],
            [1.0, 0.1, 0.3, -0.4],
        ]
    )
    x = pattern[digits] + sigma * torch.randn(len(states), 4, 4, generator=g)
    x += offset * torch.randn(len(states), 4, 1, generator=g)
    return x.flatten(1)


def load_stream(checkpoint_path, device, io_contract):
    from research.green.xavier2 import Xavier2

    module = StreamEncoder(Xavier2())
    module.load_state_dict(
        torch.load(checkpoint_path, weights_only=True, map_location="cpu")
    )
    return module.to(device).eval()
