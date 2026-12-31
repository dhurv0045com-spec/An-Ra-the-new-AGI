"""One shared latent representation for text, movement, observed tool state and policy."""

import torch
from torch import nn

from joint_data import BASE


class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        self.text = nn.Linear(1536, 160, bias=False)
        self.motion = nn.Linear(484, 160, bias=False)
        self.bits = nn.Linear(9, 160, bias=False)
        self.shared = nn.Sequential(
            nn.Linear(160, 160), nn.SiLU(), nn.Linear(160, 160), nn.SiLU()
        )
        self.goal = nn.Linear(160, 8)
        self.outcome = nn.Linear(160, 100)
        self.dynamics = nn.Linear(160, 484)
        self.policy = nn.Linear(160, 11)

    def language(self, x):
        return self.goal(self.shared(self.text(x)))

    def state(self, b):
        return self.outcome(self.shared(self.bits(b))).view(-1, 10, 10)

    def next_move(self, x):
        return self.dynamics(self.shared(self.motion(x))).view(-1, 44, 11)

    def choose(self, x, b):
        return self.policy(self.shared(self.text(x) + self.bits(b)))


def bitmatrix():
    return (
        torch.arange(512, device="cuda")[:, None] >> torch.arange(9, device="cuda") & 1
    ).float()


def load_joint():
    model = Joint()
    model.load_state_dict(
        torch.load(BASE / "joint.pt", map_location="cpu", weights_only=True)
    )
    return model.cuda().eval()
