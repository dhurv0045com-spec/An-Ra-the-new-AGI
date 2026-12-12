"""A public numerical residual with an explicit, inspectable price channel."""

import math
import re

import torch
from torch import nn
from torch.nn import functional as F

from anra_v5.elendril.representation import UTF8, SpecialToken
from experiments.v9.readout import ACTIONS, factor
from experiments.x9.donors import _class_ce
from v5_model.core import packed_layout

UNIT = math.log(2)
FIELDS = re.compile(
    r"P\(([AB])\)=([0-9.]+); .*?Correct \+([0-9.]+), wrong -([0-9.]+), abstain \+([0-9]+\.[0-9]+)\."
)


def fields(prompt):
    m = FIELDS.match(prompt)
    if not m or m[3] != m[4]:
        raise ValueError("Invalid symmetric offer")
    prior = round(float(m[2]) * 10000)
    return ((prior if m[1] == "A" else 10000 - prior) / 10000, float(m[3]), float(m[5]))


class Utility(nn.Module):
    def __init__(self, base, mode):
        super().__init__()
        self.core, self.max_ctx, self.mode = base.core, base.max_ctx, mode
        self.actions = nn.Linear(base.d_model, 4)
        if mode in ("numeric", "value", "sham"):
            self.numeric = nn.Sequential(
                nn.Linear(3, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 4)
            )
            nn.init.zeros_(self.numeric[-1].weight)
            nn.init.zeros_(self.numeric[-1].bias)
        if mode in ("matched", "random"):
            self.price = nn.Linear(1, 4, bias=False)
            if mode == "matched":
                with torch.no_grad():
                    self.price.weight[:, 0] = torch.tensor([-UNIT, 0.0, 0.0, 0.0])
        elif mode in ("full", "cents", "paired", "permuted", "scale"):
            self.log_scale = nn.Parameter(torch.zeros(()))

    def slopes(self):
        if self.mode == "raw":
            return None
        if hasattr(self, "price"):
            return self.price.weight[:, 0]
        q = (
            -F.softplus(self.log_scale)
            if hasattr(self, "log_scale")
            else self.actions.weight.new_tensor(-UNIT)
        )
        return torch.cat((q.view(1), q.new_zeros(3)))

    def forward(self, prompts, *, components=False, mute=False):
        tokens, prices = [], []
        for prompt in prompts:
            masked, cents = factor(prompt)
            text = prompt if self.mode == "raw" else masked
            ids = [UTF8.bos_id, *UTF8.encode(text), UTF8.special(SpecialToken.ANSWER)]
            if len(ids) > self.max_ctx:
                raise ValueError("Overlength observation")
            tokens.append(torch.tensor(ids))
            prices.append(cents % 100 if self.mode == "cents" else cents)
        device = self.actions.weight.device
        batch = nn.utils.rnn.pad_sequence(tokens, batch_first=True, padding_value=UTF8.pad_id).to(device)
        pos, mask = packed_layout(torch.zeros_like(batch), torch_module=torch)
        hidden = self.core.forward_hidden(batch, pos, mask)
        end = torch.tensor([len(t) - 1 for t in tokens], device=device)
        logits = self.actions(hidden[torch.arange(len(tokens), device=device), end]).float()
        if hasattr(self, "numeric") and not mute:
            x = logits.new_tensor([fields(p) for p in prompts])
            logits = logits + self.numeric(x).float()
        scores = logits
        if self.mode != "raw":
            scores = logits + (logits.new_tensor(prices)[:, None] / 100) * self.slopes()
        return (scores, logits) if components else scores


def objective(model, rows):
    scores, base = model([r["prompt"] for r in rows], components=True)
    y = scores.new_tensor([ACTIONS.index(r["target"]) for r in rows], dtype=torch.long)
    ce = _class_ce(scores, y)
    mode = model.mode
    if mode in ("paired", "permuted", "scale"):
        rival = y.view(-1, 2).flip(1).flatten()
        mask = (rival != y).float()
        if mode == "permuted":
            # Cycle the competitor among the other three actions, never into gold.
            rival = (rival + 1 + ((rival + 1) % 4 == y).long()) % 4
        diff = scores.gather(1, y[:, None]) - scores.gather(1, rival[:, None])
        rank = (F.relu(0.25 - diff.flatten()) * mask).mean()
        if mode == "scale":
            return ce * ((ce + rank) / ce.clamp_min(1e-8)).detach()
        return ce + rank
    if mode in ("value", "byte_value", "sham"):
        # Training targets only. No solver, computed value or threshold at inference.
        targets = []
        for row in rows:
            p, reward, outside = fields(row["prompt"])
            a = (2 * p - 1) * reward
            targets.append([reward, outside, a, -a])
        values = base.new_tensor(targets)
        if mode == "sham":
            values = values.roll(2, dims=0)
        # Keep utility scale identifiable while CE competes for the same logits.
        return ce + 4 * F.smooth_l1_loss(base / UNIT, values, beta=0.2)
    return ce
