"""Price intervention on the X9 neural core. Public prompts in, action logits out."""
import re

import torch
from torch import nn
from torch.nn import functional as F

from anra_v5.elendril.representation import SpecialToken, UTF8
from v5_model.core import packed_layout
from experiments.x9.donors import _class_ce

ACTIONS = ("QUERY", "ABSTAIN", "ANSWER:A", "ANSWER:B")
PRICE = re.compile(r"(?<=Perfect observation costs )(?:([0-9]{1,3})\.([0-9]{2})|([0-9]{1,5}) cents)(?=\. Decide\.\Z)")


def factor(prompt):
    match = PRICE.search(prompt)
    if not match or prompt.count("Perfect observation costs ") != 1:
        raise ValueError("Expected one X9 perfect-observation price")
    whole, cents, explicit = match.groups()
    amount = int(explicit) if explicit is not None else 100*int(whole)+int(cents)
    return PRICE.sub("<PRICE>", prompt), amount


class PriceReadout(nn.Module):
    """Token-preserving X9 core, separate intervention on one action.

    In the structured arms the price never reaches the contextual encoder.
    A shared positive conversion from reward units to logits is learned.
    """
    def __init__(self, core, width, max_ctx, mode):
        super().__init__()
        if mode not in ("full", "cents", "free", "raw"):
            raise ValueError(mode)
        self.core = core
        self.max_ctx = max_ctx
        self.mode = mode
        self.actions = nn.Linear(width, len(ACTIONS))
        if mode == "free":
            self.price = nn.Linear(1, len(ACTIONS), bias=False)
        elif mode != "raw":
            self.log_scale = nn.Parameter(torch.zeros(()))

    @classmethod
    def from_x9(cls, model, mode="full"):
        # Shares the loaded backbone. Call on an isolated model per treatment.
        return cls(model.core, model.d_model, model.max_ctx, mode)

    def forward(self, prompts):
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
        end = torch.tensor([len(t)-1 for t in tokens], device=device)
        logits = self.actions(hidden[torch.arange(len(tokens), device=device), end]).float()
        if self.mode == "raw":
            return logits
        fee = logits.new_tensor(prices).unsqueeze(1) / 100
        if self.mode == "free":
            return logits + self.price(fee)
        query = logits[:, :1] - F.softplus(self.log_scale) * fee
        return torch.cat((query, logits[:, 1:]), dim=1)


def paired_loss(logits, targets, margin=0.25):
    """Separate crossing-pair ranking from decision CE. Both sides must be right."""
    if logits.ndim != 2 or logits.shape[1] != len(ACTIONS) or logits.shape[0] % 2:
        raise ValueError("Expected paired four-action logits")
    if targets.shape != logits.shape[:1] or (targets[::2] == targets[1::2]).any():
        raise ValueError("Each pair must cross the decision boundary")
    other = targets.view(-1, 2).flip(1).flatten()
    diff = logits.gather(1, targets[:, None]) - logits.gather(1, other[:, None])
    return _class_ce(logits, targets) + F.relu(margin - diff).mean()
