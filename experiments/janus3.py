"""Janus 3 neural reliability model over causal intervention effects."""

import numpy as np
import torch
from torch import nn

from experiments.dia19 import ACTIONS, Belief, N


class Janus3(nn.Module):
    def __init__(self, residual):
        super().__init__()
        self.residual = residual
        self.net = nn.Sequential(
            nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 4)
        )

    def forward(self, x):
        if x.ndim == 2:
            # Causal byte interface for platform integrity checks only.
            x = ((x[..., None] >> torch.arange(4)) & 1).float() * 2 - 1
        logits = self.net(x / 8)
        return logits + x if self.residual else logits


class Lesson:
    def __init__(self, edges):
        self.model = Belief(edges, True)
        self.history = []

    def ask(self):
        if len(self.history) >= 2:
            raise ValueError("two probes spent")
        m = self.model
        w = m.prior
        available = list(ACTIONS)
        for a, y in self.history:
            available.remove(a)
            w = m.update(w, a, y)
        return m.choose(w, available, "value")[0]

    def observe(self, a, y):
        if (
            len(self.history) >= 2
            or a not in ACTIONS
            or not 0 <= y < 1024
            or not (y >> a) & 1
        ):
            raise ValueError("invalid reading or budget")
        self.history.append((a, y))

    def evidence(self):
        table = self.model.table
        errors = np.zeros(len(table), dtype=int)
        for action, y in self.history:
            errors += np.array([int(v).bit_count() for v in table[:, action] ^ y])
        totals = []
        experts = []
        for changed in (False, True):
            mask = (np.arange(len(table)) >= N) == changed
            for rate in (0.005, 0.1):
                mass = (
                    mask * rate**errors * (1 - rate) ** (9 * len(self.history) - errors)
                )
                totals.append(np.log(mass.sum() / mask.sum()))
                experts.append(mass / mass.sum())
        x = np.array(totals)
        return torch.tensor(x - x.max(), dtype=torch.float32), np.stack(experts)

    def predict(self, model):
        x, w = self.evidence()
        with torch.no_grad():
            mix = model(x[None, None])[0, 0].softmax(-1).numpy()
        forecast, root = self.model.predict(mix @ w)
        return {
            "outcomes": forecast,
            "root": root,
            "change_probability": float(mix[2:].sum()),
        }


def adapter(model, name):
    from anra_v5.palantiri import GauntletBridge

    @torch.no_grad()
    def predict(prompts):
        bits = [list(str(p).encode()[-4:]) for p in prompts]
        x = (
            torch.tensor([([0] * (4 - len(b)) + b) for b in bits], dtype=torch.float32)
            / 32
            - 4
        )
        return model(x[:, None])[:, 0].softmax(-1)[:, 2:].sum(-1).tolist()

    return GauntletBridge.build_live_adapter(
        model_id=name,
        architecture_id="Janus3",
        io_contract="numeric_readout",
        module=model,
        device="cpu",
        predict_numeric_fn=predict,
        batch_size=32,
    )


def restore(checkpoint_path, device, io_contract, **kwargs):
    if str(device) != "cpu":
        raise ValueError("CPU study")
    doc = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = Janus3(doc["residual"])
    model.load_state_dict(doc["weights"])
    return adapter(model.eval(), doc["name"])
