"""Episodic neural matching with optional iterative one-to-one refinement."""

import torch
from torch import nn

from experiments.meridian.mind import Meridian

from .constraints import condition


def read(weights, q):
    return ((q @ weights.transpose(-1, -2)) + 1).mul(0.5).clamp(0.0001, 0.9999)


def refine(p):
    for _ in range(4):
        p = p / p.sum(-2, keepdim=True).clamp_min(1e-8)
        p = p / p.sum(-1, keepdim=True).clamp_min(1e-8)
    return p


def numeric(model, tokens):
    """Predict the next transformed word for every byte prefix."""
    b, t = tokens.shape
    bits = (
        (tokens[..., None] >> torch.arange(8, device=tokens.device)) & 1
    ).float() * 2 - 1
    h = bits.new_zeros(b, t, 13, 20)
    for i in range(t):
        k = min(i // 2, 4)
        h[:, i, :k, :16] = bits[:, i - 2 * k : i].reshape(b, k, 16)
        h[:, i, :k, 17] = 1
    p, c, _, _ = model(h.flatten(0, 1), bits.reshape(-1, 1, 8))
    return torch.cat([p, c[..., None]], -1).view(b, t, 9).logit(eps=1e-6)


class Unified(nn.Module):
    def __init__(self):
        super().__init__()
        self.edge = nn.Sequential(
            nn.Linear(13, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1)
        )
        self.trust = nn.Sequential(
            nn.Linear(5, 16), nn.SiLU(), nn.Linear(16, 1), nn.Sigmoid()
        )
        self.critic = nn.Sequential(
            nn.Linear(3, 16), nn.SiLU(), nn.Linear(16, 1), nn.Sigmoid()
        )

    def belief(self, h):
        # Output by input compatibility for each possible source of a bit.
        c = h[:, :, 8:16, None] * h[:, :, None, :8]
        yes = (h[:, :, 18] > 0).float()
        no = (h[:, :, 18] < 0).float()
        hit = (c * yes[..., None, None]).sum(1)
        reject = (c * no[..., None, None]).sum(1) / 6
        old = c[:, :4].mean(1)
        new = c[:, 10:].sum(1)
        count = h[:, 10:, 17].sum(1)[:, None, None].expand_as(old)
        recent = (new + hit) / (count + yes.sum(1)[:, None, None]).clamp_min(1)

        def best(v):
            return v.amax(-1, keepdim=True).expand_as(v)

        gate = self.trust(
            torch.stack([old, recent, old * recent, best(old + recent), count], -1)
        ).squeeze(-1)
        features = torch.stack(
            [
                *(c[:, :4] * gate[:, None]).unbind(1),
                *c[:, 10:].unbind(1),
                hit,
                reject,
                count,
                gate * old,
                recent,
                best(old + recent),
            ],
            -1,
        )
        return self.edge(features).squeeze(-1).softmax(-1)

    def forward(self, h, q=None, mode="full"):
        if q is None:
            return numeric(self, h)
        edges = self.belief(h)
        if isinstance(self, Conditioned):
            edges = condition(h, edges)
        fast = read(edges, q)
        cert = (fast - 0.5).abs() * 2
        stats = torch.stack([cert.mean(-1), cert.amin(-1), cert.amax(-1)], -1)
        confidence = self.critic(stats.detach()).squeeze(-1)
        # A shared refinement benefits the entire set of simultaneous queries.
        route = confidence.mean(-1) < 0.90
        if isinstance(self, Conditioned):
            route = route | ((edges.sum(-2) - 1).abs().amax(-1) > 0.05)
        if mode == "single":
            route = torch.zeros_like(route)
        if mode == "always" or self.training:
            route = torch.ones_like(route)
        if route.any():
            updated = edges.clone()
            updated[route] = refine(edges[route])
            p = read(updated, q)
        else:
            p = fast
        return p, confidence, route, fast


class Conditioned(Unified):
    """Unified weights with explicit recent-label compatibility."""


def exact(h, q):
    p = read(condition(h), q)
    return p, p.maximum(1 - p).mean(-1), torch.zeros(len(q), dtype=torch.bool), p


class Backbone(Meridian):
    def __init__(self):
        super().__init__(64, 1)

    def forward(self, h, q=None, mode="full"):
        if q is None:
            return numeric(self, h)
        b, n, _ = q.shape
        z = h.new_zeros(b, n, 14, 20)
        z[:, :, :13] = h[:, None]
        z[:, :, -1, :8] = q
        z[:, :, -1, 19] = 1
        p = super().forward(z.flatten(0, 1))[:, -1].reshape_as(q).sigmoid()
        return p, p.maximum(1 - p).mean(-1), torch.zeros(b, dtype=torch.bool), p


def fixed(h, q):
    weight = h[:, :, 17] + (h[:, :, 18] > 0).float()
    score = (h[:, :, 8:16] * weight[..., None]).transpose(1, 2) @ h[:, :, :8]
    p = read((4 * score).softmax(-1), q)
    return p, p.maximum(1 - p).mean(-1), torch.zeros(len(q), dtype=torch.bool), p


def build(arm):
    return {"conditioned": Conditioned, "unified": Unified, "meridian": Backbone}[arm]()


def adapter(model, name):
    from anra_v5.palantiri import GauntletBridge

    @torch.no_grad()
    def predict(prompts):
        # Numeric interface probe only. Read byte pairs as demonstrations.
        h = torch.zeros(len(prompts), 13, 20)
        q = torch.zeros(len(prompts), 1, 8)
        for i, text in enumerate(prompts):
            raw = list(
                (text if isinstance(text, bytes) else str(text).encode())[-9:]
            ) or [0]
            bits = ((torch.tensor(raw)[:, None] >> torch.arange(8)) & 1) * 2 - 1
            k = (len(raw) - 1) // 2
            h[i, :k, :16] = bits[-1 - 2 * k : -1].reshape(k, 16)
            h[i, :k, 17] = 1
            q[i, 0] = bits[-1]
        return model(h, q)[0][:, 0, 0].tolist()

    return GauntletBridge.build_live_adapter(
        model_id=name,
        architecture_id="janus_unified" if isinstance(model, Unified) else "meridian",
        io_contract="numeric_readout",
        module=model,
        device="cpu",
        predict_numeric_fn=predict,
        batch_size=32,
    )


def restore(checkpoint_path, device, io_contract, **kwargs):
    if str(device) != "cpu":
        raise ValueError("CPU screen only")
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = build(state["arm"])
    model.load_state_dict(state["weights"])
    return adapter(model.eval(), state["name"])
