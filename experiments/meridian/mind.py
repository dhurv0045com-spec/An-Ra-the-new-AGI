"""Janus 2 and the Meridian causal lesson model."""

import torch
import torch.nn.functional as F
from torch import nn

from experiments.echo.model import BLOCK, Echo, traces
from experiments.echo.model import adapter as echo_adapter


class Janus2(Echo):
    """Retain continuous state, learn which completed observations to trust."""

    def __init__(self, width):
        super().__init__("recurrent", width)
        self.arm = "janus2"
        self.gate = nn.Sequential(nn.Linear(7, 32), nn.SiLU(), nn.Linear(32, 2))

    def forward(self, tokens, intervention="none"):
        b, t = tokens.shape
        s = F.pad(tokens % 2, (0, -t % BLOCK)).reshape(b, -1, BLOCK).float() * 2 - 1
        ref = s[:, :, :1]
        u = s * ref
        pos = torch.arange(BLOCK, device=s.device).float().expand_as(u) / (BLOCK - 1)
        long, short = traces(s)
        if intervention == "permute":
            long, short = long.roll(1, 0), short.roll(1, 0)
        elif intervention == "no_lag2":
            mask = long.new_tensor([1, 0])
            long, short = long * mask, short * mask
        elif intervention == "erase":
            long, short = torch.zeros_like(long), torch.zeros_like(short)
        elif intervention != "none":
            raise ValueError(intervention)
        uncertainty = (
            1 + torch.arange(s.size(1), device=s.device).float()
        ).reciprocal()
        age = uncertainty.view(1, -1, 1).expand(b, -1, 1)
        g = self.gate(torch.cat([long, short, (long - short).abs(), age], -1)).sigmoid()
        # Recurrent state remains live in all interventions.
        h = long.lerp(short, g)
        a, c = h.unbind(-1)
        w = g[..., 0, None]
        features = torch.stack(
            [
                u,
                pos,
                u * pos,
                u.cumsum(-1) / (1 + pos * 15),
                u * (0.5 + w) + a[..., None],
                pos * (0.5 + g[..., 1, None]) + c[..., None],
            ],
            -1,
        )
        seq = self.encoder(features).reshape(b, -1, self.width)
        out, _ = self.core(seq)
        return (self.read(out).reshape_as(s) * ref).reshape(b, -1, 1)[:, :t]


class Layer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.qkv = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d * 3, bias=False))
        self.out = nn.Linear(d, d)
        self.mlp = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, d * 4), nn.GELU(), nn.Linear(d * 4, d)
        )

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = (
            self.qkv(x).reshape(b, t, 3, d // 64, 64).permute(2, 0, 3, 1, 4).unbind(0)
        )
        z = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(z.transpose(1, 2).reshape(b, t, d))
        return x + self.mlp(x)


class Meridian(nn.Module):
    """20 public features per question. No teacher ID or latent permutation."""

    def __init__(self, width, depth):
        super().__init__()
        self.width, self.depth = width, depth
        self.arm = "meridian"
        self.project = nn.Linear(20, width)
        self.pos = nn.Parameter(torch.randn(1, 64, width) * 0.02)
        self.layers = nn.Sequential(*(Layer(width) for _ in range(depth)))
        self.head = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 8)
        )

    def forward(self, x):
        if x.ndim == 2:  # numeric interface probes
            x = (
                (x[..., None] >> torch.arange(20, device=x.device)) & 1
            ).float() * 2 - 1
        return self.head(self.layers(self.project(x) + self.pos[:, : x.size(1)]))


def live_adapter(model, name):
    if isinstance(model, Janus2):
        return echo_adapter(model, name)
    from anra_v5.palantiri import GauntletBridge

    device = next(model.parameters()).device

    @torch.no_grad()
    def read(prompts):
        tokens = [list(str(p).encode()[-32:]) or [0] for p in prompts]
        x = torch.tensor([r + [0] * (32 - len(r)) for r in tokens], device=device)
        # Fix the GPU kernel shape for short numeric readouts, including
        # singleton calls. Each prompt remains an independent batch row.
        chunks = []
        for part in x.split(32):
            block = F.pad(part, (0, 0, 0, 32 - len(part)))
            chunks.append(model(block).sigmoid()[: len(part)])
        z = torch.cat(chunks)
        return z[range(len(tokens)), [len(r) - 1 for r in tokens], 0].cpu().tolist()

    return GauntletBridge.build_live_adapter(
        model_id=name,
        architecture_id="janus_united" if hasattr(model, "belief") else "meridian",
        io_contract="numeric_readout",
        module=model,
        device=str(device),
        predict_numeric_fn=read,
        batch_size=32,
    )


def make(cfg):
    if cfg["arm"] == "united":
        from .united import United

        return United(cfg["width"], cfg["depth"])
    return (
        Janus2(cfg["width"])
        if cfg["arm"] == "janus2"
        else Meridian(cfg["width"], cfg["depth"])
    )


def restore(checkpoint_path, device, io_contract, **kwargs):
    obj = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = make(obj["cfg"])
    model.load_state_dict(obj["weights"])
    return live_adapter(model.to(device).eval(), obj["name"])
