"""Standalone GAUNTLET v4 loader for Y11's sorted JAX parameter leaves."""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

NAMES = ("embed", "attn_norm", "down", "ff_norm", "gate", "out", "qkv", "up", "norm")


class Decoder(nn.Module):
    def __init__(self, arrays, strength):
        super().__init__()
        self.strength = strength
        for name, a in zip(NAMES, arrays, strict=True):
            setattr(self, name, nn.Parameter(torch.tensor(a, dtype=torch.float32)))

    def forward(self, tokens):
        b, t = tokens.shape
        x = self.embed[tokens]
        heads = 4 if x.size(-1) == 32 else 8
        hd = x.size(-1) // heads
        pos = torch.arange(t, device=x.device)
        angles = pos[:, None] * (
            10000.0 ** (-torch.arange(0, hd, 2, device=x.device).float() / hd)
        )
        cos, sin = angles.cos()[None, :, None, :], angles.sin()[None, :, None, :]

        def rotate(y):
            a, b = y[..., ::2], y[..., 1::2]
            return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)

        previous = F.pad(tokens[:, :-1], (1, 0), value=-1)
        match = (tokens[:, :, None] == previous[:, None, :]) & (
            tokens[:, :, None] >= 16
        )
        bias = (
            match[:, None]
            * (torch.arange(heads, device=x.device)[None, :, None, None] < 2)
            * self.strength
        )

        def norm(y, w):
            return y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6) * w

        for i in range(self.qkv.shape[0]):
            h = norm(x, self.attn_norm[i])
            q, k, v = (
                a.reshape(b, t, heads, hd) for a in (h @ self.qkv[i]).chunk(3, -1)
            )
            z = torch.einsum("bthd,bshd->bhts", rotate(q), rotate(k)).float() * hd**-0.5
            z = (z + bias).masked_fill(pos[:, None] < pos[None, :], -1e9)
            att = torch.einsum("bhts,bshd->bthd", z.softmax(-1), v).reshape_as(x)
            x = x + (att @ self.out[i]).float()
            h = norm(x, self.ff_norm[i])
            x = (
                x
                + ((F.silu(h @ self.gate[i]) * (h @ self.up[i])) @ self.down[i]).float()
            )
        return (norm(x, self.norm) @ self.embed.T).float()

    @torch.no_grad()
    def choices(self, prompts, candidates):
        # Auxiliary text transfer only. No task parser, expected answers, or candidate index logits.
        rows = []
        for i, (prompt, opts) in enumerate(zip(prompts, candidates, strict=True)):
            for opt in opts:
                tail = list(opt.encode("utf8"))[:128] or [0]
                prefix = ([0] + list(prompt.encode("utf8")))[-(129 - len(tail)) :]
                rows.append((i, opt, prefix + tail, len(prefix)))
        out = [{} for _ in prompts]
        for start in range(0, len(rows), 32):
            chunk = rows[start : start + 32]
            width = max(len(r[2]) for r in chunk)
            tok = torch.tensor(
                [r[2] + [0] * (width - len(r[2])) for r in chunk],
                device=self.embed.device,
            )
            ll = (
                self(tok[:, :-1])
                .log_softmax(-1)
                .gather(-1, tok[:, 1:, None])
                .squeeze(-1)
            )
            for j, (i, opt, seq, k) in enumerate(chunk):
                out[i][opt] = float(ll[j, k - 1 : len(seq) - 1].mean())
        return out


def loader(checkpoint_path, device, io_contract, strength):
    with np.load(checkpoint_path, allow_pickle=False) as z:
        module = (
            Decoder([z[f"arr_{i}"] for i in range(len(NAMES))], strength)
            .to(device)
            .eval()
        )
    return {"module": module, "score_choices_fn": module.choices}
