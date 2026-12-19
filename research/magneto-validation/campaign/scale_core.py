"""Task-conditioned Transformer producing differentiable operator coordinates."""
import os
import torch
from torch import nn


class ProgramCore(nn.Module):
    def __init__(self, outputs, seed, scale, device):
        super().__init__()
        if scale != "S9":
            raise ValueError(f"Unsupported operator scale {scale}")
        width, depth, heads = (32, 2, 4) if os.environ.get("ANRA_OPERATOR_TINY") == "1" else (304, 8, 8)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 73001)
            self.tokens = nn.Parameter(torch.randn(len(outputs), width) * .02)
            layer = nn.TransformerEncoderLayer(width, heads, width*4, dropout=0.,
                                               activation="gelu", batch_first=True,
                                               norm_first=True)
            self.layers = nn.ModuleList([layer] + [
                nn.TransformerEncoderLayer(width, heads, width*4, dropout=0.,
                                           activation="gelu", batch_first=True,
                                           norm_first=True) for _ in range(depth-1)])
            self.norm = nn.LayerNorm(width)
            self.heads = nn.ModuleList(nn.Linear(width, size) for size in outputs)
            for head in self.heads:
                nn.init.normal_(head.weight, std=.005)
                nn.init.zeros_(head.bias)
        self.to(device)

    def forward(self):
        x = self.tokens.unsqueeze(0)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)[0]
        return [head(x[i]) for i, head in enumerate(self.heads)]
