"""Real PyTorch neural perception & adaptive routing encoder for JANUS NOVA ONE."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

REGIMES = ("binary_fast", "binary_gf2_bma", "nonbinary_cont", "modular")


def extract_unified_features(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract leak-free `(coord_feats [D, 8], global_feats [8])` strictly from `(x, y)`."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    yv = np.asarray(y, dtype=np.float32).reshape(-1)
    n, d = arr.shape
    if n == 0 or d == 0:
        return np.zeros((max(d, 1), 8), dtype=np.float32), np.zeros(8, dtype=np.float32)

    # Robust standardization
    x_mean = arr.mean(axis=0)
    x_std = np.maximum(arr.std(axis=0), 1e-4)
    xn = np.clip((arr - x_mean) / x_std, -6.0, 6.0)
    y_mean = float(yv.mean())
    y_std = float(max(float(yv.std()), 1e-4))
    yn = np.clip((yv - y_mean) / y_std, -6.0, 6.0)

    denom = max(float(n), 1.0)
    c1 = np.abs((xn.T @ yn) / denom)
    c1 = np.nan_to_num(c1, nan=0.0, posinf=0.0, neginf=0.0)
    max_c1 = float(c1.max())

    # Pairwise XOR / product interaction strength (bounded to first 48 cols for speed)
    d_pair = min(d, 48)
    c2_max = np.zeros(d, dtype=np.float32)
    c2_mean = np.zeros(d, dtype=np.float32)
    xp = xn[:, :d_pair]
    for j in range(d_pair):
        prod = np.clip(xp[:, j : j + 1] * xp, -12.0, 12.0)
        corr = np.abs((prod.T @ yn) / denom)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        corr[j] = 0.0
        c2_max[j] = float(corr.max())
        c2_mean[j] = float(corr.mean())
    max_c2 = float(c2_max.max())

    is_bin_x = np.array([1.0 if np.all(np.isin(np.unique(arr[:, j]), [0.0, 1.0])) else 0.0 for j in range(d)], dtype=np.float32)
    is_bin_y = 1.0 if np.all(np.isin(np.unique(yv), [0.0, 1.0])) else 0.0
    is_int_x = 1.0 if np.allclose(arr, np.round(arr), atol=1e-4) and not np.all(is_bin_x > 0.5) else 0.0
    var_x = np.clip(arr.var(axis=0), 0.0, 100.0).astype(np.float32)

    coord = np.stack([
        c1,
        np.full(d, max_c1, dtype=np.float32),
        c2_max,
        c2_mean,
        np.full(d, max_c2, dtype=np.float32),
        c2_max - c1,
        np.log1p(var_x),
        is_bin_x,
    ], axis=1).astype(np.float32)

    glob = np.array([
        math.log1p(n),
        math.log1p(d),
        float(min(n / max(d, 1), 20.0)),
        float(min(y_std, 10.0)),
        is_bin_y,
        is_int_x,
        max_c1,
        max_c2,
    ], dtype=np.float32)
    return coord, glob


class UnifiedNeuralRouter(nn.Module):
    """Variable-width neural salience + epistemic null + compute-regime router (~19K params).

    Processes arbitrary input width `D` cleanly with shared per-coordinate layers
    and global pooling — zero fixed-width embedding tables.
    """

    def __init__(self, coord_in_dim: int = 8, global_in_dim: int = 8, hidden_dim: int = 64) -> None:
        super().__init__()
        self.coord_enc = nn.Sequential(
            nn.Linear(coord_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.wire_head = nn.Linear(hidden_dim, 1)
        self.global_enc = nn.Sequential(
            nn.Linear(hidden_dim * 2 + global_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
        )
        self.null_head = nn.Linear(hidden_dim // 2, 1)
        self.regime_head = nn.Linear(hidden_dim // 2, len(REGIMES))

    def forward(
        self, coord_feats: torch.Tensor, global_feats: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Accepts unbatched `(D, 8), (8,)` or batched `(B, D, 8), (B, 8)`."""
        unbatched = coord_feats.ndim == 2
        if unbatched:
            coord_feats = coord_feats.unsqueeze(0)
            global_feats = global_feats.unsqueeze(0)
        h = self.coord_enc(coord_feats)  # (B, D, H)
        wire_logits = self.wire_head(h).squeeze(-1)  # (B, D)
        h_max = h.max(dim=1).values
        h_mean = h.mean(dim=1)
        g_in = torch.cat([h_max, h_mean, global_feats], dim=-1)
        g_h = self.global_enc(g_in)
        null_logit = self.null_head(g_h).squeeze(-1)  # (B,)
        regime_logits = self.regime_head(g_h)  # (B, 4)
        if unbatched:
            return wire_logits.squeeze(0), null_logit.squeeze(0), regime_logits.squeeze(0)
        return wire_logits, null_logit, regime_logits

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
