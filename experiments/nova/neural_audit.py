"""DIA-80: Auditing the True Contribution of Neural Learning vs Matched Classical & Lesion Controls.

Leaves all prior modules untouched. Every selector receives the exact same `(X, y)` and
shared 18-dim Walsh features where applicable, and feeds its top-16 selected columns into
the exact same calibrated System-2 engine (`width_adjusted_meta_bma`).

Competitors (13 arms):
  0-param baselines: random16, mi16, fixed_walsh_ev_max, fixed_walsh_z_max,
                     fixed_interaction_energy, bayes_order2_evidence
  Classical ML:      linear_walsh_learned (19 params), tree_walsh_learned (32-tree depth-3 GBDT)
  Neural controls:   random_init_scout, frozen_proj_scout (289 trainable readout params),
                     mlp_local_no_msg (no cross-variable message passing)
  DIA-78 trained:    novascout_g0, novascout_g1 (244,898 params)
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .calibrated_wide import width_adjusted_meta_bma
from .hbma import _ensure_tables_capacity
from .neuro_bma import (
    N_WALSH_FEATURES,
    WIDE_FAMILIES,
    NovaScoutV2,
    build_wide_world,
    compute_walsh_features,
    mi16_select,
    select_top_k,
)

# Walsh feature index groups for causal feature-removal lesions
WALSH_FEATURE_NAMES = (
    "c1", "c1_s", "c1_z", "c1_ev", "c1_rel",
    "p2_max", "p2_s", "p2_z", "p2_ev", "p2_top2", "p2_exc", "p2_top2_exc",
    "p3_max", "p3_s", "p3_z", "p3_ev", "p3_t3_exc",
    "y_bias",
)
FEATURE_GROUPS = {
    "order1": (0, 1, 2, 3, 4),
    "order2": (5, 6, 7, 8, 9, 10, 11),
    "order3": (12, 13, 14, 15, 16),
    "ev_only": (3, 8, 15),
    "z_only": (2, 7, 14),
}


def param_sha256(model: nn.Module) -> str:
    """Exact SHA-256 fingerprint of all model parameters (verifies lesion restoration)."""
    h = hashlib.sha256()
    for name, p in sorted(model.state_dict().items()):
        h.update(name.encode("utf-8"))
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 0-Parameter Fixed Walsh & Exact Order-2 Bayesian Baselines
# ---------------------------------------------------------------------------

def fixed_walsh_ev_max_scores(feats: np.ndarray) -> np.ndarray:
    """`max(c1_ev, p2_ev, p3_ev)` — 0 parameters."""
    return np.maximum.reduce([feats[:, 3], feats[:, 8], feats[:, 15]]).astype(np.float64)


def fixed_walsh_z_max_scores(feats: np.ndarray) -> np.ndarray:
    """`max(c1_z, p2_z, p3_z)` — 0 parameters."""
    return np.maximum.reduce([feats[:, 2], feats[:, 7], feats[:, 14]]).astype(np.float64)


def fixed_interaction_energy_scores(feats: np.ndarray) -> np.ndarray:
    """`c1_s^2 + p2_s^2 + p3_s^2` — 0 parameters."""
    return (feats[:, 1] ** 2 + feats[:, 6] ** 2 + feats[:, 13] ** 2).astype(np.float64)


def bayes_order2_evidence_scores(x_np: np.ndarray, y_np: np.ndarray) -> np.ndarray:
    """Exact 0-param Beta-Binomial marginal log-likelihood score per variable over orders 1 & 2."""
    xi = np.asarray(x_np, dtype=np.intp)
    yi = np.asarray(y_np, dtype=np.intp)
    n, d = xi.shape
    ll_tab, _, _ = _ensure_tables_capacity(max(n, 64))
    # Use log-marginal summed over EPS_GRID via simple uniform-eps average (fast & exact)
    # Null baseline for centering
    y1 = int(yi.sum())
    y0 = n - y1
    ll0_e = ll_tab[:, y0, y1]
    m0 = float(ll0_e.max())
    ll_null = m0 + math.log(float(np.exp(ll0_e - m0).mean()))

    # Order 1
    x1_y1 = (xi * yi[:, None]).sum(axis=0)
    x1_y0 = xi.sum(axis=0) - x1_y1
    x0_y1 = y1 - x1_y1
    x0_y0 = y0 - x1_y0
    ll1_e = ll_tab[:, x0_y0, x1_y0] + ll_tab[:, x0_y1, x1_y1]  # [E, D]
    m1 = ll1_e.max(axis=0)
    s1 = m1 + np.log(np.exp(ll1_e - m1[None, :]).mean(axis=0)) - ll_null

    # Order 2 (all unordered pairs) vectorized via int counts
    scores = np.maximum(0.0, s1).astype(np.float64)
    if d >= 2:
        pairs = np.asarray(list(combinations(range(d), 2)), dtype=np.intp)
        xa = xi[:, pairs[:, 0]]  # [N, P]
        xb = xi[:, pairs[:, 1]]
        c00 = ((xa == 0) & (xb == 0))
        c01 = ((xa == 0) & (xb == 1))
        c10 = ((xa == 1) & (xb == 0))
        c11 = ((xa == 1) & (xb == 1))
        yv = yi[:, None]
        n00_1 = (c00 & (yv == 1)).sum(axis=0)
        n00_0 = c00.sum(axis=0) - n00_1
        n01_1 = (c01 & (yv == 1)).sum(axis=0)
        n01_0 = c01.sum(axis=0) - n01_1
        n10_1 = (c10 & (yv == 1)).sum(axis=0)
        n10_0 = c10.sum(axis=0) - n10_1
        n11_1 = (c11 & (yv == 1)).sum(axis=0)
        n11_0 = c11.sum(axis=0) - n11_1
        ll2_e = (
            ll_tab[:, n00_0, n00_1]
            + ll_tab[:, n01_0, n01_1]
            + ll_tab[:, n10_0, n10_1]
            + ll_tab[:, n11_0, n11_1]
        )
        m2 = ll2_e.max(axis=0)
        s2 = m2 + np.log(np.exp(ll2_e - m2[None, :]).mean(axis=0)) - ll_null
        # Best pair marginal gain per variable (max is width-stable; avoids diluting sparse signal)
        best_p = np.full(d, -1e9, dtype=np.float64)
        np.maximum.at(best_p, pairs[:, 0], s2)
        np.maximum.at(best_p, pairs[:, 1], s2)
        scores = scores + np.maximum(0.0, best_p)
    return scores


# ---------------------------------------------------------------------------
# Shallow Classical & Local Neural Competitors
# ---------------------------------------------------------------------------

class LinearWalshScout(nn.Module):
    """19-parameter logistic regression over the 18 Walsh features (no interaction, no pooling)."""

    def __init__(self, in_dim: int = N_WALSH_FEATURES) -> None:
        super().__init__()
        self.head = nn.Linear(in_dim, 1)

    def forward_features(self, feats: torch.Tensor) -> torch.Tensor:
        return self.head(feats).squeeze(-1)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.forward_features(compute_walsh_features(x, y))


class LocalMLPScout(nn.Module):
    """Per-variable residual MLP with NO cross-variable message passing (width=96, depth=3)."""

    def __init__(self, in_dim: int = N_WALSH_FEATURES, width: int = 96, depth: int = 3) -> None:
        super().__init__()
        self.width = int(width)
        self.depth = int(depth)
        self.in_proj = nn.Sequential(nn.Linear(in_dim, self.width), nn.SiLU())
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(self.width),
                nn.Linear(self.width, 2 * self.width),
                nn.SiLU(),
                nn.Linear(2 * self.width, self.width),
            )
            for _ in range(self.depth)
        )
        self.out_head = nn.Sequential(nn.LayerNorm(self.width), nn.Linear(self.width, 1))

    def forward_features(self, feats: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(feats)
        for blk in self.blocks:
            h = h + blk(h)
        return self.out_head(h).squeeze(-1)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.forward_features(compute_walsh_features(x, y))


class FrozenProjScout(nn.Module):
    """Randomly initialized frozen equivariant backbone with trainable LayerNorm+Linear readout (289 params)."""

    def __init__(self, width: int = 96, depth: int = 3, seed: int = 80002) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.backbone = NovaScoutV2(width=width, depth=depth)
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        for p in self.backbone.support_head.parameters():
            p.requires_grad_(True)

    def forward_features(self, feats: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            h = self.backbone.in_proj(feats)
            for blk in self.backbone.blocks:
                h = blk(h)
        return self.backbone.support_head(h).squeeze(-1)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.forward_features(compute_walsh_features(x, y))


@dataclass
class _TreeNode:
    feat: int = -1
    thresh: float = 0.0
    left: int = -1
    right: int = -1
    value: float = 0.0


class PureNumpyGBDT:
    """Fast deterministic depth-3 gradient-boosted regression trees for weighted BCE logits."""

    def __init__(self, n_trees: int = 32, max_depth: int = 3, lr: float = 0.15, n_bins: int = 16) -> None:
        self.n_trees = int(n_trees)
        self.max_depth = int(max_depth)
        self.lr = float(lr)
        self.n_bins = int(n_bins)
        self.base_logit: float = 0.0
        self.trees: list[list[dict[str, Any]]] = []

    @staticmethod
    def _augment(feats: np.ndarray) -> np.ndarray:
        """Append 3 global context stats (max c1_ev, max p2_ev, max p3_ev) for fair tree comparison."""
        # feats: [B, D, 18] -> [B*D, 21]
        g1 = feats[:, :, 3:4].max(axis=1, keepdims=True)
        g2 = feats[:, :, 8:9].max(axis=1, keepdims=True)
        g3 = feats[:, :, 15:16].max(axis=1, keepdims=True)
        b, d, _ = feats.shape
        g = np.concatenate([
            np.broadcast_to(g1, (b, d, 1)),
            np.broadcast_to(g2, (b, d, 1)),
            np.broadcast_to(g3, (b, d, 1)),
        ], axis=-1)
        return np.concatenate([feats, g], axis=-1).astype(np.float32)

    def _fit_tree(
        self, X: np.ndarray, grad: np.ndarray, hess: np.ndarray, bins: list[np.ndarray]
    ) -> list[dict[str, Any]]:
        nodes: list[dict[str, Any]] = []

        def _build(idx: np.ndarray, depth: int) -> int:
            nid = len(nodes)
            G = float(grad[idx].sum())
            H = float(hess[idx].sum()) + 1.0
            val = -G / H
            nodes.append({"feat": -1, "thresh": 0.0, "left": -1, "right": -1, "value": val})
            if depth >= self.max_depth or len(idx) < 40:
                return nid
            best_gain = 1e-4
            best_f = -1
            best_t = 0.0
            parent_score = (G * G) / H
            Xf = X[idx]
            gf = grad[idx]
            hf = hess[idx]
            for f in range(X.shape[1]):
                col = Xf[:, f]
                for th in bins[f]:
                    ml = col <= th
                    nl = int(ml.sum())
                    if nl < 20 or (len(idx) - nl) < 20:
                        continue
                    Gl = float(gf[ml].sum())
                    Hl = float(hf[ml].sum()) + 1.0
                    Gr = G - Gl
                    Hr = H - Hl
                    gain = (Gl * Gl) / Hl + (Gr * Gr) / Hr - parent_score
                    if gain > best_gain:
                        best_gain = gain
                        best_f = f
                        best_t = float(th)
            if best_f >= 0:
                ml = X[idx, best_f] <= best_t
                nodes[nid]["feat"] = best_f
                nodes[nid]["thresh"] = best_t
                nodes[nid]["left"] = _build(idx[ml], depth + 1)
                nodes[nid]["right"] = _build(idx[~ml], depth + 1)
            return nid

        _build(np.arange(len(X), dtype=np.intp), 0)
        return nodes

    @staticmethod
    def _eval_tree(nodes: list[dict[str, Any]], X: np.ndarray) -> np.ndarray:
        out = np.empty(len(X), dtype=np.float64)
        for i in range(len(X)):
            nid = 0
            while True:
                nd = nodes[nid]
                f = nd["feat"]
                if f < 0:
                    out[i] = nd["value"]
                    break
                nid = nd["left"] if X[i, f] <= nd["thresh"] else nd["right"]
        return out

    def fit(self, feats_3d: np.ndarray, targets_2d: np.ndarray, *, pos_weight: float = 4.0) -> None:
        aug = self._augment(feats_3d)
        X = aug.reshape(-1, aug.shape[-1])
        y = targets_2d.reshape(-1).astype(np.float64)
        w = 1.0 + (float(pos_weight) - 1.0) * y
        p0 = float(np.clip((w * y).sum() / max(w.sum(), 1e-6), 1e-3, 1.0 - 1e-3))
        self.base_logit = math.log(p0 / (1.0 - p0))
        logits = np.full(len(X), self.base_logit, dtype=np.float64)
        qs = np.linspace(0.08, 0.92, self.n_bins)
        bins = [np.unique(np.quantile(X[:, f], qs)) for f in range(X.shape[1])]
        self.trees = []
        for _ in range(self.n_trees):
            p = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
            grad = w * (p - y)
            hess = w * np.maximum(p * (1.0 - p), 1e-4)
            tree = self._fit_tree(X, grad, hess, bins)
            self.trees.append(tree)
            logits += self.lr * self._eval_tree(tree, X)

    def predict_scores(self, feats_2d: np.ndarray) -> np.ndarray:
        aug = self._augment(feats_2d[None, ...])[0]
        logits = np.full(len(aug), self.base_logit, dtype=np.float64)
        for tree in self.trees:
            logits += self.lr * self._eval_tree(tree, aug)
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_trees": self.n_trees,
            "max_depth": self.max_depth,
            "lr": self.lr,
            "base_logit": self.base_logit,
            "trees": self.trees,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PureNumpyGBDT:
        obj = cls(n_trees=d["n_trees"], max_depth=d["max_depth"], lr=d["lr"])
        obj.base_logit = float(d["base_logit"])
        obj.trees = d["trees"]
        return obj


# ---------------------------------------------------------------------------
# OOD Stress World Generators
# ---------------------------------------------------------------------------

def build_ood_world(
    sid: int,
    ood_kind: str,
    *,
    n_train: int = 96,
    n_test: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[int, ...]]:
    """Build out-of-distribution stress worlds for DIA-80C."""
    rng = np.random.default_rng(int(sid))
    if ood_kind == "d96_zeroshot":
        fam = WIDE_FAMILIES[int(sid) % len(WIDE_FAMILIES)]
        x, y, q, t, _, wires = build_wide_world(sid, fam, 96, 0.15, n_train, n_test)
        return x, y, q, t, wires

    if ood_kind == "parity4_d32":
        # ZERO 1st-, 2nd-, and 3rd-order Walsh marginals! Mathematical blind spot of 3rd-order Walsh!
        wires = tuple(int(v) for v in sorted(rng.choice(32, size=4, replace=False).tolist()))
        w0, w1, w2, w3 = wires
        x = rng.integers(0, 2, size=(n_train, 32), dtype=np.intp)
        q = rng.integers(0, 2, size=(n_test, 32), dtype=np.intp)
        y_clean = x[:, w0] ^ x[:, w1] ^ x[:, w2] ^ x[:, w3]
        y = y_clean ^ (rng.random(n_train) < 0.15).astype(np.intp)
        t = q[:, w0] ^ q[:, w1] ^ q[:, w2] ^ q[:, w3]
        return x, y, q, t, wires

    if ood_kind == "high_noise_30pct":
        fam = WIDE_FAMILIES[int(sid) % len(WIDE_FAMILIES)]
        x, y, q, t, _, wires = build_wide_world(sid, fam, 64, 0.30, n_train, n_test)
        return x, y, q, t, wires

    if ood_kind == "correlated_x_d64":
        fam = ("parity3", "xor_pair_and", "novel", "cascade", "major_pairs", "unseen_gated6")[int(sid) % 6]
        _, _, _, _, oracle, wires = build_wide_world(sid, fam, 64, 0.15, 8, 8)
        # Generate block-8 correlated binary X (rho = 0.60)
        s_sh = math.sqrt(0.60)
        s_in = math.sqrt(0.40)
        n_tot = n_train + n_test
        x_all = np.empty((n_tot, 64), dtype=np.intp)
        for st in range(0, 64, 8):
            g = rng.standard_normal((n_tot, 1))
            e = rng.standard_normal((n_tot, 8))
            x_all[:, st : st + 8] = ((s_sh * g + s_in * e) >= 0.0).astype(np.intp)
        x = x_all[:n_train]
        q = x_all[n_train:]
        y_clean = np.array([oracle(r) for r in x], dtype=np.intp)
        y = y_clean ^ (rng.random(n_train) < 0.15).astype(np.intp)
        t = np.array([oracle(r) for r in q], dtype=np.intp)
        return x, y, q, t, wires

    raise ValueError(f"Unknown ood_kind: {ood_kind!r}")


def eval_selector_on_world(
    cols: tuple[int, ...],
    x: np.ndarray,
    y: np.ndarray,
    q: np.ndarray,
    t: np.ndarray,
    wires: tuple[int, ...],
    *,
    ambient_d: int | None = None,
) -> dict[str, Any]:
    """Score selected top-16 columns with exact calibrated System-2 `width_adjusted_meta_bma`."""
    ad = x.shape[1] if ambient_d is None else int(ambient_d)
    res = width_adjusted_meta_bma(x[:, cols], y, q[:, cols], ambient_d=ad, use_retrieval=False)
    pv = res["p"]
    preds = (pv >= 0.5).astype(np.intp)
    correct = int((preds == t).sum())
    sq = float(((pv - t) ** 2).sum())
    wr = len(set(cols) & set(wires)) / max(len(wires), 1)
    return {
        "n_q": len(t),
        "correct": correct,
        "exact": int(correct == len(t)),
        "squared": round(sq, 6),
        "w_null": round(float(res["w_null"]), 5),
        "wire_recall": round(float(wr), 4),
        "cols": list(cols),
    }


def weighted_sup_only_loss(sup_logits: torch.Tensor, target_sup: torch.Tensor, pos_weight: float = 4.0) -> torch.Tensor:
    w = 1.0 + (float(pos_weight) - 1.0) * target_sup
    return (F.binary_cross_entropy_with_logits(sup_logits, target_sup, reduction="none") * w).mean()


__all__ = [
    "FEATURE_GROUPS",
    "WALSH_FEATURE_NAMES",
    "FrozenProjScout",
    "LinearWalshScout",
    "LocalMLPScout",
    "PureNumpyGBDT",
    "bayes_order2_evidence_scores",
    "build_ood_world",
    "eval_selector_on_world",
    "fixed_interaction_energy_scores",
    "fixed_walsh_ev_max_scores",
    "fixed_walsh_z_max_scores",
    "mi16_select",
    "param_sha256",
    "select_top_k",
    "weighted_sup_only_loss",
]
