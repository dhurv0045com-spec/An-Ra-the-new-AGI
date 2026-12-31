"""Unit tests for DIA-80 `experiments/nova/neural_audit.py`."""

from __future__ import annotations

import numpy as np
import torch

from experiments.nova.neural_audit import (
    FEATURE_GROUPS,
    FrozenProjScout,
    LinearWalshScout,
    LocalMLPScout,
    PureNumpyGBDT,
    bayes_order2_evidence_scores,
    build_ood_world,
    fixed_interaction_energy_scores,
    fixed_walsh_ev_max_scores,
    fixed_walsh_z_max_scores,
    param_sha256,
)
from experiments.nova.neuro_bma import NovaScoutV2, compute_walsh_features


def test_fixed_baselines_and_bayes_order2_shapes_and_parity() -> None:
    rng = np.random.default_rng(80001)
    x = rng.integers(0, 2, size=(64, 24), dtype=np.intp)
    # Pure XOR on wires 2 and 7 (zero 1st-order marginals!)
    y = x[:, 2] ^ x[:, 7]
    xt = torch.from_numpy(x.astype(np.float32))[None, ...]
    yt = torch.from_numpy(y.astype(np.float32))[None, ...]
    feats = compute_walsh_features(xt, yt)[0].numpy()

    s_ev = fixed_walsh_ev_max_scores(feats)
    s_z = fixed_walsh_z_max_scores(feats)
    s_en = fixed_interaction_energy_scores(feats)
    s_b2 = bayes_order2_evidence_scores(x, y)

    for s in (s_ev, s_z, s_en, s_b2):
        assert s.shape == (24,)
        assert np.isfinite(s).all()
        top2 = set(np.argsort(-s)[:2].tolist())
        assert top2 == {2, 7}


def test_shallow_and_local_scouts_param_counts_and_hash_restore() -> None:
    lin = LinearWalshScout()
    assert sum(p.numel() for p in lin.parameters()) == 19
    frz = FrozenProjScout(width=96, depth=3)
    assert sum(p.numel() for p in frz.parameters() if p.requires_grad) == 289
    mlp = LocalMLPScout(width=96, depth=3)
    assert sum(p.numel() for p in mlp.parameters()) == 114145

    # Permutation equivariance for LocalMLPScout and LinearWalshScout
    x = torch.randint(0, 2, (1, 48, 20), dtype=torch.float32)
    y = torch.randint(0, 2, (1, 48), dtype=torch.float32)
    perm = torch.randperm(20)
    with torch.no_grad():
        assert torch.allclose(lin(x, y)[:, perm], lin(x[:, :, perm], y), atol=1e-5)
        assert torch.allclose(mlp(x, y)[:, perm], mlp(x[:, :, perm], y), atol=1e-5)

    # Exact SHA-256 weight restoration after lesion
    m = NovaScoutV2(width=32, depth=2)
    h0 = param_sha256(m)
    orig = {k: v.clone() for k, v in m.state_dict().items()}
    with torch.no_grad():
        for p in m.blocks[0].parameters():
            p.normal_()
    assert param_sha256(m) != h0
    m.load_state_dict(orig)
    assert param_sha256(m) == h0


def test_pure_numpy_gbdt_fit_and_roundtrip() -> None:
    rng = np.random.default_rng(80003)
    feats = rng.standard_normal((20, 16, 18)).astype(np.float32)
    targets = (feats[:, :, 3] > 0.5).astype(np.float32)
    gb = PureNumpyGBDT(n_trees=8, max_depth=3, lr=0.25, n_bins=8)
    gb.fit(feats, targets, pos_weight=2.0)
    p = gb.predict_scores(feats[0])
    assert p.shape == (16,) and np.all((p >= 0.0) & (p <= 1.0))
    gb2 = PureNumpyGBDT.from_dict(gb.to_dict())
    assert np.allclose(p, gb2.predict_scores(feats[0]), atol=1e-12)


def test_ood_parity4_has_near_zero_lower_order_correlations() -> None:
    x, y, _q, _t, wires = build_ood_world(80004, "parity4_d32", n_train=400, n_test=64)
    assert x.shape == (400, 32) and len(wires) == 4
    # On clean parity4, 1st order corr should be near 0
    z = (x * 2 - 1).astype(np.float64)
    yv = (y * 2 - 1).astype(np.float64)
    c1_max = float(np.abs((z.T @ yv) / len(y)).max())
    assert c1_max < 0.25
    assert set(FEATURE_GROUPS.keys()) == {"order1", "order2", "order3", "ev_only", "z_only"}
