"""Unit tests for DIA-78 `experiments/nova/neuro_bma.py`."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from experiments.nova.neuro_bma import (
    N_WALSH_FEATURES,
    WIDE_FAMILIES,
    NovaScoutV2,
    WideSkillBank,
    build_wide_world,
    compute_walsh_features,
    extract_system2_support,
    mi16_select,
    neuro_bma_active_discover,
    weighted_support_loss,
)


def test_build_wide_world_disjoint_and_all_families() -> None:
    for width in (16, 32, 64):
        for fi, kind in enumerate(WIDE_FAMILIES):
            x, y, q, t, co, wires = build_wide_world(920000 + width * 10 + fi, kind, width, 0.0, 32, 16)
            assert x.shape == (32, width)
            assert q.shape == (16, width)
            assert y.shape == (32,) and t.shape == (16,)
            assert len(set(wires)) == len(wires)
            assert all(0 <= w < width for w in wires)
            sx = {r.tobytes() for r in x}
            sq = {r.tobytes() for r in q}
            assert len(sx) == 32 and len(sq) == 16 and len(sx & sq) == 0
            assert all(int(co(q[i])) == int(t[i]) for i in range(16))


def test_extract_system2_support_oracle_free_separation() -> None:
    x, y, _, _, _, wires = build_wide_world(920010, "major_pairs", 16, 0.15, 96, 16)
    q_s2, w_null = extract_system2_support(x, y)
    assert q_s2.shape == (16,)
    assert w_null < 0.25
    top6 = set(np.argsort(-q_s2)[:6].tolist())
    assert len(top6 & set(wires)) >= 5

    rng = np.random.default_rng(920011)
    w_ns = []
    q_ns = []
    for _ in range(5):
        y_noise = rng.integers(0, 2, size=96, dtype=np.intp)
        qn, wn = extract_system2_support(x, y_noise)
        w_ns.append(wn)
        q_ns.append(float(qn.mean()))
    assert float(np.mean(w_ns)) > 0.65
    assert float(np.mean(q_ns)) < 0.15


def test_walsh_features_and_scout_permutation_equivariance() -> None:
    torch.manual_seed(78)
    model = NovaScoutV2(width=48, depth=2).eval()
    for d in (16, 32, 64):
        x = torch.randint(0, 2, (2, 48, d), dtype=torch.float32)
        y = torch.randint(0, 2, (2, 48), dtype=torch.float32)
        feats = compute_walsh_features(x, y)
        assert feats.shape == (2, d, N_WALSH_FEATURES)
        assert torch.isfinite(feats).all()
        sup, nll = model(x, y)
        assert sup.shape == (2, d) and nll.shape == (2,)
        assert torch.isfinite(sup).all() and torch.isfinite(nll).all()

    # Exact permutation equivariance at D=32
    x0 = torch.randint(0, 2, (1, 64, 32), dtype=torch.float32)
    y0 = torch.randint(0, 2, (1, 64), dtype=torch.float32)
    perm = torch.randperm(32)
    with torch.no_grad():
        s1, n1 = model(x0, y0)
        s2, n2 = model(x0[:, :, perm], y0)
    assert torch.allclose(s1[:, perm], s2, atol=1e-4, rtol=1e-4)
    assert torch.allclose(n1, n2, atol=1e-4, rtol=1e-4)


def test_weighted_support_loss_backward_finite() -> None:
    model = NovaScoutV2(width=32, depth=2)
    x = torch.randint(0, 2, (4, 48, 16), dtype=torch.float32)
    y = torch.randint(0, 2, (4, 48), dtype=torch.float32)
    ts = torch.rand(4, 16)
    tn = torch.rand(4)
    sl, nl = model(x, y)
    loss = weighted_support_loss(sl, nl, ts, tn)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_mi16_select_and_neuro_active_no_leakage() -> None:
    x, y, q, _, co, _ = build_wide_world(920020, "novel", 32, 0.0, 48, 32)
    cols = mi16_select(x, y, k=16)
    assert len(cols) == 16 and len(set(cols)) == 16
    model = NovaScoutV2(width=32, depth=2).eval()
    res = neuro_bma_active_discover(
        model, x, y, co, q, budget=16, rescout_every=8, k=16, seed=920020, exclude_rows=q
    )
    assert res["queries_used"] == 16
    assert len(res["cols"]) == 16
    fx = {r.tobytes() for r in res["final_x"]}
    fq = {r.tobytes() for r in q}
    assert len(fx) == 48 + 16
    assert len(fx & fq) == 0


def test_wide_skillbank_d64_recall_reject_and_rollback() -> None:
    xA, yA, qA, tA, _, wiresA = build_wide_world(920030, "parity3", 64, 0.0, 96, 64)
    xB, yB, _, _, _, wiresB = build_wide_world(920031, "xor_pair_and", 64, 0.0, 64, 16)
    xC, yC, qC, _, coC, _ = build_wide_world(920032, "major_pairs", 64, 0.0, 32, 64)

    def _pad16(wires: tuple[int, ...], d: int = 64) -> tuple[int, ...]:
        s = list(wires)
        for j in range(d):
            if len(s) == 16:
                break
            if j not in s:
                s.append(j)
        return tuple(sorted(s))

    colsA = _pad16(wiresA)
    colsB = _pad16(wiresB)
    scout = NovaScoutV2(width=32, depth=2).eval()

    bank = WideSkillBank(max_slots=2)
    bank.archive(xA[:64], yA[:64], colsA, label="A")
    bank.archive(xB[:64], yB[:64], colsB, label="B")
    assert len(bank) == 2

    # Returning A->B->A at D=64
    r_ret = bank.query_recall(xA[64:96], yA[64:96], qA, scout=scout)
    assert r_ret["recalled"] is True and r_ret["slot_label"] == "A"
    acc_ret = float(np.mean((r_ret["pred"]["p"] >= 0.5).astype(np.intp) == tA))
    assert acc_ret >= 0.90

    # Novel A->B->C rejected
    r_nov = bank.query_recall(xC, yC, qC, scout=scout)
    assert r_nov["recalled"] is False and r_nov["slot_id"] == -1

    # Forced false recall rolls back after active episode
    bank_rb = WideSkillBank(max_slots=2, tau_recall=-100.0, max_w_null_pool=1.0, rollback_tau=1.0)
    bank_rb.archive(xA[:64], yA[:64], colsA, label="WRONG_A")
    er = bank_rb.continual_active_episode(
        xC, yC, coC, qC, scout=scout, budget=16, chunk_size=8, seed=920033, exclude_rows=qC
    )
    assert er["initial_recalled"] is True
    assert er["rolled_back"] is True
    assert er["final_recalled"] is False

    # Bound check
    bank.archive(xC, yC, colsA, label="C")
    assert len(bank) == 2


def test_wide_skillbank_validation() -> None:
    with pytest.raises(ValueError):
        WideSkillBank(max_slots=0)
    with pytest.raises(ValueError):
        build_wide_world(1, "unknown_kind", 16, 0.0, 16)
    with pytest.raises(ValueError):
        build_wide_world(1, "major_pairs", 4, 0.0, 16)
