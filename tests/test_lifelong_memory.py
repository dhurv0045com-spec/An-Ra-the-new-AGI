"""Unit tests for DIA-85 `experiments/nova/lifelong_memory.py`."""

from __future__ import annotations

import numpy as np

from experiments.nova.lifelong_memory import (
    EWCContinualMLP,
    LifelongMemoryBank,
    build_120_episode_stream,
)


def test_stream_structure_and_strict_slot_cap() -> None:
    eps = build_120_episode_stream(0)
    assert len(eps) == 120
    counts: dict[str, int] = {}
    for e in eps:
        counts[e["etype"]] = counts.get(e["etype"], 0) + 1
    assert counts["core"] == 48
    assert counts["drift_pre"] == 6 and counts["drift_post"] == 6
    assert counts["novel"] == 48
    assert counts["noise"] == 12

    bank = LifelongMemoryBank("consolidated", max_slots=12)
    for e in eps[:20]:
        out = bank.process_episode(e["x_tr"], e["y_tr"], e["x_te"], seed=e["sid"], is_noise=(e["etype"] == "noise"))
        assert len(bank) <= 12
        assert out["p"].shape == (64,)
        assert np.isfinite(out["p"]).all()


def test_noise_admission_gate_rejects_fair_noise() -> None:
    rng = np.random.default_rng(985099)
    bank = LifelongMemoryBank("consolidated", max_slots=12)
    for i in range(10):
        x = rng.integers(0, 2, size=(36, 16), dtype=np.intp)
        y = rng.integers(0, 2, size=36, dtype=np.intp)
        q = rng.integers(0, 2, size=(16, 16), dtype=np.intp)
        bank.process_episode(x, y, q, seed=985099 + i, is_noise=True)
    assert bank.noise_admitted <= 1


def test_ewc_mlp_runs_cleanly() -> None:
    eps = build_120_episode_stream(1)
    ewc = EWCContinualMLP(d=16, width=32, lam=10.0, seed=1)
    p = ewc.process_episode(eps[0]["x_tr"], eps[0]["y_tr"], eps[0]["x_te"])
    assert p.shape == (64,) and np.isfinite(p).all()
