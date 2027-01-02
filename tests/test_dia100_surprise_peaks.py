"""DIA-100 unit tests for `LevelC3SurprisePeaksReader` and `LevelB2_HardDemo`."""

from __future__ import annotations

import torch

from janus_nova_three.dia92_relations import make_dia92_pairs
from janus_nova_three.dia96_segmentation import LevelB2SharpBinding, LevelC3SurprisePeaksReader


def test_level_c3_surprise_peaks_nms_and_forward() -> None:
    torch.manual_seed(11)
    m = LevelC3SurprisePeaksReader(d_model=32, n_peaks=8, win_len=14, nms_radius=4, n_hops=4)
    recs = make_dia92_pairs(92101, 2, layout="chain2", fmt="fmt0_canon", unseen_names=True)
    logits, byte_loss, info = m.forward_with_aux(recs, torch.device("cpu"))
    assert logits.shape == (4, 4)
    assert torch.isfinite(logits).all() and torch.isfinite(byte_loss)
    assert float(info["mean_valid_peaks"].item()) >= 4.0

    # Verify NMS minimum spacing constraint >= nms_radius + 1 between adjacent peaks
    surp = torch.rand(2, 60)
    mask = torch.ones(2, 60, dtype=torch.bool)
    peaks, valid = m._select_surprise_peaks(surp, mask)
    for b in range(2):
        vp = peaks[b][valid[b]].tolist()
        assert vp == sorted(vp)
        for a, c in zip(vp, vp[1:]):
            assert c - a > m.nms_radius, f"NMS spacing violated: {vp}"


def test_level_b2_hard_demo_zero_string_eq() -> None:
    torch.manual_seed(7)
    m = LevelB2SharpBinding(d_emb=32, steps=4).eval()
    recs = make_dia92_pairs(96777, 4, layout="fork", fmt="fmt0_canon", ops=("FIRST", "LATEST"))
    demos = [r for r in recs if r.op == "FIRST"][:2]
    query = [r for r in recs if r.op == "FIRST"][2]
    out = m.forward_with_demos(demos, query, torch.tensor([-4.0, 4.0]), torch.device("cpu"), hard_thr=0.85, tau_demo=1.0)
    assert out.shape == (4,) and torch.isfinite(out).all()
