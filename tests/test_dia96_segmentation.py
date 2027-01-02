"""DIA-96 unit tests: LevelB2SharpBinding and LevelC2SurpriseSegmentedReader."""

from __future__ import annotations

import torch

from janus_nova_three.dia92_relations import make_dia92_pairs
from janus_nova_three.dia96_segmentation import LevelB2SharpBinding, LevelC2SurpriseSegmentedReader


def test_levelb2_and_surprise_seg_forward_backward() -> None:
    recs = make_dia92_pairs(96, 4, layout="chain2", fmt="fmt0_canon", unseen_names=True)
    b2 = LevelB2SharpBinding(32, 4)
    lb = b2(recs, torch.device("cpu"))
    assert lb.shape == (8, 4) and torch.isfinite(lb).all()
    lb.sum().backward()

    c2 = LevelC2SurpriseSegmentedReader(32, 10, 4)
    lc, lm_l, info = c2.forward_with_aux(recs, torch.device("cpu"))
    assert lc.shape == (8, 4) and torch.isfinite(lm_l) and info["mean_boundaries"].item() > 0.0
    (lc.sum() + lm_l).backward()
