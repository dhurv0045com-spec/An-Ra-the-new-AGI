"""DIA-92 unit tests: multi-format counterfactual pairs, parser-free slot reader, demo semantics."""

from __future__ import annotations

import torch

from janus_nova_three.dia92_relations import (
    FORMATS,
    DemoConditionedOpInferer,
    FlatByteControl,
    LevelAParserReader,
    LevelBLearnedBinding,
    LevelCRawSlotReader,
    make_dia92_pairs,
    oracle_resolve,
)


def test_dia92_counterfactual_pairs_all_formats_and_ops() -> None:
    for fmt in FORMATS:
        recs = make_dia92_pairs(42, 6, layout="chain2", fmt=fmt, ops=("FIRST", "LATEST", "SECOND_LATEST"), unseen_names=True)
        assert len(recs) == 12
        for i in range(0, len(recs), 2):
            a, b = recs[i], recs[i + 1]
            assert a.gold != b.gold
            assert oracle_resolve(a.target_str, list(a.edges), a.op) == a.gold
            assert oracle_resolve(b.target_str, list(b.edges), b.op) == b.gold


def test_dia92_levels_abc_and_demo_inferer_gradients() -> None:
    recs = make_dia92_pairs(17, 4, layout="fork", fmt="fmt0_canon", unseen_names=True)
    for model in (LevelAParserReader(16, 4), LevelBLearnedBinding(16, 4), LevelCRawSlotReader(32, 8, 4), FlatByteControl(32)):
        logits = model(recs, torch.device("cpu"))
        assert logits.shape == (8, 4)
        assert torch.isfinite(logits).all()
        logits.sum().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)

    inf = DemoConditionedOpInferer()
    demos = [r for r in recs if r.op == "FIRST"][:2]
    q = [r for r in recs if r.op == "FIRST"][2]
    out = inf.forward_with_demos(demos, q, torch.device("cpu"))
    assert out.shape == (4,) and torch.isfinite(out).all()
