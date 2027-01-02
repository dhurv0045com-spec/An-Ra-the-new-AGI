"""DIA-104 unit tests: EBER raw-byte forward, autonomous demo selection & sub-quadratic proposer."""

from __future__ import annotations

import numpy as np
import torch

from janus_nova_three.dia92_relations import make_dia92_pairs
from janus_nova_three.dia104_entities import (
    EffectBoundEntityReader,
    LevelB2SharpBindingV2,
    ResidualRelationshipProposer,
    autonomous_demo_infer,
)


def test_eber_raw_bytes_no_fixed_12_cap() -> None:
    torch.manual_seed(104)
    m = EffectBoundEntityReader(d_model=32, max_anchors=24, n_classes=5)
    prompts = [
        "TASK:mem\nFACTS:a0=1;b1=2;c2=3;d3=0;e4=1;f5=2;g6=3;h7=0;i8=1;j9=2\nQUERY:latest d3?\nCANDIDATES:0 | 1 | 2 | 3 | NONE\nOUTPUT:",
        "MEM [a0->1;b1->2;del(c2);rst(c2)] ? latest(a0) [0 | 1 | 2 | 3 | NONE] =>",
    ]
    out = m.encode_entities(prompts, torch.device("cpu"))
    assert out["logits"].shape == (2, 5) and torch.isfinite(out["logits"]).all()
    assert out["id_vec"].shape[1] == 24


def test_autonomous_demo_infer_handles_mixed_and_absent() -> None:
    torch.manual_seed(7)
    m = LevelB2SharpBindingV2(d_emb=32, steps=4).eval()
    recs = make_dia92_pairs(96777, 4, layout="fork", fmt="fmt0_canon", ops=("FIRST", "LATEST"))
    op_tw = torch.tensor([-5.0, 5.0])
    # Mixed pool (both FIRST & LATEST demos, zero hidden op label passed!)
    res_mix = autonomous_demo_infer(m, recs[:4], recs[4], op_tw, torch.device("cpu"))
    assert res_mix["log_probs"].shape == (4,) and torch.isfinite(res_mix["log_probs"]).all()
    # Absent demo pool
    res_emp = autonomous_demo_infer(m, [], recs[4], op_tw, torch.device("cpu"))
    assert res_emp["posterior"] == [0.5, 0.5]


def test_residual_proposer_is_strictly_subquadratic() -> None:
    rng = np.random.default_rng(104)
    X = rng.choice([-1.0, 1.0], size=(256, 32))
    y = 0.6 * X[:, 5] + 1.0 * (X[:, 5] * X[:, 19]) + 0.1 * rng.normal(size=256)
    prop = ResidualRelationshipProposer(n_features=32, top_k_stage1=8)
    exh = prop.propose_and_score(X, y, method="exhaustive")
    res = prop.propose_and_score(X, y, method="residual_adaptive", budget_pairs=28)
    assert res["ops_used"] < exh["ops_used"] // 4, f"Not sub-quadratic: {res['ops_used']} vs {exh['ops_used']}"
    assert res["best_r2"] > 0.25
