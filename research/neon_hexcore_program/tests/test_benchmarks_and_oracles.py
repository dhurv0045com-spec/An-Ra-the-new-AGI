"""Test HEX-V3 benchmark identifiability, truth firewall, shortcut ceilings, and Bellman DP oracle."""
from __future__ import annotations

from research.neon_hexcore_program.benchmarks.identifiable_worlds import (
    audit_benchmark_integrity,
    build_epistemic_voi_episode,
    build_incontext_4view_family,
    public_oracle_solve,
    stream_execution_batch,
)


def test_full_hexv3_benchmark_integrity_passes() -> None:
    res = audit_benchmark_integrity(worlds_per_cell=8)
    assert res["passed"], f"Benchmark audit failed: {res}"
    assert res["truth_leaks"] == 0
    assert res["oracle_exact"] == res["total_views"]
    assert res["constant_4view_joint"] == 0
    assert res["last_row_4view_joint"] == 0
    assert res["split_overlaps"] == {"train_dev": 0, "train_confirm": 0, "dev_confirm": 0}


def test_stream_execution_batch_returns_valid_padded_tensors() -> None:
    import random
    import torch

    xb, yb, lb = stream_execution_batch("train", batch_size=12, depths=(1, 2, 3), rng=random.Random(7), device=torch.device("cpu"))
    assert xb.shape[0] == 12
    assert yb.shape == (12,)
    assert lb.shape == (12,)
    assert int(yb.min().item()) >= 65 and int(yb.max().item()) < 81


def test_world_edit_forces_distinct_answers_across_all_families() -> None:
    for fam in ("automata", "register_alu", "pointer_graph", "dyck_stack"):
        f = build_incontext_4view_family(fam, "dev", world_id=123, depth=4)
        assert f["target_w0"] != f["target_w1"]
        for view in f["views"]:
            orc = public_oracle_solve(view["input_ids"])
            assert orc["identifiable"] and orc["target"] == view["target"]
            assert len(view["intermediate_states"]) == 5


def test_palantiri_bellman_dp_separates_ambiguous_vs_certain_voi() -> None:
    amb = build_epistemic_voi_episode(seed=5, query_cost=0.10, reliability=0.95, ambiguous=True)
    cert = build_epistemic_voi_episode(seed=5, query_cost=0.10, reliability=0.95, ambiguous=False)
    assert amb["dp_optimal_action"] == "QUERY"
    assert cert["dp_optimal_action"] == "ANSWER"
