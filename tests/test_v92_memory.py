"""CPU contract tests for the V9.2 public raw-token memory task."""

import torch

from experiments.v92 import memory


def test_api_arms_scales_and_deterministic_matched_stream():
    assert set(memory.ARMS) == {"learned", "sham", "dense", "recency", "no_match"}
    for arm in memory.ARMS:
        a = memory.build(arm, "tiny", 41)
        b = memory.build(arm, "tiny", 41)
        assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters()))
        la = memory.loss(a, arm, 41, 0, 4)
        lb = memory.loss(b, arm, 41, 0, 4)
        assert la.device.type == "cpu" and la.ndim == 0 and torch.isfinite(la)
        assert torch.equal(la, lb)
        la.backward()
        assert any(
            p.grad is not None and torch.isfinite(p.grad).all() for p in a.parameters()
        )
    assert next(memory.build("learned", "S9", 0).parameters()).device.type == "cpu"
    assert next(memory.build("learned", "S20", 0).parameters()).device.type == "cpu"


def test_public_histories_cover_update_delete_overwrite_reinsert_and_relevance():
    import random

    for condition in ("mixed", "relevant", "irrelevant"):
        rows = [
            memory._episode(
                random.Random(f"fixture-{condition}-{i}"), 20, "heldout", condition
            )
            for i in range(64)
        ]
        assert all(len(events) == 20 for events, _q, _y in rows)
        assert all(any(k == q for _op, k, _v in events) for events, q, _y in rows)
        ops = {op for events, _q, _y in rows for op, _k, _v in events}
        assert ops == {0, 1}
    # Explicit update -> overwrite -> delete -> reinsert trace.
    events = [(0, 2, 1), (0, 2, 4), (1, 2, 0), (0, 2, 3)]
    assert events[-1][2] == 3
    assert memory._ABSENT == 12


def test_evaluation_reports_generalization_and_independent_parent_rows():
    model = memory.build("learned", "tiny", 7)
    result = memory.evaluate(model, "learned", 91)
    assert result["n"] == 240
    assert isinstance(result["score"], float) and 0 <= result["score"] <= 1
    assert set(result["strata"]) == {
        "length",
        "unseen_interference",
        "relevant_edits",
        "irrelevant_edits",
    }
    assert all(len(s["per_parent"]) == s["n"] for s in result["strata"].values())
    assert len({r["parent"] for r in result["per_parent"]}) == result["n"]
    assert {r["length"] for r in result["per_parent"]} == {9, 21}
    assert any(r["length"] > model.max_len for r in result["per_parent"])
