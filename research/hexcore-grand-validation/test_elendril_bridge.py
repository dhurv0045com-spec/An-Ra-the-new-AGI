import json
from pathlib import Path

import pytest

import elendril_bridge as bridge


def test_bundle_contract_is_pinned_to_audited_elendril_source():
    closure = bridge.required_source_closure()
    assert closure["commit"] == "e21481ee1e11e1d2c4c97f2efe246efa8c5dee93"
    assert "experiments/x6/" in closure["roots"]
    assert "experiments/x4/" in closure["roots"]
    assert "experiments.x6.plan.run_x6_single_job" in closure["entrypoints"]


def test_historical_architectures_and_normalized_graft_path(tmp_path):
    models, plan, evaluator, schedule = bridge._load_pinned(tmp_path)
    bridge._install_normalized_byte_graft(models.X6CognitiveModel)
    assert {"R-Ref", "P-Ref", "D-GRAFT", "D-GRAFT-Sham", "X6-DenseControl"}.issubset(
        set(models.X6_ARCHITECTURES))
    active = models.build_x6_model("D-GRAFT", "tiny", seed=7)
    sham = models.build_x6_model("D-GRAFT-Sham", "tiny", seed=7)
    assert sum(p.numel() for p in active.parameters()) == sum(p.numel() for p in sham.parameters())
    assert tuple(active.donor_proj.weight.shape) == tuple(sham.donor_proj.weight.shape)
    probe = bridge._normalized_byte_canary(active)
    assert probe["normalized_path_live"]
    assert probe["normalized_byte_delta_max"] > 0
    assert probe["disabled_zero_effect"]


def test_run_executes_pinned_tiny_rref_job_and_writes_receipt(tmp_path):
    out = bridge.run({"architecture": "R-Ref", "updates": 1}, tmp_path, "cpu",
                     deadline=None, identity={"test": "tiny-canary"})
    assert out["status"] == "CANARY_COMPLETE"
    assert out["pinned_commit"] == bridge.PINNED_COMMIT
    assert out["results"][0]["architecture"] == "R-Ref"
    receipt = json.loads((Path(tmp_path) / "bridge_receipt.json").read_text(encoding="utf8"))
    assert receipt["results"][0]["receipt"]["finite_loss"]


def test_original_x2_p_r_bridge_uses_real_p_and_r_architectures(tmp_path):
    out = bridge.run({"bridge": "x2_pr", "updates": 1}, tmp_path, "cpu",
                     deadline=None, identity={"test": "x2-canary"})
    assert out["status"] == "CANARY_COMPLETE"
    assert out["comparison_class"] == "historical_elendril_x2_pr"
    assert [r["architecture"] for r in out["results"]] == ["P", "R"]
    assert all(r["receipt"]["final_receipt"]["status"] == "COMPLETE" for r in out["results"])
    assert "E quartet" in out["not_a_proxy_for"]


def test_canary_refuses_scientific_update_count(tmp_path):
    with pytest.raises(ValueError, match="capped at four"):
        bridge.run({"architecture": "R-Ref", "updates": 5}, tmp_path, "cpu")
