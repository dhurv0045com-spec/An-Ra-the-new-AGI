"""Tests for VX9.5 notebook emission, env-knob wiring, gate enforcement, and auto-resume."""

import json
from pathlib import Path

import pytest

from anra_v5.palantiri import verify_pinned_notebook_bytes
from experiments.vx95 import campaign
from experiments.vx95.notebook import build_vx95_notebook, emit_all_vx95_notebooks
from experiments.vx95.registry import WAVES


def test_all_five_notebooks_build_compile_and_byte_verify(tmp_path: Path):
    sha = "b" * 40
    paths = emit_all_vx95_notebooks(sha, tmp_path)
    assert len(paths) == 5
    for wave, p in zip(WAVES, paths, strict=True):
        nb = build_vx95_notebook(sha, wave)
        assert verify_pinned_notebook_bytes(p, nb)["match"] is True
        joined = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        assert "OWNER_AUTHORIZED = True" in joined
        assert "PILOT_ONLY = False" in joined
        assert "VX95_PRIOR_SELECTION" in joined
        assert "VX95_PILOT" in joined
        assert "VX95_EXPORT_ONLY" in joined
        assert "VX95_SESSION_MINUTES" in joined
        assert "--device" in joined
        assert "--kaggle-input-root" in joined


def test_dynamic_wave5_hydration_and_lifecycle_state_resolved(tmp_path: Path):
    sel = {
        "status": "CANDIDATES_QUALIFIED",
        "selected": [{"candidate_id": "dg_gated"}, {"candidate_id": "r3_pointer"}],
    }
    hydrated = campaign.hydrate_wave_jobs_from_selection("wave5_open_scale_confirm", sel, tiny=True)
    rids = {spec["recipe_id"] for spec in hydrated.values()}
    # Winners + preserved historical baseline anchor
    assert rids == {"dg_gated", "r3_pointer", "r0_pref_plus"}

    sel_path = tmp_path / "PRIOR_SELECTION.json"
    sel_path.write_text(json.dumps(sel), encoding="utf-8")
    res = campaign.run_wave(
        wave="wave5_open_scale_confirm",
        out_dir=tmp_path / "w5",
        source_commit="d" * 40,
        tiny=True,
        device="cpu",
        require_prior_selection=True,
        prior_selection_path=sel_path,
    )
    comp = res["exported"]["completion"]
    # Fixes V1 PENDING bug: every finished cold-rescored job must be SCIENTIFICALLY_RESOLVED
    assert comp["state_counts"].get("SCIENTIFICALLY_RESOLVED", 0) == 3
    assert comp["state_counts"].get("PENDING", 0) == 0
    for st in res["job_states"].values():
        assert st["state"] == "SCIENTIFICALLY_RESOLVED"
        assert st["native_eval"] is not None


def test_campaign_main_respects_env_knobs_and_gated_waves(tmp_path: Path, monkeypatch):
    # Explicit NO_CANDIDATE_QUALIFIED receipt MUST block Wave 5 fail-closed
    monkeypatch.delenv("VX95_PRIOR_SELECTION", raising=False)
    monkeypatch.setenv("VX95_EXPORT_ONLY", "0")
    monkeypatch.setenv("VX95_PILOT", "1")
    blocked_sel = tmp_path / "blocked_w5.json"
    blocked_sel.write_text(
        json.dumps({"status": "NO_CANDIDATE_QUALIFIED", "selected": [], "failed_mechanism": "primary_generalization_gain"}),
        encoding="utf-8",
    )
    monkeypatch.setenv("VX95_PRIOR_SELECTION", str(blocked_sel))
    with pytest.raises(ValueError, match="blocked"):
        campaign.main([
            "--wave", "wave5_open_scale_confirm",
            "--out", str(tmp_path / "w5_blocked"),
            "--tiny",
            "--device", "cpu",
            "--kaggle-input-root", str(tmp_path / "empty_input"),
        ])

    # Both Wave 5 and Wave 4 MUST fail closed if no repo-committed receipt exists
    monkeypatch.delenv("VX95_PRIOR_SELECTION", raising=False)
    monkeypatch.setattr(campaign, "DEFAULT_REPO_ROOT", tmp_path / "no_repo")
    with pytest.raises(ValueError, match="scientifically gated"):
        campaign.main([
            "--wave", "wave5_open_scale_confirm",
            "--out", str(tmp_path / "w5_missing"),
            "--tiny",
            "--device", "cpu",
            "--kaggle-input-root", str(tmp_path / "empty_input"),
        ])
    with pytest.raises(ValueError, match="scientifically gated"):
        campaign.main([
            "--wave", "wave4_integration_replication",
            "--out", str(tmp_path / "w4"),
            "--tiny",
            "--device", "cpu",
            "--kaggle-input-root", str(tmp_path / "empty_input"),
        ])

    # Gated wave MUST fail closed when PRIOR_SELECTION status != CANDIDATES_QUALIFIED
    bad_sel = tmp_path / "bad_sel.json"
    bad_sel.write_text(json.dumps({"status": "NO_CANDIDATE_QUALIFIED", "selected": [], "failed_mechanism": "regret"}), encoding="utf-8")
    monkeypatch.setenv("VX95_PRIOR_SELECTION", str(bad_sel))
    with pytest.raises(ValueError, match="blocked"):
        campaign.main([
            "--wave", "wave5_open_scale_confirm",
            "--out", str(tmp_path / "w5"),
            "--tiny",
            "--device", "cpu",
            "--kaggle-input-root", str(tmp_path / "empty_input"),
        ])

    # VX95_PILOT=1 runs exactly 2 jobs, VX95_EXPORT_ONLY=1 never trains
    monkeypatch.delenv("VX95_PRIOR_SELECTION", raising=False)
    monkeypatch.setenv("VX95_SESSION_MINUTES", "480")
    monkeypatch.setenv("VX95_PILOT", "1")
    monkeypatch.setenv("VX95_EXPORT_ONLY", "0")
    out_w1 = tmp_path / "w1"
    res1 = campaign.main([
        "--wave", "wave1_audit_anchors",
        "--out", str(out_w1),
        "--source", "c" * 40,
        "--tiny",
        "--device", "cpu",
        "--kaggle-input-root", str(tmp_path / "empty_input"),
    ])
    assert res1["pilot_only"] is True
    assert res1["training_invoked"] is True
    assert len(res1["job_states"]) == 2

    # Auto-resume from prior _RESUME.zip MUST skip completed jobs and NOT retrain them
    res2 = campaign.main([
        "--wave", "wave1_audit_anchors",
        "--out", str(out_w1),
        "--source", "c" * 40,
        "--tiny",
        "--device", "cpu",
        "--kaggle-input-root", str(tmp_path / "empty_input"),
    ])
    assert len(res2["skipped_completed_jobs"]) == 2
    assert res2["training_invoked"] is False

    # VX95_EXPORT_ONLY=1 never invokes training
    monkeypatch.setenv("VX95_EXPORT_ONLY", "1")
    res3 = campaign.main([
        "--wave", "wave1_audit_anchors",
        "--out", str(out_w1),
        "--source", "c" * 40,
        "--tiny",
        "--device", "cpu",
        "--kaggle-input-root", str(tmp_path / "empty_input"),
    ])
    assert res3["export_only"] is True
    assert res3["training_invoked"] is False


def test_prior_selection_auto_discovery_for_wave4_and_kaggle_input(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("VX95_PRIOR_SELECTION", raising=False)
    empty_in = tmp_path / "empty_input"
    empty_in.mkdir()

    # 1. Auto-discovers repo-committed Experiment Result/VX9.5/PRIOR_SELECTION_FOR_WAVE4.json
    found_repo = campaign.locate_prior_selection("wave4_integration_replication", None, empty_in)
    assert found_repo is not None
    assert found_repo.is_file()
    assert found_repo.name == "PRIOR_SELECTION_FOR_WAVE4.json"
    assert found_repo.parent.name == "VX9.5"
    doc = json.loads(found_repo.read_text(encoding="utf-8"))
    hydrated = campaign.hydrate_wave_jobs_from_selection("wave4_integration_replication", doc, tiny=False)
    assert len(hydrated) == 45
    assert {spec["recipe_id"] for spec in hydrated.values()} == {
        "r0_pref_plus",
        "r2_rel_pre",
        "r2_rel_post",
        "r3_center_learned",
        "r3_pointer",
        "r4_ab_none_noreplay",
        "r4_ab_none_primreplay",
        "r4_ab_csb_gsnp_primreplay",
        "r5_integrated_joint",
    }
    assert all(spec["scale"] == "S20" for spec in hydrated.values())
    assert all(spec["updates"] == 6144 for spec in hydrated.values())

    # 2. /kaggle/input receipt takes precedence over repo-committed file
    kaggle_ds = tmp_path / "kaggle_in" / "ds"
    kaggle_ds.mkdir(parents=True)
    kaggle_sel = kaggle_ds / "PRIOR_SELECTION_FOR_WAVE4.json"
    kaggle_sel.write_text(json.dumps({"status": "CANDIDATES_QUALIFIED", "selected": []}), encoding="utf-8")
    found_kaggle = campaign.locate_prior_selection("wave4_integration_replication", None, tmp_path / "kaggle_in")
    assert found_kaggle == kaggle_sel

    # 3. Explicit missing path MUST fail closed instead of falling back
    missing_explicit = tmp_path / "does_not_exist.json"
    with pytest.raises(ValueError, match="scientifically gated"):
        campaign.locate_prior_selection("wave4_integration_replication", missing_explicit, empty_in)

    # 4. Auto-discovers repo-committed Experiment Result/VX9.5/PRIOR_SELECTION_FOR_WAVE5.json (Briareus S50 Option A)
    found_w5 = campaign.locate_prior_selection("wave5_open_scale_confirm", None, empty_in)
    assert found_w5 is not None and found_w5.is_file()
    assert found_w5.name == "PRIOR_SELECTION_FOR_WAVE5.json"
    doc_w5 = json.loads(found_w5.read_text(encoding="utf-8"))
    hydrated_w5 = campaign.hydrate_wave_jobs_from_selection("wave5_open_scale_confirm", doc_w5, tiny=False)
    assert len(hydrated_w5) == 15
    assert {spec["recipe_id"] for spec in hydrated_w5.values()} == {
        "r0_pref_plus",
        "r2_rel_post",
        "r4_ab_none_noreplay",
        "r4_ab_none_primreplay",
        "r4_ab_csb_gsnp_primreplay",
    }
    assert all(spec["scale"] == "S50" for spec in hydrated_w5.values())
    assert all(spec["updates"] == 8192 for spec in hydrated_w5.values())
