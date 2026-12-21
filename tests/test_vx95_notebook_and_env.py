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
    # Gated wave MUST fail closed when VX95_PRIOR_SELECTION is missing
    monkeypatch.delenv("VX95_PRIOR_SELECTION", raising=False)
    monkeypatch.setenv("VX95_EXPORT_ONLY", "0")
    monkeypatch.setenv("VX95_PILOT", "1")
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
