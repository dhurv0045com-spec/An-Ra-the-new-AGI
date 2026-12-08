from __future__ import annotations

import hashlib
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from experiments.x7b.campaign import (
    classify_legacy_evidence,
    discover_and_extract_volumes,
    qualify_gpu_lanes,
    run_dynamic_session,
    verify_legacy_archive,
    verify_completed_cohort_before_confirmation,
)
from experiments.x7.custody import file_sha, write_json
from experiments.x7.release import publish
from experiments.x7b.notebook import build_notebook, validate_notebook


def _volume(root: Path, *, source="old-source", protocol="old-protocol"):
    root.mkdir(parents=True)
    write_json(root / "X7_VOLUME.json", {"source": source, "protocol": protocol})
    publish(root)
    return root


def test_classifies_full_partial_and_changed_behavior_without_overclaiming():
    receipt = {
        "id": "job",
        "spec": {"source": "old", "updates": 1024},
        "spec_sha256": "b" * 64,
        "checkpoint": "a" * 64,
        "state": {"step": 917},
    }
    common = dict(
        receipt=receipt,
        current_source="new",
        current_protocol="protocol",
        old_protocol="protocol",
        legacy_source="old",
        checkpoint_verified=True,
        behavior_unchanged=True,
        legacy_closure_match=True,
    )
    assert classify_legacy_evidence(**common)["state"] == "EXACT_RESUME_COMPATIBLE"
    complete = dict(receipt, state={"step": 1024})
    assert classify_legacy_evidence(**(common | {"receipt": complete}))["state"] == "VERIFIED_REUSABLE"
    assert classify_legacy_evidence(**(common | {"behavior_unchanged": False}))["state"] == "REQUIRES_NEW_MATCHED_COMPARISON"
    assert classify_legacy_evidence(**(common | {"checkpoint_verified": False}))["state"] == "HISTORICAL_DIAGNOSTIC_ONLY"


def test_dynamic_lanes_refill_fast_gpu_before_peer_finishes(tmp_path):
    jobs = [
        {"job_id": "slow", "updates": 1, "estimated_seconds": 0.02},
        {"job_id": "fast", "updates": 1, "estimated_seconds": 0.03},
        {"job_id": "next", "updates": 1, "estimated_seconds": 0.04},
    ]
    starts = {}

    def worker(job, lane, output, deadline):
        starts[job["job_id"]] = (lane, time.monotonic())
        time.sleep({"slow": 0.12, "fast": 0.01, "next": 0.001}[job["job_id"]])
        return {"status": "COMPLETE", "job_id": job["job_id"]}

    result = run_dynamic_session(
        jobs=jobs,
        output=tmp_path,
        worker=worker,
        lanes=("cuda:0", "cuda:1"),
        session_minutes=1,
        reserve_minutes=0.1,
        executor_factory=ThreadPoolExecutor,
    )
    assert result["status"] == "COMPLETE"
    assert starts["next"][0] == starts["fast"][0]
    assert starts["next"][1] < starts["slow"][1] + 0.08
    queue = json.loads((tmp_path / "PENDING_QUEUE.json").read_text())
    assert queue["status"]["slow"] == "COMPLETE"


def test_budget_deferral_keeps_job_pending_and_confirmation_sealed(tmp_path):
    result = run_dynamic_session(
        jobs=[{"job_id": "too-long", "estimated_seconds": 600}],
        output=tmp_path,
        worker=lambda *_: pytest.fail("oversized job must not launch"),
        lanes=("cuda:0", "cuda:1"),
        session_minutes=1,
        reserve_minutes=0.5,
        executor_factory=ThreadPoolExecutor,
    )
    assert result["pending"] == ["too-long"]
    assert result["deferred"] == ["too-long"]
    with pytest.raises(RuntimeError, match="remains sealed"):
        verify_completed_cohort_before_confirmation(["too-long"], [])


def test_failed_lane_preserves_peer_and_emits_receipt(tmp_path):
    jobs = [{"job_id": "bad"}, {"job_id": "good"}]

    def worker(job, lane, output, deadline):
        if job["job_id"] == "bad":
            raise RuntimeError("injected lane failure")
        return {"status": "COMPLETE"}

    result = run_dynamic_session(
        jobs=jobs, output=tmp_path, worker=worker, lanes=("cuda:0", "cuda:1"),
        session_minutes=1, reserve_minutes=0.1, executor_factory=ThreadPoolExecutor,
    )
    assert result["completed"] == ["good"]
    assert result["errors"]["bad"].startswith("RuntimeError")


def test_zip_is_hash_pinned_bounded_and_volume_manifest_verified(tmp_path):
    volume = _volume(tmp_path / "volume")
    archive = tmp_path / "legacy.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for p in volume.rglob("*"):
            if p.is_file():
                z.write(p, p.relative_to(tmp_path).as_posix())
    pin = file_sha(archive)
    assert verify_legacy_archive(archive, pin)["status"] == "VERIFIED_ARCHIVE_INTEGRITY"
    recovered = discover_and_extract_volumes(
        [archive], tmp_path / "staged", expected_archive_sha256={str(archive.resolve()): pin},
        expected_sources=("old-source",),
    )
    assert len(recovered) == 1
    assert (recovered[0] / "X7_VOLUME.json").is_file()
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        verify_legacy_archive(archive, "0" * 64)


def test_zip_path_traversal_is_rejected(tmp_path):
    archive = tmp_path / "traversal.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("../outside.txt", "bad")
    pin = file_sha(archive)
    with pytest.raises(ValueError, match="Unsafe"):
        discover_and_extract_volumes(
            [archive], tmp_path / "stage", expected_archive_sha256={str(archive.resolve()): pin}
        )


def test_gpu_lane_qualification_and_notebook_gate():
    good = [
        {"uuid": "GPU-a", "name": "Tesla T4", "free_bytes": 12 * 1024**3},
        {"uuid": "GPU-b", "name": "Tesla T4", "free_bytes": 12 * 1024**3},
    ]
    assert qualify_gpu_lanes(devices=good)["status"] == "PASS"
    assert qualify_gpu_lanes(devices=good[:1])["status"] == "BLOCKED_GPU_QUALIFICATION"
    assert qualify_gpu_lanes(devices=[good[0], good[0]])["status"] == "BLOCKED_GPU_QUALIFICATION"
    notebook = build_notebook("a" * 40, owner_authorized=False)
    validate_notebook(notebook)
    launch_cell = "".join(notebook["cells"][1]["source"])
    preflight_cell = "".join(notebook["cells"][2]["source"])
    assert "SESSION_MINUTES = 300" in launch_cell
    assert "RESUME_INPUT" in launch_cell
    assert "tests/test_x7b_campaign.py" in preflight_cell
    assert preflight_cell.count("'doctor'") == 1


def test_legacy_sources_fetches_archived_commit_in_shallow_clone(monkeypatch):
    from experiments.x7b import launch as x7b_launch

    calls = []

    class _Res:
        def __init__(self, rc):
            self.returncode = rc

    def _fake_run(cmd, **kwargs):
        calls.append(cmd)
        if cmd[:2] == ["git", "cat-file"]:
            return _Res(1)
        return _Res(0)

    monkeypatch.setattr(x7b_launch.subprocess, "run", _fake_run)
    x7b_launch.legacy_sources()
    assert any(c[:4] == ["git", "fetch", "--depth", "1"] for c in calls)
    assert any(c[:3] == ["git", "diff", "--quiet"] for c in calls)
    assert "torch.cuda.set_device(dev)" in Path("experiments/x7b/admission.py").read_text(encoding="utf8")
