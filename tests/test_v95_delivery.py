import hashlib
import json

import pytest

from experiments.v95.delivery import export, restore


def test_export_restore_and_reject_wrong_source(tmp_path):
    root, dest = tmp_path / "run", tmp_path / "out"
    (root / "receipts").mkdir(parents=True)
    (root / "weights").mkdir()
    weight = b"weights"
    (root / "weights" / "one.pt").write_bytes(weight)
    source = "a" * 40
    registry = {"one": {"seed": 1}}
    receipt = {
        "spec": {"job": registry["one"], "source": source},
        "weights": hashlib.sha256(weight).hexdigest(),
        "stage0": {},
        "stage1": {},
        "result": {},
        "cold_verified": True,
    }
    (root / "receipts" / "one.json").write_text(json.dumps(receipt))
    for name in (
        "stage2.json",
        "GAUNTLET_GPU_SCORECARD.md",
        "GAUNTLET_GPU_SCORECARD.json",
    ):
        (root / name).write_text("{}")
    result = export(root, dest, source, "smoke", registry)
    assert result["status"] == "COMPLETE" and result["scientific_status"] == "PENDING"
    path = dest / "ELENDRIL_V95_SMOKE_FULL.zip"
    with pytest.raises(ValueError):
        restore(path, tmp_path / "bad", "b" * 40, "smoke", registry)
    restore(path, tmp_path / "restored", source, "smoke", registry)
    assert (tmp_path / "restored" / "weights" / "one.pt").read_bytes() == weight


def test_partial_and_corrupt_weight(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    reg = {"one": {"seed": 1}}
    result = export(root, tmp_path / "out", "a" * 40, "x", reg)
    assert result["status"] == "PARTIAL" and result["pending"] == ["one"]


def test_chunked_active_restores_only_latest(tmp_path, monkeypatch):
    from zipfile import ZipFile

    from experiments.v95 import delivery

    monkeypatch.setattr(delivery, "PART_BYTES", 8)

    def slot(folder, spec):
        path = folder / "slot1"
        if not (path / "CHECKPOINT_TYPE_MANIFEST.json").exists():
            return None
        doc = json.loads((path / "CHECKPOINT_TYPE_MANIFEST.json").read_text())
        assert (
            hashlib.sha256((path / "state.pt").read_bytes()).hexdigest()
            == doc["model_sha256"]
        )
        return path

    monkeypatch.setattr(delivery, "verified_slot", slot)
    root = tmp_path / "run"
    for name in ("slot0", "slot1"):
        folder = root / "jobs" / "one" / name
        folder.mkdir(parents=True)
        data = b"0123456789abcdef0123"
        (folder / "state.pt").write_bytes(data)
        (folder / "CHECKPOINT_TYPE_MANIFEST.json").write_text(
            json.dumps({"model_sha256": hashlib.sha256(data).hexdigest()})
        )
    (root / "profiles").mkdir()
    (root / "profiles" / "timing.json").write_text("{}")
    dest = tmp_path / "out"
    registry = {"one": {"seed": 1}}
    delivery.export(root, dest, "a" * 40, "x", registry)
    path = dest / "ELENDRIL_V95_X_FULL.zip"
    with ZipFile(path) as z:
        assert "jobs/one/slot0/state.pt" not in z.namelist()
        assert "jobs/one/slot1/state.pt" not in z.namelist()
        assert "chunks/one/part00000.pt" in z.namelist()
    with ZipFile(dest / "ELENDRIL_V95_X_ANALYSIS.zip") as z:
        assert "profiles/timing.json" in z.namelist()
    with ZipFile(dest / "ELENDRIL_V95_X_SUMMARY.zip") as z:
        assert "profiles/timing.json" not in z.namelist()
    target = tmp_path / "restored"
    delivery.restore(path, target, "a" * 40, "x", registry)
    assert (target / "jobs/one/slot1/state.pt").read_bytes() == data
    assert not (target / "chunks").exists()
    assert not (target / "BUNDLE_MANIFEST.json").exists()
