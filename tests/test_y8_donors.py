"""Custody tests for Y8's pinned Y7 donor loader."""
import hashlib
import json
import zipfile

import pytest
import torch

from experiments.avendi_y8 import donors


def _archive(tmp_path, monkeypatch, *, bad_manifest=False):
    path = tmp_path / "AVENDI_Y5_FULL.zip"
    lineage = "fixture-s7"
    weights = {"weight": torch.tensor([1.0, 2.0])}
    import io
    stream = io.BytesIO()
    torch.save(weights, stream)
    model = stream.getvalue()
    model_sha = hashlib.sha256(model).hexdigest()
    manifest = {
        "state": {"lineage_id": lineage, "global_update": 4,
                  "identities": {"source_commit": "abc123", "model_spec_sha256": "spec"}},
        "components": [{"name": "model.bin", "byte_size": len(model), "sha256": model_sha}],
    }
    manifest_raw = json.dumps(manifest, sort_keys=True).encode()
    digest = hashlib.sha256(manifest_raw).hexdigest()
    if bad_manifest:
        digest = "0" * 64
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"weights/{lineage}/LATEST", digest)
        object_digest = "0" * 64 if bad_manifest else hashlib.sha256(manifest_raw).hexdigest()
        zf.writestr(f"weights/{lineage}/objects/{object_digest}/manifest.json", manifest_raw)
        zf.writestr(f"weights/{lineage}/objects/{object_digest}/model.bin", model)
    monkeypatch.setitem(donors.ARCHIVE_PINS, path.name, donors.sha256_file(path))
    return path, lineage


def test_named_checkpoint_requires_pin_and_checks_manifest_payload(tmp_path, monkeypatch):
    path, lineage = _archive(tmp_path, monkeypatch)
    weights, provenance = donors.load_named_weights(path, lineage, expected_updates=4, expected_source="abc123")
    assert torch.equal(weights["weight"], torch.tensor([1.0, 2.0]))
    assert provenance["checkpoint_sha256"]
    assert provenance["model_spec_sha256"] == "spec"


def test_named_checkpoint_rejects_update_and_source_mismatch(tmp_path, monkeypatch):
    path, lineage = _archive(tmp_path, monkeypatch)
    with pytest.raises(donors.DonorError, match="updates"):
        donors.load_named_weights(path, lineage, expected_updates=5)
    with pytest.raises(donors.DonorError, match="source commit"):
        donors.load_named_weights(path, lineage, expected_source="different")


def test_named_checkpoint_rejects_bad_pointer_or_manifest_digest(tmp_path, monkeypatch):
    path, lineage = _archive(tmp_path, monkeypatch, bad_manifest=True)
    with pytest.raises(donors.DonorError, match="manifest digest"):
        donors.load_named_weights(path, lineage)


def test_confirmation_cannot_be_requested_through_replay():
    with pytest.raises(donors.DonorError, match="development-only"):
        donors.evaluate_seed("not-opened.zip", 7, split="confirm")


def test_confirm_requires_complete_unlocked_cohort_before_opening_archive(tmp_path):
    lock = tmp_path / "CONFIRM_LOCK.json"
    lock.write_text(json.dumps({"schema": "anra-planthir-confirm-lock-v1", "status": "SEALED",
                                "required_job_ids": ["foundation-7", "foundation-19", "foundation-41"],
                                "source_commit": "commit", "protocol_sha256": "a" * 64,
                                "lock_sha256": "b" * 64}), encoding="utf-8")
    with pytest.raises(donors.DonorError, match="not fully unlocked"):
        donors.confirm(7, "archive-that-must-not-be-opened.zip", "cpu", lock)


def test_palantiri_unlock_receipt_authorizes_entire_three_seed_cohort(tmp_path):
    from anra_v5.palantiri import ConfirmLock

    path = tmp_path / "CONFIRM_LOCK.json"
    ids = ["foundation-7", "foundation-19", "foundation-41"]
    lock = ConfirmLock(path)
    lock.seal(ids, protocol_sha256="a" * 64, source_commit="source")
    assert not lock.inspect(ids[:-1])["unlocked"]
    unlocked = lock.unlock_if_ready(ids)
    assert unlocked["unlocked"]
    assert donors._check_unlocked_cohort(path)["required_job_ids"] == ids


def test_inventory_distinguishes_archive_availability(tmp_path):
    y4 = tmp_path / "AVENDI_Y4_FULL.zip"
    y4.touch()
    result = donors.inventory([tmp_path])
    assert result["AVENDI_Y4_FULL.zip"]["available"]
    assert not result["AVENDI_Y6_FULL.zip"]["available"]
