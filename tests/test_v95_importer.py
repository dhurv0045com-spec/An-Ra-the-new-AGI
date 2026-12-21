import json
from zipfile import ZipFile

import pytest

from experiments.v95 import importer


def test_verified_archive_replays_and_rejects_wrong_identity(tmp_path, monkeypatch):
    job = {"id": "one", "arm": "a", "seed": 1, "track": "program"}
    jobs = {"one": job}
    source = "a" * 40
    monkeypatch.setattr(importer, "registry", lambda volume, tiny=False: jobs)
    monkeypatch.setattr(
        importer,
        "verify_session_archive",
        lambda *a, **kw: {"verified": True, "campaign_status": "PARTIAL"},
    )
    seen = []
    monkeypatch.setattr(importer, "validate", lambda j, r: seen.append((j, r)))
    index = {
        "source": source,
        "volume": "discovery",
        "registry": jobs,
        "completed": ["one"],
        "pending": [],
        "status": "PARTIAL",
    }
    receipt = {
        "spec": {"source": source, "job": job},
        "cold_verified": True,
        "weights": "b" * 64,
        "stage0": {"counts": {}},
        "stage1": {"counts": {}},
        "result": {"panels": {"test": {"n": 4, "exact": 3}}},
    }
    path = tmp_path / "analysis.zip"
    with ZipFile(path, "w") as z:
        z.writestr("INDEX.json", json.dumps(index))
        z.writestr("receipts/one.json", json.dumps(receipt))
    report = importer.read_archive(path, source, "discovery")
    assert len(seen) == 1 and report["rows"][0]["panels"]["panels/test"]["rate"] == 0.75
    assert report["promotion"] == "NOT_ASSESSED"
    with pytest.raises(ValueError):
        importer.read_archive(path, "c" * 40, "discovery")


def test_paired_seed_uncertainty():
    rows = [
        {"arm": arm, "seed": seed, "panels": {"test": {"n": 10, "rate": rate}}}
        for arm, rate in [("a", 0.8), ("b", 0.5)]
        for seed in [1, 2, 3]
    ]
    c = importer.contrasts(rows)[0]
    assert c["paired_seeds"] == [1, 2, 3] and c["mean_difference"] == pytest.approx(0.3)
    assert c["standard_error"] == pytest.approx(0)
