import json

import pytest

from followup import freeze
from register import FRESH, build, jid


def report(scaling=True, retention=True):
    def decision(value):
        if value is None:
            return {"status": "INSUFFICIENT_EVIDENCE"}
        return {"status": "PROMOTION_MET" if value else "PROMOTION_NOT_MET", "eligible": value}
    return {"scaling": decision(scaling),
            "retention_vs": {arm: decision(retention) for arm in ("finetune", "fixed-null")}}


def test_followup_freezes_matched_seeds_controls_and_parents(tmp_path):
    jobs = build()["jobs"]
    assert freeze(tmp_path, jobs, report(retention=None)) is None
    assert not (tmp_path / "cohort.json").exists()
    lock = freeze(tmp_path, jobs, report())
    assert set(lock["required"]) == {
        jid(group,arm,"S3",seed) for seed in FRESH for group,arm in (
            ("S","rope"),("S","qios"),("R","dsr"),("R","finetune"),
            ("R","fixed-null"),("G","qios"))
    }
    assert freeze(tmp_path, jobs, report()) == lock
    with pytest.raises(ValueError, match="differs"):
        freeze(tmp_path, jobs, report(scaling=False))


def test_failed_retention_parent_allows_native_only_decision(tmp_path):
    folder = tmp_path / jid("R","dsr","S3",19)
    folder.mkdir()
    (folder/"receipt.json").write_text(json.dumps({"status":"GATED_PARENT_COMPETENCE"}))
    lock = freeze(tmp_path, build()["jobs"], report(retention=None))
    assert lock["winners"] == [jid("S","qios","S3",7)]
    assert len(lock["required"]) == 2*len(FRESH)


def test_full_profile_fails_fast_without_gpu(tmp_path, monkeypatch):
    import sys
    import torch
    import followup
    import mechanism_followup

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sys, "argv", ["followup.py", "--out", str(tmp_path), "--profile", "full"])
    monkeypatch.setattr(mechanism_followup, "run", lambda *a, **kw: pytest.fail("mechanism_followup.run should not execute without GPU"))
    with pytest.raises(RuntimeError, match="No GPU detected"):
        followup.main()
