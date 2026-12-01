import tempfile
from pathlib import Path
from full_campaign import decide, fresh_ids, complete
from register import build, jid, FRESH


def test_three_seed_development_gate_and_whole_confirm_cohort():
    jobs=build()["jobs"]
    def evidence(arm,k):
        return (jid("G",arm,"S3",k),{"complete_registered_job":True,"status":"COMPLETE","primary_score":.85 if arm=="qios" else .64,"retrieval_score":.92})
    receipts=dict(evidence(a,7) for a in ("rope","gru","qios"))
    required,nominated=decide(jobs,receipts)
    assert not nominated
    assert jid("G","qios","S3",19) in required
    assert jid("G","rope","S3",41) in required
    assert all(int(i.split("-")[-2]) not in FRESH for i in required)
    receipts.update(dict(evidence(a,k) for a in ("rope","gru","qios") for k in (19,41)))
    _,nominated=decide(jobs,receipts)
    ids=fresh_ids([nominated[0][-1]],jobs)
    assert len(ids)==18 and all(jid("G","qios","S3",k) in ids for k in FRESH)
    assert not complete({"stage":"acquisition pilot","complete_registered_job":False})


def test_derived_point7_keeps_comparison_code_out_of_single_arm(tmp_path,monkeypatch):
    import historical,subprocess
    def check(cmd,**kwargs):
        source=Path(cmd[1]).read_text()
        assert "JSON.stringify({summary})); return;" in source
        assert "const placement" in source and "length:8" in source
        (Path(kwargs["cwd"])/"derived.json").write_text('{"summary":{}}')
        return subprocess.CompletedProcess(cmd,0,"","")
    monkeypatch.setattr(historical.subprocess,"run",check)
    assert historical.point7("both",tmp_path)["arm"]=="both"


