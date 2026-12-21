import time

from experiments.v95 import campaign, notebook


def test_notebook_pin_and_disabled():
    nb = notebook.build("a" * 40, "discovery")
    text = "".join("".join(c["source"]) for c in nb["cells"])
    assert (
        "a" * 40 in text and "OWNER_AUTHORIZED = False" in text and "--volume" in text
    )


def test_failed_preflight_exports_partial(tmp_path, monkeypatch):
    monkeypatch.setattr(
        campaign,
        "preflight",
        lambda: (_ for _ in ()).throw(RuntimeError("test failure")),
    )
    out = campaign.run(
        "a" * 40,
        "discovery",
        tmp_path / "run",
        tmp_path / "out",
        tmp_path / "input",
        time.time() + 60,
        tiny=True,
    )
    assert out["status"] == "PARTIAL" and out["failures"] and out["delivery_verified"]
    assert (tmp_path / "out" / "ELENDRIL_V95_DISCOVERY_FULL.zip").exists()


def test_registered_scale_gate(tmp_path, monkeypatch):
    import json
    from zipfile import ZipFile

    jobs = {}
    for seed in range(5):
        for arm in ("demo_center", "demo_pair", "raw_content", "raw_relative"):
            key = f"{arm}-{seed}"
            jobs[key] = {"arm": arm, "seed": seed}
    monkeypatch.setattr(campaign, "registry", lambda volume, tiny=False: jobs)
    monkeypatch.setattr(
        campaign,
        "verify_session_archive",
        lambda *a, **k: {"verified": True, "campaign_status": "COMPLETE"},
    )
    monkeypatch.setattr("experiments.v95.evaluation.replay", lambda j, result: None)
    source = "a" * 40
    path = tmp_path / "ELENDRIL_V95_REPLICATION_ANALYSIS.zip"

    def make_archive(good):
        index = {
            "source": source,
            "volume": "replication",
            "registry": jobs,
            "status": "COMPLETE",
            "pending": [],
            "failures": [],
            "completed": sorted(jobs),
        }
        with ZipFile(path, "w") as z:
            z.writestr("INDEX.json", json.dumps(index))
            for key, job in jobs.items():
                exact = (
                    8 if good and job["arm"] in ("demo_center", "raw_content") else 5
                )
                receipt = {
                    "spec": {"job": job, "source": source},
                    "cold_verified": True,
                    "result": {"panels": {"test_8": {"exact": exact, "n": 10}}},
                }
                z.writestr("receipts/" + key + ".json", json.dumps(receipt))

    make_archive(True)
    assert campaign.prerequisite(tmp_path, source, "scale") == str(path)
    make_archive(False)
    import pytest

    with pytest.raises(ValueError, match="Scale gate failed"):
        campaign.prerequisite(tmp_path, source, "scale")


def test_all_launchers_and_registry():
    import json
    from pathlib import Path

    from experiments.v95.plan import VOLUMES, registry

    records = json.loads(Path("research/v95/registry.json").read_bytes())
    assert records == {v: registry(v) for v in VOLUMES}
    assert sum(map(len, records.values())) == 264
    for volume in VOLUMES:
        cells = notebook.build("b" * 40, volume)["cells"]
        text = "".join(s for c in cells for s in c["source"])
        assert "PILOT_ONLY = True" in text and "OWNER_AUTHORIZED = False" in text
        assert volume in text and "delivery_verified" in text and "V95_PILOT" in text
