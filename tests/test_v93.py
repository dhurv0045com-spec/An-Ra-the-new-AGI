from dataclasses import replace

import pytest
import torch

from experiments.v93 import campaign, delivery, notebook, worker
from experiments.v93.plan import JOBS, SEEDS

CPU = torch.device("cpu")
SHA = "a" * 40


def test_plan_and_preflight(monkeypatch):
    assert campaign.qualify()["updates"] == 158208
    assert sum(j.updates for j in JOBS) == 158208
    assert len({j.id for j in JOBS}) == 87
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError):
        campaign.hardware()
    cells = notebook.build(SHA)["cells"]
    code = "".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    assert SHA in code and "OWNER_AUTHORIZED = False" in code
    assert "experiments.v93.campaign" in code and "V91" not in code
    with pytest.raises(ValueError):
        notebook.build("main")


@pytest.mark.parametrize(
    "job",
    [j for j in JOBS if j.seed == SEEDS[0] and j.scale != "S50"],
    ids=lambda j: j.id,
)
def test_parity(job):
    job = replace(job, scale="tiny")
    assert worker.canary(job, CPU) > 0


def test_archive_resume_and_replay(tmp_path, monkeypatch):
    root, dest, new = (tmp_path / k for k in ("work", "exports", "new"))
    jobs = tuple(
        replace(
            next(j for j in JOBS if j.track == track),
            updates=0 if track == "calibration" else 4,
            scale="tiny",
        )
        for track in ("calibration", "transfer", "mix")
    )
    worker.fit(jobs[0], root, SHA, CPU)
    worker.fit(jobs[1], root, SHA, CPU, stop=2)
    state = root / "jobs" / jobs[1].id / "slot0" / "state.pt"
    monkeypatch.setattr(delivery, "PART_BYTES", state.stat().st_size // 3)
    partial = delivery.export(root, dest, SHA, jobs=jobs)
    assert partial["status"] == "PARTIAL" and len(partial["active"]) == 1
    with pytest.raises(ValueError):
        delivery.restore(dest / delivery.FULL, new, "b" * 40, jobs)
    delivery.restore(dest / delivery.FULL, new, SHA, jobs)
    assert state.read_bytes() == (new / state.relative_to(root)).read_bytes()
    for job in jobs[1:]:
        worker.fit(job, new, SHA, CPU)
    final = delivery.export(new, dest, SHA, jobs=jobs)
    assert final["status"] == "COMPLETE"
    assert delivery.verify(dest / delivery.FULL, SHA, jobs)["pending"] == []
    p = new / "weights" / (jobs[1].id + ".pt")
    p.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        delivery.inspect(new, SHA, jobs)


def test_fallback_generation(tmp_path):
    j = replace(JOBS[12], updates=4, scale="tiny")
    for stop in (1, 2):
        worker.fit(j, tmp_path, SHA, CPU, stop=stop)
    folder = tmp_path / "jobs" / j.id
    (folder / "slot1/state.pt").write_bytes(b"bad")
    assert delivery.inspect(tmp_path, SHA, [j])[1][j.id].name == "slot0"
    (folder / "slot0/state.pt").write_bytes(b"bad")
    with pytest.raises(ValueError):
        worker.fit(j, tmp_path, SHA, CPU)


def test_dispatch_all_registered(tmp_path, monkeypatch):
    import time

    seen = {}

    def audit(self, specs):
        for spec in specs:
            assert spec.command[2] == "experiments.v93.worker"
            assert spec.env["CUDA_VISIBLE_DEVICES"] == spec.device[-1]
            for jid in spec.command[6:]:
                assert jid not in seen
                seen[jid] = spec.device
        return {"workers": [{"status": "SUCCEEDED"} for _ in specs]}

    monkeypatch.setattr(campaign.IndependentWorkerScheduler, "run", audit)
    for t, s in {(j.track, j.scale) for j in JOBS}:
        jobs = [j for j in JOBS if (j.track, j.scale) == (t, s)]
        assert not campaign.lanes(
            t + s, tmp_path, tmp_path, SHA, ["0", "1"], time.time() + 1200, jobs
        )
    assert set(seen) == {j.id for j in JOBS}
    assert set(seen.values()) == {"cuda:0", "cuda:1"}


def test_reject_untrusted_parent(tmp_path):
    from zipfile import ZipFile

    from experiments.v93 import parents

    path = tmp_path / parents.SLIM
    key = next(iter(parents.HASHES))
    with ZipFile(path, "w") as z:
        z.writestr(f"weights/{key}.pt", b"corrupt")
    with pytest.raises(ValueError, match="hash mismatch"):
        parents.load(key, path)


def test_s50_and_source_roles():
    from experiments.v93.plan import TOP

    assert len([j for j in JOBS if j.scale == "S50"]) == 18
    assert set(TOP) == {"value", "byte_value", "raw"}
    assert all((j.scale == "S20" and j.track != "mix") == bool(j.parents) for j in JOBS)


def test_frozen_only_delivery(tmp_path):
    job = replace(JOBS[0], scale="tiny")
    worker.fit(job, tmp_path / "work", SHA, CPU)
    status = delivery.export(tmp_path / "work", tmp_path / "dest", SHA, jobs=(job,))
    assert status["status"] == "COMPLETE"
    delivery.restore(tmp_path / "dest" / delivery.FULL, tmp_path / "new", SHA, (job,))


def test_expanded_input(tmp_path, monkeypatch):
    from experiments.v93 import parents

    monkeypatch.delenv("V93_PARENTS", raising=False)
    w = tmp_path / "subset" / "weights"
    w.mkdir(parents=True)
    key = "decision-S20-split_value-421"
    (w / (key + ".pt")).write_bytes(b"fake")
    assert parents.locate(tmp_path) == w.parent
    with pytest.raises(ValueError, match="hash mismatch"):
        parents.load(key, w.parent)


def test_scale_contrasts_require_all_pairs():
    from experiments.v93.analysis import report

    rows = {
        f"mix-{scale}-value-{seed}": {"joint": v}
        for seed in SEEDS
        for scale, v in (("S20", 0.25), ("S50", 0.5))
    }
    key = "S50 minus S20 value"
    assert report(rows)["contrasts"][key]["summary"]["joint"]["mean"] == 0.25
    rows.popitem()
    assert report(rows)["contrasts"][key]["summary"] == {}


def test_published_notebook_and_final_cell(tmp_path):
    import json
    import runpy
    from pathlib import Path

    from anra_v5.palantiri import serialize_pinned_notebook

    pin = "2f383cf719a711a720a2ac80d989fa73510070ee"
    path = (
        Path(__file__).resolve().parents[1]
        / "notebooks"
        / "ELENDRIL_V93_KAGGLE_T4X2.ipynb"
    )
    assert path.read_bytes() == serialize_pinned_notebook(notebook.build(pin))
    code = "".join(json.loads(path.read_bytes())["cells"][-1]["source"])
    dest = tmp_path / "dest"
    work = tmp_path / "work"
    work.mkdir()
    status = delivery.export(work, dest, pin)
    assert len(status["pending"]) == 87 and status["status"] == "PARTIAL"
    scope = {
        "Path": Path,
        "OWNER_AUTHORIZED": True,
        "SOURCE_SHA": pin,
        "OUTPUT_ROOT": str(dest),
    }
    cell = tmp_path / "verified_cell.py"
    cell.write_text(code, encoding="utf8")
    runpy.run_path(str(cell), init_globals=scope)
    status["status"] = "COMPLETE"
    receipt = dest / "FINAL_STATUS.json"
    receipt.write_text(json.dumps(status))
    with pytest.raises(RuntimeError, match="Inconsistent"):
        runpy.run_path(str(cell), init_globals=scope)
    status["status"] = "PARTIAL"
    receipt.write_text(json.dumps(status))
    (dest / delivery.FULL).write_bytes(b"truncated")
    with pytest.raises(RuntimeError, match="failed verification"):
        runpy.run_path(str(cell), init_globals=scope)
