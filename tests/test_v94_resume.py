import ast
import csv
import json
import threading
from pathlib import Path

import pytest

from tools import v94_resume as resume


def test_resume_notebook():
    path = Path("notebooks/ELENDRIL_V94_BILLION_RESUME_T4X2.ipynb")
    cells = json.loads(path.read_bytes())["cells"]
    code = ["".join(c["source"]) for c in cells]
    for i, src in enumerate(code[1:], 1):
        compile(src, str(i), "exec")
    assert "OWNER_AUTHORIZED = True" in code[1] and resume.PIN in code[1]
    assert (
        ast.literal_eval(ast.parse(code[3]).body[0].value).strip()
        == Path(resume.__file__).read_text().strip()
    )
    assert "receipt" in code[4] and "zip_sha256" in code[4]


def test_resume_discovery(tmp_path):
    (tmp_path / "ELENDRIL_V94_BILLION_ANALYSIS.zip").touch()
    with pytest.raises(ValueError):
        resume.discover(tmp_path)
    a = tmp_path / "dataset"
    a.mkdir()
    p = a / "ELENDRIL_V94_BILLION_FULL (1).zip"
    p.touch()
    assert resume.discover(tmp_path) == p
    (a / resume.FULL).touch()
    with pytest.raises(ValueError):
        resume.discover(tmp_path)


def test_cursors():
    a, b = resume.FLOOR
    ix = {
        "source": resume.PIN,
        "volume": "billion",
        "registry": resume.FLOOR,
        "completed": [],
        "pending": [a, b],
        "active": {a: "slot0", b: "slot1"},
    }

    def read(name):
        return json.dumps({"global_update": resume.FLOOR[name.split("/")[1]]})

    assert resume.progress(ix, read) == resume.FLOOR
    del ix["active"][a]
    with pytest.raises(ValueError):
        resume.progress(ix, read)
    ix.update(completed=[a], pending=[b])
    assert resume.progress(ix, read) == {a: resume.GOAL, b: resume.FLOOR[b]}
    with pytest.raises(ValueError):
        resume.progress(ix, lambda _: '{"global_update":0}')


def test_gpu_log(tmp_path, monkeypatch):
    event = threading.Event()

    def sample(*args, **kwargs):
        event.set()
        return "0, 92, 5000, 15360\n1, 76, 4200, 15360\n"

    monkeypatch.setattr(resume.subprocess, "check_output", sample)
    resume.monitor(event, tmp_path)
    with (tmp_path / "GPU_USAGE.csv").open() as f:
        assert [r["utilization_percent"] for r in csv.DictReader(f)] == ["92", "76"]


@pytest.mark.parametrize("minutes", ["300", "720", "600", None])
def test_fixed_budget(monkeypatch, minutes):
    import os
    import sys
    from types import SimpleNamespace

    if minutes is None:
        monkeypatch.delenv("PLANTHIR_SESSION_MINUTES", raising=False)
    else:
        monkeypatch.setenv("PLANTHIR_SESSION_MINUTES", minutes)
    monkeypatch.setattr(sys, "argv", [])

    def enter():
        assert os.environ["PLANTHIR_SESSION_MINUTES"] == "600"
        assert sys.argv == ["campaign", "--source", resume.PIN, "--launch"]

    monkeypatch.setenv("V94_STARTED", "1000")
    monkeypatch.setenv("V94_SESSION_MINUTES", "450")
    calls = []

    def dispatch(*args):
        calls.append(args[-1])

    campaign = SimpleNamespace(run=dispatch)

    def run_main():
        enter()
        campaign.run(None, None, None, None, 1000 + 575 * 60)

    campaign.main = run_main
    resume.launch(campaign)
    assert calls == [1000 + 425 * 60]
    assert campaign.run is dispatch


@pytest.mark.parametrize("minutes", ["0", "29", "601", "nan"])
def test_bad_budget(monkeypatch, minutes):
    monkeypatch.setenv("V94_SESSION_MINUTES", minutes)
    with pytest.raises(ValueError):
        resume.session_minutes()


def test_session_two_floor():
    assert list(resume.FLOOR.values()) == [75209, 49040]
