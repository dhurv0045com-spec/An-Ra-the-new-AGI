import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest
import torch

from experiments.v9.notebook import build, emit, PARTS
from anra_v5.palantiri import verify_pinned_notebook_bytes

SOURCE = "b"*40


def test_byte_pinning(tmp_path):
    with pytest.raises(ValueError):
        build("Elendril", "A1")
    emit(SOURCE, tmp_path)
    assert len(list(tmp_path.glob("*.ipynb"))) == 4
    for part in PARTS:
        path = tmp_path/f"ELENDRIL_V9{part}_KAGGLE_T4X2.ipynb"
        assert verify_pinned_notebook_bytes(path, build(SOURCE, part))["match"]
        assert not verify_pinned_notebook_bytes(path, build("f"*40, part))["match"]
        if __import__("importlib.util").util.find_spec("nbformat"):
            import nbformat
            nbformat.validate(nbformat.read(path, as_version=4))


def test_single_notebook_release(tmp_path):
    emit(SOURCE, tmp_path, combined=True)
    path, = tmp_path.glob("*.ipynb")
    assert path.name == "ELENDRIL_V9_ALL_KAGGLE_T4X2.ipynb"
    assert verify_pinned_notebook_bytes(path, build(SOURCE, "ALL"))["match"]
    if __import__("importlib.util").util.find_spec("nbformat"):
        import nbformat
        nbformat.validate(nbformat.read(path, as_version=4))


@pytest.mark.parametrize("part", (*PARTS, "ALL"))
def test_cells_dry_launch_wrong_gpu_missing_delivery(tmp_path, monkeypatch, part):
    commands = []
    monkeypatch.setattr(os, "chdir", lambda p: None)
    monkeypatch.setattr(subprocess, "check_call", lambda cmd, **kw: commands.append(cmd))
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: SOURCE)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setenv("V9_STARTED", "0")
    cells = ["".join(c["source"]) for c in build(SOURCE, part)["cells"][1:]]
    ns = {}
    for cell in cells:
        exec(cell, ns)
    assert ns["SESSION_MINUTES"] == (660 if part == "ALL" else 600)
    assert ns["OWNER_AUTHORIZED"] is False
    assert "--launch" not in commands[-1] and commands[-1][-1] == SOURCE
    assert not any("--launch" in c for c in commands)
    exec(cells[0].replace("OWNER_AUTHORIZED = False", "OWNER_AUTHORIZED = True"), ns)
    ns["OUTPUT_ROOT"] = str(tmp_path)
    with pytest.raises(AssertionError):
        exec(cells[1], ns)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    exec(cells[1], ns)
    assert commands[-1] == [*commands[-2], "--launch"]
    assert commands[-1][-5:] == ["--part", part, "--source", SOURCE, "--launch"]
    with pytest.raises(FileNotFoundError):
        exec(cells[2], ns)
    status = dict(source=SOURCE, part=part, delivery_verified=True, tiny=False, status="PARTIAL",
                  zip_sha256={"full":"1","analysis":"2"}, pending=["test"], completed=[],
                  failures=[], study_complete=False)
    if part == "ALL":
        status.update(part="A2", combined=True, pending_confirmation=["test"])
    (tmp_path/"FINAL_STATUS.json").write_text(json.dumps(status))
    for kind in ("FULL", "ANALYSIS"):
        with pytest.raises(FileNotFoundError):
            exec(cells[2], ns)
        (tmp_path/f"ELENDRIL_V9{'' if part == 'ALL' else part}_{kind}.zip").write_bytes(b"fixture")
    exec(cells[2], ns)
    if part == "ALL":
        status.update(status="COMPLETE", completed=list(range(110)))
        (tmp_path/"FINAL_STATUS.json").write_text(json.dumps(status))
        with pytest.raises(RuntimeError):
            exec(cells[2], ns)
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: "c"*40)
    with pytest.raises(AssertionError):
        exec(cells[0], ns)
