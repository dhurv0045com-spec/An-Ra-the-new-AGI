import json

from anra_v5.palantiri.__main__ import main
from anra_v5.planthir.design_guide import design_guide
from anra_v5.planthir.studio import Palantiri


def test_focus_is_selective_and_read_only(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["design"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert set(doc["selected"]) == {"core"}
    assert set(doc["available"]) == {
        "core",
        "decisions",
        "mechanism",
        "training",
        "transfer",
        "measurement",
        "confirmation",
        "delivery",
    }
    assert main(["design", "--focus", "training", "decisions", "training"]) == 0
    view = json.loads(capsys.readouterr().out)
    assert set(view["selected"]) == {"core", "training", "decisions"}
    assert view["sha256"] == doc["sha256"]
    assert not list(tmp_path.iterdir())


def test_scaffold_and_preflight(tmp_path, capsys):
    expected = design_guide(["mechanism"])
    assert (
        main(
            [
                "scaffold",
                "--name",
                "test_design",
                "--out-dir",
                str(tmp_path),
                "--focus",
                "typo",
            ]
        )
        == 2
    )
    assert "Unknown design focus" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())
    doc = Palantiri.scaffold("test_design", tmp_path, focus=["mechanism"])
    assert doc["experiment_design"] == expected
    assert (
        "design --focus core mechanism"
        in (tmp_path / "test_design/module.py").read_text()
    )
    path = tmp_path / "receipt.json"
    assert (
        main(
            [
                "preflight",
                "--focus",
                "mechanism",
                "--output",
                str(path),
                "--seconds-per-update",
                "0.01",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert (
        report["experiment_design"]
        == expected
        == json.loads(path.read_bytes())["experiment_design"]
    )
    assert expected["status"] == "GUIDANCE_ONLY"
