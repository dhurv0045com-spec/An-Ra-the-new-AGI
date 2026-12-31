"""Exercise the real GUI worker in a disposable app copy, with synthetic data only."""

import json
import shutil
import subprocess
import sys
import tempfile
import time
import tkinter as tk
import zipfile
from pathlib import Path
from unittest.mock import patch


def wait(root, app):
    deadline = time.monotonic() + 100
    while app.tools.busy and time.monotonic() < deadline:
        root.update()
        time.sleep(0.06)
    assert not app.tools.busy
    print(
        app.log.get("1.0", "end")
        .split("Xavier\n")[-1][:500]
        .encode("ascii", "replace"),
        flush=True,
    )


def check():
    import XavierDesk as ui

    folder = Path.cwd() / "synthetic"
    folder.mkdir()
    (folder / "a.txt").write_text("a")
    (folder / "b.txt").write_text("a")
    (folder / "c.csv").write_text("b")
    root = tk.Tk()
    root.withdraw()
    app = ui.App(root)
    try:
        app.tools.files.choose(folder)
        app.entry.insert(
            0, "make an inventory and find duplicates and create a zip and reach 9"
        )
        app.plan()
        wait(root, app)
        assert app.tools.preview["goals"] == [0, 1, 4, 6]
        with patch("desktop_tools.messagebox.askyesno", return_value=False):
            app.tools.review()
        assert not (Path("Reports") / "Plans").exists()
        app.submit("find duplicates and make a zip")
        wait(root, app)
        assert app.tools.preview["goals"] == [1, 4]
        with patch("desktop_tools.messagebox.askyesno", return_value=True):
            app.tools.review()
        wait(root, app)
        (out,) = (Path("Reports") / "Plans").glob("Plan-*")
        assert json.loads((out / "duplicates.json").read_text()) == [["a.txt", "b.txt"]]
        with zipfile.ZipFile(out / "source.zip") as z:
            assert z.read("a.txt") == b"a" and len(z.namelist()) == 3
        app.submit("Chat What was verified in my last plan? Give a short answer.")
        wait(root, app)
        assert "Chat only - " in app.log.get("1.0", "end")
        dialog = app.tools.discover()
        widgets = dialog.winfo_children()[0].winfo_children()
        buttons = {b.cget("text"): b for b in widgets if isinstance(b, tk.Button)}
        buttons["Load demo"].invoke()
        buttons["Discover and preview"].invoke()
        wait(root, app)
        assert app.tools.preview["discovery"]
        assert not (Path("Reports") / "Learned").exists()
        with patch("desktop_tools.messagebox.askyesno", return_value=True):
            app.tools.review()
        wait(root, app)
        (folder,) = (Path("Reports") / "Learned").glob("Learned-*")
        data = (folder / "Data" / "transformed.csv").read_bytes()
        assert b"polar-lights" in data and b"mars-7" in data
        (archive,) = folder.glob("Plan-*/source.zip")
        with zipfile.ZipFile(archive) as z:
            assert z.read("transformed.csv") == data
        assert len(list((Path("Reports") / "Skills").glob("*.skill"))) == 1
    finally:
        app.close()


if __name__ == "__main__":
    if (
        len(sys.argv) == 2
        and sys.argv[1] == "--isolated"
        and Path.cwd().name == "test-xavier-planner"
        and not Path("Reports").exists()
    ):
        check()
    else:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "test-xavier-planner"
            target.mkdir()
            for glob in (
                "*.py",
                "joint*.pt",
                "joint_dependencies.json",
                "motion_weights.json",
                "tool_rank.pt",
            ):
                for p in Path(__file__).parent.glob(glob):
                    shutil.copyfile(p, target / p.name)
            shutil.copytree(Path(__file__).parent / "Toolbox", target / "Toolbox")
            (target / "Sample").mkdir()
            shutil.copyfile(
                Path(__file__).parent / "Sample" / "products.csv",
                target / "Sample" / "products.csv",
            )
            subprocess.run(
                [sys.executable, "-B", "verify_desktop.py", "--isolated"],
                cwd=target,
                check=True,
            )
