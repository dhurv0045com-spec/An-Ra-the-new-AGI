import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from motion import Learner, Machine, MapStore, Motion, make, unseen
from workspace import Workspace, intent


class Checks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "Example"
        self.src.mkdir()
        for name, data in {
            "file.txt": "a",
            "same.txt": "a",
            "notes.md": "test",
            "trial.csv": "col\n1",
        }.items():
            (self.src / name).write_text(data)
        self.ws = Workspace(self.root / "Tasks")
        self.ws.choose(self.src)

    def test_unchanged(self):
        initial = {f.name: f.read_bytes() for f in self.src.iterdir()}
        self.ws.plan("copies")
        self.assertFalse(self.ws.output.exists())
        out = self.ws.execute(self.ws.pending)
        self.assertEqual(initial, {f.name: f.read_bytes() for f in self.src.iterdir()})
        self.assertEqual(initial, {f.name: f.read_bytes() for f in out.glob("*/*")})
        self.ws.plan("inventory")
        out2 = self.ws.execute(self.ws.pending)
        self.assertNotEqual(out2, out)
        self.assertEqual(
            len(json.loads((out2 / "inventory.json").read_text())["files"]), 4
        )

    def test_identical(self):
        self.assertIn("1 identical", self.ws.plan("duplicates"))
        self.assertEqual(self.ws.pending["duplicates"], [["file.txt", "same.txt"]])
        out = self.ws.execute(self.ws.pending)
        self.assertTrue((out / "inventory.json").exists())

    def test_stale(self):
        self.ws.plan("copies")
        (self.src / "notes.md").write_text("edited")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.ws.execute(self.ws.pending)
        self.assertFalse(self.ws.output.exists())

    def test_scope(self):
        (self.src / "nested").mkdir()
        (self.src / "nested" / "hidden").write_text("x")
        self.ws.plan("inventory")
        self.assertEqual(self.ws.pending["skipped"], 1)
        self.assertEqual(len(self.ws.pending["files"]), 4)
        self.assertIsNone(intent("delete duplicate files"))
        self.assertIsNone(intent("do not organize my files"))
        self.assertEqual(
            intent("Could you organize these files by type for me?"), "copies"
        )
        self.assertEqual(intent("Which files have the same content?"), "duplicates")

    def test_world_learning(self):
        m = Motion(self.root, Machine(unseen(57), 5))
        self.assertIn("44 transitions", m.ask("Learn this world"))
        m.ask("Random world")
        m.ask("Explore")
        saved = MapStore(self.root).load()
        self.assertIn(unseen(57), saved.values())
        m.ask("revisit")
        self.assertIn("Target reached", m.ask("Could you reach 9?"))
        self.assertEqual(m.machine.position, 9)

    def test_unknown(self):
        m = Motion(self.root, Machine(make("bounce", 2), 5))
        m.ask("explore")
        self.assertIn(255, next(iter(m.agent.maps.values())))
        self.assertIn("could not verify", m.ask("reach 6"))

    def test_detect_change(self):
        m = Learner({})
        m.learn(2, 5, None)
        m.learn(2, 6, 5)
        self.assertEqual(m.revisions, 1)
        self.assertEqual(m.obs, {2: 6})

    def test_memory_limit(self):
        store = MapStore(self.root)
        for i in range(64):
            store.keep(dict(enumerate(unseen(i))))
        before = store.load()
        self.assertIn("full", store.keep(dict(enumerate(unseen(65)))))
        self.assertEqual(before, store.load())

    def test_review(self):
        import tkinter as tk

        import XavierDesk as ui

        root = tk.Tk()
        root.withdraw()
        with patch.object(ui, "BASE", self.root):
            app = ui.App(root)
        self.addCleanup(app.close)
        app.tools.files.choose(self.src)
        app.submit("Could you find duplicate files?")
        with patch("desktop_tools.messagebox.askyesno", return_value=False):
            app.tools.review()
        self.assertFalse(app.tools.files.output.exists())
        app.submit("Organize copies by type")
        with patch("desktop_tools.messagebox.askyesno", return_value=True):
            app.tools.review()
        self.assertEqual(len(list(app.tools.files.output.glob("*/inventory.json"))), 1)
        app.submit("Motion Lab")
        app.submit("Random world")
        app.submit("Learn this world")
        app.submit("Reach 9")
        self.assertEqual(app.tools.motion.machine.position, 9)
        app.submit("Exit motion")
        self.assertIsNone(app.tools.motion)
        self.assertIsNone(app.tools.chat.proc)
        with patch("desktop_tools.messagebox.askyesno", return_value=True):
            app.submit("Remember that my robot is Pip")
            from desktop_tools import Tools

            self.assertIn("Pip", Tools(app).route("What do you remember?"))
            app.submit("Forget note 1")
            self.assertFalse(app.tools.notes())
