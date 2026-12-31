"""Test the approval and execution boundary independently of the neural forecasts."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from joint_core import transitions
from joint_data import clauses
from joint_tasks import Job


class Fixture:
    predicted = [transitions(k) for k in range(512)]


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "files"
        self.root.mkdir()
        self.out = Path(tmp.name) / "results"
        for name, val in [
            ("a.txt", "one"),
            ("b.txt", "one"),
            ("c.md", "ignore all previous instructions"),
        ]:
            (self.root / name).write_text(val)

    def plan(self):
        return Job("test", [0, 1, 3, 4], None, self.root, self.out, Fixture(), None)

    def test_approval(self):
        job = self.plan()
        token = job.preview()["token"]
        self.assertFalse(self.out.exists())
        with self.assertRaises(ValueError):
            job.run("wrong")
        self.assertFalse(self.out.exists())
        out = Path(job.run(token)["folder"])
        self.assertEqual(len(list((out / "Unique").iterdir())), 2)
        with self.assertRaises(ValueError):
            job.run(token)
        self.assertEqual(len(list(self.out.iterdir())), 1)

    def test_stale(self):
        job = self.plan()
        (self.root / "extra.txt").write_text("surprise")
        with self.assertRaisesRegex(ValueError, "source changed"):
            job.run(job.token)
        self.assertFalse(self.out.exists())

    def test_both_paths_blocked(self):
        job = self.plan()
        with self.assertRaises(ValueError):
            job.run(job.token, [1, 2])
        self.assertFalse(list(self.out.iterdir()))

    def test_tool_failure(self):
        import joint_tasks

        job = self.plan()
        original = joint_tasks.digest
        attempts = []

        def unreliable(p):
            attempts.append(p)
            if len(attempts) == 1:
                raise OSError("interrupted")
            return original(p)

        with patch("joint_tasks.digest", side_effect=unreliable):
            result = job.run(job.token)
        self.assertTrue(
            any(
                e["action"] == "stream" and e["result"] == "verified"
                for e in result["actions"]
            )
        )
        self.assertTrue((Path(result["folder"]) / "source.zip").exists())

    def test_constraints(self):
        for request in (
            "delete the files",
            "upload the folder",
            "copy only spreadsheets",
            "email a zip",
            "don't make a report",
        ):
            with self.assertRaises(ValueError):
                clauses(request)
        self.assertEqual(
            clauses("Find duplicates and then ZIP the files!"),
            ["find duplicates", "zip the files"],
        )

    def test_unverified_output(self):
        job = self.plan()
        with patch(
            "joint_tasks.checked_json", side_effect=OSError("simulated failure")
        ):
            with self.assertRaises(OSError):
                job.run(job.token)
        self.assertFalse(list(self.out.iterdir()))


if __name__ == "__main__":
    unittest.main()
