"""Run in the local CUDA environment. Use only temporary files and new test modules."""

import tempfile
import unittest
from pathlib import Path

from discovery_job import Discovery
from make_tools import build
from tool_registry import Registry
from tool_search import Skills


class Checks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.plugins = self.root / "plugins"
        build(self.plugins, {"unknown": (32, 45)})
        self.source = self.root / "names.csv"
        self.source.write_text(
            'name,qty\n"red sun",8\n"green sky",4\n"Night Moon",3\n', encoding="utf8"
        )
        self.params = dict(
            file=str(self.source),
            column="name",
            pairs=[["a b", "a-b"], ["XY Z", "XY-Z"]],
        )

    def job(self):
        return Discovery(None, self.params, self.root, self.plugins)

    def test_observe_save_reuse(self):
        before = self.source.read_bytes()
        job = self.job()
        self.assertFalse(job.output.exists())
        self.assertFalse(job.reused)
        self.assertEqual(job.answers, ("red-sun", "green-sky", "Night-Moon"))
        out = Path(job.run(job.token)["folder"])
        self.assertTrue((out / "Data" / "transformed.csv").exists())
        new = self.job()
        self.assertTrue(new.reused)
        self.assertEqual(before, self.source.read_bytes())
        with self.assertRaises(ValueError):
            job.run(job.token)

    def test_changed_tool(self):
        job = self.job()
        build(self.plugins, {"unknown": (32, 95)})
        with self.assertRaises(ValueError):
            job.run(job.token)
        self.assertFalse(job.output.exists())

    def test_new_version(self):
        job = self.job()
        job.run(job.token)
        build(self.plugins, {"unknown": (32, 95)})
        self.assertFalse(list(job.memory.recall(Registry(self.plugins))))
        self.assertEqual(len(job.memory.read()), 1)

    def test_changed_data(self):
        job = self.job()
        self.source.write_text("name,qty\nx,0\n")
        with self.assertRaises(ValueError):
            job.run(job.token)
        self.assertFalse(job.output.exists())

    def test_malformed_and_imports(self):
        import wasmtime

        for n, w in {
            "import": '(module (import "x" "f" (func)))',
            "loop": '(module (memory (export "memory") 1) (func (export "transform") (param i32)(result i32) (loop br 0) i32.const 0))',
            "oversize": '(module (memory (export "memory") 2) (func (export "transform") (param i32)(result i32) i32.const 4))',
        }.items():
            (self.plugins / (n + ".wasm")).write_bytes(wasmtime.wat2wasm(w))
        (self.plugins / "invalid.wasm").write_bytes(b"x")
        reg = Registry(self.plugins, arrow=False)
        self.assertEqual(len(reg.rejected), 4)
        self.assertEqual(list(reg.tools), ["wasm.unknown"])

    def test_capacity(self):
        reg = Registry(self.plugins)
        mem = Skills(self.root / "skills", 1)
        mem.keep(reg, ["arrow.utf8_upper"])
        before = mem.read()
        self.assertIn("full", mem.keep(reg, ["wasm.unknown"]))
        self.assertEqual(before, mem.read())

    def test_collision(self):
        self.params["pairs"] = [["a b", "xxx"], ["a b", "xxx2"]]
        with self.assertRaises(ValueError):
            self.job()

    def test_cannot_do(self):
        self.params["pairs"] = [["abc", "Paris"], ["def", "London"]]
        with self.assertRaises(ValueError):
            self.job()
        self.assertFalse((self.root / "Reports").exists())


if __name__ == "__main__":
    unittest.main()
