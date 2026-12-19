import random
import tempfile
import unittest
from pathlib import Path

import torch
from experiments.x7.analysis import matched_time_points
from experiments.x7.custody import digest, locate, restore, save_checkpoint
from experiments.x7.design import TOP, SEEDS, bind, gate, registry, select_objective
from experiments.x7.primitives import practice_batch
from experiments.x7.release import publish, verify_volume
from anra_v5.planthir.custody import ConfirmLock


class CampaignTests(unittest.TestCase):
    def test_next_update_matches_after_reload_and_corruption_fails(self):
        def build():
            m = torch.nn.Linear(3, 2)
            return (
                m,
                torch.optim.AdamW(m.parameters()),
                torch.amp.GradScaler("cuda", enabled=False),
            )

        def step(m, o):
            o.zero_grad()
            y = m(torch.rand((2, 3)) + random.random()).square().mean()
            y.backward()
            o.step()

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            m, o, s = build()
            step(m, o)
            save_checkpoint(root / "job", m, o, s, {"spec": "abc", "step": 1})
            step(m, o)
            ck = locate([root], "job", "abc")
            clone, opt, sc = build()
            self.assertEqual(restore(ck, clone, opt, sc, "abc")["step"], 1)
            step(clone, opt)
            for a, b in zip(m.parameters(), clone.parameters()):
                self.assertTrue(torch.equal(a, b))
            publish(root)
            verify_volume(root)
            with self.assertRaises(ValueError):
                locate([root], "job", "wrong")
            with ck.open("ab") as f:
                f.write(b"x")
            with self.assertRaises(ValueError):
                verify_volume(root)

    def test_registered_cohorts_and_gate(self):
        jobs = registry()
        scale = [j for j in jobs if j.stage == "S5"]
        self.assertEqual(
            {(j.arch, j.scale, j.seed) for j in scale},
            {(a, z, s) for a in TOP for z in ("S20", "S50") for s in SEEDS},
        )
        self.assertEqual(select_objective(jobs, {}), None)
        self.assertEqual(gate(scale[0], jobs, {}, None), "WAIT_S2_COMPLETE")
        derived, sha = bind(scale[0], "pure-ce", "version")
        self.assertEqual(sha, digest(derived))
        self.assertNotEqual(sha, bind(scale[0], "pairmargin-v2", "version")[1])
        with tempfile.TemporaryDirectory() as td:
            lock = ConfirmLock(Path(td) / "lock.json")
            lock.seal(["a", "b"])
            self.assertFalse(lock.unlock_if_ready(["a"])["unlocked"])
            self.assertTrue(lock.unlock_if_ready(["a", "b"])["unlocked"])

    def test_curriculum_has_exactly_matched_exposure(self):
        def stream(r):
            return sorted(
                (c["case_id"], c["prompt"], c["private_gold"]["typed_target"])
                for i in range(128)
                for c in practice_batch(7, i, r, 2)
            )

        self.assertEqual(stream("primitive_blocked"), stream("primitive_interleaved"))
        self.assertEqual(
            matched_time_points(
                {"1": {"gpu_seconds": 1, "score": 0.1}},
                {"1": {"gpu_seconds": 2, "score": 0.2}},
            ),
            [],
        )

    def test_admission_cpu_skip_vs_strict_and_determinism_warn_only(self):
        import json
        from unittest.mock import patch
        from experiments.x7 import admission

        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            with patch.object(admission.torch.cuda, "device_count", return_value=0):
                rows = admission.profile(out, allow_cpu_skip=True)
                self.assertEqual(rows, [])
                self.assertTrue((out / "INSTRUMENT.json").is_file())
                prof = json.loads((out / "T4_PROFILE.json").read_text())
                self.assertEqual(prof["status"], "SKIPPED_NO_CUDA")
                self.assertEqual(prof["gpu_count"], 0)
                with self.assertRaisesRegex(RuntimeError, "No CUDA GPU detected"):
                    admission.profile(out, allow_cpu_skip=False)

        self.assertIn(
            "use_deterministic_algorithms(True, warn_only=True)",
            Path("experiments/x7/worker.py").read_text(encoding="utf8"),
        )
        self.assertIn(
            "use_deterministic_algorithms(True, warn_only=True)",
            Path("experiments/x7/admission.py").read_text(encoding="utf8"),
        )


def test_single_gpu_campaign_dispatch_and_notebook_compile(tmp_path, monkeypatch):
    import concurrent.futures
    import hashlib
    import importlib.util
    from experiments.x7 import campaign as runner
    from experiments.x7.custody import digest, write_json
    from experiments.x7.design import Job

    class _ImmediatePool:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def submit(self, worker, *args):
            future = concurrent.futures.Future()
            try:
                future.set_result(worker(*args))
            except Exception as error:
                future.set_exception(error)
            return future

    jobs = [Job("S4", "one", 7, updates=2)]
    monkeypatch.setattr(runner, "registry", lambda: jobs)
    monkeypatch.setattr(runner.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(runner.torch.cuda, "get_device_name", lambda i: "NVIDIA L4")
    monkeypatch.setattr(runner.concurrent.futures, "ProcessPoolExecutor", _ImmediatePool)
    monkeypatch.setattr(runner, "select_objective", lambda *args: "pure-ce")
    seen_devices = []

    def worker(spec, jid, root, inputs, device, *args):
        seen_devices.append(device)
        fold = root / jid
        fold.mkdir(exist_ok=True)
        content = b"single gpu ckpt"
        h = hashlib.sha256(content).hexdigest()
        (fold / (h + ".pt")).write_bytes(content)
        key = digest(spec)
        write_json(fold / "checkpoint.json", dict(file=h + ".pt", size=len(content), sha256=h, step=2, spec=key))
        write_json(fold / "receipt.json", dict(id=jid, spec=spec, spec_sha256=key, checkpoint=h, state=dict(step=2)))
        return "COMPLETE"

    monkeypatch.setattr(runner, "run_job", worker)
    root = tmp_path / "single"
    root.mkdir()
    write_json(root / "T4_PROFILE.json", dict(source="fixture", status="PASS"))
    res = runner.campaign(root, [], None, 1, "fixture")
    assert res["completed"] == 1
    assert not res["errors"]
    assert seen_devices == ["cuda:0"]

    nb_spec = importlib.util.spec_from_file_location("build_elendril_x7_notebook", Path("tools/build_elendril_x7_notebook.py"))
    nb_mod = importlib.util.module_from_spec(nb_spec)
    assert nb_spec.loader is not None
    nb_spec.loader.exec_module(nb_mod)

    nb = nb_mod.notebook("a" * 40)
    assert "RUN_FULL = True" in "".join(nb["cells"][1]["source"])
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            compile("".join(c["source"]), "ELENDRIL_V8_X7_KAGGLE_T4X2.ipynb", "exec")
