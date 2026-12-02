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
