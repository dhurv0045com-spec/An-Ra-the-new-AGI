"""Small CPU engineering fixtures. No S50 updates."""

from zipfile import ZipFile

import numpy as np
import pytest
import torch

from experiments.avendi_y11 import mirror
from experiments.y11_t4 import campaign, rollout, verify
from experiments.y11_t4 import custody as c
from experiments.y11_t4 import training as t


def test_exact_continuation(tmp_path):
    device = torch.device("cpu")
    torch.set_num_threads(2)
    key = "plain-7"
    job = t.registry(True)[key]
    net = t.build(job, device)
    opt, sc = t.optimizer(net, device)
    step = lambda m, o, s, i: t.advance(m, o, s, job, device, i)
    step(net, opt, sc, 0)
    path = tmp_path / "state.pt"
    t.snapshot(path, net, opt, sc, job, key, {}, 1, [])
    step(net, opt, sc, 1)
    restored = t.build(job, device)
    o, s = t.optimizer(restored, device)
    with pytest.raises(ValueError):
        t.restore(path, restored, o, s, job, "induction-7", {})
    cursor, _ = t.restore(path, restored, o, s, job, key, {})
    assert cursor == 1
    step(restored, o, s, cursor)
    for x, y in zip(t.arrays(net), t.arrays(restored), strict=True):
        np.testing.assert_array_equal(x, y)
    weights = tmp_path / "test.npz"
    np.savez(weights, *t.arrays(net))
    x = torch.randint(256, (2, 128))
    torch.testing.assert_close(
        net(x), mirror.loader(weights, device, None, 0.0)["module"](x)
    )


def test_full_fixture(tmp_path):
    r = tmp_path / "work"
    out = tmp_path / "out"
    campaign.run(r, out, "a" * 40, smoke=True)
    archive = out / (c.PREFIX + "_EVIDENCE.zip")
    verify.verify(archive, smoke=True)
    with pytest.raises(ValueError):
        verify.verify(archive)
    with ZipFile(out / (c.PREFIX + "_SUMMARY.zip")) as z:
        assert {
            "stage2.json",
            "GAUNTLET_GPU_SCORECARD.json",
            "GAUNTLET_GPU_SCORECARD.md",
        } <= set(z.namelist())
    ident = c.read(r / "identity.json")
    for i, src in enumerate([out / (c.PREFIX + "_FULL.zip"), r]):
        dst = tmp_path / str(i)
        dst.mkdir()
        c.restore(src, dst, ident)
        done, scored = campaign.check(dst, t.registry(True), ident)
        assert len(done) == len(scored) == 4
    for key in t.registry(True):
        rep = campaign.judge.bridge.evaluate_v4_handoff_bundle(
            out / f"Y11_{key}_V4.zip", device="cpu", batch_size=64
        )
        assert (
            not rep["has_adapter_error"]
            and rep["counts"] == c.read(r / f"{key}.stage1.json")["counts"]
        )


def test_rollout_gold():
    net = t.build(t.registry(True)["induction-7"], torch.device("cpu"))
    summary, a = rollout.probe(net, "cpu", 2)
    assert rollout.replay(a) == summary
    a["3_gold"][0, 0, 0] ^= 1
    with pytest.raises(ValueError):
        rollout.replay(a)


def test_partial_recovery(tmp_path):
    jobs = t.registry(True)
    identity = {"source": "a" * 40, "protocol": c.digest(jobs), "smoke": True}
    root = tmp_path / "work"
    out = tmp_path / "out"
    dst = tmp_path / "restored"
    for home in (root, out, dst):
        home.mkdir()
    c.write(root / "identity.json", identity)
    c.register(root, identity, jobs)
    k = "plain-7"
    net = t.build(jobs[k], torch.device("cpu"))
    opt, sc = t.optimizer(net, torch.device("cpu"))
    t.advance(net, opt, sc, jobs[k], torch.device("cpu"), 0)
    t.snapshot(root / (k + ".resume.pt"), net, opt, sc, jobs[k], k, identity, 1, [])
    c.export(
        root,
        out,
        {
            "identity": identity,
            "pending": list(jobs),
            "unscored": list(jobs),
            "status": "PARTIAL",
        },
    )
    c.restore(out / (c.PREFIX + "_FULL.zip"), dst, identity)
    c.register(dst, identity, jobs)
    assert (
        t.restore(dst / (k + ".resume.pt"), net, opt, sc, jobs[k], k, identity)[0] == 1
    )
    with ZipFile(out / (c.PREFIX + "_SUMMARY.zip")) as z:
        assert b"NOT_RUN" in z.read("stage2.json")
