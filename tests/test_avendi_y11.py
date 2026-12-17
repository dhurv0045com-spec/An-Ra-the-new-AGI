"""Run with XLA_FLAGS=--xla_force_host_platform_device_count=2 on a CPU host."""

import json

import numpy as np
import pytest

from experiments.avendi_y11 import data as d


def test_solvers_and_shortcuts():
    for depth in d.PANELS:
        for view in d.VIEWS:
            x, y = d.panel(depth, view, 32, split=1)
            np.testing.assert_array_equal(d.oracle(x), y)
            assert not (x[:, :, min(96, x.shape[-1] - 3)] == y).all(1).any()
            assert np.all(y[:, 0] != y[:, 1])
            np.testing.assert_array_equal(y[:, 0], y[:, 3])
            np.testing.assert_array_equal(
                x[:, 0, : min(97, x.shape[-1] - 2)], x[:, 1, : min(97, x.shape[-1] - 2)]
            )
    a = d.batch(7, 0, 16)
    for i in range(8):
        prompt = a[:, :128].copy()
        prompt[:, 97:99] = a[:, 97 + i * 4 : 99 + i * 4]
        np.testing.assert_array_equal(d.oracle(prompt), a[:, 99 + i * 4])
    assert not np.array_equal(d.batch(7, 1, 16), a)


def test_resume_and_causality(tmp_path):
    jax = pytest.importorskip("jax")
    from experiments.avendi_y11 import study as s

    assert s.model.count() == 49955328 and s.STEPS == 15246
    if jax.default_backend() != "cpu":
        pytest.skip("CPU engineering fixture")
    state = s.state(7, True)
    x = d.batch(7, 0, jax.local_device_count() * 2)
    other = x.copy()
    other[:, 99:] = 0
    for bias in (0.0, 3.0):
        np.testing.assert_array_equal(
            s.model.logits(state[0], x[:, :128], bias)[:, :99],
            s.model.logits(state[0], other[:, :128], bias)[:, :99],
        )
    update = s.tpu.parallel_step(s.objective, 3)
    a, _ = update(s.tpu.replicate(state), s.tpu.shard(x), 3.0, 0)
    path = tmp_path / "state.npz"
    s.tpu.save(path, s.tpu.host(a), {"seed": 7}, 1)
    with pytest.raises(ValueError):
        s.tpu.load(path, state, {"seed": 19})
    b, k = s.tpu.load(path, state, {"seed": 7})
    xx = s.tpu.shard(d.batch(7, k, len(x)))
    u, _ = update(a, xx, 3.0, k)
    v, _ = update(s.tpu.replicate(b), xx, 3.0, k)
    for left, right in zip(jax.tree_util.tree_leaves(u), jax.tree_util.tree_leaves(v)):
        np.testing.assert_array_equal(left, right)


def test_small_campaign(monkeypatch, tmp_path):
    jax = pytest.importorskip("jax")
    if jax.default_backend() != "cpu":
        pytest.skip("CPU engineering fixture")
    from experiments.avendi_y11 import campaign as a

    s = a.s
    monkeypatch.setattr(a.tpu, "topology", lambda: {"smoke": True})
    monkeypatch.setattr(s, "STEPS", 2)
    for job in s.JOBS.values():
        monkeypatch.setitem(job, "steps", 2)
    init, count, score, batch, audit = (
        s.model.init,
        s.model.count,
        s.score,
        d.batch,
        a.c.audit,
    )
    monkeypatch.setattr(s.model, "init", lambda seed, tiny=False: init(seed, True))
    monkeypatch.setattr(s.model, "count", lambda tiny=False: count(True))
    bs = jax.local_device_count() * 2
    monkeypatch.setattr(d, "BATCH", bs)
    monkeypatch.setattr(d, "batch", lambda seed, step, n=bs: batch(seed, step, n))
    monkeypatch.setattr(
        s, "score", lambda params, path, job: score(params, path, job, n=bs, bs=bs)
    )
    monkeypatch.setattr(
        a.c, "audit", lambda root, book, done: audit(root, book, done, bs)
    )
    from experiments.avendi_y11 import judge

    def local_judge(phase, root, out, timeout=None):
        if phase == "preflight":
            judge.preflight(root, tiny=True)
        else:
            judge.evaluate(root, out)

    monkeypatch.setattr(a, "judge", local_judge)
    out = tmp_path / "out"
    a.run(tmp_path / "root", out, "a" * 40, 600)
    status = json.loads((out / "FINAL_STATUS.json").read_text())
    assert status["status"] == "SCREEN_COMPLETE" and not status["pending"]
    from experiments.avendi_y11 import verify

    original = verify.replay
    monkeypatch.setattr(verify, "replay", lambda path: original(path, bs))
    assert verify.verify(out / "AVENDI_V8_Y11_EVIDENCE.zip") == status["decisions"]
    for key in s.JOBS:
        report = a.p.GauntletBridge.evaluate_v4_handoff_bundle(
            out / f"Y11_{key}_V4.zip", device="cpu", batch_size=64
        )
        assert not report["has_adapter_error"], report["adapter_errors"]
        live = a.c.read(tmp_path / "root" / f"{key}.stage1.json")
        assert report["counts"] == live["counts"]
    dst = tmp_path / "resume"
    dst.mkdir()
    a.c.restore(out / "AVENDI_V8_Y11_FULL.zip", dst, status["identity"])
    assert len(list(dst.glob("*.weights.npz"))) == 4
    with pytest.raises(ValueError):
        a.c.restore(
            out / "AVENDI_V8_Y11_FULL.zip",
            dst,
            dict(status["identity"], protocol="wrong"),
        )
