"""Small CPU engineering tests. No production scores."""

import json
from zipfile import ZipFile

import pytest
import torch

from experiments.dia03.active_study import world
from experiments.meridian import lessons, mind, review, symbolic, train


def test_arms():
    jobs = train.schedule()
    assert len(jobs) == len({j["name"] for j in jobs}) == 36
    assert sum(j["width"] == 512 for j in jobs) == 18
    for j in range(0, 36, 2):
        assert jobs[j]["seed"] == jobs[j + 1]["seed"]
    for cfg in jobs[:3:2]:
        m = mind.make(cfg).eval()
        x = torch.randint(0, 2, (3, 32))
        z = x.clone()
        z[:, 7:] = 1 - x[:, 7:]
        torch.testing.assert_close(m(x)[:, :7], m(z)[:, :7])
        if cfg["arm"] == "janus2":
            torch.testing.assert_close(m(x), -m(1 - x))
        else:
            assert sum(p.numel() for p in m.parameters()) == 19216392


def test_lessons():
    for k in lessons.PANELS:
        x, y, v = lessons.lesson(800, 16, "cpu", k)
        assert not x[:, -1, 8:16].any()
        assert set(y.unique().tolist()) <= {0, 1}
        assert (v.sum(1) > 0).all()
        p = lessons.intervene(x, "positive")
        assert torch.equal(p[x[:, :, 18] >= 0], x[x[:, :, 18] >= 0])
        assert p[:, :, 8:16][x[:, :, 18] < 0].count_nonzero() == 0
    x, _, _ = lessons.lesson(806, 12, "cpu", "rare")
    for row in x:
        for group in row[4:22].split(6):
            assert group[:, 8:16].unique(dim=0).size(0) == 6
            assert (group[:, 18] == 1).sum() <= 1
    m = mind.Meridian(64, 1)
    choices = lessons.active(m, 121, 8)
    for stats in choices.values():
        assert all(len(set(v)) == 3 for v in zip(*stats["choices"], strict=True))


def test_curriculum_equal_exposure():
    a, b = train.schedule()[18:20]
    for i in (0, 1, 1536, 3100, 12000):
        j = i % 1536 * 8 + i // 1536
        left = train.batch(a, i, "cpu", 8)
        right = train.batch(b, j, "cpu", 8)
        for p, q in zip(left, right, strict=True):
            assert torch.equal(p, q)


def test_shared_enumeration():
    for mode in ("rare", "recurring", "independent"):
        r = symbolic.paid(world(mode, 30999), "within")
        assert len(r["transcript"]) == 3
        assert r["scores"]["examined"] > 0


@pytest.mark.parametrize("index", [0, 2])
def test_restart(tmp_path, index, monkeypatch):
    def tiny(m, c):
        if index == 0:
            return train.judge.measure(m, 900, 8, 4)
        return lessons.grade(m, 900, 8)

    monkeypatch.setattr(train, "assess", tiny)
    cfg = train.schedule()[index]
    cfg.update(steps=4, batch=8, width=64, depth=1)
    path = tmp_path / "resumed"
    assert not train.fit(path, cfg, 0, "test", "cpu")
    assert train.fit(path, cfg, 1e30, "test", "cpu")
    direct = tmp_path / "direct"
    assert train.fit(direct, cfg, 1e30, "test", "cpu")

    def read(root):
        return json.loads((root / cfg["name"] / "result.json").read_text())

    assert read(path)["weights"] == read(direct)["weights"]
    assert read(path)["metrics"] == read(direct)["metrics"]
    monkeypatch.setattr(review, "schedule", lambda: [cfg])
    assert review.review(path, tmp_path / "empty", "test")["new_complete"] == 1
    review.package(path, tmp_path / "check.zip", True)
    with ZipFile(tmp_path / "check.zip") as z:
        assert cfg["name"] + "/handoff.zip" in z.namelist()
