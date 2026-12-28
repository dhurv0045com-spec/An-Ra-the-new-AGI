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


def test_duplicate_recovery(tmp_path):
    from experiments.meridian.intake import key, plan, select

    jobs = plan()[:1]
    sub = tmp_path / "expanded" / key(jobs[0])
    sub.mkdir(parents=True)
    torch.save({"next": 123}, sub / "resume.pt")
    archive = tmp_path / "ECHO_RESUME.zip"
    with ZipFile(archive, "w") as z:
        z.write(sub / "resume.pt", key(jobs[0]) + "/resume.pt")
    assert select([archive, sub.parent], jobs) == sub.parent
    torch.save({"next": 124}, sub / "resume.pt")
    assert select([archive, sub.parent], jobs) == sub.parent
    torch.save({"next": 123, "other": 1}, sub / "resume.pt")
    with pytest.raises(ValueError, match="unambiguous"):
        select([archive, sub.parent], jobs)


def test_united_scale():
    jobs = train.campaign_jobs()
    assert len({c["name"] for c in jobs}) == 42
    assert [sum(p.numel() for p in mind.make(c).parameters()) for c in jobs[:2]] == [
        20061979,
        1731,
    ]
    for c in jobs[:2]:
        model = mind.make(c)
        v = train.loss(model, train.batch(c, 2, "cpu", 4))
        assert v.isfinite()
        v.backward()
        assert all(p.grad is not None for p in model.parameters())


def test_legacy_plan_migration(tmp_path, monkeypatch):
    from experiments.meridian import launch

    root = tmp_path / "out"
    monkeypatch.setattr(launch, "INPUT", tmp_path)
    monkeypatch.setattr(launch, "ROOT", root)
    plan = dict(
        protocol="MERIDIAN-01",
        base=train.BASE,
        version=train.LEGACY,
        jobs=train.campaign_jobs(),
    )
    with ZipFile(tmp_path / "MERIDIAN_RESUME.zip", "w") as z:
        z.writestr("meridian-plan.json", json.dumps(plan))
        z.writestr("symbolic/DIA11-27000.error.json", "{}")
        z.writestr("symbolic/DIA03-27000.json", "{}")
    launch.prepare("updated")
    assert json.loads((root / "original-plan.json").read_text()) == plan
    assert (root / "symbolic/DIA03-27000.json").exists()
    assert not list(root.rglob("*.error.json"))
    assert (root / "previous_errors/symbolic/DIA11-27000.error.log").exists()
    with pytest.raises(ValueError):
        launch.prepare("unexpected")


def test_numeric_parity():
    from gauntlet.v4.testers import build_compositional_tasks

    cases = build_compositional_tasks()[:4]
    for model in (
        mind.Meridian(512, 6),
        mind.make(dict(arm="united", width=512, depth=6)),
    ):
        live = mind.live_adapter(model.eval(), "parity")
        assert live.predict_batch(cases) == [live.predict_batch([c])[0] for c in cases]


def test_extension_design_and_deadline():
    from experiments.meridian import extension, launch

    assert len(extension.design("a" * 40)["jobs"]) == 12
    assert launch.limits(17, False) == (17 + 602 * 60, 17 + 602 * 60)
    assert launch.limits(17, True) == (17 + 390 * 60, 17 + 602 * 60)
    assert len({c["name"] for c in train.campaign_jobs() + extension.jobs()}) == 54
    assert extension.compare({})["512"]["pass"] is None


def test_paired_training():
    from experiments.meridian import extension

    a, b = extension.jobs()[2:4]
    h, q, t = train.batch(a, 3, "cpu")
    g, r, y = train.batch(b, 3, "cpu")
    assert torch.equal(t, y) and torch.equal(q, r)
    assert torch.equal(h[:, :10], g[:, :10])
    assert torch.equal(h.abs(), g.abs()) and not torch.equal(h, g)
    model = mind.make(a).eval()
    report = extension.robustness(model, a["seed"], 4)
    assert len(report) == 6 and report["rare"]["30"]["n"] == 32


def test_sweep_reproducibility():
    from experiments.dia26 import lifetime
    from experiments.janus_unified.mind import Conditioned

    model = Conditioned().eval()
    first = lifetime(model, 0, True, True, True, 0)
    last = lifetime(model, 0, True, True, True, 3)
    assert sum(first["panels"]["missing"]["missing"]) < sum(
        last["panels"]["missing"]["missing"]
    )
    assert (
        first["panels"]["periodic"]["choices"] != last["panels"]["periodic"]["choices"]
    )


def test_dynamic_claims(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setenv("MERIDIAN_CLAIMS", str(tmp_path))

    def fit(root, cfg, deadline, version):
        calls.append(cfg["name"])
        return len(calls) != 3

    monkeypatch.setattr(train, "fit", fit)
    train.worker(tmp_path, 0, float("inf"), "test")
    assert len(calls) == 3
    train.worker(tmp_path, 1, float("inf"), "test")
    assert len(set(calls)) == len(calls) == 54
