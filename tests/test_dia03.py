"""Behavioral contracts for the DIA-03 pilots."""

import json
from pathlib import Path

import pytest
import torch

from experiments.dia03.arena import acquire, meter, mismatch, outside, value
from experiments.dia03.loom import Loom, digest
from experiments.dia03.paired import (
    NOISY_ACTIVE_RULES,
    NoisyActiveBayesLearner,
    panel,
    play,
)
from experiments.dia03.pool import expected_remaining
from experiments.dia03.repair import replay
from experiments.dia03.revision import study
from experiments.dia03.studio import Desk, grade
from tools.build_loom_notebook import build

ROOT = Path(__file__).resolve().parents[1]


def test_product_certificate_and_retention():
    old = [meter(2), meter(3)]
    task = meter(7, phase=2)
    x, y = outside(old, task)
    assert all(value(p, x) == value(p, y) for p in old)
    assert value(task, x) != value(task, y)
    assert mismatch(task, task) is None
    assert outside(old, old[0]) is None
    mind = Loom()
    assert acquire(mind, old[0], 11, budget=96)["exact"]
    saved = digest(mind.bank[0])
    acquire(mind, task, 55, budget=80)
    assert digest(Loom.restore(mind.dump()).bank[0]) == saved


def test_revision_ambiguity():
    result = study()
    assert all(r["errors"] == 0 for r in result["full"].values())
    assert result["restricted"]["replacement"]["decision"] == "uncertain"
    assert result["snapshot_errors"] == {"8": 23, "14": 23, "23": 23}


def test_replayed_residual_has_a_cold_competitor():
    trial = replay(71, False)
    assert trial["original"] is not None and trial["cold_witness"] is None
    cells = trial["rows"][64]
    assert cells["scratch"]["witness"] is None
    assert cells["reuse"]["work"] < cells["scratch"]["work"]
    assert cells["irrelevant"]["witness"] is not None


def test_desk_pause_freeze_honesty(tmp_path):
    path = tmp_path / "lessons.json"
    d = Desk(path)
    q = d.start()
    for i in range(64):
        if i == 17:
            d = Desk(path)
            assert d.question() == q
        q = d.answer(int(q.count("u") == q.count("v")))
    assert d.finish()["labels"] == 64
    d = Desk(path)
    with pytest.raises(ValueError, match="overlaps"):
        d.blind([""])
    with pytest.raises(ValueError, match="unique"):
        d.blind(["u", "u"])
    with pytest.raises(ValueError, match="symbol"):
        d.predict("c")
    receipt = tmp_path / d.blind(["uv" * 64, "vv" * 64])
    assert grade(receipt, [1, 0])["predicted"]["correct"] == 2
    data = json.loads(receipt.read_text())
    data["predicted"][0] = 0
    receipt.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="changed"):
        grade(receipt, [1, 0])
    d.start()
    d.abandon()
    assert Desk(path).mind.live is None
    assert Desk(path).predict("vu" * 80) == 1
    path.write_text('{"history": [], "digest":"bad"}')
    with pytest.raises(ValueError, match="damaged"):
        Desk(path)


def test_notebook_end_to_end(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    nb = json.loads((ROOT / "notebooks/BALAH_LOOM.ipynb").read_text(encoding="utf8"))
    assert nb == build()
    env = {}

    def teacher(_):
        q = env["desk"].question()
        return str(int(q.count("u") == q.count("v")))

    env["input"] = teacher
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            s = "".join(c["source"]).replace("BEGIN = False", "BEGIN = True")
            s = s.replace("WORDS = []", 'WORDS = ["uv"*75, "v"*99]').replace(
                "GOLD = []", "GOLD = [1,0]"
            )
            exec(compile(s, c["id"], "exec"), env)  # noqa: S102
    assert grade(env["receipt"], [1, 0])["predicted"]["correct"] == 2
    assert len(Desk().mind.bank) == 1


def test_noisy_pairing_no_access_and_native_parity():
    torch.manual_seed(19)
    model = NoisyActiveBayesLearner().eval()
    t, _, ans, pri = panel(torch.tensor(NOISY_ACTIVE_RULES[:1]), 8241)
    assert (ans[torch.arange(len(t)), t] == -1).all()
    first = model.select_query_eig([], [], torch.device("cpu"))
    for policy in ("eig", "random", "target"):
        pred, x = play(model, t, ans, pri, policy, False)
        assert (x != t).all()
        assert all(len(set(row)) == 4 for row in x.T.tolist())
        if policy == "eig":
            assert (x[0, t != first] == first).all()
        for k in range(1, 5):
            bx = x[:k].T
            by = ans.gather(1, bx)
            native = model.posterior(bx, by)[2]
            assert torch.equal(pred[k - 1], native[torch.arange(len(t)), t].argmax(-1))


def test_remaining_matches_enumeration():
    q = torch.tensor([[0.2, 0.8]])
    p = torch.tensor([[[1.0, 0.0], [1.0, 0.0]], [[0.0, 1.0], [0.0, 1.0]]])
    noisy = 0.85 * p + 0.15 * (1 - p)
    scores = expected_remaining(q, noisy, p, torch.tensor([[False, False]]))
    assert torch.allclose(scores, torch.tensor([[0.85, 0.85]]))
