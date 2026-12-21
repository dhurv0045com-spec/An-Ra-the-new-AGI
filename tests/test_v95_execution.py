import pytest
import torch

from experiments.v95 import (
    campaign,
    delivery,
    evaluation,
    importer,
    plan,
    program,
    worker,
)
from experiments.v95.world import verify_private


def test_program_arms():
    torch.set_num_threads(1)
    for j in plan.registry("discovery", True).values():
        if j["seed"] != 701:
            continue
        m, o = worker.create(j, "cpu")
        for step in (0, 7):
            o.zero_grad()
            loss = program.loss(m, j, step)
            assert loss.isfinite()
            loss.backward()
            o.step()
        result = evaluation.evaluate(m, j)
        evaluation.replay(j, result)
        result["panels"]["test_8"]["exact"] += 1
        with pytest.raises(ValueError):
            evaluation.replay(j, result)


def test_private():
    rows = program.cases("public-discovery", 8, 96, 8, "test", ambiguous=True)
    known = [verify_private(r)["identifiable"] for r in rows]
    assert any(known) and not all(known)
    assert all(len(r["private"]["demonstrations"]) == 3 for r in rows)
    for arm in ["demo_kernel", "demo_pair", "demo_direct", "demo_pool"]:
        j = plan.registry("discovery", True)[f"discovery-{arm}-701"]
        m = program.build(j).eval()
        a = m(*program.inputs(rows, arm, "cpu"))[0]
        b = m(*program.inputs(rows, arm, "cpu", "rename"))[0]
        torch.testing.assert_close(a, b)


def test_recovery(tmp_path):
    torch.set_num_threads(1)
    j = next(iter(plan.registry("discovery", True).values()))
    jobs = {j["id"]: j}

    def run(root, stop=None):
        return worker.fit(root, "a" * 40, j, torch.device("cpu"), stop=stop)

    ref = run(tmp_path / "ref")
    part = tmp_path / "partial"
    assert run(part, 2) is None
    campaign.scorecard(part, [], jobs)
    dest = tmp_path / "delivery"
    assert (
        delivery.export(part, dest, "a" * 40, "discovery", jobs)["status"] == "PARTIAL"
    )
    path = dest / "ELENDRIL_V95_DISCOVERY_FULL.zip"
    restored = tmp_path / "restored"
    delivery.restore(path, restored, "a" * 40, "discovery", jobs)
    actual = run(restored)
    assert actual["result"] == ref["result"]

    def weights(root):
        return torch.load(root / "weights" / (j["id"] + ".pt"), weights_only=True)[
            "model"
        ]

    for k, t in weights(tmp_path / "ref").items():
        assert torch.equal(t, weights(restored)[k])
    campaign.scorecard(restored, [], jobs)
    assert (
        delivery.export(restored, dest, "a" * 40, "discovery", jobs)["status"]
        == "COMPLETE"
    )
    assert (
        importer.read_archive(
            dest / "ELENDRIL_V95_DISCOVERY_ANALYSIS.zip", "a" * 40, "discovery", True
        )["completed"]
        == 1
    )
    blob = bytearray(path.read_bytes())
    blob[len(blob) // 2] ^= 1
    path.write_bytes(blob)
    from zipfile import BadZipFile

    with pytest.raises((ValueError, BadZipFile, RuntimeError, OSError)):
        delivery.restore(path, tmp_path / "broken", "a" * 40, "discovery", jobs)


def test_alias_symmetry_and_repair():
    j = plan.registry("discovery", True)["discovery-demo_center-701"]
    m = program.build(j).eval()
    rows = program.cases(77, 3, 8, 8)
    x = m(*program.inputs(rows, j["arm"], "cpu"))
    y = m(*program.inputs(rows, j["arm"], "cpu", "rename"))
    for a, b in zip(x, y, strict=True):
        torch.testing.assert_close(a, b)
    r = evaluation.evaluate(m, j)
    for row, (trace, _) in zip(
        evaluation.rows_for(j, "repair", 8, 4, "repair"),
        r["panels"]["repair"]["predictions"],
        strict=True,
    ):
        assert trace[3] == row["trace"][3]
