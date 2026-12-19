import copy
import json
import os
import subprocess
import sys
import time
from collections import Counter
from dataclasses import replace

import pytest
import torch

from experiments.v94 import (
    analysis,
    campaign,
    data_budget,
    delivery,
    forensics,
    notebook,
    operators,
    parents,
    plan,
    scaling,
    worker,
)

CPU = torch.device("cpu")
SHA = "a" * 40


def test_scopes_and_dispatch(monkeypatch, tmp_path):
    all_ids = []
    for v in plan.VOLUMES:
        registry = tuple(plan.jobs(v))
        seen = []
        monkeypatch.setattr(campaign, "JOBS", registry)

        def audit(self, specs, seen=seen):
            for spec in specs:
                assert spec.env["CUDA_VISIBLE_DEVICES"] == spec.device[-1]
                assert spec.command[2] == "experiments.v94.worker"
                seen.extend(spec.command[6:])
            return {"workers": [{"status": "SUCCEEDED"} for s in specs]}

        monkeypatch.setattr(campaign.IndependentWorkerScheduler, "run", audit)
        for track, scale in {(j.track, j.scale) for j in registry}:
            q = [j for j in registry if (j.track, j.scale) == (track, scale)]
            assert not campaign.lanes(
                track + scale, tmp_path, tmp_path, SHA, ["0", "1"], time.time() + 999, q
            )
        assert Counter(seen) == Counter(j.id for j in registry)
        all_ids += seen
    assert len(all_ids) == len(set(all_ids))
    assert {
        j.arm for v in plan.VOLUMES for j in plan.jobs(v) if j.track == "op"
    } == set(operators.ARMS)
    monkeypatch.setattr(campaign, "JOBS", plan.JOBS)
    assert campaign.qualify()["jobs"] == len(plan.JOBS)
    assert all(j.updates * 8192 == 1000005632 for j in plan.jobs("billion"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError):
        campaign.hardware()


def test_notebook():
    code = "".join("".join(c["source"]) for c in notebook.build(SHA)["cells"])
    assert (
        "OWNER_AUTHORIZED = False" in code
        and SHA in code
        and "experiments.v94.campaign" in code
    )
    with pytest.raises(ValueError):
        notebook.build("HEAD")


def test_schedule_and_identifiability():
    for seed in plan.SEEDS:
        p = operators._permutation(seed)
        for row, word in zip(operators.reconstruct(seed), "GT", strict=True):
            assert [row[v] for v in p] == operators.labels(word, seed)
        for phase in (True, False):
            a, b = [
                operators.schedule(seed, x, 1536, phase) for x in ("staged", "shuffled")
            ]
            assert a != b and sorted(a) == sorted(b)
            assert not {w for i, w in a}.intersection(operators.PANELS["cross"])
        for a, b in zip(
            operators.labels("UT", seed), operators.labels("TU", seed), strict=True
        ):
            assert a != b
        assert operators.labels(
            operators.PANELS["commuting"][0], seed
        ) == operators.labels("U", seed)


def test_causal_positive_and_failure():
    model = operators.build("dense", "tiny", 701)
    p = model.state_permutation.tolist()
    with torch.no_grad():
        model.to_map.weight.zero_()
        model.to_map.bias.zero_()
        for m, c in zip(model.maps, "GTU", strict=True):
            m[p] = torch.eye(16)[operators.labels(c, 701)] * 30
    r = operators.evaluate(model, "dense", 701)
    scores = operators.replay(r)
    assert (
        scores["cross"]
        == scores["both_order"]
        == scores["changed"]
        == scores["conditional"]
        == 1
    )
    assert scores["recovery_always"] > scores["recovery_never"]
    model.arm = "sham"
    assert operators.replay(operators.evaluate(model, "sham", 701))["both_order"] < 1
    r["swaps"]["UT"]["self"][0] = -1
    with pytest.raises(ValueError):
        operators.replay(r)


@pytest.mark.parametrize("arm", operators.ARMS)
def test_operator_gradients(arm):
    m = operators.build(arm, "tiny", 701)
    value = operators.loss(m, arm, 701, 0, 16, 4)
    value.backward()
    assert torch.isfinite(value) and any(
        t.grad is not None and t.grad.norm() > 0 for t in m.parameters()
    )


def test_ce_and_disjoint():
    rows = [data_budget.example(701, i, False) for i in range(500)]
    hold = [data_budget.example(701, i, True) for i in range(500)]
    assert not {x[3:] for x, y in rows} & {x[3:] for x, y in hold}
    assert all(len(x + y) == 64 and data_budget.solve(x) == y for x, y in rows + hold)


def test_mixed_physics():
    models = {
        a: scaling.build(a, "tiny", 701) for a in ("base", "cosine", "init", "digits")
    }
    original = models["base"]
    assert not torch.equal(
        original.core.blocks[0].down.weight, models["init"].core.blocks[0].down.weight
    )
    assert not models["cosine"].core.blocks[0].attention.query_scale.requires_grad
    assert scaling.loss(original, "base", 701, 0, 4) != scaling.loss(
        models["digits"], "digits", 701, 0, 4
    )
    before = copy.deepcopy(original.state_dict())
    r = forensics.evaluate(original, "base", 701, True)
    assert "gradient_cosine" in r["diagnostics"]
    assert all(torch.equal(x, before[k]) for k, x in original.state_dict().items())
    forensics.replay(r)
    r["True"]["truth"][0] = -1
    with pytest.raises(ValueError):
        forensics.replay(r)


def test_matched_budget():
    r = analysis.report(
        {
            "mix-S50-combo-701": {
                "endpoint": 8192,
                "step2560_composition": 0.2,
                "composition": 0.5,
            },
            "mix-S50-base-701": {"endpoint": 2560, "composition": 0.1},
        }
    )
    row = r["contrasts"]["mix-S50-combo minus mix-S50-base"]
    assert row["paired"]["701"] == {"2560_composition": 0.1} and not row["mean"]


def test_fresh_process_resume(tmp_path, monkeypatch):
    root = tmp_path / "run"
    dest = tmp_path / "out"
    new = tmp_path / "new"
    j = replace(
        next(j for j in plan.jobs("core") if j.arm == "dense"), scale="tiny", updates=4
    )
    worker.fit(j, root, SHA, CPU, stop=2)
    state = root / "jobs" / j.id / "slot0" / "state.pt"
    monkeypatch.setattr(delivery, "PART_BYTES", state.stat().st_size // 3)
    assert delivery.export(root, dest, SHA, jobs=[j])["status"] == "PARTIAL"
    with pytest.raises(ValueError):
        delivery.restore(dest / delivery.FULL, new, "b" * 40, [j])
    delivery.restore(dest / delivery.FULL, new, SHA, [j])
    record = worker.fit(j, root, SHA, CPU)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from pathlib import Path;from experiments.v94 import worker,plan;import torch,sys,json;worker.fit(plan.Job(**json.loads(sys.argv[1])),Path(sys.argv[2]),sys.argv[3],torch.device('cpu'))",
            json.dumps(record["spec"]["job"]),
            str(new),
            SHA,
        ],
        check=True,
        env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
    )
    other = json.loads((new / "receipts" / (j.id + ".json")).read_bytes())
    assert other["result_digest"] == record["result_digest"]
    assert [x["loss"] for x in other["history"]] == [
        x["loss"] for x in record["history"]
    ]
    for k, t in torch.load(root / "weights" / (j.id + ".pt"), weights_only=True)[
        "model"
    ].items():
        assert torch.equal(
            t,
            torch.load(new / "weights" / (j.id + ".pt"), weights_only=True)["model"][k],
        )
    assert delivery.export(new, dest, SHA, jobs=[j])["status"] == "COMPLETE"
    assert delivery.verify(dest / delivery.FULL, SHA, [j])["pending"] == []
    (new / "weights" / (j.id + ".pt")).write_bytes(b"invalid")
    with pytest.raises(ValueError):
        delivery.inspect(new, SHA, [j])


def test_reject_bad_parent(tmp_path):
    (tmp_path / "weights").mkdir()
    key = next(iter(parents.HASHES))
    (tmp_path / "weights" / (key + ".pt")).write_bytes(b"bad")
    with pytest.raises(ValueError):
        parents.load(key, tmp_path)


@pytest.mark.parametrize("opt", ["adamw", "muon_v3"])
def test_exact_ce_resume(opt):
    assert (
        worker.canary(plan.Job("budget", "tiny", opt, 701, 4, optimizer=opt), CPU) > 0
    )


def test_operator_screen():
    from experiments.v94.analysis import screen
    from experiments.v94.plan import SEEDS

    rows = {}
    for seed in SEEDS:
        rows[f"op-S20-dense-{seed}"] = {
            "t": 1,
            "u": 1,
            "cross": 0.8,
            "both_order": 0.75,
            "changed": 0.8,
            "regret_change": 2,
        }
        rows[f"op-S20-terminal_dense-{seed}"] = {"cross": 0.7}
    assert screen(rows)["op-S20-dense"]["status"] == "REPLICATE"
    rows["op-S20-dense-701"]["changed"] = 0.5
    assert screen(rows)["op-S20-dense"]["failed_checks"]["701"] == ["transport"]
    del rows["op-S20-terminal_dense-727"]
    assert screen(rows)["op-S20-dense"]["status"] == "INCOMPLETE"
