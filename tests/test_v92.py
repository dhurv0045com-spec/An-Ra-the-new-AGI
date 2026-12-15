from dataclasses import replace

import pytest
import torch

from experiments.v92 import campaign, delivery, notebook, worker
from experiments.v92.plan import JOBS, SEEDS

CPU = torch.device("cpu")
SHA = "a" * 40


def test_plan_and_preflight(monkeypatch):
    assert campaign.qualify()["distinct_inputs"] == 12
    assert sum(j.updates for j in JOBS) == 145920
    assert len({j.id for j in JOBS}) == 102
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError):
        campaign.hardware()
    cells = notebook.build(SHA)["cells"]
    code = "".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    assert SHA in code and "OWNER_AUTHORIZED = False" in code
    assert "experiments.v92.campaign" in code and "V91" not in code
    with pytest.raises(ValueError):
        notebook.build("main")


@pytest.mark.parametrize(
    "job",
    [j for j in JOBS if j.seed == SEEDS[0] and j.scale != "S20"],
    ids=lambda j: j.id,
)
def test_parity(job):
    if job.track == "decision":
        job = replace(job, scale="tiny")
    assert worker.canary(job, CPU) > 0


def test_archive_resume_and_replay(tmp_path):
    root, dest, new = (tmp_path / k for k in ("work", "exports", "new"))
    jobs = tuple(
        replace(
            next(j for j in JOBS if j.track == track),
            updates=4,
            **({"scale": "tiny"} if track == "decision" else {}),
        )
        for track in ("operators", "memory", "thinking", "decision")
    )
    worker.fit(jobs[0], root, SHA, CPU)
    worker.fit(jobs[1], root, SHA, CPU, stop=2)
    partial = delivery.export(root, dest, SHA, jobs=jobs)
    assert partial["status"] == "PARTIAL" and len(partial["active"]) == 1
    with pytest.raises(ValueError):
        delivery.restore(dest / delivery.FULL, new, "b" * 40, jobs)
    delivery.restore(dest / delivery.FULL, new, SHA, jobs)
    for job in jobs[1:]:
        worker.fit(job, new, SHA, CPU)
    final = delivery.export(new, dest, SHA, jobs=jobs)
    assert final["status"] == "COMPLETE"
    assert delivery.verify(dest / delivery.FULL, SHA, jobs)["pending"] == []
    p = new / "weights" / (jobs[0].id + ".pt")
    p.write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        delivery.inspect(new, SHA, jobs)


def test_fallback_generation(tmp_path):
    j = replace(JOBS[0], updates=4)
    for stop in (1, 2):
        worker.fit(j, tmp_path, SHA, CPU, stop=stop)
    folder = tmp_path / "jobs" / j.id
    (folder / "slot1/state.pt").write_bytes(b"bad")
    assert delivery.inspect(tmp_path, SHA, [j])[1][j.id].name == "slot0"
    (folder / "slot0/state.pt").write_bytes(b"bad")
    with pytest.raises(ValueError):
        worker.fit(j, tmp_path, SHA, CPU)


def test_label_balance_and_counterfactual_replay():
    from collections import Counter

    from experiments.v92.analysis import report
    from experiments.v92.decision import _comp
    from experiments.x9.data import canonical_bucket

    rows = [r for i in range(13) for r in _comp(421, i, True)]
    assert set(Counter(r["target"] for r in rows).values()) == {4}
    assert all(canonical_bucket(r["canonical_key"]) == "train" for r in rows)
    data = {
        f"decision-S9-{k}-{seed}": {"composition": v}
        for seed in SEEDS
        for k, v in zip(
            ("balanced_digits", "balanced", "digits", "numeric"), (7, 3, 2, 1)
        )
    }
    assert (
        report(data)["replicated_means"]["S9 balance by digit weighting"]["composition"]
        == 3
    )


def test_dispatch_all_registered(tmp_path, monkeypatch):
    import time

    seen = {}

    def audit(self, specs):
        for spec in specs:
            assert spec.command[2] == "experiments.v92.worker"
            assert spec.env["CUDA_VISIBLE_DEVICES"] == spec.device[-1]
            for jid in spec.command[6:]:
                assert jid not in seen
                seen[jid] = spec.device
        return {"workers": [{"status": "SUCCEEDED"} for _ in specs]}

    monkeypatch.setattr(campaign.IndependentWorkerScheduler, "run", audit)
    for t, s in {(j.track, j.scale) for j in JOBS}:
        jobs = [j for j in JOBS if (j.track, j.scale) == (t, s)]
        assert not campaign.lanes(
            t + s, tmp_path, tmp_path, SHA, ["0", "1"], time.time() + 1200, jobs
        )
    assert set(seen) == {j.id for j in JOBS}
    assert set(seen.values()) == {"cuda:0", "cuda:1"}


def test_replay_cost_reductions_and_reject_edited_fee():
    from math import fsum

    from experiments.v92 import thinking

    r = thinking.evaluate(thinking.build("adaptive", "sensor", 421), "adaptive", 421)
    for reduction in (sum, fsum):
        r["policies"] = thinking.summarize(r["episodes"], reduction)
        r["score"] = r["policies"]["adaptive"]["utility"]
        thinking.replay(r)
    r["policies"]["fixed"]["cost"] += 1e-10
    with pytest.raises(ValueError, match="Policy replay"):
        thinking.replay(r)


def test_replay_memory_reject_edited_endpoint():
    from experiments.v92 import analysis, memory

    j = next(j for j in JOBS if j.track == "memory")
    r = memory.evaluate(memory.build(j.arm, j.scale, j.seed), j.arm, j.seed)
    analysis.metrics(j, {"result": r})
    r["score"] += 1e-10
    with pytest.raises(ValueError, match="Memory endpoint"):
        analysis.metrics(j, {"result": r})
