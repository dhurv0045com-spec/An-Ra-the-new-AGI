"""CPU engineering fixtures only. No research training or GPU claims."""

import copy
import shutil

import pytest
import torch

from anra_v5.palantiri import write_json_safe
from experiments.v91 import delivery, worker
from experiments.v91.data import demonstrations, training
from experiments.v91.evaluation import (
    demo_panel,
    grade,
    instrument,
    references,
    variants,
)
from experiments.v91.model import fields, objective
from experiments.v91.plan import BY_ID, CORE, JOBS, NOMINEES, PROTOCOL, REQUIRED
from experiments.v91.rescore import verify
from experiments.v91.train import create, fit, identity, load, verified_slot
from gauntlet.contracts import canonical_sha256
from tools.a13_inference_repair import _model_param_sha256

SOURCE = "a" * 40
CPU = torch.device("cpu")
torch.set_num_threads(1)


def test_recovery(tmp_path):
    j = NOMINEES[0]
    a, b = tmp_path / "a", tmp_path / "b"
    original, h = fit(j, a, SOURCE, CPU, tiny=True)
    assert fit(j, b, SOURCE, CPU, tiny=True, stop_after=1) is None
    with pytest.raises(RuntimeError):
        fit(j, b, "b" * 40, CPU, tiny=True)
    model, history = fit(j, b, SOURCE, CPU, tiny=True)
    assert _model_param_sha256(model) == _model_param_sha256(original)
    assert [{k: v for k, v in r.items() if k != "seconds"} for r in h] == [
        {k: v for k, v in r.items() if k != "seconds"} for r in history
    ]
    slot = verified_slot(b, identity(j, SOURCE, True))
    (slot / "state.pt").write_bytes(b"broken")
    replay, _ = fit(j, b, SOURCE, CPU, tiny=True)
    assert _model_param_sha256(replay) == _model_param_sha256(original)
    for path in b.glob("slot*/state.pt"):
        path.write_bytes(b"broken")
    with pytest.raises(ValueError):
        fit(j, b, SOURCE, CPU, tiny=True)


def test_partial_export(tmp_path):
    j, k = CORE[:2]
    root = tmp_path / "live"
    worker.record(j, root, SOURCE, CPU, tiny=True)
    assert fit(k, root / "jobs" / k.id, SOURCE, CPU, tiny=True, stop_after=1) is None
    result = delivery.export(root, tmp_path, SOURCE, True)
    assert result["status"] == "PARTIAL" and not result["study_complete"]
    full = tmp_path / "ELENDRIL_V91_FULL.zip"
    restored = tmp_path / "restored"
    delivery.restore(full, restored, SOURCE, True)
    records, slots = delivery.inspect(restored, SOURCE, True)
    assert set(records) == {j.id} and set(slots) == {k.id}
    worker.record(k, restored, SOURCE, CPU, tiny=True)
    delivery.inspect(restored, SOURCE, True)
    with pytest.raises(ValueError):
        delivery.restore(full, restored, SOURCE, True)
    with pytest.raises(ValueError):
        delivery.restore(tmp_path / "ELENDRIL_V91_ANALYSIS.zip", tmp_path / "fake", SOURCE, True)
    worker.weight_path(restored, k).write_bytes(b"damaged")
    with pytest.raises(ValueError):
        delivery.inspect(restored, SOURCE, True)


def test_full_fixture(tmp_path):
    # Synthetic receipts from one tiny fit for inventory, lock, statistics and replay only.
    root = tmp_path / "work"
    sample = NOMINEES[-1]
    record = worker.record(sample, root, SOURCE, CPU, tiny=True)
    worker.confirm(sample, root, SOURCE, CPU, True)
    check = load(root / "confirmation" / f"{sample.id}.json")
    ready = {}
    for job in JOBS:
        r = copy.deepcopy(record)
        r["spec"] = identity(job, SOURCE, True)
        r["metrics"] = worker.replay(job, r["evidence"], True)
        r.pop("digest")
        if not job.nominee:
            r.pop("nominee")
        r["digest"] = canonical_sha256(r)
        write_json_safe(root / "receipts" / f"{job.id}.json", r)
        if job.id in REQUIRED:
            ready[job.id] = r["digest"]
        path = worker.weight_path(root, job)
        path.parent.mkdir(exist_ok=True)
        if job != sample:
            shutil.copyfile(worker.weight_path(root, sample), path)
        if job.nominee:
            doc = dict(check, metrics=worker.replay(job, check["evidence"], True, "confirm"))
            write_json_safe(root / "confirmation" / f"{job.id}.json", doc)
    write_json_safe(root / "CONFIRM_READY.json", ready)
    result = delivery.export(root, tmp_path, SOURCE, True)
    assert result["status"] == "COMPLETE" and not result["study_complete"]
    assert result["obligations"]["scientifically_complete"]
    assert not load(root / "PRIMARY.json")["eligible_for_review"]
    full = tmp_path / "ELENDRIL_V91_FULL.zip"
    delivery.restore(full, tmp_path / "recovered", SOURCE, True)
    assert sorted(BY_ID) == verify(full, SOURCE, True)["completed"]
    with pytest.raises(ValueError):
        verify(full, SOURCE, False)


def test_registry_controls_and_gradients():
    assert len(JOBS) == len(BY_ID) == 110 and len(CORE) == 80 and len(NOMINEES) == 25
    assert sum(j.updates for j in CORE) == 184320
    assert sum(j.updates for j in JOBS) == 430080
    for group in (CORE[:4], CORE[20:32]):
        logits, losses, grads = {}, {}, {}
        for j in group:
            model = create(j, "tiny", CPU)
            rows, _ = training(j, 0)
            logits[j.mode] = model([c["prompt"] for c in rows]).detach()
            loss = objective(model, rows)
            loss.backward()
            grads[j.mode] = model.actions.weight.grad
            assert torch.isfinite(grads[j.mode]).all()
            losses[j.mode] = loss.item()
        assert torch.equal(logits["matched"], logits["full"])
        assert torch.equal(logits["fixed"], logits["full"])
    assert torch.equal(logits["value"], logits["numeric"])
    assert losses["scale"] == pytest.approx(losses["paired"])
    assert not torch.equal(grads["paired"], grads["scale"])
    assert not torch.equal(grads["sham"], grads["value"])


def test_support():
    from experiments.v91.evaluation import crossing, grid

    signatures = []
    for name, residue in (("validation", 3), ("confirm", 4)):
        pairs, p, gold = instrument(name, False)
        assert len(pairs) == (192 if name == "validation" else 768)
        assert all(c["world"][0] % 5 == residue for item in pairs for c in item["cases"])
        assert len({x["parent"] for x in pairs}) == len(pairs)
        signatures.append(set(p))
        assert grade(gold, name, False)["joint"] == 1
        assert references(name, False)["fee"]["joint"] < 0.60
        with pytest.raises(ValueError):
            grade(gold[:-1], name, False)
        _offers, y = grid(name, False)
        assert (
            crossing([[float(v), 1 - float(v), 0, 0] for v in y], name, False)["crossover_mae_cents"]
            == 0
        )
        assert crossing([[1, 0, 0, 0]] * len(y), name, False)["invalid"] == 16
        v = variants(name, False)
        for i, x in enumerate(v["standard"]):
            assert fields(x) == fields(v["padded"][i]) == fields(v["complement"][i])
        assert len({r["prompt"].split()[-1] for *_, r in demo_panel(name, False)}) == 64
        for i in range(64):
            for count in (4, 8):
                a, b = [demonstrations(name, i, 0, count, sh)["prompt"] for sh in (True, False)]
                assert sorted(a) == sorted(b) and a != b
    assert signatures[0].isdisjoint(signatures[1])


def test_budget_and_inputs(tmp_path, monkeypatch):
    from experiments.v91.campaign import FULL, admit, hardware, locate

    profiles = {"S20": {"spu": 0.22, "eval_seconds": 10}}

    def plan(sec, gb):
        return admit(
            tmp_path, tmp_path, tmp_path / "session", SOURCE, JOBS[80:90], profiles, sec, free=gb << 30
        )

    assert plan(10000, 50)["admitted_count"] == 10
    assert plan(10000, 1)["admitted_count"] == 0
    assert plan(20, 50)["admitted_count"] == 0
    assert plan(500, 50)["admitted_count"] == 2
    monkeypatch.delenv("PLANTHIR_RESUME_INPUT", raising=False)
    assert locate(tmp_path, tmp_path / "out") is None
    (tmp_path / "ELENDRIL_V91_ANALYSIS.zip").touch()
    with pytest.raises(ValueError):
        locate(tmp_path, tmp_path / "out")
    (tmp_path / FULL).touch()
    assert locate(tmp_path, tmp_path / "out") == tmp_path / FULL
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: "T4")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    assert hardware() == ["2", "3"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,2")
    with pytest.raises(RuntimeError):
        hardware()


def test_notebook(tmp_path, monkeypatch):
    import subprocess

    from experiments.v91.notebook import build, emit

    nb = build(SOURCE)
    emit(SOURCE, tmp_path)
    codes = ["".join(c["source"]) for c in nb["cells"][1:]]
    assert "SESSION_MINUTES = 600" in codes[0] and "OWNER_AUTHORIZED = False" in codes[0]
    assert SOURCE in codes[0] and "'--depth', '1'" in codes[0]
    calls = []
    monkeypatch.setattr(subprocess, "check_call", lambda argv, **kw: calls.append(argv))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    env = {
        "OWNER_AUTHORIZED": True,
        "OUTPUT_ROOT": str(tmp_path),
        "SOURCE_SHA": SOURCE,
        "LAUNCH_CMD": ["python", "-B", "-m", "experiments.v91.campaign", "--source", SOURCE, "--launch"],
        "SESSION_MINUTES": 600,
    }
    exec(codes[1], env)  # noqa: S102 - controlled locally generated cell
    assert len([c for c in calls if "--launch" in c]) == 1
    write_json_safe(
        tmp_path / "FINAL_STATUS.json",
        {
            "source": SOURCE,
            "protocol": PROTOCOL,
            "status": "COMPLETE",
            "delivery_verified": True,
            "tiny": False,
            "study_complete": False,
        },
    )
    with pytest.raises(RuntimeError):
        exec(codes[2], env)  # noqa: S102 - controlled locally generated cell
    with pytest.raises(ValueError):
        build("Elendril")


def test_canary_and_tamper(tmp_path):
    probe = worker.record(CORE[0], tmp_path, SOURCE, CPU, tiny=True, profile=True)
    assert probe["reload_verified"] and len(probe["history"]) == 8
    with pytest.raises(ValueError):
        worker.check_record(CORE[0], probe, SOURCE, True)
    receipt = worker.record(CORE[1], tmp_path, SOURCE, CPU, tiny=True)
    receipt["metrics"]["joint"] = -1
    receipt.pop("digest")
    receipt["digest"] = canonical_sha256(receipt)
    with pytest.raises(ValueError, match="Cold score"):
        worker.check_record(CORE[1], receipt, SOURCE, True)


def test_coordinator(tmp_path, monkeypatch):
    from experiments.v91 import campaign

    started = []
    snapshots = []
    monkeypatch.setattr(campaign, "hardware", lambda: ["0", "1"])
    monkeypatch.setattr(campaign, "qualify", dict)
    monkeypatch.setattr(
        campaign,
        "canaries",
        lambda *a: ({k: {"spu": 0.1, "eval_seconds": 3} for k in ("S9", "S20")}, []),
    )

    def lane(mode, root, session, source, devices, deadline, jobs, plan=None):
        if mode == "confirm":
            assert set(started) == REQUIRED
            assert set(load(root / "CONFIRM_READY.json")) == REQUIRED
            for job in jobs:
                write_json_safe(root / "confirmation" / f"{job.id}.json", {})
            return []
        for job in jobs:
            if job.id not in REQUIRED:
                assert len(list((root / "confirmation").glob("*.json"))) == 25
            assert job.id not in started
            started.append(job.id)
            write_json_safe(
                root / "receipts" / f"{job.id}.json",
                {"digest": "b" * 64, "history": [{"seconds": 0.1}], "eval_seconds": 2},
            )
        return []

    def inspect(root, source):
        return {p.stem: load(p) for p in (root / "receipts").glob("*.json")}, {}

    def export(root, dest, source, **kw):
        snapshots.append(len(started))
        return {"status": "COMPLETE", "reason": kw["reason"]}

    monkeypatch.setattr(campaign, "lanes", lane)
    monkeypatch.setattr(campaign, "inspect", inspect)
    monkeypatch.setattr(campaign, "export", export)
    from collections import namedtuple

    monkeypatch.setattr(campaign.shutil, "disk_usage", lambda p: namedtuple("Disk", "free")(100 << 30))
    monkeypatch.delenv("PLANTHIR_RESUME_INPUT", raising=False)
    monkeypatch.setenv("V91_PROGRESS_DIR", "")
    campaign.run(
        SOURCE, tmp_path / "live", tmp_path / "out", tmp_path / "input", campaign.time.time() + 35000
    )
    assert started == [j.id for j in JOBS] and snapshots == [20, 50, 80, 110]
