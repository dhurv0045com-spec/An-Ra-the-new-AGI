from pathlib import Path
from zipfile import ZipFile, ZIP_STORED
import time

import pytest
import torch

from experiments.v9.campaign import admit, hardware, locate, qualify
from experiments.v9.delivery import bind, confirmation, export, inspect, restore
from experiments.v9.plan import BY_ID, JOBS, PARTS, scope
from experiments.v9.train import create, fit, identity, load, verified_slot, batch_loss
from experiments.v9.data import training
from experiments.v9.worker import record

CPU = torch.device("cpu")
SOURCE = "a"*40


@pytest.fixture(scope="module", autouse=True)
def bounded():
    n = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(n)


def test_protocol_and_source_controls(tmp_path, monkeypatch):
    assert len(BY_ID) == 110
    assert [len(scope(p)) for p in PARTS] == [35, 35, 20, 20]
    assert len(qualify()) == 4
    assert len({j.signature for j in JOBS}) == 22
    assert len([j for j in JOBS if j.nominee]) == 10
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError):
        hardware()
    assert locate("A1", tmp_path) is None
    with pytest.raises(FileNotFoundError):
        locate("A2", tmp_path)
    with pytest.raises(ValueError):
        confirmation(tmp_path, {}, SOURCE, True)
    pending = scope("A1")
    mock = {j.signature: dict(p90=1, eval_seconds=1) for j in pending}
    plan = admit(tmp_path, tmp_path/"session", SOURCE, pending, {}, mock, time.time()+60, tmp_path)
    assert not plan["admitted_job_ids"]


def test_detach_only_blocks_stopping_gradient():
    gradients = {}
    for j in JOBS[:3]:
        model = create(j, "tiny", CPU)
        loss, _ = batch_loss(j, model, *training(j.seed, 0, j.schedule), CPU)
        loss.backward()
        gradients[j.mode] = model.core.embedding.weight.grad.clone()
    torch.testing.assert_close(gradients["remove"], gradients["detach"], rtol=0, atol=0)
    assert not torch.equal(gradients["old"], gradients["detach"])


@pytest.mark.parametrize("job", [JOBS[0], JOBS[12], JOBS[-1]], ids=lambda j:j.id)
def test_exact_resume_and_fallback(tmp_path, job):
    control, trace = fit(job, tmp_path/"reference", SOURCE, CPU, tiny=True)
    folder = tmp_path/"interrupted"
    assert fit(job, folder, SOURCE, CPU, tiny=True, stop_after=1) is None
    restored, hist = fit(job, folder, SOURCE, CPU, tiny=True)
    for key, value in control.state_dict().items():
        assert torch.equal(value, restored.state_dict()[key]), key
    assert [r["loss"] for r in hist] == [r["loss"] for r in trace]
    with pytest.raises(RuntimeError):
        fit(job, folder, "b"*40, CPU, tiny=True)
    newest = verified_slot(folder, identity(job, SOURCE, True))
    (newest/"state.pt").write_bytes(b"broken")
    fallback, _ = fit(job, folder, SOURCE, CPU, tiny=True)
    assert all(torch.equal(v, fallback.state_dict()[k]) for k,v in control.state_dict().items())


def test_partial_zip_restore_and_rejection(tmp_path):
    root, out = tmp_path/"state", tmp_path/"delivery"
    bind(root, SOURCE, True)
    first, second = scope("A1")[:2]
    record(first, root, SOURCE, CPU, tiny=True)
    fit(second, root/"jobs"/second.id, SOURCE, CPU, tiny=True, stop_after=1)
    status = export(root, out, "A1", SOURCE, tiny=True)
    assert status["status"] == "PARTIAL" and not status["study_complete"]
    archive = out/"ELENDRIL_V9A1_FULL.zip"
    with ZipFile(archive) as z:
        assert all(m.compress_type == ZIP_STORED for m in z.infolist() if m.filename.endswith(".pt"))
    with pytest.raises(ValueError):
        restore(archive, tmp_path/"wrong", "A2", SOURCE, True)
    with pytest.raises(ValueError):
        restore(archive, tmp_path/"protocol", "A1", "c"*40, True)
    recovered = tmp_path/"recovered"
    restore(archive, recovered, "A1", SOURCE, True)
    record(second, recovered, SOURCE, CPU, tiny=True)
    receipts, _ = inspect(recovered, "A1", SOURCE, True)
    assert len(receipts) == 2
    invalid = tmp_path/"broken_FULL.zip"
    invalid.write_bytes(archive.read_bytes()[:-10])
    from zipfile import BadZipFile
    with pytest.raises((BadZipFile, ValueError)):
        restore(invalid, tmp_path/"failed", "A1", SOURCE, True)
    assert not (tmp_path/"failed").exists()



def test_every_signature_has_real_gradients():
    for j in {j.signature: j for j in JOBS}.values():
        model = create(j, "tiny", CPU)
        loss, _ = batch_loss(j, model, *training(j.seed, 0, j.schedule), CPU)
        loss.backward()
        grad = model.core.embedding.weight.grad
        assert torch.isfinite(loss) and grad.norm().isfinite() and grad.norm() > 0, j.id


def test_profile_reloads_and_does_not_count(tmp_path):
    j = JOBS[-1]
    rec = record(j, tmp_path, SOURCE, CPU, tiny=True, profile=True)
    assert rec["reload_verified"] and rec["profile"]
    from experiments.v9.worker import check_record
    with pytest.raises(ValueError):
        check_record(j, rec, SOURCE, True)


def test_full_size_challenges_and_units():
    from experiments.v9.evaluation import random_offers, challenges
    from experiments.v9.readout import factor
    from experiments.x9.models import build_x9_backbone_spec
    grid, demos = challenges(False)
    assert len(grid) == 12 and len(demos) == 480
    assert max(len(d[3].encode())+2 for d in demos) <= build_x9_backbone_spec("S20").context_length
    offers = random_offers(False)
    assert len({r["world"] for r in offers}) == 320
    for r in offers:
        p = r["prompt"]
        masked, price = factor(p)
        alt = p.split("costs ")[0] + f"costs {price} cents. Decide."
        assert factor(alt) == (masked, price)



def test_budgeted_lane_assignment_and_failure(tmp_path, monkeypatch):
    from experiments.v9.campaign import lanes, IndependentWorkerScheduler
    import shutil
    from types import SimpleNamespace
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=100<<30))
    jobs = scope("A1")
    timing = {j.signature: dict(p90=.5, eval_seconds=5) for j in jobs}
    timing[jobs[0].signature]["p90"] = 3
    plan = admit(tmp_path, tmp_path/"plan", SOURCE, jobs, {}, timing, time.time()+30000, tmp_path)
    assert plan["admitted_job_ids"] == [j.id for j in jobs]

    def capture(self, workers):
        assert {w.env["CUDA_VISIBLE_DEVICES"] for w in workers} == {"3", "7"}
        assigned = [i for w in workers for i in w.command if i in BY_ID]
        assert sorted(assigned) == sorted(plan["admitted_job_ids"])
        assert jobs[2].id in workers[1].command
        return {"workers":[dict(exit_code=0), dict(exit_code=-1, stderr_tail="timeout")]}

    monkeypatch.setattr(IndependentWorkerScheduler, "run", capture)
    assert lanes("train", tmp_path, tmp_path, SOURCE, ["3","7"], time.time()+60, jobs, plan) == ["timeout"]


def test_combined_checkpoint_and_final_weight_recovery(tmp_path, monkeypatch):
    from experiments.v9.combined import sequence, FULL, locate as find_full, start
    from experiments.v9.worker import weight_path
    monkeypatch.delenv("PLANTHIR_RESUME_INPUT", raising=False)
    monkeypatch.setenv("V9_PROGRESS_DIR", str(tmp_path/"progress"))
    first, second = scope("A1")[:2]
    reference, history = fit(second, tmp_path/"control", SOURCE, CPU, tiny=True)

    def interrupt(part, source, root, dest, inputs, deadline, *, combined):
        bind(root, source, True)
        record(first, root, source, CPU, tiny=True, combined=True)
        assert fit(second, root/"jobs"/second.id, source, CPU, tiny=True, stop_after=1) is None
        return export(root, dest, part, source, tiny=True, combined=combined)

    out = tmp_path/"out"
    result = sequence(SOURCE, tmp_path/"work", out, tmp_path/"empty", 0, interrupt, tiny=True)
    assert result["status"] == "PARTIAL" and list(result["active_slots"]) == [second.id]
    assert (tmp_path/"progress"/f"{first.id}.json").is_file()
    with ZipFile(out/FULL) as archive:
        states = [p for p in archive.namelist() if p.endswith("state.pt")]
        assert len(states) == 1 and second.id in states[0]
    fresh = tmp_path/"recovered"
    assert start(fresh, SOURCE, tmp_path/"new", out, True) == 0
    frozen = torch.load(weight_path(fresh, first), map_location="cpu", weights_only=True)
    assert frozen["spec"] == identity(first, SOURCE, True)
    rec = record(second, fresh, SOURCE, CPU, tiny=True, combined=True)
    assert [r["loss"] for r in rec["history"]] == [r["loss"] for r in history]
    recovered = torch.load(weight_path(fresh, second), map_location="cpu", weights_only=True)
    assert all(torch.equal(t, recovered["model"][k]) for k,t in reference.state_dict().items())
    weight_path(fresh, first).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="changed final weights"):
        inspect(fresh, "A1", SOURCE, True, combined=True)
    other = tmp_path/"other"
    other.mkdir()
    (other/"ELENDRIL_V9A1_FULL.zip").touch()
    with pytest.raises(ValueError, match="silent restart"):
        find_full(other, tmp_path/"new")
    (other/FULL).touch()
    with pytest.raises(ValueError, match="Multiple"):
        find_full(tmp_path, tmp_path/"new")


def test_combined_dry_budget_exports_no_jobs(tmp_path, monkeypatch):
    from experiments.v9 import campaign
    from experiments.v9.combined import sequence, FULL
    monkeypatch.delenv("PLANTHIR_RESUME_INPUT", raising=False)
    monkeypatch.setattr(campaign, "hardware", lambda: ["0", "1"])
    monkeypatch.setattr(campaign, "lanes", lambda *a: pytest.fail("Expired launch"))
    dest = tmp_path/"out"
    result = sequence(SOURCE, tmp_path/"run", dest, tmp_path/"input", 0, campaign.run)
    assert result["status"] == "PARTIAL" and len(result["pending"]) == 110
    assert result["part"] == "A1" and result["delivery_verified"] and (dest/FULL).is_file()
