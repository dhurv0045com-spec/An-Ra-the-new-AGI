from zipfile import ZipFile
import pytest
import torch
from experiments.echo.model import ARMS, Echo, infer_rates
from experiments.echo.world import stream, NOISY, VOLATILE, estimated, oracle, loss, adaptive
from experiments.echo.train import fit, config, key, atomic
from experiments.echo.campaign import plan, package, resume, assignments


def test_identification():
    rates = [NOISY, VOLATILE]
    stats = torch.tensor([[(1-2*h)**d*(1-2*e)**2 for d in [1,2]] for h,e in rates])
    assert stats[0,0] == stats[1,0] and stats[0,1] != stats[1,1]
    assert torch.allclose(infer_rates(stats),torch.tensor(rates),atol=1e-6)
    x,_ = stream(1, 5, 8, "cpu", "volatile")
    other = x.clone()
    other[:,3:,6:] ^= 1
    assert torch.equal(estimated(x)[:,3,:6],estimated(other)[:,3,:6])
    assert torch.equal(adaptive(x)[:,3,:6],adaptive(other)[:,3,:6])
    h,_ = VOLATILE
    assert torch.allclose(oracle(x,"volatile"), h+(1-2*h)*x.float())
    assert torch.isfinite(estimated(torch.zeros_like(x))).all()


@pytest.mark.parametrize("arm", ARMS)
def test_causal_symmetry_gradient_and_batch(arm):
    model = Echo(arm, 16)
    x, _ = stream(123, 4, 4, "cpu")
    t = x.flatten(1)
    y = model(t)
    assert y.shape == (4,64,1)
    assert torch.allclose(y,-model(1-t),atol=1e-6)
    assert torch.allclose(y[:1],model(t[:1]),atol=1e-6)
    assert torch.allclose(y[:, :39],model(t[:, :39]),atol=1e-6)
    loss(y,x).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_plan():
    jobs = plan()
    assert len({key(j) for j in jobs}) == len(jobs) == 72
    for lane_id in (0,1):
        lane = assignments(jobs,lane_id)
        assert len(lane)==36 and all(sum(j["arm"]==a for j in lane)==6 for a in ARMS)
    for i in range(0,len(jobs),6):
        block = jobs[i:i+6]
        assert {j["arm"] for j in block} == set(ARMS)
        assert len({(j["seed"],j["width"],j["curriculum"]) for j in block}) == 1


def test_resume_handoff_and_stage2(tmp_path):
    source = "a"*40
    jobs = [config(a,31,"test") for a in ("echo","local")]
    first = tmp_path/"first"
    first.mkdir()
    atomic(first/"plan.json",dict(source=source,jobs=jobs))
    full = fit(tmp_path/"control",jobs[0],source,"cpu")
    assert fit(first,jobs[0],source,"cpu",interrupt=2) is None
    fit(first,jobs[1],source,"cpu")
    assert package(first,jobs,source)["status"]=="PARTIAL"
    new = tmp_path/"continued"
    resume(first,new,source,jobs)
    resumed = fit(new,jobs[0],source,"cpu")
    assert resumed["weights"] == full["weights"]
    assert resumed["metrics"] == full["metrics"]
    atomic(new/"plan.json",dict(source=source,jobs=jobs))
    assert package(new,jobs,source)["status"]=="SCREEN_COMPLETE"
    with ZipFile(new/"ECHO_SUMMARY.zip") as z:
        assert not z.testzip()
        assert {"stage2.json","GAUNTLET_GPU_SCORECARD.md","GAUNTLET_GPU_SCORECARD.json"} <= set(z.namelist())
    with pytest.raises(ValueError):
        fit(new,jobs[0],"b"*40,"cpu")
