import json
from pathlib import Path
import time

import pytest
import torch

from experiments.x7b import evaluation
from experiments.x7b.design import crosswalk, gate, registry
from experiments.x7b.worker import run_job


def test_every_registered_gate_reaches_terminal_with_positive_or_flat_learning():
    jobs = registry()
    assert len(crosswalk()) == len({r["original_job_id"] for r in crosswalk()}) == 205
    for success in (True, False):
        done, gated = {}, {}
        for _ in range(12):
            for j in jobs:
                if j.id in done or j.id in gated:
                    continue
                reason = gate(j, done)
                if reason.startswith("GATED_"):
                    gated[j.id] = reason
                elif not reason:
                    delta = .1 if success else 0
                    if success and ("exactcf-x7b" in j.id or j.arm=="D-GRAFT+"):
                        delta += .1
                    done[j.id] = dict(initial_score=.1, score=.1+delta)
        assert set(done) | set(gated) == {j.id for j in jobs}
        independent = [j for j in jobs if j.scale=="S50" and j.stage=="S5"]
        assert len(independent)==9
        assert all((j.id in done)==success for j in independent)


def test_resume_at_interrupted_evaluation_preserves_exact_cpu_weights(tmp_path, monkeypatch):
    spec=dict(stage="S2",arm="pure-ce",arch="P-Ref+",recipe="broad_fresh",objective="pure-ce",
              scale="tiny",seed=7,source="fixture",updates=2,dev_seed=82071,dev_parents_per_family=1,
              effective_batch=2,microbatch=2,lr=.0001,parent="",parent_sha256="")
    def run(root):
        return run_job(spec,"check",root,[],"cpu",time.time()+180,None,None,smoke=True)
    assert run(tmp_path/"control")=="COMPLETE"
    original=evaluation.evaluate_resumable
    def interrupt(*args,**kwargs):
        if kwargs["step"]==2:
            raise TimeoutError("simulated interruption before final evaluation")
        return original(*args,**kwargs)
    monkeypatch.setattr(evaluation,"evaluate_resumable",interrupt)
    root=tmp_path/"resume"
    assert run(root)=="DEFERRED_TIME"
    assert not (root/"check"/"receipt.json").exists()
    monkeypatch.setattr(evaluation,"evaluate_resumable",original)
    assert run(root)=="COMPLETE"
    def load(root):
        folder=root/"check"
        receipt=json.loads((folder/"receipt.json").read_text())
        assert receipt["state"]["successful"]==2
        return torch.load(folder/(receipt["checkpoint"]+".pt"),map_location="cpu",weights_only=True)["model"]
    a,b=load(tmp_path/"control"),load(root)
    assert a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)


def test_calibration_preflight_uses_full_precision_and_runs_first(tmp_path):
    from experiments.x7b.admission import profile_assignments, qualify_configuration
    from experiments.x7b.worker import use_fp16_objective

    job = profile_assignments()[0]
    assert job.objective == "verify-calib-v2"
    assert not use_fp16_objective(torch.device("cuda:0"), job.objective)
    assert use_fp16_objective(torch.device("cuda:0"), "pure-ce")
    assert qualify_configuration(job, "cpu", tmp_path, tiny=True)["successful_updates"] == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA autocast backend required")
def test_calibration_worker_completes_under_cuda_mixed_precision_policy(tmp_path):
    from experiments.x7b.admission import profile_assignments, qualify_configuration

    job = profile_assignments()[0]
    assert qualify_configuration(job, "cuda:0", tmp_path, tiny=True)["successful_updates"] == 2
