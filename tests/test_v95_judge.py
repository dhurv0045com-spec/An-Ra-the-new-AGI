import torch

from experiments.v95 import judge
from experiments.v95.donors import build
from experiments.v95.model import Executor


def job(track):
    return {
        "id": "test",
        "track": track,
        "seed": 1,
        "arm": "x9_fresh_sham_adamw",
        "updates": 0,
        "batch": 2,
        "tiny": True,
    }


def test_program_unsupported_coverage():
    model = Executor(modulus=7)
    stage0 = judge.preflight(model, job("program"), "cpu")
    assert not any(v["status"] in ("FAIL", "ADAPTER_ERROR") for v in stage0["verdicts"])
    stage1 = judge.measure(model, job("program"), "cpu")
    assert all(
        v["status"] == ("PASS" if v["test_id"] in ("I01", "E01") else "NOT_APPLICABLE")
        for v in stage1["verdicts"]
    )
    assert (
        next(v for v in stage0["verdicts"] if v["test_id"] == "D02")["status"] == "PASS"
    )


def test_donor_choice_scorer_and_preflight():
    torch.set_num_threads(1)
    model, _ = build("x9_fresh_sham_adamw", 1, "cpu", True)
    adapter = judge._adapter(model, job("donor"), "cpu")
    assert len(adapter._score_choices_fn(["test"], [["A", "B"]])[0]) == 2
    report = judge.preflight(model, job("donor"), "cpu")
    assert report["verdicts"]


def test_retention_preflight():
    from experiments.v95.retention import build as retention_build

    model, _ = retention_build("ab_op0_decision0", 1, "cpu", True)
    report = judge.preflight(model, job("retention"), "cpu")
    assert all(
        v["status"] == "PASS"
        for v in report["verdicts"]
        if v["test_id"] in ("H01", "A01", "A02")
    )
