import subprocess
import sys

from experiments.avendi_y7 import tasks, plan, models


def test_preflight():
    p = tasks.preflight(7, families=12)
    assert p["passed"] is True


def test_registry_coverage():
    jobs = plan.registry()
    cov = plan.coverage(jobs)
    assert cov["complete"] is True
    assert cov["total_jobs"] == 87


def test_voi_oracle():
    assert tasks.validate_voi_oracle()["passed"] is True


def test_suffix_twins():
    twins = tasks.build_suffix_twins(7, 4, "dev")
    assert all(t["certified"] for t in twins)


def test_state_reset():
    cases = tasks.build_state_reset_cases(7, 4, "dev")
    assert all(len(c["forks"]) == 4 * max(0, c["depth"] - 1) for c in cases)


def test_model_smoke():
    assert models.u0000_smoke_all_y7_models("cpu")["passed"] is True


def test_cli_preflight():
    r = subprocess.run([sys.executable, "-m", "experiments.avendi_y7.module", "--preflight"], capture_output=True, text=True)
    assert r.returncode == 0
