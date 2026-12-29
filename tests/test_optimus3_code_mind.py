"""Unit & integration tests for ANRQ · Optimus-3 Faculty 3 (`PythonCodeMind`)."""

from __future__ import annotations

import torch

from experiments.optimus3.code_mind import (
    PythonCodeMind,
    build_faculty_eval_summary,
    evaluate_code_mind_benchmark,
)
from experiments.optimus3.python_sandbox import (
    execute_python_candidate,
    validate_ast_safe,
    verify_sandbox_security,
)
from experiments.optimus3.world_python_tasks import (
    assert_strict_task_integrity,
    get_all_python_tasks,
)


def test_sandbox_security_blocks_all_unsafe_constructs() -> None:
    probes = verify_sandbox_security()
    assert probes and all(probes.values()), f"Sandbox security probe failed: {probes}"

    for bad_code in (
        "import os\ndef f(x): return x",
        "from sys import exit\ndef f(x): return x",
        "def f(x): return __import__('os').listdir('.')",
        "def f(x): return open('secret.txt').read()",
        "def f(x): return (1).__class__.__base__",
    ):
        ok, reason = validate_ast_safe(bad_code)
        assert not ok and reason, f"Expected AST rejection for {bad_code!r}"

    inf_res = execute_python_candidate(
        "def f(x):\n    while True:\n        x = x + 1\n    return x\n",
        "f",
        [(0,)],
        step_limit=200,
    )
    assert len(inf_res) == 1
    assert not inf_res[0]["ok"]
    assert inf_res[0]["error_type"] == "StepLimitExceeded"


def test_real_python_execution_and_traceback_capture() -> None:
    code = "def avg(xs):\n    return sum(xs) / len(xs)\n"
    res = execute_python_candidate(code, "avg", [([2, 4, 6],), ([],)], step_limit=500)
    assert res[0]["ok"] is True and res[0]["output"] == 4.0
    assert res[1]["ok"] is False and res[1]["error_type"] == "ZeroDivisionError"

    idx_code = "def first_item(xs):\n    return xs[0]\n"
    idx_res = execute_python_candidate(idx_code, "first_item", [([],)], step_limit=500)
    assert idx_res[0]["ok"] is False and idx_res[0]["error_type"] == "IndexError"


def test_python_task_integrity_strict_disjoint_splits() -> None:
    stages = get_all_python_tasks()
    assert set(stages.keys()) == {"C1", "C2", "C3", "C4"}
    assert_strict_task_integrity([t for vs in stages.values() for t in vs])
    assert len(stages["C1"]) == 12
    assert len(stages["C2"]) == 12
    assert len(stages["C3"]) == 16
    assert len(stages["C4"]) == 12


def test_code_mind_full_cpu_curriculum_debug_and_library_transfer() -> None:
    res = evaluate_code_mind_benchmark([701], torch.device("cpu"))
    assert res["sandbox_security_blocks_verified"] is True
    assert res["c1_hidden_pass_rate"] >= 0.90, f"C1 failed: {res['c1_hidden_pass_rate']}"
    assert res["c2_hidden_pass_rate"] >= 0.85, f"C2 failed: {res['c2_hidden_pass_rate']}"
    assert res["c3_debug_hidden_pass_rate"] >= 0.80, f"C3 debug failed: {res['c3_debug_hidden_pass_rate']}"
    assert res["c3_debug_hidden_pass_rate"] >= res["c3_blind_debug_hidden_pass_rate"] + 0.10
    assert res["c4_transfer_with_library_pass_rate"] >= 0.75
    assert (res["c4_transfer_with_library_pass_rate"] - res["c4_no_library_control_pass_rate"]) >= 0.25
    assert res["retention_c1_c2_after_c4"] >= 0.98
    assert res["max_logit_drift_c1_c2"] == 0.0
    assert res["library_helpers_promoted_mean"] >= 8.0

    summary = build_faculty_eval_summary(res)
    assert summary.faculty_id == "python_code_mind"
    assert summary.seeds == [701]


def test_code_mind_library_json_roundtrip(tmp_path) -> None:
    mind = PythonCodeMind(device=torch.device("cpu"), seed=19)
    code = "def helper_evens(xs):\n    return [x for x in xs if x % 2 == 0]\n"
    mind.promote_to_library(
        name="lib_evens",
        code_str=code,
        in_type="list[int]",
        out_type="list[int]",
        parents=["filter_evens"],
        depth=1,
        verified_score=1.0,
    )
    lib_path = tmp_path / "lib.json"
    mind.save_library(lib_path)

    restored = PythonCodeMind(device=torch.device("cpu"), seed=19)
    restored.load_library(lib_path)
    out = execute_python_candidate(
        "def solve(xs):\n    return lib_evens(xs)\n",
        "solve",
        [([1, 2, 3, 4, 5, 6],)],
        helpers=restored.compiled_helpers,
    )
    assert out[0]["ok"] is True and out[0]["output"] == [2, 4, 6]
