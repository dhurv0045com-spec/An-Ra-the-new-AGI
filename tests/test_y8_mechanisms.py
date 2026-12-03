import pytest

from experiments.avendi_y8.mechanisms import (
    ARM_IDS, executive_reference, information_reference, memory_reference,
    reader_reference, run_job, sequential_information_dp,
)


def test_all_registered_reference_jobs_are_bounded_and_callable():
    refs = [x for x in ARM_IDS if x.endswith(".reference")]
    assert len(refs) == 4
    for arm in refs:
        result = run_job(arm, 13, "cpu", True)
        assert result["passed"] is True
        assert result["reference"] is True


def test_trainable_mechanisms_take_real_optimizer_steps():
    for arm in ("y8.reader.relation_binding", "y8.reader.oracle_spans_learned_links",
                "y8.executive.teacher_state", "y8.executive.generated_state",
                "y8.memory.learned_retrieval", "y8.information.learned_sequential"):
        result = run_job(arm, 13, "cpu", True, steps=1)
        assert result["trained"] is True
        assert result["result"]["updates"] == 1
        assert result["result"]["train"][0]["grad_norm"] > 0
        if arm.startswith("y8.reader."):
            ev = result["result"]["crossed_evaluation"]
            assert ev["total_cases"] == 32
            assert len(ev["cells"]) == 4
            assert all(x["cases"] == 8 for x in ev["cells"].values())


def test_reader_uses_public_prompt_and_walks_relationships():
    prompt = "FACTS: A0 -> A1; A1 -> A2; QUERY=A0"
    got = reader_reference(prompt)
    assert got["answer"] == "A2"
    assert got["walk"]["steps"] == 2


def test_memory_erases_real_slot_and_live_rows_override_memory():
    got = memory_reference([("A0", "A1")], [("A0", "OLD"), ("A1", "A2"), ("B0", "B1")],
                           "A0", forget=("A1",), edits=(("A0", "EDIT"),))
    assert got["answer"] == "A1"
    assert "A1" not in got["memory_rows"]
    assert got["retrieved"]["A0"] == "A1"
    assert got["memory_rows"]["A0"] == "EDIT"


def test_memory_capacity_and_cycle_are_explicit():
    got = memory_reference([], [("A0", "A1"), ("B0", "B1")], "A0", capacity=1)
    assert got["evicted"] == ["A0"]
    cyclic = memory_reference([], [("A0", "A1"), ("A1", "A0")], "A0")
    assert cyclic["walk"]["status"] == "cycle"
    assert cyclic["answer"] is None


def test_information_reference_handles_nonuniform_priors_and_continuous_inputs():
    got = information_reference(cost=0.17, reliability=0.73, prior=(0.6, 0.3, 0.1))
    assert got["optimal_action"] in {"ANSWER", "QUERY", "ABSTAIN"}
    assert 0 <= got["optimal_value"] <= 1
    assert got["posterior"]


def test_sequential_information_dp_replans_across_two_distinct_channels():
    channels = (
        {"cost": .12, "likelihood": [[.8,.1,.1],[.1,.8,.1],[.1,.1,.8]]},
        {"cost": .07, "likelihood": [[.7,.2,.1],[.1,.7,.2],[.2,.1,.7]]},
    )
    result = sequential_information_dp((1/3,1/3,1/3), channels, horizon=2)
    assert result["plan"]["action"] == "QUERY"
    assert result["plan"]["channel"] in (0, 1)
    assert result["optimal_value"] > 1/3
    assert len(result["plan"]["branches"]) == 3


def test_unknown_arm_and_invalid_device_are_rejected():
    with pytest.raises(ValueError):
        run_job("y8.reader.unknown", 1)
    with pytest.raises(ValueError):
        run_job(ARM_IDS[0], 1, "not-a-device")
