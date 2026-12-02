import pytest
from public_machine import example
from mechanism_followup import feasible_answers


def test_unknown_public_edge_branches_and_later_facts_constrain():
    prefix = [v for state in range(65, 81) for v in (state, 102, 72, 47)]
    # Unknown first edge leaves every state possible. The public second edge
    # maps each possibility to 72, making the final answer uniquely verified.
    assert feasible_answers(prefix + [63, 75, 101]) == set(range(65, 81))
    assert feasible_answers(prefix + [63, 75, 101, 102]) == {72}


def test_conflicting_public_transitions_fail_closed():
    with pytest.raises(ValueError, match="conflicting public evidence"):
        feasible_answers([65, 101, 66, 47, 65, 101, 67, 47, 63, 65, 101])


@pytest.mark.parametrize("family", ["automata", "register", "pointer", "prose"])
def test_public_verifier_contains_answer_across_views_and_witness_policies(family):
    for depth in (2, 32):
        for renderer in (0, 1, 2, 3):
            for policy in ("none", "twin"):
                row = example(family, "transfer", 8123456, 5, depth, "composition",
                              renderer=renderer, policy=policy)
                assert row["target"] in feasible_answers(row["input_ids"])
