import torch

from anra_v5.elendril.representation import UTF8
from experiments.x6.models import build_x6_model
from experiments.x6.tasks import make_case
from experiments.x7.interventions import (
    _decision_hidden,
    _packed_prompt,
    _swap_internal_decision,
    evaluate_frozen_depth_transitions,
    evaluate_representation_swaps,
    probe_x6_checkpoint_compatibility,
    teacher_forced_generation_parity,
)
from experiments.x7.models import build_x7_model


def test_representation_swap_changes_internal_state_without_changing_input():
    model = build_x7_model("C-READ+", "tiny").eval()
    recipient = "TYPE=TEST ; ASK=alpha"
    donor = "TYPE=TEST ; ASK=beta"
    ids, pos, mask = _packed_prompt(model, recipient, "cpu")
    donor_hidden = _decision_hidden(model, donor, "cpu")
    before = model(
        ids, pos, mask, prompt_end_positions=torch.tensor([ids.shape[1] - 1])
    )["log_p_unified"]
    input_copy = ids.clone()
    with _swap_internal_decision(model, donor_hidden, "donor"):
        after = model(
            ids, pos, mask, prompt_end_positions=torch.tensor([ids.shape[1] - 1])
        )["log_p_unified"]
    assert torch.equal(ids, input_copy)
    assert (before - after).abs().max().item() > 1e-8


def test_internal_swap_report_has_matched_null_and_magnitude_sham():
    model = build_x7_model("C-READ+", "tiny")
    recipient = make_case(
        "C01_NOVEL_OP_INDUCTION", motif_id=0, instance_index=10, split="dev"
    )
    donor = make_case(
        "C01_NOVEL_OP_INDUCTION", motif_id=1, instance_index=11, split="dev"
    )
    report = evaluate_representation_swaps(model, [recipient], [donor], max_cases=1)
    assert set(report["conditions"]) == {
        "intact",
        "same",
        "donor",
        "null",
        "magnitude_sham",
    }
    assert report["conditions"]["same"]["identical_to_intact"]
    assert report["magnitude_control_included"] and report["weights_frozen"]


def test_frozen_depth_transitions_are_counted_without_weight_changes():
    model = build_x7_model("C-DEPTH+", "tiny")
    panel = [
        make_case("C02_FST_RULE_COMPOSITION", motif_id=0, instance_index=i, split="dev")
        for i in range(10)
    ]
    report = evaluate_frozen_depth_transitions(model, panel)
    assert report["steps"] == [0, 1, 2, 4, 8]
    assert report["weights_unchanged"]
    for transition in report["transitions"].values():
        assert transition["wrong_to_right"] + transition["right_to_wrong"] + transition[
            "unchanged_correct"
        ] + transition["unchanged_wrong"] == len(panel)


def test_teacher_forced_probability_matches_generated_eos_probability():
    model = build_x7_model("P-Ref+", "tiny")
    with torch.no_grad():
        model.lm_bias[UTF8.eos_id] = 100.0
    report = teacher_forced_generation_parity(model, ["simple prompt"], max_new_bytes=2)
    assert report["all_match"]
    assert report["rows"][0]["target_tokens"] == 1


def test_x6_donor_state_dict_transfers_into_x7_and_preserves_new_head():
    source = build_x6_model("D-GRAFT", "tiny", seed=19)
    target = build_x7_model("D-GRAFT+", "tiny", seed=19)
    with torch.no_grad():
        source.donor_proj.weight.fill_(0.025)
    report = probe_x6_checkpoint_compatibility(target, source.state_dict())
    assert report["compatible"]
    assert "donor_proj.weight -> _x7_donor.weight" not in report.get("error", "")
    assert torch.allclose(target._x7_donor.weight, source.donor_proj.weight)
    assert not report["new_graft_head_preserved"]
