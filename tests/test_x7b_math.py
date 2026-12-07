from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytest

from anra_v5.elendril.representation import UTF8
from experiments.x7.objectives import _candidate_scores
from experiments.x7b.math import (
    X7B_OBJECTIVES, batched_candidate_scores, batched_prompt_candidate_scores,
    compute_x7b_objective_losses, measure_gradient_conflict,
    qualify_candidate_scoring,
)
try:
    from tests.test_x7_objectives import TinyTeacher
except ModuleNotFoundError:
    import importlib.util
    from pathlib import Path

    _spec = importlib.util.spec_from_file_location(
        "test_x7_objectives", Path(__file__).with_name("test_x7_objectives.py")
    )
    assert _spec is not None and _spec.loader is not None
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    TinyTeacher = _mod.TinyTeacher


def test_batched_candidate_likelihood_matches_serial_and_preserves_gradients():
    candidates = ["ANSWER:", "QUERY", "RETRIEVE:key"]
    model = TinyTeacher()
    actual = batched_candidate_scores(model, "prompt", candidates)
    assert len(model.calls) == 1
    reference_model = TinyTeacher()
    reference_model.load_state_dict(model.state_dict())
    reference = _candidate_scores(
        reference_model, {"prompt": "prompt"}, candidates, max_length=640
    )
    assert torch.allclose(actual, reference, atol=1e-6)
    grad = torch.autograd.grad(actual.sum(), model.context_bias)[0]
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_action_selection_scores_action_bytes_without_eos():
    model = TinyTeacher()
    batched_candidate_scores(
        model, "prompt", ["ANSWER:", "QUERY"], include_eos=False
    )
    # Neither unpadded candidate sequence contains EOS (padding is PAD, not EOS).
    assert all(UTF8.eos_id not in row.tolist() for row in model.calls[0])
    for row, last in zip(model.calls[0], (UTF8.encode("ANSWER:")[-1], UTF8.encode("QUERY")[-1])):
        populated = row[row.ne(UTF8.pad_id)]
        assert int(populated[-1]) == last


class AnalyticLM(nn.Module):
    """Independent fixed-distribution LM for exact continuation-mass checks."""
    def __init__(self):
        super().__init__()
        logits = torch.zeros(UTF8.manifest.vocabulary_size)
        logits[UTF8.encode(":")[0]] = 2.0
        logits[UTF8.encode("1")[0]] = 1.0
        self.logits = nn.Parameter(logits)

    def forward(self, token_ids, positions, attention_mask, **kwargs):
        lp = F.log_softmax(self.logits.float(), -1).view(1, 1, -1).expand(
            token_ids.size(0), token_ids.size(1), -1
        )
        return {"log_p_unified": lp}


def test_analytic_prefix_event_and_terminal_answer_mass_are_exact():
    model = AnalyticLM()
    scores = batched_candidate_scores(
        model, "P", ["ANSWER:", "ANSWER:1"], include_eos=[False, True]
    )
    logp = F.log_softmax(model.logits.detach(), -1)
    # Event mass for the operation prefix excludes payload and EOS; the full
    # terminal decision includes payload byte and EOS.
    prefix_ids = UTF8.encode("ANSWER:")
    answer_ids = (*UTF8.encode("ANSWER:1"), UTF8.eos_id)
    assert torch.allclose(scores[0], logp[torch.tensor(prefix_ids)].sum(), atol=1e-6)
    assert torch.allclose(scores[1], logp[torch.tensor(answer_ids)].sum(), atol=1e-6)
    assert scores[1] < scores[0]


def test_versioned_action_and_utility_losses_have_reversed_gradients():
    a = {
        "prompt": "rule A", "allowed_operations": ["QUERY", "ABSTN"],
        "private_gold": {"typed_target": "QUERY", "gold_op": "QUERY"},
    }
    first = compute_x7b_objective_losses(
        TinyTeacher(), [a], objective="action-choice-x7b-v1"
    )
    assert torch.isfinite(first["total_loss_t"])
    model = TinyTeacher()
    a["private_gold"]["action_q_values"] = {"QUERY": 0.0, "ABSTN": 4.0}
    second = compute_x7b_objective_losses(
        model, [a], objective="utility-choice-x7b-v1"
    )
    grad_second = torch.autograd.grad(second["aux_loss_t"], model.context_bias)[0]
    a["private_gold"]["action_q_values"] = {"QUERY": 4.0, "ABSTN": 0.0}
    model2 = TinyTeacher()
    model2.load_state_dict(model.state_dict())
    third = compute_x7b_objective_losses(
        model2, [a], objective="utility-choice-x7b-v1"
    )
    grad_third = torch.autograd.grad(third["aux_loss_t"], model2.context_bias)[0]
    assert torch.isfinite(grad_second).all() and grad_second.abs().sum() > 0
    assert torch.sum(grad_second * grad_third) < 0


def _pair_cases():
    a = {
        "case_id": "a", "pair_group_id": "g", "pair_relation": "decisive_flip",
        "prompt": "context A", "private_gold": {"typed_target": "X", "gold_op": "QUERY"},
    }
    b = {
        "case_id": "b", "pair_group_id": "g", "pair_relation": "decisive_flip",
        "prompt": "context B", "private_gold": {"typed_target": "Y", "gold_op": "ANSWER"},
    }
    return a, b


def test_five_pair_hypotheses_are_distinct_and_share_four_candidate_forward():
    assert set(("exactcf-x7b-v1", "fixed-margin-x7b-v1", "q-adaptive-margin-x7b-v1",
                "competence-gated-margin-x7b-v1", "delayed-gate-margin-control-x7b-v1")) <= set(X7B_OBJECTIVES)
    a, b = _pair_cases()
    a["private_gold"]["action_q_values"] = {"QUERY": 1.0, "ANSWER": 0.0}
    b["private_gold"]["action_q_values"] = {"QUERY": -1.0, "ANSWER": 2.0}
    outputs = {}
    for name in ("exactcf-x7b-v1", "fixed-margin-x7b-v1", "q-adaptive-margin-x7b-v1",
                 "competence-gated-margin-x7b-v1", "delayed-gate-margin-control-x7b-v1"):
        model = TinyTeacher()
        result = compute_x7b_objective_losses(model, [a, b], objective=name, gate_open=True)
        outputs[name] = result["aux_loss_t"]
        assert result["pair_count"] == 1 and torch.isfinite(result["total_loss_t"])
        aux_forward_calls = len(model.calls) - 1  # one shared CE pass plus pair candidate batch
        assert aux_forward_calls == 1
        assert torch.isfinite(torch.autograd.grad(result["aux_loss_t"], model.context_bias)[0]).all()
    assert len({round(float(x.detach()), 6) for x in outputs.values()}) >= 3


def test_noop_intervention_is_skipped_and_bad_decisive_alignment_fails_closed():
    a, b = _pair_cases()
    b["pair_relation"] = "distractor_invar"
    b["private_gold"]["typed_target"] = "X"
    result = compute_x7b_objective_losses(TinyTeacher(), [a, b], objective="fixed-margin-x7b-v1")
    assert result["pair_count"] == 0 and result["aux_loss"] == 0.0
    b["pair_relation"] = "decisive_flip"
    with pytest.raises(ValueError, match="identical target"):
        compute_x7b_objective_losses(TinyTeacher(), [a, b], objective="exactcf-x7b-v1")


def test_adaptive_gate_vs_fixed_and_delayed_control_and_gradient_conflict_metric():
    a, b = _pair_cases()
    model = TinyTeacher()
    fixed = compute_x7b_objective_losses(model, [a, b], objective="fixed-margin-x7b-v1")
    gated = compute_x7b_objective_losses(model, [a, b], objective="competence-gated-margin-x7b-v1")
    delayed_closed = compute_x7b_objective_losses(model, [a, b], objective="delayed-gate-margin-control-x7b-v1")
    delayed_open = compute_x7b_objective_losses(model, [a, b], objective="delayed-gate-margin-control-x7b-v1", gate_open=True)
    assert 0.0 <= gated["gate_value"] <= 1.0
    assert delayed_closed["aux_loss"] == 0.0
    assert torch.allclose(delayed_open["aux_loss_t"], fixed["aux_loss_t"])
    conflict = measure_gradient_conflict(TinyTeacher(), [a, b], objective="fixed-margin-x7b-v1")
    assert conflict["shared_batch"] and -1.0 <= conflict["cosine_similarity"] <= 1.0


def test_production_scorer_qualification_reports_fp16_requirement_and_timing():
    result = qualify_candidate_scoring(AnalyticLM(), "P", ["X", "YZ"])
    assert result["passed"] and result["speedup"] > 0 and result["candidate_count"] == 2
    fp16 = qualify_candidate_scoring(AnalyticLM(), "P", ["X"], fp16=True)
    assert fp16["reason"] == "CUDA_REQUIRED_FOR_FP16_QUALIFICATION"
