from __future__ import annotations

import torch
import torch.nn as nn

from anra_v5.elendril.representation import UTF8
from experiments.x7.objectives import (
    bellman_action_values,
    compute_x7_objective_losses,
    teacher_forced_pair_scores,
)


class TinyTeacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(UTF8.manifest.vocabulary_size))
        self.action = nn.Parameter(torch.zeros(19))
        self.uncert = nn.Parameter(torch.tensor(0.0))
        self.mem = nn.Parameter(torch.ones(1))
        self.context_bias = nn.Parameter(
            torch.randn(2, UTF8.manifest.vocabulary_size) * 0.01
        )
        self.calls = []
        self.generated = {}
        self.bounds = None

    def forward(
        self,
        toks,
        pos,
        attn,
        *,
        prompt_end_positions=None,
        persistent_state=None,
        use_persistent_state=False,
        **kwargs,
    ):
        self.calls.append(toks.detach().clone())
        logits = self.bias.view(1, 1, -1).expand(toks.size(0), toks.size(1), -1)
        if prompt_end_positions is not None:
            row = torch.arange(toks.size(0), device=toks.device)
            key = toks[row, (prompt_end_positions - 1).clamp_min(0)] % 2
            logits = logits + self.context_bias[key].unsqueeze(1)
        logits = logits + (toks.float().unsqueeze(-1) * self.mem.view(1, 1, 1) * 1e-4)
        if use_persistent_state and persistent_state is not None:
            logits = logits.clone()
            logits[..., 4] = logits[..., 4] + persistent_state.reshape(
                toks.size(0), -1
            ).mean(-1, keepdim=True)
        state = toks.float().sum(-1, keepdim=True) * self.mem
        if persistent_state is not None:
            state = state + persistent_state
        return {
            "log_p_unified": torch.log_softmax(logits, -1),
            "action_logits": self.action.unsqueeze(0).expand(toks.size(0), -1),
            "uncertainties": torch.sigmoid(self.uncert).expand(toks.size(0), 2),
            "next_persistent_state_grad": state,
        }

    def generate_bytes_batch(self, prompts, *, max_new_bytes_list=None, **kwargs):
        self.bounds = list(max_new_bytes_list)
        return [{"text": self.generated.get(prompt, "ANSWER:1")} for prompt in prompts]


def _case(i, prompt, target, relation=""):
    return {
        "case_id": f"c{i}",
        "pair_group_id": "g",
        "pair_relation": relation,
        "prompt": prompt,
        "private_gold": {"typed_target": target},
    }


def test_pair_scoring_runs_four_real_teacher_forced_sequences():
    m = TinyTeacher()
    a, b = (
        _case(0, "P=A", "ANSWER:1"),
        _case(1, "P=LONGER", "QUERY", "relevant_intervention"),
    )
    scores = teacher_forced_pair_scores(m, a, b)
    assert set(scores) == {"log_p_aa", "log_p_ab", "log_p_bb", "log_p_ba"}
    assert len(m.calls) == 4
    # Both prompts are explicitly represented in multiple independent forward calls.
    decoded = [
        UTF8.decode_lossy(row[0].tolist(), strip_special=True)[0] for row in m.calls
    ]
    assert any("P=A" in s for s in decoded) and any("P=LONGER" in s for s in decoded)
    assert all(v.ndim == 0 and torch.isfinite(v) for v in scores.values())


def test_ce_controls_and_pair_objectives_have_finite_gradients():
    cases = [
        _case(0, "P=A", "ANSWER:1"),
        _case(1, "P=B", "ANSWER:2", "relevant_intervention"),
    ]
    m = TinyTeacher()
    token = compute_x7_objective_losses(
        m, cases, objective="pure-ce", reduction="token"
    )
    example = compute_x7_objective_losses(
        m, cases, objective="pure-ce", reduction="example"
    )
    assert token["aux_loss"] == example["aux_loss"] == 0
    assert torch.isfinite(token["total_loss_t"]) and torch.isfinite(
        example["total_loss_t"]
    )
    pair = compute_x7_objective_losses(m, cases, objective="pairmargin-v2")
    diag = compute_x7_objective_losses(m, cases, objective="intervention-diagnostic")
    for out in (pair, diag):
        assert out["pair_count"] == 1
        assert torch.isfinite(out["total_loss_t"])
        m.zero_grad(set_to_none=True)
        out["total_loss_t"].backward()
        assert m.bias.grad is not None and torch.isfinite(m.bias.grad).all()
        assert m.bias.grad.abs().sum() > 0


def test_unknown_relation_is_not_silently_counted_as_intervention():
    m = TinyTeacher()
    out = compute_x7_objective_losses(
        m,
        [_case(0, "A", "X"), _case(1, "B", "Y", "unknown")],
        objective="intervention-diagnostic",
    )
    assert out["pair_count"] == 0 and out["aux_loss"] == 0


def _scored(m, cases, objective, **kwargs):
    out = compute_x7_objective_losses(m, cases, objective=objective, **kwargs)
    assert torch.isfinite(out["total_loss_t"])
    m.zero_grad(set_to_none=True)
    out["total_loss_t"].backward()
    assert m.bias.grad is not None and torch.isfinite(m.bias.grad).all()
    return out


def test_all_pair_sequence_objective_versions_have_real_gradients():
    a = _case(0, "P=A", "ANSWER:1")
    b = _case(1, "P=B", "ANSWER:2", "decisive_flip")
    b["pair_group_id"] = a["pair_group_id"]
    for objective in (
        "exactcf-v2",
        "pairmargin-v2",
        "compositional-credit-v1",
        "intervention-diagnostic",
    ):
        out = _scored(TinyTeacher(), [a, b], objective)
        assert out["pair_count"] == 1


def test_pairmargin_direct_gradient_reverses_when_pair_labels_reverse():
    a = _case(0, "P=A", "ANSWER:1")
    b = _case(1, "P=B", "ANSWER:2", "decisive_flip")
    b["pair_group_id"] = a["pair_group_id"]
    m = TinyTeacher()
    loss_ab = compute_x7_objective_losses(m, [a, b], objective="pairmargin-v2")[
        "aux_loss_t"
    ]
    grad_ab = torch.autograd.grad(loss_ab, m.context_bias, retain_graph=False)[0]
    b_rev = {**b, "private_gold": {**b["private_gold"], "typed_target": "ANSWER:1"}}
    a_rev = {**a, "private_gold": {**a["private_gold"], "typed_target": "ANSWER:2"}}
    loss_ba = compute_x7_objective_losses(m, [a_rev, b_rev], objective="pairmargin-v2")[
        "aux_loss_t"
    ]
    grad_ba = torch.autograd.grad(loss_ba, m.context_bias)[0]
    assert grad_ab.abs().sum() > 0 and grad_ba.abs().sum() > 0
    assert torch.sum(grad_ab * grad_ba) < 0


def test_action_grammar_ecco_and_difficulty_controls_have_explicit_supervision():
    a = _case(0, "P=A", "ANSWER:1")
    a["private_gold"].update(
        gold_op="ANSWER",
        diagnostic_checked=True,
        diagnosed_error_span=[0, 7],
        action_utility={"ANSWER": 1.0, "ABSTAIN": 0.0, "QUERY": -1.0},
    )
    a["allowed_operations"] = ["ANSWER", "ABSTAIN", "QUERY"]
    b = _case(1, "P=B", "QUERY", "decisive_flip")
    b.update(
        pair_group_id=a["pair_group_id"],
        allowed_operations=["ANSWER", "ABSTAIN", "QUERY"],
    )
    b["private_gold"].update(
        gold_op="QUERY",
        diagnostic_checked=True,
        action_utility={"ANSWER": 0.0, "ABSTAIN": 0.0, "QUERY": 1.0},
    )
    for objective in (
        "grammar-ce-v2",
        "ecco-v2",
        "difficulty-weighted-control",
        "step-utility-v2",
    ):
        out = _scored(TinyTeacher(), [a, b], objective)
        assert out["pair_count"] > 0
    b["episode_id"], b["episode_step"] = "ep", 1
    a["episode_id"], a["episode_step"] = "ep", 0
    a["episode_kind"] = b["episode_kind"] = "persistent_memory"
    out = _scored(TinyTeacher(), [a, b], "persist-mem-v2")
    assert out["episode_rows"] == 2


def test_action_margin_adaptive_margin_and_autoregressive_calibration():
    a = _case(0, "P=A", "ANSWER:1")
    a["private_gold"].update(
        gold_op="ANSWER", action_utility={"ANSWER": 1.0, "ABSTAIN": 0.0}
    )
    b = _case(1, "P=B", "ABSTAIN", "decisive_flip")
    b.update(pair_group_id=a["pair_group_id"])
    b["private_gold"].update(
        gold_op="ABSTAIN", action_utility={"ANSWER": 0.0, "ABSTAIN": 1.0}
    )
    assert _scored(TinyTeacher(), [a, b], "action-margin-v2")["pair_count"] == 1
    assert _scored(TinyTeacher(), [a, b], "adaptive-margin-v2")["pair_count"] == 1
    m = TinyTeacher()
    m.generated = {"P=A": "ANSWER:1", "P=B": "ABSTAIN"}
    out = _scored(m, [a, b], "verify-calib-v2")
    from experiments.x6.tasks import infer_x6_public_bound

    assert m.bounds == [infer_x6_public_bound("P=A"), infer_x6_public_bound("P=B")]
    assert out["pair_count"] == 2


def test_adaptive_margin_uses_paired_environment_q_values():
    a = _case(0, "P=A", "ANSWER:1")
    b = _case(1, "P=B", "ABSTAIN", "decisive_flip")
    b["pair_group_id"] = a["pair_group_id"]
    a["private_gold"].update(
        gold_op="ANSWER",
        gold_arg="1",
        action_q_values={"ANSWER:1": 1.0, "ABSTAIN": 0.0},
    )
    b["private_gold"].update(
        gold_op="ABSTAIN", action_q_values={"ANSWER:1": -1.0, "ABSTAIN": 0.5}
    )
    out = _scored(TinyTeacher(), [a, b], "adaptive-margin-v2")
    assert out["pair_count"] == 1


def test_memory_loss_backpropagates_across_the_episode_transition():
    a = _case(0, "Register A=1", "ANSWER:1")
    b = _case(1, "Recall A", "ANSWER:1")
    for i, case in enumerate((a, b)):
        case.update(episode_id="ep", episode_step=i, episode_kind="persistent_memory")
    model = TinyTeacher()
    result = compute_x7_objective_losses(model, [a, b], objective="persist-mem-v2")
    grad = torch.autograd.grad(result["total_loss_t"], model.mem)[0]
    assert grad.abs().sum() > 0


def test_step_utility_uses_environment_q_values_for_full_answer_actions():
    a = _case(0, "P=A", "ANSWER:1")
    a["private_gold"].update(
        gold_op="ANSWER",
        gold_arg="1",
        action_q_values={"ANSWER:1": 2.0, "ABSTAIN": 0.0},
    )
    a["allowed_operations"] = ["ANSWER", "ABSTAIN"]
    b = _case(1, "P=B", "ABSTAIN", "decisive_flip")
    b["private_gold"].update(
        gold_op="ABSTAIN", action_q_values={"ANSWER:2": -1.0, "ABSTAIN": 1.0}
    )
    b["allowed_operations"] = ["ANSWER", "ABSTAIN"]
    out = _scored(TinyTeacher(), [a, b], "step-utility-v2")
    assert out["pair_count"] == 2


def test_auxiliary_only_gradients_reach_the_mechanisms_the_objectives_claim():
    a = _case(0, "P=A", "ANSWER:1")
    b = _case(1, "P=B", "ANSWER:2", "decisive_flip")
    b["pair_group_id"] = a["pair_group_id"]
    m = TinyTeacher()
    pair = compute_x7_objective_losses(m, [a, b], objective="exactcf-v2")
    gp = torch.autograd.grad(pair["aux_loss_t"], m.context_bias)[0]
    assert gp.abs().sum() > 0

    a["private_gold"].update(
        gold_op="ANSWER",
        diagnostic_checked=True,
        diagnosed_error_span=[0, 7],
        action_utility={"ANSWER": 1.0, "ABSTAIN": 0.0},
    )
    a["allowed_operations"] = ["ANSWER", "ABSTAIN"]
    gram = compute_x7_objective_losses(m, [a], objective="grammar-ce-v2")
    gg = torch.autograd.grad(gram["aux_loss_t"], m.context_bias, retain_graph=False)[0]
    assert gg.abs().sum() > 0
    ecco = compute_x7_objective_losses(m, [a], objective="ecco-v2")
    ge = torch.autograd.grad(ecco["aux_loss_t"], m.context_bias)[0]
    assert ge.abs().sum() > 0

    a["private_gold"].pop("diagnosed_error_span")
    m.generated = {"P=A": "ANSWER:1"}
    cal = compute_x7_objective_losses(m, [a], objective="verify-calib-v2")
    gu = torch.autograd.grad(cal["aux_loss_t"], m.uncert)[0]
    assert gu.abs().sum() > 0


def test_equivariance_maps_output_token_distribution_and_bellman_values():
    a = _case(0, "P=A", "ANSWER:1", "base")
    b = _case(1, "P=B", "ANSWER:2", "equiv_perm")
    b["pair_group_id"] = a["pair_group_id"]
    b["target_token_map"] = {ord("1") + 4: ord("2") + 4}
    out = _scored(TinyTeacher(), [a, b], "equivariance-v2")
    assert out["pair_count"] == 1
    values = bellman_action_values(
        {
            "s0": {
                "actions": {
                    "QUERY": [{"reward": -1, "probability": 1, "next_state": "s1"}],
                    "ABSTAIN": [{"reward": 0, "probability": 1}],
                }
            },
            "s1": {"terminal_utility": 2},
        },
        gamma=0.5,
    )
    assert values["s0"] == {"QUERY": 0.0, "ABSTAIN": 0.0}
