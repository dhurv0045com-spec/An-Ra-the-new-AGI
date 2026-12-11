from dataclasses import replace

import pytest
import torch

from experiments.v9.audit import decision
from experiments.v9.frozen import panel, summarize, task_digest
from experiments.v9.identify import Offer, acquire
from experiments.v9.readout import PriceReadout, factor, paired_loss
from experiments.x9.models import build_x9_model
from gauntlet.adapters.base import PredictionOutput, score_case_prediction
from gauntlet.protocols.panels import solve_closed_loop_bellman


@pytest.fixture(scope="module", autouse=True)
def bounded_cpu():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def test_all_costs_against_independent_bellman_and_gauntlet():
    cases = panel().cases
    assert len({c.public_prompt for c in cases}) == 64
    for case in cases:
        prompt = case.public_prompt
        p = int(prompt[7:9])
        sym = prompt[2]
        _, cost = factor(prompt)
        actions = {"ABSTAIN": [{"reward": 10}], "QUERY": [{"reward": -cost, "next_state": "known"}]}
        for name in "AB":
            q = p/100 if name == sym else 1-p/100
            actions["ANSWER:"+name] = [{"probability": q, "reward": 100}, {"probability": 1-q, "reward": -100}]
        values = solve_closed_loop_bellman({"root": {"actions": actions}, "known": {"terminal_utility": 100}})["root"]
        best = max(values, key=values.get)
        assert best == decision(p, cost, sym)
        for act in actions:
            assert score_case_prediction(case, PredictionOutput(act)).exact_correct == (act == best)


def test_semantic_lock_and_missing_rows():
    base = panel()
    for changes in ({"gold_op": "ABSTAIN"}, {"parent_id": "x"}, {"gold_q_values": {"QUERY": -1}}):
        mutated = replace(base, cases=(replace(base.cases[0], **changes), *base.cases[1:]))
        assert task_digest(base) != task_digest(mutated)
    with pytest.raises(ValueError):
        summarize([])


def test_price_grammar_and_acquisition():
    prompt = panel().cases[0].public_prompt
    for bad in (prompt + " ", prompt.replace("0.04", "-1.00"), prompt.replace("0.04", "0.045"), prompt*2):
        with pytest.raises(ValueError):
            factor(bad)
    for true in (0, 1, 89, 90, 100, 200):
        pool = [Offer(i, 10, 0) for i in range(11, 211)]
        support, trace = acquire(pool, lambda offer: offer.query(true))
        assert support == [true] and len(trace) <= 8
    assert acquire([Offer(100, 10, 0)], lambda x: x.query(100))[0] == list(range(90, 201))


@pytest.mark.parametrize("mode", ["raw", "full", "free", "cents"])
def test_readout_interventions_and_update(mode):
    x9 = build_x9_model("X9-Metacog", scale="tiny", seed=7)
    model = PriceReadout.from_x9(x9, mode).eval()
    prompts = [panel().cases[i].public_prompt for i in (0, 2)]
    scores = model(prompts)
    if mode == "full":
        torch.testing.assert_close(scores[0, 1:], scores[1, 1:])
        assert scores[0, 0] > scores[1, 0]
    if mode == "cents":
        torch.testing.assert_close(scores[0], scores[1])
    before = model.actions.weight.detach().clone()
    opt = torch.optim.SGD(model.parameters(), lr=0.001)
    paired_loss(scores, torch.tensor([0, 1])).backward()
    assert model.core.embedding.weight.grad.abs().sum() > 0
    if mode == "full":
        assert model.log_scale.grad.abs() > 0
    opt.step()
    assert torch.isfinite(model.actions.weight).all()
    assert not torch.equal(model.actions.weight, before)
    with pytest.raises(ValueError):
        paired_loss(scores, torch.tensor([0, 0]))

def test_dominance_and_followup():
    from experiments.v9.followup import design, compare
    from experiments.v9.saturation import saturate

    cases = design()
    assert len(cases) == len(set(cases)) == 144
    for cap in (94, 95, 96):
        assert saturate(cases[1][0], cap) in {text for text, _ in cases}
        rows = [dict(gold=gold, action=gold) for _, gold in cases]
        assert compare(rows, cap)["capped_joint"] == 24
    with pytest.raises(ValueError):
        saturate(cases[1][0], 90)
    with pytest.raises(ValueError):
        saturate(cases[1][0].replace("+0.1", "+0.0"), 95)
    with pytest.raises(ValueError):
        compare(rows[:-1])
