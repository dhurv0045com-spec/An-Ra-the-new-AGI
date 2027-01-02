"""Public grammar, causality, diagnostics and gradient regressions."""

import pytest
import torch

from janus_nova_two import JanusNovaOneScaledLM, JanusNovaTwoModel, get_tier_spec
from janus_nova_two.gauntlet_wiring import (
    _calibration_batch,
    build_ivil_subject,
    peak_lr,
    prompt_null_loss,
    weight_digest,
)
from janus_nova_two.relation_reader import Reader, features
from janus_nova_two.relations import branch_cases, make_groups, oracle, parse


@pytest.mark.parametrize(
    "arch,cls", [("nova1", JanusNovaOneScaledLM), ("nova2", JanusNovaTwoModel)]
)
def test_before_answer(arch, cls):
    torch.manual_seed(17)
    model = cls(get_tier_spec("pilot", arch)).eval()
    x, lengths, y = _calibration_batch(9917, "cpu")
    assert sorted(y.tolist()) == [0.0, 0.0, 1.0, 1.0]
    assert all(0 < n < x.shape[1] for n in lengths)
    x2 = x.clone()
    for i, n in enumerate(lengths):
        x2[i, n:] = 23
    a = prompt_null_loss(model, model.forward_with_aux(x), lengths, y)
    b = prompt_null_loss(model, model.forward_with_aux(x2), lengths, y)
    assert torch.equal(a, b)
    a.backward()
    assert all(p.grad.abs().sum() > 0 for p in model.null_head.parameters())
    sub = build_ivil_subject(
        model,
        subject_id="test",
        display_name="test",
        source_commit="unit",
        double_check=True,
    )
    digest = weight_digest(model)
    fd = sub.loss_step_fn()
    assert fd["loss"].dtype == torch.float64
    assert fd["probe_lr"] == peak_lr("pilot")
    assert torch.isfinite(fd["eval_loss_fn"]())
    assert digest == weight_digest(model)


def test_schedule():
    assert [peak_lr(t) for t in ["pilot", "s20", "s50", "s100"]] == [
        4e-4,
        3e-4,
        2e-4,
        1.5e-4,
    ]
    with pytest.raises(KeyError):
        peak_lr("unknown")


def test_grammar():
    groups = {**make_groups(40071, 24), **branch_cases(991, 24)}
    for rows in groups.values():
        for a, b in zip(rows[::2], rows[1::2]):
            assert len(a.prompt.encode()) <= 223
            assert sum(x != y for x, y in zip(a.prompt, b.prompt, strict=True)) == 1
            assert oracle(a.prompt) == a.gold != b.gold == oracle(b.prompt)
    for a, b in zip(groups["near"], groups["shuffled"], strict=True):
        k, edges, q = parse(a.prompt)
        j, edges2, q2 = parse(b.prompt)
        assert k == j and sorted(edges) == sorted(edges2) and q == q2


def test_relabel_permutation_and_timestamp_invariance():
    groups = make_groups(16, 4)
    prompts = [groups[k][0].prompt for k in ("near", "shuffled", "renamed")]
    prompts.append(prompts[0].replace("@0=", "@00="))
    q = torch.ones(4, 8)
    d = features(prompts, q, q, local=True)
    torch.manual_seed(7)
    model = Reader(8, "bound", 4)
    logits = model(**d)
    torch.testing.assert_close(logits, logits[:1].expand_as(logits))
    assert torch.isfinite(logits).all()
    logits[:, 0].sum().backward()
    assert all(
        t.grad is not None and t.grad.abs().sum() > 0 for t in model.parameters()
    )
