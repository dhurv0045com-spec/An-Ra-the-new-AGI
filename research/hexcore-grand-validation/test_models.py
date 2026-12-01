import pytest
import torch

from models import build_model, build_optimizer, post_step


@pytest.mark.parametrize("arm", ["rope", "gru", "scratchpad", "gated_arct", "qios", "qios_full", "residual"])
def test_forward_shapes_padding_and_causality(arm):
    torch.manual_seed(7)
    model = build_model(arm, "tiny")
    tokens = torch.tensor([[4, 9, 0, 0], [2, 7, 8, 0]])
    lm, answer = model(tokens)
    assert lm.shape == (2, 4, 256)
    assert answer.shape == (2, 256)
    assert torch.isfinite(lm).all() and torch.isfinite(answer).all()
    assert torch.count_nonzero(lm[0, 2:]) == 0
    changed_future = tokens.clone(); changed_future[1, 2] = 22
    lm2, _ = model(changed_future)
    assert torch.allclose(lm[1, :2], lm2[1, :2], atol=1e-5)
    (lm.square().mean() + answer.square().mean()).backward()


@pytest.mark.parametrize("kind", ["adamw", "muon", "certified"])
def test_optimizer_update_and_retraction(kind):
    model = build_model("gated_arct", "tiny")
    opt = build_optimizer(model, kind, lr=1e-4)
    before = model.token_embed.weight.detach().clone()
    lm, ans = model(torch.tensor([[3, 4, 5]]))
    (lm.mean() + ans.mean()).backward()
    opt.step(); post_step(model)
    assert not torch.equal(before, model.token_embed.weight)


def test_unsupported_names_fail_loudly():
    with pytest.raises(ValueError): build_model("imaginary", "tiny")
    with pytest.raises(ValueError): build_model("rope", "huge")
    with pytest.raises(ValueError): build_optimizer(build_model("rope"), "imaginary")


def test_isolated_arct_state_task_and_causal_kill_switch():
    torch.manual_seed(11)
    model = build_model("qios_full", "tiny")
    tokens = torch.tensor([[4, 9, 13, 0]])
    lm, answer = model(tokens)
    answer.square().mean().backward()
    assert model.arct.ops.grad is not None and model.arct.ops.grad.abs().sum() > 0
    model.zero_grad(set_to_none=True)
    lm, _ = model(tokens)
    lm.sum().backward()
    assert model.arct.ops.grad is None
    with torch.no_grad():
        lm_before, ans_before = model(tokens)
        model.disable_hexcore = True
        lm_off, ans_off = model(tokens)
    assert torch.equal(lm_before, lm_off)
    assert not torch.allclose(ans_before, ans_off)


def test_discrete_scratchpad_generates_and_reconsumes_public_tokens():
    model = build_model("scratchpad", "tiny")
    out = model.generate_scratchpad(torch.tensor([[3, 4]]), steps=2)
    assert out.shape == (1, 4)
    assert torch.all((out[:, 2:] > 0) & (out[:, 2:] < 256))
    lm, answer = model(torch.tensor([[3, 4]]))
    assert lm.shape == (1, 2, 256) and answer.shape == (1, 256)


@pytest.mark.parametrize("scale", ["tiny", "S3", "S9", "S20"])
@pytest.mark.parametrize("arm", ["gru", "scratchpad"])
def test_recurrent_parameter_matching_within_two_percent(scale, arm):
    reference = build_model("rope", scale)
    candidate = build_model(arm, scale)
    count = lambda model: sum(p.numel() for p in model.parameters())
    assert abs(count(candidate) - count(reference)) / count(reference) <= 0.02


def test_full_alias_public_grounding_and_production_readout():
    model = build_model("full", "tiny")
    assert model.arm == "qios_full"
    assert model.arct.num_ops == 8 and model.arct.num_heads == 4
    assert model.retention.__class__.__name__ == "MemorylessDSRLayer"
    choice, scores = model.acquire_public_grounding(
        torch.tensor([[3, 0, 0]]), [torch.tensor([[12, 13]]), torch.tensor([[24, 0]])]
    )
    assert choice in (0, 1) and scores.shape == (2,)


def test_rotary_attention_cpu_bfloat16_padding():
    model = build_model("rope", "tiny").to(dtype=torch.bfloat16)
    lm, answer = model(torch.tensor([[4, 9, 0]]))
    assert lm.dtype == torch.bfloat16 and answer.dtype == torch.bfloat16
    assert torch.isfinite(lm).all() and torch.count_nonzero(lm[:, 2:]) == 0
