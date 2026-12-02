import pytest
import torch

from anra_v5.elendril.representation import SpecialToken, UTF8
from experiments.x7.models import (
    X7_ARCHITECTURES,
    X7CognitiveModel,
    build_x7_backbone_spec,
    build_x7_model,
    parameter_receipt,
)
from v5_model.core import packed_layout


def _batch():
    ids = torch.tensor(
        [
            [
                UTF8.bos_id,
                *UTF8.encode("x=2"),
                UTF8.special(SpecialToken.ANSWER),
                *UTF8.encode("2"),
                UTF8.eos_id,
            ]
        ]
    )
    segs = torch.zeros_like(ids)
    pos, mask = packed_layout(segs, torch_module=torch)
    end = torch.tensor([4])
    return ids, pos, mask, end


def test_x7_exports_candidates_and_s50_profile_is_approximately_50m():
    assert len(X7_ARCHITECTURES) >= 15
    spec = build_x7_backbone_spec("S50")
    count = spec.parameter_receipt().total
    assert 47_500_000 <= count <= 52_500_000
    model = X7CognitiveModel("C-REL+", spec)
    actual = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert 47_500_000 <= actual <= 52_500_000
    from experiments.x7.models import verify_scale_and_controls

    control_receipt = verify_scale_and_controls(tiny=True)
    assert all(
        row["relative_delta"] <= 0.02 for row in control_receipt["controls"].values()
    )


@pytest.mark.parametrize(
    "architecture", ["P-Ref+", "C-READ+", "C-REL+", "D-GRAFT+", "C-MEM+"]
)
def test_x7_unified_distribution_and_certificate(architecture):
    model = build_x7_model(architecture, "tiny")
    ids, pos, mask, end = _batch()
    out = model(ids, pos, mask, prompt_end_positions=end)
    assert torch.isfinite(out["log_p_unified"]).all()
    assert torch.allclose(
        out["p_unified"].sum(-1), torch.ones_like(out["p_unified"][..., 0]), atol=1e-5
    )
    assert torch.allclose(
        out["action_logits"],
        torch.log_softmax(
            out["log_p_unified"][0, end[0], model._compat_byte_ids], dim=-1
        ),
    )
    cert = model.activity_certificate(ids, pos, mask, prompt_end_positions=end)
    assert cert["finite"] and cert["normalized"]


def test_named_donor_ablation_is_isolated_and_generation_api_compatible():
    model = build_x7_model("D-GRAFT+", "tiny").eval()
    with torch.no_grad():
        model._x7_donor.weight.normal_(0, 0.02)
    ids, pos, mask, end = _batch()
    base = model(ids, pos, mask, prompt_end_positions=end)["log_p_unified"]
    with model.ablate_mechanism("disable_donor"):
        disabled = model(ids, pos, mask, prompt_end_positions=end)["log_p_unified"]
    assert not torch.equal(base, disabled)
    # The intervention changes only the donor contribution: its report is explicit.
    assert model._x7_ablation == "none"
    with torch.no_grad():
        model.lm_bias[UTF8.eos_id] = 100.0
    result = model.generate_bytes_batch(["x=2"], max_new_bytes_list=[2])
    assert len(result) == 1 and "text" in result[0]
    out_for_grad = model(ids, pos, mask, prompt_end_positions=end)
    (-out_for_grad["log_p_unified"].mean()).backward()
    receipt = parameter_receipt(model)
    assert receipt["total_trainable"] >= receipt["active_estimate"] > 0


@pytest.mark.parametrize("architecture", X7_ARCHITECTURES)
def test_all_candidates_forward_backward_and_eos_generation(architecture):
    model = build_x7_model(architecture, "tiny")
    ids, pos, mask, end = _batch()
    out = model(ids, pos, mask, prompt_end_positions=end)
    assert out["p_unified"].shape == (1, ids.shape[1], model.vocab_size)
    (-out["log_p_unified"].mean()).backward()
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )
    with torch.no_grad():
        model.lm_bias[UTF8.eos_id] = 100.0
    generated = model.generate_bytes_batch(["x=2"], max_new_bytes_list=[1])
    assert len(generated) == 1 and generated[0]["terminated_by_eos"]


def test_prefix_causality_and_graft_parent_load_contract():
    parent = build_x7_model("D-GRAFT+-Parent", "tiny")
    graft = build_x7_model("D-GRAFT+", "tiny")
    loaded = graft.graft_from_parent_state_dict(parent.state_dict())
    assert loaded > 0
    ids, pos, mask, end = _batch()
    ids2 = ids.clone()
    ids2[0, -2] = UTF8.encode("9")[0]
    a = parent(ids, pos, mask, prompt_end_positions=end)["log_p_unified"][0, end[0]]
    b = parent(ids2, pos, mask, prompt_end_positions=end)["log_p_unified"][0, end[0]]
    assert torch.allclose(a, b, atol=1e-6)


def test_graft_function_preserving_initialization_and_certificate_update():
    parent = build_x7_model("D-GRAFT+-Parent", "tiny").eval()
    graft = build_x7_model("D-GRAFT+", "tiny").eval()
    with torch.no_grad():
        parent.lm_bias.copy_(torch.linspace(-1, 1, parent.vocab_size))
    graft.graft_from_parent_state_dict(parent.state_dict())
    ids, pos, mask, end = _batch()
    parent_p = parent(ids, pos, mask, prompt_end_positions=end)["p_unified"]
    graft_p = graft(ids, pos, mask, prompt_end_positions=end)["p_unified"]
    assert torch.allclose(parent_p, graft_p, atol=1e-6)
    cert = graft.activity_certificate(ids, pos, mask, prompt_end_positions=end)
    assert cert["optimizer_updated"]


def test_x7_exposes_differentiable_episode_state_when_requested():
    model = build_x7_model("C-MEM+", "tiny")
    ids, pos, mask, end = _batch()
    out = model(ids, pos, mask, prompt_end_positions=end, detach_persistent_state=False)
    state = out["next_persistent_state_grad"]
    assert state.shape == out["next_persistent_state"].shape
    assert state.requires_grad


def test_x7_reader_mask_is_safe_under_bfloat16_autocast():
    model = build_x7_model("C-READ+", "tiny")
    ids, pos, mask, end = _batch()
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out = model(ids, pos, mask, prompt_end_positions=end)
    assert torch.isfinite(out["p_unified"]).all()
    assert torch.allclose(
        out["p_unified"].sum(-1), torch.ones_like(out["p_unified"][..., 0]), atol=1e-5
    )


@pytest.mark.parametrize(
    "architecture,lesion",
    [
        ("D-GRAFT+", "disable_donor"),
        ("P-Ref+", "disable_relation"),
        ("C-READ+-Sequential", "disable_recurrence"),
        ("C-REL+", "disable_relation"),
        ("C-OP+", "disable_operator"),
        ("C-MEM+", "disable_memory"),
        ("P-Ref+", "disable_pointer"),
    ],
)
def test_fixed_weight_named_lesions_change_only_the_requested_forward(
    architecture, lesion
):
    torch.manual_seed(47)
    model = build_x7_model(architecture, "tiny").eval()
    if architecture == "D-GRAFT+":
        with torch.no_grad():
            model._x7_donor.weight.normal_(0, 0.03)
    ids, pos, mask, end = _batch()
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    intact = model(ids, pos, mask, prompt_end_positions=end)["log_p_unified"]
    with model.ablate_mechanism(lesion):
        lesioned = model(ids, pos, mask, prompt_end_positions=end)["log_p_unified"]
    assert (intact - lesioned).abs().max().item() > 1e-8
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
