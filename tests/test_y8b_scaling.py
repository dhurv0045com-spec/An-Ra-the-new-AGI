from __future__ import annotations

import torch
import pytest
from torch.nn import functional as F

from experiments.avendi_y8b import scaling


def test_job_ledger_has_safe_unique_ids_locked_dev_and_all_stages():
    rows = scaling.jobs()
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids))
    assert all(r["split"] == "dev" and "/" not in r["id"] and "\\" not in r["id"] for r in rows)
    assert {r["stage"] for r in rows} == {"I1_ladder", "I1_compute", "I1_fixed_control", "I2_addressing", "I3_optimization", "I4_loss", "I5_interaction", "I6_expansion", "I7_architecture", "I7_repaired"}
    assert {r["width"] for r in rows if r["stage"] == "I1_ladder"} == set(scaling.WIDTHS)
    expansion = [r for r in rows if r["stage"] == "I6_expansion"]
    assert len(expansion) == 9 and all(r["target_width"] == 3091 and r["source_job_id"].endswith("small-exposure") for r in expansion)
    assert {r["width"] for r in rows if r["stage"] == "I7_repaired" and r["size"] == "large"} == {1189, 1563, 3087, 512}


def test_parameter_counts_and_addressing_controls_are_real():
    small = scaling._model(32, 7, "reference")
    direct = scaling._model(32, 7, "direct_matrix")
    assert sum(p.numel() for p in direct.parameters()) > sum(p.numel() for p in small.parameters())
    assert direct.relation_scores.shape == (64, 64)
    for arm in ("key_norm", "qk_norm", "temperature_0_5", "temperature_2", "direct_matrix"):
        model = scaling._model(32, 7, arm)
        loss = model.relation_scores.square().mean() if arm == "direct_matrix" else model.q_proj.weight.square().mean()
        loss.backward()
        assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_frozen_function_expansion_preserves_attention_states_then_activates_new_capacity():
    small = scaling._model(32, 7, "reference")
    large = scaling._model(64, 7, "reference")
    scaling.expand_frozen(small, large)
    cur = torch.zeros(2, 64); cur[:, 3] = 1
    edges = torch.zeros(2, 3, 64); edges[0, 0, 3] = 1; edges[0, 1, 3] = 1; edges[1, 2, 3] = 1
    edges[0, 1].zero_(); edges[0, 1, 4] = 1
    vals = torch.zeros_like(edges); vals[0, 0, 4] = 1; vals[0, 1, 5] = 1; vals[1, 2, 7] = 1
    mask = edges.sum(-1).bool()
    def attention(model):
        q=model.q_proj(model._state_emb(cur)).float().unsqueeze(1)
        emb=model.emb.weight[:model.vocab_size].float()
        k=model.k_proj(edges.float()@emb).float()
        scores=(q@k.transpose(1,2)).squeeze(1)/(model.width**.5)
        weights=scores.masked_fill(~mask,-1e9).softmax(-1)*mask
        weights=weights/weights.sum(-1,keepdim=True).clamp_min(1e-9)
        state=torch.bmm(weights.unsqueeze(1),vals).squeeze(1)
        return scores,weights,state
    sa,wa,na=attention(small); sb,wb,nb=attention(large)
    assert torch.allclose(sa,sb,atol=2e-7,rtol=2e-7)
    assert torch.allclose(wa,wb,atol=2e-7,rtol=2e-7)
    assert torch.allclose(na,nb,atol=2e-7,rtol=2e-7)
    a = small._step(cur, edges, vals, mask)
    b = large._step(cur, edges, vals, mask)
    assert torch.allclose(a[0], b[0], atol=2e-7, rtol=2e-7)
    assert torch.allclose(a[2], b[2], atol=2e-7, rtol=2e-7)
    before=b[2].detach().clone()
    (-b[2][0,4]).backward()
    assert large.q_proj.weight.grad is not None
    assert torch.count_nonzero(large.q_proj.weight.grad[32:,:32]) > 0
    with torch.no_grad():
        large.q_proj.weight[32:,:32].add_(-0.1*large.q_proj.weight.grad[32:,:32])
        after=large._step(cur,edges,vals,mask)[2]
    assert not torch.allclose(before,after)


def test_worker_checkpoint_is_atomic_resumable_and_refuses_confirmation(tmp_path):
    job = dict(id="scale-canary-reference-w32-s7", stage="I1_ladder", treatment="reference", width=32,
               seed=7, split="dev", updates=1, families=4, batch_size=2)
    first = scaling.run(job, tmp_path, "cpu")
    assert first["status"] == "COMPLETED" and first["updates_completed"] == 1
    assert first["checkpoint_sha256"]
    assert first["rows_seen"] == 2 and first["exposure_digest"]
    assert first["dev_metrics"]["families"] == 128
    assert first["first_update_functional_drift"]["dev_prediction_fraction_changed"] >= 0
    assert first["telemetry"]["1"]
    resumed = scaling.run(dict(job, updates=2), tmp_path, "cpu")
    assert resumed["resumed_from"] == 1 and resumed["updates_completed"] == 2
    with pytest.raises(ValueError, match="development split"):
        scaling.run(dict(job, split="confirm"), tmp_path, "cpu")


@pytest.mark.parametrize("treatment", [
    "reference", "key_norm", "qk_norm", "temperature_0_5", "temperature_2", "direct_matrix",
    "lr_1e4", "lr_1e3", "lr_3e3", "group_clip", "init_orthogonal", "warmup_cosine",
    "endpoint_loss", "logspace_loss", "edge_loss", "intermediate_loss", "qknorm_lr1e4",
    "multihead", "continuous", "hybrid", "transformer", "independent_heads",
    "normalized_recurrent", "hybrid_gated", "role_bound_transformer",
])
def test_registered_treatment_has_finite_real_optimizer_update(treatment):
    from experiments.avendi_y7.tasks import build_executor_episodes
    from experiments.avendi_y7.models import transition_loss_y7
    batch = build_executor_episodes(31, 2, "train")[:4]
    width = 32
    size = "small"
    model = scaling._model(width, 7, treatment, size)
    if treatment == "init_orthogonal":
        torch.nn.init.orthogonal_(model.q_proj.weight); torch.nn.init.orthogonal_(model.k_proj.weight)
    if treatment in {"endpoint_loss", "logspace_loss", "edge_loss", "intermediate_loss"}:
        if treatment == "endpoint_loss":
            from experiments.avendi_y8.scale import _answer_loss
            loss = _answer_loss(model, batch)
        else:
            from experiments.avendi_y8b.objectives import categorical_loss
            loss = categorical_loss(model, batch, treatment)
    elif treatment in {"transformer", "role_bound_transformer"}:
        from experiments.avendi_y8.scale import _transformer_structured_loss
        loss = _transformer_structured_loss(model, batch)
    else:
        loss = transition_loss_y7(model, batch)
    assert torch.isfinite(loss)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4 if treatment in {"lr_1e4", "qknorm_lr1e4"} else 1e-3)
    optimizer.zero_grad(set_to_none=True); loss.backward()
    finite = [p for p in model.parameters() if p.grad is not None and torch.isfinite(p.grad).all()]
    assert finite
    if treatment == "group_clip":
        torch.nn.utils.clip_grad_norm_(model.q_proj.parameters(), 1.0)
        torch.nn.utils.clip_grad_norm_(model.k_proj.parameters(), 1.0)
    else:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    before = [p.detach().clone() for p in model.parameters()]
    optimizer.step()
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))
