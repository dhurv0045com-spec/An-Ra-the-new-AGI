"""Unit tests for ANRQ · DIA-01 Stage 0.5 on branch BALAH."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from experiments.dia.dia_model import (
    ActiveBayesLearner,
    CompositionalSkillCore,
    ExpandableDIACore,
    InterfaceBridge,
    MetacogControllerDIA,
)
from experiments.dia.gauntlet_dia import score_gauntlet_dia
from experiments.dia.world_dia import (
    ACTIVE_MODULUS,
    ACTIVE_QUERY_RULES,
    MODULUS,
    SKILL_TABLES,
    STAGE1_IDS,
    STAGE2_IDS,
    STAGE3_IDS,
    STAGE4_IDS,
    TRAIN_XS,
    UNSEEN_EVAL_XS,
    apply_skill_table,
    compute_action_utility,
    make_growth_multistep_batch,
    make_heldout_perm,
    make_metacog_counterfactual_pairs,
    make_single_skill_batch,
    make_stage_batch,
)


def test_skill_world_disjointness_and_bijection() -> None:
    assert MODULUS == 23 and ACTIVE_MODULUS == 13
    assert len(SKILL_TABLES) == 24
    tables = [tuple(t) for t in SKILL_TABLES.values()]
    assert len(set(tables)) == 24
    assert set(STAGE4_IDS).isdisjoint(STAGE1_IDS + STAGE2_IDS + STAGE3_IDS)
    assert set(TRAIN_XS).isdisjoint(UNSEEN_EVAL_XS)
    assert sorted(TRAIN_XS + UNSEEN_EVAL_XS) == list(range(MODULUS))

    perm = make_heldout_perm(701, 0)
    assert sorted(perm) == list(range(MODULUS))
    assert perm != list(range(MODULUS))
    for x in range(MODULUS):
        y = apply_skill_table(SKILL_TABLES[18], x, perm=perm)
        assert 0 <= y < MODULUS

    batch = make_stage_batch(STAGE4_IDS, 701, 0, 8, perm=perm, n_steps=3)
    assert len(batch["final"]) == 8 and len(batch["skill_seq"][0]) == 3


def test_interface_bridge_sinkhorn_doubly_stochastic() -> None:
    bridge = InterfaceBridge(MODULUS, sinkhorn_iters=10)
    bridge.reset_for_new_alphabet(42)
    u = bridge.matrix()
    assert torch.allclose(u.sum(dim=-1), torch.ones(MODULUS), atol=1e-4)
    assert torch.allclose(u.sum(dim=-2), torch.ones(MODULUS), atol=1e-4)


def test_compositional_skill_core_consolidation_and_gradients() -> None:
    torch.manual_seed(7)
    core = CompositionalSkillCore(MODULUS, max_skills=32, compositional=True, consolidate=True)
    with torch.no_grad():
        for sid in STAGE1_IDS:
            tbl = torch.tensor(SKILL_TABLES[sid], dtype=torch.long)
            core.consolidated_tables[sid].copy_(F.one_hot(tbl, MODULUS).float())
            core.consolidated_mask[sid] = True

    frozen_snapshot = core.consolidated_tables[STAGE1_IDS].clone()
    b = make_single_skill_batch(STAGE4_IDS, 701, 0, 16, allowed_xs=TRAIN_XS)
    assert all(x in TRAIN_XS for x in b["x"])
    sids = torch.tensor(b["skill_id"], dtype=torch.long)
    xs = torch.tensor(b["x"], dtype=torch.long)
    ys = torch.tensor(b["y"], dtype=torch.long)
    core.zero_grad(set_to_none=True)
    loss = F.nll_loss(core.forward_single(sids, xs), ys)
    assert torch.isfinite(loss)
    loss.backward()

    assert torch.equal(core.consolidated_tables[STAGE1_IDS], frozen_snapshot)
    for name in ("comp_left_logits", "comp_right_logits", "comp_gate_logit", "skill_logits"):
        g = getattr(core, name).grad
        assert g is not None and torch.isfinite(g).all() and float(g.abs().sum().item()) > 0.0

    core.unlock_skill_for_revision(STAGE1_IDS[0])
    assert not bool(core.consolidated_mask[STAGE1_IDS[0]].item())
    assert bool(core.consolidated_mask[STAGE1_IDS[1]].item())


def test_consolidate_skills_atomic_snapshot_no_intra_stage_corruption() -> None:
    """Regression guard: consolidating a stage must NEVER alter sibling skills mid-loop."""
    torch.manual_seed(13)
    core = CompositionalSkillCore(MODULUS, max_skills=32, compositional=True, consolidate=True)
    with torch.no_grad():
        before = {sid: core.skill_table(sid).clone() for sid in STAGE1_IDS}
    core.consolidate_skills(STAGE1_IDS)
    with torch.no_grad():
        for sid in STAGE1_IDS:
            after = core.skill_table(sid)
            assert torch.allclose(before[sid], after, atol=1e-6), f"Skill {sid} corrupted during consolidate_skills!"


def test_active_bayes_learner_invariance_and_eig() -> None:
    torch.manual_seed(11)
    assert len(ACTIVE_QUERY_RULES) == 64
    learner = ActiveBayesLearner(ACTIVE_MODULUS, num_hypotheses=64).eval()
    obs_x = torch.tensor([[0, 2]], dtype=torch.long)
    obs_y = torch.tensor([[ACTIVE_QUERY_RULES[5][0], ACTIVE_QUERY_RULES[5][2]]], dtype=torch.long)
    obs_x_rev = obs_x.flip(dims=[1])
    obs_y_rev = obs_y.flip(dims=[1])
    obs_x_dup = torch.cat((obs_x, obs_x[:, -1:]), dim=1)
    obs_y_dup = torch.cat((obs_y, obs_y[:, -1:]), dim=1)

    with torch.no_grad():
        q0, h0, p0 = learner.posterior(obs_x, obs_y)
        qr, hr, pr = learner.posterior(obs_x_rev, obs_y_rev)
        qd, hd, pd = learner.posterior(obs_x_dup, obs_y_dup)

    assert (q0 - qr).abs().max().item() < 1e-5
    assert (h0 - hr).abs().max().item() < 1e-5
    assert (p0 - pr).abs().max().item() < 1e-5
    assert (q0 - qd).abs().max().item() < 1e-5
    assert (h0 - hd).abs().max().item() < 1e-5
    assert (p0 - pd).abs().max().item() < 1e-5

    qx = learner.select_query_eig([0, 2], [ACTIVE_QUERY_RULES[5][0], ACTIVE_QUERY_RULES[5][2]], torch.device("cpu"))
    assert 0 <= qx < ACTIVE_MODULUS and qx not in (0, 2)


def test_expandable_dia_core_exact_function_preservation() -> None:
    torch.manual_seed(19)
    m = ExpandableDIACore(MODULUS, max_skills=32, d_model=32, init_ff=16, n_layers=3).eval()
    b = make_growth_multistep_batch(STAGE1_IDS, 701, 0, 8)
    args = (
        torch.tensor(b["initial"]),
        torch.tensor(b["sid1"]),
        torch.tensor(b["src1"]),
        torch.tensor(b["dst1"]),
        torch.tensor(b["sid2"]),
        torch.tensor(b["src2"]),
        torch.tensor(b["dst2"]),
    )
    with torch.no_grad():
        y0 = m.forward_multistep(*args)
    m.expand_ff(256, seed=101)
    with torch.no_grad():
        y1 = m.forward_multistep(*args)
    assert (y0 - y1).abs().max().item() < 1e-5

    m.expand_ff(1280, seed=202)
    with torch.no_grad():
        y2 = m.forward_multistep(*args)
    assert (y1 - y2).abs().max().item() < 1e-5

    m.train()
    m.zero_grad(set_to_none=True)
    lp = m.forward_multistep(*args, track_flops=True)
    loss = F.nll_loss(lp.transpose(1, 2), torch.tensor(b["final"]))
    loss.backward()
    g_new = m.blocks[0].w_down.weight.grad[:, 256:]
    assert g_new is not None and float(g_new.abs().sum().item()) > 0.0
    assert m.lifetime_flops > 0.0


def test_metacog_counterfactual_pairs_and_gauntlet_scorer() -> None:
    pairs = make_metacog_counterfactual_pairs(701, n_per_type=8, split="test")
    assert len(pairs) == 24
    for ca, cb in pairs:
        assert ca["best_action"] != cb["best_action"]
        for a in range(4):
            u = compute_action_utility(
                a, ca["features"][3], ca["features"][4], ca["features"][3] + ca["features"][2],
                ca["features"][5], ca["features"][6], ca["features"][7],
            )
            assert abs(u - ca["utilities"][a]) < 1e-3

    ctrl = MetacogControllerDIA(in_dim=8, hidden=64)
    fx = torch.tensor([pairs[0][0]["features"]], dtype=torch.float32)
    out = ctrl(fx)
    out.sum().backward()
    assert torch.isfinite(out).all()

    dummy = {
        "F1_transfer": {"summary": {
            "dia0": {"s4_steps_to_90": [20.0], "s4_final_acc": [0.95], "s4_unseen_x_acc": [0.95], "retention_s1_s3": [0.99], "s4_renamed_acc": [0.95], "s4_reached_90_rate": 1.0},
            "dia0_canonical": {"s4_steps_to_90": [20.0]},
            "dia0_reversed": {"s4_steps_to_90": [20.0]},
            "from_scratch": {"s4_steps_to_90": [80.0], "s4_unseen_x_acc": [0.05]},
            "extra_flops_control": {"s4_steps_to_90": [60.0]},
            "plain_continual": {"retention_s1_s3": [0.40]},
            "replay_only": {"retention_s1_s3": [0.75]},
            "flat_continual": {"retention_s1_s3": [0.20], "s4_renamed_acc": [0.10]},
            "episodic_only": {"s4_final_acc": [0.15]},
        }},
        "F2_active_teacher": {"summary": {
            st: {"by_budget": {"2": v}}
            for st, v in (("bayesian_eig", 0.9), ("learning_progress", 0.85), ("naive_entropy", 0.6), ("random", 0.4), ("passive", 0.2), ("oracle_teacher", 1.0))
        }},
        "F3_growth": {"summary": {
            "fixed_small": {"final_mean_acc": 0.70, "lifetime_gflops": 1.0},
            "expanded": {"final_mean_acc": 0.95, "lifetime_gflops": 3.0, "max_preservation_diff": [1e-6]},
            "fixed_large": {"final_mean_acc": 0.96, "lifetime_gflops": 8.0},
        }},
        "F4_metacog": {"summary": {
            "metacog": {"paired_both_correct_mean": 0.92, "paired_both_correct_min": 0.90, "utility_regret_mean": 0.01},
            "always_act": {"paired_both_correct_mean": 0.0, "utility_regret_mean": 0.20},
            "belief_revision": {"revised_skill_acc_mean": 0.98, "collateral_forgetting_mean": 0.0},
        }},
    }
    sc = score_gauntlet_dia(dummy)
    assert len(sc["metrics_A_to_J"]) == 10
    assert all(g["passed"] for g in sc["gates"].values())
