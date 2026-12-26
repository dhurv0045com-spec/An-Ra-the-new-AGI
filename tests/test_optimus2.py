"""Unit tests for ANRQ · Optimus-2 (`experiments/optimus2/`) on branch BALAH."""

from __future__ import annotations

import torch

from experiments.optimus2 import OP2_MODEL_NAME
from experiments.optimus2.gauntlet_op2 import score_gauntlet_op2
from experiments.optimus2.optimus2_model import (
    CausalDAGSkillCore,
    NODE_COMPOSED,
    NODE_LOCAL_OVERRIDE,
    NoisyActiveBayesLearner,
    Optimus2,
    RawTokenBridgeOP2,
)
from experiments.optimus2.world_op2 import (
    ACTIVE_MODULUS,
    NOISY_ACTIVE_RULES,
    OP2_MODULUS,
    SKILL_TABLES,
    STAGE1_IDS,
    STAGE2_IDS,
    STAGE3_IDS,
    STAGE4_IDS,
    TRAIN_XS,
    UNSEEN_EVAL_XS,
    compute_exact_reference_audit,
    make_op2_raw_program_batch,
)


def test_op2_gf61_world_and_exact_reference_audit() -> None:
    assert OP2_MODULUS == 61 and len(SKILL_TABLES) == 32
    assert len({tuple(t) for t in SKILL_TABLES.values()}) == 32
    assert set(TRAIN_XS).isdisjoint(UNSEEN_EVAL_XS)
    assert sorted(TRAIN_XS + UNSEEN_EVAL_XS) == list(range(OP2_MODULUS))
    audit = compute_exact_reference_audit(n_samples_per_k=20, seed=7)
    assert audit["ordered_pairs"] == 576
    assert audit["changed_rows_if_parent_8_propagates"] == {"16": 61, "24": 61}


def test_causal_dag_core_no_tables_and_live_propagation() -> None:
    torch.manual_seed(7)
    core = CausalDAGSkillCore(OP2_MODULUS, d_model=64, init_slots=32, max_slots=36, init_rank=12, seed=7)
    # Confirm ZERO [61, 61] discrete transition table parameters!
    for n, p in core.named_parameters():
        if "align_logits" in n:
            continue
        assert p.shape != (OP2_MODULUS, OP2_MODULUS), f"Unexpected discrete table parameter {n}"

    # Verify atomic consolidation preserves sibling outputs identically
    with torch.no_grad():
        xs = torch.arange(OP2_MODULUS)
        before = {sid: core.forward_single(torch.full_like(xs, sid), xs) for sid in STAGE1_IDS}
    core.consolidate_skills(STAGE1_IDS, allow_compose=False)
    with torch.no_grad():
        for sid in STAGE1_IDS:
            after = core.forward_single(torch.full_like(xs, sid), xs)
            assert torch.allclose(before[sid], after, atol=1e-6)

    # Set skill 16 = COMPOSED(8, 5); confirm mutating op[8] propagates LIVE to 16!
    with torch.no_grad():
        core.consolidated_mask[8] = True
        core.node_mode[16] = NODE_COMPOSED
        core.dag_left[16] = 8
        core.dag_right[16] = 5
        core.consolidated_mask[16] = True
        p16_before = core.forward_single(torch.full_like(xs, 16), xs)
        core.ops[8].w_down.weight.add_(0.5)
        p16_after = core.forward_single(torch.full_like(xs, 16), xs)
        assert float((p16_before - p16_after).abs().max().item()) > 1e-2

        # LOCAL_OVERRIDE detaches skill 16 so mutating op[8] stops affecting it!
        core.unlock_for_local_override(16)
        core.lock_local_override(16)
        assert int(core.node_mode[16]) == NODE_LOCAL_OVERRIDE
        p16_ov_before = core.forward_single(torch.full_like(xs, 16), xs)
        core.ops[8].w_down.weight.add_(0.5)
        p16_ov_after = core.forward_single(torch.full_like(xs, 16), xs)
        assert torch.allclose(p16_ov_before, p16_ov_after, atol=1e-6)


def test_expand_capacity_exact_preservation_and_grad_flow() -> None:
    torch.manual_seed(11)
    core = CausalDAGSkillCore(OP2_MODULUS, d_model=64, init_slots=8, max_slots=32, init_rank=12, seed=11)
    xs = torch.arange(OP2_MODULUS)
    sids = torch.zeros_like(xs)
    with torch.no_grad():
        y0 = core.forward_single(sids, xs)
    core.expand_capacity(16, 20, seed=101)
    with torch.no_grad():
        y1 = core.forward_single(sids, xs)
    assert (y0 - y1).abs().max().item() < 1e-5

    core.expand_capacity(32, 32, seed=202)
    with torch.no_grad():
        y2 = core.forward_single(sids, xs)
    assert (y1 - y2).abs().max().item() < 1e-5

    # Newly added rank columns must receive non-zero gradient on step 1
    core.zero_grad(set_to_none=True)
    loss = core.loss_single(sids, xs, xs, track_flops=True)
    loss.backward()
    g_new = core.ops[0].w_down.weight.grad[:, 20:]
    assert g_new is not None and float(g_new.abs().sum().item()) > 0.0
    assert core.lifetime_flops > 0.0


def test_raw_token_bridge_exact_leading_noop_invariance() -> None:
    torch.manual_seed(19)
    core = CausalDAGSkillCore(OP2_MODULUS, d_model=64, init_slots=8, max_slots=36, init_rank=12, seed=19).eval()
    rb = RawTokenBridgeOP2(width=64, max_skills=36).eval()
    b0 = make_op2_raw_program_batch(STAGE1_IDS, 701, 0, 4, n_steps=2, inert_pad=0)
    b16 = make_op2_raw_program_batch(STAGE1_IDS, 701, 0, 4, n_steps=2, inert_pad=16)
    with torch.no_grad():
        o0 = rb.forward_program(core, torch.tensor(b0["initial"]), torch.tensor(b0["raw_tokens"]), 2, allowed_skills=STAGE1_IDS)["final_logits"]
        o16 = rb.forward_program(core, torch.tensor(b16["initial"]), torch.tensor(b16["raw_tokens"]), 2, allowed_skills=STAGE1_IDS)["final_logits"]
    assert (o0 - o16).abs().max().item() < 1e-4


def test_noisy_active_bayes_invariance() -> None:
    torch.manual_seed(23)
    learner = NoisyActiveBayesLearner(ACTIVE_MODULUS, num_hypotheses=64, assumed_noise=0.15).eval()
    ox = torch.tensor([[0, 2]], dtype=torch.long)
    oy = torch.tensor([[NOISY_ACTIVE_RULES[3][0], NOISY_ACTIVE_RULES[3][2]]], dtype=torch.long)
    with torch.no_grad():
        q0, h0, p0 = learner.posterior(ox, oy)
        qr, hr, pr = learner.posterior(ox.flip(1), oy.flip(1))
        qd, hd, pd = learner.posterior(torch.cat((ox, ox[:, -1:]), 1), torch.cat((oy, oy[:, -1:]), 1))
    for a, b in ((q0, qr), (h0, hr), (p0, pr), (q0, qd), (h0, hd), (p0, pd)):
        assert (a - b).abs().max().item() < 1e-5
    qx = learner.select_query_eig([0, 2], [NOISY_ACTIVE_RULES[3][0], NOISY_ACTIVE_RULES[3][2]], torch.device("cpu"))
    assert 0 <= qx < ACTIVE_MODULUS and qx not in (0, 2)


def test_optimus2_model_and_gauntlet_scorer() -> None:
    m = Optimus2()
    assert m.MODEL_NAME == OP2_MODEL_NAME == "Optimus-2"
    dummy = {
        "G1_latent_transfer": {"s4_unseen_x_mean": 0.98, "from_scratch_unseen_x_mean": 0.02, "retention_s1_s3_mean": 1.0},
        "G2_causal_dag_revision": {
            "causal_parent_revised_mean": 1.0, "causal_child16_zero_retrain_mean": 1.0, "causal_child24_zero_retrain_mean": 1.0,
            "causal_unrelated_collateral_mean": 0.0, "local_override_child16_mean": 1.0,
            "local_override_parent8_unchanged_mean": 1.0, "local_override_sibling24_unchanged_mean": 1.0,
        },
        "G3_noisy_active_teacher": {"eig_k3_clean_mean": 0.85, "random_k3_clean_mean": 0.50, "passive_k3_clean_mean": 0.25},
        "G4_compositional_growth": {"max_preservation_diff": 0.0, "expanded_final_mean": 0.98, "fixed_small_final_mean": 0.25, "fixed_large_final_mean": 0.99, "expanded_gflops": 1.0, "fixed_large_gflops": 2.0},
        "G5_raw_parser_and_bridge": {"raw_L2_acc_mean": 0.99, "pad16_agreement_mean": 1.0, "distractor_agreement_mean": 1.0, "polarity_4to20_zeroshot_mean": 1.0},
        "G6_metacog": {"paired_min": 1.0, "utility_regret_mean": 0.0, "always_act_regret_mean": 0.17},
    }
    sc = score_gauntlet_op2(dummy)
    assert sc["passed_gates"] == 6 and sc["total_gates"] == 6
