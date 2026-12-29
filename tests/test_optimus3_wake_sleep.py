"""Unit & pilot verification tests for ANRQ · Optimus-3 Faculty 1 (Wake-Sleep & Live Causal DAG)."""

from __future__ import annotations

import json

import torch

from experiments.optimus2.optimus2_model import NODE_COMPOSED, NODE_LOCAL_OVERRIDE
from experiments.optimus3.wake_sleep_core import (
    NeuralSearchGuide,
    WakeSleepPrometheusCore,
    evaluate_wake_sleep_benchmark,
)
from experiments.optimus3.world_composition import (
    ALL_COMPOSITION_TASKS,
    BIRTH_PRIMITIVE_IDS,
    CAUSAL_BASE_PRIMITIVE_ID,
    CAUSAL_REVISION_DELTA,
    COMP_MODULUS,
    COMP_TRAIN_XS,
    COMP_UNSEEN_XS,
    GEN1_TASKS,
    GEN2_TASKS,
    LOCAL_OVERRIDE_DELTA,
    PRIMITIVE_TABLES,
    make_multilevel_causal_spec,
    verify_world_composition_integrity,
)


def test_world_composition_uniqueness_disjointness_and_zero_aliases() -> None:
    assert COMP_MODULUS == 61
    assert set(COMP_TRAIN_XS).isdisjoint(COMP_UNSEEN_XS)
    assert sorted(COMP_TRAIN_XS + COMP_UNSEEN_XS) == list(range(COMP_MODULUS))
    assert len(BIRTH_PRIMITIVE_IDS) == 8 and len(PRIMITIVE_TABLES) == 8
    assert len(GEN1_TASKS) == 24 and all(t.depth in (3, 4) for t in GEN1_TASKS)
    assert len(GEN2_TASKS) == 16 and all(t.depth in (5, 6) for t in GEN2_TASKS)
    assert len(ALL_COMPOSITION_TASKS) == 40

    audit = verify_world_composition_integrity(check_depth4_aliases=True)
    assert audit["all_full_tables_unique"] is True
    assert audit["all_train_signatures_unique"] is True
    assert audit["gen1_zero_shorter_or_multi_aliases"] is True
    assert audit["gen2_zero_depth_le4_aliases"] is True
    assert audit["unrelated_zero_base0_aliases"] is True

    spec = make_multilevel_causal_spec()
    for tid in spec["target_gen2_task_ids"]:
        assert spec["changed_rows_per_target"][tid] >= 50


def test_zero_discrete_table_parameters_and_head_expansion() -> None:
    torch.manual_seed(13)
    model = WakeSleepPrometheusCore(num_values=COMP_MODULUS, d_model=64, init_slots=8, max_slots=64, init_rank=24, seed=13)
    assert model.verify_zero_discrete_tables() is True
    for name, p in model.named_parameters():
        if "align_logits" in name:
            continue
        assert p.shape != (COMP_MODULUS, COMP_MODULUS), f"Found forbidden discrete table parameter: {name}"

    # Verify NeuralSearchGuide dynamic head expansion preserves prior logits identically
    sx = torch.tensor([COMP_TRAIN_XS], dtype=torch.long)
    sy = torch.tensor([GEN1_TASKS[0].train_ys], dtype=torch.long)
    with torch.no_grad():
        out_before = model.guide(sx, sy, model.dag_core.symbol_basis)
    diff = model.guide.expand_num_ops(14, seed=77)
    assert diff == 0.0 and model.guide.num_ops == 14
    with torch.no_grad():
        out_after = model.guide(sx, sy, model.dag_core.symbol_basis)
    assert (out_before["op_logits"] - out_after["op_logits"][:, :8]).abs().max().item() < 1e-6
    assert (out_before["rev_op_logits"] - out_after["rev_op_logits"][:, :8]).abs().max().item() < 1e-6


def test_strict_budget_enforcement_and_determinism() -> None:
    torch.manual_seed(17)
    dev = torch.device("cpu")
    model = WakeSleepPrometheusCore(num_values=COMP_MODULUS, d_model=64, init_slots=8, max_slots=64, init_rank=24, seed=17).to(dev)
    birth_acc = model.train_birth_primitives(dev, seed=17)
    assert birth_acc == 1.0

    hard_task = GEN2_TASKS[6]  # raw depth 6 -> unreachable from 8 birth primitives under tiny budgets
    for b in (0, 1, 13, 64, 192):
        for use_guide in (True, False):
            prog1, ev1, ok1 = model.synthesize_task(hard_task.train_xs, hard_task.train_ys, budget=b, use_guide=use_guide)
            prog2, ev2, ok2 = model.synthesize_task(hard_task.train_xs, hard_task.train_ys, budget=b, use_guide=use_guide)
            assert ev1 <= b, f"Budget exceeded: {ev1} > {b}"
            assert (prog1, ev1, ok1) == (prog2, ev2, ok2), "Synthesis must be deterministic!"


def test_sleep_mdl_abstraction_preservation_and_3level_live_causal_dag() -> None:
    dev = torch.device("cpu")
    model = WakeSleepPrometheusCore(num_values=COMP_MODULUS, d_model=64, init_slots=8, max_slots=64, init_rank=24, seed=29).to(dev)
    assert model.train_birth_primitives(dev, seed=29) == 1.0

    # Feed solved Gen-1 sequences (zero ground-truth motif labels!) into unsupervised Sleep MDL
    solved_gen1 = [t.primitive_seq for t in GEN1_TASKS]
    sleep_info = model.sleep_abstract_and_dream(
        solved_gen1,
        max_new_macros=6,
        min_pair_count=3,
        run_dreaming=False,
        device=dev,
        seed=29,
    )
    assert sleep_info["macros_invented"] == 6
    assert sleep_info["compression_ratio"] > 1.5
    assert sleep_info["mdl_net_savings"] > 0
    assert sleep_info["max_expand_preservation_diff"] < 1e-4
    assert model.dag_core.active_slots == 14
    assert model.guide.num_ops == 14

    # Verify Sleep autonomously discovered 2-level hierarchy: M0=(0,6) -> H0=(M0,2)
    m_l1 = model.find_composed_slot(0, 6)
    assert m_l1 is not None
    m_l2 = model.find_composed_slot(m_l1, 2)
    assert m_l2 is not None
    m1_slot = model.find_composed_slot(1, 7)
    h1_slot = model.find_composed_slot(m1_slot, 3) if m1_slot is not None else None
    assert m1_slot is not None and h1_slot is not None

    # Promote 3-level Gen-2 task T = (H0, H1) = G2_01 -> depth 3 in LIVE Causal DAG!
    t_slot = model.promote_program_to_dag((m_l2, h1_slot), seed=29)
    assert model.dag_depth(t_slot) == 3
    assert model.dag_depends_on(t_slot, CAUSAL_BASE_PRIMITIVE_ID) is True
    assert model.dag_depends_on(h1_slot, CAUSAL_BASE_PRIMITIVE_ID) is False
    assert model.eval_slot_accuracy(t_slot, GEN2_TASKS[1].full_table) == 1.0

    # LIVE 3-level causal revision on base_p=0 (+19 mod 61) with ZERO retraining of macros or T!
    spec = make_multilevel_causal_spec(
        base_id=CAUSAL_BASE_PRIMITIVE_ID,
        delta=CAUSAL_REVISION_DELTA,
        override_delta=LOCAL_OVERRIDE_DELTA,
    )
    unrel_before = model.eval_slot_accuracy(h1_slot, GEN1_TASKS[3].full_table)
    rev_acc = model.revise_base_primitive(CAUSAL_BASE_PRIMITIVE_ID, CAUSAL_REVISION_DELTA, dev, seed=129)
    assert rev_acc == 1.0
    assert model.eval_slot_accuracy(m_l1, spec["macro_l1_revised_table"]) == 1.0
    assert model.eval_slot_accuracy(m_l2, spec["macro_l2_revised_table"]) == 1.0
    assert model.eval_slot_accuracy(t_slot, spec["revised_task_tables"]["G2_01"]) == 1.0
    unrel_after = model.eval_slot_accuracy(h1_slot, GEN1_TASKS[3].full_table)
    assert unrel_before == 1.0 and unrel_after == 1.0

    # Detach macro_L1 via LOCAL_OVERRIDE -> isolates macro_L1 cleanly while base_p=0 stays intact!
    ov_tbl = spec["macro_l1_local_override_table"]
    ov_acc = model.local_override_macro(m_l1, ov_tbl, dev, seed=229)
    assert ov_acc == 1.0
    assert int(model.dag_core.node_mode[m_l1].item()) == NODE_LOCAL_OVERRIDE
    assert int(model.dag_core.node_mode[t_slot].item()) == NODE_COMPOSED
    assert model.eval_slot_accuracy(
        CAUSAL_BASE_PRIMITIVE_ID,
        spec["revised_primitive_tables"][CAUSAL_BASE_PRIMITIVE_ID],
    ) == 1.0

    # Confirm mutating ops[0] AFTER local_override causes exact 0.00e+00 change to macro_L1!
    xs_all = torch.arange(COMP_MODULUS, dtype=torch.long, device=dev)
    with torch.no_grad():
        before_ov = model.dag_core.forward_single(torch.full_like(xs_all, m_l1), xs_all).clone()
        model.dag_core.ops[CAUSAL_BASE_PRIMITIVE_ID].w_down.weight.add_(0.4)
        after_ov = model.dag_core.forward_single(torch.full_like(xs_all, m_l1), xs_all)
    assert torch.allclose(before_ov, after_ov, atol=1e-6)


def test_single_seed_cpu_wake_sleep_pilot_separates_all_controls() -> None:
    res = evaluate_wake_sleep_benchmark(
        seeds=[701],
        device=torch.device("cpu"),
        budget=384,
        birth_dream_steps=220,
        sleep_dream_steps=280,
    )
    # Must be 100% JSON serializable
    encoded = json.dumps(res)
    assert len(encoded) > 100

    assert res["zero_discrete_tables_verified"] is True
    assert res["max_expand_preservation_diff"] < 1e-4
    assert res["macros_invented_mean"] >= 4.0
    assert res["compression_ratio_mean"] > 1.4

    g2 = res["gen2_unseen_solve_rate"]
    g2_evals = res["gen2_evals_used_mean"]
    # Full Prometheus Wake-Sleep must dramatically outperform BOTH matched-budget controls on held-out GEN2!
    assert g2["prometheus_wake_sleep"] >= 0.85, f"Expected strong GEN2 solve rate, got {g2}"
    assert g2["prometheus_wake_sleep"] >= g2["ablation_no_sleep_fixed_prims"] + 0.50, (
        f"Expected large Sleep abstraction gain on GEN2: {g2}"
    )
    assert g2["prometheus_wake_sleep"] >= g2["ablation_blind_with_sleep"] + 0.30, (
        f"Expected large Neural Guide + Dreaming gain on GEN2: {g2}"
    )
    assert g2_evals["prometheus_wake_sleep"] < 0.5 * g2_evals["ablation_blind_with_sleep"], (
        f"Expected >=2x search speedup from Neural Guide: {g2_evals}"
    )

    # 3-Level LIVE Causal DAG Propagation & Local Override guarantees
    assert res["multilevel_causal_prop_acc"] >= 0.99
    assert res["multilevel_unrelated_collateral"] == 0.0
    assert res["local_override_acc"] >= 0.99
    assert res["local_override_parent_keep"] >= 0.99
