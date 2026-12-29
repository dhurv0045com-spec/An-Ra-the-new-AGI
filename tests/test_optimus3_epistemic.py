"""Unit and scientific-integrity tests for ANRQ · Optimus-3 Faculty 2 (Epistemic Active Learning)."""

from __future__ import annotations

import json
import random

import pytest
import torch

from experiments.optimus3 import OP3_PROTOCOL_ID
from experiments.optimus3.contracts import FacultyEvalSummary
from experiments.optimus3.epistemic_agent import (
    DEFAULT_EPS_GRID,
    EpistemicActiveLearner,
    EpistemicActiveMind,
    JointEpistemicEstimator,
    OnlineRegimeFilter,
    RegeneratingBoolSynthesizer,
    build_epistemic_faculty_summary,
    evaluate_epistemic_benchmark,
)
from experiments.optimus3.world_epistemic import (
    ACTION_HOLD_AND_CONFIRM,
    ACTION_REVISE_BELIEF,
    ACTIVE_MODULUS,
    BOOL_PANELS,
    NOISY_ACTIVE_RULES,
    STABLE_NOISY_RATES,
    VOLATILE_CLEAN_RATES,
    NoisyActiveTeacherEpisode,
    make_bool_circuit_episode,
    make_counterfactual_contradiction_batch,
    make_dia34b_cohort,
    make_noisy_active_episodes,
    sample_regime_stream,
    theoretical_moments,
)


def test_multiset_evidence_preservation_under_noise() -> None:
    """2 agreeing observations of (x, y) MUST strictly beat 1 observation under eps > 0."""
    m = ACTIVE_MODULUS
    estimator = JointEpistemicEstimator(num_values=m, eps_grid=(0.15, 0.25))
    # Build two distinct deterministic clean hypotheses disagreeing on x = 0
    h0 = torch.zeros((m, m), dtype=torch.float32)
    h1 = torch.zeros((m, m), dtype=torch.float32)
    for x in range(m):
        h0[x, x % m] = 1.0
        h1[x, (x + 1) % m] = 1.0
    p_clean = torch.stack((h0, h1), dim=0)

    # Single observation supporting h0 at x=0, y=0
    post_1 = estimator.posterior(p_clean, torch.tensor([[0]]), torch.tensor([[0]]))
    # Two independent agreeing confirmations supporting h0 at x=0, y=0
    post_2 = estimator.posterior(p_clean, torch.tensor([[0, 0]]), torch.tensor([[0, 0]]))

    p_h0_one = float(post_1["q_h"][0, 0].item())
    p_h0_two = float(post_2["q_h"][0, 0].item())
    assert p_h0_two > p_h0_one + 0.01, f"Expected 2 confirmations ({p_h0_two}) > 1 ({p_h0_one})"
    assert float(post_2["entropy_h"][0].item()) < float(post_1["entropy_h"][0].item())

    # 2 agreeing (x=0, y=0) vs 1 conflicting (x=0, y=1) MUST break tie in favor of h0!
    # (Optimus-2 deduplicated identical pairs and collapsed this into a 50/50 tie!)
    post_2v1 = estimator.posterior(p_clean, torch.tensor([[0, 0, 0]]), torch.tensor([[0, 0, 1]]))
    assert float(post_2v1["q_h"][0, 0].item()) > 0.70
    assert float(post_2v1["q_h"][0, 0].item()) > float(post_2v1["q_h"][0, 1].item())


def test_order_invariance_and_zero_oracle_isolation() -> None:
    """Verify exact observation order invariance, strict unqueried grading, and pool isolation."""
    m = ACTIVE_MODULUS
    estimator = JointEpistemicEstimator(num_values=m, eps_grid=DEFAULT_EPS_GRID)
    rules_t = torch.tensor(NOISY_ACTIVE_RULES[:8], dtype=torch.long)
    p_clean = torch.nn.functional.one_hot(rules_t, m).float()

    ox_a = torch.tensor([[0, 5, 0, 7, 5]], dtype=torch.long)
    oy_a = torch.tensor([[1, 4, 1, 9, 2]], dtype=torch.long)
    perm = [3, 0, 4, 1, 2]
    ox_b = ox_a[:, perm]
    oy_b = oy_a[:, perm]

    pa = estimator.posterior(p_clean, ox_a, oy_a)
    pb = estimator.posterior(p_clean, ox_b, oy_b)
    for key in ("q_joint", "q_h", "q_eps", "eps_hat", "entropy_h", "pred_clean"):
        assert torch.allclose(pa[key], pb[key], atol=1e-6), f"Order variance detected in {key}"

    # Strict unqueried grading in Suite E1: modifying predictions on queried inputs cannot affect score
    ep = NoisyActiveTeacherEpisode(rule_id=7, noise_rate=0.15, seed=123)
    ep.query_teacher(0)
    ep.query_teacher(5)
    ep.query_teacher(0)  # Re-query
    assert ep.requery_count == 1
    assert ep.total_queries == 3

    true_tbl = list(NOISY_ACTIVE_RULES[7])
    corrupted_on_queried = list(true_tbl)
    corrupted_on_queried[0] = (corrupted_on_queried[0] + 3) % m
    corrupted_on_queried[5] = (corrupted_on_queried[5] + 4) % m
    c1, t1 = ep.evaluate_clean_unqueried(true_tbl)
    c2, t2 = ep.evaluate_clean_unqueried(corrupted_on_queried)
    assert t1 == m - 2  # Only 2 distinct inputs queried out of 13
    assert (c1, t1) == (c2, t2) == (m - 2, m - 2)

    # Strict DIA-34B pool isolation (24 initial + 136 pool + 96 inaccessible held-out)
    b_ep = make_bool_circuit_episode("parity_5way", seed=99)
    oracle = b_ep.make_query_oracle()
    # Querying a reserved/initial input outside the 136-input pool must raise
    outside = next(x for x in range(256) if x not in b_ep.query_pool)
    with pytest.raises(ValueError, match="outside"):
        oracle(outside)
    # Duplicate query must raise
    first_x = b_ep.query_pool[0]
    y0 = oracle(first_x)
    assert y0 in (0, 1)
    with pytest.raises(ValueError, match="Duplicate"):
        oracle(first_x)
    # Exceeding budget 12 must raise
    for x in b_ep.query_pool[1:12]:
        oracle(x)
    with pytest.raises(ValueError, match="budget"):
        oracle(b_ep.query_pool[12])


def test_e3_matched_moments_causality_and_sign_invariance() -> None:
    """Confirm E3 regimes match 1-step disagreement and filter is strictly causal & sign-invariant."""
    m_st = theoretical_moments(*STABLE_NOISY_RATES)
    m_vo = theoretical_moments(*VOLATILE_CLEAN_RATES)
    assert abs(m_st["disagreement_rate"] - m_vo["disagreement_rate"]) < 1e-12
    assert abs(m_st["disagreement_rate"] - 0.216976) < 1e-5
    assert abs(m_st["c1"] - m_vo["c1"]) < 1e-12
    assert m_st["c2"] > m_vo["c2"] + 0.20  # Higher-order lag-2 differs strongly!

    filt = OnlineRegimeFilter()
    pub, _, _ = sample_regime_stream(77, 8, 8, "cpu", regime="stable_noisy")

    # Strict causality: mutating objects >= 5 must NOT alter predictions on objects < 5
    pub_mut = pub.clone()
    pub_mut[:, 5:, :] = 1 - pub_mut[:, 5:, :]
    out_a = filt.infer_stream(pub, adaptive=True)
    out_b = filt.infer_stream(pub_mut, adaptive=True)
    assert torch.allclose(out_a["next_report_prob"][:, :5, :], out_b["next_report_prob"][:, :5, :], atol=1e-6)
    assert torch.allclose(out_a["h_hat"][:, :5], out_b["h_hat"][:, :5], atol=1e-6)

    # Exact global bit-flip symmetry: flipping 0 <-> 1 leaves regime rates & epistemic features identical
    out_flip = filt.decide_on_contradiction(1 - pub, adaptive=True)
    out_orig = filt.decide_on_contradiction(pub, adaptive=True)
    assert torch.allclose(out_orig["h_hat"], out_flip["h_hat"], atol=1e-6)
    assert torch.allclose(out_orig["e_hat"], out_flip["e_hat"], atol=1e-6)
    assert torch.allclose(out_orig["features"], out_flip["features"], atol=1e-6)
    assert torch.allclose(out_orig["p_revise"], out_flip["p_revise"], atol=1e-6)


def test_e1_noisy_active_clears_g3_and_adapts_requery() -> None:
    """Fast 1-seed E1 proof: beats random by >= +15pp at 15% noise AND re-queries more at 25% vs 0%."""
    dev = torch.device("cpu")
    seed = 701
    torch.manual_seed(seed)
    learner = EpistemicActiveLearner(ACTIVE_MODULUS, num_hypotheses=64, eps_grid=DEFAULT_EPS_GRID).to(dev)
    em_info = learner.fit_em_bank(seed, steps=340, batch_size=128, lr=0.14, device=dev)
    assert em_info["distinct_slots"] == 64

    # Direct Optimus-2 G3 Rematch: 15% teacher noise, K=3
    eps_eig = make_noisy_active_episodes(seed, 0.15, trials_per_rule=3, tag="g3test")
    eps_rnd = make_noisy_active_episodes(seed, 0.15, trials_per_rule=3, tag="g3test")
    ok_e = tot_e = ok_r = tot_r = 0
    for idx, (ep_e, ep_r) in enumerate(zip(eps_eig, eps_rnd)):
        rng = random.Random(f"test-e1-rnd-{seed}-{idx}")
        for qi in range(3):
            qx = learner.select_query(
                ep_e.queried_xs,
                ep_e.observed_ys,
                remaining_budget=3 - qi,
                allow_requery=True,
                use_two_step=True,
                device=dev,
            )
            ep_e.query_teacher(qx)
            ep_r.query_teacher(rng.choice([x for x in range(ACTIVE_MODULUS) if x not in ep_r.queried_xs]))
        with torch.no_grad():
            pe = learner.posterior(torch.tensor([ep_e.queried_xs]), torch.tensor([ep_e.observed_ys]))["pred_clean"][0].argmax(-1).tolist()
            pr = learner.posterior(torch.tensor([ep_r.queried_xs]), torch.tensor([ep_r.observed_ys]))["pred_clean"][0].argmax(-1).tolist()
        ce, te = ep_e.evaluate_clean_unqueried(pe)
        cr, tr = ep_r.evaluate_clean_unqueried(pr)
        ok_e += ce
        tot_e += te
        ok_r += cr
        tot_r += tr

    eig_acc = ok_e / float(tot_e)
    rnd_acc = ok_r / float(tot_r)
    margin = eig_acc - rnd_acc
    assert margin >= 0.15, f"Expected EIG margin >= +15pp over random, got {margin:+.4f} ({eig_acc:.4f} vs {rnd_acc:.4f})"

    # Adaptive re-query check: re-queries strictly more under 25% noise than 0% noise (K=4)
    req_rates: dict[float, float] = {}
    for eps in (0.00, 0.25):
        eps_list = make_noisy_active_episodes(seed, eps, trials_per_rule=1, tag="reqtest")
        req = qtot = 0
        for ep in eps_list:
            for qi in range(4):
                qx = learner.select_query(
                    ep.queried_xs,
                    ep.observed_ys,
                    remaining_budget=4 - qi,
                    allow_requery=True,
                    use_two_step=True,
                    device=dev,
                )
                ep.query_teacher(qx)
            req += ep.requery_count
            qtot += ep.total_queries
        req_rates[eps] = req / float(qtot)

    assert req_rates[0.00] == 0.0, f"Expected zero wasted re-queries at 0% noise, got {req_rates[0.00]}"
    assert req_rates[0.25] > req_rates[0.00], f"Expected re-querying under 25% noise > 0% noise, got {req_rates}"


def test_e2_dia34b_regen_beats_controls_and_clears_parity_guard() -> None:
    """RegeneratingBoolSynthesizer must beat adaptive_noregen & controls and clear the parity guard."""
    synth = RegeneratingBoolSynthesizer()
    cohort = make_dia34b_cohort(seed=701, worlds_per_panel=8, budget=12)
    arms = ("adaptive_regen", "random_regen", "planned_regen", "adaptive_noregen")
    exact = {a: 0 for a in arms}
    parity_res: dict[str, list[float]] = {a: [] for a in arms}

    for ep in cohort:
        init_cache = synth.synthesize_committee(ep.initial_mask, ep.initial_labels, use_gf2=True)
        for arm in arms:
            res = synth.solve_episode(
                ep,
                arm=arm,
                initial_cache=(init_cache if arm != "adaptive_noregen" else None),
            )
            assert res["queries_used"] == 12
            if arm == "adaptive_noregen":
                assert res["regen_count"] == 0
            else:
                assert res["regen_count"] == 2
            exact[arm] += int(res["exact"])
            if ep.panel_for_eval == "parity_5way":
                parity_res[arm].append(float(res["reserved_acc"]))

    assert exact["adaptive_regen"] > exact["adaptive_noregen"], f"Expected regen > noregen: {exact}"
    assert exact["adaptive_regen"] > exact["random_regen"], f"Expected adaptive > random: {exact}"
    assert exact["adaptive_regen"] >= exact["planned_regen"], f"Expected adaptive >= planned: {exact}"

    par_ad = sum(parity_res["adaptive_regen"]) / float(len(parity_res["adaptive_regen"]))
    par_rn = sum(parity_res["random_regen"]) / float(len(parity_res["random_regen"]))
    assert (par_ad - par_rn) >= -0.02, f"Parity guard violated: adaptive={par_ad:.4f} vs random={par_rn:.4f}"


def test_e3_regime_disambiguation_and_switch_adaptation() -> None:
    """OnlineRegimeFilter must separate Stable-Noisy vs Volatile-Clean and beat static on switches."""
    dev = torch.device("cpu")
    filt = OnlineRegimeFilter().to(dev)
    train_info = filt.fit_metacog_policy(701, dev, n_train_lives=180, num_objects=12, steps=200)
    assert train_info["train_contradictions"] > 500

    with torch.no_grad():
        pub_st, _, _ = make_counterfactual_contradiction_batch(9001, 96, 16, dev, regime="stable_noisy")
        pub_vo, _, _ = make_counterfactual_contradiction_batch(9001, 96, 16, dev, regime="volatile_clean")
        out_st = filt.decide_on_contradiction(pub_st, adaptive=True)
        out_vo = filt.decide_on_contradiction(pub_vo, adaptive=True)

        p_rev_st = float(out_st["p_revise"][:, -1, 4].mean().item())
        p_rev_vo = float(out_vo["p_revise"][:, -1, 4].mean().item())
        gap = p_rev_vo - p_rev_st
        assert p_rev_st < 0.40, f"Stable-Noisy should hold & confirm, got p_revise={p_rev_st:.4f}"
        assert p_rev_vo > 0.70, f"Volatile-Clean should revise belief, got p_revise={p_rev_vo:.4f}"
        assert gap >= 0.45, f"Expected regime separation gap >= 0.45, got {gap:.4f}"

        # Midway switches: adaptive Brier must strictly beat static lifetime filter
        tail = slice(12, None)
        for sw in ("stable_to_volatile", "volatile_to_stable"):
            pub_sw, _, _ = sample_regime_stream(9100, 96, 16, dev, regime=sw)
            y = pub_sw[:, :, 1:].float()
            b_ad = float(((filt.infer_stream(pub_sw, adaptive=True)["next_report_prob"][:, :, :-1] - y) ** 2)[:, tail].mean().item())
            b_st = float(((filt.infer_stream(pub_sw, adaptive=False)["next_report_prob"][:, :, :-1] - y) ** 2)[:, tail].mean().item())
            assert b_ad < b_st, f"Adaptive switch Brier ({b_ad:.5f}) did not beat static ({b_st:.5f}) on {sw}"


def test_unified_benchmark_contract_and_determinism() -> None:
    """Verify `EpistemicActiveMind`, `evaluate_epistemic_benchmark`, JSON export, and determinism."""
    mind = EpistemicActiveMind()
    assert isinstance(mind.active_learner, EpistemicActiveLearner)
    assert isinstance(mind.bool_synthesizer, RegeneratingBoolSynthesizer)
    assert isinstance(mind.regime_filter, OnlineRegimeFilter)

    r1 = evaluate_epistemic_benchmark(
        [701],
        torch.device("cpu"),
        e1_em_steps=200,
        e1_trials=1,
        e2_worlds_per_panel=4,
        e3_eval_lives=48,
        e3_eval_objects=12,
        e3_train_steps=140,
    )
    r2 = evaluate_epistemic_benchmark(
        [701],
        torch.device("cpu"),
        e1_em_steps=200,
        e1_trials=1,
        e2_worlds_per_panel=4,
        e3_eval_lives=48,
        e3_eval_objects=12,
        e3_train_steps=140,
    )

    # JSON serializability check
    encoded = json.dumps(r1)
    assert len(encoded) > 100

    # All required contract metric keys present
    required_keys = [
        "eig_k3_clean_mean",
        "random_k3_clean_mean",
        "passive_k3_clean_mean",
        "eig_k3_margin_vs_random",
        "unknown_noise_eig_mean",
        "unknown_noise_fixed_eps_mean",
        "requery_rate_noisy_vs_clean",
        "adaptive_regen_exact_rate",
        "random_regen_exact_rate",
        "planned_regen_exact_rate",
        "adaptive_noregen_exact_rate",
        "parity_reserved_acc_adaptive_vs_random",
        "counterfactual_p_revise_stable_noisy",
        "counterfactual_p_revise_volatile_clean",
        "regime_separation_gap",
        "switch_brier_adaptive_vs_static",
        "utility_regret_vs_always_revise",
    ]
    for k in required_keys:
        assert k in r1, f"Missing required benchmark key: {k}"
        assert r1[k] == r2[k], f"Non-deterministic value for {k}: {r1[k]} != {r2[k]}"

    summary = build_epistemic_faculty_summary(r1)
    assert isinstance(summary, FacultyEvalSummary)
    assert summary.protocol_id == OP3_PROTOCOL_ID
    assert summary.seeds == [701]
