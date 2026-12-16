"""Integration and regression tests for AN-RA HexCore production modules."""

from __future__ import annotations

import torch

from anra.core.hexcore_state import HexCoreStateBlock, health_check as state_health_check
from anra_brain import CausalTransformerV2
from engine import feature_flags
from runtime.system_registry import component_registry
from training.anra_optimizer import build_optimizer_with_report, candidate_report
from training.hexcore_curator import (
    audit_compositional_words,
    generate_curated_compositional_examples,
    health_check as curator_health_check,
)
from training.hexcore_muon import HexCoreMuon
from training.v2_config import V2_HEXCORE_MODEL, V2_MODEL
from training.v2_data_mix import build_v2_training_examples


def test_hexcore_state_block_forward_aux_and_pgc() -> None:
    blk = HexCoreStateBlock(n_embd=64, state_dim=16, num_ops=6)
    x = torch.randn(2, 10, 64)
    y = blk(x)
    assert y.shape == x.shape
    loss = blk.aux_loss()
    assert loss.shape == ()
    assert float(loss.item()) >= 0.0
    (y.pow(2).mean() + loss).backward()
    assert blk.op_bank.grad is not None and blk.op_bank.grad.abs().max().item() > 0.0
    assert blk.router.weight.grad is not None

    pgc = blk.canonicalize_pgc()
    assert pgc["num_ops"] == 6
    assert pgc["adjusted_ops"] == 6
    assert state_health_check()["status"] == "ok"


def test_causal_transformer_v2_hexcore_kv_cache_and_checkpointing() -> None:
    model = CausalTransformerV2(
        vocab_size=128,
        n_embd=64,
        n_head=4,
        n_kv_head=2,
        n_layer=3,
        block_size=32,
        use_hexcore=True,
        hexcore_layers=(1,),
        hexcore_state_dim=16,
        hexcore_num_ops=4,
    )
    model.eval()
    idx = torch.randint(1, 128, (1, 12))
    with torch.no_grad():
        logits_plain, _ = model(idx)

    model.enable_kv_cache()
    with torch.no_grad():
        logits_cached, _ = model(idx)
    model.disable_kv_cache()
    torch.testing.assert_close(logits_plain, logits_cached, atol=1e-4, rtol=1e-4)

    # Gradient checkpointing flow
    model.train()
    model.gradient_checkpointing_enable()
    tgt = torch.randint(1, 128, (1, 12))
    _, ce = model(idx, targets=tgt)
    total = ce + 0.05 * model.hexcore_aux_loss()
    total.backward()
    assert model.hexcore_blocks["1"].op_bank.grad is not None
    model.gradient_checkpointing_disable()
    model.zero_grad()

    cfg = model.model_config()
    assert cfg["use_hexcore"] is True
    assert cfg["hexcore_layers"] == (1,)
    pgc_res = model.canonicalize_hexcore_pgc()
    assert "1" in pgc_res


def test_hexcore_muon_native_activation_and_spectral_guard() -> None:
    model = CausalTransformerV2(
        vocab_size=128,
        n_embd=64,
        n_head=4,
        n_kv_head=2,
        n_layer=2,
        block_size=32,
        use_hexcore=True,
        hexcore_layers=(1,),
        hexcore_state_dim=16,
        hexcore_num_ops=4,
    )
    rep = candidate_report(model)
    muon_entry = next(c for c in rep["candidates"] if c["name"] == "muon")
    assert muon_entry["status"] == "available"

    opt, sel_rep = build_optimizer_with_report(model, optimizer_name="muon", lr=3e-3, weight_decay=0.01)
    assert isinstance(opt, HexCoreMuon)
    assert sel_rep["selected"]["actual"] == "muon"
    assert sel_rep["selected"]["status"] == "active"

    idx = torch.randint(1, 128, (2, 16))
    tgt = torch.randint(1, 128, (2, 16))
    _, loss_before = model(idx, targets=tgt)
    (loss_before + 0.05 * model.hexcore_aux_loss()).backward()
    opt.step()
    opt.zero_grad()
    with torch.no_grad():
        _, loss_after = model(idx, targets=tgt)
    assert loss_after.item() < loss_before.item()

    # State dict roundtrip + spectral ceiling check
    sd = opt.state_dict()
    opt.load_state_dict(sd)
    with torch.no_grad():
        for p in model.hexcore_blocks["1"].op_bank:
            sv = torch.linalg.svdvals(p)
            assert float(sv[0].item()) <= 1.55


def test_hexcore_curator_and_data_mix_integration(tmp_path) -> None:
    assert curator_health_check()["status"] == "ok"
    bad_audit = audit_compositional_words([("a", "b"), ("b", "a"), ("a", "a"), ("b", "b")], ("a", "b"))
    assert bad_audit["is_unimodular"] is False
    assert bad_audit["recommended_anchors"]

    examples, audit = generate_curated_compositional_examples(max_examples=32)
    assert len(examples) == 32
    assert audit["is_unimodular"] is True
    assert audit["nullity"] == 0

    ds_file = tmp_path / "anra_training.txt"
    ds_file.write_text(
        "\n".join(f"H: question {i}\nANRA: answer {i} for clarity." for i in range(25)),
        encoding="utf-8",
    )
    mixed, mix_report = build_v2_training_examples(
        dataset_path=ds_file,
        max_examples=64,
        include_hexcore_compositional=True,
    )
    assert len(mixed) == 64
    assert mix_report.compositional_audit.get("is_unimodular") is True


def test_hexcore_registered_and_default_configs_preserved() -> None:
    assert V2_MODEL.use_hexcore is False
    assert V2_HEXCORE_MODEL.use_hexcore is True
    names = {c.name for c in component_registry()}
    assert "hexcore" in names
    assert feature_flags.is_enabled("hexcore") is True


def test_stinespring_cptp_state_block_stiefel_muon_and_expansion() -> None:
    from anra.core.hexcore_state import StinespringCPTPStateBlock, classify_halting_step

    blk = StinespringCPTPStateBlock(n_embd=64, num_heads=4, head_dim=8, kraus_rank=2, num_ops=4)
    x = torch.randn(2, 6, 64)
    y = blk(x)
    assert y.shape == x.shape
    aux = blk.aux_loss(decoherence_weight=0.25)
    assert float(aux.item()) >= 0.0
    (y.pow(2).mean() + aux).backward()
    assert blk.kraus_bank.grad is not None

    # Test Riemannian Stiefel parameter group inside HexCoreMuon
    opt = HexCoreMuon(
        [
            {"params": [blk.kraus_bank], "use_stiefel": True, "lr": 1e-2},
            {"params": [p for n, p in blk.named_parameters() if n != "kraus_bank"], "use_muon": False, "lr": 1e-3},
        ]
    )
    opt.step()
    opt.zero_grad()

    # Exact Stiefel isometry V^T V = I_d check after retraction
    with torch.no_grad():
        vtv = blk.kraus_bank.transpose(-2, -1) @ blk.kraus_bank
        eye = torch.eye(8).view(1, 1, 8, 8)
        assert float((vtv - eye).abs().max().item()) < 1e-4
        bits = blk.landauer_erasure_bits()
        assert len(bits) == 4 and all(b >= 0.0 for b in bits)

    # Zero-forgetting slot expansion (Q8/Q9/Q10)
    new_idx = blk.expand_operator_slot(freeze_existing=True)
    assert new_idx == 4 and blk.num_ops == 5

    # 3-regime halting classifier sanity (Q7)
    assert classify_halting_step(0.25, 0.5, 0.0, 0.0, step_idx=2) == "IMPROVING"
    assert classify_halting_step(0.0, 0.1, 0.0, 0.0, step_idx=6) == "PRESERVING_HALT"
    assert classify_halting_step(0.5, 0.5, 0.0, 0.0, step_idx=3) == "DAMAGING_CYCLIC_NONCONTRACTIVE"
    assert classify_halting_step(0.2, 0.4, 0.05, 0.0, step_idx=2) == "DAMAGING_ENTROPY_NOISE"
    assert classify_halting_step(0.5, 0.4, 0.0, 0.02, step_idx=2) == "DAMAGING_EXPANSIVE"


def test_polar_vector_state_block_and_transformer_variants() -> None:
    from anra.core.hexcore_state import (
        PolarVectorStateBlock,
        StinespringCPTPStateBlock,
        classify_grounded_thinking_step,
    )

    blk = PolarVectorStateBlock(n_embd=64, num_heads=4, head_dim=8, num_ops=4)
    x = torch.randn(2, 6, 64)
    y = blk(x)
    assert y.shape == x.shape
    aux = blk.aux_loss()
    assert float(aux.item()) >= 0.0
    (y.pow(2).mean() + aux).backward()
    assert blk.ortho_bank.grad is not None and blk.sv_logits.grad is not None

    # Exact singular-value contractivity check ||M_{k,h}||_2 <= 1
    with torch.no_grad():
        blk.retract_orthogonal_()
        M = blk.effective_operators()
        sv = torch.linalg.svdvals(M)
        assert float(sv.max().item()) <= 1.001

    new_idx = blk.expand_operator_slot(freeze_existing=True)
    assert new_idx == 4 and blk.num_ops == 5

    # Verify CausalTransformerV2 wires 'polar_vector', 'stinespring_cptp', and 'dual_fiber' with KV cache!
    from anra.core.hexcore_state import DualFiberStateBlock, sinkhorn_birkhoff_routing

    for variant, cls in (
        ("polar_vector", PolarVectorStateBlock),
        ("stinespring_cptp", StinespringCPTPStateBlock),
        ("dual_fiber", DualFiberStateBlock),
    ):
        model = CausalTransformerV2(
            vocab_size=128,
            n_embd=64,
            n_head=4,
            n_kv_head=2,
            n_layer=2,
            block_size=32,
            use_hexcore=True,
            hexcore_layers=(1,),
            hexcore_state_dim=32,
            hexcore_num_ops=4,
            hexcore_variant=variant,
            hexcore_num_heads=4,
        )
        assert isinstance(model.hexcore_blocks["1"], cls)
        assert model.model_config()["hexcore_variant"] == variant
        model.eval()
        idx = torch.randint(1, 128, (1, 8))
        with torch.no_grad():
            logits_plain, _ = model(idx)
        model.enable_kv_cache()
        with torch.no_grad():
            logits_cached, _ = model(idx)
        model.disable_kv_cache()
        torch.testing.assert_close(logits_plain, logits_cached, atol=1e-4, rtol=1e-4)
        pgc = model.canonicalize_hexcore_pgc()
        assert pgc["1"]["variant"] == variant

    # DualFiberStateBlock exact L2 + L1 dual contraction and slot expansion (Theorem 14)
    df = DualFiberStateBlock(n_embd=64, num_heads=4, head_dim=8, num_ops=4)
    x_df = torch.randn(2, 6, 64)
    y_df = df(x_df)
    assert y_df.shape == x_df.shape
    (y_df.pow(2).mean() + df.aux_loss()).backward()
    assert df.ortho_bank.grad is not None and df.l1_bank.grad is not None
    with torch.no_grad():
        df.retract_dual_fibers_()
        assert float(torch.linalg.svdvals(df.effective_polar_operators()).max().item()) <= 1.001
        assert float(df.l1_bank.abs().sum(dim=-2).max().item()) <= 1.001
    assert df.expand_operator_slot(freeze_existing=True) == 4 and df.num_ops == 5

    # Sinkhorn-Birkhoff doubly-stochastic routing check
    torch.manual_seed(0)
    logits_sk = torch.randn(4, 4, requires_grad=True)
    P_sk = sinkhorn_birkhoff_routing(logits_sk, tau=0.25, iters=60)
    assert torch.allclose(P_sk.sum(dim=-1), torch.ones(4), atol=1e-3)
    assert torch.allclose(P_sk.sum(dim=-2), torch.ones(4), atol=1e-3)
    P_sk.pow(2).sum().backward()
    assert logits_sk.grad is not None

    # Cycle 5 GCR-Gate 6-regime thinking classifier sanity (Problem B / Theorem 12)
    assert classify_grounded_thinking_step(0.2, 0.4, 0.0, 0.0, residual_curr=0.2, residual_prev=0.5) == "USEFUL_PROGRESS"
    assert classify_grounded_thinking_step(0.0, 0.1, 0.0, 0.0, residual_curr=0.0, residual_prev=0.1) == "CORRECT_FIXED_POINT"
    assert classify_grounded_thinking_step(0.0, 0.1, 0.0, 0.0, residual_curr=0.5, residual_prev=0.5) == "WRONG_FIXED_POINT"
    assert classify_grounded_thinking_step(0.2, 0.4, 0.0, 0.0, residual_curr=0.6, residual_prev=0.3) == "SEMANTIC_REGRESSION"
    assert classify_grounded_thinking_step(0.2, 0.4, 0.0, 0.0, identifiability_ambiguity=0.5) == "NEEDS_INFORMATION"
    assert classify_grounded_thinking_step(0.5, 0.2, 0.0, 0.02, residual_curr=0.4, residual_prev=0.3) == "DAMAGING_UNSTABLE"


def test_cycle6_delta_plus_cse_metacog_and_curator() -> None:
    from anra.core.hexcore_state import (
        CSEExpandableLinear,
        DualFiberStateBlock,
        classify_metacognitive_action,
        sinkhorn_birkhoff_routing,
    )
    from training.hexcore_curator import (
        find_relational_bisimulations,
        localize_fault_bisection,
        operator_relational_fingerprint,
    )

    # 1. Theorem 16 DualFiber Delta_+ nonnegativity & extreme-logit bounded Sinkhorn stability
    df_pos = DualFiberStateBlock(n_embd=32, num_heads=2, head_dim=6, num_ops=4, simplex_nonnegative=True)
    with torch.no_grad():
        df_pos.l1_bank.data.sub_(0.5)
        pgc = df_pos.canonicalize_pgc()
        assert pgc["simplex_nonnegative"] is True
        assert pgc["min_simplex_entry"] >= -1e-6
        assert pgc["max_col_l1_norm"] <= 1.001

    extreme_logits = torch.tensor(
        [[50.0, -50.0, 0.0, 10.0], [49.0, -50.0, 0.0, 10.0], [-50.0, 50.0, 1.0, 0.0], [0.0, 0.0, 45.0, -45.0]],
        requires_grad=True,
    )
    P_bounded = sinkhorn_birkhoff_routing(extreme_logits, tau=0.18, iters=20, logit_bound=2.5)
    assert torch.isfinite(P_bounded).all()
    assert torch.allclose(P_bounded.sum(dim=-1), torch.ones(4), atol=1e-2)
    assert torch.allclose(P_bounded.sum(dim=-2), torch.ones(4), atol=1e-2)

    # 2. Theorem 19 CSEExpandableLinear function-preserving orthogonal width expansion
    cse = CSEExpandableLinear(in_features=4, hidden_features=4, out_features=3)
    x_old = torch.randn(8, 4)
    with torch.no_grad():
        y_before = cse(x_old).clone()
        h_old = torch.nn.functional.linear(x_old, cse.w_in)
        rank = cse.record_protected_subspace(h_old)
        assert rank == 4 and cse.remaining_nullity() == 0
        new_h = cse.expand_orthogonal_unit(extra_units=2, freeze_existing_out_cols=True)
        assert new_h == 6 and cse.remaining_nullity() == 2
        y_after = cse(x_old)
        torch.testing.assert_close(y_before, y_after, atol=1e-6, rtol=1e-6)

    # 3. Theorem 18 5-action metacognitive controller
    assert classify_metacognitive_action(delta=0.2, prev_delta=0.4, mass_drift=0.0, verifier_residual=0.2, prev_verifier_residual=0.4) == "CONTINUE"
    assert classify_metacognitive_action(delta=0.0, prev_delta=0.1, mass_drift=0.0, verifier_residual=0.0, challenger_disagreement=0.0) == "TERMINATE_VERIFIED"
    assert classify_metacognitive_action(delta=0.0, prev_delta=0.1, mass_drift=0.0, verifier_residual=0.0, challenger_disagreement=1.0) == "REQUEST_INFO"
    assert classify_metacognitive_action(delta=0.0, prev_delta=0.1, mass_drift=0.0, verifier_residual=0.5) == "REVISE_STEP"
    assert classify_metacognitive_action(delta=0.5, prev_delta=0.2, mass_drift=0.05, verifier_residual=0.1) == "ABORT_UNSTABLE"

    # 4. Theorem 17 Relational Bisimulation Alignment + Problem 4 Fault Bisection
    rigid_ops = [[1, 2, 3, 0], [0, 0, 2, 3]]
    perm = [2, 0, 3, 1]
    inv_perm = [0] * 4
    for i, p in enumerate(perm):
        inv_perm[p] = i
    perm_ops = [[perm[op[inv_perm[s]]] for s in range(4)] for op in rigid_ops]
    assert operator_relational_fingerprint(rigid_ops[0]) == operator_relational_fingerprint(perm_ops[0])
    rba = find_relational_bisimulations(rigid_ops, perm_ops)
    assert rba["aligned"] is True and rba["unique"] is True and rba["solutions"][0] == perm

    # Counterfactual binary bisection localizes step 11 in <= 5 queries on L=16
    trace = list(range(17))
    res = localize_fault_bisection(trace, lambda step, _st: step < 11)
    assert res["fault_detected"] is True and res["localized_step"] == 11 and res["queries_used"] <= 5


def test_cycle7_arct_quotient_and_sgrba() -> None:
    import math
    from anra_brain import CausalTransformerV2
    from anra.core.hexcore_state import ARCTStateBlock
    from training.hexcore_curator import algebraic_quotient_deconvolve, continuous_sgrba_align

    # 1. Theorem 21 ARCTStateBlock orthogonal stream separation: S_lang untouched, S_state non-bypassed
    arct = ARCTStateBlock(n_embd=32, num_heads=2, head_dim=4, num_ops=4)
    assert arct.lang_dim == 24 and arct.state_dim == 8
    x = torch.randn(2, 6, 32)
    y = arct(x)
    assert y.shape == x.shape
    torch.testing.assert_close(y[..., :24], x[..., :24], atol=1e-6, rtol=1e-6)
    pgc = arct.canonicalize_pgc()
    assert pgc["variant"] == "arct" and pgc["min_entry"] >= -1e-6 and pgc["max_col_l1_norm"] <= 1.001

    # CausalTransformerV2 opt-in hexcore_variant='arct' wiring & cache smoke test
    model = CausalTransformerV2(
        vocab_size=64,
        n_embd=32,
        n_head=4,
        n_layer=2,
        block_size=16,
        use_hexcore=True,
        hexcore_layers=(0,),
        hexcore_state_dim=8,
        hexcore_num_ops=4,
        hexcore_num_heads=2,
        hexcore_variant="arct",
    )
    assert isinstance(model.hexcore_blocks["0"], ARCTStateBlock)
    idx = torch.randint(0, 64, (2, 5))
    logits, _ = model(idx)
    assert logits.shape == (2, 5, 64)
    assert torch.isfinite(logits).all()

    # 2. Theorem 22 algebraic_quotient_deconvolve recovers un-witnessed non-invertible merge op
    M0 = [[0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
    M1 = [[1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 1, 1], [0, 0, 0, 0]]  # un-witnessed 2-to-1 merge
    P_10 = [[sum(M0[i][k] * M1[k][j] for k in range(4)) for j in range(4)] for i in range(4)]
    dq = algebraic_quotient_deconvolve({0: M0}, {(1, 0): P_10}, num_ops=2, steps=80)
    assert dq["unresolved_ops"] == []
    err = sum((dq["resolved_ops"][1][i][j] - M1[i][j]) ** 2 for i in range(4) for j in range(4))
    assert err < 1e-4

    # 3. Theorem 24 continuous_sgrba_align recovers unknown O(2) basis + op permutation with 0 anchors
    c, s = math.cos(0.7), math.sin(0.7)
    Q = [[c, -s], [s, c]]
    Qt = [[c, s], [-s, c]]
    A0 = ([[0.54, -0.72], [0.72, 0.54]], [0.3, -0.2])
    A1 = ([[0.85, 0.0], [0.0, -0.85]], [-0.15, 0.4])

    def _conj(op):
        A, b = op
        QA = [[sum(Q[i][k] * A[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
        QAQt = [[sum(QA[i][k] * Qt[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
        Qb = [sum(Q[i][k] * b[k] for k in range(2)) for i in range(2)]
        return (QAQt, Qb)

    B_perm = [_conj(A1), _conj(A0)]  # swapped operator labels!
    res_sg = continuous_sgrba_align([A0, A1], B_perm)
    assert res_sg["aligned"] is True
    assert res_sg["pi"] == [1, 0]
    q_err = sum((res_sg["Q"][i][j] - Q[i][j]) ** 2 for i in range(2) for j in range(2))
    assert q_err < 1e-4


def test_c4_01_causal_pathway_intervention_switches():
    """C4-01: CausalTransformerV2 disable_attention and disable_hexcore toggle cleanly without changing default."""
    model = CausalTransformerV2(
        vocab_size=64,
        n_embd=32,
        n_head=4,
        n_layer=2,
        block_size=16,
        use_hexcore=True,
        hexcore_layers=(0, 1),
        hexcore_state_dim=16,
        hexcore_num_ops=4,
        hexcore_variant="arct",
        hexcore_num_heads=2,
    )
    model.eval()
    idx = torch.randint(1, 64, (2, 8))
    logits_full, _ = model(idx)
    logits_no_attn, _ = model(idx, disable_attention=True)
    logits_no_hex, _ = model(idx, disable_hexcore=True)

    assert logits_full.shape == (2, 8, 64)
    assert not torch.allclose(logits_full, logits_no_attn)
    assert not torch.allclose(logits_full, logits_no_hex)


def test_c4_03_adaptive_cognitive_router_causal_interventions():
    """C4-03: AdaptiveCognitiveRouter cleanly routes and obeys disable_attention/disable_hexcore/invert_router."""
    from anra.core.hexcore_state import AdaptiveCognitiveRouter

    router = AdaptiveCognitiveRouter(d_model=16)
    q = torch.randn(3, 16)
    a = torch.ones(3, 4) * 2.0
    h = torch.ones(3, 4) * -3.0

    routed, alpha = router(q, a, h)
    assert routed.shape == (3, 4)
    assert torch.all((alpha >= 0.0) & (alpha <= 1.0))

    r_no_attn, _ = router(q, a, h, disable_attention=True)
    assert torch.allclose(r_no_attn, alpha * h, atol=1e-6)

    r_no_hex, _ = router(q, a, h, disable_hexcore=True)
    assert torch.allclose(r_no_hex, (1.0 - alpha) * a, atol=1e-6)

    r_inv, alpha_inv = router(q, a, h, invert_router=True)
    assert torch.allclose(alpha_inv, 1.0 - alpha, atol=1e-6)
    assert torch.allclose(r_inv, (1.0 - alpha_inv) * a + alpha_inv * h, atol=1e-6)


def test_c4_05_certified_spectral_guard_defeats_ce25():
    """C4-05: Repaired _apply_spectral_guard catches CE-25 orthogonal-to-ones and Jordan shear spikes."""
    from training.hexcore_muon import _apply_spectral_guard, exact_spectral_norm

    # CE-25: orthogonal to all-ones vector, true sigma = 10.0
    W_ce25 = torch.tensor(
        [[5.0, -5.0, 0.0, 0.0], [-5.0, 5.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
    )
    u_ones = torch.ones(4) / 2.0
    _apply_spectral_guard(W_ce25, u_ones, max_spectral_norm=1.0)
    assert exact_spectral_norm(W_ce25) <= 1.0 + 1e-5

    # Non-normal Jordan shear [[0.5, 5.0], [0.0, 0.5]]
    W_j = torch.tensor([[0.5, 5.0], [0.0, 0.5]])
    _apply_spectral_guard(W_j, None, max_spectral_norm=1.0)
    assert exact_spectral_norm(W_j) <= 1.0 + 1e-5


def test_p0_memoryless_dsr_layer_and_activity_gated_wd():
    """P0 Theorem 26: MemorylessDSRLayer preserves dormant outputs exactly with zero replay and zero WD drift."""
    import torch.nn.functional as F
    from anra.core.hexcore_state import MemorylessDSRLayer
    from training.hexcore_muon import HexCoreMuon

    torch.manual_seed(7)
    layer = MemorylessDSRLayer(in_features=8, hidden_features=4, out_features=4)

    # Skill 0 lives in dims [0, 1]
    x_old = torch.zeros(4, 8)
    x_old[0, 0] = 1.0
    x_old[1, 0] = -1.0
    x_old[2, 1] = 1.0
    x_old[3, 1] = -1.0

    with torch.no_grad():
        y_old_before = layer(x_old).clone()
    layer.consolidate_subspace(x_old, max_in_dims=2, max_hidden_dims=4)

    # Trigger CSE expansion if hidden nullity exhausted
    layer.expand_if_exhausted(extra_units=4, min_nullity=2)
    with torch.no_grad():
        y_old_after_expand = layer(x_old)
    assert torch.allclose(y_old_before, y_old_after_expand, atol=1e-5)

    # Train 30 steps strictly on orthogonal Task 1 (dims [4, 5]) with ZERO replay of x_old!
    x_new = torch.zeros(4, 8)
    x_new[0, 4] = 1.0
    x_new[1, 4] = -1.0
    x_new[2, 5] = 1.0
    x_new[3, 5] = -1.0
    y_target = torch.tensor([0, 1, 2, 3])

    for _ in range(30):
        layer.zero_grad()
        loss = F.cross_entropy(layer(x_new), y_target)
        loss.backward()
        layer.project_gradients_()
        layer.apply_activity_gated_wd_(lr=0.1, weight_decay=0.05)
        with torch.no_grad():
            layer.w1.data.add_(layer.w1.grad, alpha=-0.1)
            layer.w2.data.add_(layer.w2.grad, alpha=-0.1)

    with torch.no_grad():
        y_old_after_train = layer(x_old)
    assert torch.allclose(y_old_before, y_old_after_train, atol=1e-5)

    # Verify HexCoreMuon activity_gated_wd=True causes ZERO decay on dormant rows (grad == 0)
    p = torch.nn.Parameter(torch.tensor([[2.0, 2.0], [3.0, 3.0]]))
    opt = HexCoreMuon([p], lr=0.1, weight_decay=0.5, max_spectral_norm=None, activity_gated_wd=True)
    p.grad = torch.tensor([[0.0, 0.0], [1.0, 0.0]])  # Row 0 completely dormant!
    opt.step()
    assert torch.allclose(p.data[0], torch.tensor([2.0, 2.0]), atol=1e-6)


def test_theorem27_qios_arct_delta1_token_anchored_and_lm_isolation():
    """Theorem 27 + CE-27 + Theorem 21: Delta_1 exact sum==1, no skip slot, token-anchored routing, KV-cache, and exact 0 LM gradient leakage."""
    from anra.core.hexcore_state import ARCTStateBlock

    torch.manual_seed(11)
    # 1. Mass-preserving Delta_1 simplex (col_sum == 1.0) & allow_skip_slot=False removes CE-27 bypass
    blk = ARCTStateBlock(n_embd=32, num_heads=2, head_dim=4, num_ops=4, mass_preserving=True, allow_skip_slot=False)
    assert blk.router.out_features == 4
    with torch.no_grad():
        blk.ops.data.add_(torch.randn_like(blk.ops) * 0.5)
        blk.retract_ops_()
        col_sums = blk.ops.sum(dim=-2)
        assert torch.allclose(col_sums, torch.ones_like(col_sums), atol=1e-5)
        assert float(blk.ops.min().item()) >= -1e-6

    # 2. Token-anchored routing produces identical S_state when attention output x varies across prefixes
    tok_emb = torch.randn(1, 3, 32)
    x_prefix_a = tok_emb + 0.5 * torch.randn(1, 3, 32)
    x_prefix_b = tok_emb + 0.5 * torch.randn(1, 3, 32)
    with torch.no_grad():
        y_a = blk(x_prefix_a, token_embed=tok_emb)
        y_b = blk(x_prefix_b, token_embed=tok_emb)
        torch.testing.assert_close(y_a[..., blk.lang_dim :], y_b[..., blk.lang_dim :], atol=1e-6, rtol=1e-6)

    # 3. CausalTransformerV2(hexcore_variant='arct', hexcore_isolate_lm_head=True) -> exact 0.0 LM-loss gradient on ARCT ops + KV-cache works!
    model = CausalTransformerV2(
        vocab_size=32,
        n_embd=32,
        n_head=4,
        n_layer=2,
        block_size=16,
        use_hexcore=True,
        hexcore_layers=(1,),
        hexcore_state_dim=8,
        hexcore_num_ops=4,
        hexcore_num_heads=2,
        hexcore_variant="arct",
        hexcore_isolate_lm_head=True,
    )
    assert model.model_config()["hexcore_isolate_lm_head"] is True
    model.eval()
    idx = torch.randint(1, 32, (2, 6))
    with torch.no_grad():
        logits_plain, _ = model(idx)
    model.enable_kv_cache()
    with torch.no_grad():
        logits_cached, _ = model(idx)
    model.clear_kv_cache()
    model.disable_kv_cache()
    torch.testing.assert_close(logits_plain, logits_cached, atol=1e-4, rtol=1e-4)

    model.train()
    tgt = torch.randint(1, 32, (2, 6))
    _, lm_loss = model(idx, targets=tgt)
    lm_loss.backward()
    ops_grad = model.hexcore_blocks["1"].ops.grad
    assert ops_grad is None or float(ops_grad.abs().max().item()) == 0.0
