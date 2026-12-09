"""GAUNTLET: Active qualification, negative-discovery, milestone diagnosis, causal audit & feedback engine.

Machine-readable integration with Palantiri Level 7:
  Hypothesis -> GAUNTLET pre-train qualification -> Palantiri execution ->
  GAUNTLET milestone & post-train causal audit -> Auditable corrective feedback -> Independent confirmation.
"""

from __future__ import annotations

import math
import time
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from anra_v5.elendril.representation import UTF8
from anra_v5.palantiri import (
    decode_generated_bytes,
    sanitize_for_json,
    validate_byte_decoder_resilience,
    validate_fp16_autocast_forward_backward,
)
from experiments.x7.objectives import _encode
from experiments.x8.data import (
    audit_curator_identifiability,
    build_x8_split_catalog,
    public_oracle_solve,
    verify_x8_split_custody,
    x8_training_batch,
)
from experiments.x8.hexcore import (
    ContractiveOperatorBank,
    DecoupledCompetenceRouter,
    GSNPExpandableDSRLayer,
    PureInternalStoppingController,
    VerifierResidualStoppingController,
    associative_affine_scan,
    compute_public_structural_residual,
    counterfactual_bisection_localize,
    exact_hankel_rank_q,
    exact_spectral_norm,
    sequential_affine_scan,
    verify_geometry_invariants,
)
from experiments.x8.models import (
    X8HexCoreCognitiveModel,
    build_x8_model,
    parameter_parity_report,
)
from experiments.x8.objectives import build_x8_optimizer, compute_x8_loss

GAUNTLET_SCHEMA = "anra-x8-gauntlet-v1"


# =============================================================================
# 1. Negative-Discovery Regression Suite (HEXCORE Counterexamples -> GAUNTLET)
# =============================================================================


def run_negative_discovery_suite() -> dict[str, Any]:
    """Turn verified HEXCORE negative discoveries (CE-14/17/24/30/31/32, Thm-13, D02) into live testers."""
    results: dict[str, dict[str, Any]] = {}

    # CE-14: Grounded Verifier-Residual Stopping vs Pure Internal Confidence Collapse
    v_ctrl = VerifierResidualStoppingController()
    p_ctrl = PureInternalStoppingController(threshold=0.75)
    # Adversarial case: high internal confidence (0.98) on structurally invalid output (residual=1.0)
    res_bad = torch.tensor([1.0, 1.0, 0.0, 0.0])
    conf = torch.tensor([0.98, 0.95, 0.96, 0.92])
    marg = torch.tensor([0.90, 0.85, 0.88, 0.80])
    ent = torch.tensor([0.05, 0.08, 0.06, 0.10])
    expected_halt = torch.tensor([False, False, True, True])
    v_halt = v_ctrl(res_bad, conf, marg, ent) > 0.0
    p_halt = p_ctrl.should_halt(conf)
    v_acc = float((v_halt == expected_halt).float().mean().item())
    p_acc = float((p_halt == expected_halt).float().mean().item())
    results["CE14_verifier_residual_stopping"] = {
        "passed": bool(v_acc == 1.0 and p_acc < 1.0),
        "verifier_stopping_acc": v_acc,
        "pure_internal_stopping_acc": p_acc,
        "gain": v_acc - p_acc,
    }

    # CE-17 / CE-24: Exact SNF / Hankel Identifiability Audit (rejects degenerate rank-1 matrices)
    id_ok = audit_curator_identifiability()
    rank_deg = exact_hankel_rank_q([[1, 2, 3], [2, 4, 6], [3, 6, 9]])
    results["CE17_CE24_curator_identifiability"] = {
        "passed": bool(id_ok["full_rank_identifiable"] and rank_deg == 1),
        "operator_bank_audit": id_ok,
        "degenerate_matrix_rank": rank_deg,
    }

    # CE-30 / N09: GSNPExpandableDSRLayer Post-AdamW Nullspace Invariance & Full-Rank Expansion
    torch.manual_seed(7)
    dsr = GSNPExpandableDSRLayer(in_features=8, hidden_features=12, out_features=4, expand_width=8)
    x_t0 = torch.randn(32, 8)
    y_t0_before = dsr(x_t0).detach().clone()
    c0 = dsr.commit_task(x_t0)
    # Saturating second task in same full-rank space triggers expansion
    x_t1 = torch.randn(32, 8) + 2.0
    c1 = dsr.commit_task(x_t1)
    opt = torch.optim.AdamW(dsr.parameters(), lr=1e-2)
    loss_t1 = F.mse_loss(dsr(x_t1), torch.ones(32, 4))
    loss_t1.backward()
    dsr.project_and_enforce_()
    opt.step()
    drift = dsr.enforce_post_step_invariance_()
    # Verify exact invariance on base_l1 projection over protected Q1
    q1 = dsr.base_l1.protected_basis
    residual_drift = float(((dsr.base_l1.weight.detach() - dsr.base_l1.snapshot_weight) @ q1).norm().item())
    results["CE30_N09_dsr_invariance_and_expansion"] = {
        "passed": bool(residual_drift <= 1e-5 and c1["expanded"] and dsr.num_expansions >= 1),
        "post_step_subspace_drift": residual_drift,
        "commit_t0": c0,
        "commit_t1": c1,
        "enforced_drift": drift,
    }

    # CE-31 / N07: DecoupledCompetenceRouter prevents gradient starvation when alpha -> 0.001
    torch.manual_seed(11)
    router = DecoupledCompetenceRouter(d_model=16, init_bias=-7.0)  # alpha ~ 0.0009
    q = torch.randn(8, 16)
    z_lang = torch.randn(8, 5, requires_grad=True)
    # Make z_lang confidently wrong on target 0 (predicts class 1 strongly)
    with torch.no_grad():
        z_lang.zero_()
        z_lang[:, 1] = 6.0
    z_state_n07 = torch.randn(8, 5, requires_grad=True)
    targets = torch.zeros(8, dtype=torch.long)
    _, alpha = router(q, z_lang, z_state_n07)
    n07_loss, n07_stats = router.decoupled_training_loss(z_lang, z_state_n07, alpha, targets)
    n07_grad = torch.autograd.grad(n07_loss, z_state_n07, retain_graph=False)[0].norm().item()

    z_state_naive = torch.randn(8, 5, requires_grad=True)
    z_mix_naive, _ = router(q, z_lang.detach(), z_state_naive)
    naive_loss = F.cross_entropy(z_mix_naive, targets)
    naive_grad = torch.autograd.grad(naive_loss, z_state_naive, retain_graph=False)[0].norm().item()
    results["CE31_N07_router_anti_starvation"] = {
        "passed": bool(n07_grad > naive_grad * 50.0 and n07_grad > 1e-2),
        "alpha_mean": float(alpha.detach().mean().item()),
        "n07_state_grad_norm": float(n07_grad),
        "naive_state_grad_norm": float(naive_grad),
        "grad_ratio": float(n07_grad / max(1e-12, naive_grad)),
        "n07_stats": n07_stats,
    }

    # CE-32 / N08: Trajectory Supervision + Public Oracle Exactness
    traj_batch = x8_training_batch(7, 0, recipe="curator_identifiable", batch_size=8, trajectory_supervision=True)
    n_traj = sum(1 for r in traj_batch if r.get("trajectory_steps"))
    oracle_checked = [r for r in traj_batch if r.get("family") == "X8_COMP_ALGEBRA"]
    oracle_ok = all(public_oracle_solve(r["prompt"]) == r["target"] for r in oracle_checked)
    bisect = counterfactual_bisection_localize(
        [1, 2, 3, 9, 10, 11, 12, 13], [1, 2, 3, 4, 5, 6, 7, 8]
    )
    ce19_erasure = counterfactual_bisection_localize(
        [1, 2, 3, 9, 5, 6, 7, 8], [1, 2, 3, 4, 5, 6, 7, 8]
    )
    results["CE32_N08_trajectory_and_bisection"] = {
        "passed": bool(
            n_traj >= 2
            and oracle_ok
            and bisect["diverged"]
            and bisect["first_fault_step"] == 3
            and bisect["queries"] <= 4
            and not ce19_erasure["diverged"]
        ),
        "trajectory_rows": n_traj,
        "oracle_exact": oracle_ok,
        "bisection_result": bisect,
        "ce19_erasure_blind_spot_confirmed": not ce19_erasure["diverged"],
    }

    # Thm-13: Contractive Operator Bank Spectral Bound vs Unconstrained Explosion
    torch.manual_seed(19)
    polar_bank = ContractiveOperatorBank(num_ops=4, state_dim=8, geometry="polar_l2", contraction_cap=0.95)
    simp_bank = ContractiveOperatorBank(num_ops=4, state_dim=8, geometry="delta1", contraction_cap=0.95)
    inv_polar = verify_geometry_invariants(polar_bank)
    inv_simp = verify_geometry_invariants(simp_bank)
    unconstrained = torch.randn(8, 8) * 1.5
    unconstrained_pow_spec = float(exact_spectral_norm(torch.matrix_power(unconstrained, 8)).item())
    polar_ops, _ = polar_bank.operators(contractive=True)
    polar_pow_spec = float(exact_spectral_norm(torch.matrix_power(polar_ops[0], 8)).item())
    results["THM13_contractive_cone_stability"] = {
        "passed": bool(inv_polar["passed"] and inv_simp["passed"] and polar_pow_spec <= 1.0 and unconstrained_pow_spec > 5.0),
        "polar_invariants": inv_polar,
        "simplex_invariants": inv_simp,
        "polar_power8_spec": polar_pow_spec,
        "unconstrained_power8_spec": unconstrained_pow_spec,
    }

    # D02: Parallel Associative Affine Scan Forward + Backward Parity
    torch.manual_seed(41)
    A = 0.25 * torch.randn(2, 16, 6, 6, requires_grad=True)
    b = 0.25 * torch.randn(2, 16, 6, requires_grad=True)
    y_seq = sequential_affine_scan(A, b)
    y_par = associative_affine_scan(A, b)
    fwd_err = float((y_seq - y_par).abs().max().item())
    gA_seq, gb_seq = torch.autograd.grad(y_seq.sum(), (A, b), retain_graph=True)
    gA_par, gb_par = torch.autograd.grad(y_par.sum(), (A, b))
    bwd_err = float(max((gA_seq - gA_par).abs().max().item(), (gb_seq - gb_par).abs().max().item()))
    results["D02_associative_scan_parity"] = {
        "passed": bool(fwd_err <= 1e-4 and bwd_err <= 1e-4),
        "max_forward_abs_error": fwd_err,
        "max_backward_abs_error": bwd_err,
    }

    # Level-7 0xB5 Byte Decoding Resilience Shield
    byte_shield = validate_byte_decoder_resilience(decode_generated_bytes)
    results["L7_lossy_byte_decoder_0xB5"] = {
        "passed": bool(byte_shield.get("passed", False)),
        "details": sanitize_for_json(byte_shield),
    }

    all_passed = all(v["passed"] for v in results.values())
    return {
        "schema": GAUNTLET_SCHEMA,
        "suite": "negative_discovery_and_invariants",
        "all_passed": all_passed,
        "passed_count": sum(1 for v in results.values() if v["passed"]),
        "total_count": len(results),
        "tests": results,
    }


# =============================================================================
# 2. Pre-Training Qualification Gate
# =============================================================================


def qualify_pretrain(
    architecture: str,
    objective: str,
    recipe: str,
    *,
    scale: str = "tiny",
    device: str = "cpu",
    seed: int = 7,
) -> dict[str, Any]:
    """Automatic GAUNTLET pre-training gate preventing defective configs from burning GPU compute."""
    t0 = time.perf_counter()
    defects: list[str] = []
    dev = torch.device(device)
    model = build_x8_model(architecture, scale=scale, seed=seed).to(dev)
    cases = x8_training_batch(
        seed,
        0,
        recipe=recipe,
        batch_size=4,
        trajectory_supervision=(objective in ("n08-trajsup-ce", "hexcore-combined")),
    )

    # 1. Forward + backward + optimizer update check
    model.train()
    opt = build_x8_optimizer(model, objective=objective, lr=1e-4)
    opt.zero_grad(set_to_none=True)
    loss, loss_metrics = compute_x8_loss(model, cases, objective=objective)
    if not torch.isfinite(loss).item():
        defects.append("non_finite_initial_loss")
    loss.backward()

    # Check active gradients on HEXCORE modules if present
    hexcore_grad_norms: dict[str, float] = {}
    if isinstance(model, X8HexCoreCognitiveModel):
        for name, p in model.named_parameters():
            if any(k in name for k in ("hexcore_router", "hexcore_executor", "dsr_layer")):
                gn = float(p.grad.detach().norm().item()) if p.grad is not None else 0.0
                if not math.isfinite(gn):
                    defects.append(f"non_finite_grad:{name}")
                hexcore_grad_norms[name] = gn
        active_hex = sum(1 for v in hexcore_grad_norms.values() if v > 0.0)
        if active_hex == 0:
            defects.append("zero_hexcore_gradients")
        if model.use_dsr and model.dsr_layer is not None:
            model.dsr_layer.project_and_enforce_()
    opt.step()
    if isinstance(model, X8HexCoreCognitiveModel) and model.use_dsr and model.dsr_layer is not None:
        model.dsr_layer.enforce_post_step_invariance_()

    # 2. FP16 autocast shield check (catches -1e9 / c10::Half overflows)
    def _autocast_loss(m: nn.Module) -> torch.Tensor:
        l, _ = compute_x8_loss(m, cases[:2], objective=objective)
        return l

    fp16_check = validate_fp16_autocast_forward_backward(model, _autocast_loss)
    if not fp16_check.get("passed", False):
        defects.append(f"fp16_autocast_failed:{fp16_check.get('defects', [])}")

    # 3. Unified output normalization + lossy 0xB5-safe generation check
    model.eval()
    with torch.no_grad():
        ids, _, pos, mask, ends = _encode(cases[:2], max_length=getattr(model, "max_ctx", 640), device=dev)
        out = model(ids, pos, mask, prompt_end_positions=ends)
        probs = out["p_unified"]
        if not bool(torch.isfinite(probs).all().item()):
            defects.append("non_finite_p_unified")
        if not bool(torch.allclose(probs.sum(dim=-1), torch.ones_like(probs[..., 0]), atol=1e-4)):
            defects.append("unnormalized_p_unified")
        gens = model.generate_bytes_batch([cases[0]["prompt"]], max_new_bytes_list=[12])
        if not isinstance(gens, list) or len(gens) != 1:
            defects.append("generation_contract_failed")

    # 4. Split custody + Curator identifiability
    splits = build_x8_split_catalog(per_split=8, seed=80801)
    split_audit = verify_x8_split_custody(splits)
    if not split_audit.get("passed", False):
        defects.append("split_leakage_detected")
    curator_audit = audit_curator_identifiability()
    if not curator_audit["full_rank_identifiable"]:
        defects.append("curator_unidentifiable")

    # 5. Parameter parity report
    parity = parameter_parity_report(scale=scale)
    if not parity["sham_parity_ok"]:
        defects.append("sham_parameter_parity_violation")

    return sanitize_for_json(
        {
            "schema": GAUNTLET_SCHEMA,
            "stage": "pretrain_qualification",
            "architecture": architecture,
            "objective": objective,
            "recipe": recipe,
            "scale": scale,
            "passed": len(defects) == 0,
            "defects": defects,
            "loss_metrics": loss_metrics,
            "active_hexcore_params_with_grad": sum(1 for v in hexcore_grad_norms.values() if v > 0.0),
            "fp16_autocast_passed": bool(fp16_check.get("passed", False)),
            "split_disjoint": bool(split_audit.get("passed", False)),
            "curator_identifiable": bool(curator_audit["full_rank_identifiable"]),
            "sham_parity_delta": parity["sham_parity_delta"],
            "elapsed_seconds": time.perf_counter() - t0,
        }
    )


# =============================================================================
# 3. In-Training Milestone Diagnostics
# =============================================================================


def _evaluate_gold_logp_and_exact(
    model: nn.Module,
    cases: Sequence[Mapping[str, Any]],
    *,
    max_new_bytes: int = 96,
    include_predictions: bool = False,
) -> dict[str, Any]:
    """Compute teacher-forced mean gold log-likelihood and lossy-safe greedy exact match."""
    if not cases:
        return {"n": 0, "exact_acc": 0.0, "mean_gold_logp": 0.0, "valid_syntax_rate": 0.0}
    device = next(model.parameters()).device
    ctx = int(getattr(model, "max_ctx", 640))
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            ids, eligible, pos, mask, ends = _encode(cases, max_length=ctx, device=device)
            out = model(ids, pos, mask, prompt_end_positions=ends)
            lp = out["log_p_unified"][:, :-1].float()
            tgt = ids[:, 1:].long()
            el = eligible[:, 1:].bool()
            tok_lp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            mean_logp = float((tok_lp * el.float()).sum().item() / el.float().sum().clamp_min(1.0).item())
            alpha_mean = float(out["router_alpha"].mean().item()) if "router_alpha" in out else 0.0
            frac_low = float((out["router_alpha"] < 0.05).float().mean().item()) if "router_alpha" in out else 0.0

            prompts = [str(c["prompt"]) for c in cases]
            bounds = [max_new_bytes] * len(cases)
            preds = model.generate_bytes_batch(prompts, max_new_bytes_list=bounds)
    finally:
        model.train(was_training)

    exact = 0
    syntax_ok = 0
    residuals = []
    if not isinstance(preds, (list, tuple)) or len(preds) != len(cases):
        raise ValueError("Gauntlet requires exactly one decoder result per case")
    predictions = []
    for i, (pred, case) in enumerate(zip(preds, cases, strict=True)):
        if not isinstance(pred, Mapping) or not isinstance(pred.get("text"), str):
            raise ValueError(f"Gauntlet decoder result {i} requires a string text field")
        pred_s = pred["text"].strip()
        target_s = str(case["target"]).strip()
        is_exact = pred_s == target_s and pred.get("valid_utf8") is not False
        if is_exact:
            exact += 1
        res = compute_public_structural_residual(pred_s)
        residuals.append(res)
        if res == 0.0:
            syntax_ok += 1

        if include_predictions:
            predictions.append({
                "case_id": case.get("case_id", i), "prediction": pred_s, "gold": target_s,
                "exact": is_exact, "structural_residual": res,
                "valid_utf8": pred.get("valid_utf8"), "terminated_by_eos": pred.get("terminated_by_eos"),
                "bound_bytes": pred.get("bound_bytes"), "generated_bytes": pred.get("generated_bytes"),
            })

    n = len(cases)
    return {
        "n": n,
        "exact_acc": exact / n,
        "mean_gold_logp": mean_logp,
        "valid_syntax_rate": syntax_ok / n,
        "mean_structural_residual": sum(residuals) / n,
        "alpha_mean": alpha_mean,
        "frac_alpha_lt_005": frac_low,
        **({"predictions": predictions} if include_predictions else {}),
    }


def diagnose_milestone(
    model: nn.Module,
    *,
    step: int,
    loss_metrics: Mapping[str, Any],
    dev_cases: Sequence[Mapping[str, Any]],
    prior_cases: Sequence[Mapping[str, Any]] | None = None,
    baseline_prior_acc: float | None = None,
) -> dict[str, Any]:
    """Lightweight in-training GAUNTLET milestone probe detecting failure modes early."""
    dev_eval = _evaluate_gold_logp_and_exact(model, dev_cases[:16])
    flags: list[str] = []

    total_loss = float(loss_metrics.get("total_loss", 0.0))
    if not math.isfinite(total_loss):
        flags.append("NON_FINITE_LOSS")

    if isinstance(model, X8HexCoreCognitiveModel) and not model.is_sham:
        if dev_eval["frac_alpha_lt_005"] > 0.90:
            flags.append("ROUTER_COLLAPSE")

    if step >= 16 and dev_eval["exact_acc"] < 0.05 and dev_eval["mean_gold_logp"] < -3.5:
        flags.append("PRIMITIVE_DEFICIT")

    prior_eval = None
    if prior_cases:
        prior_eval = _evaluate_gold_logp_and_exact(model, prior_cases[:16])
        if baseline_prior_acc is not None and (baseline_prior_acc - prior_eval["exact_acc"]) > 0.25:
            flags.append("CATASTROPHIC_FORGETTING")

    return sanitize_for_json(
        {
            "schema": GAUNTLET_SCHEMA,
            "stage": "milestone_diagnosis",
            "step": int(step),
            "loss_metrics": dict(loss_metrics),
            "dev_probe": dev_eval,
            "prior_probe": prior_eval,
            "flags": flags,
        }
    )


# =============================================================================
# 4. Post-Training Complete-Model Causal Audit & Efficiency Measurement
# =============================================================================


def evaluate_complete_model(
    model: nn.Module,
    *,
    dev_cases: Sequence[Mapping[str, Any]],
    transfer_cases: Sequence[Mapping[str, Any]],
    voi_cases: Sequence[Mapping[str, Any]],
    prior_cases: Sequence[Mapping[str, Any]] | None = None,
    include_predictions: bool = False,
) -> dict[str, Any]:
    """Post-training GAUNTLET complete-model behavioral, causal ablation, and efficiency audit."""
    t0 = time.perf_counter()
    kwargs = {"include_predictions": True} if include_predictions else {}
    dev_res = _evaluate_gold_logp_and_exact(model, dev_cases, **kwargs)
    transfer_res = _evaluate_gold_logp_and_exact(model, transfer_cases, **kwargs)
    voi_res = _evaluate_gold_logp_and_exact(model, voi_cases, **kwargs)
    prior_res = _evaluate_gold_logp_and_exact(model, prior_cases, **kwargs) if prior_cases else None

    # Causal ablation battery on HEXCORE models (verifies mechanism actually drives output!)
    ablations: dict[str, Any] = {}
    flags: list[str] = []
    if isinstance(model, X8HexCoreCognitiveModel):
        modes = ["disable_state_transport", "disable_attention", "invert_router", "disable_contractive"]
        if model.use_dsr:
            modes.append("disable_dsr")
        probe_subset = list(dev_cases[:12])
        paired_baseline = _evaluate_gold_logp_and_exact(model, probe_subset)
        base_lp = paired_baseline["mean_gold_logp"]
        for mode in modes:
            with model.ablate_mechanism(mode):
                ab = _evaluate_gold_logp_and_exact(model, probe_subset)
            delta_lp = base_lp - ab["mean_gold_logp"]
            delta_acc = paired_baseline["exact_acc"] - ab["exact_acc"]
            ablations[mode] = {
                "n_paired": len(probe_subset),
                "baseline_exact_acc": paired_baseline["exact_acc"],
                "baseline_mean_gold_logp": base_lp,
                "ablated_exact_acc": ab["exact_acc"],
                "ablated_mean_gold_logp": ab["mean_gold_logp"],
                "acc_drop": delta_acc,
                "gold_logp_drop": delta_lp,
            }
        # Flag bypassed state pathway if disabling state transport causes near-zero change
        st_effect = abs(ablations["disable_state_transport"]["gold_logp_drop"])
        if not model.is_sham and st_effect < 1e-4:
            flags.append("BYPASSED_MECHANISM")
        if not model.is_sham and dev_res["frac_alpha_lt_005"] > 0.90:
            flags.append("ROUTER_COLLAPSE")

    if transfer_res["exact_acc"] < 0.10 and dev_res["exact_acc"] < 0.15:
        flags.append("TERMINAL_UNIDENTIFIABILITY")

    return sanitize_for_json(
        {
            "schema": GAUNTLET_SCHEMA,
            "stage": "complete_model_evaluation",
            "dev": dev_res,
            "transfer_extrapolation": transfer_res,
            "voi_metacognition": voi_res,
            "prior_retention": prior_res,
            "causal_ablations": ablations,
            "flags": flags,
            "eval_seconds": time.perf_counter() - t0,
        }
    )


# =============================================================================
# 5. Auditable Feedback & Corrective Action Routing (Never Self-Modifies Rules!)
# =============================================================================


def recommend_corrective_action(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Deterministic preregistered GAUNTLET feedback rule mapping diagnosed weaknesses -> corrective arm.

    Rules are fixed prior to execution; never alters scoring rules or auto-promotes on dev.
    """
    flag_counts: dict[str, int] = {}
    for rec in records:
        for flag in rec.get("flags", ()):
            flag_counts[flag] = flag_counts.get(flag, 0) + 1

    # Priority-ordered deterministic corrective mapping
    if flag_counts.get("ROUTER_COLLAPSE", 0) > 0 or flag_counts.get("BYPASSED_MECHANISM", 0) > 0:
        selected = {
            "trigger_flag": "ROUTER_COLLAPSE_OR_BYPASS",
            "corrective_arm": "G-N07-RESCUE",
            "architecture": "H-INT+",
            "objective": "n07-decoupled-ce",
            "recipe": "curator_identifiable",
            "rationale": "Detected inactive/collapsed state pathway; apply N07 decoupled confident-error residual supervision.",
        }
    elif flag_counts.get("CATASTROPHIC_FORGETTING", 0) > 0:
        selected = {
            "trigger_flag": "CATASTROPHIC_FORGETTING",
            "corrective_arm": "G-N09-DSR-RESCUE",
            "architecture": "H-MEM+",
            "objective": "hexcore-dsr-continual",
            "recipe": "continual_stream",
            "rationale": "Detected prior-task forgetting; deploy N09 GSNPExpandableDSRLayer with CE-30 invariance.",
        }
    elif flag_counts.get("PRIMITIVE_DEFICIT", 0) > 0 or flag_counts.get("TERMINAL_UNIDENTIFIABILITY", 0) > 0:
        selected = {
            "trigger_flag": "TERMINAL_UNIDENTIFIABILITY",
            "corrective_arm": "G-N08-TRAJSUP-CURATOR",
            "architecture": "H-INT+",
            "objective": "hexcore-combined",
            "recipe": "curator_identifiable",
            "rationale": "Detected multi-hop/primitive deficit under terminal supervision; route to N08 trajectory supervision + Curator identifiable pairs.",
        }
    else:
        selected = {
            "trigger_flag": "NO_CRITICAL_DEFECT",
            "corrective_arm": "G-ACTIVE-VOI-VERIFY",
            "architecture": "H-INT+",
            "objective": "hexcore-combined",
            "recipe": "curator_active_voi",
            "rationale": "All monitored pathways active and stable; verify active VOI + grounded stopping generalization.",
        }

    return sanitize_for_json(
        {
            "schema": GAUNTLET_SCHEMA,
            "stage": "corrective_decision",
            "auditable_preregistered_rules": True,
            "auto_promoted_confirm": False,
            "flag_counts": flag_counts,
            "decision": selected,
        }
    )
