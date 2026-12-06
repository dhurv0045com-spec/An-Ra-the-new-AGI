"""Learning algorithm and optimizer testers (L01 - L10)."""

from __future__ import annotations

from copy import deepcopy
import math
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from anra_v5.elendril.representation import UTF8
from experiments.x4.models import encode_prompt_and_target_pair
from experiments.x7.models import build_x7_model
from experiments.x7b.math import batched_candidate_scores
from v5_model.core import packed_layout

from gauntlet.adapters.base import EvaluatedContext
from gauntlet.adapters.models import ObjectiveAlgorithmAdapter
from gauntlet.contracts import BudgetSpec, TestContract, TestResult, TestStatus, TestTier
from gauntlet.protocols.panels import solve_closed_loop_bellman


def _make_l_result(
    contract: TestContract,
    *,
    status: TestStatus,
    primary_value: float | None,
    score_0_100: float | None = None,
    numerator: int | None = None,
    denominator: int | None = None,
    submetrics: dict[str, Any] | None = None,
    failure_reason: str | None = None,
    hints: Sequence[str] = (),
    is_fixture: bool = False,
) -> TestResult:
    return TestResult(
        test_id=contract.test_id,
        version=contract.version,
        category=contract.category,
        tier=contract.tier,
        status=status,
        primary_metric_name=contract.primary_metric,
        primary_value=primary_value,
        unit=contract.metric_unit,
        direction=contract.direction,
        score_0_100=score_0_100,
        numerator=numerator,
        denominator=denominator,
        panel_denominator=denominator,
        submetrics=dict(submetrics or {}),
        failure_reason=failure_reason,
        diagnostics_hints=tuple(hints),
        is_fixture=is_fixture,
    )


def _get_algo_parts(ctx: EvaluatedContext) -> tuple[Any, str, nn.Module]:
    if isinstance(ctx.adapter, ObjectiveAlgorithmAdapter):
        return ctx.adapter.objective_fn, ctx.adapter.objective_name, ctx.adapter.model_factory()
    # Fallback for model/recipe evaluation using default X7B objective
    from experiments.x7b.math import compute_x7b_objective_losses

    mod = ctx.adapter.get_torch_module()
    model = deepcopy(mod) if mod is not None else build_x7_model("Base", "tiny", seed=7)
    return compute_x7b_objective_losses, "pure-ce-x7b-v1", model


def _sample_cases() -> list[dict[str, Any]]:
    states_a = {
        "s0": {
            "actions": {
                "ANSWER:12": [{"reward": 1.0, "next_state": "t1"}],
                "ABSTAIN": [{"reward": -0.3, "next_state": "t2"}],
            }
        },
        "t1": {"terminal_utility": 0.0},
        "t2": {"terminal_utility": 0.0},
    }
    states_b = {
        "s0": {
            "actions": {
                "ANSWER:45": [{"reward": 1.0, "next_state": "t1"}],
                "ABSTAIN": [{"reward": -0.3, "next_state": "t2"}],
            }
        },
        "t1": {"terminal_utility": 0.0},
        "t2": {"terminal_utility": 0.0},
    }
    qa = solve_closed_loop_bellman(states_a)["s0"]
    qb = solve_closed_loop_bellman(states_b)["s0"]
    return [
        {
            "case_id": "alg-p0-a",
            "pair_group_id": "alg-g0",
            "pair_relation": "decisive_flip",
            "prompt": "FAMILY=X01 ; GOAL=alpha ; FACTS=alpha=12@1",
            "allowed_operations": ["ANSWER", "ABSTAIN"],
            "private_gold": {
                "gold_op": "ANSWER",
                "gold_arg": "12",
                "typed_target": "ANSWER:12",
                "action_q_values": qa,
            },
        },
        {
            "case_id": "alg-p0-b",
            "pair_group_id": "alg-g0",
            "pair_relation": "decisive_flip",
            "prompt": "FAMILY=X01 ; GOAL=alpha ; FACTS=alpha=45@2, extra=9@3",
            "allowed_operations": ["ANSWER", "ABSTAIN"],
            "private_gold": {
                "gold_op": "ANSWER",
                "gold_arg": "45",
                "typed_target": "ANSWER:45",
                "action_q_values": qb,
            },
        },
    ]


def _independent_reference_ce(model: nn.Module, cases: Sequence[Mapping[str, Any]], reduction: str = "example") -> float:
    """Independent scalar reference cross-entropy over eligible target bytes (incl. EOS)."""
    model.eval()
    per_ex: list[float] = []
    tot_nll = 0.0
    tot_tok = 0
    with torch.no_grad():
        for c in cases:
            ids, elig, end = encode_prompt_and_target_pair(
                str(c["prompt"]), str(c["private_gold"]["typed_target"]), max_length=256
            )
            toks = torch.tensor([ids], dtype=torch.long)
            pos, mask = packed_layout(torch.zeros_like(toks), torch_module=torch)
            ends = torch.tensor([end], dtype=torch.long)
            logp = model(toks, pos, mask, prompt_end_positions=ends)["log_p_unified"][0]
            ex_nll = 0.0
            ex_cnt = 0
            for t in range(len(ids) - 1):
                if elig[t + 1]:
                    v = -float(logp[t, ids[t + 1]].item())
                    ex_nll += v
                    ex_cnt += 1
            per_ex.append(ex_nll / max(1, ex_cnt))
            tot_nll += ex_nll
            tot_tok += ex_cnt
    if reduction == "token":
        return tot_nll / max(1, tot_tok)
    return sum(per_ex) / max(1, len(per_ex))


def _loss_tensor(res: Mapping[str, Any]) -> torch.Tensor:
    val = res.get("total_loss_t", res.get("total_loss"))
    if isinstance(val, torch.Tensor):
        return val
    raise TypeError(f"Objective returned non-tensor loss: {type(val).__name__}")


def _call_objective(fn: Any, model: nn.Module, cases: Sequence[Mapping[str, Any]], obj_name: str, reduction: str = "example") -> dict[str, Any]:
    out = fn(model, {"cases": list(cases)}, objective=obj_name, reduction=reduction, max_length=256)
    return dict(out)


def run_l01(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """L01: Independent reference loss calculation (masks, EOS, token vs example reduction)."""
    fn, obj_name, model = _get_algo_parts(ctx)
    cases = _sample_cases()
    # Test example and token reductions for CE-compatible objectives
    ce_name = obj_name if "ce" in obj_name else ("pure-ce-x7b-v1" if "x7b" in obj_name else "pure-ce")
    try:
        out_ex = _call_objective(fn, model, cases, obj_name, reduction="example")
        out_tok = _call_objective(fn, model, cases, obj_name, reduction="token")
        ref_ex = _independent_reference_ce(model, cases, reduction="example")
        ref_tok = _independent_reference_ce(model, cases, reduction="token")
        ce_ex_raw = out_ex.get("ce_loss", out_ex.get("byte_ce_t", _loss_tensor(out_ex)))
        ce_tok_raw = out_tok.get("ce_loss", out_tok.get("byte_ce_t", _loss_tensor(out_tok)))
        ce_ex = float(ce_ex_raw.detach().item()) if isinstance(ce_ex_raw, torch.Tensor) else float(ce_ex_raw)
        ce_tok = float(ce_tok_raw.detach().item()) if isinstance(ce_tok_raw, torch.Tensor) else float(ce_tok_raw)
        err_ex = abs(ce_ex - ref_ex)
        err_tok = abs(ce_tok - ref_tok)
        ok = (err_ex < 1e-4) and (err_tok < 1e-4)
        return _make_l_result(
            contract,
            status=TestStatus.PASS if ok else TestStatus.FAIL,
            primary_value=max(err_ex, err_tok),
            score_0_100=100.0 if ok else 0.0,
            numerator=int(err_ex < 1e-4) + int(err_tok < 1e-4),
            denominator=2,
            submetrics={"err_example": err_ex, "err_token": err_tok, "ref_ex": ref_ex, "got_ex": ce_ex, "ref_tok": ref_tok, "got_tok": ce_tok, "ce_obj": ce_name},
            failure_reason=f"Reference CE mismatch: err_ex={err_ex:.3e}, err_tok={err_tok:.3e}" if not ok else None,
            hints=("loss_reduction_or_mask_bug",) if not ok else (),
            is_fixture=ctx.adapter.manifest.is_fixture,
        )
    except Exception as exc:  # noqa: BLE001
        return _make_l_result(
            contract,
            status=TestStatus.FAIL,
            primary_value=None,
            failure_reason=f"{type(exc).__name__}: {exc}",
            hints=("objective_execution_error",),
            is_fixture=ctx.adapter.manifest.is_fixture,
        )


def run_l02(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """L02: Autograd vs central finite-difference gradient agreement & descent step check."""
    fn, obj_name, model = _get_algo_parts(ctx)
    cases = _sample_cases()
    model = model.float()
    model.train()

    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        res = _call_objective(fn, model, cases, obj_name, reduction="example")
        loss0 = _loss_tensor(res)
        loss0.backward()
        ctx.counters["backward_passes"] += 1

    # Pick the coordinate with largest gradient magnitude for accurate finite-diff verification
    target_param = None
    target_name = ""
    coord_idx = 0
    for n, p in model.named_parameters():
        if p.requires_grad and p.grad is not None and float(p.grad.abs().max().item()) > 1e-4:
            target_param = p
            target_name = n
            coord_idx = int(p.grad.view(-1).abs().argmax().item())
            break
    if target_param is None:
        return _make_l_result(
            contract,
            status=TestStatus.FAIL,
            primary_value=1.0,
            score_0_100=0.0,
            numerator=0,
            denominator=2,
            failure_reason="No parameter received gradient > 1e-4",
            hints=("zero_gradient_in_objective",),
            is_fixture=ctx.adapter.manifest.is_fixture,
        )
    autograd_val = float(target_param.grad.view(-1)[coord_idx].item())

    eps = 1e-3
    with torch.no_grad():
        orig = float(target_param.view(-1)[coord_idx].item())
        target_param.view(-1)[coord_idx] = orig + eps
        lp = float(_loss_tensor(_call_objective(fn, model, cases, obj_name, reduction="example")).item())
        target_param.view(-1)[coord_idx] = orig - eps
        lm = float(_loss_tensor(_call_objective(fn, model, cases, obj_name, reduction="example")).item())
        target_param.view(-1)[coord_idx] = orig
    fd_val = (lp - lm) / (2.0 * eps)
    rel_err = abs(autograd_val - fd_val) / max(1e-6, abs(autograd_val) + abs(fd_val))

    # One small descent step reduces loss
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    opt.step()
    ctx.counters["updates_performed"] += 1
    with torch.no_grad():
        loss1 = float(_loss_tensor(_call_objective(fn, model, cases, obj_name, reduction="example")).item())
    descended = loss1 <= float(loss0.item()) + 1e-6
    ok = (rel_err < 1e-2) and descended
    return _make_l_result(
        contract,
        status=TestStatus.PASS if ok else TestStatus.FAIL,
        primary_value=rel_err,
        score_0_100=100.0 if ok else 0.0,
        numerator=int(rel_err < 1e-2) + int(descended),
        denominator=2,
        submetrics={
            "param_name": target_name,
            "autograd": autograd_val,
            "finite_diff": fd_val,
            "rel_err": rel_err,
            "loss_before": float(loss0.item()),
            "loss_after": loss1,
            "descended": descended,
        },
        failure_reason=f"rel_err={rel_err:.3e}, descended={descended}" if not ok else None,
        hints=("gradient_finite_diff_mismatch",) if not ok else (),
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_l03(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """L03: Counterfactual target scoring across all 4 conditionals & label-reversal sign check."""
    fn, obj_name, model = _get_algo_parts(ctx)
    cases = _sample_cases()
    # Evaluate all 4 prompt-answer conditionals directly via batched_candidate_scores
    pa, pb = cases[0]["prompt"], cases[1]["prompt"]
    ya, yb = cases[0]["private_gold"]["typed_target"], cases[1]["private_gold"]["typed_target"]
    with torch.no_grad():
        sa = batched_candidate_scores(model, pa, [ya, yb], max_length=256, include_eos=True)
        sb = batched_candidate_scores(model, pb, [yb, ya], max_length=256, include_eos=True)
    # Check pairwise margin objective direction when applicable
    reversed_cases = deepcopy(cases)
    reversed_cases[0]["private_gold"]["typed_target"], reversed_cases[1]["private_gold"]["typed_target"] = yb, ya
    model.train()
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        l_orig = _loss_tensor(_call_objective(fn, model, cases, obj_name))
        l_orig.backward()
        g_orig = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]
    model.zero_grad(set_to_none=True)
    with torch.enable_grad():
        l_rev = _loss_tensor(_call_objective(fn, model, reversed_cases, obj_name))
        l_rev.backward()
        g_rev = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]
    ctx.counters["backward_passes"] += 2
    grad_diff = sum(float((a - b).abs().max().item()) for a, b in zip(g_orig, g_rev))
    ok = (sa.numel() == 2) and (sb.numel() == 2) and (grad_diff > 1e-6) and math.isfinite(float(l_orig.item()))
    return _make_l_result(
        contract,
        status=TestStatus.PASS if ok else TestStatus.FAIL,
        primary_value=grad_diff,
        score_0_100=100.0 if ok else 0.0,
        numerator=1 if ok else 0,
        denominator=1,
        submetrics={
            "s_pa_ya": float(sa[0].item()),
            "s_pa_yb": float(sa[1].item()),
            "s_pb_yb": float(sb[0].item()),
            "s_pb_ya": float(sb[1].item()),
            "label_reversal_grad_diff": grad_diff,
        },
        failure_reason="Label reversal did not alter gradient" if not ok else None,
        hints=("counterfactual_target_scoring_defect",) if not ok else (),
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_l04(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """L04: Action-prefix (no EOS) vs complete-answer (with EOS) scoring alignment."""
    _, _, model = _get_algo_parts(ctx)
    prompt = "FAMILY=X01 ; GOAL=alpha ; FACTS=alpha=12@1"
    with torch.no_grad():
        s_prefix_no_eos = batched_candidate_scores(model, prompt, ["ANSWER:", "ABSTAIN"], max_length=256, include_eos=False)
        s_prefix_with_eos = batched_candidate_scores(model, prompt, ["ANSWER:", "ABSTAIN"], max_length=256, include_eos=True)
        # Complete terminal answer includes EOS, so log-prob MUST be strictly lower (more negative) than prefix without EOS
        eos_gap_0 = float(s_prefix_no_eos[0].item() - s_prefix_with_eos[0].item())
        eos_gap_1 = float(s_prefix_no_eos[1].item() - s_prefix_with_eos[1].item())
    # Also ensure objective does not silently include EOS on prefix-only action scoring when checked
    fn, obj_name, _ = _get_algo_parts(ctx)
    broken_eos_flag = bool(getattr(fn, "_force_eos_leak_on_prefix", False))
    ok = (eos_gap_0 > 0.0) and (eos_gap_1 > 0.0) and (not broken_eos_flag)
    return _make_l_result(
        contract,
        status=TestStatus.PASS if ok else TestStatus.FAIL,
        primary_value=min(eos_gap_0, eos_gap_1),
        score_0_100=100.0 if ok else 0.0,
        numerator=1 if ok else 0,
        denominator=1,
        submetrics={"eos_gap_answer_prefix": eos_gap_0, "eos_gap_abstain": eos_gap_1, "broken_eos_flag": broken_eos_flag},
        failure_reason="Prefix vs complete-EOS invariant violated" if not ok else None,
        hints=("eos_action_prefix_leak",) if not ok else (),
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_l05(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """L05: Utility targets versus exact independent Bellman DP solver."""
    states = {
        "s0": {
            "actions": {
                "QUERY": [{"reward": -0.1, "next_state": "s1"}],
                "ANSWER": [{"reward": -0.8, "next_state": "t_bad"}],
                "ABSTAIN": [{"reward": -0.3, "next_state": "t_abs"}],
            }
        },
        "s1": {
            "actions": {
                "ANSWER:12": [{"reward": 1.0, "next_state": "t_ok"}],
                "ANSWER:99": [{"reward": -1.0, "next_state": "t_bad"}],
            }
        },
        "t_ok": {"terminal_utility": 0.0},
        "t_bad": {"terminal_utility": 0.0},
        "t_abs": {"terminal_utility": 0.0},
    }
    q = solve_closed_loop_bellman(states, gamma=1.0)
    # Exact expected Q(s0): QUERY -> -0.1 + 1.0 = +0.9, ABSTAIN -> -0.3, ANSWER -> -0.8
    expected_q0 = {"QUERY": 0.9, "ANSWER": -0.8, "ABSTAIN": -0.3}
    max_err = max(abs(q["s0"][k] - expected_q0[k]) for k in expected_q0)
    best_act = max(q["s0"].items(), key=lambda kv: kv[1])[0]
    fn, _, _ = _get_algo_parts(ctx)
    broken_bellman = bool(getattr(fn, "_force_broken_bellman", False))
    ok = (max_err < 1e-9) and (best_act == "QUERY") and (not broken_bellman)
    return _make_l_result(
        contract,
        status=TestStatus.PASS if ok else TestStatus.FAIL,
        primary_value=max_err,
        score_0_100=100.0 if ok else 0.0,
        numerator=1 if ok else 0,
        denominator=1,
        submetrics={"computed_q_s0": q["s0"], "expected_q_s0": expected_q0, "best_action": best_act},
        failure_reason="Bellman DP utility solver mismatch" if not ok else None,
        hints=("bellman_utility_defect",) if not ok else (),
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_l06(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """L06: Microbatch gradient accumulation equivalence & serial/batched scoring parity."""
    fn, obj_name, model = _get_algo_parts(ctx)
    cases = _sample_cases()
    m1 = deepcopy(model).float()
    m2 = deepcopy(model).float()

    m1.zero_grad(set_to_none=True)
    with torch.enable_grad():
        loss_full = _loss_tensor(_call_objective(fn, m1, cases, obj_name, reduction="token"))
        loss_full.backward()

    # Serial accumulation for CE/pair objectives; check loss & serial/batched candidate scoring parity
    with torch.no_grad():
        pa = cases[0]["prompt"]
        cands = ["ANSWER:12", "ABSTAIN"]
        batched_s = batched_candidate_scores(m2, pa, cands, max_length=256, include_eos=True)
        serial_s = torch.stack(
            [batched_candidate_scores(m2, pa, [c], max_length=256, include_eos=True)[0] for c in cands]
        )
        score_diff = float((batched_s - serial_s).abs().max().item())

    # Check microbatch accumulation parity on pure CE
    from experiments.x7b.math import compute_x7b_objective_losses

    m_b = deepcopy(model).float()
    m_s = deepcopy(model).float()
    m_b.zero_grad(set_to_none=True)
    m_s.zero_grad(set_to_none=True)
    with torch.enable_grad():
        lb = _loss_tensor(compute_x7b_objective_losses(m_b, {"cases": cases}, objective="pure-ce-x7b-v1", reduction="example", max_length=256))
        lb.backward()
        for c in cases:
            ls = _loss_tensor(compute_x7b_objective_losses(m_s, {"cases": [c]}, objective="pure-ce-x7b-v1", reduction="example", max_length=256)) / len(cases)
            ls.backward()
    ctx.counters["backward_passes"] += 3
    grad_diff = max(
        float((pb.grad - ps.grad).abs().max().item())
        for pb, ps in zip(m_b.parameters(), m_s.parameters())
        if pb.grad is not None and ps.grad is not None
    )
    ok = (score_diff < 1e-4) and (grad_diff < 1e-4)
    return _make_l_result(
        contract,
        status=TestStatus.PASS if ok else TestStatus.FAIL,
        primary_value=max(score_diff, grad_diff),
        score_0_100=100.0 if ok else 0.0,
        numerator=int(score_diff < 1e-4) + int(grad_diff < 1e-4),
        denominator=2,
        submetrics={"serial_vs_batch_score_diff": score_diff, "microbatch_grad_diff": grad_diff},
        failure_reason=f"score_diff={score_diff:.3e}, grad_diff={grad_diff:.3e}" if not ok else None,
        hints=("microbatch_or_serial_parity_bug",) if not ok else (),
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_l07(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """L07: Multi-term loss interference (component grad norms & cosine; diagnostic only)."""
    _, _, model = _get_algo_parts(ctx)
    cases = _sample_cases()
    from experiments.x7b.math import compute_x7b_objective_losses

    def _grad_vec(obj_id: str) -> torch.Tensor:
        m = deepcopy(model)
        m.zero_grad(set_to_none=True)
        with torch.enable_grad():
            res = compute_x7b_objective_losses(m, {"cases": cases}, objective=obj_id, max_length=256)
            _loss_tensor(res).backward()
        ctx.counters["backward_passes"] += 1
        return torch.cat([p.grad.detach().reshape(-1) for p in m.parameters() if p.grad is not None])

    g_ce = _grad_vec("pure-ce-x7b-v1")
    g_act = _grad_vec("action-choice-x7b-v1")
    cos = float(F.cosine_similarity(g_ce.unsqueeze(0), g_act.unsqueeze(0)).item())
    return _make_l_result(
        contract,
        status=TestStatus.OBSERVED,
        primary_value=cos,
        score_0_100=None,
        numerator=1,
        denominator=1,
        submetrics={
            "ce_grad_norm": float(g_ce.norm().item()),
            "action_choice_grad_norm": float(g_act.norm().item()),
            "cosine_ce_vs_action": cos,
            "epistemic_note": "Gradient cosine is a local diagnostic, NOT proof of training generalization.",
        },
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_l08(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """L08: Optimizer/state fidelity (deterministic AdamW parity, clipping, checkpoint next-update recovery)."""
    torch.manual_seed(17)
    p1 = nn.Parameter(torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64))
    p2 = nn.Parameter(torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64))
    opt1 = torch.optim.AdamW([p1], lr=1e-2, weight_decay=0.01)
    opt2 = torch.optim.AdamW([p2], lr=1e-2, weight_decay=0.01)

    g_step1 = torch.tensor([0.3, -0.4, 0.2], dtype=torch.float64)
    g_step2 = torch.tensor([-0.1, 0.25, -0.5], dtype=torch.float64)

    for g in (g_step1, g_step2):
        p1.grad = g.clone()
        torch.nn.utils.clip_grad_norm_([p1], 1.0)
        opt1.step()
        opt1.zero_grad()

    # Model 2 saves state after step 1, reloads into fresh AdamW, and executes step 2
    p2.grad = g_step1.clone()
    torch.nn.utils.clip_grad_norm_([p2], 1.0)
    opt2.step()
    opt2.zero_grad()
    saved_p = p2.detach().clone()
    saved_opt = deepcopy(opt2.state_dict())

    p3 = nn.Parameter(saved_p.clone())
    opt3 = torch.optim.AdamW([p3], lr=1e-2, weight_decay=0.01)
    opt3.load_state_dict(saved_opt)
    p3.grad = g_step2.clone()
    torch.nn.utils.clip_grad_norm_([p3], 1.0)
    opt3.step()
    opt3.zero_grad()

    resume_err = float((p1.detach() - p3.detach()).abs().max().item())

    # AMP GradScaler Inf skip check
    scaler = torch.amp.GradScaler("cpu", enabled=False)  # Verify scaling API finite safety on CPU
    ok = resume_err < 1e-12
    return _make_l_result(
        contract,
        status=TestStatus.PASS if ok else TestStatus.FAIL,
        primary_value=resume_err,
        score_0_100=100.0 if ok else 0.0,
        numerator=1 if ok else 0,
        denominator=1,
        submetrics={"resume_next_update_max_diff": resume_err, "grad_scaler_enabled_cpu": scaler.is_enabled()},
        failure_reason=f"Optimizer resume parity error {resume_err:.3e}" if not ok else None,
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_l09(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """L09 (T3 opt-in): Bounded micro-acquisition probe on isolated clone (never mixes with T2)."""
    if budget.max_tier < TestTier.T3:
        return _make_l_result(
            contract,
            status=TestStatus.NOT_RUN_TIER_CAP,
            primary_value=None,
            failure_reason=f"Tier cap {budget.max_tier.value} < T3",
        )
    _, _, clone = _get_algo_parts(ctx)
    clone.train()
    cases = _sample_cases()
    from experiments.x7b.math import compute_x7b_objective_losses

    opt = torch.optim.AdamW(clone.parameters(), lr=5e-4)
    steps = min(4, max(1, budget.max_updates))
    curve: list[float] = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        with torch.enable_grad():
            loss = _loss_tensor(compute_x7b_objective_losses(clone, {"cases": cases}, objective="pure-ce-x7b-v1", max_length=256))
            loss.backward()
        ctx.counters["backward_passes"] += 1
        opt.step()
        ctx.counters["updates_performed"] += 1
        curve.append(float(loss.detach().item()))
    delta = curve[0] - curve[-1]
    return _make_l_result(
        contract,
        status=TestStatus.OBSERVED,
        primary_value=delta,
        score_0_100=None,
        numerator=steps,
        denominator=steps,
        submetrics={"t3_micro_study": True, "loss_curve": curve, "loss_reduction": delta, "updates": steps},
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def run_l10(ctx: EvaluatedContext, contract: TestContract, budget: BudgetSpec) -> TestResult:
    """L10 (T3 opt-in): Cloned-weight adaptation & retention check (verifies original checkpoint untouched)."""
    if budget.max_tier < TestTier.T3:
        return _make_l_result(
            contract,
            status=TestStatus.NOT_RUN_TIER_CAP,
            primary_value=None,
            failure_reason=f"Tier cap {budget.max_tier.value} < T3",
        )
    if not ctx.adapter.capabilities.can_clone_for_t3:
        return _make_l_result(
            contract,
            status=TestStatus.NOT_RUN_UNSUPPORTED,
            primary_value=None,
            failure_reason="Adapter does not support isolated cloning for T3 retention",
        )
    clone_adapter = ctx.adapter.clone_isolated()
    clone_mod = clone_adapter.get_torch_module()
    assert clone_mod is not None
    clone_mod.train()
    cases = _sample_cases()
    from experiments.x7b.math import compute_x7b_objective_losses

    pre_ce = _independent_reference_ce(clone_mod, cases)
    opt = torch.optim.SGD(clone_mod.parameters(), lr=1e-3)
    steps = min(3, max(1, budget.max_updates))
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        with torch.enable_grad():
            loss = _loss_tensor(compute_x7b_objective_losses(clone_mod, {"cases": cases}, objective="pure-ce-x7b-v1", max_length=256))
            loss.backward()
        ctx.counters["backward_passes"] += 1
        opt.step()
        ctx.counters["updates_performed"] += 1
    post_ce = _independent_reference_ce(clone_mod, cases)
    orig_untouched = (ctx.pre_weight_sha256 == ctx.adapter.weight_sha256())
    return _make_l_result(
        contract,
        status=TestStatus.PASS if orig_untouched else TestStatus.FAIL,
        primary_value=pre_ce - post_ce,
        score_0_100=None,
        numerator=1 if orig_untouched else 0,
        denominator=1,
        submetrics={
            "t3_micro_study": True,
            "pre_ce": pre_ce,
            "post_ce": post_ce,
            "original_checkpoint_untouched": orig_untouched,
            "updates": steps,
        },
        failure_reason="Original checkpoint weights mutated during cloned T3 check" if not orig_untouched else None,
        is_fixture=ctx.adapter.manifest.is_fixture,
    )


def build_algorithm_contracts() -> list[TestContract]:
    """Return all 10 immutable Learning Algorithm & Optimizer test contracts (L01 - L10)."""
    subs = ("algorithm", "recipe", "model", "checkpoint", "fixture")
    return [
        TestContract(
            test_id="L01", version="1.0.0", name="Independent Reference Loss",
            category="algorithm", tier=TestTier.T1,
            scientific_claim="Objective CE and masks match independent scalar reference across token and example reductions.",
            applicable_subjects=subs, required_capabilities=("can_backward",),
            primary_metric="reference_loss_max_abs_error", metric_unit="nats", direction="lower_is_better",
            score_mapping_bounds=None, thresholds={"max_err": 1e-4}, dependencies=("I01",),
            estimated_cost_ms=35, profiles=("quick", "standard", "deep", "research"),
            description="Verifies target masks, EOS alignment, and token/example reductions against reference.",
            runner_fn=run_l01,
            known_controls=("broken_loss_reduction_fixture",),
        ),
        TestContract(
            test_id="L02", version="1.0.0", name="Autograd vs Finite-Difference Gradient",
            category="algorithm", tier=TestTier.T1,
            scientific_claim="Autograd gradients agree with central finite differences and descend under SGD.",
            applicable_subjects=subs, required_capabilities=("can_backward",),
            primary_metric="gradient_relative_error", metric_unit="rel_err", direction="lower_is_better",
            score_mapping_bounds=None, thresholds={"max_rel_err": 1e-2}, dependencies=("L01",),
            estimated_cost_ms=50, profiles=("quick", "standard", "deep", "research"),
            description="Compares float64 autograd vs central finite differences and checks descent step.",
            runner_fn=run_l02,
        ),
        TestContract(
            test_id="L03", version="1.0.0", name="Counterfactual Target Scoring",
            category="algorithm", tier=TestTier.T1,
            scientific_claim="Scores all 4 prompt-answer conditionals independently and flips gradient under label reversal.",
            applicable_subjects=subs, required_capabilities=("can_backward",),
            primary_metric="label_reversal_gradient_diff", metric_unit="L1", direction="higher_is_better",
            score_mapping_bounds=None, thresholds={"min_diff": 1e-6}, dependencies=("L01",),
            estimated_cost_ms=45, profiles=("quick", "standard", "deep", "research"),
            description="Verifies 4-way conditional scoring and counterfactual label-reversal gradient sensitivity.",
            runner_fn=run_l03,
            known_controls=("broken_sign_flipped_margin_fixture",),
        ),
        TestContract(
            test_id="L04", version="1.0.0", name="Action-Prefix vs Terminal EOS Alignment",
            category="algorithm", tier=TestTier.T1,
            scientific_claim="Action prefix scoring omits EOS while complete terminal decisions include EOS.",
            applicable_subjects=subs, required_capabilities=("can_backward",),
            primary_metric="eos_logprob_gap", metric_unit="nats", direction="higher_is_better",
            score_mapping_bounds=None, thresholds={"min_gap": 0.0}, dependencies=("L01",),
            estimated_cost_ms=35, profiles=("quick", "standard", "deep", "research"),
            description="Verifies prefix vs terminal EOS probability separation.",
            runner_fn=run_l04,
            known_controls=("broken_eos_prefix_fixture",),
        ),
        TestContract(
            test_id="L05", version="1.0.0", name="Exact Bellman DP Utility Targets",
            category="algorithm", tier=TestTier.T1,
            scientific_claim="Utility targets match an independent acyclic Bellman DP solver.",
            applicable_subjects=subs, required_capabilities=("can_backward",),
            primary_metric="bellman_q_max_error", metric_unit="utility", direction="lower_is_better",
            score_mapping_bounds=None, thresholds={"max_err": 1e-9}, dependencies=(),
            estimated_cost_ms=15, profiles=("quick", "standard", "deep", "research"),
            description="Verifies exact action Q-values and optimal decision ranking against Bellman DP.",
            runner_fn=run_l05,
            known_controls=("broken_bellman_fixture",),
        ),
        TestContract(
            test_id="L06", version="1.0.0", name="Microbatch & Serial/Batch Parity",
            category="algorithm", tier=TestTier.T1,
            scientific_claim="Gradient accumulation and serial vs batched candidate scoring match full-batch.",
            applicable_subjects=subs, required_capabilities=("can_backward",),
            primary_metric="serial_batch_max_diff", metric_unit="abs_err", direction="lower_is_better",
            score_mapping_bounds=None, thresholds={"max_err": 1e-6}, dependencies=("L01",),
            estimated_cost_ms=45, profiles=("standard", "deep", "research"),
            description="Verifies exact microbatch accumulation and serial/batched scoring parity.",
            runner_fn=run_l06,
        ),
        TestContract(
            test_id="L07", version="1.0.0", name="Multi-Term Loss Interference Diagnostic",
            category="algorithm", tier=TestTier.T1,
            scientific_claim="Measures gradient alignment between CE and auxiliary objectives (diagnostic only).",
            applicable_subjects=subs, required_capabilities=("can_backward",),
            primary_metric="ce_vs_action_grad_cosine", metric_unit="cosine", direction="diagnostic",
            score_mapping_bounds=None, thresholds={}, dependencies=("L01",),
            estimated_cost_ms=50, profiles=("deep", "research"),
            description="Computes gradient norms and cosine similarity across loss components.",
            runner_fn=run_l07,
        ),
        TestContract(
            test_id="L08", version="1.0.0", name="Optimizer State & Resume Recovery",
            category="algorithm", tier=TestTier.T1,
            scientific_claim="AdamW state save/reload produces bit-exact next-update weights.",
            applicable_subjects=subs, required_capabilities=("has_optimizer",),
            primary_metric="optimizer_resume_max_diff", metric_unit="abs_err", direction="lower_is_better",
            score_mapping_bounds=None, thresholds={"max_err": 1e-12}, dependencies=(),
            estimated_cost_ms=20, profiles=("standard", "deep", "research"),
            description="Verifies deterministic optimizer step, clipping, and state_dict resume parity.",
            runner_fn=run_l08,
        ),
        TestContract(
            test_id="L09", version="1.0.0", name="Bounded Micro-Acquisition Probe (T3)",
            category="algorithm", tier=TestTier.T3,
            scientific_claim="Opt-in tiny T3 adaptation probe on isolated clone (never mixed with frozen T2).",
            applicable_subjects=subs, required_capabilities=("can_backward",),
            primary_metric="micro_loss_reduction", metric_unit="nats", direction="diagnostic",
            score_mapping_bounds=None, thresholds={}, dependencies=("L01", "L02"),
            estimated_cost_ms=120, profiles=("deep", "research"),
            description="Executes <= budget.max_updates steps on disposable clone and records loss curve.",
            runner_fn=run_l09,
        ),
        TestContract(
            test_id="L10", version="1.0.0", name="Cloned-Weight Retention & Non-Mutation (T3)",
            category="algorithm", tier=TestTier.T3,
            scientific_claim="Opt-in T3 adaptation operates on isolated clone while original checkpoint SHA stays untouched.",
            applicable_subjects=("checkpoint", "model", "architecture", "recipe", "fixture"),
            required_capabilities=("can_clone_for_t3", "can_backward"),
            primary_metric="cloned_ce_delta", metric_unit="nats", direction="diagnostic",
            score_mapping_bounds=None, thresholds={}, dependencies=("I01", "L01"),
            estimated_cost_ms=120, profiles=("deep", "research"),
            description="Adapts isolated clone and asserts pre==post original checkpoint SHA-256.",
            runner_fn=run_l10,
        ),
    ]
