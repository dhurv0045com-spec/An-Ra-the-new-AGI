"""Versioned X7B action objectives and batched candidate likelihoods.

This module is deliberately opt-in. Historical X7 objective behavior and
checkpoint identities remain frozen in :mod:`experiments.x7.objectives`.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence
import time

import torch
import torch.nn.functional as F

from anra_v5.elendril.representation import UTF8
from experiments.x7.objectives import (
    _gold_action_label,
    _forward,
    _gold_ce,
    _encode,
    bellman_action_values as bellman_action_values_v1,
)
from experiments.x4.models import encode_prompt_and_target_pair
from v5_model.core import packed_layout

X7B_OBJECTIVES = (
    "pure-ce-x7b-v1",
    "action-choice-x7b-v1",
    "utility-choice-x7b-v1",
    "adaptive-choice-x7b-v1",
    "exactcf-x7b-v1",
    "fixed-margin-x7b-v1",
    "q-adaptive-margin-x7b-v1",
    "competence-gated-margin-x7b-v1",
    "delayed-gate-margin-control-x7b-v1",
)


def batched_candidate_scores(
    model: torch.nn.Module,
    prompt: str,
    candidates: Sequence[str],
    *,
    max_length: int = 640,
    include_eos: bool | Sequence[bool] = True,
) -> torch.Tensor:
    """Return candidate log likelihoods from one forward pass.

    Candidate rows are independently encoded with right padding. Operation
    prefix events omit EOS; complete terminal decisions include it.
    """
    return batched_prompt_candidate_scores(
        model, [str(prompt)] * len(candidates), candidates,
        max_length=max_length, include_eos=include_eos,
    )


def batched_prompt_candidate_scores(
    model: torch.nn.Module,
    prompts: Sequence[str],
    candidates: Sequence[str],
    *, max_length: int = 640,
    include_eos: bool | Sequence[bool] = True,
) -> torch.Tensor:
    """Batch candidate rows that may each have a different public prompt."""
    if not candidates:
        raise ValueError("at least one candidate is required")
    if len(prompts) != len(candidates):
        raise ValueError("prompts and candidates must have equal length")
    device = next(model.parameters()).device
    rows = []
    eos_flags = ([bool(include_eos)] * len(candidates) if isinstance(include_eos, bool)
                 else [bool(x) for x in include_eos])
    if len(eos_flags) != len(candidates):
        raise ValueError("include_eos must be a bool or match candidate count")
    for prompt, candidate, eos in zip(prompts, candidates, eos_flags):
        ids, eligible, end = encode_prompt_and_target_pair(
            str(prompt), str(candidate), max_length=max_length
        )
        if not eos:
            ids, eligible = ids[:-1], eligible[:-1]
        rows.append((ids, eligible, end))
    width = max(len(r[0]) for r in rows)
    toks = torch.zeros((len(rows), width), dtype=torch.long, device=device)
    eligible = torch.zeros((len(rows), width), dtype=torch.bool, device=device)
    for i, (ids, mask, _) in enumerate(rows):
        toks[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
        eligible[i, : len(mask)] = torch.tensor(mask, dtype=torch.bool, device=device)
    positions, attention = packed_layout(torch.zeros_like(toks), torch_module=torch)
    ends = torch.tensor([r[2] for r in rows], dtype=torch.long, device=device)
    logp = _forward(model, toks, positions, attention, ends)
    nll = F.nll_loss(
        logp[:, :-1].float().reshape(-1, logp.size(-1)),
        toks[:, 1:].reshape(-1), reduction="none",
    ).view(len(rows), -1)
    return -(nll * eligible[:, 1:].float()).sum(-1)


def _choice_loss(model, cases, *, utility: bool, temperature: float, max_length: int, adaptive=False):
    losses = []
    for case in cases:
        gold = case.get("private_gold", {})
        if utility:
            q = gold.get("action_q_values", gold.get("action_utility"))
            if not isinstance(q, Mapping):
                continue
            legal = list(case.get("allowed_operations", q))
            # Q for an operation is the best achievable legal terminal value given that operation.
            op_q={a:max((float(v) for k,v in q.items() if k.split(":")[0]==a),default=None) for a in legal}
            actions=[a for a in legal if op_q[a] is not None]
            values=[op_q[a] for a in actions]
            if len(actions) < 2:
                continue
        else:
            action = _gold_action_label(case)
            legal = list(case.get("allowed_operations", ()))
            operation = str(gold.get("gold_op", ""))
            correct = action if action in legal else operation
            if not correct or correct not in legal:
                continue
            actions = [str(a) for a in legal]
            values = [1.0 if a == correct else 0.0 for a in actions]
        candidates, eos = zip(*(_action_event(a) for a in actions))
        for i, left in enumerate(candidates):
            for j, right in enumerate(candidates):
                if i != j and not eos[i] and right.startswith(left):
                    raise ValueError("legal action prefix events overlap; use disjoint operation labels or complete terminal actions")
        scores = batched_candidate_scores(
            model, str(case["prompt"]), candidates,
            max_length=max_length, include_eos=eos,
        )
        # These are disjoint legal prefix events, or complete action events when
        # an explicit payload is present. Never length-normalize event mass.
        logits = scores
        target = torch.softmax(torch.tensor(values, dtype=torch.float32, device=scores.device) / max(float(temperature), 1e-6), 0)
        if adaptive:
            q=logits.new_tensor(values)
            best=q.argmax()
            margins=(q[best]-q).clamp(min=0,max=2.)
            mask=q<q[best]
            if mask.any():losses.append(F.relu(margins[mask]-(logits[best]-logits[mask])).mean())
        else:
            losses.append(-(target * torch.log_softmax(logits, 0)).sum())
    if not losses:
        raise ValueError("X7B action objective requires labeled legal alternatives")
    return torch.stack(losses).mean(), len(losses)


def _action_event(action: str) -> tuple[str, bool]:
    """Encode an action event and whether it is terminal.

    Operation labels denote a disjoint operation-prefix event; `ANSWER` maps to
    `ANSWER:` and its eventual payload is conditionally generated afterward.
    A colon plus payload denotes a complete terminal decision and includes EOS.
    """
    value = str(action)
    if value == "ANSWER":
        return "ANSWER:", False
    if value in ("QUERY", "RETRIEVE", "ABSTAIN"):
        return value, False
    return value, ":" in value and not value.endswith(":")


def _paired_q(qmap, action):
    if not isinstance(qmap, Mapping):
        return None
    key = action if action in qmap else action.split(":", 1)[0]
    return float(qmap[key]) if key in qmap else None


def _pair_objective(
    model, cases, *, objective, margin, gate_threshold, gate_temperature,
    gate_open, max_length,
):
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for i, case in enumerate(cases):
        if not str(case.get("case_id", "")).endswith("::turn1"):
            groups.setdefault(str(case.get("pair_group_id", f"solo:{i}")), []).append(case)
    terms, gates = [], []
    for group in groups.values():
        if len(group) < 2:
            continue
        a, b = group[0], group[1]
        ya, yb = str(a["private_gold"]["typed_target"]), str(b["private_gold"]["typed_target"])
        relation = str(b.get("pair_relation", a.get("pair_relation", "")))
        if relation in ("distractor_invar", "equiv_surface", "irrelevant", "correction_preserve"):
            continue
        if relation == "decisive_flip" and ya == yb:
            raise ValueError("decisive_flip pair has identical target answers")
        if relation not in ("decisive_flip", "relevant", "relevant_intervention", "causal", "counterfactual"):
            continue
        if ya == yb or a.get("episode_kind") == "persistent_memory" or b.get("episode_kind") == "persistent_memory":
            continue
        candidates = [ya, yb, yb, ya]
        prompts = [str(a["prompt"]), str(a["prompt"]), str(b["prompt"]), str(b["prompt"])]
        # Complete terminal answers are disjoint because each includes EOS.
        scores = batched_prompt_candidate_scores(
            model, prompts, candidates, max_length=max_length, include_eos=True,
        )
        saa, sab, sbb, sba = scores
        if objective == "exactcf-x7b-v1":
            terms.append(0.5 * (F.softplus(-(saa - sab)) + F.softplus(-(sbb - sba))))
            continue
        used_margin = float(margin)
        if objective == "q-adaptive-margin-x7b-v1":
            qa = a.get("private_gold", {}).get("action_q_values")
            qb = b.get("private_gold", {}).get("action_q_values")
            aa = _paired_q(qa, _gold_action_label(a))
            ab = _paired_q(qa, _gold_action_label(b))
            ba = _paired_q(qb, _gold_action_label(a))
            bb = _paired_q(qb, _gold_action_label(b))
            if None in (aa, ab, ba, bb):
                # The reference oracle explicitly specifies a catch-all wrong payload value.
                def value(q, target):
                    return q.get(target,q.get(target.split(":")[0],q.get("ANSWER:__WRONG__") if target.startswith("ANSWER:") else None))
                aa,ab,ba,bb=value(qa or {},ya),value(qa or {},yb),value(qb or {},ya),value(qb or {},yb)
                if None in (aa,ab,ba,bb):continue
            gap = 0.5 * (abs(aa - ab) + abs(bb - ba))
            used_margin *= max(0.1, min(2.0, gap))
        pair_loss = 0.5 * (F.relu(used_margin - (saa - sab)) + F.relu(used_margin - (sbb - sba)))
        if objective == "competence-gated-margin-x7b-v1":
            # Correct-answer token NLL is an observable competence proxy; detach
            # it so the gate cannot be gamed by changing its own measurement.
            n_a = len(UTF8.encode(ya)) + 1
            n_b = len(UTF8.encode(yb)) + 1
            competence_nll = (-0.5 * (saa.detach() / n_a + sbb.detach() / n_b))
            gate = torch.sigmoid((float(gate_threshold) - competence_nll) / max(float(gate_temperature), 1e-6))
            pair_loss = pair_loss * gate
            gates.append(gate.detach())
        elif objective == "delayed-gate-margin-control-x7b-v1":
            pair_loss = pair_loss * float(bool(gate_open))
            gates.append(pair_loss.new_tensor(float(bool(gate_open))))
        terms.append(pair_loss)
    if not terms:
        return next(model.parameters()).new_zeros(()), 0, (torch.stack(gates).mean() if gates else None)
    return torch.stack(terms).mean(), len(terms), (torch.stack(gates).mean() if gates else None)


def compute_x7b_objective_losses(
    model: torch.nn.Module,
    raw_batch: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *, objective: str = "pure-ce-x7b-v1", reduction: str = "example",
    max_length: int = 640, temperature: float = 1.0,
    auxiliary_weight: float = 0.2,
    margin: float = 0.5, gate_threshold: float = 2.0,
    gate_temperature: float = 0.25, gate_open: bool = False,
) -> dict[str, Any]:
    """Compute an opt-in corrected X7B loss with the X7 result schema."""
    if objective not in X7B_OBJECTIVES:
        raise ValueError(f"Unknown X7B objective {objective!r}")
    cases = list(raw_batch.get("cases", ())) if isinstance(raw_batch, Mapping) and "cases" in raw_batch else list(raw_batch)
    if not cases:
        raise ValueError("X7B objective requires at least one case")
    device = next(model.parameters()).device
    toks, eligible, pos, attn, ends = _encode(cases, max_length=max_length, device=device)
    logp = _forward(model, toks, pos, attn, ends)
    ce = _gold_ce(logp, toks, eligible, reduction)
    aux, count = ce.new_zeros(()), 0
    if objective == "action-choice-x7b-v1":
        aux, count = _choice_loss(model, cases, utility=False, temperature=temperature, max_length=max_length)
    elif objective in ("utility-choice-x7b-v1","adaptive-choice-x7b-v1"):
        aux, count = _choice_loss(model, cases, utility=True, temperature=temperature, max_length=max_length, adaptive=objective=="adaptive-choice-x7b-v1")
    gate_value = None
    if objective in ("exactcf-x7b-v1", "fixed-margin-x7b-v1", "q-adaptive-margin-x7b-v1", "competence-gated-margin-x7b-v1", "delayed-gate-margin-control-x7b-v1"):
        pair_id = "fixed-margin-x7b-v1" if objective == "fixed-margin-x7b-v1" else objective
        aux, count, gate_value = _pair_objective(
            model, cases, objective=pair_id, margin=margin,
            gate_threshold=gate_threshold, gate_temperature=gate_temperature,
            gate_open=gate_open, max_length=max_length,
        )
    total = ce + (float(auxiliary_weight) * aux if count else 0.0)
    result = {
        "total_loss_t": total, "byte_ce_t": ce, "aux_loss_t": aux,
        "total_loss": float(total.detach()), "byte_ce": float(ce.detach()),
        "aux_loss": float(aux.detach()), "pair_count": count,
        "eligible_target_bytes": int(eligible.sum()), "objective": objective,
        "reduction": reduction,
    }
    if gate_value is not None:
        result["gate_value"] = float(gate_value.detach())
    return result


def measure_gradient_conflict(model, cases, *, objective: str, **loss_kwargs) -> dict[str, float | bool]:
    """Measure CE/aux gradient alignment on the exact same matched batch."""
    out = compute_x7b_objective_losses(model, cases, objective=objective, **loss_kwargs)
    params = [p for p in model.parameters() if p.requires_grad]
    gc = torch.autograd.grad(out["byte_ce_t"], params, retain_graph=True, allow_unused=True)
    ga = (torch.autograd.grad(out["aux_loss_t"], params, allow_unused=True)
          if out["aux_loss_t"].requires_grad else [None]*len(params))
    def flatten(grads):
        return torch.cat([
            (g.detach().float() if g is not None else torch.zeros_like(p, dtype=torch.float32)).reshape(-1)
            for p, g in zip(params, grads)
        ])
    vc, va = flatten(gc), flatten(ga)
    nc, na = torch.linalg.vector_norm(vc), torch.linalg.vector_norm(va)
    denom = nc * na
    cosine = torch.dot(vc, va) / denom.clamp_min(1e-12)
    value = float(cosine)
    return {
        "ce_grad_norm": float(nc), "aux_grad_norm": float(na),
        "cosine_similarity": value, "conflict": value < 0.0,
        "shared_batch": True,
    }


def qualify_candidate_scoring(
    model, prompt: str, candidates: Sequence[str], *, max_length: int = 640,
    fp16: bool = False,
) -> dict[str, Any]:
    """Time and parity-check batched scoring against independent serial forwards.

    Set ``fp16=True`` in a CUDA production preflight. CPU-only qualification
    explicitly reports that production FP16 was not exercised.
    """
    device = next(model.parameters()).device
    if fp16 and device.type != "cuda":
        return {"passed": False, "reason": "CUDA_REQUIRED_FOR_FP16_QUALIFICATION"}
    was_training = model.training
    model.eval()
    try:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        with torch.no_grad(), torch.autocast(
            device.type, dtype=torch.float16, enabled=fp16,
        ):
            batched = batched_candidate_scores(model, prompt, candidates, max_length=max_length)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            batch_seconds = time.perf_counter() - t0
            t1 = time.perf_counter()
            serial = torch.stack([
                batched_candidate_scores(model, prompt, [c], max_length=max_length)[0]
                for c in candidates
            ])
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            serial_seconds = time.perf_counter() - t1
        atol = 3e-3 if fp16 else 1e-6
        max_error = float((batched.float() - serial.float()).abs().max())
        return {
            "passed": bool(torch.allclose(batched.float(), serial.float(), atol=atol, rtol=atol)),
            "fp16": fp16, "device": str(device), "candidate_count": len(candidates),
            "max_abs_error": max_error, "atol": atol,
            "batched_seconds": batch_seconds, "serial_seconds": serial_seconds,
            "speedup": serial_seconds / max(batch_seconds, 1e-9),
        }
    finally:
        model.train(was_training)


__all__ = [
    "X7B_OBJECTIVES", "batched_candidate_scores", "batched_prompt_candidate_scores",
    "compute_x7b_objective_losses", "measure_gradient_conflict",
    "qualify_candidate_scoring", "bellman_action_values_v1",
]
