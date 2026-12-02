"""X7 objectives over raw X6-compatible cases.

Counterfactual candidates are encoded and run as their own autoregressive
sequences. No hidden state or target coordinates are shared across candidates.

Objective IDs: pure-ce, exactcf-v2, pairmargin-v2, action-margin-v2,
adaptive-margin-v2, ecco-v2, difficulty-weighted-control, equivariance-v2,
grammar-ce-v2, step-utility-v2, verify-calib-v2, persist-mem-v2,
compositional-credit-v1, intervention-diagnostic. Pairwise and auxiliary
objectives retain ordinary CE as their foundation; controls and missing
annotations are explicit rather than silently substituting proxy labels.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.x4.models import encode_prompt_and_target_pair
from anra_v5.elendril.representation import UTF8
from v5_model.core import packed_layout

X7_OBJECTIVES = (
    "pure-ce",
    "exactcf-v2",
    "pairmargin-v2",
    "action-margin-v2",
    "adaptive-margin-v2",
    "ecco-v2",
    "difficulty-weighted-control",
    "equivariance-v2",
    "grammar-ce-v2",
    "step-utility-v2",
    "verify-calib-v2",
    "persist-mem-v2",
    "compositional-credit-v1",
    "intervention-diagnostic",
)


def _cases(
    batch: Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    if isinstance(batch, Mapping) and "cases" in batch:
        return list(batch["cases"])
    if isinstance(batch, Mapping) and "batches" in batch:
        return [c for step in batch["batches"] for c in step["cases"]]
    return list(batch)


def _encode(
    cases: Sequence[Mapping[str, Any]], *, max_length: int, device: torch.device
):
    rows = [
        encode_prompt_and_target_pair(
            str(c["prompt"]),
            str(c["private_gold"]["typed_target"]),
            max_length=max_length,
        )
        for c in cases
    ]
    width = max(map(lambda r: len(r[0]), rows))
    toks = torch.zeros((len(rows), width), dtype=torch.long, device=device)
    eligible = torch.zeros((len(rows), width), dtype=torch.bool, device=device)
    for i, (ids, mask, _) in enumerate(rows):
        toks[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
        eligible[i, : len(mask)] = torch.tensor(mask, dtype=torch.bool, device=device)
    pos, attn = packed_layout(torch.zeros_like(toks), torch_module=torch)
    ends = torch.tensor([r[2] for r in rows], dtype=torch.long, device=device)
    return toks, eligible, pos, attn, ends


def _forward(
    model: nn.Module,
    toks: torch.Tensor,
    pos: torch.Tensor,
    attn: torch.Tensor,
    ends: torch.Tensor,
):
    return model(toks, pos, attn, prompt_end_positions=ends)["log_p_unified"]


def _gold_ce(
    logp: torch.Tensor, toks: torch.Tensor, eligible: torch.Tensor, reduction: str
) -> torch.Tensor:
    nll = F.nll_loss(
        logp[:, :-1].float().reshape(-1, logp.size(-1)),
        toks[:, 1:].reshape(-1),
        reduction="none",
    ).view(toks.size(0), -1)
    mask = eligible[:, 1:].float()
    per_example = (nll * mask).sum(-1) / mask.sum(-1).clamp_min(1)
    if reduction == "token":
        return (nll * mask).sum() / mask.sum().clamp_min(1)
    if reduction == "example":
        return per_example.mean()
    raise ValueError("reduction must be 'token' or 'example'")


def _score_sequence(
    model: nn.Module,
    prompt: str,
    target: str,
    *,
    device: torch.device,
    max_length: int,
    from_target_byte: int = 0,
) -> torch.Tensor:
    # One explicit forward per prompt/answer continuation; avoids the X6 cross-span bug.
    toks, elig, pos, attn, ends = _encode(
        [{"prompt": prompt, "private_gold": {"typed_target": target}}],
        max_length=max_length,
        device=device,
    )
    lp = _forward(model, toks, pos, attn, ends)[0]
    target_mask = elig[0, 1:]
    token_lp = lp[:-1].float().gather(-1, toks[0, 1:].unsqueeze(-1)).squeeze(-1)
    target_byte_positions = torch.arange(target_mask.numel(), device=device) - int(
        ends[0].item()
    )
    target_mask = target_mask & (target_byte_positions >= int(from_target_byte))
    return token_lp[target_mask].sum()


def _candidate_scores(
    model: nn.Module,
    case: Mapping[str, Any],
    candidates: Sequence[str],
    *,
    max_length: int,
) -> torch.Tensor:
    dev = next(model.parameters()).device
    return torch.stack(
        [
            _score_sequence(
                model, str(case["prompt"]), str(y), device=dev, max_length=max_length
            )
            for y in candidates
        ]
    )


def _pair_distribution_consistency(
    model: nn.Module,
    a: Mapping[str, Any],
    b: Mapping[str, Any],
    target_a: str,
    target_b: str,
    *,
    token_map: Mapping[Any, Any] | None = None,
    max_length: int,
) -> torch.Tensor:
    dev = next(model.parameters()).device
    ca = {"prompt": str(a["prompt"]), "private_gold": {"typed_target": target_a}}
    cb = {"prompt": str(b["prompt"]), "private_gold": {"typed_target": target_b}}
    if len(UTF8.encode(target_a)) != len(UTF8.encode(target_b)):
        raise ValueError(
            "equivariance-v2 currently requires equal-length aligned transformed answer bytes"
        )
    ta, ea, pa, aa, enda = _encode([ca], max_length=max_length, device=dev)
    tb, eb, pb, ab, endb = _encode([cb], max_length=max_length, device=dev)
    la = _forward(model, ta, pa, aa, enda)[0, :-1].float()
    lb = _forward(model, tb, pb, ab, endb)[0, :-1].float()
    p = la[ea[0, 1:]].exp()
    q = lb[eb[0, 1:]].exp()
    if p.shape != q.shape:
        raise ValueError("Unaligned eligible continuation positions")
    if token_map:
        # Transform source-vocabulary mass into the target representation; unmapped tokens
        # retain identity. This encodes equivariance rather than textual invariance.
        index = torch.arange(p.size(-1), device=dev)
        for src, dst in token_map.items():
            index[int(src)] = int(dst)
        transformed = torch.zeros_like(p).scatter_add(-1, index.expand_as(p), p)
        p = transformed.clamp_min(1e-12)
        p = p / p.sum(-1, keepdim=True)
    return 0.5 * (
        F.kl_div(p.clamp_min(1e-12).log(), q.detach(), reduction="batchmean")
        + F.kl_div(q.clamp_min(1e-12).log(), p.detach(), reduction="batchmean")
    )


def bellman_action_values(
    states: Mapping[str, Mapping[str, Any]], *, gamma: float = 1.0
) -> dict[str, dict[str, float]]:
    """Solve finite acyclic decision states: actions map to [{reward,next_state,probability}].

    Terminal outcome nodes may be written as {"terminal_utility": number}. Cycles and
    missing successors are rejected so utility targets cannot silently become heuristics.
    """
    memo: dict[str, float] = {}
    visiting: set[str] = set()

    def value(sid: str) -> float:
        if sid in memo:
            return memo[sid]
        if sid in visiting:
            raise ValueError(f"cyclic Bellman graph at {sid!r}")
        if sid not in states:
            raise ValueError(f"unknown Bellman state {sid!r}")
        node = states[sid]
        if "terminal_utility" in node:
            memo[sid] = float(node["terminal_utility"])
            return memo[sid]
        visiting.add(sid)
        qs = action_values(sid)
        visiting.remove(sid)
        if not qs:
            raise ValueError(f"nonterminal Bellman state {sid!r} has no actions")
        memo[sid] = max(qs.values())
        return memo[sid]

    def action_values(sid: str) -> dict[str, float]:
        result = {}
        for action, outcomes in states[sid].get("actions", {}).items():
            if not outcomes:
                raise ValueError(f"action {action!r} at {sid!r} has no outcomes")
            probability_sum = sum(float(o.get("probability", 1.0)) for o in outcomes)
            if abs(probability_sum - 1.0) > 1e-6:
                raise ValueError(
                    f"outcome probabilities for {sid!r}/{action!r} sum to {probability_sum}, not 1"
                )
            q = 0.0
            for outcome in outcomes:
                p = float(outcome.get("probability", 1.0))
                r = float(outcome["reward"])
                nxt = outcome.get("next_state")
                q += p * (
                    r + (float(gamma) * value(str(nxt)) if nxt is not None else 0.0)
                )
            result[str(action)] = q
        return result

    all_values = {}
    for sid, node in states.items():
        if "terminal_utility" not in node:
            all_values[str(sid)] = action_values(str(sid))
            value(str(sid))
    return all_values


def _action_head_loss(
    model: nn.Module,
    toks: torch.Tensor,
    pos: torch.Tensor,
    attn: torch.Tensor,
    ends: torch.Tensor,
    cases: Sequence[Mapping[str, Any]],
    *,
    utility: bool,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, int]:
    losses = []
    for i, case in enumerate(cases):
        gold = case.get("private_gold", {})
        if utility:
            utilities = gold.get("action_q_values", gold.get("action_utility"))
            if not isinstance(utilities, Mapping):
                continue
            legal = (
                list(utilities)
                if "action_q_values" in gold
                else case.get("allowed_operations", list(utilities))
            )
            actions, vals = [], []
            for op in legal:
                if op in utilities:
                    actions.append(str(op))
                    vals.append(
                        float(utilities[op])
                    )  # Q is already net of environment costs.
            if len(actions) < 2:
                continue
            texts = [_action_prefix(a) for a in actions]
            scores = _candidate_scores(model, case, texts, max_length=640)
            norm = torch.tensor(
                [max(1, len(UTF8.encode(s)) + 1) for s in texts], device=scores.device
            )
            log_choice = torch.log_softmax(scores / norm, 0)
            target = torch.softmax(
                torch.tensor(vals, device=scores.device)
                / max(float(temperature), 1e-6),
                0,
            )
            losses.append(-(target * log_choice).sum())
        else:
            op = _gold_action_label(case)
            if op:
                scores = _candidate_scores(
                    model, case, [_action_prefix(op)], max_length=640
                )
                losses.append(
                    -scores[0] / max(1, len(UTF8.encode(_action_prefix(op))) + 1)
                )
    if not losses:
        raise ValueError(
            "step-utility-v2 requires action_utility maps with at least two legal labeled operations"
        )
    return torch.stack(losses).mean(), len(losses)


def _action_margin_loss(
    model: nn.Module,
    toks: torch.Tensor,
    pos: torch.Tensor,
    attn: torch.Tensor,
    ends: torch.Tensor,
    cases: Sequence[Mapping[str, Any]],
    *,
    margin: float,
) -> tuple[torch.Tensor, int]:
    groups: dict[str, list[int]] = {}
    for i, c in enumerate(cases):
        if c.get("episode_kind") != "persistent_memory" and not str(
            c.get("case_id", "")
        ).endswith("::turn1"):
            groups.setdefault(str(c.get("pair_group_id", f"solo:{i}")), []).append(i)
    terms = []
    for ids in groups.values():
        if len(ids) < 2:
            continue
        for i, ia in enumerate(ids):
            for ib in ids[i + 1 :]:
                a, b = cases[ia], cases[ib]
                opa, opb = _gold_action_label(a), _gold_action_label(b)
                if opa == opb or not opa or not opb:
                    continue
                paa, pab = _action_prefix(opa), _action_prefix(opb)
                saa = _candidate_scores(model, a, [paa], max_length=640)[0] / max(
                    1, len(UTF8.encode(paa)) + 1
                )
                sab = _candidate_scores(model, a, [pab], max_length=640)[0] / max(
                    1, len(UTF8.encode(pab)) + 1
                )
                sbb = _candidate_scores(model, b, [pab], max_length=640)[0] / max(
                    1, len(UTF8.encode(pab)) + 1
                )
                sba = _candidate_scores(model, b, [paa], max_length=640)[0] / max(
                    1, len(UTF8.encode(paa)) + 1
                )
                m1, m2 = saa - sab, sbb - sba
                terms.append(
                    0.5 * (F.relu(float(margin) - m1) + F.relu(float(margin) - m2))
                )
    if not terms:
        raise ValueError(
            "action-margin-v2 requires paired cases with different valid full-action labels"
        )
    return torch.stack(terms).mean(), len(terms)


def _action_prefix(operation: str) -> str:
    """Return the full semantic operation prefix scored for action selection."""
    op = str(operation)
    return "ANSWER:" if op == "ANSWER" else op


def _gold_action_label(case: Mapping[str, Any]) -> str:
    gold = case.get("private_gold", {})
    op = str(gold.get("gold_op", ""))
    arg = gold.get("gold_arg")
    return f"{op}:{arg}" if arg is not None else op


def _error_localized_loss(
    logp: torch.Tensor,
    toks: torch.Tensor,
    eligible: torch.Tensor,
    cases: Sequence[Mapping[str, Any]],
    ends: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    nll = F.nll_loss(
        logp[:, :-1].float().reshape(-1, logp.size(-1)),
        toks[:, 1:].reshape(-1),
        reduction="none",
    ).view(toks.size(0), -1)
    local = []
    for i, case in enumerate(cases):
        # Explicit model-diagnosed span is required; family-level error priors are not accepted.
        private = case.get("private_gold", {})
        if not private.get("diagnostic_checked", False):
            raise ValueError(
                "ecco-v2 requires diagnostic_checked=True from actual generated-prediction diagnosis"
            )
        span = private.get("diagnosed_error_span")
        if span is None:
            continue  # Checked and exact: ordinary CE only for this row.
        lo, hi = int(span[0]), int(span[1])
        mask = eligible[i, 1:].clone()
        # target-relative byte coordinates: first target prediction is at sequence index 0.
        positions = torch.arange(mask.numel(), device=mask.device)
        relative = positions - int(ends[i].item())
        mask &= (relative >= lo) & (relative < hi)
        if mask.any():
            local.append((nll[i] * mask).sum() / mask.sum())
    if not local:
        return logp.sum() * 0.0, 0
    return torch.stack(local).mean(), len(local)


def _memory_objective(
    model: nn.Module,
    cases: Sequence[Mapping[str, Any]],
    *,
    max_length: int,
    reduction: str,
) -> tuple[torch.Tensor, int]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for case in cases:
        if case.get("episode_kind") != "persistent_memory":
            raise ValueError(
                "persist-mem-v2 requires episode_kind='persistent_memory' on each case"
            )
        eid = case.get("episode_id")
        step = case.get("episode_step")
        if eid is None or step is None:
            raise ValueError(
                "persist-mem-v2 requires episode_id and episode_step on every case"
            )
        grouped.setdefault(str(eid), []).append(case)
    totals, nrows = [], 0
    for episode in grouped.values():
        episode.sort(key=lambda c: int(c["episode_step"]))
        if len(episode) < 2:
            raise ValueError(
                "persist-mem-v2 requires at least two ordered cases per episode for a state-mediated gradient"
            )
        state = None
        last_step = None
        for case in episode:
            step = int(case["episode_step"])
            if last_step is not None and step <= last_step:
                raise ValueError(
                    "episode_step must be strictly increasing within each episode"
                )
            last_step = step
            dev = next(model.parameters()).device
            toks, eligible, pos, attn, ends = _encode(
                [case], max_length=max_length, device=dev
            )
            out = model(
                toks,
                pos,
                attn,
                prompt_end_positions=ends,
                persistent_state=state,
                use_persistent_state=state is not None,
                detach_persistent_state=False,
            )
            if "next_persistent_state_grad" in out:
                state = out["next_persistent_state_grad"]
            else:
                raise ValueError(
                    "persist-mem-v2 requires differentiable next_persistent_state_grad"
                )
            ce = _gold_ce(out["log_p_unified"], toks, eligible, reduction)
            totals.append(ce)
            nrows += 1
    if not totals:
        raise ValueError("persist-mem-v2 requires at least one episode")
    return torch.stack(totals).mean(), nrows


def _verify_calibration_loss(
    model: nn.Module, cases: Sequence[Mapping[str, Any]], *, max_length: int
) -> tuple[torch.Tensor, int]:
    # Outcome labels are computed from actual greedy autoregressive generation, never teacher-forced argmax.
    if not hasattr(model, "generate_bytes_batch"):
        raise ValueError("verify-calib-v2 requires generate_bytes_batch")
    device = next(model.parameters()).device
    toks, eligible, pos, attn, ends = _encode(
        cases, max_length=max_length, device=device
    )
    out = model(toks, pos, attn, prompt_end_positions=ends)
    if "uncertainties" not in out:
        raise ValueError("verify-calib-v2 requires model output uncertainties")
    aux = out["uncertainties"].float()
    if aux.ndim != 2 or aux.size(1) < 2:
        raise ValueError(
            "verify-calib-v2 requires separate action and answer uncertainty outputs"
        )
    was_training = model.training
    model.eval()
    try:
        from experiments.x6.tasks import infer_x6_public_bound

        # Decoding budget is derived only from public prompt fields; gold length is never consulted.
        bounds = [int(infer_x6_public_bound(str(c["prompt"]))) for c in cases]
        generated = model.generate_bytes_batch(
            [str(c["prompt"]) for c in cases], max_new_bytes_list=bounds
        )
    finally:
        model.train(was_training)
    exact_ok, action_ok = [], []
    for case, result in zip(cases, generated):
        text = str(result.get("text", "")).strip()
        gold = case["private_gold"]
        exact_ok.append(float(text == str(gold["typed_target"]).strip()))
        generated_op = text.split(":", 1)[0].strip().upper()
        action_ok.append(float(generated_op == str(gold.get("gold_op", "")).upper()))
    answer_error = torch.tensor([1.0 - x for x in exact_ok], device=device)
    action_error = torch.tensor([1.0 - x for x in action_ok], device=device)
    targets = torch.stack((action_error, answer_error), dim=1)
    return F.binary_cross_entropy(aux[:, :2].clamp(1e-6, 1 - 1e-6), targets), len(cases)


def teacher_forced_pair_scores(
    model: nn.Module,
    case_a: Mapping[str, Any],
    case_b: Mapping[str, Any],
    *,
    max_length: int = 640,
) -> dict[str, torch.Tensor]:
    """Return the four valid likelihoods: aa, ab, bb, ba, each independently teacher-forced."""
    device = next(model.parameters()).device
    pa, pb = str(case_a["prompt"]), str(case_b["prompt"])
    ya, yb = (
        str(case_a["private_gold"]["typed_target"]),
        str(case_b["private_gold"]["typed_target"]),
    )
    return {
        "log_p_aa": _score_sequence(
            model, pa, ya, device=device, max_length=max_length
        ),
        "log_p_ab": _score_sequence(
            model, pa, yb, device=device, max_length=max_length
        ),
        "log_p_bb": _score_sequence(
            model, pb, yb, device=device, max_length=max_length
        ),
        "log_p_ba": _score_sequence(
            model, pb, ya, device=device, max_length=max_length
        ),
    }


def compute_x7_objective_losses(
    model: nn.Module,
    raw_batch: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    objective: str = "pure-ce",
    reduction: str = "example",
    pair_weight: float = 0.2,
    margin: float = 0.5,
    max_length: int = 640,
) -> dict[str, Any]:
    if objective not in X7_OBJECTIVES:
        raise ValueError(f"Unknown X7 objective {objective!r}")
    cases = _cases(raw_batch)
    if not cases:
        raise ValueError("X7 objective requires at least one raw case")
    device = next(model.parameters()).device
    if objective == "persist-mem-v2":
        memory, count = _memory_objective(
            model, cases, max_length=max_length, reduction=reduction
        )
        return {
            "total_loss_t": memory,
            "byte_ce_t": memory,
            "aux_loss_t": memory.new_zeros(()),
            "total_loss": float(memory.detach()),
            "byte_ce": float(memory.detach()),
            "aux_loss": 0.0,
            "pair_count": 0,
            "eligible_target_bytes": 0,
            "objective": objective,
            "episode_rows": count,
        }
    toks, eligible, pos, attn, ends = _encode(
        cases, max_length=max_length, device=device
    )
    logp = _forward(model, toks, pos, attn, ends)
    ce = _gold_ce(logp, toks, eligible, reduction)
    aux = ce.new_zeros(())
    pair_n = 0
    if objective == "action-margin-v2":
        aux, pair_n = _action_margin_loss(
            model, toks, pos, attn, ends, cases, margin=margin
        )
    elif objective == "step-utility-v2":
        aux, pair_n = _action_head_loss(
            model, toks, pos, attn, ends, cases, utility=True
        )
    elif objective == "grammar-ce-v2":
        op_terms = []
        all_ops = ("ANSWER", "QUERY", "RETRIEVE", "ABSTAIN")
        for case in cases:
            legal = list(case.get("allowed_operations", ()))
            gold_op = str(case.get("private_gold", {}).get("gold_op", ""))
            if not legal or gold_op not in legal:
                continue
            all_texts = [_action_prefix(op) for op in all_ops]
            all_ll = _candidate_scores(model, case, all_texts, max_length=max_length)
            lengths = torch.tensor(
                [max(1, len(UTF8.encode(s)) + 1) for s in all_texts], device=device
            )
            all_ll = all_ll / lengths
            legal_ids = torch.tensor(
                [all_ops.index(op) for op in legal if op in all_ops], device=device
            )
            gold_id = all_ops.index(gold_op)
            if legal_ids.numel() == 0 or gold_op not in all_ops:
                continue
            # First term suppresses probability mass assigned to illegal operations;
            # second teaches the correct operation among legal alternatives.
            valid_mass = torch.logsumexp(all_ll, 0) - torch.logsumexp(
                all_ll[legal_ids], 0
            )
            legal_logits = all_ll[legal_ids]
            legal_gold = int((legal_ids == gold_id).nonzero(as_tuple=False)[0].item())
            op_terms.append(
                valid_mass
                + F.cross_entropy(
                    legal_logits.unsqueeze(0), torch.tensor([legal_gold], device=device)
                )
            )
        if not op_terms:
            raise ValueError(
                "grammar-ce-v2 requires allowed_operations containing gold_op"
            )
        aux, pair_n = torch.stack(op_terms).mean(), len(op_terms)
    elif objective == "ecco-v2":
        aux, pair_n = _error_localized_loss(logp, toks, eligible, cases, ends)
    elif objective == "difficulty-weighted-control":
        nll = F.nll_loss(
            logp[:, :-1].float().reshape(-1, logp.size(-1)),
            toks[:, 1:].reshape(-1),
            reduction="none",
        ).view(toks.size(0), -1)
        row = (nll * eligible[:, 1:].float()).sum(-1) / eligible[:, 1:].sum(
            -1
        ).clamp_min(1)
        weights = (row.detach() / row.detach().mean().clamp_min(1e-6)).clamp(0.25, 4.0)
        ce, pair_n = (weights * row).mean(), len(cases)
    elif objective == "verify-calib-v2":
        aux, pair_n = _verify_calibration_loss(model, cases, max_length=max_length)
    pair_objectives = (
        "exactcf-v2",
        "pairmargin-v2",
        "adaptive-margin-v2",
        "compositional-credit-v1",
        "intervention-diagnostic",
        "equivariance-v2",
    )
    if objective in pair_objectives:
        groups: dict[str, list[int]] = {}
        for i, c in enumerate(cases):
            # Only base-turn pairs; explicit relation metadata controls interpretation.
            if not str(c.get("case_id", "")).endswith("::turn1"):
                groups.setdefault(str(c.get("pair_group_id", f"solo:{i}")), []).append(
                    i
                )
        terms = []
        for inds in groups.values():
            if len(inds) < 2:
                continue
            a, b = cases[inds[0]], cases[inds[1]]
            if (
                a.get("episode_kind") == "persistent_memory"
                or b.get("episode_kind") == "persistent_memory"
            ):
                continue  # Episode trajectories are handled by step utility or persistent-state losses.
            relation = str(b.get("pair_relation", a.get("pair_relation", "")))
            ya, yb = (
                str(a["private_gold"]["typed_target"]),
                str(b["private_gold"]["typed_target"]),
            )
            if relation == "decisive_flip" and ya == yb:
                raise ValueError(
                    "decisive_flip pair has identical gold targets; fix the intervention labels"
                )
            if ya == yb and objective in (
                "exactcf-v2",
                "pairmargin-v2",
                "adaptive-margin-v2",
                "compositional-credit-v1",
            ):
                continue
            scores = teacher_forced_pair_scores(model, a, b, max_length=max_length)
            # Length-normalize candidate scores to prevent answer length from defining the preference.
            # Normalize by target bytes (including EOS), not prompt length.
            na = max(1, int(eligible[inds[0]].sum().item()))
            nb = max(1, int(eligible[inds[1]].sum().item()))
            maa = scores["log_p_aa"] / na - scores["log_p_ab"] / nb
            mbb = scores["log_p_bb"] / nb - scores["log_p_ba"] / na
            if objective == "exactcf-v2":
                # Relative softmax likelihood over each prompt's correct and counterfactual answer.
                term = 0.5 * (
                    F.softplus(-(scores["log_p_aa"] / na - scores["log_p_ab"] / nb))
                    + F.softplus(-(scores["log_p_bb"] / nb - scores["log_p_ba"] / na))
                )
            elif objective in ("pairmargin-v2", "adaptive-margin-v2"):
                use_margin = float(margin)
                if objective == "adaptive-margin-v2":
                    # Adaptive margin is tied to paired environment utility gaps, never sample difficulty.
                    qa = a.get("private_gold", {}).get(
                        "action_q_values",
                        a.get("private_gold", {}).get("action_utility", {}),
                    )
                    qb = b.get("private_gold", {}).get(
                        "action_q_values",
                        b.get("private_gold", {}).get("action_utility", {}),
                    )
                    opa = _gold_action_label(a)
                    opb = _gold_action_label(b)

                    def q_for(qmap, action):
                        key = (
                            action
                            if isinstance(qmap, Mapping) and action in qmap
                            else action.split(":", 1)[0]
                        )
                        return (
                            float(qmap[key])
                            if isinstance(qmap, Mapping) and key in qmap
                            else None
                        )

                    qa_a, qa_b = q_for(qa, opa), q_for(qa, opb)
                    qb_a, qb_b = q_for(qb, opa), q_for(qb, opb)
                    if None in (qa_a, qa_b, qb_a, qb_b):
                        raise ValueError(
                            "adaptive-margin-v2 requires explicit utility values for both actions under both prompts"
                        )
                    gap = 0.5 * (abs(qa_a - qa_b) + abs(qb_b - qb_a))
                    use_margin *= max(0.1, min(2.0, gap))
                term = 0.5 * (F.relu(float(margin) - maa) + F.relu(float(margin) - mbb))
                if objective == "adaptive-margin-v2":
                    term = 0.5 * (F.relu(use_margin - maa) + F.relu(use_margin - mbb))
            elif objective == "compositional-credit-v1":
                # Localized credit starts at the first different target byte, leaving shared
                # compositional prefixes unpenalized. The logistic ranking cannot hinge-saturate.
                ba, bb = UTF8.encode(ya), UTF8.encode(yb)
                common = 0
                while common < min(len(ba), len(bb)) and ba[common] == bb[common]:
                    common += 1
                suffix_a, suffix_b = max(1, na - common), max(1, nb - common)
                # Re-run each continuation with its complete own prefix; only suffix and EOS
                # likelihoods receive contrastive credit. This is an explicit local credit path.
                sa_a = (
                    _score_sequence(
                        model,
                        str(a["prompt"]),
                        ya,
                        device=device,
                        max_length=max_length,
                        from_target_byte=common,
                    )
                    / suffix_a
                )
                sa_b = (
                    _score_sequence(
                        model,
                        str(a["prompt"]),
                        yb,
                        device=device,
                        max_length=max_length,
                        from_target_byte=common,
                    )
                    / suffix_b
                )
                sb_b = (
                    _score_sequence(
                        model,
                        str(b["prompt"]),
                        yb,
                        device=device,
                        max_length=max_length,
                        from_target_byte=common,
                    )
                    / suffix_b
                )
                sb_a = (
                    _score_sequence(
                        model,
                        str(b["prompt"]),
                        ya,
                        device=device,
                        max_length=max_length,
                        from_target_byte=common,
                    )
                    / suffix_a
                )
                term = 0.5 * (F.softplus(-(sa_a - sa_b)) + F.softplus(-(sb_b - sb_a)))
            elif relation in (
                "relevant",
                "relevant_intervention",
                "causal",
                "counterfactual",
                "decisive_flip",
            ) or (relation == "tool_toggle" and ya != yb):
                # Diagnostic: proper logistic preference learning; avoids hinge saturation
                # and reports whether the changed evidence changes the preferred answer.
                term = 0.5 * (F.softplus(-maa) + F.softplus(-mbb))
            elif relation in (
                "equiv_surface",
                "equiv_perm",
                "distractor_invar",
                "correction_preserve",
                "irrelevant",
            ) or (relation == "tool_toggle" and ya == yb):
                # Preserve the correct candidate's length-normalized likelihood across irrelevant edits.
                term = 0.5 * ((scores["log_p_aa"] / na - scores["log_p_bb"] / nb) ** 2)
                if objective == "equivariance-v2":
                    # Distributional consistency is only defined when both transformed targets
                    # align; candidate forwards are independent and target prefix positions align.
                    token_map = (
                        b.get("target_token_map", a.get("target_token_map"))
                        if ya != yb
                        else None
                    )
                    if ya != yb and not token_map:
                        continue
                    term = _pair_distribution_consistency(
                        model, a, b, ya, yb, token_map=token_map, max_length=max_length
                    )
            else:
                continue
            terms.append(term)
        if terms:
            aux = aux + torch.stack(terms).mean()
            pair_n = len(terms)
    total = ce + (float(pair_weight) * aux if objective != "pure-ce" else 0.0)
    return {
        "total_loss_t": total,
        "byte_ce_t": ce,
        "aux_loss_t": aux,
        "total_loss": float(total.detach().item()),
        "byte_ce": float(ce.detach().item()),
        "aux_loss": float(aux.detach().item()),
        "pair_count": pair_n,
        "eligible_target_bytes": int(eligible.sum().item()),
        "objective": objective,
        "reduction": reduction,
    }


__all__ = [
    "X7_OBJECTIVES",
    "bellman_action_values",
    "compute_x7_objective_losses",
    "teacher_forced_pair_scores",
]
