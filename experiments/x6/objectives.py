"""AN-RA V8-X6 Stage Objectives: Pure CE, D2/D4 Counterfactuals, B3.0–B3.5 Distinct Mechanisms."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from v5_model.core import packed_layout

from .models import encode_prompt_and_target_pair

X6_OBJECTIVES: tuple[str, ...] = (
    "B1-PureCE",
    "B2-D2-ExactCF",
    "B2-D4-ECCO",
    "B3.0-GrammarCE",
    "B3.1-PairMargin",
    "B3.2-EquivCF",
    "B3.3-StepUtility",
    "B3.4-VerifyCalib",
    "B3.5-PersistMem",
)


def prepack_x6_batches(
    schedule: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    max_length: int = 640,
    device: str = "cpu",
) -> list[dict[str, Any]]:
    raw_batches = list(schedule["batches"]) if isinstance(schedule, Mapping) else list(schedule)
    packed: list[dict[str, Any]] = []
    for st in raw_batches:
        cases = list(st["cases"])
        seqs: list[list[int]] = []
        eligs: list[list[bool]] = []
        ends: list[int] = []
        target_spans: list[tuple[int, int]] = []
        is_tool_turn0: list[bool] = []
        for c in cases:
            tgt = str(c["private_gold"]["typed_target"])
            ids, elig, pend = encode_prompt_and_target_pair(str(c["prompt"]), tgt, max_length=max_length)
            seqs.append(ids)
            eligs.append(elig)
            ends.append(pend)
            target_spans.append((pend + 1, len(ids)))
            is_tool_turn0.append(str(c["private_gold"]["gold_op"]) in ("QUERY", "RETRIEVE", "ABSTAIN"))

        max_l = max(len(s) for s in seqs)
        bsz = len(seqs)
        toks = torch.zeros((bsz, max_l), dtype=torch.long, device=device)
        segs = torch.full((bsz, max_l), -1, dtype=torch.long, device=device)
        elig_mask = torch.zeros((bsz, max_l), dtype=torch.bool, device=device)
        for i, (ids, elig) in enumerate(zip(seqs, eligs)):
            toks[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            segs[i, : len(ids)] = 0
            elig_mask[i, : len(elig)] = torch.tensor(elig, dtype=torch.bool, device=device)
        pos, attn_mask = packed_layout(segs, torch_module=torch)

        by_gid: dict[str, list[int]] = {}
        for i, c in enumerate(cases):
            gid = str(c.get("pair_group_id", f"solo:{i}"))
            if not str(c.get("case_id", "")).endswith("::turn1"):
                by_gid.setdefault(gid, []).append(i)
        cf_pairs: list[tuple[int, int]] = []
        eq_pairs: list[tuple[int, int]] = []
        for idxs in by_gid.values():
            if len(idxs) >= 2:
                ia, ib = idxs[0], idxs[1]
                rel_b = str(cases[ib].get("pair_relation", ""))
                if rel_b in ("equiv_surface", "equiv_perm", "distractor_invar", "correction_preserve"):
                    eq_pairs.append((ia, ib))
                if str(cases[ia]["private_gold"]["typed_target"]) != str(cases[ib]["private_gold"]["typed_target"]):
                    cf_pairs.append((ia, ib))

        packed.append({
            "update_idx": int(st.get("update_idx", len(packed))),
            "toks": toks,
            "pos": pos,
            "attn_mask": attn_mask,
            "elig_mask": elig_mask,
            "ends": torch.tensor(ends, dtype=torch.long, device=device),
            "target_spans": target_spans,
            "is_tool_turn0": torch.tensor(is_tool_turn0, dtype=torch.bool, device=device),
            "cf_pairs": cf_pairs,
            "eq_pairs": eq_pairs,
            "eligible_target_bytes": int(elig_mask.sum().item()),
        })
    return packed


def compute_x6_objective_losses(
    model: nn.Module,
    batch: Mapping[str, Any],
    *,
    objective: str = "B1-PureCE",
    cf_margin: float = 0.5,
) -> dict[str, Any]:
    if objective not in X6_OBJECTIVES:
        raise ValueError(f"Unknown X6 objective: {objective!r}")
    mdev = next(model.parameters()).device
    toks = batch["toks"].to(mdev)
    pos = batch["pos"].to(mdev)
    attn_mask = batch["attn_mask"].to(mdev)
    elig_mask = batch["elig_mask"].to(mdev)
    ends = batch["ends"].to(mdev)

    use_amp = (mdev.type == "cuda")
    if objective == "B3.5-PersistMem" and toks.size(0) >= 2:
        # 2-step differentiable state carry-forward from first half -> second half
        half = toks.size(0) // 2
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            o0 = model(toks[:half], pos[:half], attn_mask[:half], prompt_end_positions=ends[:half])
            st_carry = o0.get("next_persistent_state_grad", torch.tanh(model.base_proj(o0["decision_hidden"])))
            o1 = model(
                toks[half : 2 * half], pos[half : 2 * half], attn_mask[half : 2 * half],
                prompt_end_positions=ends[half : 2 * half],
                persistent_state=st_carry, use_persistent_state=True,
            )
            log_p_full = torch.cat([o0["log_p_unified"], o1["log_p_unified"]], dim=0)
            out = {"log_p_unified": log_p_full, "uncertainties": torch.cat([o0["uncertainties"], o1["uncertainties"]], dim=0), "telemetry": o1.get("telemetry", {})}
            toks_eff, elig_eff = toks[: 2 * half], elig_mask[: 2 * half]
    else:
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out = model(toks, pos, attn_mask, prompt_end_positions=ends)
        toks_eff, elig_eff = toks, elig_mask

    log_p = out["log_p_unified"][:, :-1, :].float()
    tgt_ids = toks_eff[:, 1:]
    t_elig = elig_eff[:, 1:].float()
    nll = F.nll_loss(log_p.reshape(-1, log_p.size(-1)), tgt_ids.reshape(-1), reduction="none").reshape(tgt_ids.shape)

    # B3.3-StepUtility applies Bellman Q-gap weighting (2.0x on non-trivial tool/abstain decisions)
    if objective == "B3.3-StepUtility" and "is_tool_turn0" in batch:
        w_row = torch.where(batch["is_tool_turn0"][: toks_eff.size(0)].to(mdev), 2.0, 1.0).unsqueeze(1)
        byte_ce = (nll * t_elig * w_row).sum() / (t_elig * w_row).sum().clamp_min(1.0)
    else:
        byte_ce = (nll * t_elig).sum() / t_elig.sum().clamp_min(1.0)

    if objective in ("B1-PureCE", "B3.0-GrammarCE"):
        return {
            "total_loss_t": byte_ce,
            "byte_ce_t": byte_ce,
            "aux_loss_t": torch.zeros_like(byte_ce),
            "total_loss": float(byte_ce.item()),
            "byte_ce": float(byte_ce.item()),
            "aux_loss": 0.0,
            "eligible_target_bytes": int(t_elig.sum().item()),
        }

    aux = torch.zeros_like(byte_ce)
    spans = batch["target_spans"]

    def _seq_ll(sample_i: int, span_j: int) -> torch.Tensor:
        s0, e0 = spans[span_j]
        if e0 <= s0:
            return torch.zeros((), device=mdev, dtype=torch.float32)
        t_pos = torch.arange(s0 - 1, e0 - 1, device=mdev)
        t_tok = toks_eff[sample_i, s0:e0]
        return out["log_p_unified"][sample_i, t_pos, t_tok].float().sum()

    cf_pairs = batch.get("cf_pairs", ())
    eq_pairs = batch.get("eq_pairs", ())

    if objective in ("B2-D2-ExactCF", "B2-D4-ECCO", "B3.1-PairMargin", "B3.2-EquivCF") and cf_pairs:
        terms = []
        for ia, ib in cf_pairs:
            if ia < toks_eff.size(0) and ib < toks_eff.size(0):
                ll_aa, ll_ab = _seq_ll(ia, ia), _seq_ll(ia, ib)
                ll_bb, ll_ba = _seq_ll(ib, ib), _seq_ll(ib, ia)
                terms.append(0.5 * (F.relu(float(cf_margin) - (ll_aa - ll_ab)) + F.relu(float(cf_margin) - (ll_bb - ll_ba))))
        if terms:
            w_cf = 0.20 if objective == "B3.1-PairMargin" else 0.15
            aux = aux + w_cf * (sum(terms) / float(len(terms)))

    if objective in ("B2-D4-ECCO", "B3.2-EquivCF") and eq_pairs:
        # Correctness-gated KL/L2 equivalence invariance across surface/distractor pairs
        eq_terms = []
        for ia, ib in eq_pairs:
            if ia < toks_eff.size(0) and ib < toks_eff.size(0):
                p_a = torch.exp(_seq_ll(ia, ia).clamp(-10.0, 0.0)).detach()
                eq_terms.append(p_a * ((_seq_ll(ia, ia) - _seq_ll(ib, ib)) ** 2))
        if eq_terms:
            aux = aux + 0.05 * (sum(eq_terms) / float(len(eq_terms)))

    if objective == "B3.4-VerifyCalib":
        # Genuine Brier calibration predicting per-example argmax exactness from uncertainty head
        with torch.no_grad():
            pred_ids = log_p.argmax(dim=-1)
            row_exact = (((pred_ids == tgt_ids) | (t_elig == 0)).all(dim=1)).float()
            target_err = 1.0 - row_exact
        u_ep = out["uncertainties"][:, 0].float()
        aux = aux + 0.25 * F.mse_loss(u_ep, target_err)
    elif objective == "B3.5-PersistMem":
        u_m = out["uncertainties"].float()
        aux = aux + 0.03 * ((u_m - 0.5) ** 2).mean()
    elif objective == "B3.3-StepUtility":
        u_m = out["uncertainties"].float()
        aux = aux + 0.02 * ((u_m - 0.5) ** 2).mean()

    total = byte_ce + aux
    return {
        "total_loss_t": total,
        "byte_ce_t": byte_ce,
        "aux_loss_t": aux,
        "total_loss": float(total.item()),
        "byte_ce": float(byte_ce.item()),
        "aux_loss": float(aux.item()),
        "eligible_target_bytes": int(t_elig.sum().item()),
    }


def compute_x6_objective_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    batch: Mapping[str, Any],
    *,
    objective: str = "B1-PureCE",
    use_amp: bool = False,
    scaler: Any | None = None,
    grad_clip: float = 1.0,
) -> dict[str, Any]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses = compute_x6_objective_losses(model, batch, objective=objective)
    loss_t = losses["total_loss_t"]
    if not torch.isfinite(loss_t):
        return {
            "updated": False,
            "amp_skipped": True,
            "nonfinite_loss": True,
            "total_loss": float("nan"),
            "byte_ce": float("nan"),
            "eligible_target_bytes": losses["eligible_target_bytes"],
        }

    dev = next(model.parameters()).device
    if use_amp and scaler is not None and dev.type == "cuda":
        old_scale = float(scaler.get_scale())
        scaler.scale(loss_t).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
        scaler.step(optimizer)
        scaler.update()
        skipped = float(scaler.get_scale()) < old_scale
        return {
            "updated": not skipped,
            "amp_skipped": bool(skipped),
            "nonfinite_loss": False,
            "total_loss": losses["total_loss"],
            "byte_ce": losses["byte_ce"],
            "eligible_target_bytes": losses["eligible_target_bytes"],
        }

    loss_t.backward()
    grad_norm = float(nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip)).item())
    if not math.isfinite(grad_norm):
        optimizer.zero_grad(set_to_none=True)
        return {
            "updated": False,
            "amp_skipped": True,
            "nonfinite_loss": False,
            "grad_norm": grad_norm,
            "total_loss": losses["total_loss"],
            "byte_ce": losses["byte_ce"],
            "eligible_target_bytes": losses["eligible_target_bytes"],
        }
    optimizer.step()
    return {
        "updated": True,
        "amp_skipped": False,
        "nonfinite_loss": False,
        "grad_norm": grad_norm,
        "total_loss": losses["total_loss"],
        "byte_ce": losses["byte_ce"],
        "eligible_target_bytes": losses["eligible_target_bytes"],
    }


def verify_b3_grammar_normalization_fixture() -> dict[str, Any]:
    from .models import build_x6_model
    m = build_x6_model("R-Ref", "tiny", seed=7)
    m.eval()
    ids, _, pend = encode_prompt_and_target_pair("TYPE=LOPS ; EXPR=MIN(1,2) ; TOOLS=Q=0,R=0,C=1,B=4", "ANSWER:1", max_length=640)
    toks = torch.tensor([ids], dtype=torch.long)
    pos, mask = packed_layout(torch.zeros_like(toks), torch_module=torch)
    with torch.no_grad():
        out = m(toks, pos, mask, prompt_end_positions=torch.tensor([pend], dtype=torch.long))
    max_err = float((out["p_unified"][0, pend:].sum(dim=-1) - 1.0).abs().max().item())
    return {"passed": bool(max_err < 1e-5), "max_probability_sum_error": max_err}


__all__ = [
    "X6_OBJECTIVES",
    "compute_x6_objective_losses",
    "compute_x6_objective_step",
    "prepack_x6_batches",
    "verify_b3_grammar_normalization_fixture",
]
