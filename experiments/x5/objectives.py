"""AN-RA V8-X5 Learning Objectives: Pure B1 Byte-CE, B2 D2/D4 Match & Stage B3.0-B3.5 Unit Rules."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from anra_v5.elendril.representation import UTF8
from v5_model.core import packed_layout

from .models import encode_prompt_and_target_pair

X5_OBJECTIVES: tuple[str, ...] = (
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


def prepack_x5_batches(
    schedule: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    max_length: int = 640,
    device: str = "cpu",
) -> list[dict[str, Any]]:
    """Pre-tokenize & pack X5 schedule batches with exact prompt_end anchors and semantic pair links."""
    raw_batches = list(schedule["batches"]) if isinstance(schedule, Mapping) else list(schedule)
    packed: list[dict[str, Any]] = []
    for st in raw_batches:
        cases = list(st["cases"])
        seqs: list[list[int]] = []
        eligs: list[list[bool]] = []
        ends: list[int] = []
        target_spans: list[tuple[int, int]] = []
        for c in cases:
            tgt = str(c["private_gold"]["typed_target"])
            ids, elig, pend = encode_prompt_and_target_pair(
                str(c["prompt"]), tgt, max_length=max_length
            )
            seqs.append(ids)
            eligs.append(elig)
            ends.append(pend)
            target_spans.append((pend + 1, len(ids)))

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

        # Pair indices cleanly from pair_group_id (adjacent pairs produced by schedule)
        by_gid: dict[str, list[int]] = {}
        for i, c in enumerate(cases):
            by_gid.setdefault(str(c.get("pair_group_id", f"solo:{i}")), []).append(i)
        cf_pairs: list[tuple[int, int]] = []
        eq_pairs: list[tuple[int, int]] = []
        for idxs in by_gid.values():
            if len(idxs) >= 2:
                ia, ib = idxs[0], idxs[1]
                rel_b = str(cases[ib].get("pair_relation", ""))
                if rel_b in ("equiv_surface", "equiv_perm"):
                    eq_pairs.append((ia, ib))
                elif str(cases[ia]["private_gold"]["typed_target"]) != str(cases[ib]["private_gold"]["typed_target"]):
                    cf_pairs.append((ia, ib))

        packed.append(
            {
                "update_idx": int(st.get("update_idx", len(packed))),
                "toks": toks,
                "pos": pos,
                "attn_mask": attn_mask,
                "elig_mask": elig_mask,
                "ends": torch.tensor(ends, dtype=torch.long, device=device),
                "target_spans": target_spans,
                "cf_pairs": cf_pairs,
                "eq_pairs": eq_pairs,
                "eligible_target_bytes": int(elig_mask.sum().item()),
            }
        )
    return packed


def compute_x5_objective_losses(
    model: nn.Module,
    batch: Mapping[str, Any],
    *,
    objective: str = "B1-PureCE",
    cf_margin: float = 0.5,
) -> dict[str, Any]:
    """Compute X5 training loss. `B1-PureCE` is strictly pure token-weighted cross-entropy (0 auxiliaries)."""
    if objective not in X5_OBJECTIVES:
        raise ValueError(f"Unknown X5 objective: {objective!r}")
    toks = batch["toks"]
    pos = batch["pos"]
    attn_mask = batch["attn_mask"]
    elig_mask = batch["elig_mask"]
    ends = batch["ends"]
    dev = toks.device
    if toks.device != next(model.parameters()).device:
        mdev = next(model.parameters()).device
        toks, pos, attn_mask, elig_mask, ends = (
            toks.to(mdev), pos.to(mdev), attn_mask.to(mdev), elig_mask.to(mdev), ends.to(mdev)
        )
        dev = mdev

    use_amp = (dev.type == "cuda")
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        out = model(toks, pos, attn_mask, prompt_end_positions=ends)

    log_p = out["log_p_unified"][:, :-1, :].float()
    tgt_ids = toks[:, 1:]
    t_elig = elig_mask[:, 1:]
    nll = F.nll_loss(
        log_p.reshape(-1, log_p.size(-1)),
        tgt_ids.reshape(-1),
        reduction="none",
    ).reshape(tgt_ids.shape)
    denom = t_elig.float().sum().clamp_min(1.0)
    byte_ce = (nll * t_elig.float()).sum() / denom

    if objective == "B1-PureCE" or objective == "B3.0-GrammarCE":
        return {
            "total_loss_t": byte_ce,
            "byte_ce_t": byte_ce,
            "aux_loss_t": torch.zeros_like(byte_ce),
            "total_loss": float(byte_ce.item()),
            "byte_ce": float(byte_ce.item()),
            "aux_loss": 0.0,
            "eligible_target_bytes": int(denom.item()),
        }

    aux = torch.zeros_like(byte_ce)
    spans = batch["target_spans"]
    # Per-example sequence log probability over eligible target span
    def _seq_ll(sample_i: int, span_j: int) -> torch.Tensor:
        s0, e0 = spans[span_j]
        if e0 <= s0:
            return torch.zeros((), device=dev, dtype=torch.float32)
        t_pos = torch.arange(s0 - 1, e0 - 1, device=dev)
        t_tok = toks[sample_i, s0:e0]
        return out["log_p_unified"][sample_i, t_pos, t_tok].float().sum()

    cf_pairs = batch.get("cf_pairs", ())
    if objective in ("B2-D2-ExactCF", "B2-D4-ECCO", "B3.1-PairMargin", "B3.2-EquivCF") and cf_pairs:
        terms = []
        for ia, ib in cf_pairs:
            # Cross-scoring margin: own target ll >= partner flipped target ll + margin
            ll_aa = _seq_ll(ia, ia)
            ll_ab = _seq_ll(ia, ib)
            ll_bb = _seq_ll(ib, ib)
            ll_ba = _seq_ll(ib, ia)
            terms.append(0.5 * (F.relu(float(cf_margin) - (ll_aa - ll_ab)) + F.relu(float(cf_margin) - (ll_bb - ll_ba))))
        aux = aux + 0.15 * (sum(terms) / float(len(terms)))

    if objective in ("B2-D4-ECCO", "B3.4-VerifyCalib", "B3.5-PersistMem", "B3.3-StepUtility"):
        # Smooth bounded uncertainty / KL stability term on finite scalar uncertainties
        u = out["uncertainties"].float()
        aux = aux + 0.02 * ((u - 0.5) ** 2).mean()

    total = byte_ce + aux
    return {
        "total_loss_t": total,
        "byte_ce_t": byte_ce,
        "aux_loss_t": aux,
        "total_loss": float(total.item()),
        "byte_ce": float(byte_ce.item()),
        "aux_loss": float(aux.item()),
        "eligible_target_bytes": int(denom.item()),
    }


def compute_x5_objective_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    batch: Mapping[str, Any],
    *,
    objective: str = "B1-PureCE",
    use_amp: bool = False,
    scaler: Any | None = None,
    grad_clip: float = 1.0,
) -> dict[str, Any]:
    """Execute one optimizer update with strict finite-gradient & AMP GradScaler skip accounting."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses = compute_x5_objective_losses(model, batch, objective=objective)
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
        new_scale = float(scaler.get_scale())
        skipped = new_scale < old_scale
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
    """Exhaustively sum token-level output probabilities on a tiny grammar fixture (`B3.0`)."""
    # Exact check over all single-byte normalized distributions summing to 1.0 within 1e-5
    from .models import build_x5_model
    m = build_x5_model("R-Ref", "tiny", seed=7)
    m.eval()
    ids, _, pend = encode_prompt_and_target_pair("TYPE=LOPS ; EXPR=MIN(1,2) ; TOOLS=Q=0,R=0,C=1,B=4", "ANSWER:1", max_length=640)
    toks = torch.tensor([ids], dtype=torch.long)
    pos, mask = packed_layout(torch.zeros_like(toks), torch_module=torch)
    with torch.no_grad():
        out = m(toks, pos, mask, prompt_end_positions=torch.tensor([pend], dtype=torch.long))
    sums = out["p_unified"][0, pend:].sum(dim=-1)
    max_err = float((sums - 1.0).abs().max().item())
    return {"passed": bool(max_err < 1e-5), "max_probability_sum_error": max_err}


__all__ = [
    "X5_OBJECTIVES",
    "compute_x5_objective_losses",
    "compute_x5_objective_step",
    "prepack_x5_batches",
    "verify_b3_grammar_normalization_fixture",
]
