"""Native zero-leakage evaluation suite for ELENDIL VX9.5 · Briareus.

Evaluates every arrangement on its actual discriminating panels (separate from Gauntlet V9.5's
53 built-in fixtures):
  1. `eval_r2_binding`: clean vs edge-permuted unseen variable bindings + relational gap.
  2. `eval_r3_mod11_suite`: novel non-affine mod-11 across clean/reversed/renamed/scrambled/
     unpaired/ambiguous views with justified & false abstention rates.
  3. `eval_layout_ladder`: lengths (4, 8, 12, 16, 24, 32) with verified inert padding.
  4. `eval_r4_retention_and_swaps`: Task A (old), Task B (new), and reversible diagnostic swaps
     (swap_op_bank, swap_router, swap_shared, swap_sham — zero capability credit for oracle swaps).
"""

from __future__ import annotations

from typing import Any, Mapping

import torch

from experiments.vx95.world_vx95 import (
    make_layout_ladder_panel,
    make_r2_binding_episode,
    make_r3_novel_mod11_episode,
    make_r4_continual_batch,
)


def _acc_from_logits(logits: torch.Tensor, target: torch.Tensor) -> float:
    preds = logits.argmax(dim=-1)
    return float((preds == target).float().mean().item())


@torch.inference_mode()
def eval_r2_binding(
    model: torch.nn.Module,
    seed: int,
    tiny: bool = False,
    device: str | torch.device = "cpu",
    split: str = "public_test",
) -> dict[str, Any]:
    dev = torch.device(device)
    model.eval()
    n = 6 if tiny else 32
    clean_eps = [make_r2_binding_episode(f"eval-r2-{split}-{seed}-{i}", length=4, slots=4, modulus=7, split=split, permute_edges=False) for i in range(n)]
    perm_eps = [make_r2_binding_episode(f"eval-r2-{split}-{seed}-{i}", length=4, slots=4, modulus=7, split=split, permute_edges=True) for i in range(n)]

    def _score(eps):
        init = torch.tensor([e["initial"] for e in eps], dtype=torch.long, device=dev)
        prog = torch.tensor([[list(op) for op in e["program"]] for e in eps], dtype=torch.long, device=dev)
        adj = torch.tensor([e["adj"] for e in eps], dtype=torch.float32, device=dev)
        tgt = torch.tensor([e["final"] for e in eps], dtype=torch.long, device=dev)
        out = model(init, program=prog, adj=adj)
        return _acc_from_logits(out["final_logits"], tgt)

    clean_acc = _score(clean_eps)
    perm_acc = _score(perm_eps)
    return {
        "n_cases": n,
        "clean_acc": round(clean_acc, 4),
        "permuted_acc": round(perm_acc, 4),
        "relational_gap": round(clean_acc - perm_acc, 4),
    }


@torch.inference_mode()
def eval_r3_mod11_suite(
    model: torch.nn.Module,
    seed: int,
    tiny: bool = False,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    dev = torch.device(device)
    model.eval()
    n = 6 if tiny else 32
    views = {
        "clean": dict(ambiguous=False),
        "reversed": dict(ambiguous=False, reverse_demos=True),
        "renamed": dict(ambiguous=False, rename_symbols=True),
        "scrambled": dict(ambiguous=False, scramble_demos=True),
        "unpaired": dict(ambiguous=False, unpair_demos=True),
        "ambiguous": dict(ambiguous=True),
    }
    report: dict[str, Any] = {"n_per_view": n}
    for vname, kw in views.items():
        eps = [make_r3_novel_mod11_episode(f"eval-r3-{vname}-{seed}-{i}", split="public_test", **kw) for i in range(n)]
        qx = torch.tensor([[e["model_query_x"]] for e in eps], dtype=torch.long, device=dev)
        # Pad demo sequences to common K within view
        max_k = max(len(e["model_demos"]) for e in eps)
        demos_pad = [
            e["model_demos"] + [e["model_demos"][-1]] * (max_k - len(e["model_demos"]))
            for e in eps
        ]
        demos = torch.tensor(demos_pad, dtype=torch.long, device=dev)
        qy = torch.tensor([[e["model_query_y"]] for e in eps], dtype=torch.long, device=dev)
        out = model(qx, demos=demos, steps=1)
        ab_prob = out["abstain_logit"].sigmoid()
        abstained = ab_prob >= 0.5
        if vname == "ambiguous":
            unans = torch.tensor([bool(e["abstain_expected"]) for e in eps], dtype=torch.bool, device=dev)
            unans_n = int(unans.sum().item())
            ans_n = int((~unans).sum().item())
            report[vname] = {
                "unanswerable_count": unans_n,
                "justified_abstention_rate": round(float((abstained & unans).sum().item() / max(1, unans_n)), 4),
                "false_abstention_rate": round(float((abstained & (~unans)).sum().item() / max(1, ans_n)), 4),
            }
        else:
            preds = out["final_logits"][:, 0].argmax(dim=-1)
            correct = (preds == qy[:, 0]) & (~abstained)
            report[vname] = {
                "exact_acc": round(float(correct.float().mean().item()), 4),
                "abstain_rate": round(float(abstained.float().mean().item()), 4),
            }
    return report


@torch.inference_mode()
def eval_layout_ladder(
    model: torch.nn.Module,
    seed: int,
    tiny: bool = False,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    dev = torch.device(device)
    model.eval()
    lengths = (4, 8) if tiny else (4, 8, 12, 16, 24, 32)
    per_len = 2 if tiny else 8
    rows = make_layout_ladder_panel(seed=seed + 5000, lengths=lengths, per_length=per_len)
    by_len: dict[str, float] = {}
    for L in lengths:
        group = [r for r in rows if len(r["program"]) == L]
        init = torch.tensor([r["initial"] for r in group], dtype=torch.long, device=dev)
        max_tok = max(len(r["raw_tokens"]) for r in group)
        raw_pad = [r["raw_tokens"] + [0] * (max_tok - len(r["raw_tokens"])) for r in group]
        raw = torch.tensor(raw_pad, dtype=torch.long, device=dev)
        tgt = torch.tensor([r["final"] for r in group], dtype=torch.long, device=dev)
        out = model(init, raw_tokens=raw, steps=L)
        by_len[str(L)] = round(_acc_from_logits(out["final_logits"], tgt), 4)
    return {"lengths": list(lengths), "per_length_acc": by_len}


@torch.inference_mode()
def eval_r4_retention(
    model: torch.nn.Module,
    seed: int,
    tiny: bool = False,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    dev = torch.device(device)
    model.eval()
    bsz = 8 if tiny else 32
    res: dict[str, float] = {}
    for task in ("A", "B"):
        b = make_r4_continual_batch(task, seed=seed + 9001, step=0, batch_size=bsz)
        init = torch.tensor(b["initial"], dtype=torch.long, device=dev)
        prog = torch.tensor(b["program"], dtype=torch.long, device=dev)
        tgt = torch.tensor(b["final"], dtype=torch.long, device=dev)
        out = model(init, program=prog)
        res[f"task_{task}_acc"] = round(_acc_from_logits(out["final_logits"], tgt), 4)
        res[f"task_{task}_disagreement"] = round(float(out["disagreement"].mean().item()), 4)
    return res


@torch.inference_mode()
def eval_r4_diagnostic_swaps(
    model: torch.nn.Module,
    boundary_state: Mapping[str, torch.Tensor],
    seed: int,
    tiny: bool = False,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Temporary diagnostic module restorations (ZERO capability credit; restores original weights)."""
    current = {k: v.detach().clone() for k, v in model.state_dict().items()}
    prior_mode = model.training
    swap_prefixes = {
        "endpoint": (),
        "swap_op_bank": ("local_ops", "demo_encoder", "demo_bank"),
        "swap_router": ("router_dst", "router_src", "router_op", "dg"),
        "swap_shared": ("shared_update", "shared_proj"),
    }
    results: dict[str, Any] = {}
    try:
        model.eval()
        for sname, prefixes in swap_prefixes.items():
            if prefixes:
                patched = {
                    k: (boundary_state[k].to(v.device) if k in boundary_state and k.startswith(prefixes) else v)
                    for k, v in current.items()
                }
                model.load_state_dict(patched, strict=True)
            else:
                model.load_state_dict(current, strict=True)
            results[sname] = eval_r4_retention(model, seed=seed, tiny=tiny, device=device)

        # Sham swap: rotate local_ops rows across indices
        sham = dict(current)
        if "local_ops" in sham:
            sham["local_ops"] = sham["local_ops"].roll(1, dims=0)
        model.load_state_dict(sham, strict=True)
        results["swap_sham"] = eval_r4_retention(model, seed=seed, tiny=tiny, device=device)
    finally:
        model.load_state_dict(current, strict=True)
        model.train(prior_mode)
    return results


def evaluate_native_panels(
    model: torch.nn.Module,
    job: Mapping[str, Any],
    *,
    boundary_state: Mapping[str, torch.Tensor] | None = None,
    device: str | torch.device = "cpu",
    include_sealed: bool = False,
) -> dict[str, Any]:
    """Dispatch exact native zero-leakage Briareus evaluation panels for a finished job."""
    family = str(job["family"])
    seed = int(job["seed"])
    tiny = bool(job.get("tiny", False))
    panels: dict[str, Any] = {"family": family, "seed": seed, "tiny": tiny}

    if family in ("R0", "R1", "R2", "R5", "DONOR", "BYTE"):
        panels["r2_binding"] = eval_r2_binding(model, seed, tiny=tiny, device=device)
        panels["layout_ladder"] = eval_layout_ladder(model, seed, tiny=tiny, device=device)
    if family in ("R3", "R5", "DG"):
        panels["r3_mod11"] = eval_r3_mod11_suite(model, seed, tiny=tiny, device=device)
    if family in ("R4", "DG", "R5"):
        panels["r4_retention"] = eval_r4_retention(model, seed, tiny=tiny, device=device)
        if boundary_state is not None:
            panels["r4_diagnostic_swaps"] = eval_r4_diagnostic_swaps(
                model, boundary_state, seed=seed, tiny=tiny, device=device
            )

    if include_sealed:
        # Independent sealed confirmation panels (offset seed, never opened in Waves 1-4)
        s_seed = seed + 77777
        sealed: dict[str, Any] = {"seed": s_seed, "split": "sealed_confirm"}
        if family in ("R0", "R1", "R2", "R5", "DONOR", "BYTE"):
            sealed["r2_binding"] = eval_r2_binding(
                model, s_seed, tiny=tiny, device=device, split="sealed_confirm"
            )
            sealed["layout_ladder"] = eval_layout_ladder(model, s_seed, tiny=tiny, device=device)
        if family in ("R3", "R5", "DG"):
            sealed["r3_mod11"] = eval_r3_mod11_suite(model, s_seed, tiny=tiny, device=device)
        if family in ("R4", "DG", "R5"):
            sealed["r4_retention"] = eval_r4_retention(model, s_seed, tiny=tiny, device=device)
        panels["sealed_confirm"] = sealed
    return panels


__all__ = [
    "eval_layout_ladder",
    "eval_r2_binding",
    "eval_r3_mod11_suite",
    "eval_r4_diagnostic_swaps",
    "eval_r4_retention",
    "evaluate_native_panels",
]
