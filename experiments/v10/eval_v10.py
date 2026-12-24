"""Native zero-leakage evaluation suite for ELENDIL V10 · Briareus V4.

Covers all 5 V10 pillars:
  1. `eval_r2_binding`: clean vs edge-permuted relational binding + relational gap.
  2. `eval_raw_layout_ladder`: raw-token binding extrapolation up to L48 with inert padding & distractors.
  3. `eval_r3_mod11_suite`: 6-view non-affine mod-11 rule induction + justified/false abstention.
  4. `eval_r3_in_r2_composed`: 5-col composition invoking demo-inferred rule f inside Z_11 programs.
  5. `eval_r4_abc_retention` & causal swaps: A -> B -> C retention + swap_shared_core localization.
  6. `eval_code_trace_suite`: UTF-8 mini-Python execution (clean, branch+distractor, L8 extrap).
"""

from __future__ import annotations

from typing import Any, Mapping

import torch

from experiments.v10.world_v10 import (
    make_v10_binding_episode,
    make_v10_code_trace_episode,
    make_v10_layout_ladder_panel,
    make_v10_multitask_continual_batch,
    make_v10_r3_in_r2_composed_episode,
    make_v10_r3_mod11_episode,
)


def _acc(logits: torch.Tensor, target: torch.Tensor) -> float:
    return float((logits.argmax(dim=-1) == target).float().mean().item())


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
    clean_eps = [make_v10_binding_episode(f"eval-r2-{split}-{seed}-{i}", length=4, slots=4, modulus=7, split=split, permute_edges=False) for i in range(n)]
    perm_eps = [make_v10_binding_episode(f"eval-r2-{split}-{seed}-{i}", length=4, slots=4, modulus=7, split=split, permute_edges=True) for i in range(n)]

    def _score(eps):
        init = torch.tensor([e["initial"] for e in eps], dtype=torch.long, device=dev)
        prog = torch.tensor([[list(op) for op in e["program"]] for e in eps], dtype=torch.long, device=dev)
        adj = torch.tensor([e["adj"] for e in eps], dtype=torch.float32, device=dev)
        tgt = torch.tensor([e["final"] for e in eps], dtype=torch.long, device=dev)
        out = model(init, program=prog, adj=adj)
        return _acc(out["final_logits"], tgt)

    clean_acc = _score(clean_eps)
    perm_acc = _score(perm_eps)
    return {
        "n_cases": n,
        "clean_acc": round(clean_acc, 4),
        "permuted_acc": round(perm_acc, 4),
        "relational_gap": round(clean_acc - perm_acc, 4),
    }


@torch.inference_mode()
def eval_raw_layout_ladder(
    model: torch.nn.Module,
    seed: int,
    tiny: bool = False,
    device: str | torch.device = "cpu",
    lengths: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    dev = torch.device(device)
    model.eval()
    use_lengths = lengths or ((4, 8) if tiny else (4, 8, 12, 16, 24, 32, 48))
    per_len = 2 if tiny else 16
    rows = make_v10_layout_ladder_panel(seed=seed + 5000, lengths=use_lengths, per_length=per_len)
    by_len: dict[str, float] = {}
    copy_floor: dict[str, float] = {}
    for L in use_lengths:
        group = [r for r in rows if len(r["program"]) == L]
        init = torch.tensor([r["initial"] for r in group], dtype=torch.long, device=dev)
        max_tok = max(len(r["raw_tokens"]) for r in group)
        raw_pad = [r["raw_tokens"] + [0] * (max_tok - len(r["raw_tokens"])) for r in group]
        raw = torch.tensor(raw_pad, dtype=torch.long, device=dev)
        tgt = torch.tensor([r["final"] for r in group], dtype=torch.long, device=dev)
        out = model(init, raw_tokens=raw, steps=L)
        by_len[str(L)] = round(_acc(out["final_logits"], tgt), 4)
        copy_floor[str(L)] = round(float((init == tgt).float().mean().item()), 4)
    return {"lengths": list(use_lengths), "per_length_acc": by_len, "copy_initial_floor": copy_floor}


@torch.inference_mode()
def eval_r3_mod11_suite(
    model: torch.nn.Module,
    seed: int,
    tiny: bool = False,
    device: str | torch.device = "cpu",
    split: str = "public_test",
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
        eps = [make_v10_r3_mod11_episode(f"eval-v10-r3-{split}-{vname}-{seed}-{i}", split=split, **kw) for i in range(n)]
        qx = torch.tensor([[e["model_query_x"]] for e in eps], dtype=torch.long, device=dev)
        max_k = max(len(e["model_demos"]) for e in eps)
        demos_pad = [e["model_demos"] + [e["model_demos"][-1]] * (max_k - len(e["model_demos"])) for e in eps]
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
                "raw_acc_no_abstain": round(float((preds == qy[:, 0]).float().mean().item()), 4),
                "abstain_rate": round(float(abstained.float().mean().item()), 4),
            }
    return report


@torch.inference_mode()
def eval_r3_in_r2_composed(
    model: torch.nn.Module,
    seed: int,
    tiny: bool = False,
    device: str | torch.device = "cpu",
    split: str = "public_test",
) -> dict[str, Any]:
    dev = torch.device(device)
    model.eval()
    n = 6 if tiny else 32
    eps = [make_v10_r3_in_r2_composed_episode(f"eval-r3r2-{split}-{seed}-{i}", length=4, slots=4, split=split) for i in range(n)]
    init = torch.tensor([e["initial"] for e in eps], dtype=torch.long, device=dev)
    prog = torch.tensor([[list(op) for op in e["program"]] for e in eps], dtype=torch.long, device=dev)
    adj = torch.tensor([e["adj"] for e in eps], dtype=torch.float32, device=dev)
    demos = torch.tensor([e["model_demos"] for e in eps], dtype=torch.long, device=dev)
    tgt = torch.tensor([e["final"] for e in eps], dtype=torch.long, device=dev)
    out = model(init, program=prog, adj=adj, demos=demos)
    return {
        "n_cases": n,
        "composed_acc": round(_acc(out["final_logits"], tgt), 4),
    }


@torch.inference_mode()
def eval_r4_abc_retention(
    model: torch.nn.Module,
    seed: int,
    tiny: bool = False,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    dev = torch.device(device)
    model.eval()
    bsz = 8 if tiny else 32
    res: dict[str, float] = {}
    for task in ("A", "B", "C"):
        b = make_v10_multitask_continual_batch(task, seed=seed + 9001, step=0, batch_size=bsz)
        init = torch.tensor(b["initial"], dtype=torch.long, device=dev)
        prog = torch.tensor(b["program"], dtype=torch.long, device=dev)
        tgt = torch.tensor(b["final"], dtype=torch.long, device=dev)
        out = model(init, program=prog)
        res[f"task_{task}_acc"] = round(_acc(out["final_logits"], tgt), 4)
    res["mean_AB_acc"] = round(0.5 * (res["task_A_acc"] + res["task_B_acc"]), 4)
    res["mean_ABC_acc"] = round((res["task_A_acc"] + res["task_B_acc"] + res["task_C_acc"]) / 3.0, 4)
    return res


@torch.inference_mode()
def eval_r4_abc_diagnostic_swaps(
    model: torch.nn.Module,
    boundary_state: Mapping[str, torch.Tensor],
    seed: int,
    tiny: bool = False,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    current = {k: v.detach().clone() for k, v in model.state_dict().items()}
    prior_mode = model.training
    swap_prefixes = {
        "endpoint": (),
        "swap_op_bank": ("local_ops", "step_op_bank", "step_op_bank_2"),
        "swap_router": ("router_dst", "router_src", "router_op"),
        "swap_shared_core": ("shared_update", "shared_proj", "shared_write_gate", "relational"),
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
            results[sname] = eval_r4_abc_retention(model, seed=seed, tiny=tiny, device=device)

        sham = dict(current)
        if "local_ops" in sham:
            sham["local_ops"] = sham["local_ops"].roll(1, dims=0)
        model.load_state_dict(sham, strict=True)
        results["swap_sham"] = eval_r4_abc_retention(model, seed=seed, tiny=tiny, device=device)
    finally:
        model.load_state_dict(current, strict=True)
        model.train(prior_mode)
    return results


@torch.inference_mode()
def eval_code_trace_suite(
    model: torch.nn.Module,
    seed: int,
    tiny: bool = False,
    device: str | torch.device = "cpu",
    split: str = "public_test",
) -> dict[str, Any]:
    dev = torch.device(device)
    model.eval()
    n = 6 if tiny else 32
    views = {
        "clean_L4": dict(length=4, with_branch=False, with_distractor=False),
        "branch_dist_L4": dict(length=4, with_branch=True, with_distractor=True),
        "extrap_L8": dict(length=8, with_branch=True, with_distractor=True),
    }
    out_map: dict[str, Any] = {"n_per_view": n, "copy_initial_floor": {}}
    for vname, kw in views.items():
        eps = [make_v10_code_trace_episode(f"eval-code-{split}-{vname}-{seed}-{i}", split=split, **kw) for i in range(n)]
        init = torch.tensor([e["initial"] for e in eps], dtype=torch.long, device=dev)
        max_b = max(len(e["raw_bytes"]) for e in eps)
        raw = torch.tensor([e["raw_bytes"] + [0] * (max_b - len(e["raw_bytes"])) for e in eps], dtype=torch.long, device=dev)
        tgt = torch.tensor([e["final"] for e in eps], dtype=torch.long, device=dev)
        out = model(init, raw_tokens=raw, steps=int(kw["length"]))
        out_map[vname] = round(_acc(out["final_logits"], tgt), 4)
        out_map["copy_initial_floor"][vname] = round(float((init == tgt).float().mean().item()), 4)
    return out_map


def evaluate_v10_panels(
    model: torch.nn.Module,
    job: Mapping[str, Any],
    *,
    boundary_state: Mapping[str, torch.Tensor] | None = None,
    device: str | torch.device = "cpu",
    include_sealed: bool = False,
) -> dict[str, Any]:
    family = str(job["family"])
    seed = int(job["seed"])
    tiny = bool(job.get("tiny", False))
    panels: dict[str, Any] = {"family": family, "seed": seed, "tiny": tiny}

    if family in ("R2", "UNIFIED"):
        panels["r2_binding"] = eval_r2_binding(model, seed, tiny=tiny, device=device)
        panels["raw_layout_ladder"] = eval_raw_layout_ladder(model, seed, tiny=tiny, device=device)
    if family in ("R3", "UNIFIED"):
        panels["r3_mod11"] = eval_r3_mod11_suite(model, seed, tiny=tiny, device=device)
        panels["r3_in_r2"] = eval_r3_in_r2_composed(model, seed, tiny=tiny, device=device)
    if family in ("R4_ABC", "UNIFIED"):
        panels["r4_abc"] = eval_r4_abc_retention(model, seed, tiny=tiny, device=device)
        if boundary_state is not None:
            panels["r4_abc_swaps"] = eval_r4_abc_diagnostic_swaps(model, boundary_state, seed=seed, tiny=tiny, device=device)
    if family in ("CODE", "UNIFIED"):
        panels["code_trace"] = eval_code_trace_suite(model, seed, tiny=tiny, device=device)

    if include_sealed:
        s_seed = seed + 77777
        sealed: dict[str, Any] = {"seed": s_seed, "split": "sealed_confirm"}
        if family in ("R2", "UNIFIED"):
            sealed["r2_binding"] = eval_r2_binding(model, s_seed, tiny=tiny, device=device, split="sealed_confirm")
            sealed["raw_layout_ladder"] = eval_raw_layout_ladder(model, s_seed, tiny=tiny, device=device)
        if family in ("R3", "UNIFIED"):
            sealed["r3_mod11"] = eval_r3_mod11_suite(model, s_seed, tiny=tiny, device=device, split="sealed_confirm")
            sealed["r3_in_r2"] = eval_r3_in_r2_composed(model, s_seed, tiny=tiny, device=device, split="sealed_confirm")
        if family in ("R4_ABC", "UNIFIED"):
            sealed["r4_abc"] = eval_r4_abc_retention(model, s_seed, tiny=tiny, device=device)
        if family in ("CODE", "UNIFIED"):
            sealed["code_trace"] = eval_code_trace_suite(model, s_seed, tiny=tiny, device=device, split="sealed_confirm")
        panels["sealed_confirm"] = sealed
    return panels


__all__ = [
    "eval_code_trace_suite",
    "eval_r2_binding",
    "eval_r3_in_r2_composed",
    "eval_r3_mod11_suite",
    "eval_r4_abc_diagnostic_swaps",
    "eval_r4_abc_retention",
    "eval_raw_layout_ladder",
    "evaluate_v10_panels",
]
