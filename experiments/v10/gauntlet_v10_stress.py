"""GAUNTLET V10 — Anti-Shortcut Stress Testing & Per-Component Causal Ablation Suite.

Tests EVERY claimed capability of ELENDIL V10 · Briareus V4 under conditions where shortcuts
(copy-initial, demo key-value lookup, shared-op hiding, comment/padding memorization,
padding-length abstention cheats) mathematically FAIL:

  T1. Overwritten-Slot Binding & Multi-Hop Counterfactual Flip (copy_floor ~14.3%)
  T2. Raw-Token Invariance (inert_pad 0/8/16, mid distractor) & L4..L32 Extrapolation
  T3. Few-Shot Rule Induction Counterfactual Demo-Flip, Order/Rename Invariance,
      Padding-Invariant Abstention (K=2 vs K=3), & Unseen-Source-Only R3-in-R2
  T4. Continual A->B->C Unique-Op-Only (T/U/V with ZERO G) & Cross-Task Composition {T,U,V}
  T5. Mini-Python Paired Branch-Flip Counterfactual, Comment Immunity, & L8/L12 Extrap
  +   Per-Component Reversible Causal Ablation & Structural Integrity Audit
  +   CLI `--selfcheck` Shortcut-Calibration Gate (exact_oracle=1.0, shortcuts rejected)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from typing import Any, Callable, Mapping

import torch

from experiments.v10.world_v10 import (
    DISTRACTOR_END,
    DISTRACTOR_START,
    NOOP_OP,
    _eval_quad_mod11,
    _independent_eval_code_trace,
    make_v10_binding_episode,
    make_v10_multitask_continual_batch,
    make_v10_r3_mod11_episode,
)


def _acc(logits: torch.Tensor, target: torch.Tensor) -> float:
    return float((logits.argmax(dim=-1) == target).float().mean().item())


def _param_sha(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode("utf-8"))
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def _make_all_written_binding_pair(
    uid: str,
    *,
    length: int = 4,
    slots: int = 4,
    modulus: int = 7,
    inert_pad: int = 0,
    distractor_tokens: int = 0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Generate paired binding episodes where EVERY slot is overwritten and step 0 flips output."""
    rng = random.Random(f"gv10-t1-{uid}")
    for attempt in range(32):
        initial = [rng.randrange(modulus) for _ in range(slots)]
        # Guarantee every register slot 0..slots-1 is written at least once
        dst_order = list(range(slots))
        rng.shuffle(dst_order)
        if length > slots:
            dst_order.extend(rng.randrange(slots) for _ in range(length - slots))
        else:
            dst_order = dst_order[:length]

        ops_a: list[tuple[int, int, int, int]] = []
        edges: list[tuple[int, int]] = []
        for dst in dst_order:
            src = rng.randrange(slots)
            a = rng.randrange(1, modulus)
            b = rng.randrange(modulus)
            ops_a.append((dst, src, a, b))
            edges.append((src, dst))

        # Flip b at step 0 -> counterfactual program B
        d0, s0, a0, b0 = ops_a[0]
        ops_b = [(d0, s0, a0, (b0 + 1) % modulus)] + ops_a[1:]

        def _exec(ops: list[tuple[int, int, int, int]]) -> tuple[list[int], list[int]]:
            st = list(initial)
            for d, s, a, b in ops:
                st[d] = (a * st[s] + b) % modulus
            raw: list[int] = [NOOP_OP] * inert_pad
            for idx, (d, s, a, b) in enumerate(ops):
                if distractor_tokens > 0 and idx == len(ops) // 2:
                    raw.extend([DISTRACTOR_START, *([210] * distractor_tokens), DISTRACTOR_END])
                raw.extend([1, d + 5, 2, s + 5, 3, a + 16, b + 32, 4])
            return st, raw

        fin_a, raw_a = _exec(ops_a)
        fin_b, raw_b = _exec(ops_b)
        if fin_a != fin_b:
            adj = [[0 for _ in range(slots)] for _ in range(slots)]
            for s, d in edges:
                adj[d][s] = 1
            perm = list(range(slots))
            perm = perm[1:] + perm[:1]
            adj_perm = [[adj[perm[i]][perm[j]] for j in range(slots)] for i in range(slots)]
            return (
                {"initial": initial, "program": ops_a, "raw_tokens": raw_a, "adj": adj, "adj_perm": adj_perm, "final": fin_a},
                {"initial": initial, "program": ops_b, "raw_tokens": raw_b, "adj": adj, "adj_perm": adj_perm, "final": fin_b},
            )
    raise RuntimeError(f"Failed to construct valid counterfactual pair for {uid}")


def _make_r3_counterfactual_pair(uid: str, *, split: str = "public_test") -> tuple[dict[str, Any], dict[str, Any]]:
    """Same demo_xs & unseen query_x, flip quadratic coeff a -> (a % 3) + 1 so query_y flips."""
    rng = random.Random(f"gv10-t3-{uid}")
    for _ in range(32):
        a1 = rng.randrange(1, 4)
        a2 = (a1 % 3) + 1
        b = rng.randrange(11)
        c = rng.randrange(11)
        xs = rng.sample(range(11), 4)
        demo_xs, qx = xs[:3], xs[3]
        y1 = _eval_quad_mod11(qx, (a1, b, c))
        y2 = _eval_quad_mod11(qx, (a2, b, c))
        if y1 != y2:
            d1 = [(x, _eval_quad_mod11(x, (a1, b, c))) for x in demo_xs]
            d2 = [(x, _eval_quad_mod11(x, (a2, b, c))) for x in demo_xs]
            return (
                {"demos": d1, "query_x": qx, "query_y": y1},
                {"demos": d2, "query_x": qx, "query_y": y2},
            )
    raise RuntimeError(f"Failed to build R3 counterfactual pair for {uid}")


def _make_r3_in_r2_unseen_src_episode(uid: str, *, length: int = 4, slots: int = 4) -> dict[str, Any]:
    """R3-in-R2 where at every op_mode=1 step, state[src] is GUARANTEED NOT in demo_xs!"""
    modulus = 11
    rng = random.Random(f"gv10-t3comp-{uid}")
    for _ in range(64):
        coeff = (rng.randrange(1, 4), rng.randrange(modulus), rng.randrange(modulus))
        demo_xs = rng.sample(range(modulus), 3)
        demo_set = set(demo_xs)
        demos = [(x, _eval_quad_mod11(x, coeff)) for x in demo_xs]
        initial = [rng.randrange(modulus) for _ in range(slots)]
        # Pick step index for induced op_mode=1
        ind_t = rng.randrange(length)
        state = list(initial)
        ops: list[tuple[int, int, int, int, int]] = []
        edges: list[tuple[int, int]] = []
        valid = True
        for t in range(length):
            dst = rng.randrange(slots)
            if t == ind_t:
                unseen_srcs = [s for s in range(slots) if state[s] not in demo_set]
                if not unseen_srcs:
                    valid = False
                    break
                src = rng.choice(unseen_srcs)
                a, b, mode = 0, 0, 1
                state[dst] = _eval_quad_mod11(state[src], coeff)
            else:
                src = rng.randrange(slots)
                a = rng.randrange(1, modulus)
                b = rng.randrange(modulus)
                mode = 0
                state[dst] = (a * state[src] + b) % modulus
            ops.append((dst, src, a, b, mode))
            edges.append((src, dst))
        if valid:
            adj = [[0 for _ in range(slots)] for _ in range(slots)]
            for s, d in edges:
                adj[d][s] = 1
            return {
                "initial": initial,
                "demos": demos,
                "program": ops,
                "adj": adj,
                "final": state,
            }
    raise RuntimeError(f"Failed to build unseen-src R3-in-R2 episode {uid}")


def _make_unique_op_batch(op_sym: str, seed: int, batch_size: int = 32, *, length: int = 4) -> dict[str, Any]:
    """4-step program using ONLY one unique op (`T`, `U`, or `V`) — ZERO shared `G`!"""
    op_maps = {"T": (3, 4), "U": (5, 2), "V": (4, 5)}
    op_to_id = {"T": 1, "U": 2, "V": 3}
    a, b = op_maps[op_sym]
    oid = op_to_id[op_sym]
    rng = random.Random(f"gv10-uniq-{op_sym}-{seed}")
    initials, programs, finals = [], [], []
    for _ in range(batch_size):
        init = [rng.randrange(7) for _ in range(4)]
        st = list(init)
        prog = []
        for _ in range(length):
            dst, src = rng.randrange(4), rng.randrange(4)
            st[dst] = (a * st[src] + b) % 7
            prog.append([dst, src, oid])
        initials.append(init)
        programs.append(prog)
        finals.append(st)
    return {"initial": initials, "program": programs, "final": finals}


def _make_cross_task_composed_batch(seed: int, batch_size: int = 32, *, length: int = 4) -> dict[str, Any]:
    """Mixes `{T, U, V}` in the SAME program (never co-occurred during phase-isolated training!)."""
    op_maps = {"T": (3, 4), "U": (5, 2), "V": (4, 5)}
    op_to_id = {"T": 1, "U": 2, "V": 3}
    rng = random.Random(f"gv10-cross-{seed}")
    initials, programs, finals = [], [], []
    for _ in range(batch_size):
        init = [rng.randrange(7) for _ in range(4)]
        st = list(init)
        syms = ["T", "U", "V", rng.choice(("T", "U", "V"))]
        rng.shuffle(syms)
        prog = []
        for sym in syms[:length]:
            a, b = op_maps[sym]
            dst, src = rng.randrange(4), rng.randrange(4)
            st[dst] = (a * st[src] + b) % 7
            prog.append([dst, src, op_to_id[sym]])
        initials.append(init)
        programs.append(prog)
        finals.append(st)
    return {"initial": initials, "program": programs, "final": finals}


def _make_branch_flip_code_pair(uid: str, *, slots: int = 4, modulus: int = 7) -> tuple[dict[str, Any], dict[str, Any]]:
    """EXACT same mini-Python code, flipping ONLY `initial[cond_r]` from `thresh-1` to `thresh`."""
    rng = random.Random(f"gv10-t5-{uid}")
    for _ in range(32):
        cond_r = rng.randrange(slots)
        dst = rng.randrange(slots)
        src = rng.randrange(slots)
        a = rng.randrange(1, modulus)
        b = rng.randrange(modulus)
        thresh = rng.randrange(1, modulus)
        base_init = [rng.randrange(modulus) for _ in range(slots)]
        init_f = list(base_init)
        init_t = list(base_init)
        init_f[cond_r] = thresh - 1
        init_t[cond_r] = thresh

        body_line = f"if r{cond_r}>={thresh}: r{dst}=({a}*r{src}+{b})%{modulus}"
        # Add 2 unconditional assignments on other lines so trace is multi-step (L=3)
        d1, s1, a1, b1 = rng.randrange(slots), rng.randrange(slots), rng.randrange(1, modulus), rng.randrange(modulus)
        d2, s2, a2, b2 = rng.randrange(slots), rng.randrange(slots), rng.randrange(1, modulus), rng.randrange(modulus)
        if d1 == cond_r:
            d1 = (cond_r + 1) % slots
        if d2 == cond_r:
            d2 = (cond_r + 2) % slots

        stmt_lines = [
            f"r{d1}=({a1}*r{s1}+{b1})%{modulus}",
            body_line,
            f"r{d2}=({a2}*r{s2}+{b2})%{modulus}",
        ]
        txt_f = "\n".join([" ".join(f"r{i}={v}" for i, v in enumerate(init_f)), *stmt_lines])
        txt_t = "\n".join([" ".join(f"r{i}={v}" for i, v in enumerate(init_t)), *stmt_lines])
        fin_f = _independent_eval_code_trace(txt_f, init_f)
        fin_t = _independent_eval_code_trace(txt_t, init_t)

        # Ensure the branch itself changed dst relative to skipping
        alt_f = list(fin_f)
        alt_f[cond_r] = thresh
        if fin_f[dst] != fin_t[dst] and fin_f != fin_t:
            return (
                {"initial": init_f, "text": txt_f, "raw_bytes": [b + 1 for b in txt_f.encode("utf-8")], "n_steps": 3, "final": fin_f},
                {"initial": init_t, "text": txt_t, "raw_bytes": [b + 1 for b in txt_t.encode("utf-8")], "n_steps": 3, "final": fin_t},
            )
    raise RuntimeError(f"Failed to construct branch-flip pair for {uid}")


def _make_all_written_code_episode(uid: str, *, length: int = 4, with_comment: bool = False) -> dict[str, Any]:
    rng = random.Random(f"gv10-code-aw-{uid}")
    slots, modulus = 4, 7
    initial = [rng.randrange(modulus) for _ in range(slots)]
    dst_order = list(range(slots))
    rng.shuffle(dst_order)
    if length > slots:
        dst_order.extend(rng.randrange(slots) for _ in range(length - slots))
    lines = [" ".join(f"r{i}={v}" for i, v in enumerate(initial))]
    for idx, dst in enumerate(dst_order[:length]):
        if with_comment and idx == length // 2:
            lines.append("# note: skip 88")
        src = rng.randrange(slots)
        a = rng.randrange(1, modulus)
        b = rng.randrange(modulus)
        lines.append(f"r{dst}=({a}*r{src}+{b})%{modulus}")
    text = "\n".join(lines)
    final = _independent_eval_code_trace(text, initial)
    return {
        "initial": initial,
        "text": text,
        "raw_bytes": [b + 1 for b in text.encode("utf-8")],
        "n_steps": length,
        "final": final,
    }


@torch.inference_mode()
def stress_t1_binding_counterfactual(
    model: torch.nn.Module,
    seed: int,
    *,
    tiny: bool = False,
    device: str | torch.device = "cpu",
    split: str = "public_test",
) -> dict[str, Any]:
    dev = torch.device(device)
    model.eval()
    n = 6 if tiny else 32
    pairs = [_make_all_written_binding_pair(f"{split}-{seed}-{i}", length=4) for i in range(n)]
    ea = [p[0] for p in pairs]
    eb = [p[1] for p in pairs]

    def _pred(eps: list[dict[str, Any]], use_perm: bool = False) -> torch.Tensor:
        init = torch.tensor([e["initial"] for e in eps], dtype=torch.long, device=dev)
        prog = torch.tensor([[list(op) for op in e["program"]] for e in eps], dtype=torch.long, device=dev)
        adj = torch.tensor([e["adj_perm" if use_perm else "adj"] for e in eps], dtype=torch.float32, device=dev)
        return model(init, program=prog, adj=adj)["final_logits"].argmax(dim=-1)

    pa = _pred(ea)
    pb = _pred(eb)
    pp = _pred(ea, use_perm=True)
    ta = torch.tensor([e["final"] for e in ea], dtype=torch.long, device=dev)
    tb = torch.tensor([e["final"] for e in eb], dtype=torch.long, device=dev)
    init_t = torch.tensor([e["initial"] for e in ea], dtype=torch.long, device=dev)

    slot_acc = float((pa == ta).float().mean().item())
    copy_floor = float((init_t == ta).float().mean().item())
    perm_acc = float((pp == ta).float().mean().item())
    ok_a = (pa == ta).all(dim=-1)
    ok_b = (pb == tb).all(dim=-1)
    both_ok = float((ok_a & ok_b).float().mean().item())
    flipped = float((pa != pb).any(dim=-1).float().mean().item())
    return {
        "n_pairs": n,
        "all_written_acc": round(slot_acc, 4),
        "copy_initial_floor": round(copy_floor, 4),
        "above_copy_gain": round(slot_acc - copy_floor, 4),
        "paired_both_correct": round(both_ok, 4),
        "counterfactual_flip_rate": round(flipped, 4),
        "edge_permuted_acc": round(perm_acc, 4),
        "relational_gap": round(slot_acc - perm_acc, 4),
    }


@torch.inference_mode()
def stress_t2_raw_invariance(
    model: torch.nn.Module,
    seed: int,
    *,
    tiny: bool = False,
    device: str | torch.device = "cpu",
    split: str = "public_test",
) -> dict[str, Any]:
    dev = torch.device(device)
    model.eval()
    lengths = (4, 8) if tiny else (4, 8, 16, 32)
    n = 4 if tiny else 16

    def _run_cond(L: int, inert_pad: int, dist_tok: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        eps = [
            _make_all_written_binding_pair(f"t2-{split}-{seed}-L{L}-{i}", length=L, inert_pad=inert_pad, distractor_tokens=dist_tok)[0]
            for i in range(n)
        ]
        init = torch.tensor([e["initial"] for e in eps], dtype=torch.long, device=dev)
        max_t = max(len(e["raw_tokens"]) for e in eps)
        raw = torch.tensor([e["raw_tokens"] + [0] * (max_t - len(e["raw_tokens"])) for e in eps], dtype=torch.long, device=dev)
        tgt = torch.tensor([e["final"] for e in eps], dtype=torch.long, device=dev)
        preds = model(init, raw_tokens=raw, steps=L)["final_logits"].argmax(dim=-1)
        return preds, tgt, init

    by_len: dict[str, float] = {}
    copy_floor: dict[str, float] = {}
    for L in lengths:
        preds, tgt, init_t = _run_cond(L, 0, 0)
        by_len[str(L)] = round(float((preds == tgt).float().mean().item()), 4)
        copy_floor[str(L)] = round(float((init_t == tgt).float().mean().item()), 4)

    # Paired invariance at L=4
    p_clean, _, _ = _run_cond(4, 0, 0)
    p_pad8, _, _ = _run_cond(4, 8, 0)
    p_pad16, _, _ = _run_cond(4, 16, 0)
    p_dist, _, _ = _run_cond(4, 0, 4)

    top_L = str(lengths[-1])
    return {
        "n_per_length": n,
        "clean_by_length": by_len,
        "copy_initial_floor": copy_floor,
        "pad8_agreement_rate": round(float((p_clean == p_pad8).float().mean().item()), 4),
        "pad16_agreement_rate": round(float((p_clean == p_pad16).float().mean().item()), 4),
        "distractor_agreement_rate": round(float((p_clean == p_dist).float().mean().item()), 4),
        f"L{top_L}_above_copy_gain": round(by_len[top_L] - copy_floor[top_L], 4),
    }


@torch.inference_mode()
def stress_t3_induction_integrity(
    model: torch.nn.Module,
    seed: int,
    *,
    tiny: bool = False,
    device: str | torch.device = "cpu",
    split: str = "public_test",
) -> dict[str, Any]:
    dev = torch.device(device)
    model.eval()
    n = 6 if tiny else 32
    pairs = [_make_r3_counterfactual_pair(f"{split}-{seed}-{i}", split=split) for i in range(n)]

    def _run_r3(items: list[dict[str, Any]], *, reverse: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        qx = torch.tensor([[e["query_x"]] for e in items], dtype=torch.long, device=dev)
        ds = [list(reversed(e["demos"])) if reverse else e["demos"] for e in items]
        demos = torch.tensor(ds, dtype=torch.long, device=dev)
        out = model(qx, demos=demos, steps=1)
        preds = out["final_logits"][:, 0].argmax(dim=-1)
        ab = out["abstain_logit"].sigmoid() >= 0.5
        return preds, ab

    ea, eb = [p[0] for p in pairs], [p[1] for p in pairs]
    pa, ab_a = _run_r3(ea)
    pb, ab_b = _run_r3(eb)
    pa_rev, _ = _run_r3(ea, reverse=True)
    ta = torch.tensor([e["query_y"] for e in ea], dtype=torch.long, device=dev)
    tb = torch.tensor([e["query_y"] for e in eb], dtype=torch.long, device=dev)

    ok_a = (pa == ta) & (~ab_a)
    ok_b = (pb == tb) & (~ab_b)

    # Shortcut falsifier views (renamed, scrambled, unpaired)
    eps_unp = [make_v10_r3_mod11_episode(f"gv10-unp-{split}-{seed}-{i}", unpair_demos=True, split=split) for i in range(n)]
    eps_scr = [make_v10_r3_mod11_episode(f"gv10-scr-{split}-{seed}-{i}", scramble_demos=True, split=split) for i in range(n)]
    eps_ren = [make_v10_r3_mod11_episode(f"gv10-ren-{split}-{seed}-{i}", rename_symbols=True, split=split) for i in range(n)]

    def _run_ep(eps: list[dict[str, Any]]) -> float:
        qx = torch.tensor([[e["model_query_x"]] for e in eps], dtype=torch.long, device=dev)
        dm = torch.tensor([e["model_demos"] for e in eps], dtype=torch.long, device=dev)
        ty = torch.tensor([e["model_query_y"] for e in eps], dtype=torch.long, device=dev)
        out = model(qx, demos=dm, steps=1)
        preds = out["final_logits"][:, 0].argmax(dim=-1)
        ab = out["abstain_logit"].sigmoid() >= 0.5
        return float(((preds == ty) & (~ab)).float().mean().item())

    # Padding-invariant abstention: unpadded K=2 vs duplicate-padded K=3
    eps_amb = [make_v10_r3_mod11_episode(f"gv10-amb-{split}-{seed}-{i}", ambiguous=True, split=split) for i in range(n)]
    qx_amb = torch.tensor([[e["model_query_x"]] for e in eps_amb], dtype=torch.long, device=dev)
    dm_k2 = torch.tensor([e["model_demos"] for e in eps_amb], dtype=torch.long, device=dev)
    dm_k3 = torch.tensor([e["model_demos"] + [e["model_demos"][-1]] for e in eps_amb], dtype=torch.long, device=dev)
    ab_k2 = model(qx_amb, demos=dm_k2, steps=1)["abstain_logit"].sigmoid() >= 0.5
    ab_k3 = model(qx_amb, demos=dm_k3, steps=1)["abstain_logit"].sigmoid() >= 0.5

    # Unseen-src-only R3-in-R2 (eliminates demo_fit=1.0 key-value lookup shortcut!)
    comp_eps = [_make_r3_in_r2_unseen_src_episode(f"{split}-{seed}-{i}", length=4) for i in range(n)]
    c_init = torch.tensor([e["initial"] for e in comp_eps], dtype=torch.long, device=dev)
    c_prog = torch.tensor([[list(op) for op in e["program"]] for e in comp_eps], dtype=torch.long, device=dev)
    c_adj = torch.tensor([e["adj"] for e in comp_eps], dtype=torch.float32, device=dev)
    c_dm = torch.tensor([e["demos"] for e in comp_eps], dtype=torch.long, device=dev)
    c_tgt = torch.tensor([e["final"] for e in comp_eps], dtype=torch.long, device=dev)
    c_acc = _acc(model(c_init, program=c_prog, adj=c_adj, demos=c_dm)["final_logits"], c_tgt)

    clean_acc = float(ok_a.float().mean().item())
    unp_acc = _run_ep(eps_unp)
    return {
        "n_pairs": n,
        "unseen_query_acc": round(clean_acc, 4),
        "paired_both_correct": round(float((ok_a & ok_b).float().mean().item()), 4),
        "prediction_flip_rate": round(float((pa != pb).float().mean().item()), 4),
        "order_agreement_rate": round(float((pa == pa_rev).float().mean().item()), 4),
        "renamed_acc": round(_run_ep(eps_ren), 4),
        "scrambled_acc": round(_run_ep(eps_scr), 4),
        "unpaired_acc": round(unp_acc, 4),
        "clean_minus_unpaired_margin": round(clean_acc - unp_acc, 4),
        "ab_just_k2": round(float(ab_k2.float().mean().item()), 4),
        "ab_just_k3": round(float(ab_k3.float().mean().item()), 4),
        "ab_false_k3": round(float(ab_a.float().mean().item()), 4),
        "ab_padding_agreement": round(float((ab_k2 == ab_k3).float().mean().item()), 4),
        "r3_in_r2_unseen_src_acc": round(c_acc, 4),
    }


@torch.inference_mode()
def stress_t4_continual_integrity(
    model: torch.nn.Module,
    seed: int,
    *,
    tiny: bool = False,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    dev = torch.device(device)
    model.eval()
    bsz = 8 if tiny else 32
    res: dict[str, Any] = {}

    for task in ("A", "B", "C"):
        b = make_v10_multitask_continual_batch(task, seed=seed + 9001, step=0, batch_size=bsz)
        init = torch.tensor(b["initial"], dtype=torch.long, device=dev)
        prog = torch.tensor(b["program"], dtype=torch.long, device=dev)
        tgt = torch.tensor(b["final"], dtype=torch.long, device=dev)
        res[f"task_{task}_std"] = round(_acc(model(init, program=prog)["final_logits"], tgt), 4)

    uniq_floors = []
    for task, sym in (("A", "T"), ("B", "U"), ("C", "V")):
        b = _make_unique_op_batch(sym, seed=seed + 9101, batch_size=bsz)
        init = torch.tensor(b["initial"], dtype=torch.long, device=dev)
        prog = torch.tensor(b["program"], dtype=torch.long, device=dev)
        tgt = torch.tensor(b["final"], dtype=torch.long, device=dev)
        res[f"task_{task}_unique"] = round(_acc(model(init, program=prog)["final_logits"], tgt), 4)
        uniq_floors.append(float((init == tgt).float().mean().item()))

    bc = _make_cross_task_composed_batch(seed=seed + 9201, batch_size=bsz)
    ci = torch.tensor(bc["initial"], dtype=torch.long, device=dev)
    cp = torch.tensor(bc["program"], dtype=torch.long, device=dev)
    ct = torch.tensor(bc["final"], dtype=torch.long, device=dev)
    res["mean_AB_unique"] = round(0.5 * (res["task_A_unique"] + res["task_B_unique"]), 4)
    res["cross_task_composed_acc"] = round(_acc(model(ci, program=cp)["final_logits"], ct), 4)
    res["unique_copy_floor"] = round(sum(uniq_floors) / len(uniq_floors), 4)
    return res


@torch.inference_mode()
def stress_t5_code_trace_integrity(
    model: torch.nn.Module,
    seed: int,
    *,
    tiny: bool = False,
    device: str | torch.device = "cpu",
    split: str = "public_test",
) -> dict[str, Any]:
    dev = torch.device(device)
    model.eval()
    n = 6 if tiny else 32

    def _run_code(eps: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        init = torch.tensor([e["initial"] for e in eps], dtype=torch.long, device=dev)
        max_b = max(len(e["raw_bytes"]) for e in eps)
        raw = torch.tensor([e["raw_bytes"] + [0] * (max_b - len(e["raw_bytes"])) for e in eps], dtype=torch.long, device=dev)
        tgt = torch.tensor([e["final"] for e in eps], dtype=torch.long, device=dev)
        preds = model(init, raw_tokens=raw, steps=int(eps[0]["n_steps"]))["final_logits"].argmax(dim=-1)
        return preds, tgt, init

    # All-written clean & comment-distractor paired invariance
    aw_clean = [_make_all_written_code_episode(f"{split}-{seed}-{i}", length=4, with_comment=False) for i in range(n)]
    aw_comm = [_make_all_written_code_episode(f"{split}-{seed}-{i}", length=4, with_comment=True) for i in range(n)]
    p_cl, t_cl, i_cl = _run_code(aw_clean)
    p_cm, _, _ = _run_code(aw_comm)

    # Paired branch-flip counterfactual (exact same code, initial[cond_r] flips t-1 <-> t)
    bf_pairs = [_make_branch_flip_code_pair(f"{split}-{seed}-{i}") for i in range(n)]
    pf, tf, _ = _run_code([p[0] for p in bf_pairs])
    pt, tt, _ = _run_code([p[1] for p in bf_pairs])
    ok_f = (pf == tf).all(dim=-1)
    ok_t = (pt == tt).all(dim=-1)

    # Length extrapolation L8 / L12
    ext8 = [_make_all_written_code_episode(f"ext8-{split}-{seed}-{i}", length=8, with_comment=True) for i in range(n)]
    p8, t8, i8 = _run_code(ext8)
    out: dict[str, Any] = {
        "n_cases": n,
        "all_written_clean_L4": round(float((p_cl == t_cl).float().mean().item()), 4),
        "all_written_copy_floor_L4": round(float((i_cl == t_cl).float().mean().item()), 4),
        "comment_distractor_agreement": round(float((p_cl == p_cm).float().mean().item()), 4),
        "branch_false_acc": round(float((pf == tf).float().mean().item()), 4),
        "branch_true_acc": round(float((pt == tt).float().mean().item()), 4),
        "branch_paired_both_correct": round(float((ok_f & ok_t).float().mean().item()), 4),
        "branch_flip_sensitivity": round(float((pf != pt).any(dim=-1).float().mean().item()), 4),
        "extrap_L8_acc": round(float((p8 == t8).float().mean().item()), 4),
        "extrap_L8_copy_floor": round(float((i8 == t8).float().mean().item()), 4),
    }
    if not tiny:
        ext12 = [_make_all_written_code_episode(f"ext12-{split}-{seed}-{i}", length=12, with_comment=True) for i in range(n)]
        p12, t12, i12 = _run_code(ext12)
        out["extrap_L12_acc"] = round(float((p12 == t12).float().mean().item()), 4)
        out["extrap_L12_copy_floor"] = round(float((i12 == t12).float().mean().item()), 4)
    return out


@torch.inference_mode()
def audit_v10_components(
    model: torch.nn.Module,
    seed: int,
    *,
    tiny: bool = False,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Per-component structural integrity + reversible causal ablation delta audit."""
    dev = torch.device(device)
    model.eval()
    sha_before = _param_sha(model)
    all_finite = all(bool(torch.isfinite(p).all().item()) for p in model.parameters())
    param_count = sum(p.numel() for p in model.parameters())

    n = 6 if tiny else 16
    eps_r2 = [make_v10_binding_episode(f"aud-r2-{seed}-{i}", length=4, split="public_test") for i in range(n)]
    r2_init = torch.tensor([e["initial"] for e in eps_r2], dtype=torch.long, device=dev)
    r2_prog = torch.tensor([[list(op) for op in e["program"]] for e in eps_r2], dtype=torch.long, device=dev)
    r2_adj = torch.tensor([e["adj"] for e in eps_r2], dtype=torch.float32, device=dev)
    r2_tgt = torch.tensor([e["final"] for e in eps_r2], dtype=torch.long, device=dev)

    base_out = model(r2_init, program=r2_prog, adj=r2_adj)
    base_r2 = _acc(base_out["final_logits"], r2_tgt)
    call_counts = dict(getattr(model, "last_call_counts", {}))

    # Raw L4 baseline
    raw_max = max(len(e["raw_tokens"]) for e in eps_r2)
    r2_raw = torch.tensor([e["raw_tokens"] + [0] * (raw_max - len(e["raw_tokens"])) for e in eps_r2], dtype=torch.long, device=dev)
    base_raw_l4 = _acc(model(r2_init, raw_tokens=r2_raw, steps=4)["final_logits"], r2_tgt)

    ablations: dict[str, Any] = {}
    if hasattr(model, "ablate_mechanism"):
        for mode in ("disable_evidence", "disable_relational", "disable_shared", "disable_local", "disable_parser_cursor"):
            with model.ablate_mechanism(mode):
                if mode == "disable_parser_cursor":
                    ab_acc = _acc(model(r2_init, raw_tokens=r2_raw, steps=4)["final_logits"], r2_tgt)
                    ablations[mode] = {"metric": "raw_L4", "baseline": round(base_raw_l4, 4), "ablated": round(ab_acc, 4), "delta": round(ab_acc - base_raw_l4, 4)}
                else:
                    ab_acc = _acc(model(r2_init, program=r2_prog, adj=r2_adj)["final_logits"], r2_tgt)
                    ablations[mode] = {"metric": "r2_binding", "baseline": round(base_r2, 4), "ablated": round(ab_acc, 4), "delta": round(ab_acc - base_r2, 4)}
    else:
        ablations["status"] = "not_applicable_transformer_baseline"

    # Protector audit
    prot = getattr(model, "protector", None)
    protector_audit = {
        "mode": getattr(prot, "mode", "none"),
        "scope": getattr(prot, "scope", "none"),
        "consolidated": bool(getattr(prot, "consolidated", False)),
        "task_count": int(getattr(prot, "_task_count", 0)),
        "num_protected_params": len(getattr(prot, "_bases", {})),
        "anchor_loss": round(float(prot.subspace_anchor_loss(model).item()), 6) if prot is not None else 0.0,
    }

    # Demo bank audit (demo_fit vs unseen query_acc)
    has_bank = getattr(model, "demo_bank", None) is not None
    demo_audit: dict[str, Any] = {"present": has_bank}
    if has_bank:
        r3_eps = [make_v10_r3_mod11_episode(f"aud-r3-{seed}-{i}", ambiguous=False, split="public_test") for i in range(n)]
        qx = torch.tensor([[e["model_query_x"]] for e in r3_eps], dtype=torch.long, device=dev)
        dm = torch.tensor([e["model_demos"] for e in r3_eps], dtype=torch.long, device=dev)
        qy = torch.tensor([e["model_query_y"] for e in r3_eps], dtype=torch.long, device=dev)
        out_r3 = model(qx, demos=dm, steps=1)
        unseen_acc = float((out_r3["final_logits"][:, 0].argmax(-1) == qy).float().mean().item())
        demo_fit = 0.0
        if "inferred_mat" in out_r3:
            m = out_r3["inferred_mat"].shape[-1]
            pred_d = out_r3["inferred_mat"].gather(1, dm[..., 0:1].expand(-1, -1, m)).argmax(-1)
            demo_fit = float((pred_d == dm[..., 1]).float().mean().item())
        demo_audit.update({
            "demo_fit_acc": round(demo_fit, 4),
            "unseen_query_acc": round(unseen_acc, 4),
            "memorization_gap": round(demo_fit - unseen_acc, 4),
        })

    sha_after = _param_sha(model)
    return {
        "schema": "elendil-v10-component-audit-v1",
        "all_finite": all_finite,
        "param_count": param_count,
        "weights_restored_exactly": sha_before == sha_after,
        "call_counts": call_counts,
        "ablations": ablations,
        "protector": protector_audit,
        "demo_bank": demo_audit,
    }


def evaluate_v10_gauntlet_stress(
    model: torch.nn.Module,
    job: Mapping[str, Any],
    *,
    device: str | torch.device = "cpu",
    include_sealed: bool = False,
) -> dict[str, Any]:
    """Run all 5 anti-shortcut Gauntlet V10 stress batteries + per-component audit."""
    seed = int(job["seed"])
    tiny = bool(job.get("tiny", False))
    family = str(job.get("family", "UNIFIED"))

    stress: dict[str, Any] = {
        "schema": "elendil-v10-gauntlet-stress-v1",
        "family": family,
        "seed": seed,
        "tiny": tiny,
    }
    if family in ("R2", "UNIFIED"):
        stress["T1_binding_counterfactual"] = stress_t1_binding_counterfactual(model, seed, tiny=tiny, device=device)
        stress["T2_raw_invariance"] = stress_t2_raw_invariance(model, seed, tiny=tiny, device=device)
    if family in ("R3", "UNIFIED"):
        stress["T3_induction_integrity"] = stress_t3_induction_integrity(model, seed, tiny=tiny, device=device)
    if family in ("R4_ABC", "UNIFIED"):
        stress["T4_continual_integrity"] = stress_t4_continual_integrity(model, seed, tiny=tiny, device=device)
    if family in ("CODE", "UNIFIED"):
        stress["T5_code_trace_integrity"] = stress_t5_code_trace_integrity(model, seed, tiny=tiny, device=device)

    if include_sealed:
        s_seed = seed + 77777
        sealed: dict[str, Any] = {"split": "sealed_confirm", "seed": s_seed}
        if family in ("R2", "UNIFIED"):
            sealed["T1_binding_counterfactual"] = stress_t1_binding_counterfactual(model, s_seed, tiny=tiny, device=device, split="sealed_confirm")
            sealed["T2_raw_invariance"] = stress_t2_raw_invariance(model, s_seed, tiny=tiny, device=device, split="sealed_confirm")
        if family in ("R3", "UNIFIED"):
            sealed["T3_induction_integrity"] = stress_t3_induction_integrity(model, s_seed, tiny=tiny, device=device, split="sealed_confirm")
        if family in ("R4_ABC", "UNIFIED"):
            sealed["T4_continual_integrity"] = stress_t4_continual_integrity(model, s_seed, tiny=tiny, device=device)
        if family in ("CODE", "UNIFIED"):
            sealed["T5_code_trace_integrity"] = stress_t5_code_trace_integrity(model, s_seed, tiny=tiny, device=device, split="sealed_confirm")
        stress["sealed_confirm"] = sealed

    comp_audit = audit_v10_components(model, seed, tiny=tiny, device=device)
    return {"stress": stress, "component_audit": comp_audit}


def run_gauntlet_v10_selfcheck() -> dict[str, Any]:
    """Shortcut-calibration gate: prove exact_oracle=1.000 and copy_initial/random FAIL."""
    n = 16
    t1_pairs = [_make_all_written_binding_pair(f"sc-t1-{i}", length=4) for i in range(n)]
    t5_pairs = [_make_branch_flip_code_pair(f"sc-t5-{i}") for i in range(n)]
    rng = random.Random(1801)

    def _eval_policy(name: str, t1_fn: Callable, t5_fn: Callable) -> dict[str, Any]:
        t1_ok = 0
        t1_slots = 0
        t1_total = 0
        for ea, eb in t1_pairs:
            pa, pb = t1_fn(ea), t1_fn(eb)
            t1_slots += sum(int(x == y) for x, y in zip(pa, ea["final"]))
            t1_total += len(ea["final"])
            if pa == ea["final"] and pb == eb["final"]:
                t1_ok += 1
        t5_ok = 0
        for ea, eb in t5_pairs:
            if t5_fn(ea) == ea["final"] and t5_fn(eb) == eb["final"]:
                t5_ok += 1
        t1_acc = t1_slots / max(1, t1_total)
        t1_pair_acc = t1_ok / n
        t5_pair_acc = t5_ok / n
        shortcut_detected = (t1_pair_acc < 0.99) or (t5_pair_acc < 0.99)
        return {
            "policy": name,
            "t1_all_written_acc": round(t1_acc, 4),
            "t1_paired_both_correct": round(t1_pair_acc, 4),
            "t5_branch_paired_both_correct": round(t5_pair_acc, 4),
            "shortcut_detected": shortcut_detected,
        }

    p_oracle = _eval_policy("exact_oracle", lambda e: list(e["final"]), lambda e: list(e["final"]))
    p_copy = _eval_policy("copy_initial", lambda e: list(e["initial"]), lambda e: list(e["initial"]))
    p_rand = _eval_policy(
        "random_uniform",
        lambda e: [rng.randrange(7) for _ in e["initial"]],
        lambda e: [rng.randrange(7) for _ in e["initial"]],
    )

    passed = (
        p_oracle["t1_all_written_acc"] == 1.0
        and p_oracle["t1_paired_both_correct"] == 1.0
        and p_oracle["t5_branch_paired_both_correct"] == 1.0
        and not p_oracle["shortcut_detected"]
        and p_copy["t1_all_written_acc"] <= 0.30
        and p_copy["t1_paired_both_correct"] == 0.0
        and p_copy["t5_branch_paired_both_correct"] == 0.0
        and p_copy["shortcut_detected"]
        and p_rand["shortcut_detected"]
    )
    return {
        "schema": "elendil-v10-gauntlet-stress-selfcheck-v1",
        "passed": passed,
        "policies": [p_oracle, p_copy, p_rand],
    }


def main() -> None:
    p = argparse.ArgumentParser(description="GAUNTLET V10 anti-shortcut stress suite")
    p.add_argument("--selfcheck", action="store_true")
    args = p.parse_args()
    if args.selfcheck:
        res = run_gauntlet_v10_selfcheck()
        print(json.dumps(res, indent=2))
        if not res["passed"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
