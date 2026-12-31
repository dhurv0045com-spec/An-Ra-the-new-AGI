"""Hyperion X17 Deep Mechanistic Interpretability Suite.

Implements 5 rigorous mechanistic probes with strict causal controls and zero fabricated metrics:
  1. Multi-Site Causal Activation Patching (`run_hyperion_causal_patching`):
       - Patches `h_glob`, `step_0`, `step_last`,
       - Tests persistent `init_state` (Delta-State `S_mem`) and `init_hyp` (Multi-Hypothesis
         Belief Bank) swapping across turns,
       - Always compares against `identity_patch`, `wrong_source`, `unrelated_task`,
         `matched_norm_random`, and `shuffled_position` controls; reports `near_zero_denom`
         separately rather than fabricating recovery ratios.
  2. Hypothesis-Slot Specialization & Conflict Probe (`probe_hypothesis_bank`):
       - Measures normalized slot entropy across clean vs conflicting vs shifted-rule inputs,
         dominant slot shift on rule change, JSD across regimes, and cosine separation between
         active hypothesis slots.
  3. Adaptive Depth vs Difficulty Correlation (`probe_depth_difficulty_correlation`):
       - Compares `exp_steps`, `executed_steps`, and `compute_saved_frac` on easy depth-2 vs
         hard depth-8/12 verified noncommutative episodes + exact Pearson/Spearman correlation.
  4. Expert Specialization & Load-Balance Entropy (`probe_expert_specialization`):
       - Measures normalized expert load-balance entropy, token routing sharpness, generalized
         multi-stage JSD, and full pairwise per-stage JSD matrix across `STAGES_8`.
  5. Per-Objective Gradient Conflict Matrix (`compute_hyperion_grad_conflicts`):
       - Pairwise gradient cosine similarities across all 7 objectives:
         `{ce, moe_bal, conf, voi, wm, verif, kl}` plus hidden representation effective rank.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import inspect
import math
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..xavier16_cornerstone.astra_v3.model_v3 import astra_v3_loss
from ..xavier16_cornerstone.astra_v3.utf8_packing import BOS, SEP, EpisodeSpec, encode_utf8_bytes
from .benchmarks_x17 import (
    STAGES_8,
    _model_forward_meta,
    build_depth_gen_suite,
    build_hyperion_stage_episodes,
)

OBJECTIVE_NAMES: tuple[str, ...] = ("ce", "moe_bal", "conf", "voi", "wm", "verif", "kl")


# ---------------------------------------------------------------------------
# Small Mathematical & Extraction Helpers
# ---------------------------------------------------------------------------


def _normalized_entropy(probs: np.ndarray, eps: float = 1e-12) -> float:
    p = np.asarray(probs, dtype=np.float64)
    k = int(p.size)
    if k <= 1:
        return 0.0
    s = float(p.sum())
    if s <= eps:
        return 0.0
    p = np.clip(p / s, eps, 1.0)
    return float(-(p * np.log(p)).sum() / math.log(float(k)))


def _entropy_bits(probs: np.ndarray, eps: float = 1e-12) -> float:
    p = np.asarray(probs, dtype=np.float64)
    s = float(p.sum())
    if s <= eps:
        return 0.0
    p = np.clip(p / s, eps, 1.0)
    return float(-(p * np.log2(p)).sum())


def _jsd_bits(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    pa = np.asarray(p, dtype=np.float64)
    pb = np.asarray(q, dtype=np.float64)
    pa = pa / max(eps, float(pa.sum()))
    pb = pb / max(eps, float(pb.sum()))
    m = 0.5 * (pa + pb)
    return max(0.0, _entropy_bits(m, eps) - 0.5 * (_entropy_bits(pa, eps) + _entropy_bits(pb, eps)))


def _pearson_r(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, bool]:
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if x.size < 2 or y.size < 2:
        return 0.0, True
    sx = float(x.std())
    sy = float(y.std())
    if sx < 1e-12 or sy < 1e-12:
        return 0.0, True
    return float(np.corrcoef(x, y)[0, 1]), False


def _average_ranks(vals: np.ndarray) -> np.ndarray:
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    n = vals.size
    i = 0
    while i < n:
        j = i
        while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_r
        i = j + 1
    return ranks


def _spearman_rho(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, bool]:
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if x.size < 2 or y.size < 2:
        return 0.0, True
    if float(x.std()) < 1e-12 or float(y.std()) < 1e-12:
        return 0.0, True
    return _pearson_r(_average_ranks(x), _average_ranks(y))


def _encode_prompt(prompt: str, dev: torch.device) -> torch.Tensor:
    return torch.tensor([[BOS] + encode_utf8_bytes(prompt) + [SEP]], dtype=torch.long, device=dev)


def _supports_kwarg(fn: Callable[..., Any], name: str) -> bool:
    params = inspect.signature(fn).parameters
    return name in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _detach_tree(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach()
    if isinstance(obj, tuple):
        return tuple(_detach_tree(x) for x in obj)
    if isinstance(obj, list):
        return [_detach_tree(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _detach_tree(v) for k, v in obj.items()}
    return obj


def _has_tensor_in_tree(obj: Any) -> bool:
    if isinstance(obj, torch.Tensor):
        return True
    if isinstance(obj, (tuple, list)):
        return any(_has_tensor_in_tree(x) for x in obj)
    if isinstance(obj, dict):
        return any(_has_tensor_in_tree(v) for v in obj.values())
    return False


def _tree_shapes(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return list(obj.shape)
    if isinstance(obj, tuple):
        return [_tree_shapes(x) for x in obj]
    if isinstance(obj, list):
        return [_tree_shapes(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _tree_shapes(v) for k, v in obj.items()}
    return type(obj).__name__


def _extract_state_tensor(meta: Mapping[str, Any], candidates: Sequence[str]) -> Any:
    for k in candidates:
        v = meta.get(k)
        if v is not None and _has_tensor_in_tree(v):
            return _detach_tree(v)
    return None


def _matched_norm_random_like(ref: Any, seed: int) -> Any:
    if isinstance(ref, torch.Tensor):
        g = torch.Generator(device="cpu").manual_seed(seed)
        rnd = torch.randn(ref.shape, generator=g, dtype=torch.float32).to(ref.device)
        ref_norm = ref.float().norm().clamp_min(1e-6)
        rnd_norm = rnd.norm().clamp_min(1e-6)
        return (rnd * (ref_norm / rnd_norm)).to(dtype=ref.dtype)
    if isinstance(ref, tuple):
        return tuple(_matched_norm_random_like(x, seed + 17 * (i + 1)) for i, x in enumerate(ref))
    if isinstance(ref, list):
        return [_matched_norm_random_like(x, seed + 17 * (i + 1)) for i, x in enumerate(ref)]
    if isinstance(ref, dict):
        return {k: _matched_norm_random_like(v, seed + 19 * (i + 1)) for i, (k, v) in enumerate(ref.items())}
    return ref


def _extract_site_vec(meta: Mapping[str, Any], site: str, pos: int) -> torch.Tensor | None:
    """Extract `[B, D]` activation at `site` (`h_glob`, `step_0`, `step_last`) and token `pos`."""
    direct = meta.get(site)
    if isinstance(direct, torch.Tensor) and direct.ndim in (2, 3):
        return direct[:, pos, :] if direct.ndim == 3 else direct
    site_states = meta.get("site_states")
    if isinstance(site_states, Mapping) and site in site_states and isinstance(site_states[site], torch.Tensor):
        t = site_states[site]
        return t[:, pos, :] if t.ndim == 3 else t

    hs = meta.get("hidden_states")
    if not isinstance(hs, (list, tuple)) or len(hs) < 4:
        return None
    # Tail-anchored indexing works regardless of how many blocks precede `h_glob`:
    # [..., h_glob, step_0, ..., step_{exec_k - 1}, nf]
    exec_k = max(1, int(meta.get("executed_steps", max(1, len(hs) - 4))))
    if site == "step_last":
        idx = len(hs) - 2
    elif site == "step_0":
        idx = max(0, len(hs) - 1 - exec_k)
    elif site == "h_glob":
        idx = max(0, len(hs) - 2 - exec_k)
    else:
        return None
    t = hs[idx]
    p = pos if (-t.size(1) <= pos < t.size(1)) else (t.size(1) - 1)
    return t[:, p, :]


# ---------------------------------------------------------------------------
# 1. Multi-Site Causal Activation Patching + Persistent State Swapping
# ---------------------------------------------------------------------------


def run_hyperion_causal_patching(
    model: nn.Module,
    device: torch.device | str,
    *,
    sites: Sequence[str] = ("h_glob", "step_0", "step_last"),
    seed: int = 17911,
) -> dict[str, Any]:
    """Multi-site causal activation patching across `h_glob`, `step_0`, `step_last`, PLUS
    persistent `init_state` (Delta-State `S_mem`) and `init_hyp` (Multi-Hypothesis Belief Bank)
    swapping — always evaluated against `matched_norm_random` and `wrong_source` controls."""
    dev = torch.device(device)
    model.eval()
    if not hasattr(model, "forward_with_meta"):
        raise TypeError("Model must implement `forward_with_meta` for causal patching")

    # Equal-length source/target/wrong_source prompts for exact positional alignment
    src_p = "set r0=5; set r1=2; get r0 (mod 11)"
    tgt_p = "set r0=1; set r1=2; get r0 (mod 11)"
    wrong_p = "set r0=8; set r1=2; get r0 (mod 11)"
    unr_p = "f(t)=(2*t+1) mod 13; g(t)=(3*t+5) mod 13; x0=4; apply_seq f>g; get x"
    b_src = encode_utf8_bytes("5")[0]
    b_tgt = encode_utf8_bytes("1")[0]

    ts = _encode_prompt(src_p, dev)
    tt = _encode_prompt(tgt_p, dev)
    tw = _encode_prompt(wrong_p, dev)
    tu = _encode_prompt(unr_p, dev)
    assert ts.size(1) == tt.size(1) == tw.size(1), "Matched prompts must have identical byte length"
    pos = tt.size(1) - 1

    def _margin(lg: torch.Tensor) -> float:
        return float((lg[0, -1, b_src].float() - lg[0, -1, b_tgt].float()).item())

    with torch.inference_mode():
        ms = model.forward_with_meta(ts, doc_ids=torch.zeros_like(ts))
        mt = model.forward_with_meta(tt, doc_ids=torch.zeros_like(tt))
        mw = model.forward_with_meta(tw, doc_ids=torch.zeros_like(tw))
        mu = model.forward_with_meta(tu, doc_ids=torch.zeros_like(tu))

        m_src = _margin(ms["logits"])
        m_tgt = _margin(mt["logits"])
        denom = m_src - m_tgt
        near_zero = abs(denom) < 1e-4
        exec_k = int(mt.get("executed_steps", max(1, len(mt.get("hidden_states", [])) - 4)))
        supports_patch = _supports_kwarg(model.forward_with_meta, "patch_site")

        # A. Activation patching across h_glob, step_0, step_last
        site_results: dict[str, Any] = {}
        for s_idx, site in enumerate(sites):
            v_real = _extract_site_vec(ms, site, pos)
            v_id = _extract_site_vec(mt, site, pos)
            v_wrong = _extract_site_vec(mw, site, pos)
            v_unr = _extract_site_vec(mu, site, -1)
            v_shuf = _extract_site_vec(ms, site, 1)
            if v_real is None or v_id is None or v_wrong is None or not supports_patch:
                site_results[site] = {"supported": False, "reason": f"Site {site!r} or patch_site not available"}
                continue
            v_rnd = _matched_norm_random_like(v_real, seed=seed + s_idx * 31)

            # Resolve exact layer name for `step_last`: try `step_{K-1}` then fallback to `"step_last"`
            cand_layers = [f"step_{max(0, exec_k - 1)}", "step_last"] if site == "step_last" else [site]
            resolved_layer = cand_layers[0]
            for cl in cand_layers:
                mp_probe = model.forward_with_meta(
                    tt, doc_ids=torch.zeros_like(tt), patch_site={"layer": cl, "pos": pos, "vec": v_real}
                )
                diff = float((mp_probe["logits"].float() - mt["logits"].float()).abs().max().item())
                if diff > 1e-7:
                    resolved_layer = cl
                    break

            ctrls: dict[str, Any] = {}
            for cname, vec in (
                ("real_patch", v_real),
                ("identity_patch", v_id),
                ("wrong_source", v_wrong),
                ("unrelated_task", v_unr if v_unr is not None else v_wrong),
                ("matched_norm_random", v_rnd),
                ("shuffled_position", v_shuf if v_shuf is not None else v_wrong),
            ):
                mp = model.forward_with_meta(
                    tt, doc_ids=torch.zeros_like(tt), patch_site={"layer": resolved_layer, "pos": pos, "vec": vec}
                )
                m_p = _margin(mp["logits"])
                rec = None if near_zero else round((m_p - m_tgt) / denom, 5)
                l1_shift = float((mp["logits"][0, -1].float() - mt["logits"][0, -1].float()).abs().mean().item())
                ctrls[cname] = {
                    "margin_after": round(m_p, 5),
                    "margin_recovery": rec,
                    "logit_l1_shift": round(l1_shift, 6),
                    "pred_byte": int(mp["logits"][0, -1].argmax().item()),
                }

            site_results[site] = {
                "supported": True,
                "resolved_layer": resolved_layer,
                "pos": pos,
                "hook_active": ctrls["real_patch"]["logit_l1_shift"] > 1e-7,
                "controls": ctrls,
            }

        # B. Persistent State Swapping (`init_state` Delta-State S_mem & `init_hyp` Belief Bank)
        # Condition bare query `"get r0 (mod 11)"` on states written by src/tgt/wrong context turns!
        ctx_src = _encode_prompt("set r0=5; set r1=2", dev)
        ctx_tgt = _encode_prompt("set r0=1; set r1=2", dev)
        ctx_wrong = _encode_prompt("set r0=8; set r1=2", dev)
        q_only = _encode_prompt("get r0 (mod 11)", dev)

        mc_src = model.forward_with_meta(ctx_src, doc_ids=torch.zeros_like(ctx_src))
        mc_tgt = model.forward_with_meta(ctx_tgt, doc_ids=torch.zeros_like(ctx_tgt))
        mc_wrong = model.forward_with_meta(ctx_wrong, doc_ids=torch.zeros_like(ctx_wrong))

        def _run_persistent_swap(
            kw_name: str,
            meta_keys: Sequence[str],
            swap_seed: int,
        ) -> dict[str, Any]:
            if not _supports_kwarg(model.forward_with_meta, kw_name):
                return {"supported": False, "reason": f"forward_with_meta does not accept {kw_name!r}"}
            s_src = _extract_state_tensor(mc_src, meta_keys)
            s_tgt = _extract_state_tensor(mc_tgt, meta_keys)
            s_wrong = _extract_state_tensor(mc_wrong, meta_keys)
            if s_src is None or s_tgt is None or s_wrong is None:
                return {"supported": False, "reason": f"No tensor found under keys {list(meta_keys)}"}
            s_rnd = _matched_norm_random_like(s_src, seed=swap_seed)

            base_q = model.forward_with_meta(q_only, doc_ids=torch.zeros_like(q_only))
            tgt_q = model.forward_with_meta(q_only, doc_ids=torch.zeros_like(q_only), **{kw_name: s_tgt})
            m_q_tgt = _margin(tgt_q["logits"])
            m_q_zero = _margin(base_q["logits"])

            swap_ctrls: dict[str, Any] = {}
            for cname, ten in (
                ("real_src_swap", s_src),
                ("identity_tgt_swap", s_tgt),
                ("wrong_source", s_wrong),
                ("matched_norm_random", s_rnd),
                ("no_state_zero", None),
            ):
                if ten is None:
                    mq = base_q
                else:
                    mq = model.forward_with_meta(q_only, doc_ids=torch.zeros_like(q_only), **{kw_name: ten})
                m_val = _margin(mq["logits"])
                l1_vs_tgt = float((mq["logits"][0, -1].float() - tgt_q["logits"][0, -1].float()).abs().mean().item())
                rec = None if near_zero else round((m_val - m_q_tgt) / denom, 5)
                swap_ctrls[cname] = {
                    "margin_after": round(m_val, 5),
                    "margin_delta_vs_tgt": round(m_val - m_q_tgt, 5),
                    "margin_recovery_vs_full_prompt": rec,
                    "logit_l1_shift_vs_tgt": round(l1_vs_tgt, 6),
                    "pred_byte": int(mq["logits"][0, -1].argmax().item()),
                }

            return {
                "supported": True,
                "tensor_shape": _tree_shapes(s_src),
                "no_state_margin": round(m_q_zero, 5),
                "tgt_state_margin": round(m_q_tgt, 5),
                "causal_effect_nonzero": swap_ctrls["real_src_swap"]["logit_l1_shift_vs_tgt"] > 1e-7,
                "controls": swap_ctrls,
            }

        init_state_res = _run_persistent_swap(
            "init_state", ("final_state", "s_mem", "final_s_mem", "state"), seed + 501
        )
        init_hyp_res = _run_persistent_swap(
            "init_hyp", ("final_hyp", "hyp_bank", "final_hyp_bank", "hyp_state"), seed + 701
        )

    return {
        "schema": "hyperion-x17-multi-site-causal-patching",
        "src_margin": round(m_src, 5),
        "tgt_margin": round(m_tgt, 5),
        "denom": round(denom, 5),
        "near_zero_denom": near_zero,
        "activation_sites": site_results,
        "state_swaps": {
            "init_state": init_state_res,
            "init_hyp": init_hyp_res,
        },
    }


# ---------------------------------------------------------------------------
# 2. Hypothesis-Slot Specialization & Conflict Probe
# ---------------------------------------------------------------------------


def _extract_hyp_weights_and_slots(meta: Mapping[str, Any]) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Extract 1D probability vector `w [M]` and optional 2D slot states `H [M, D_h]` at final token."""
    slots_arr: np.ndarray | None = None
    weights_arr: np.ndarray | None = None

    def _to_slots_2d(val: Any) -> np.ndarray | None:
        if not isinstance(val, torch.Tensor):
            return None
        t = val.detach().float().cpu()
        if t.ndim == 4:  # [B, T, M, D]
            t = t[0, -1]
        elif t.ndim == 3:  # [B, M, D]
            t = t[0]
        return t.numpy() if (t.ndim == 2 and t.size(0) >= 2) else None

    def _to_weights_1d(val: Any, is_logits: bool = False) -> np.ndarray | None:
        if not isinstance(val, torch.Tensor):
            return None
        t = val.detach().float().cpu()
        if t.ndim == 3:  # [B, T, M]
            t = t[0, -1]
        elif t.ndim == 2:  # [B, M]
            t = t[0]
        if t.ndim == 1 and t.size(0) >= 2:
            if is_logits or float(t.min()) < -1e-6 or abs(float(t.sum()) - 1.0) > 1e-2:
                t = F.softmax(t, dim=-1)
            return t.numpy()
        return None

    for k in ("final_hyp", "hyp_bank", "hyp_slots", "final_hyp_bank", "hyp_state", "hyp_vectors"):
        val = meta.get(k)
        if isinstance(val, (tuple, list)) and len(val) >= 2:
            slots_arr = slots_arr if slots_arr is not None else _to_slots_2d(val[0])
            weights_arr = weights_arr if weights_arr is not None else _to_weights_1d(val[1])
            if slots_arr is not None:
                break
        elif isinstance(val, Mapping):
            slots_arr = slots_arr if slots_arr is not None else _to_slots_2d(val.get("slots", val.get("states", val.get("bank"))))
            weights_arr = weights_arr if weights_arr is not None else _to_weights_1d(val.get("weights", val.get("probs", val.get("logits"))))
            if slots_arr is not None:
                break
        else:
            s2 = _to_slots_2d(val)
            if s2 is not None:
                slots_arr = s2
                break

    if weights_arr is None:
        for k in ("hyp_weights", "hyp_probs", "belief_slot_weights", "slot_weights", "hyp_attn", "hyp_logits"):
            w1 = _to_weights_1d(meta.get(k), is_logits=(k == "hyp_logits"))
            if w1 is not None:
                weights_arr = w1
                break

    # Fallback: derive slot activity distribution from softmax of slot state L2 norms
    if weights_arr is None and slots_arr is not None:
        norms = np.linalg.norm(slots_arr, axis=-1)
        ex = np.exp(norms - float(norms.max()))
        weights_arr = ex / max(1e-12, float(ex.sum()))

    return weights_arr, slots_arr


def probe_hypothesis_bank(
    model: nn.Module,
    device: torch.device | str,
    *,
    seed: int = 17920,
) -> dict[str, Any]:
    """Measure Multi-Hypothesis Belief Bank slot specialization across clean, conflicting,
    and shifted-rule inputs: normalized slot entropy, dominant slot shift on rule change,
    regime JSD, and pairwise/top-2 active slot cosine separation."""
    dev = torch.device(device)
    model.eval()
    if not hasattr(model, "forward_with_meta"):
        return {"schema": "hyperion-x17-hypothesis-bank-probe", "supported": False, "reason": "No forward_with_meta"}

    # Tag-free controlled probe sets across 3 epistemic regimes
    clean_prompts = [
        f"set r0={i}; set r1={(i + 3) % 11}; get r0 (mod 11)" for i in range(1, 7)
    ] + [
        f"map(mod 11): 1->{(2 + i) % 11}; 2->{(4 + i) % 11}; 3->{(6 + i) % 11}; 4->?" for i in range(2)
    ]
    conflict_prompts = [
        f"log(mod 13): t1 m0:k0={i}; t2 m1:k0={(i + 2) % 13}; t2 m2:k0={(i + 5) % 13}; get k0"
        for i in range(1, 5)
    ] + [
        f"map(mod 13): {i}->{(2 * i + 1) % 13}; {i}->{(2 * i + 6) % 13}; {(i + 1) % 13}->?"
        for i in range(1, 5)
    ]
    shift_pairs = [
        (
            f"mod 11; 1->{(2 * 1 + c) % 11}; 2->{(2 * 2 + c) % 11}; 3->{(2 * 3 + c) % 11}; 4->?",
            f"mod 11; 1->{(2 * 1 + c) % 11}; 2->{(2 * 2 + c) % 11}; 3->{(7 * 3 + (c + 4) % 11) % 11}; "
            f"4->{(7 * 4 + (c + 4) % 11) % 11}; 5->?",
        )
        for c in range(1, 9)
    ]
    shifted_prompts = [after for _, after in shift_pairs]

    # Quick capability probe
    with torch.inference_mode():
        x0 = _encode_prompt(clean_prompts[0], dev)
        m0 = model.forward_with_meta(x0, doc_ids=torch.zeros_like(x0))
        w0, h0 = _extract_hyp_weights_and_slots(m0)
        if w0 is None:
            return {
                "schema": "hyperion-x17-hypothesis-bank-probe",
                "supported": False,
                "reason": "No multi-hypothesis slot tensor (`hyp_weights` / `final_hyp`) in forward_with_meta output",
                "available_meta_keys": sorted(m0.keys()),
            }

        M = int(w0.size)

        def _eval_group(prompts: Sequence[str]) -> dict[str, Any]:
            ws: list[np.ndarray] = []
            ents: list[float] = []
            pair_abs_cos: list[float] = []
            top2_sep: list[float] = []
            for p in prompts:
                x = _encode_prompt(p, dev)
                meta = model.forward_with_meta(x, doc_ids=torch.zeros_like(x))
                w, h = _extract_hyp_weights_and_slots(meta)
                if w is None:
                    continue
                ws.append(w)
                ents.append(_normalized_entropy(w))
                if h is not None and h.shape[0] >= 2:
                    norms = np.linalg.norm(h, axis=-1, keepdims=True)
                    hn = h / np.maximum(norms, 1e-8)
                    cmat = hn @ hn.T
                    off = [abs(float(cmat[a, b])) for a in range(h.shape[0]) for b in range(a + 1, h.shape[0])]
                    if off:
                        pair_abs_cos.append(sum(off) / len(off))
                    top2 = np.argsort(w)[-2:]
                    top2_sep.append(float(1.0 - cmat[top2[0], top2[1]]))
            mean_w = np.mean(np.stack(ws, axis=0), axis=0)
            return {
                "n_cases": len(ws),
                "mean_slot_weights": [round(float(v), 5) for v in mean_w],
                "mean_norm_entropy": round(float(np.mean(ents)), 5),
                "mean_pairwise_abs_cos": round(float(np.mean(pair_abs_cos)), 5) if pair_abs_cos else None,
                "mean_top2_cosine_separation": round(float(np.mean(top2_sep)), 5) if top2_sep else None,
                "_mean_w_vec": mean_w,
            }

        g_clean = _eval_group(clean_prompts)
        g_conf = _eval_group(conflict_prompts)
        g_shift = _eval_group(shifted_prompts)

        # Matched before-vs-after rule-change dominant slot shift
        dom_shifts = 0
        tv_shifts: list[float] = []
        for before_p, after_p in shift_pairs:
            xb = _encode_prompt(before_p, dev)
            xa = _encode_prompt(after_p, dev)
            wb, _ = _extract_hyp_weights_and_slots(model.forward_with_meta(xb, doc_ids=torch.zeros_like(xb)))
            wa, _ = _extract_hyp_weights_and_slots(model.forward_with_meta(xa, doc_ids=torch.zeros_like(xa)))
            if wb is None or wa is None:
                continue
            dom_shifts += int(int(np.argmax(wb)) != int(np.argmax(wa)))
            tv_shifts.append(float(0.5 * np.abs(wa - wb).sum()))

        mean_all = (g_clean["_mean_w_vec"] + g_conf["_mean_w_vec"] + g_shift["_mean_w_vec"]) / 3.0
        eff_slots = float(math.exp(-float((np.clip(mean_all, 1e-12, 1.0) * np.log(np.clip(mean_all, 1e-12, 1.0))).sum())))
        jsd_clean_conf = _jsd_bits(g_clean["_mean_w_vec"], g_conf["_mean_w_vec"])
        jsd_clean_shift = _jsd_bits(g_clean["_mean_w_vec"], g_shift["_mean_w_vec"])

    for g in (g_clean, g_conf, g_shift):
        g.pop("_mean_w_vec", None)

    return {
        "schema": "hyperion-x17-hypothesis-bank-probe",
        "supported": True,
        "n_slots": M,
        "slot_dim": int(h0.shape[-1]) if h0 is not None else None,
        "effective_active_slots": round(eff_slots, 4),
        "regimes": {
            "clean": g_clean,
            "conflicting": g_conf,
            "shifted_rule": g_shift,
        },
        "conflict_minus_clean_entropy": round(
            g_conf["mean_norm_entropy"] - g_clean["mean_norm_entropy"], 5
        ),
        "dominant_slot_shift_rate_on_rule_change": round(dom_shifts / max(1, len(shift_pairs)), 4),
        "mean_tv_weight_shift_on_rule_change": round(float(np.mean(tv_shifts)) if tv_shifts else 0.0, 5),
        "jsd_bits_clean_vs_conflicting": round(jsd_clean_conf, 5),
        "jsd_bits_clean_vs_shifted": round(jsd_clean_shift, 5),
    }


# ---------------------------------------------------------------------------
# 3. Adaptive Depth vs Difficulty Correlation
# ---------------------------------------------------------------------------


def probe_depth_difficulty_correlation(
    model: nn.Module,
    device: torch.device | str,
    *,
    depth_episodes: Mapping[int, Sequence[EpisodeSpec]] | None = None,
    n_per_depth: int = 12,
    depths: tuple[int, ...] = (2, 4, 8, 12),
    seed: int = 17930,
) -> dict[str, Any]:
    """Compare `exp_steps` and `compute_saved_frac` on easy depth-2 vs hard depth-8/12
    noncommutative episodes + exact Pearson & Spearman depth-vs-compute correlations."""
    dev = torch.device(device)
    model.eval()
    if depth_episodes is None:
        suite = build_depth_gen_suite(
            n_train_per_depth=4,
            n_eval_per_depth=n_per_depth,
            train_depths=(2, 4),
            eval_depths=depths,
            n_rows=8,
            seed=seed,
        )
        depth_episodes = suite["eval_by_depth"]

    max_k = int(
        getattr(
            model,
            "max_thought_steps",
            getattr(getattr(model, "cfg", None), "max_thought_steps", 4),
        )
    )

    per_depth: dict[str, dict[str, Any]] = {}
    all_depths: list[float] = []
    all_q_steps: list[float] = []
    all_seq_steps: list[float] = []
    all_saved: list[float] = []
    all_exp_saved: list[float] = []

    easy_steps: list[float] = []
    hard_steps: list[float] = []
    easy_saved: list[float] = []
    hard_saved: list[float] = []

    with torch.inference_mode():
        for d in sorted(depth_episodes.keys()):
            eps = list(depth_episodes[d])[:n_per_depth]
            q_steps_d: list[float] = []
            seq_steps_d: list[float] = []
            exec_steps_d: list[float] = []
            saved_d: list[float] = []
            exp_saved_d: list[float] = []

            for ep in eps:
                x = _encode_prompt(ep.prompt, dev)
                meta, _ = _model_forward_meta(model, x, doc_ids=torch.zeros_like(x))
                es = meta.get("exp_steps")
                exec_k = float(meta.get("executed_steps", max_k))
                if isinstance(es, torch.Tensor):
                    es_f = es.detach().float()
                    q_s = float(es_f[0, -1].item()) if es_f.ndim >= 2 else float(es_f.mean().item())
                    seq_s = float(es_f.mean().item())
                else:
                    q_s = exec_k
                    seq_s = exec_k

                if "compute_saved_frac" in meta:
                    cs = meta["compute_saved_frac"]
                    saved = float(cs.detach().float().mean().item()) if isinstance(cs, torch.Tensor) else float(cs)
                else:
                    saved = max(0.0, 1.0 - exec_k / max(1.0, float(max_k)))
                exp_saved = max(0.0, 1.0 - q_s / max(1.0, float(max_k)))

                q_steps_d.append(q_s)
                seq_steps_d.append(seq_s)
                exec_steps_d.append(exec_k)
                saved_d.append(saved)
                exp_saved_d.append(exp_saved)

                all_depths.append(float(d))
                all_q_steps.append(q_s)
                all_seq_steps.append(seq_s)
                all_saved.append(saved)
                all_exp_saved.append(exp_saved)
                if d <= 2:
                    easy_steps.append(q_s)
                    easy_saved.append(saved)
                elif d >= 8:
                    hard_steps.append(q_s)
                    hard_saved.append(saved)

            per_depth[str(d)] = {
                "depth": int(d),
                "n_cases": len(eps),
                "mean_query_exp_steps": round(float(np.mean(q_steps_d)), 5),
                "std_query_exp_steps": round(float(np.std(q_steps_d)), 5),
                "mean_seq_exp_steps": round(float(np.mean(seq_steps_d)), 5),
                "mean_executed_steps": round(float(np.mean(exec_steps_d)), 5),
                "mean_compute_saved_frac": round(float(np.mean(saved_d)), 5),
                "mean_expected_compute_saved_frac": round(float(np.mean(exp_saved_d)), 5),
            }

    r_q, const_q = _pearson_r(all_depths, all_q_steps)
    rho_q, _ = _spearman_rho(all_depths, all_q_steps)
    r_seq, _ = _pearson_r(all_depths, all_seq_steps)
    easy_mean = float(np.mean(easy_steps)) if easy_steps else 0.0
    hard_mean = float(np.mean(hard_steps)) if hard_steps else 0.0
    easy_sav_m = float(np.mean(easy_saved)) if easy_saved else 0.0
    hard_sav_m = float(np.mean(hard_saved)) if hard_saved else 0.0

    return {
        "schema": "hyperion-x17-depth-difficulty-probe",
        "max_thought_steps": max_k,
        "per_depth": per_depth,
        "easy_d2_mean_exp_steps": round(easy_mean, 5),
        "hard_d8_d12_mean_exp_steps": round(hard_mean, 5),
        "hard_minus_easy_exp_steps": round(hard_mean - easy_mean, 5),
        "easy_d2_compute_saved_frac": round(easy_sav_m, 5),
        "hard_d8_d12_compute_saved_frac": round(hard_sav_m, 5),
        "easy_minus_hard_saved_frac": round(easy_sav_m - hard_sav_m, 5),
        "pearson_r_depth_vs_query_exp_steps": round(r_q, 5),
        "spearman_rho_depth_vs_query_exp_steps": round(rho_q, 5),
        "pearson_r_depth_vs_seq_exp_steps": round(r_seq, 5),
        "constant_exp_steps": const_q,
    }


# ---------------------------------------------------------------------------
# 4. Expert Specialization & Load-Balance Entropy
# ---------------------------------------------------------------------------


def probe_expert_specialization(
    model: nn.Module,
    device: torch.device | str,
    *,
    stage_episodes: Mapping[str, Sequence[EpisodeSpec]] | None = None,
    n_per_stage: int = 8,
    seed: int = 17940,
) -> dict[str, Any]:
    """Measure normalized expert load-balance entropy, token routing entropy, and per-task
    expert Jensen-Shannon divergence across all 8 curriculum stages."""
    dev = torch.device(device)
    model.eval()
    if stage_episodes is None:
        stage_episodes = {
            st: build_hyperion_stage_episodes(st, n_episodes=n_per_stage, seed=seed + idx * 97, split="probe")
            for idx, st in enumerate(STAGES_8)
        }

    stage_names = list(stage_episodes.keys())
    stage_vecs: dict[str, np.ndarray] = {}
    per_stage: dict[str, dict[str, Any]] = {}
    all_tok_ents: list[float] = []
    n_experts: int | None = None

    with torch.inference_mode():
        for st in stage_names:
            eps = list(stage_episodes[st])[:n_per_stage]
            st_probs: list[np.ndarray] = []
            st_tok_ents: list[float] = []
            for ep in eps:
                x = _encode_prompt(ep.prompt, dev)
                meta, _ = _model_forward_meta(model, x, doc_ids=torch.zeros_like(x))
                routes = meta.get("routes")
                if not isinstance(routes, torch.Tensor):
                    return {
                        "schema": "hyperion-x17-expert-specialization",
                        "supported": False,
                        "reason": "Model forward_with_meta does not expose `routes`",
                    }
                r = routes.detach().float().cpu().numpy()  # [K, B, T, E] or [B, T, E] or [B, E]
                E = int(r.shape[-1])
                n_experts = E
                flat = r.reshape(-1, E)
                flat = np.clip(flat, 1e-12, 1.0)
                flat = flat / flat.sum(axis=-1, keepdims=True)
                st_probs.append(flat.mean(axis=0))
                if E > 1:
                    tok_h = -(flat * np.log(flat)).sum(axis=-1) / math.log(float(E))
                    st_tok_ents.append(float(tok_h.mean()))
                else:
                    st_tok_ents.append(0.0)

            p_s = np.mean(np.stack(st_probs, axis=0), axis=0)
            p_s = p_s / max(1e-12, float(p_s.sum()))
            stage_vecs[st] = p_s
            mean_tok_h = float(np.mean(st_tok_ents))
            all_tok_ents.append(mean_tok_h)
            per_stage[st] = {
                "n_cases": len(eps),
                "load_balance_norm_entropy": round(_normalized_entropy(p_s), 5),
                "token_routing_norm_entropy": round(mean_tok_h, 5),
                "dominant_expert": int(np.argmax(p_s)),
                "max_expert_share": round(float(p_s.max()), 5),
                "mean_route_probs": [round(float(v), 5) for v in p_s],
            }

    assert n_experts is not None
    p_global = np.mean(np.stack([stage_vecs[s] for s in stage_names], axis=0), axis=0)
    p_global = p_global / max(1e-12, float(p_global.sum()))
    global_bal_h = _normalized_entropy(p_global)

    # Generalized multi-stage JSD = H(mean_s p_s) - mean_s H(p_s) (in bits and normalized)
    gen_jsd_bits = max(
        0.0,
        _entropy_bits(p_global) - float(np.mean([_entropy_bits(stage_vecs[s]) for s in stage_names])),
    )
    gen_jsd_norm = gen_jsd_bits / math.log2(float(max(2, n_experts)))

    pairwise_jsd: dict[str, dict[str, float]] = {}
    off_vals: list[tuple[float, str, str]] = []
    for a in stage_names:
        pairwise_jsd[a] = {}
        for b in stage_names:
            d_ab = 0.0 if a == b else _jsd_bits(stage_vecs[a], stage_vecs[b])
            pairwise_jsd[a][b] = round(d_ab, 6)
            if a < b:
                off_vals.append((d_ab, a, b))

    mean_pair_jsd = float(np.mean([v for v, _, _ in off_vals])) if off_vals else 0.0
    max_pair = max(off_vals, key=lambda t: t[0]) if off_vals else (0.0, "", "")

    return {
        "schema": "hyperion-x17-expert-specialization",
        "supported": True,
        "n_experts": n_experts,
        "n_stages": len(stage_names),
        "global_load_balance_norm_entropy": round(global_bal_h, 5),
        "mean_token_routing_norm_entropy": round(float(np.mean(all_tok_ents)), 5),
        "generalized_stage_jsd_bits": round(gen_jsd_bits, 6),
        "generalized_stage_jsd_norm": round(gen_jsd_norm, 6),
        "mean_pairwise_stage_jsd_bits": round(mean_pair_jsd, 6),
        "max_pairwise_stage_jsd_bits": round(max_pair[0], 6),
        "most_divergent_stage_pair": [max_pair[1], max_pair[2]],
        "per_stage": per_stage,
        "pairwise_stage_jsd_bits": pairwise_jsd,
    }


# ---------------------------------------------------------------------------
# 5. Per-Objective Gradient Conflict Matrix (all 7 objectives)
# ---------------------------------------------------------------------------


def _resolve_loss_fn(model: nn.Module, loss_fn: Callable[..., Any] | None) -> Callable[..., Any]:
    if loss_fn is not None:
        return loss_fn
    if type(model).__name__.lower().startswith("hyperion"):
        try:
            from . import model_x17  # type: ignore[attr-defined]
            if hasattr(model_x17, "hyperion_x17_loss"):
                return model_x17.hyperion_x17_loss
        except Exception:
            pass
    return astra_v3_loss


def compute_hyperion_grad_conflicts(
    model: nn.Module,
    inp: torch.Tensor,
    tgt: torch.Tensor,
    wt: torch.Tensor,
    am: torch.Tensor,
    doc_ids: torch.Tensor | None = None,
    *,
    loss_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Compute full 7x7 pairwise gradient cosine conflict matrix across
    `{ce, moe_bal, conf, voi, wm, verif, kl}` plus representation effective rank."""
    was_training = model.training
    model.train()
    model.zero_grad(set_to_none=True)

    meta, _ = _model_forward_meta(model, inp, doc_ids=doc_ids)
    fn = _resolve_loss_fn(model, loss_fn)
    fn_params = inspect.signature(fn).parameters
    l_kwargs: dict[str, Any] = {}
    if "answer_mask" in fn_params:
        l_kwargs["answer_mask"] = am
    if "use_world_model" in fn_params:
        l_kwargs["use_world_model"] = bool(getattr(getattr(model, "cfg", None), "use_world_model", True))

    _, raw_comps = fn(meta, tgt, wt, **l_kwargs)

    # Normalize potential alias keys into the canonical 7 objectives
    aliases = {
        "ce": ("ce", "lm", "loss_ce"),
        "moe_bal": ("moe_bal", "bal", "load_bal", "aux_bal"),
        "conf": ("conf", "confidence", "cal"),
        "voi": ("voi", "act_voi"),
        "wm": ("wm", "world_model", "obs"),
        "verif": ("verif", "verifier"),
        "kl": ("kl", "halt_kl", "ponder_kl"),
    }
    comps: dict[str, torch.Tensor] = {}
    zero_t = meta["logits"].new_tensor(0.0)
    for canon, cand_keys in aliases.items():
        found = None
        for ck in cand_keys:
            if ck in raw_comps:
                found = raw_comps[ck]
                break
        comps[canon] = found if isinstance(found, torch.Tensor) else zero_t

    params = [p for p in model.parameters() if p.requires_grad]
    total_numel = sum(p.numel() for p in params)
    vecs: dict[str, torch.Tensor] = {}
    norms: dict[str, float] = {}

    for k in OBJECTIVE_NAMES:
        ck_tensor = comps[k]
        if ck_tensor.requires_grad:
            grads = torch.autograd.grad(ck_tensor, params, retain_graph=True, allow_unused=True)
            flat = torch.cat(
                [
                    g.detach().float().reshape(-1)
                    if g is not None
                    else torch.zeros(p.numel(), device=inp.device, dtype=torch.float32)
                    for g, p in zip(grads, params)
                ]
            )
        else:
            flat = torch.zeros(total_numel, device=inp.device, dtype=torch.float32)
        vecs[k] = flat
        norms[k] = float(flat.norm().item())

    cos_mat: dict[str, dict[str, float]] = {}
    active = [k for k in OBJECTIVE_NAMES if norms[k] > 1e-12]
    off_active: list[tuple[float, str, str]] = []

    for a in OBJECTIVE_NAMES:
        cos_mat[a] = {}
        na = norms[a]
        for b in OBJECTIVE_NAMES:
            nb = norms[b]
            if na < 1e-12 or nb < 1e-12:
                c = 0.0
            else:
                c = float(torch.dot(vecs[a], vecs[b]).item() / (na * nb))
            cos_mat[a][b] = round(c, 5)
            if a < b and a in active and b in active:
                off_active.append((c, a, b))

    conflict_frac = sum(1 for c, _, _ in off_active if c < 0.0) / max(1, len(off_active))
    worst = min(off_active, key=lambda t: t[0]) if off_active else (0.0, "", "")

    hs = meta.get("hidden_states", [])
    if hs:
        h = hs[-1].detach().float().reshape(-1, hs[-1].size(-1))[:128]
        hc = h - h.mean(dim=0, keepdim=True)
        sv = torch.linalg.svdvals(hc.cpu())
        pv = (sv / sv.sum().clamp_min(1e-12)).clamp_min(1e-12)
        eff_rank = float(torch.exp(-(pv * pv.log()).sum()).item())
        h_dim = int(h.size(-1))
    else:
        eff_rank, h_dim = 0.0, 0

    model.zero_grad(set_to_none=True)
    model.train(was_training)

    return {
        "schema": "hyperion-x17-grad-conflicts-7obj",
        "objectives": list(OBJECTIVE_NAMES),
        "loss_values": {k: round(float(comps[k].detach().item()), 6) for k in OBJECTIVE_NAMES},
        "grad_norms": {k: round(norms[k], 6) for k in OBJECTIVE_NAMES},
        "pairwise_grad_cosine": cos_mat,
        "active_objectives": active,
        "conflict_fraction_active_pairs": round(conflict_frac, 4),
        "most_conflicting_pair": {"pair": [worst[1], worst[2]], "cosine": round(worst[0], 5)},
        "effective_rank": round(eff_rank, 3),
        "hidden_dim": h_dim,
        "executed_steps": int(meta.get("executed_steps", 0)),
        "total_bytes_routed": int(meta.get("total_bytes_routed", 0)),
    }


def fit_hyperion_internal_probes(
    model: nn.Module,
    device: torch.device | str,
    *,
    seed: int = 17950,
) -> dict[str, Any]:
    """Lightweight ridge linear probe on register value binding mod 11 (decodability != causal use!)."""
    dev = torch.device(device)
    model.eval()
    rng = np.random.default_rng(seed)
    mod = 11
    feats_tr, y_tr = [], []
    feats_te, y_te = [], []
    with torch.inference_mode():
        for i in range(66):
            v = int(rng.integers(0, mod))
            p = f"set r0={v}; set r1={(v + 3) % mod}; get r0 (mod {mod})"
            x = _encode_prompt(p, dev)
            meta, _ = _model_forward_meta(model, x, doc_ids=torch.zeros_like(x))
            hs = meta["hidden_states"]
            h = hs[min(2, len(hs) - 1)][0, -1].float().cpu().numpy()
            if i < 44:
                feats_tr.append(h)
                y_tr.append(v)
            else:
                feats_te.append(h)
                y_te.append(v)
    Xtr = np.stack(feats_tr)
    Xte = np.stack(feats_te)
    Ytr = np.eye(mod)[np.array(y_tr)]
    W = np.linalg.solve(Xtr.T @ Xtr + 1.0 * np.eye(Xtr.shape[1]), Xtr.T @ Ytr)
    pred_tr = (Xtr @ W).argmax(axis=1)
    pred_te = (Xte @ W).argmax(axis=1)
    return {
        "schema": "hyperion-x17-linear-probe",
        "note": "LINEAR_DECODABILITY_DOES_NOT_PROVE_CAUSAL_USE",
        "probe_target": "bound_value_r0_mod11",
        "train_acc": round(float((pred_tr == np.array(y_tr)).mean()), 4),
        "heldout_acc": round(float((pred_te == np.array(y_te)).mean()), 4),
        "chance": round(1.0 / float(mod), 4),
    }


__all__ = [
    "OBJECTIVE_NAMES",
    "run_hyperion_causal_patching",
    "probe_hypothesis_bank",
    "probe_depth_difficulty_correlation",
    "probe_expert_specialization",
    "compute_hyperion_grad_conflicts",
    "fit_hyperion_internal_probes",
]
