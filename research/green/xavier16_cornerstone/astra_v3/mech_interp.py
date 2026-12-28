"""Mechanistic Interpretability, Single-Site Causal Patching & Objective Gradient Conflicts."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from .model_v3 import AstraCornerstoneV3, astra_v3_loss
from .utf8_packing import BOS, SEP, encode_utf8_bytes


def run_causal_patching(
    model: AstraCornerstoneV3,
    dev: torch.device,
    *,
    layer: str = "h_glob",
) -> dict[str, Any]:
    """Single-site activation patching comparing `real`, `identity`, `unrelated_history`,
    `matched_norm_random`, and `shuffled_position` controls (near-zero denom reported separately!)."""
    model.eval()
    # Matched source/target pair with identical choices and different correct answers
    src_p = "set a0=5; set b1=2; get a0 (mod 7)"
    tgt_p = "set a0=1; set b1=2; get a0 (mod 7)"
    unr_p = "f(t)=(2*t+1) mod 7; g(t)=(t+3) mod 7; eval f(g(4))"
    b_src = encode_utf8_bytes("5")[0]
    b_tgt = encode_utf8_bytes("1")[0]

    ts = torch.tensor([[BOS] + encode_utf8_bytes(src_p) + [SEP]], device=dev)
    tt = torch.tensor([[BOS] + encode_utf8_bytes(tgt_p) + [SEP]], device=dev)
    tu = torch.tensor([[BOS] + encode_utf8_bytes(unr_p) + [SEP]], device=dev)
    pos = tt.size(1) - 1
    l_idx = 2 if layer == "h_glob" else 3

    with torch.inference_mode():
        ms = model.forward_with_meta(ts)
        mt = model.forward_with_meta(tt)
        mu = model.forward_with_meta(tu)

        vec_real = ms["hidden_states"][l_idx][:, pos, :]
        vec_id = mt["hidden_states"][l_idx][:, pos, :]
        vec_unr = mu["hidden_states"][l_idx][:, -1, :]
        g = torch.Generator(device="cpu").manual_seed(16911)
        rnd = torch.randn(vec_real.shape, generator=g).to(dev, dtype=vec_real.dtype)
        vec_rnd = rnd * (vec_real.float().norm().clamp_min(1e-6) / rnd.float().norm().clamp_min(1e-6)).type_as(vec_real)
        vec_shuf = ms["hidden_states"][l_idx][:, 1, :]

        def _margin(lg: torch.Tensor) -> float:
            return float((lg[0, -1, b_src].float() - lg[0, -1, b_tgt].float()).item())

        m_src = _margin(ms["logits"])
        m_tgt = _margin(mt["logits"])
        denom = m_src - m_tgt
        near_zero = abs(denom) < 1e-4

        out_ctrls: dict[str, Any] = {}
        for name, vec in (
            ("real_patch", vec_real),
            ("identity_patch", vec_id),
            ("unrelated_history", vec_unr),
            ("matched_norm_random", vec_rnd),
            ("shuffled_position", vec_shuf),
        ):
            mp = model.forward_with_meta(tt, patch_site={"layer": layer, "pos": pos, "vec": vec})
            m_p = _margin(mp["logits"])
            rec = None if near_zero else round((m_p - m_tgt) / denom, 5)
            out_ctrls[name] = {
                "margin_after": round(m_p, 5),
                "margin_recovery": rec,
                "pred_byte": int(mp["logits"][0, -1].argmax().item()),
            }

    return {
        "schema": "astra-v3-single-site-patching",
        "layer": layer,
        "pos": pos,
        "src_margin": round(m_src, 5),
        "tgt_margin": round(m_tgt, 5),
        "denom": round(denom, 5),
        "near_zero_denom": near_zero,
        "controls": out_ctrls,
    }


def compute_objective_grad_conflicts(
    model: AstraCornerstoneV3,
    inp: torch.Tensor,
    tgt: torch.Tensor,
    wt: torch.Tensor,
    am: torch.Tensor,
    doc_ids: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Compute pairwise gradient cosines across `{ce, moe_bal, conf, voi, wm, verif}` + effective rank."""
    model.train()
    meta = model.forward_with_meta(inp, doc_ids=doc_ids)
    _, comps = astra_v3_loss(meta, tgt, wt, answer_mask=am, use_world_model=model.cfg.use_world_model)
    names = ("ce", "conf", "voi", "wm", "verif")
    params = [p for p in model.parameters() if p.requires_grad]
    vecs: dict[str, torch.Tensor] = {}
    for k in names:
        grads = torch.autograd.grad(comps[k], params, retain_graph=True, allow_unused=True)
        flat = torch.cat([g.detach().float().reshape(-1) if g is not None else torch.zeros(p.numel(), device=inp.device) for g, p in zip(grads, params)])
        vecs[k] = flat
    cos_mat: dict[str, dict[str, float]] = {}
    for a in names:
        cos_mat[a] = {}
        na = float(vecs[a].norm().item())
        for b in names:
            nb = float(vecs[b].norm().item())
            if na < 1e-12 or nb < 1e-12:
                cos_mat[a][b] = 0.0
            else:
                cos_mat[a][b] = round(float(torch.dot(vecs[a], vecs[b]).item() / (na * nb)), 4)

    h = meta["hidden_states"][-1].detach().float().reshape(-1, meta["hidden_states"][-1].size(-1))[:128]
    hc = h - h.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(hc.cpu())
    pv = (sv / sv.sum().clamp_min(1e-12)).clamp_min(1e-12)
    eff_rank = float(torch.exp(-(pv * pv.log()).sum()).item())
    model.zero_grad(set_to_none=True)
    return {
        "loss_values": {k: round(float(v.detach().item()), 5) for k, v in comps.items()},
        "grad_norms": {k: round(float(vecs[k].norm().item()), 5) for k in names},
        "pairwise_grad_cosine": cos_mat,
        "effective_rank": round(eff_rank, 3),
        "hidden_dim": int(h.size(-1)),
        "executed_steps": int(meta["executed_steps"]),
        "total_bytes_routed": int(meta["total_bytes_routed"]),
    }


def fit_internal_probes(
    model: AstraCornerstoneV3,
    dev: torch.device,
) -> dict[str, Any]:
    """Fit a lightweight ridge linear probe on separate templates (decodability != causal use!)."""
    model.eval()
    rng = np.random.default_rng(16920)
    feats_tr, y_tr = [], []
    feats_te, y_te = [], []
    with torch.inference_mode():
        for i in range(42):
            v = int(rng.integers(0, 7))
            p = f"set a0={v}; set b1={(v+2)%7}; get a0 (mod 7)"
            x = torch.tensor([[BOS] + encode_utf8_bytes(p) + [SEP]], device=dev)
            h = model.forward_with_meta(x)["hidden_states"][2][0, -1].float().cpu().numpy()
            if i < 28:
                feats_tr.append(h); y_tr.append(v)
            else:
                feats_te.append(h); y_te.append(v)
    Xtr = np.stack(feats_tr); Xte = np.stack(feats_te)
    Ytr = np.eye(7)[np.array(y_tr)]
    lam = 1.0
    W = np.linalg.solve(Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1]), Xtr.T @ Ytr)
    pred_tr = (Xtr @ W).argmax(axis=1)
    pred_te = (Xte @ W).argmax(axis=1)
    return {
        "note": "LINEAR_DECODABILITY_DOES_NOT_PROVE_CAUSAL_USE",
        "probe_target": "bound_value_a0_mod7",
        "train_acc": round(float((pred_tr == np.array(y_tr)).mean()), 4),
        "heldout_acc": round(float((pred_te == np.array(y_te)).mean()), 4),
        "chance": round(1.0 / 7.0, 4),
    }
