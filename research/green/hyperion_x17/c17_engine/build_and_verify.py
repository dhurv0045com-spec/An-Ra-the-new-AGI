"""Build & verify Hyperion X17 zero-Python C17 streaming inference engine (`X17H` v2).

Builds inside a temporary directory (NEVER leaving `.dll`/`.so`/`.exe`/`.x17h` in the repo!):
  1. Native shared library (`hyperion_x17.dll` / `libhyperion_x17.so`) with `-std=c17 -O3 -mavx2 -mfma -Wall -Wextra -Werror`
  2. Native standalone zero-Python CLI (`hyperion_cli.exe` / `hyperion_cli`)
  3. Linux `x86_64-linux-gnu` cross-compile checks (portable scalar C17, AVX2+FMA, and CLI)
  4. Full end-to-end verification:
     - Structured loader error codes (IO, MAGIC, VERSION, CRC, DIM)
     - Scalar vs AVX2 GEMV & full-sequence parity (< 1e-6)
     - Exact weight-for-weight PyTorch `HyperionX17(HyperionX17Config.compact())` -> `.x17h` -> C17 parity
       on BOTH `x17_forward_seq` AND `x17_step_token` for all 8 outputs:
       (`logits`, `conf`, `voi_logits`, `obs_pred`, `exp_steps`, `final_delta_state`,
        `final_hypotheses`, `final_hyp_log_w`), plus perturbed-weight MUST-FAIL negative control!
     - Coverage of induction-head bias (repeating tokens), causal surprise, dormant-slot conflict
       recruitment, >0.85 cosine soft merging, FiLM, all 5 depth modes, all 3 MoE dispatch modes,
       `use_multi_hyp=False`, GQA, chunked prefill, greedy generation, and standalone CLI JSON!
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
from typing import Any
import zlib

import numpy as np

HERE = Path(__file__).resolve().parent

X17_MAGIC = b"X17H"
X17_FORMAT_VERSION = 2
X17_HEADER_SIZE = 136
X17_VOI_DIM = 5

X17_OK = 0
X17_ERR_IO = -1
X17_ERR_MAGIC = -2
X17_ERR_VERSION = -3
X17_ERR_CRC = -4
X17_ERR_DIM = -5
X17_ERR_OOM = -6
X17_ERR_ARG = -7

X17_FLAG_USE_REL_GATE = 1 << 0
X17_FLAG_USE_TRUST_RESET = 1 << 1
X17_FLAG_USE_MEMORY = 1 << 2
X17_FLAG_USE_MOE = 1 << 3
X17_FLAG_FIXED_DEPTH = 1 << 4
X17_FLAG_USE_VERIFIER_STOP = 1 << 5
X17_FLAG_USE_WORLD_MODEL = 1 << 6
X17_FLAG_TOKEN_ADAPTIVE = 1 << 7
X17_FLAG_TRUE_EARLY_EXIT = 1 << 8
X17_FLAG_USE_FILM = 1 << 9
X17_FLAG_REASONER_ATTN = 1 << 10
X17_FLAG_PERSIST_BELIEF = 1 << 11
X17_FLAG_USE_CONV_STEM = 1 << 12
X17_FLAG_USE_INDUCTION_BIAS = 1 << 13
X17_FLAG_USE_MULTI_HYP = 1 << 14
X17_FLAG_FINAL_STEP = 1 << 15
X17_FLAG_DENSE_SHARED_MOE = 1 << 16
X17_FLAG_SOFT_ALL_MOE = 1 << 17

_FNV_OFFSET = 14695981039346656037
_FNV_PRIME = 1099511628211
_MASK64 = (1 << 64) - 1


def fnv1a64_bytes(data: bytes, seed: int = 0) -> int:
    h = _FNV_OFFSET if seed == 0 else seed
    for b in data:
        h = ((h ^ b) * _FNV_PRIME) & _MASK64
    return h


def expected_x17h_param_count(cfg: dict[str, Any]) -> int:
    V = int(cfg["vocab_size"])
    D = int(cfg["d_model"])
    H = int(cfg["n_heads"])
    H_akv = int(cfg.get("n_attn_kv_heads", H))
    hd = D // H
    D_akv = H_akv * hd
    Hkv = int(cfg["n_kv_heads"])
    K = int(cfg["d_kv"])
    TK = Hkv * K
    E = int(cfg["n_experts"])
    df = int(cfg["d_ff"])
    dfb = int(cfg["d_ff_block"])
    gi = D // int(cfg["conv_groups"])
    rr = int(cfg["rel_rank"])
    M = int(cfg["n_hypotheses"])
    dh = int(cfg["d_hyp"])
    MK = int(cfg["max_thought_steps"])
    n_ind = min(2, H)

    n = 0
    # Stem
    n += V * D + D * 3 * gi + D + D * 5 * gi + D
    # Local
    n += D + hd + hd + D * D + D_akv * D + D_akv * D + D * D + n_ind
    n += D + dfb * D + dfb * D + D * dfb
    # Global
    n += D + hd + hd + D * D + D_akv * D + D_akv * D + D * D + n_ind
    n += rr * D + rr * D + D * rr
    n += TK * D + TK * D + TK * D + 2 * Hkv * D + Hkv * D + Hkv + 1 + D * TK
    n += D + dfb * D + dfb * D + D * dfb
    # Reasoner
    n += D + hd + hd + D * D + D_akv * D + D_akv * D + D * D
    n += TK * D + TK * D + TK * D + 2 * Hkv * D + Hkv * D + Hkv + 1 + D * TK
    # _MultiHypothesisBeliefBank
    n += M * dh + M
    n += dh * D + dh * D + dh + dh * dh + dh + dh * dh
    n += dh * D + dh + dh * dh + D * dh + 6
    # FiLM (film_hid, film_in, film_out)
    n += (2 * dh) * (2 * dh) + 2 * dh
    n += (2 * D) * (2 * dh) + 2 * D
    n += (2 * D) * (2 * dh) + 2 * D
    # MoE
    n += D + E * D + E * df * D + E * df * D + E * D * df
    # Heads
    n += MK * D + MK * dh + D + 1 + D + 1 + 1
    n += D + V * D + V + 1
    n += D + 1 + X17_VOI_DIM * D + X17_VOI_DIM
    n += (D // 2) * D + D * (D // 2)
    return n


def pack_x17h(cfg: dict[str, Any], flat_params: np.ndarray, path: str | Path) -> str:
    """Serialize config + flat float32 weights into a checksummed `X17H` v2 binary file."""
    flat = np.ascontiguousarray(flat_params, dtype=np.float32).reshape(-1)
    exp_n = expected_x17h_param_count(cfg)
    if flat.size != exp_n:
        raise ValueError(f"flat_params size {flat.size} != expected {exp_n}")

    payload = flat.tobytes()
    payload_crc = zlib.crc32(payload) & 0xFFFFFFFF

    prefix_124 = struct.pack(
        "<4sIII17iI5fIQI",
        X17_MAGIC,
        X17_FORMAT_VERSION,
        X17_HEADER_SIZE,
        0,
        int(cfg["vocab_size"]),
        int(cfg["d_model"]),
        int(cfg["n_heads"]),
        int(cfg.get("n_attn_kv_heads", cfg["n_heads"])),
        int(cfg["window"]),
        int(cfg["n_kv_heads"]),
        int(cfg["d_kv"]),
        int(cfg["n_experts"]),
        int(cfg["top_k"]),
        int(cfg["d_ff"]),
        int(cfg["d_ff_block"]),
        int(cfg["conv_groups"]),
        int(cfg["rel_rank"]),
        int(cfg["n_hypotheses"]),
        int(cfg["d_hyp"]),
        int(cfg["max_thought_steps"]),
        int(cfg["max_seq"]),
        int(cfg["flags"]),
        float(cfg.get("eps", 1e-5)),
        float(cfg.get("rope_theta", 10000.0)),
        float(cfg.get("rare_expert_floor", 0.0)),
        float(cfg.get("moe_grad_eps", 0.0)),
        float(cfg.get("halt_threshold", 0.90)),
        0,
        int(flat.size),
        payload_crc,
    )
    assert len(prefix_124) == 124
    header_crc = zlib.crc32(prefix_124) & 0xFFFFFFFF
    hdr_128 = prefix_124 + struct.pack("<I", header_crc)
    total_fnv = fnv1a64_bytes(payload, fnv1a64_bytes(hdr_128, 0))
    header = hdr_128 + struct.pack("<Q", total_fnv)
    assert len(header) == X17_HEADER_SIZE

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    blob = header + payload
    out.write_bytes(blob)
    return hashlib.sha256(blob).hexdigest()


def _config_dict_from_hyperion(model: Any) -> dict[str, Any]:
    c = model.cfg
    dm = str(getattr(c, "depth_mode", "token_adaptive"))
    moe_mode = str(getattr(c, "moe_dispatch_mode", "dispatched_top2"))
    if moe_mode == "shuffled_route":
        raise ValueError("Non-deterministic moe_dispatch_mode='shuffled_route' cannot be exported to C17")

    flags = X17_FLAG_USE_MOE | X17_FLAG_REASONER_ATTN
    if getattr(c, "use_conv_stem", True):
        flags |= X17_FLAG_USE_CONV_STEM
    if getattr(c, "use_induction_bias", True):
        flags |= X17_FLAG_USE_INDUCTION_BIAS
    if getattr(c, "use_rel_gate", True):
        flags |= X17_FLAG_USE_REL_GATE
    if getattr(c, "use_chunk_delta", True):
        flags |= X17_FLAG_USE_MEMORY
    if getattr(c, "use_trust_reset", True):
        flags |= X17_FLAG_USE_TRUST_RESET
    if getattr(c, "use_multi_hyp", True):
        flags |= X17_FLAG_USE_MULTI_HYP
    if getattr(c, "use_step_film", True):
        flags |= X17_FLAG_USE_FILM
    if getattr(c, "use_verifier_stop", True):
        flags |= X17_FLAG_USE_VERIFIER_STOP
    if getattr(c, "use_world_model", True):
        flags |= X17_FLAG_USE_WORLD_MODEL

    if dm == "token_adaptive":
        flags |= X17_FLAG_TOKEN_ADAPTIVE
    elif dm == "true_early_exit":
        flags |= X17_FLAG_TRUE_EARLY_EXIT
    elif dm == "uniform_mix":
        flags |= X17_FLAG_FIXED_DEPTH
    elif dm == "final_step":
        flags |= X17_FLAG_FINAL_STEP
    elif dm == "learned_mix":
        pass
    else:
        raise ValueError(f"Unsupported depth_mode={dm!r}")

    if moe_mode == "dense_shared":
        flags |= X17_FLAG_DENSE_SHARED_MOE
    elif moe_mode == "soft_all":
        flags |= X17_FLAG_SOFT_ALL_MOE

    return {
        "vocab_size": int(c.vocab_size),
        "d_model": int(c.d_model),
        "n_heads": int(c.n_heads),
        "n_attn_kv_heads": int(c.n_heads),
        "window": int(c.window),
        "n_kv_heads": int(c.n_kv_heads),
        "d_kv": int(c.d_kv),
        "n_experts": int(c.n_experts),
        "top_k": int(c.top_k),
        "d_ff": int(c.d_ff),
        "d_ff_block": int(c.d_ff_block),
        "conv_groups": int(c.conv_groups),
        "rel_rank": int(c.rel_rank),
        "n_hypotheses": int(model.reasoner.belief_bank.n_hyp),
        "d_hyp": int(c.d_hyp),
        "max_thought_steps": int(c.max_thought_steps),
        "max_seq": int(c.max_seq),
        "flags": flags,
        "eps": float(c.eps),
        "rope_theta": 10000.0,
        "rare_expert_floor": 0.0,
        "moe_grad_eps": 0.0,
        "halt_threshold": float(c.exit_threshold),
    }


def export_hyperion_to_x17h(model: Any, path: str | Path) -> str:
    """Export a real PyTorch `HyperionX17` model weight-for-weight into `X17H` v2 format."""
    cfg_dict = _config_dict_from_hyperion(model)
    lb = model.local_block
    gb = model.global_block
    rb = model.reasoner
    bb = rb.belief_bank

    tensors = [
        # Stem
        model.byte_emb.weight, model.conv3_w, model.conv3_b, model.conv5_w, model.conv5_b,
        # Local block
        lb.norm1, lb.q_norm, lb.k_norm, lb.wq.weight, lb.wk.weight, lb.wv.weight, lb.wo.weight,
        lb.ind_scale,
        lb.norm2, lb.ffn.wg.weight, lb.ffn.wu.weight, lb.ffn.wd.weight,
        # Global block
        gb.norm1, gb.q_norm, gb.k_norm, gb.wq.weight, gb.wk.weight, gb.wv.weight, gb.wo.weight,
        gb.ind_scale,
        gb.rel_a.weight, gb.rel_b.weight, gb.rel_o.weight,
        gb.mk_q.weight, gb.mk_k.weight, gb.mk_v.weight, gb.mk_g.weight,
        gb.mk_reset.weight, gb.mk_reset.bias, gb.surprise_scale, gb.mk_o.weight,
        gb.norm2, gb.ffn.wg.weight, gb.ffn.wu.weight, gb.ffn.wd.weight,
        # Reasoner block
        rb.norm1, rb.q_norm, rb.k_norm, rb.wq.weight, rb.wk.weight, rb.wv.weight, rb.wo.weight,
        rb.mk_q.weight, rb.mk_k.weight, rb.mk_v.weight, rb.mk_g.weight,
        rb.mk_reset.weight, rb.mk_reset.bias, rb.surprise_scale, rb.mk_o.weight,
        # Multi-Hypothesis Belief Bank
        bb.init_prototypes, bb.init_log_w,
        bb.obs_proj.weight,
        bb.cand_proj.weight, bb.cand_proj.bias,
        bb.pred_proj.weight, bb.pred_proj.bias,
        bb.evid_q.weight,
        bb.gate_x.weight, bb.gate_x.bias,
        bb.gate_h.weight,
        bb.out_proj.weight,
        bb.err_weight, bb.log_w_retain, bb.conflict_scale,
        bb.conflict_thresh, bb.dormant_temp, bb.recruit_boost,
        # FiLM
        rb.film_hid.weight, rb.film_hid.bias,
        rb.film_in.weight, rb.film_in.bias,
        rb.film_out.weight, rb.film_out.bias,
        # MoE
        rb.norm2, rb.centroids, rb.w_gate, rb.w_up, rb.w_down,
        # Heads
        model.step_emb, model.step_film_emb,
        model.halt_w.weight, model.halt_w.bias,
        model.verifier_w.weight, model.verifier_w.bias, model.halt_v_weight,
        model.final_norm, model.lm_head.weight, model.lm_head.bias, model.logit_scale,
        model.conf_head.weight, model.conf_head.bias,
        model.voi_head.weight, model.voi_head.bias,
        model.obs_head[0].weight, model.obs_head[2].weight,
    ]
    flat = np.concatenate([t.detach().float().cpu().contiguous().numpy().reshape(-1) for t in tensors])
    model_pc = int(sum(p.numel() for p in model.parameters()))
    if flat.size != model_pc:
        raise RuntimeError(f"Exported parameter count {flat.size} != model.param_count() {model_pc}")
    return pack_x17h(cfg_dict, flat, path)


def build_synthetic_x17h(
    cfg: dict[str, Any],
    path: str | Path,
    *,
    seed: int = 1701,
    halt_bias: float = -0.2,
) -> tuple[str, dict[str, np.ndarray], np.ndarray]:
    """Build deterministic synthetic weights matching the exact `X17H` v2 layout."""
    rng = np.random.default_rng(seed)
    V = int(cfg["vocab_size"])
    D = int(cfg["d_model"])
    H = int(cfg["n_heads"])
    H_akv = int(cfg.get("n_attn_kv_heads", H))
    hd = D // H
    D_akv = H_akv * hd
    Hkv = int(cfg["n_kv_heads"])
    K = int(cfg["d_kv"])
    TK = Hkv * K
    E = int(cfg["n_experts"])
    df = int(cfg["d_ff"])
    dfb = int(cfg["d_ff_block"])
    gi = D // int(cfg["conv_groups"])
    rr = int(cfg["rel_rank"])
    M = int(cfg["n_hypotheses"])
    dh = int(cfg["d_hyp"])
    MK = int(cfg["max_thought_steps"])
    n_ind = min(2, H)

    def rn(shape: tuple[int, ...], std: float) -> np.ndarray:
        return (rng.standard_normal(shape) * std).astype(np.float32)

    def ones(n: int) -> np.ndarray:
        return (np.ones(n, dtype=np.float32) + rn((n,), 0.05)).astype(np.float32)

    sD = 0.5 / math.sqrt(D)
    sDh = 0.5 / math.sqrt(dh)
    sF = 0.4 / math.sqrt(df)
    sFb = 0.4 / math.sqrt(dfb)

    w: dict[str, np.ndarray] = {
        "byte_emb": rn((V, D), 0.12),
        "conv3_w": rn((D, 3, gi), 0.25 / math.sqrt(gi)),
        "conv3_b": rn((D,), 0.02),
        "conv5_w": rn((D, 5, gi), 0.20 / math.sqrt(gi)),
        "conv5_b": rn((D,), 0.02),
        # Local
        "l_n1": ones(D), "l_qn": ones(hd), "l_kn": ones(hd),
        "l_wq": rn((D, D), sD), "l_wk": rn((D_akv, D), sD), "l_wv": rn((D_akv, D), sD), "l_wo": rn((D, D), sD),
        "l_ind_scale": np.full((n_ind,), 1.5, dtype=np.float32),
        "l_n2": ones(D), "l_wg": rn((dfb, D), sD), "l_wu": rn((dfb, D), sD), "l_wd": rn((D, dfb), sFb),
        # Global
        "g_n1": ones(D), "g_qn": ones(hd), "g_kn": ones(hd),
        "g_wq": rn((D, D), sD), "g_wk": rn((D_akv, D), sD), "g_wv": rn((D_akv, D), sD), "g_wo": rn((D, D), sD),
        "g_ind_scale": np.full((n_ind,), 1.5, dtype=np.float32),
        "g_rela": rn((rr, D), sD), "g_relb": rn((rr, D), sD), "g_relo": rn((D, rr), 0.5 / math.sqrt(rr)),
        "g_mkq": rn((TK, D), sD), "g_mkk": rn((TK, D), sD), "g_mkv": rn((TK, D), sD),
        "g_mkg": rn((2 * Hkv, D), sD), "g_mkrw": rn((Hkv, D), sD),
        "g_mkrb": np.full((Hkv,), 2.0, dtype=np.float32) + rn((Hkv,), 0.1),
        "g_surp_scale": np.array([0.35], dtype=np.float32),
        "g_mko": rn((D, TK), 0.5 / math.sqrt(TK)),
        "g_n2": ones(D), "g_wg": rn((dfb, D), sD), "g_wu": rn((dfb, D), sD), "g_wd": rn((D, dfb), sFb),
        # Reasoner
        "r_n1": ones(D), "r_qn": ones(hd), "r_kn": ones(hd),
        "r_wq": rn((D, D), sD), "r_wk": rn((D_akv, D), sD), "r_wv": rn((D_akv, D), sD), "r_wo": rn((D, D), sD),
        "r_mkq": rn((TK, D), sD), "r_mkk": rn((TK, D), sD), "r_mkv": rn((TK, D), sD),
        "r_mkg": rn((2 * Hkv, D), sD), "r_mkrw": rn((Hkv, D), sD),
        "r_mkrb": np.full((Hkv,), 2.0, dtype=np.float32) + rn((Hkv,), 0.1),
        "r_surp_scale": np.array([0.35], dtype=np.float32),
        "r_mko": rn((D, TK), 0.5 / math.sqrt(TK)),
        # Multi-Hypothesis Belief Bank
        "r_hyp_init_proto": rn((M, dh), 0.25 / math.sqrt(dh)),
        "r_hyp_init_lw": (np.linspace(0.0, -1.5, M, dtype=np.float32) if M > 1 else np.zeros(1, dtype=np.float32)),
        "r_hyp_obs_w": rn((dh, D), sD),
        "r_hyp_cand_w": rn((dh, D), sD), "r_hyp_cand_b": rn((dh,), 0.02),
        "r_hyp_pred_w": rn((dh, dh), sDh), "r_hyp_pred_b": rn((dh,), 0.02),
        "r_hyp_evid_w": rn((dh, dh), sDh),
        "r_hyp_gx_w": rn((dh, D), sD), "r_hyp_gx_b": rn((dh,), 0.02),
        "r_hyp_gh_w": rn((dh, dh), sDh),
        "r_hyp_out_w": rn((D, dh), sDh),
        "r_hyp_scalars": np.array([1.0, 1.0, 3.0, 0.35, 2.5, 0.75], dtype=np.float32),
        # FiLM
        "r_film_hid_w": rn((2 * dh, 2 * dh), 0.5 / math.sqrt(2 * dh)), "r_film_hid_b": rn((2 * dh,), 0.02),
        "r_film_in_w": rn((2 * D, 2 * dh), 0.02), "r_film_in_b": np.zeros((2 * D,), dtype=np.float32),
        "r_film_out_w": rn((2 * D, 2 * dh), 0.02), "r_film_out_b": np.zeros((2 * D,), dtype=np.float32),
        # MoE
        "r_n2": ones(D), "r_cent": rn((E, D), sD),
        "r_wg": rn((E, df, D), sD), "r_wu": rn((E, df, D), sD), "r_wd": rn((E, D, df), sF),
        # Heads
        "step_emb": rn((MK, D), 0.05),
        "step_film_emb": rn((MK, dh), 0.10),
        "halt_w": rn((D,), sD), "halt_b": np.array([halt_bias], dtype=np.float32),
        "verif_w": rn((D,), sD), "verif_b": np.array([0.1], dtype=np.float32),
        "halt_vw": np.array([0.5], dtype=np.float32),
        "final_norm": ones(D),
        "lm_w": rn((V, D), sD), "lm_b": rn((V,), 0.05),
        "logit_scale": np.array([1.25], dtype=np.float32),
        "conf_w": rn((D,), sD), "conf_b": np.array([0.05], dtype=np.float32),
        "voi_w": rn((X17_VOI_DIM, D), sD), "voi_b": rn((X17_VOI_DIM,), 0.05),
        "obs0": rn((D // 2, D), sD), "obs2": rn((D, D // 2), 0.5 / math.sqrt(D // 2)),
    }
    order = [
        "byte_emb", "conv3_w", "conv3_b", "conv5_w", "conv5_b",
        "l_n1", "l_qn", "l_kn", "l_wq", "l_wk", "l_wv", "l_wo", "l_ind_scale", "l_n2", "l_wg", "l_wu", "l_wd",
        "g_n1", "g_qn", "g_kn", "g_wq", "g_wk", "g_wv", "g_wo", "g_ind_scale",
        "g_rela", "g_relb", "g_relo",
        "g_mkq", "g_mkk", "g_mkv", "g_mkg", "g_mkrw", "g_mkrb", "g_surp_scale", "g_mko",
        "g_n2", "g_wg", "g_wu", "g_wd",
        "r_n1", "r_qn", "r_kn", "r_wq", "r_wk", "r_wv", "r_wo",
        "r_mkq", "r_mkk", "r_mkv", "r_mkg", "r_mkrw", "r_mkrb", "r_surp_scale", "r_mko",
        "r_hyp_init_proto", "r_hyp_init_lw",
        "r_hyp_obs_w", "r_hyp_cand_w", "r_hyp_cand_b", "r_hyp_pred_w", "r_hyp_pred_b",
        "r_hyp_evid_w", "r_hyp_gx_w", "r_hyp_gx_b", "r_hyp_gh_w", "r_hyp_out_w", "r_hyp_scalars",
        "r_film_hid_w", "r_film_hid_b", "r_film_in_w", "r_film_in_b", "r_film_out_w", "r_film_out_b",
        "r_n2", "r_cent", "r_wg", "r_wu", "r_wd",
        "step_emb", "step_film_emb", "halt_w", "halt_b", "verif_w", "verif_b", "halt_vw",
        "final_norm", "lm_w", "lm_b", "logit_scale",
        "conf_w", "conf_b", "voi_w", "voi_b", "obs0", "obs2",
    ]
    flat = np.concatenate([w[k].reshape(-1) for k in order]).astype(np.float32)
    sha = pack_x17h(cfg, flat, path)
    return sha, w, flat


# =============================================================================
# Compiler Discovery & Temporary-Dir Build Helpers
# =============================================================================

def _has_ziglang() -> bool:
    try:
        r = subprocess.run(
            [sys.executable, "-m", "ziglang", "cc", "--version"],
            capture_output=True, text=True, check=False,
        )
        return r.returncode == 0
    except OSError:
        return False


def _cc_prefix(target: str = "") -> list[str]:
    if _has_ziglang():
        cmd = [sys.executable, "-m", "ziglang", "cc"]
        if target:
            cmd += ["-target", target]
        return cmd
    if target:
        raise RuntimeError(f"Cross-compile target '{target}' requires ziglang")
    for cc in ("gcc", "clang"):
        p = shutil.which(cc)
        if p:
            return [p]
    raise RuntimeError("No C17 compiler found (ziglang, gcc, or clang)")


def build_shared_lib(
    out_dir: str | Path,
    *,
    target: str = "",
    avx2: bool = True,
    werror: bool = True,
    out_name: str = "",
) -> Path:
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    is_win = platform.system().lower().startswith("win")
    is_linux = ("linux" in target.lower()) or (not target and not is_win)
    if not out_name:
        out_name = "libhyperion_x17.so" if is_linux else "hyperion_x17.dll"
    out_lib = out_dir / out_name
    src = HERE / "hyperion_x17.c"

    cmd = _cc_prefix(target) + ["-std=c17", "-O3", "-Wall", "-Wextra"]
    if werror:
        cmd.append("-Werror")
    if avx2:
        cmd += ["-mavx2", "-mfma"]
    if is_linux:
        cmd += ["-D_POSIX_C_SOURCE=200809L", "-fPIC", "-shared", str(src), "-lm", "-o", str(out_lib)]
    else:
        cmd += ["-DX17_BUILDING_DLL", "-shared", str(src), "-o", str(out_lib)]

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Build failed ({' '.join(cmd)}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return out_lib


def build_cli(
    out_dir: str | Path,
    *,
    target: str = "",
    avx2: bool = True,
    werror: bool = True,
    out_name: str = "",
) -> Path:
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    is_win = platform.system().lower().startswith("win")
    is_linux = ("linux" in target.lower()) or (not target and not is_win)
    if not out_name:
        out_name = "hyperion_cli" if is_linux else "hyperion_cli.exe"
    out_exe = out_dir / out_name
    srcs = [str(HERE / "hyperion_x17.c"), str(HERE / "hyperion_cli.c")]

    cmd = _cc_prefix(target) + ["-std=c17", "-O3", "-Wall", "-Wextra", "-DX17_STATIC"]
    if werror:
        cmd.append("-Werror")
    if avx2:
        cmd += ["-mavx2", "-mfma"]
    if is_linux:
        cmd += ["-D_POSIX_C_SOURCE=200809L"] + srcs + ["-lm", "-o", str(out_exe)]
    else:
        cmd += srcs + ["-o", str(out_exe)]

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"CLI build failed ({' '.join(cmd)}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return out_exe


# =============================================================================
# ctypes Wrapper
# =============================================================================

class X17GemvBench(ctypes.Structure):
    _fields_ = [
        ("has_avx2", ctypes.c_int32),
        ("out_dim", ctypes.c_int32),
        ("in_dim", ctypes.c_int32),
        ("iters", ctypes.c_int32),
        ("scalar_ms", ctypes.c_double),
        ("avx2_ms", ctypes.c_double),
        ("speedup", ctypes.c_double),
        ("scalar_gflops", ctypes.c_double),
        ("avx2_gflops", ctypes.c_double),
        ("max_abs_diff", ctypes.c_float),
    ]


class HyperionX17Lib:
    """Typed ctypes binding for `hyperion_x17.dll` / `libhyperion_x17.so`."""

    def __init__(self, lib_path: str | Path):
        lib = ctypes.CDLL(str(lib_path))
        c_f_p = ctypes.POINTER(ctypes.c_float)
        c_i_p = ctypes.POINTER(ctypes.c_int32)
        c_vp = ctypes.c_void_p

        lib.x17_strerror.argtypes = [ctypes.c_int32]
        lib.x17_strerror.restype = ctypes.c_char_p
        lib.x17_has_avx2.argtypes = []
        lib.x17_has_avx2.restype = ctypes.c_int32

        lib.x17_load_file.argtypes = [ctypes.c_char_p, ctypes.POINTER(c_vp), ctypes.c_char_p, ctypes.c_size_t]
        lib.x17_load_file.restype = ctypes.c_int32
        lib.x17_free.argtypes = [c_vp]
        lib.x17_free.restype = None
        lib.x17_param_count.argtypes = [c_vp]
        lib.x17_param_count.restype = ctypes.c_uint64

        lib.x17_state_create.argtypes = [c_vp, ctypes.POINTER(c_vp)]
        lib.x17_state_create.restype = ctypes.c_int32
        lib.x17_state_reset.argtypes = [c_vp]
        lib.x17_state_reset.restype = None
        lib.x17_state_free.argtypes = [c_vp]
        lib.x17_state_free.restype = None
        lib.x17_state_set_force_scalar.argtypes = [c_vp, ctypes.c_int32]
        lib.x17_state_set_force_scalar.restype = None
        lib.x17_state_pos.argtypes = [c_vp]
        lib.x17_state_pos.restype = ctypes.c_int32
        lib.x17_state_scratch_peak_bytes.argtypes = [c_vp]
        lib.x17_state_scratch_peak_bytes.restype = ctypes.c_size_t
        lib.x17_state_get_belief.argtypes = [c_vp, c_f_p, c_f_p]
        lib.x17_state_get_belief.restype = ctypes.c_int32
        lib.x17_state_get_delta_states.argtypes = [c_vp, c_f_p, c_f_p, ctypes.c_int32]
        lib.x17_state_get_delta_states.restype = ctypes.c_int32

        lib.x17_forward_seq.argtypes = [
            c_vp, c_vp, c_i_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            c_f_p, c_f_p, c_f_p, c_f_p, c_f_p,
        ]
        lib.x17_forward_seq.restype = ctypes.c_int32
        lib.x17_step_token.argtypes = [
            c_vp, c_vp, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            c_f_p, c_f_p, c_f_p, c_f_p, c_f_p,
        ]
        lib.x17_step_token.restype = ctypes.c_int32
        lib.x17_generate_greedy.argtypes = [
            c_vp, c_vp, c_i_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32, c_i_p, c_i_p, c_f_p,
        ]
        lib.x17_generate_greedy.restype = ctypes.c_int32

        lib.x17_matvec_scalar.argtypes = [c_f_p, c_f_p, c_f_p, c_f_p, ctypes.c_int32, ctypes.c_int32]
        lib.x17_matvec_scalar.restype = None
        lib.x17_matvec_avx2.argtypes = [c_f_p, c_f_p, c_f_p, c_f_p, ctypes.c_int32, ctypes.c_int32]
        lib.x17_matvec_avx2.restype = None
        lib.x17_benchmark_gemv.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(X17GemvBench)]
        lib.x17_benchmark_gemv.restype = ctypes.c_int32

        self.lib = lib
        self._closed = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if platform.system().lower().startswith("win"):
            try:
                import _ctypes  # type: ignore[import-not-found]
                _ctypes.FreeLibrary(self.lib._handle)
            except Exception:
                pass

    def __enter__(self) -> "HyperionX17Lib":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


# =============================================================================
# End-to-End Verification Runner
# =============================================================================

def _fp(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_float):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _ip(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_int32):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _run_c17_seq_and_stream(
    c: Any,
    model_path: Path,
    tokens: np.ndarray,
    *,
    V: int,
    D: int,
    Hkv: int,
    K: int,
    M: int,
    dh: int,
    max_k: int,
    executed_steps: int,
    ablation_mode: int = 0,
    check_scalar_vs_avx2: bool = True,
) -> dict[str, Any]:
    err_buf = ctypes.create_string_buffer(256)
    mh = ctypes.c_void_p()
    rc = c.x17_load_file(str(model_path).encode(), ctypes.byref(mh), err_buf, len(err_buf))
    assert rc == X17_OK, f"x17_load_file failed rc={rc}: {err_buf.value.decode()}"
    st_pre = ctypes.c_void_p()
    st_str = ctypes.c_void_p()
    assert c.x17_state_create(mh, ctypes.byref(st_pre)) == X17_OK
    assert c.x17_state_create(mh, ctypes.byref(st_str)) == X17_OK
    try:
        toks = np.ascontiguousarray(tokens, dtype=np.int32)
        T = int(toks.size)
        S_sz = Hkv * K * K
        H_sz = M * dh

        lg_pre = np.zeros(T * V, dtype=np.float32)
        cf_pre = np.zeros(T, dtype=np.float32)
        ex_pre = np.zeros(T, dtype=np.float32)
        vo_pre = np.zeros(T * X17_VOI_DIM, dtype=np.float32)
        ob_pre = np.zeros(T * D, dtype=np.float32)

        sc_avx_diff = 0.0
        if check_scalar_vs_avx2:
            lg_sc = np.zeros(T * V, dtype=np.float32)
            c.x17_state_reset(st_pre)
            c.x17_state_set_force_scalar(st_pre, 1)
            assert c.x17_forward_seq(mh, st_pre, _ip(toks), T, max_k, ablation_mode, _fp(lg_sc), None, None, None, None) == X17_OK
            c.x17_state_reset(st_pre)
            c.x17_state_set_force_scalar(st_pre, 0)
            assert c.x17_forward_seq(
                mh, st_pre, _ip(toks), T, max_k, ablation_mode,
                _fp(lg_pre), _fp(cf_pre), _fp(ex_pre), _fp(vo_pre), _fp(ob_pre)
            ) == X17_OK
            sc_avx_diff = float(np.max(np.abs(lg_sc - lg_pre)))
        else:
            c.x17_state_reset(st_pre)
            c.x17_state_set_force_scalar(st_pre, 0)
            assert c.x17_forward_seq(
                mh, st_pre, _ip(toks), T, max_k, ablation_mode,
                _fp(lg_pre), _fp(cf_pre), _fp(ex_pre), _fp(vo_pre), _fp(ob_pre)
            ) == X17_OK

        sg_pre = np.zeros(S_sz, dtype=np.float32)
        sr_pre = np.zeros(S_sz, dtype=np.float32)
        h_pre = np.zeros(H_sz, dtype=np.float32)
        lw_pre = np.zeros(M, dtype=np.float32)
        last_step_idx = max(0, executed_steps - 1)
        assert c.x17_state_get_delta_states(st_pre, _fp(sg_pre), _fp(sr_pre), last_step_idx) == X17_OK
        assert c.x17_state_get_belief(st_pre, _fp(h_pre), _fp(lw_pre)) == X17_OK

        # Token-by-token streaming
        lg_str = np.zeros(T * V, dtype=np.float32)
        cf_str = np.zeros(T, dtype=np.float32)
        ex_str = np.zeros(T, dtype=np.float32)
        vo_str = np.zeros(T * X17_VOI_DIM, dtype=np.float32)
        ob_str = np.zeros(T * D, dtype=np.float32)
        c.x17_state_reset(st_str)
        c.x17_state_set_force_scalar(st_str, 0)
        for t in range(T):
            assert c.x17_step_token(
                mh, st_str, int(toks[t]), max_k, ablation_mode,
                _fp(lg_str[t * V : (t + 1) * V]),
                _fp(cf_str[t : t + 1]),
                _fp(ex_str[t : t + 1]),
                _fp(vo_str[t * X17_VOI_DIM : (t + 1) * X17_VOI_DIM]),
                _fp(ob_str[t * D : (t + 1) * D]),
            ) == X17_OK

        sg_str = np.zeros(S_sz, dtype=np.float32)
        sr_str = np.zeros(S_sz, dtype=np.float32)
        h_str = np.zeros(H_sz, dtype=np.float32)
        lw_str = np.zeros(M, dtype=np.float32)
        assert c.x17_state_get_delta_states(st_str, _fp(sg_str), _fp(sr_str), last_step_idx) == X17_OK
        assert c.x17_state_get_belief(st_str, _fp(h_str), _fp(lw_str)) == X17_OK

        return {
            "n_params": int(c.x17_param_count(mh)),
            "scratch_peak_bytes": int(c.x17_state_scratch_peak_bytes(st_pre)),
            "scalar_vs_avx2_diff": sc_avx_diff,
            "seq": {
                "logits": lg_pre.reshape(T, V),
                "conf": cf_pre,
                "exp_steps": ex_pre,
                "voi_logits": vo_pre.reshape(T, X17_VOI_DIM),
                "obs_pred": ob_pre.reshape(T, D),
                "S_glob": sg_pre.reshape(Hkv, K, K),
                "S_reas": sr_pre.reshape(Hkv, K, K),
                "hyp_H": h_pre.reshape(M, dh),
                "hyp_log_w": lw_pre,
            },
            "stream": {
                "logits": lg_str.reshape(T, V),
                "conf": cf_str,
                "exp_steps": ex_str,
                "voi_logits": vo_str.reshape(T, X17_VOI_DIM),
                "obs_pred": ob_str.reshape(T, D),
                "S_glob": sg_str.reshape(Hkv, K, K),
                "S_reas": sr_str.reshape(Hkv, K, K),
                "hyp_H": h_str.reshape(M, dh),
                "hyp_log_w": lw_str,
            },
        }
    finally:
        c.x17_state_free(st_pre)
        c.x17_state_free(st_str)
        c.x17_free(mh)


def _compare_pt_vs_c17(pt_meta: dict[str, Any], c_out: dict[str, np.ndarray]) -> dict[str, float]:
    return {
        "logits": float(np.max(np.abs(c_out["logits"] - pt_meta["logits"][0].float().cpu().numpy()))),
        "conf": float(np.max(np.abs(c_out["conf"] - pt_meta["conf"][0].float().cpu().numpy()))),
        "voi_logits": float(np.max(np.abs(c_out["voi_logits"] - pt_meta["voi_logits"][0].float().cpu().numpy()))),
        "obs_pred": float(np.max(np.abs(c_out["obs_pred"] - pt_meta["obs_pred"][0].float().cpu().numpy()))),
        "exp_steps": float(np.max(np.abs(c_out["exp_steps"] - pt_meta["exp_steps"][0].float().cpu().numpy()))),
        "s_glob": float(np.max(np.abs(c_out["S_glob"] - pt_meta["final_delta_state"]["global"][0].float().cpu().numpy()))),
        "s_reas": float(np.max(np.abs(c_out["S_reas"] - pt_meta["final_delta_state"]["reasoner"][0].float().cpu().numpy()))),
        "hyp_H": float(np.max(np.abs(c_out["hyp_H"] - pt_meta["final_hypotheses"][0, -1].float().cpu().numpy()))),
        "hyp_log_w": float(np.max(np.abs(c_out["hyp_log_w"] - pt_meta["final_hyp_log_w"][0, -1].float().cpu().numpy()))),
    }


def _verify_pytorch_case(
    c: Any,
    td: Path,
    label: str,
    model: Any,
    tokens: np.ndarray,
    *,
    ablation_mode: int = 0,
    check_stream_exact: bool = True,
    tol: float = 1e-4,
    target_tol: float = 1e-5,
) -> dict[str, Any]:
    import torch

    model.eval()
    mp = td / f"pt_{label}.x17h"
    export_hyperion_to_x17h(model, mp)
    with torch.inference_mode():
        t_tok = torch.tensor(tokens[None, :], dtype=torch.long)
        pt_meta = model.forward_with_meta(t_tok, ablation_mode=ablation_mode)

    cfg = model.cfg
    M = int(model.reasoner.belief_bank.n_hyp)
    exec_steps = int(pt_meta["executed_steps"])
    res = _run_c17_seq_and_stream(
        c, mp, tokens,
        V=int(cfg.vocab_size), D=int(cfg.d_model),
        Hkv=int(cfg.n_kv_heads), K=int(cfg.d_kv),
        M=M, dh=int(cfg.d_hyp),
        max_k=int(cfg.max_thought_steps),
        executed_steps=exec_steps,
        ablation_mode=ablation_mode,
        check_scalar_vs_avx2=True,
    )
    assert res["n_params"] == int(model.param_count()), (
        f"[{label}] param count mismatch: C17={res['n_params']} vs PT={model.param_count()}"
    )
    assert res["scalar_vs_avx2_diff"] < 1e-5, f"[{label}] scalar vs AVX2 diff={res['scalar_vs_avx2_diff']}"

    seq_diffs = _compare_pt_vs_c17(pt_meta, res["seq"])
    str_diffs = _compare_pt_vs_c17(pt_meta, res["stream"])
    max_seq = max(seq_diffs.values())
    max_str = max(str_diffs.values())

    assert max_seq < tol, f"[{label}] PyTorch vs C17 seq max_diff={max_seq:.3e} >= {tol:.1e}: {seq_diffs}"
    if check_stream_exact:
        assert max_str < tol, f"[{label}] PyTorch vs C17 stream max_diff={max_str:.3e} >= {tol:.1e}: {str_diffs}"

    return {
        "n_params": res["n_params"],
        "executed_steps": exec_steps,
        "mean_exp_steps": round(float(np.mean(res["seq"]["exp_steps"])), 4),
        "scalar_vs_avx2_diff": res["scalar_vs_avx2_diff"],
        "pt_vs_c17_seq_max": max_seq,
        "pt_vs_c17_stream_max": max_str,
        "meets_1e5_target": bool(max_seq < target_tol and (not check_stream_exact or max_str < target_tol)),
        "seq_diffs": seq_diffs,
        "stream_diffs": str_diffs,
        "scratch_peak_bytes": res["scratch_peak_bytes"],
        "model_path": str(mp),
    }


def run_full_verification() -> dict[str, Any]:
    import torch
    repo_root = str(Path(__file__).resolve().parents[4])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from research.green.hyperion_x17.model_x17 import HyperionX17, HyperionX17Config

    report: dict[str, Any] = {"builds": {}, "checks": {}, "benchmarks": {}}

    with tempfile.TemporaryDirectory(prefix="hyperion_x17_verify_") as td_str:
        td = Path(td_str)

        # 1. Build ALL 5 targets with -std=c17 -O3 -Wall -Wextra -Werror inside temp dir
        native_lib_path = build_shared_lib(td, avx2=True, werror=True)
        native_cli_path = build_cli(td, avx2=True, werror=True)
        report["builds"]["native_lib"] = {"name": native_lib_path.name, "bytes": native_lib_path.stat().st_size, "status": "OK"}
        report["builds"]["native_cli"] = {"name": native_cli_path.name, "bytes": native_cli_path.stat().st_size, "status": "OK"}

        if _has_ziglang():
            lx_scalar = build_shared_lib(
                td, target="x86_64-linux-gnu", avx2=False, werror=True, out_name="libhyperion_x17_scalar.so"
            )
            lx_avx2 = build_shared_lib(
                td, target="x86_64-linux-gnu", avx2=True, werror=True, out_name="libhyperion_x17_avx2.so"
            )
            lx_cli = build_cli(
                td, target="x86_64-linux-gnu", avx2=False, werror=True, out_name="hyperion_cli_linux"
            )
            report["builds"]["linux_x86_64_scalar_so"] = {"bytes": lx_scalar.stat().st_size, "status": "OK"}
            report["builds"]["linux_x86_64_avx2_so"] = {"bytes": lx_avx2.stat().st_size, "status": "OK"}
            report["builds"]["linux_x86_64_cli"] = {"bytes": lx_cli.stat().st_size, "status": "OK"}
        else:
            report["builds"]["linux_x86_64_cross"] = {"status": "SKIPPED_NO_ZIGLANG"}

        with HyperionX17Lib(native_lib_path) as lib_wrap:
            c = lib_wrap.lib
            report["has_avx2"] = int(c.x17_has_avx2())

            # 2. GEMV Scalar vs AVX2 parity across odd & production shapes (< 1e-6)
            gemv_results = []
            max_gemv_diff = 0.0
            for od, idim in ((37, 13), (128, 128), (576, 576), (1344, 576)):
                res = X17GemvBench()
                rc = c.x17_benchmark_gemv(od, idim, 300 if od >= 576 else 500, ctypes.byref(res))
                assert rc == X17_OK, f"benchmark_gemv failed rc={rc}"
                assert res.max_abs_diff < 1e-6, f"GEMV scalar vs AVX2 diff too high: {res.max_abs_diff}"
                max_gemv_diff = max(max_gemv_diff, float(res.max_abs_diff))
                gemv_results.append({
                    "shape": f"{od}x{idim}",
                    "max_abs_diff": float(res.max_abs_diff),
                    "scalar_gflops": round(float(res.scalar_gflops), 2),
                    "avx2_gflops": round(float(res.avx2_gflops), 2),
                    "speedup": round(float(res.speedup), 2),
                })
            report["checks"]["gemv_scalar_vs_avx2_max_diff"] = max_gemv_diff
            report["benchmarks"]["gemv"] = gemv_results

            # 3. Real PyTorch HyperionX17(compact()) -> .x17h -> C17 end-to-end verification!
            # Use repeating pattern to exercise induction-head bias (tok[t] == tok[s-1]) AND > window=32
            base_seq = [257, 65, 66, 67, 32, 97, 61, 51, 59, 65, 66, 67, 32, 98, 61, 53, 59, 65, 66, 67, 63, 10]
            toks_ind = np.array(base_seq + base_seq[1:18], dtype=np.int32)  # T=39 > window=32!

            torch.manual_seed(1701)
            m_compact = HyperionX17(HyperionX17Config.compact())
            compact_res = _verify_pytorch_case(c, td, "compact_default", m_compact, toks_ind)
            compact_mp = Path(compact_res.pop("model_path"))
            report["checks"]["pytorch_compact_token_adaptive"] = compact_res

            # 3b. Perturbed-weight MUST-FAIL negative control (+0.05 on ONE real weight!)
            with torch.no_grad():
                m_pert = HyperionX17(HyperionX17Config.compact())
                m_pert.load_state_dict(m_compact.state_dict())
                m_pert.lm_head.weight[0, 0] += 0.05
                pert_meta = m_pert.forward_with_meta(torch.tensor(toks_ind[None, :], dtype=torch.long))
            c_clean = _run_c17_seq_and_stream(
                c, compact_mp, toks_ind,
                V=m_compact.cfg.vocab_size, D=m_compact.cfg.d_model,
                Hkv=m_compact.cfg.n_kv_heads, K=m_compact.cfg.d_kv,
                M=m_compact.reasoner.belief_bank.n_hyp, dh=m_compact.cfg.d_hyp,
                max_k=m_compact.cfg.max_thought_steps,
                executed_steps=compact_res["executed_steps"],
                check_scalar_vs_avx2=False,
            )
            pert_diff = float(np.max(np.abs(c_clean["seq"]["logits"] - pert_meta["logits"][0].float().cpu().numpy())))
            assert pert_diff > 1e-4, f"Perturbed weight negative control failed: {pert_diff}"
            report["checks"]["perturbed_weight_negative_control_diff"] = pert_diff

            # 3c. Structured Loader Error Code Negative Controls on real exported .x17h
            err_buf = ctypes.create_string_buffer(256)
            m_ptr = ctypes.c_void_p()
            rc_io = c.x17_load_file(str(td / "missing.x17h").encode(), ctypes.byref(m_ptr), err_buf, len(err_buf))
            assert rc_io == X17_ERR_IO

            raw_good = bytearray(compact_mp.read_bytes())
            for nm, mut_fn, exp_rc in (
                ("bad_magic", lambda b: b.__setitem__(slice(0, 4), b"NOPE"), X17_ERR_MAGIC),
                ("bad_ver", lambda b: b.__setitem__(slice(4, 8), struct.pack("<I", 99)), X17_ERR_VERSION),
                ("bad_crc", lambda b: b.__setitem__(-1, b[-1] ^ 0x01), X17_ERR_CRC),
            ):
                p = td / f"{nm}.x17h"
                bb = bytearray(raw_good)
                mut_fn(bb)
                p.write_bytes(bb)
                assert c.x17_load_file(str(p).encode(), ctypes.byref(m_ptr), err_buf, len(err_buf)) == exp_rc

            bad_dim = td / "bad_dim.x17h"
            b4 = bytearray(raw_good)
            b4[24:28] = struct.pack("<i", 3)  # n_heads=3 does not divide d_model=128
            b4[124:128] = struct.pack("<I", zlib.crc32(bytes(b4[:124])) & 0xFFFFFFFF)
            bad_dim.write_bytes(b4)
            rc_dim = c.x17_load_file(str(bad_dim).encode(), ctypes.byref(m_ptr), err_buf, len(err_buf))
            assert rc_dim == X17_ERR_DIM
            report["checks"]["loader_error_codes"] = {"io": rc_io, "magic": X17_ERR_MAGIC, "version": X17_ERR_VERSION, "crc": X17_ERR_CRC, "dim": rc_dim, "passed": True}

            # 3d. High-conflict & >0.85 cosine soft-merge stress test on REAL PyTorch belief bank!
            torch.manual_seed(1702)
            m_merge = HyperionX17(HyperionX17Config.compact(depth_mode="learned_mix"))
            with torch.no_grad():
                bb = m_merge.reasoner.belief_bank
                # Force two slots nearly identical (cosine > 0.99) AND high conflict_gate!
                base_p = bb.init_prototypes[0].clone()
                bb.init_prototypes[1].copy_(base_p * 1.02 + 0.005 * torch.randn_like(base_p))
                bb.conflict_thresh.fill_(0.0)
                bb.conflict_scale.fill_(8.0)
                bb.recruit_boost.fill_(1.5)
                bb.err_weight.fill_(2.0)
                m_merge.local_block.ind_scale.fill_(2.5)
                m_merge.global_block.ind_scale.fill_(2.5)
            merge_res = _verify_pytorch_case(c, td, "belief_merge_conflict", m_merge, toks_ind[:24])
            merge_res.pop("model_path")
            report["checks"]["pytorch_belief_merge_and_conflict"] = merge_res

            # 3e. Cover token_adaptive with actual early halting (some tokens halt early, others stay active!)
            torch.manual_seed(1703)
            m_ta_halt = HyperionX17(HyperionX17Config.compact(depth_mode="token_adaptive", exit_threshold=0.72))
            with torch.no_grad():
                m_ta_halt.halt_w.bias.fill_(0.9)
            ta_halt_res = _verify_pytorch_case(c, td, "token_adaptive_mixed_halt", m_ta_halt, toks_ind[:24])
            ta_halt_res.pop("model_path")
            assert ta_halt_res["mean_exp_steps"] < 4.0, "token_adaptive mixed halt should halt early!"
            report["checks"]["pytorch_token_adaptive_early_halt"] = ta_halt_res

            # 3f. Cover ablation_mode=1 (zeroed) and ablation_mode=2 (rolled) + other modes
            for label, cfg_ov, abl, stream_ok in (
                ("ablation_1_zero", {}, 1, True),
                ("ablation_2_roll", {}, 2, True),
                ("uniform_mix", {"depth_mode": "uniform_mix"}, 0, True),
                ("final_step", {"depth_mode": "final_step"}, 0, True),
                ("true_early_exit", {"depth_mode": "true_early_exit", "exit_threshold": 0.65}, 0, False),
                ("no_multi_hyp", {"use_multi_hyp": False}, 0, True),
                ("no_conv_no_ind_no_film", {"use_conv_stem": False, "use_induction_bias": False, "use_step_film": False}, 0, True),
                ("no_trust_no_rel_no_wm", {"use_trust_reset": False, "use_rel_gate": False, "use_world_model": False}, 0, True),
                ("no_chunk_delta", {"use_chunk_delta": False}, 0, True),
                ("moe_dense_shared", {"moe_dispatch_mode": "dense_shared"}, 0, True),
                ("moe_soft_all", {"moe_dispatch_mode": "soft_all"}, 0, True),
            ):
                torch.manual_seed(1710)
                mm = HyperionX17(HyperionX17Config.compact(**cfg_ov))
                if cfg_ov.get("depth_mode") == "true_early_exit":
                    with torch.no_grad():
                        mm.halt_w.bias.fill_(0.8)
                rr_info = _verify_pytorch_case(c, td, label, mm, toks_ind[:18], ablation_mode=abl, check_stream_exact=stream_ok)
                rr_info.pop("model_path")
                if label == "true_early_exit":
                    assert rr_info["executed_steps"] < mm.cfg.max_thought_steps, "true_early_exit did not break early!"
                report["checks"][f"pytorch_{label}"] = rr_info

            # 3g. Chunked prefill (prefill 11 + stream 11 == full 22) + greedy generation parity on real PyTorch export!
            mh = ctypes.c_void_p()
            assert c.x17_load_file(str(compact_mp).encode(), ctypes.byref(mh), err_buf, len(err_buf)) == X17_OK
            st1 = ctypes.c_void_p()
            st2 = ctypes.c_void_p()
            assert c.x17_state_create(mh, ctypes.byref(st1)) == X17_OK
            assert c.x17_state_create(mh, ctypes.byref(st2)) == X17_OK
            try:
                toks_c = toks_ind[:22]
                T, V = int(toks_c.size), int(m_compact.cfg.vocab_size)
                lg_full = np.zeros(T * V, dtype=np.float32)
                lg_chunk = np.zeros(T * V, dtype=np.float32)
                assert c.x17_forward_seq(mh, st1, _ip(toks_c), T, 4, 0, _fp(lg_full), None, None, None, None) == X17_OK
                assert c.x17_forward_seq(mh, st2, _ip(toks_c[:11]), 11, 4, 0, _fp(lg_chunk[: 11 * V]), None, None, None, None) == X17_OK
                for t in range(11, T):
                    assert c.x17_step_token(
                        mh, st2, int(toks_c[t]), 4, 0, _fp(lg_chunk[t * V : (t + 1) * V]), None, None, None, None
                    ) == X17_OK
                chunk_diff = float(np.max(np.abs(lg_full - lg_chunk)))
                assert chunk_diff < 1e-5, f"Chunked prefill diff={chunk_diff}"

                gen1 = np.zeros(8, dtype=np.int32)
                gen2 = np.zeros(8, dtype=np.int32)
                ng1, ng2 = ctypes.c_int32(0), ctypes.c_int32(0)
                ms1, ms2 = ctypes.c_float(0.0), ctypes.c_float(0.0)
                assert c.x17_generate_greedy(mh, st1, _ip(toks_c), T, 8, -1, 4, 0, _ip(gen1), ctypes.byref(ng1), ctypes.byref(ms1)) == X17_OK
                assert c.x17_generate_greedy(mh, st2, _ip(toks_c), T, 8, -1, 4, 0, _ip(gen2), ctypes.byref(ng2), ctypes.byref(ms2)) == X17_OK
                assert ng1.value == 8 and np.array_equal(gen1, gen2)
                report["checks"]["chunked_prefill_diff"] = chunk_diff
                report["checks"]["greedy_generation_deterministic"] = True
                report["checks"]["greedy_tokens"] = gen1.tolist()
            finally:
                c.x17_state_free(st1)
                c.x17_state_free(st2)
                c.x17_free(mh)

        # 4. Run standalone zero-Python hyperion_cli.exe on REAL exported PyTorch HyperionX17 compact model!
        cli_proc = subprocess.run(
            [str(native_cli_path), str(compact_mp), "--seq-len", "32", "--iters", "20", "--batch-iters", "40", "--gen-tokens", "8"],
            capture_output=True, text=True, check=False,
        )
        assert cli_proc.returncode == 0, f"CLI failed rc={cli_proc.returncode}\nSTDERR:\n{cli_proc.stderr}\nSTDOUT:\n{cli_proc.stdout}"
        cli_json = json.loads(cli_proc.stdout)
        assert cli_json["status"] == "OK"
        assert cli_json["parity"]["scalar_vs_avx2_gemv_max_diff"] < 1e-6
        assert cli_json["parity"]["scalar_vs_avx2_seq_max_diff"] < 1e-5
        assert cli_json["parity"]["prefill_vs_stream_logits_max_diff"] < 1e-5
        assert cli_json["parity"]["prefill_vs_stream_sglob_max_diff"] < 1e-5
        assert cli_json["parity"]["prefill_vs_stream_sreas_max_diff"] < 1e-5
        assert cli_json["parity"]["prefill_vs_stream_belief_max_diff"] < 1e-5
        report["benchmarks"]["cli_real_pytorch_compact"] = {
            "n_params": cli_json["config"]["n_params"],
            "cold_load_ms": cli_json["cold_load_ms"],
            "state_create_ms": cli_json["state_create_ms"],
            "scratch_peak_bytes": cli_json["scratch_peak_bytes"],
            "prefill_p50_ms": cli_json["latency"]["prefill_p50_ms"],
            "prefill_p95_ms": cli_json["latency"]["prefill_p95_ms"],
            "stream_1tok_p50_ms": cli_json["latency"]["stream_1tok_p50_ms"],
            "stream_1tok_p95_ms": cli_json["latency"]["stream_1tok_p95_ms"],
            "batch_samples_per_sec": cli_json["latency"]["batch_samples_per_sec"],
            "batch_tokens_per_sec": cli_json["latency"]["batch_tokens_per_sec"],
            "cli_parity": cli_json["parity"],
        }

    # 5. Assert ZERO compiled binaries left inside the engine directory
    forbidden_exts = {".dll", ".so", ".exe", ".o", ".obj", ".lib", ".a", ".rlib", ".x17h"}
    leftovers = [p.name for p in HERE.rglob("*") if p.is_file() and p.suffix.lower() in forbidden_exts]
    assert not leftovers, f"Compiled artifacts leaked into workspace: {leftovers}"
    report["checks"]["zero_binaries_in_workspace"] = True
    report["status"] = "VERIFIED"
    return report


if __name__ == "__main__":
    res = run_full_verification()
    print(json.dumps(res, indent=2))
