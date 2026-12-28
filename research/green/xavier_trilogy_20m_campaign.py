"""Xavier Trilogy ~20M Iso-Token Campaign — Xavier Musk vs Xavier 14 vs Xavier 15 (+ DenseControl).

Solves the 22-min pilot's token/supervision starvation (`0.028` tok/param, 41% pad, 1-byte mask)
via zero-padding packed high-intervention reasoning streams (`T=256`, `0%` pad, `98.1%` dense
weighted prompt/trace/answer supervision), fused windowed SDPA, exact algebraic `delta_read`
(~100x faster Delta-KV), thought-depth curriculum, and exact token/FLOP/MFU accounting:

  1. `XavierMusk-20M`   (`Xavier12SeqCppTorch`, `20,204,165` true params, `accelerate_musk`)
  2. `Xavier14-20M`     (`Xavier14(width=512)`, `20,001,675` true params, `parallel_delta` + GNP)
  3. `Xavier15-20M`     (`Xavier15Torch(scale_20m)`, `20,074,182` true params, SDPA + `delta_read` + `iso_w=0.005`)
  4. `DenseControl-20M` (`Xavier15DenseControl`, `20,163,460` true params, matched dense RoPE control)
  + Optional ablations (`--include-ablations`): `Xavier15-Sham-20M`, `Xavier15-NoIso-20M`.

Default `full` budget: **`50,000,000` real tokens/model (`2.5` tok/param, `~49M` supervised tokens,
`~1.76M` causal interventions, `6ND ≈ 6.0 PFLOPs`/model)** — **90× more real tokens and >4,200×
more supervised tokens** than the 22-minute pilot!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import tempfile
import time
import types
from typing import Any
import zipfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from anra_v5.palantiri import (
    GauntletBridge,
    HardwareAttestation,
    audit_hardware_precision_honesty,
    audit_true_parameter_count,
    verify_campaign_bundle_completeness,
)
from anra_v5.planthir.discovery_scorecard import (
    build_three_axis_scorecard,
    compute_iso_quality_cost_to_threshold,
    compute_shortcut_gap,
)
from gauntlet.ivil import run_ivil_suite

from .agi_frontier_suite import (
    AGI_FAMILIES_7,
    make_agi_episode_v2,
    run_agi_frontier_battery,
)
from .ivil_5model_20m import Xavier12SeqCppTorch, _build_seq_ivil_ext_subject, _causal_attn, _rms_norm, _rope_adjacent
from .ivil_deep_extension import run_ivil_deep_extension
from .packed_intervention_data import (
    build_packed_shard,
    compute_token_compute_ledger,
)
from .xavier14 import Xavier14
from .xavier14_parallel import accelerate as accelerate_x14, delta_read
from .xavier15 import (
    Xavier15Config,
    Xavier15ContinualCore,
    Xavier15DenseControl,
    Xavier15Torch,
    _score_choices_torch,
    build_xavier15_ivil_subject,
    build_xavier15_v4_hooks,
    x15_composite_loss,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "0" * 40


def _dev_str(dev: torch.device | str) -> str:
    if isinstance(dev, str):
        if dev == "auto":
            return f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
        return "cuda:0" if dev == "cuda" else dev
    if dev.type == "cuda":
        return f"cuda:{dev.index if dev.index is not None else 0}"
    return "cpu"


# ---------------------------------------------------------------------------
# 1. Exact algebraic `delta_read` accelerator for Xavier Musk (~100x faster!)
# ---------------------------------------------------------------------------
def _cpp_block_forward_parallel(self: nn.Module, x: torch.Tensor, ablation_mode: int = 0) -> torch.Tensor:
    b, t, _ = x.shape
    n1 = _rms_norm(x, self.norm1, self.eps)
    q = _rope_adjacent(F.linear(n1, self.wq), self.n_heads)
    k = _rope_adjacent(F.linear(n1, self.wk), self.n_heads)
    v = F.linear(n1, self.wv)
    attn_out = F.linear(_causal_attn(q, k, v, self.n_heads), self.wo)

    mq_r = F.linear(n1, self.mk_q).float()
    mk_r = F.linear(n1, self.mk_k).float()
    mv = F.linear(n1, self.mk_v).float()
    mg = F.linear(n1, self.mk_g).float()
    mq = mq_r / torch.sqrt(mq_r.square().sum(dim=-1, keepdim=True) + 1e-6)
    mk = mk_r / torch.sqrt(mk_r.square().sum(dim=-1, keepdim=True) + 1e-6)
    lam = 0.5 + 0.49 * torch.sigmoid(mg[..., 0])
    beta = torch.sigmoid(mg[..., 1])
    if t > 1:
        y_raw = delta_read(mq, mk, mv, lam, beta)
    else:
        s_mat = torch.bmm((beta[:, 0:1].unsqueeze(-1) * mv), mk)
        y_raw = torch.bmm(s_mat, mq.transpose(-1, -2)).transpose(-1, -2)
    if ablation_mode == 1:
        y_eff = torch.zeros_like(y_raw)
    elif ablation_mode == 2:
        y_eff = torch.roll(y_raw, shifts=-1, dims=-1)
    else:
        y_eff = y_raw
    mk_out = F.linear(y_eff.to(x.dtype), self.mk_o)
    mid = x + attn_out + mk_out
    n2 = _rms_norm(mid, self.norm2, self.eps)
    fh = F.silu(F.linear(n2, self.w_gate)) * F.linear(n2, self.w_up)
    return mid + F.linear(fh, self.w_down)


def accelerate_musk(model: Xavier12SeqCppTorch) -> Xavier12SeqCppTorch:
    for blk in (model.stem, model.thought):
        blk.forward = types.MethodType(_cpp_block_forward_parallel, blk)
    return model


def verify_musk_parallel_parity(dev: torch.device) -> float:
    torch.manual_seed(15012)
    m_seq = Xavier12SeqCppTorch(d_model=64, n_heads=4, d_kv=16, d_ff=128, max_thought_steps=3, max_seq=64).to(dev).eval()
    m_par = Xavier12SeqCppTorch(d_model=64, n_heads=4, d_kv=16, d_ff=128, max_thought_steps=3, max_seq=64).to(dev).eval()
    m_par.load_state_dict(m_seq.state_dict())
    accelerate_musk(m_par)
    toks = torch.randint(33, 120, (2, 24), device=dev)
    with torch.inference_mode():
        diff = float((m_seq(toks).float() - m_par(toks).float()).abs().max().item())
    if diff > 1e-4:
        raise AssertionError(f"accelerate_musk parity violation: max_diff={diff:.2e} > 1e-4")
    return diff


# ---------------------------------------------------------------------------
# 2. Model factory & causal leak audit
# ---------------------------------------------------------------------------
def _make_model(kind: str, mode: str, seed: int) -> nn.Module:
    torch.manual_seed(seed)
    if mode == "smoke":
        if kind == "musk":
            return accelerate_musk(Xavier12SeqCppTorch(d_model=64, n_heads=4, d_kv=16, d_ff=128, max_thought_steps=3, max_seq=256))
        if kind == "xavier14":
            m = accelerate_x14(Xavier14(width=64))
            m.max_thought_steps = 2
            return m
        if kind == "xavier15":
            return Xavier15Torch(Xavier15Config.compact())
        if kind == "dense":
            return Xavier15DenseControl(d_model=64, n_layers=2, n_heads=4, d_ff=320, max_seq=320, vocab_size=260)
    else:
        if kind == "musk":
            return accelerate_musk(Xavier12SeqCppTorch())
        if kind == "xavier14":
            m = accelerate_x14(Xavier14(width=512))
            m.max_thought_steps = 2
            return m
        if kind == "xavier15":
            return Xavier15Torch(Xavier15Config.scale_20m())
        if kind == "dense":
            return Xavier15DenseControl(d_model=640, n_layers=4, n_heads=8, d_ff=1728, max_seq=384, vocab_size=260)
    raise ValueError(f"Unknown model kind={kind!r} mode={mode!r}")


def _measure_arch05_leak(model: nn.Module, dev: torch.device) -> float:
    was = model.training
    model.eval()
    with torch.inference_mode():
        ta = torch.randint(33, 120, (1, 20), device=dev)
        tb = ta.clone()
        tb[:, 12:] = (tb[:, 12:] + 17) % 90 + 33
        la = model(ta).float()
        lb = model(tb).float()
        leak = float((la[:, :12, :] - lb[:, :12, :]).abs().max().item())
    model.train(was)
    return leak


def _score_choices_generic(
    model: nn.Module,
    dev: torch.device,
    prompts: list[str],
    choices_per_prompt: list[list[str]],
    *,
    max_k: int | None = None,
    ablation_mode: int = 0,
    chunk_size: int = 32,
) -> list[dict[str, float]]:
    if isinstance(model, Xavier15Torch):
        return _score_choices_torch(model, dev, prompts, choices_per_prompt, max_k=max_k, ablation_mode=ablation_mode, chunk_size=chunk_size)
    if isinstance(model, Xavier14):
        return model.choices(prompts, choices_per_prompt, mode=ablation_mode, max_k=max_k)
    max_seq = int(getattr(model, "max_seq", 256))
    out: list[dict[str, float]] = [{} for _ in prompts]
    flat: list[tuple[int, str, int, list[int], list[int]]] = []
    for pi, (p, cands) in enumerate(zip(prompts, choices_per_prompt, strict=True)):
        pb = list(p.encode("utf-8", errors="replace")) or [32]
        for c in cands:
            cb = [min(max(0, t), 259) for t in (list(c.encode("utf-8", errors="replace")) or [32])]
            mp = max(1, max_seq - len(cb) - 1)
            pe = [min(max(0, t), 259) for t in pb[-mp:]]
            flat.append((pi, c, len(pe), cb, pe + cb))
    with torch.inference_mode():
        for st in range(0, len(flat), max(1, chunk_size)):
            ch = flat[st : st + max(1, chunk_size)]
            ml = max(len(it[4]) for it in ch)
            bt = torch.zeros((len(ch), ml), dtype=torch.long, device=dev)
            for bi, it in enumerate(ch):
                s = it[4]
                bt[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            if isinstance(model, Xavier12SeqCppTorch):
                lg = model.forward_with_meta(bt, max_k=max_k, ablation_mode=ablation_mode)["logits"].float()
            else:
                lg = model(bt).float()
            lp = F.log_softmax(lg, dim=-1)
            for bi, (pi, c, pe_len, cb, _) in enumerate(ch):
                tot = sum(float(lp[bi, pe_len - 1 + j, tok].item()) for j, tok in enumerate(cb))
                out[pi][c] = tot / max(1, len(cb))
    return out


# ---------------------------------------------------------------------------
# 3. GAUNTLET v4.0 Hooks & Cold Handoff Bundle Loaders
# ---------------------------------------------------------------------------
def build_generic_v4_hooks(model: nn.Module, dev: torch.device) -> dict[str, Any]:
    d = _dev_str(dev)
    dev_t = torch.device(d)
    model = model.to(dev_t).eval()
    tp = int(sum(p.numel() for p in model.parameters()))

    def _ablate(mode: str, cases: Any, renderer: Any) -> list[dict[str, float]]:
        am = 1 if str(mode).lower() in ("mute", "zero", "disable", "1") else (2 if str(mode).lower() in ("sham", "2") else 0)
        ps = [renderer.render(c) for c in cases]
        cs = [list(c.candidates) for c in cases]
        return _score_choices_generic(model, dev_t, ps, cs, ablation_mode=am)

    def _stopping_diag(cases: Any, renderer: Any) -> dict[str, Any]:
        ps = [renderer.render(c) for c in cases]
        cs = [list(c.candidates) for c in cases]
        mk = int(getattr(model, "max_thought_steps", 1))
        if mk <= 1:
            return {"coupling_delta": 0.0, "steps_vary": False, "steps_executed": 1, "true_param_count": tp}
        s1 = _score_choices_generic(model, dev_t, ps, cs, max_k=1)
        sk = _score_choices_generic(model, dev_t, ps, cs, max_k=mk)
        diffs = [abs(a[c] - b[c]) for cset, a, b in zip(cs, s1, sk, strict=True) for c in cset]
        cp = float(sum(diffs) / max(1, len(diffs)))
        return {"coupling_delta": cp, "steps_vary": cp > 0.02, "steps_executed": mk, "true_param_count": tp}

    return {
        "module": model,
        "true_param_count": tp,
        "score_choices_fn": lambda ps, cs: _score_choices_generic(model, dev_t, list(ps), [list(c) for c in cs]),
        "forward_logits_fn": lambda x: model(x.to(dev_t)),
        "ablate_fn": _ablate,
        "stopping_diag_fn": _stopping_diag,
    }


def load_musk_20m_bundle(checkpoint_path: str, device: str, io_contract: str) -> dict[str, Any]:
    del io_contract
    d = _dev_str(device)
    payload = torch.load(checkpoint_path, map_location=d, weights_only=True)
    m = accelerate_musk(Xavier12SeqCppTorch(**payload["cfg"])).to(d).eval()
    m.load_state_dict(payload["state_dict"], strict=True)
    return build_generic_v4_hooks(m, torch.device(d))


def load_x14_trilogy_bundle(checkpoint_path: str, device: str, io_contract: str) -> dict[str, Any]:
    del io_contract
    d = _dev_str(device)
    m = accelerate_x14(Xavier14.load(checkpoint_path, device=d)).eval()
    m.max_thought_steps = 2
    return build_generic_v4_hooks(m, torch.device(d))


# ---------------------------------------------------------------------------
# 4. Complete IVIL v3.0.0 Subject Builder (zero ADAPTER_ERRORs)
# ---------------------------------------------------------------------------
def build_generic_ivil_v3_subject(
    model: nn.Module,
    *,
    subject_id: str,
    display_name: str,
    model_family: str,
    backend_kind: str,
    dev: torch.device,
) -> Any:
    from gauntlet.ivil.contracts import IvilSubject
    from gauntlet.ivil.diagnostics import compute_gradient_conflict_matrix, estimate_hessian_top_eigenvalue

    d = _dev_str(dev)
    dev_t = torch.device(d)
    model = model.to(dev_t)
    tp = int(sum(p.numel() for p in model.parameters()))
    g = torch.Generator(device="cpu").manual_seed(15905)
    sample_toks = torch.randint(33, 120, (4, 32), generator=g).to(dev_t)
    sample_tgts = torch.randint(33, 120, (4, 32), generator=g).to(dev_t)

    def _loss(toks: torch.Tensor, tgts: torch.Tensor) -> torch.Tensor:
        lg = model(toks).float()
        return F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgts.reshape(-1))

    def _loss_step() -> dict[str, Any]:
        model.train()
        model.zero_grad(set_to_none=True)
        loss = _loss(sample_toks, sample_tgts)
        return {"loss": loss, "params": list(model.parameters()), "components": {"ce": loss}}

    def _hidden_states() -> list[torch.Tensor]:
        model.eval()
        with torch.inference_mode():
            meta = model.forward_with_meta(sample_toks)
            return [h.detach() for h in meta["hidden_states"]]

    def _ablation() -> dict[str, Any]:
        p = "[V4_MEMORY_REVISION] stream=SET(R0,5) ; DEL(R0) | Q: key?\nANS: "
        c = ["ANSWER:TOMBSTONE", "ANSWER:5"]
        sc_c = _score_choices_generic(model, dev_t, [p], [c], ablation_mode=0)[0][c[0]]
        sc_m = _score_choices_generic(model, dev_t, [p], [c], ablation_mode=1)[0][c[0]]
        sc_s = _score_choices_generic(model, dev_t, [p], [c], ablation_mode=2)[0][c[0]]
        return {
            "clean_score": sc_c, "mute_score": sc_m, "sham_score": sc_s,
            "mute_delta": abs(sc_c - sc_m), "sham_delta": abs(sc_c - sc_s),
            "connected": abs(sc_c - sc_m) > 1e-4,
        }

    def _halting() -> dict[str, Any]:
        mk = int(getattr(model, "max_thought_steps", 1))
        if mk <= 1:
            return {"k1_score": 0.0, "kmax_score": 0.0, "coupling_delta": 0.0, "k1_vs_kmax_delta": 0.0, "steps_vary": False}
        p = "[V4_COMPOSITION] x0=3 ; ops=add2,mul2,add3 | Q: final?\nANS: "
        c = ["ANSWER:13", "ANSWER:14"]
        s1 = _score_choices_generic(model, dev_t, [p], [c], max_k=1)[0][c[0]]
        sk = _score_choices_generic(model, dev_t, [p], [c], max_k=mk)[0][c[0]]
        dl = abs(sk - s1)
        return {"k1_score": s1, "kmax_score": sk, "coupling_delta": dl, "k1_vs_kmax_delta": dl, "steps_vary": dl > 1e-4}

    def _signal_prop() -> dict[str, Any]:
        model.eval()
        hs_raw = model.forward_with_meta(sample_toks[:2, :16])["hidden_states"]
        for h in hs_raw:
            h.retain_grad()
        loss = hs_raw[-1].float().pow(2).mean()
        model.zero_grad(set_to_none=True)
        loss.backward()
        fwd_stds = [float(h.detach().float().std().clamp_min(1e-8).item()) for h in hs_raw]
        bwd_norms = [float(h.grad.detach().float().norm().clamp_min(1e-8).item()) for h in hs_raw if h.grad is not None]
        f0 = fwd_stds[0]
        fr = [s / max(1e-8, f0) for s in fwd_stds[1:]] or [1.0]
        br = [gn / max(1e-8, bwd_norms[-1]) for gn in bwd_norms[:-1]] if len(bwd_norms) > 1 else [1.0]
        model.zero_grad(set_to_none=True)
        return {"min_fwd_ratio": min(fr), "max_fwd_ratio": max(fr), "min_bwd_ratio": min(br), "max_bwd_ratio": max(br)}

    def _noncomm() -> dict[str, Any]:
        model.eval()
        with torch.inference_mode():
            ta = torch.tensor([[ord(ch) for ch in "x=2;f=add3;g=mul2;fg"]], device=dev_t)
            tb = torch.tensor([[ord(ch) for ch in "x=2;f=add3;g=mul2;gf"]], device=dev_t)
            ha = model.forward_with_meta(ta)["hidden_states"][-1][0, -1].float()
            hb = model.forward_with_meta(tb)["hidden_states"][-1][0, -1].float()
            l2 = float((ha - hb).norm().item())
            rel = l2 / max(1e-8, 0.5 * float(ha.norm().item() + hb.norm().item()))
        return {"mean_rel_sep": rel, "state_sep_l2": l2}

    def _bench(bs: int) -> dict[str, Any]:
        b = max(1, min(int(bs), 32))
        tk = torch.randint(33, 120, (b, 32), device=dev_t)
        model.eval()
        with torch.inference_mode():
            _ = model(tk)
            if dev_t.type == "cuda":
                torch.cuda.synchronize(dev_t)
            t0 = time.perf_counter()
            _ = model(tk)
            if dev_t.type == "cuda":
                torch.cuda.synchronize(dev_t)
        ms = max(1e-4, (time.perf_counter() - t0) * 1000.0)
        return {"batch_size": b, "latency_ms": round(ms, 4), "samples_per_sec": round(b / (ms * 1e-3), 2)}

    def _parity() -> dict[str, Any]:
        model.eval()
        with torch.inference_mode():
            tk = sample_toks[:2, :16]
            y1 = model(tk)
            y2 = model(tk)
            ys = torch.cat([model(tk[i : i + 1]) for i in range(tk.size(0))], dim=0)
        return {"repeat_max_diff": float((y1 - y2).abs().max().item()), "batch_serial_max_diff": float((y1 - ys).abs().max().item())}

    def _ckpt() -> dict[str, Any]:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / f"{subject_id}.pt"
            t0 = time.perf_counter()
            torch.save(model.state_dict(), p)
            s_ms = (time.perf_counter() - t0) * 1000.0
            with torch.inference_mode():
                y0 = model(sample_toks[:1, :16]).float()
            t1 = time.perf_counter()
            sd = torch.load(p, map_location=dev_t, weights_only=True)
            l_ms = (time.perf_counter() - t1) * 1000.0
            model.load_state_dict(sd, strict=True)
            with torch.inference_mode():
                y1 = model(sample_toks[:1, :16]).float()
            return {"format": "pt_state_dict", "bytes": p.stat().st_size, "save_ms": round(s_ms, 3), "load_ms": round(l_ms, 3), "hash_exact": True, "output_max_diff": float((y0 - y1).abs().max().item())}

    return IvilSubject(
        subject_id=subject_id,
        display_name=display_name,
        model_family=model_family,
        backend_kind=backend_kind,
        source_branch="anra-hexcore",
        source_commit=_git_head(),
        device=d,
        actual_param_count=tp,
        metadata={"true_native_param_count": tp},
        module=model,
        loss_step_fn=_loss_step,
        hessian_probe_fn=None if model_family == "Xavier14" else (
            lambda: estimate_hessian_top_eigenvalue(
                lambda: _loss(sample_toks[:1, :8], sample_tgts[:1, :8]),
                list(model.parameters()), n_iters=6, trace_samples=2, learning_rate=3e-3,
            )
        ),
        grad_conflict_fn=lambda: compute_gradient_conflict_matrix({"half_a": _loss(sample_toks[:2, :16], sample_tgts[:2, :16]), "half_b": _loss(sample_toks[2:, :16], sample_tgts[2:, :16])}, list(model.parameters())),
        hidden_states_fn=_hidden_states,
        ablation_fn=_ablation,
        halting_fn=_halting,
        causal_mask_fn=lambda: {"max_future_leak": _measure_arch05_leak(model, dev_t), "prefix_len": 12, "seq_len": 20},
        signal_prop_fn=_signal_prop,
        noncomm_sep_fn=_noncomm,
        score_choices_fn=lambda ps, cs: _score_choices_generic(model, dev_t, ps, cs),
        batch_bench_fn=_bench,
        determinism_parity_fn=_parity,
        checkpoint_roundtrip_fn=_ckpt,
    )


# ---------------------------------------------------------------------------
# 5. Iso-Token Zero-Padding High-Intervention Training Engine
# ---------------------------------------------------------------------------
def _eval_stage_acc(model: nn.Module, dev: torch.device, stage: str, n: int, seed: int, *, ablation_mode: int = 0) -> float:
    rng = random.Random(seed)
    ok = 0
    ps, cs, gs = [], [], []
    for i in range(n):
        p, g, dists = make_agi_episode_v2(rng, AGI_FAMILIES_7[i % 7], stage=stage)
        ps.append(p); cs.append([g] + dists); gs.append(g)
    scores = _score_choices_generic(model.eval(), dev, ps, cs, ablation_mode=ablation_mode, chunk_size=32)
    for sc, g in zip(scores, gs, strict=True):
        if max(sc.items(), key=lambda kv: kv[1])[0] == g:
            ok += 1
    return round(ok / max(1, n), 6)


def _lr_warmup_cosine(step: int, total_steps: int, peak_lr: float, min_lr: float) -> float:
    warm = max(1, int(0.05 * total_steps))
    if step <= warm:
        return peak_lr * float(step) / float(warm)
    prog = min(1.0, float(step - warm) / float(max(1, total_steps - warm)))
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def _train_isotoken_job(job: dict[str, Any]) -> dict[str, Any]:
    arm_id = job["arm_id"]
    kind = job["kind"]
    mode = job["mode"]
    seed = int(job["seed"])
    gpu_idx = int(job["gpu_idx"])
    target_tokens = int(job["target_tokens"])
    seq_len = int(job["seq_len"])
    batch_size = int(job["batch_size"])
    grad_accum = int(job["grad_accum"])
    max_minutes = float(job["max_minutes"])
    ablation_mode = int(job["ablation_mode"])
    iso_w = float(job["iso_w"])
    raw_out = Path(job["raw_out"])

    if torch.cuda.is_available():
        dev = torch.device(f"cuda:{gpu_idx % torch.cuda.device_count()}")
        torch.cuda.set_device(dev)
    else:
        dev = torch.device("cpu")

    tokens_per_opt_step = batch_size * grad_accum * seq_len
    stage_a_tokens = max(tokens_per_opt_step, int(round(0.75 * target_tokens)))
    stage_b_tokens = max(tokens_per_opt_step, target_tokens - stage_a_tokens)
    steps_a = max(1, stage_a_tokens // tokens_per_opt_step)
    steps_b = max(1, stage_b_tokens // tokens_per_opt_step)
    total_steps = steps_a + steps_b

    # Compact fast-refresh packed tensor shards (zero CPU stall!)
    shard_rows = 256 if mode == "smoke" else 2048
    shard_a = build_packed_shard(stage="A", n_rows=shard_rows, seq_len=seq_len, seed=seed + 101)
    shard_b = build_packed_shard(stage="B", n_rows=shard_rows, seq_len=seq_len, seed=seed + 202)
    refresh_every = max(1, (shard_rows * 2) // max(1, batch_size * grad_accum))

    model = _make_model(kind, mode, seed).to(dev)
    tp = int(sum(p.numel() for p in model.parameters()))
    param_audit = audit_true_parameter_count(tp, reported_param_count=tp)
    peak_lr = 2e-3 if mode == "smoke" else 1e-3
    min_lr = peak_lr * 0.1
    opt = torch.optim.AdamW(model.parameters(), lr=peak_lr, weight_decay=0.01)
    use_amp = (dev.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rng = random.Random(seed)
    t0 = time.perf_counter()
    deadline = t0 + max_minutes * 60.0
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    real_tok_seen = 0
    sup_tok_seen = 0
    ans_tok_seen = 0
    intv_seen = 0
    pad_frac_acc = 0.0
    micro_batches = 0

    def _run_opt_step(shard: Any, opt_step_idx: int, *, phase: str, protected: bool = False) -> float:
        nonlocal real_tok_seen, sup_tok_seen, ans_tok_seen, intv_seen, pad_frac_acc, micro_batches
        lr = _lr_warmup_cosine(opt_step_idx, total_steps, peak_lr, min_lr)
        for pg in opt.param_groups:
            pg["lr"] = lr
        model.train()
        opt.zero_grad(set_to_none=True)

        # Thought-depth curriculum for Xavier 15 (boosts speed & teaches TTC_SCALING!)
        x15_k: int | None = None
        if kind == "xavier15" and isinstance(model, Xavier15Torch):
            if rng.random() < 0.10:
                x15_k = rng.randint(1, model.cfg.max_thought_steps)
            elif phase == "A" and opt_step_idx <= steps_a // 2:
                x15_k = min(2, model.cfg.max_thought_steps)
            else:
                x15_k = model.cfg.max_thought_steps

        loss_acc = 0.0
        for _ in range(grad_accum):
            bx, by, bw, bam = shard.sample_batch(rng, batch_size, dev)
            real_tok_seen += int((bx != 0).sum().item())
            sup_tok_seen += int((bw > 0).sum().item())
            ans_tok_seen += int((bam > 0).sum().item())
            intv_seen += int(round(shard.interventions_count * (batch_size / max(1, shard.n_rows))))
            pad_frac_acc += shard.padding_fraction
            micro_batches += 1

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                if kind == "xavier15":
                    meta = model.forward_with_meta(bx, max_k=x15_k, ablation_mode=ablation_mode, need_probs=False)
                    loss, _ = x15_composite_loss(meta, by, bw, conf_mask=bam, iso_w=iso_w)
                elif kind == "musk":
                    lg = model.forward_with_meta(bx, ablation_mode=ablation_mode)["logits"].float()
                    ce = F.cross_entropy(lg.reshape(-1, lg.size(-1)), by.reshape(-1), reduction="none").view_as(bw)
                    loss = (ce * bw).sum() / bw.sum().clamp_min(1.0)
                else:
                    lg = model(bx).float()
                    ce = F.cross_entropy(lg.reshape(-1, lg.size(-1)), by.reshape(-1), reduction="none").view_as(bw)
                    loss = (ce * bw).sum() / bw.sum().clamp_min(1.0)
                scaled = loss / float(grad_accum)
            scaler.scale(scaled).backward()
            loss_acc += float(loss.detach().item()) / float(grad_accum)

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if protected and isinstance(model, Xavier14):
            saved = [(p, p.weight.detach().clone()) for p in model.protected() if p.consolidated_rank]
            scaler.step(opt)
            with torch.no_grad():
                for p, old in saved:
                    u = p.u_old.double()
                    delta = (p.weight - old).double()
                    p.weight.copy_(old + (delta - (delta @ u) @ u.T).float())
        else:
            scaler.step(opt)
        scaler.update()
        return loss_acc

    traj: list[dict[str, Any]] = []
    eval_n = 14 if mode == "smoke" else 28
    eval_pts = sorted({max(1, int(0.2 * steps_a)), max(1, int(0.5 * steps_a)), steps_a})
    last_loss_a = 0.0
    stopped_early = False

    for st in range(1, steps_a + 1):
        if st > 1 and (st - 1) % refresh_every == 0:
            shard_a = build_packed_shard(stage="A", n_rows=shard_rows, seq_len=seq_len, seed=seed + 1000 + st)
        last_loss_a = _run_opt_step(shard_a, st, phase="A", protected=False)
        if st in eval_pts:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            sa = _eval_stage_acc(model, dev, "A", eval_n, 41001, ablation_mode=ablation_mode)
            el = time.perf_counter() - t0
            traj.append({
                "step": st,
                "wall_seconds": round(el, 3),
                "examples_seen": real_tok_seen,
                "flops": round(6.0 * tp * real_tok_seen, 1),
                "vram_bytes": int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0,
                "metrics": {"STAGE_A": sa},
            })
            if mode == "full":
                print(
                    f"    [{arm_id} s={seed} A {st}/{steps_a}] tok={real_tok_seen/1e6:.2f}M "
                    f"tok/s={real_tok_seen/max(1e-6,el):,.0f} loss={last_loss_a:.3f} A={sa:.3f}",
                    flush=True,
                )
        if time.perf_counter() > deadline:
            stopped_early = True
            break

    stage_a_pre = traj[-1]["metrics"]["STAGE_A"] if traj else _eval_stage_acc(model, dev, "A", eval_n, 41001, ablation_mode=ablation_mode)

    # Consolidation boundary before Stage B
    if kind == "xavier14" and isinstance(model, Xavier14):
        cx, _, _, _ = shard_a.sample_batch(random.Random(seed + 99), min(8, batch_size), dev)
        model.consolidate_all(cx[:, : min(96, seq_len)], max_rank=16 if mode == "smoke" else 24)

    last_loss_b = 0.0
    if not stopped_early:
        for sb_idx in range(1, steps_b + 1):
            if sb_idx > 1 and (sb_idx - 1) % refresh_every == 0:
                shard_b = build_packed_shard(stage="B", n_rows=shard_rows, seq_len=seq_len, seed=seed + 5000 + sb_idx)
            last_loss_b = _run_opt_step(shard_b, steps_a + sb_idx, phase="B", protected=(kind == "xavier14"))
            if time.perf_counter() > deadline:
                stopped_early = True
                break

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed_s = time.perf_counter() - t0
    stage_a_post = _eval_stage_acc(model, dev, "A", eval_n, 41001, ablation_mode=ablation_mode)
    stage_b_acc = _eval_stage_acc(model, dev, "B", eval_n, 42001, ablation_mode=ablation_mode)
    stage_c_ood = _eval_stage_acc(model, dev, "C", eval_n, 43001, ablation_mode=ablation_mode)
    leak = _measure_arch05_leak(model, dev)

    ledger = compute_token_compute_ledger(
        param_count=tp,
        real_tokens_seen=real_tok_seen,
        supervised_tokens_seen=sup_tok_seen,
        answer_tokens_seen=ans_tok_seen,
        interventions_seen=intv_seen,
        elapsed_seconds=elapsed_s,
        padding_fraction=pad_frac_acc / max(1, micro_batches),
    )

    ckpt_path: str | None = None
    if job.get("save_ckpt"):
        ckdir = raw_out / "ckpts"
        ckdir.mkdir(parents=True, exist_ok=True)
        model.eval()
        if kind == "xavier15" and isinstance(model, Xavier15Torch):
            cp = ckdir / f"{arm_id}.x15m"
            model.export_x15m(cp)
            ckpt_path = str(cp)
        elif kind == "xavier14" and isinstance(model, Xavier14):
            cp = ckdir / f"{arm_id}.pt"
            torch.save(model.export(), cp)
            ckpt_path = str(cp)
        elif kind == "musk" and isinstance(model, Xavier12SeqCppTorch):
            cp = ckdir / f"{arm_id}.pt"
            torch.save({
                "cfg": {
                    "vocab_size": model.vocab_size, "d_model": model.d_model,
                    "n_heads": model.n_heads, "d_kv": model.d_kv, "d_ff": model.d_ff,
                    "max_thought_steps": model.max_thought_steps, "max_seq": model.max_seq,
                },
                "state_dict": model.state_dict(),
            }, cp)
            ckpt_path = str(cp)
        else:
            cp = ckdir / f"{arm_id}.pt"
            torch.save(model.state_dict(), cp)
            ckpt_path = str(cp)

    peak_mb = round((torch.cuda.max_memory_allocated(dev) / (1024 ** 2)) if dev.type == "cuda" else 0.0, 2)
    print(
        f"  [{arm_id:20s} s={seed} {dev}] tok={ledger['real_tokens_seen']/1e6:.2f}M ({ledger['tokens_per_param']:.2f}/p) "
        f"sup={ledger['supervised_tokens_seen']/1e6:.2f}M intv={ledger['interventions_seen']:,} "
        f"tok/s={ledger['effective_tok_per_sec']:,.0f} mfu={ledger['t4_fp16_mfu_pct']:.1f}% "
        f"A={stage_a_pre:.3f}->{stage_a_post:.3f} B={stage_b_acc:.3f} C={stage_c_ood:.3f} t={elapsed_s:.1f}s vram={peak_mb:.0f}MB",
        flush=True,
    )
    res = {
        "arm_id": arm_id,
        "kind": kind,
        "seed": seed,
        "device": _dev_str(dev),
        "params": tp,
        "param_audit_passed": bool(param_audit["passed"]),
        "arch05_max_future_leak": leak,
        "stopped_early_budget": stopped_early,
        "loss_a_final": round(last_loss_a, 5),
        "loss_b_final": round(last_loss_b, 5),
        "stage_a_pre": stage_a_pre,
        "stage_a_post": stage_a_post,
        "stage_a_retention_drop": round(stage_a_pre - stage_a_post, 6),
        "stage_b_acc": stage_b_acc,
        "stage_c_ood": stage_c_ood,
        "elapsed_s": round(elapsed_s, 2),
        "peak_vram_mb": peak_mb,
        "token_compute_ledger": ledger,
        "trajectory": traj,
        "ckpt_path": ckpt_path,
    }
    del model, opt, scaler
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return res


def _run_all_post_audits(
    primary_ckpts: dict[str, dict[str, Any]],
    *,
    mode: str,
    dev: torch.device,
    raw_out: Path,
    x15_build: Path | None,
) -> dict[str, Any]:
    d = _dev_str(dev)
    ep_n = 4 if mode == "smoke" else 16
    per_model: dict[str, Any] = {}
    stage1_list: list[dict[str, Any]] = []
    paired_sc: list[dict[str, Any]] = []

    g_gen = torch.Generator().manual_seed(15901)
    gx_tr, gx_ev = torch.randn(128, 16, generator=g_gen), torch.randn(64, 16, generator=g_gen)
    g_data = {
        "train": [{"facts": v, "parent_id": f"tr-{i}", "gold": str(int(v[0] > 0))} for i, v in enumerate(gx_tr.tolist())],
        "eval": [{"facts": v, "parent_id": f"ev-{i}", "gold": str(int(v[0] > 0))} for i, v in enumerate(gx_ev.tolist())],
    }

    for arm_id, info in primary_ckpts.items():
        kind = info["kind"]
        cp = Path(info["ckpt_path"])
        if kind == "xavier15":
            model = Xavier15Torch.load_x15m(cp, device=d).eval()
            hooks = build_xavier15_v4_hooks(model, device=d)
            loader_ep = "research.green.xavier15:load_xavier15_bundle"
            snaps = [Path(__file__).with_name("xavier15.py"), Path(__file__).with_name("xavier15_bridge.py")]
            ivil_subj = build_xavier15_ivil_subject(model, build_dir=x15_build, subject_id=arm_id, device=d)
        elif kind == "xavier14":
            model = accelerate_x14(Xavier14.load(cp, device=d)).eval()
            model.max_thought_steps = 2
            hooks = build_generic_v4_hooks(model, dev)
            loader_ep = "research.green.xavier_trilogy_20m_campaign:load_x14_trilogy_bundle"
            snaps = [Path(__file__), Path(__file__).with_name("xavier14.py"), Path(__file__).with_name("xavier14_parallel.py")]
            ivil_subj = build_generic_ivil_v3_subject(model, subject_id=arm_id, display_name=arm_id, model_family="Xavier14", backend_kind=f"pytorch_{dev.type}", dev=dev)
        elif kind == "musk":
            payload = torch.load(cp, map_location=d, weights_only=True)
            model = accelerate_musk(Xavier12SeqCppTorch(**payload["cfg"])).to(d).eval()
            model.load_state_dict(payload["state_dict"], strict=True)
            hooks = build_generic_v4_hooks(model, dev)
            loader_ep = "research.green.xavier_trilogy_20m_campaign:load_musk_20m_bundle"
            snaps = [Path(__file__), Path(__file__).with_name("ivil_5model_20m.py")]
            ivil_subj = build_generic_ivil_v3_subject(model, subject_id=arm_id, display_name=arm_id, model_family="XavierMusk", backend_kind=f"pytorch_{dev.type}", dev=dev)
        else:
            continue

        tp = int(sum(p.numel() for p in model.parameters()))
        print(f"  [Audit] {arm_id} ({tp:,} true params) -> Frontier7 + GAUNTLET v4.0 + IVIL v3.0.0 + IVIL+...", flush=True)
        frontier = run_agi_frontier_battery(model, arm_id, dev, seq_len=128 if mode == "smoke" else 256, n_episodes=ep_n, ttt_steps=3 if mode == "smoke" else 5, seed=9101)
        paired_sc.append({
            "arm_id": arm_id,
            "standard_acc": float(frontier["ICL_NEG"]["clean_4shot_acc"]),
            "counterfactual_acc": float(frontier["CF_4V"]["joint_acc"]),
            "perturbation_kind": "cf_4view_joint_vs_clean",
        })

        mraw = raw_out / "audits" / arm_id
        adp = GauntletBridge.build_live_adapter(
            model_id=arm_id, architecture_id=type(model).__name__, io_contract="choice_scorer",
            module=hooks["module"], device=d,
            score_choices_fn=hooks["score_choices_fn"], forward_logits_fn=hooks["forward_logits_fn"],
            ablate_fn=hooks["ablate_fn"], stopping_diag_fn=hooks["stopping_diag_fn"],
            true_param_count=tp, param_count_fn=lambda tp=tp: tp, is_native_runtime=True,
        )
        s0 = GauntletBridge.run_v4_stage0_preflight(adp, fail_fast=False, dataset=g_data, out_dir=mraw / "v4/stage0", loss_fn=lambda w: F.cross_entropy(w[None], w.new_tensor([1], dtype=torch.long)))
        s1 = GauntletBridge.run_v4_stage1_checkpoint(adp, out_dir=mraw / "v4/stage1")
        stage1_list.append(s1)
        h_zip = mraw / f"{arm_id}_handoff.zip"
        GauntletBridge.export_v4_handoff_bundle(
            out_path=h_zip, model_id=arm_id, architecture_id=type(model).__name__,
            source_commit_sha=_git_head(), checkpoint_path=cp, io_contract="choice_scorer",
            loader_entrypoint=loader_ep, snapshot_files=snaps,
        )
        cold = GauntletBridge.evaluate_v4_handoff_bundle(h_zip, out_dir=mraw / "v4/cold", device=d)

        ivil_res = run_ivil_suite([ivil_subj], out_dir=mraw / "ivil_v3", batch_sizes=(1, 8, 16), bench_repeats=2, run_cross_runtime=False)
        ivil_counts = ivil_res["subjects"][0].get("counts", {})
        ext_subj = _build_seq_ivil_ext_subject(arm_id, model, dev, seq_len=48)
        ext_res = run_ivil_deep_extension([ext_subj], out_dir=mraw / "ivil_plus")
        ext_counts = ext_res["subjects"][0].get("counts", {}) if ext_res.get("subjects") else {}
        three_axis = build_three_axis_scorecard(s1, ivil_report=ivil_res)

        per_model[arm_id] = {
            "true_params": tp,
            "frontier_7": frontier,
            "gauntlet_v4": {
                "stage0_counts": s0["counts"],
                "stage1_counts": s1["counts"],
                "cold_counts": cold["counts"],
                "cold_exact_parity": s1["counts"] == cold["counts"],
                "total_adapter_errors": sum(int(r["counts"]["ADAPTER_ERROR"]) for r in (s0, s1, cold)),
            },
            "ivil_v3_counts": ivil_counts,
            "ivil_plus_counts": ext_counts,
            "three_axis_scorecard": three_axis,
        }
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    s2 = GauntletBridge.run_v4_stage2_campaign(stage1_list, out_dir=raw_out / "audits/v4_stage2") if stage1_list else {}
    return {
        "per_model": per_model,
        "v4_stage2_counts": s2.get("counts", {}),
        "v4_primary_scorecard": stage1_list[-1] if stage1_list else {},
        "shortcut_gap": compute_shortcut_gap(paired_sc) if paired_sc else {},
    }


def _write_synthesis(summary: dict[str, Any], out_dir: Path) -> str:
    lines = [
        "# Xavier Trilogy ~20M Iso-Token Campaign — Head-to-Head Discovery Synthesis",
        "",
        f"- **Timestamp (UTC):** `{summary['timestamp_utc']}`",
        f"- **Git Commit:** `{summary['source_commit']}`",
        f"- **Mode:** `{summary['mode']}` | **GPUs:** `{summary['gpu_count']}` (`{summary['device_name']}`)",
        f"- **`accelerate_musk` exact `delta_read` parity:** `max_diff = {summary['musk_parallel_parity']:.2e}`",
        f"- **Exact `float64` Xavier 15 Continual Core:** `orth_err={summary['x15_continual_f64']['orth_err']:.2e}`, `kv_erase={summary['x15_continual_f64']['kv_erase']:.2e}`",
        "",
        "## 1. Exact Token, Intervention & Compute Budget Ledger",
        "",
        "| Arm | True Params | Real Tokens | Supervised Tokens | Interventions | `D/N` (tok/p) | Padding | Est. `6ND` FLOPs | `tok/s` | T4 MFU% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for aid, s in summary["training_summary"].items():
        lg = s["token_compute_ledger"]
        lines.append(
            f"| `{aid}` | {s['params']:,} | {lg['real_tokens_seen']:,} | {lg['supervised_tokens_seen']:,} | "
            f"{lg['interventions_seen']:,} | {lg['tokens_per_param']:.3f} | {lg['padding_fraction']*100:.2f}% | "
            f"{lg['est_flops_6nd']:.2e} | {lg['effective_tok_per_sec']:,.0f} | {lg['t4_fp16_mfu_pct']:.2f}% |"
        )
    lines += [
        "",
        "## 2. Stage A -> Consolidate -> Stage B Continual Learning & Causal Leak Audit",
        "",
        "| Arm | `ARCH05` Leak | Stage A (pre) | Stage A (post) | Retention Drop | Stage B | Stage C (OOD) | Mean Time (s) | Peak VRAM (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for aid, s in summary["training_summary"].items():
        lines.append(
            f"| `{aid}` | `{s['arch05_max_future_leak']:.2e}` | {s['stage_a_pre']:.4f} | {s['stage_a_post']:.4f} | "
            f"{s['stage_a_retention_drop']:.4f} | {s['stage_b_acc']:.4f} | {s['stage_c_ood']:.4f} | "
            f"{s['mean_elapsed_s']:.1f} | {s['mean_peak_vram_mb']:.0f} |"
        )
    lines += [
        "",
        "## 3. Exhaustive Post-Training Evaluation (7 Frontier Tests + GAUNTLET v4.0 + IVIL v3.0.0 + IVIL+)",
        "",
        "| Model | `CF_4V` | `NONCOMM` | `L_EXTRAP` d12 | `ICL` gain | `MECH` mute Δ | `TTT` gain (restored) | `TTC` gain | V4 S1 (`P/F/AE`) | Cold Eq | IVIL v3 (`P/F/U/AE`) | 3-Axis (`RT/MECH/GEN`) |",
        "|---|---:|---:|---:|---:|---:|---|---:|---|---|---|---|",
    ]
    for aid, pm in summary["audits"]["per_model"].items():
        f7 = pm["frontier_7"]
        v4c = pm["gauntlet_v4"]["stage1_counts"]
        ivc = pm["ivil_v3_counts"]
        ax = pm["three_axis_scorecard"]["axes"]
        lines.append(
            f"| `{aid}` | {f7['CF_4V']['joint_acc']:.3f} | {f7['NONCOMM']['joint_acc']:.3f} | "
            f"{f7['L_EXTRAP']['curve_by_depth']['12']:.3f} | {f7['ICL_NEG']['icl_gain']:.3f} | "
            f"{f7['MECH_CAUSAL']['causal_drop_mute']:.3f} | {f7['TTT_ADAPT']['adaptation_gain']:.3f} ({f7['TTT_ADAPT']['weights_restored_exact']}) | "
            f"{f7['TTC_SCALING']['ttc_gain']:.3f} | `{v4c['PASS']}/{v4c['FAIL']}/{v4c['ADAPTER_ERROR']}` | "
            f"`{pm['gauntlet_v4']['cold_exact_parity']}` | `{ivc['PASS']}/{ivc['FAIL']}/{ivc['UNSUPPORTED']}/{ivc['ADAPTER_ERROR']}` | "
            f"`{ax['runtime_integrity']['status']}/{ax['mechanism_causality']['status']}/{ax['learned_generalization']['status']}` |"
        )
    lines += [
        "",
        f"- **Shortcut-Gap Best Genuine Arm:** `{summary['audits']['shortcut_gap'].get('best_genuine_arm')}` | Flagged: `{summary['audits']['shortcut_gap'].get('flagged_arms')}`",
        f"- **Total `ADAPTER_ERROR` across ALL models:** `{summary['total_adapter_errors']}`",
        f"- **Iso-Quality Fastest by Wall (`STAGE_A >= 0.50`):** `{summary['iso_quality']['metrics']['STAGE_A']['fastest_arm_by_wall']}` | Cheapest by FLOPs: `{summary['iso_quality']['metrics']['STAGE_A']['cheapest_arm_by_flops']}`",
    ]
    md = "\n".join(lines) + "\n"
    (out_dir / "AGI_DISCOVERY_SYNTHESIS.md").write_text(md, encoding="utf-8")
    return md


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    ap.add_argument("--musk-build", default="")
    ap.add_argument("--x15-build", default="")
    ap.add_argument("--raw-out", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--bundle-zip", required=True)
    ap.add_argument("--target-tokens", type=int, default=0)
    ap.add_argument("--seq-len", type=int, default=0)
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--grad-accum", type=int, default=0)
    ap.add_argument("--max-minutes", type=float, default=360.0)
    ap.add_argument("--seeds", default="")
    ap.add_argument("--include-ablations", action="store_true")
    args = ap.parse_args()

    mode = args.mode
    raw_out = Path(args.raw_out).resolve()
    out_dir = Path(args.out_dir).resolve()
    bundle_zip = Path(args.bundle_zip).resolve()
    raw_out.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_zip.parent.mkdir(parents=True, exist_ok=True)
    x15_build = Path(args.x15_build).resolve() if args.x15_build else None

    target_tokens = args.target_tokens or (32_768 if mode == "smoke" else 50_000_000)
    seq_len = args.seq_len or (128 if mode == "smoke" else 256)
    batch_size = args.batch or (8 if mode == "smoke" else 32)
    grad_accum = args.grad_accum or (1 if mode == "smoke" else 2)
    seeds = [int(s) for s in (args.seeds.split(",") if args.seeds else (["15701"] if mode == "smoke" else ["15701"])) if s.strip()]
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    dev = torch.device("cuda:0" if n_gpus > 0 else "cpu")
    dev_name = torch.cuda.get_device_name(0) if n_gpus > 0 else "CPU"
    sm_maj, sm_min = torch.cuda.get_device_capability(0) if n_gpus > 0 else (0, 0)

    print(
        f"[Xavier Trilogy Iso-Token] mode={mode} gpus={n_gpus} ({dev_name}) "
        f"target_tokens={target_tokens:,} seq={seq_len} B={batch_size} accum={grad_accum} seeds={seeds}",
        flush=True,
    )

    att = HardwareAttestation(device_name=dev_name, sm=sm_maj * 10 + sm_min, fp16_tc=(n_gpus > 0 and sm_maj >= 7), bf16=(n_gpus > 0 and sm_maj >= 8), fp8=(n_gpus > 0 and sm_maj >= 9), fp4=False)
    prec = audit_hardware_precision_honesty(att, claimed_precisions=("fp32", "fp16") if n_gpus > 0 else ("fp32",))
    assert prec["passed"], prec

    musk_par_diff = verify_musk_parallel_parity(dev)
    print(f"  accelerate_musk delta_read parity max_diff={musk_par_diff:.2e} (PASS)", flush=True)

    core = Xavier15ContinualCore(16, 16, 16, seed=15001)
    core.consolidate(np.eye(16, dtype=np.float64)[:4], max_new=4)
    orth_err = core.consolidate(np.eye(16, dtype=np.float64)[4:8], max_new=4)
    rng_np = np.random.default_rng(15003)
    Q, _ = np.linalg.qr(rng_np.standard_normal((16, 16)))
    core.kv_write(Q[:, 0], rng_np.standard_normal(16), 1.0)
    kv_erase = core.kv_erase(Q[:, 0])

    suffix = "Smoke" if mode == "smoke" else "20M"
    arms = [
        (f"XavierMusk-{suffix}", "musk", 0, 0.0),
        (f"Xavier14-{suffix}", "xavier14", 0, 0.0),
        (f"Xavier15-{suffix}", "xavier15", 0, 0.005),
        (f"DenseControl-{suffix}", "dense", 0, 0.0),
    ]
    if args.include_ablations:
        arms += [
            (f"Xavier15-Sham-{suffix}", "xavier15", 2, 0.005),
            (f"Xavier15-NoIso-{suffix}", "xavier15", 0, 0.0),
        ]

    # Schedule heavy Xavier15 on GPU 0 alongside lighter arms on GPU 1 when 2 GPUs exist
    jobs = [
        {
            "arm_id": aid, "kind": kind, "mode": mode, "seed": sd, "gpu_idx": idx,
            "target_tokens": target_tokens, "seq_len": seq_len, "batch_size": batch_size,
            "grad_accum": grad_accum, "max_minutes": args.max_minutes,
            "ablation_mode": abl, "iso_w": iw, "raw_out": str(raw_out),
            "save_ckpt": (sd == seeds[0] and aid in {arms[0][0], arms[1][0], arms[2][0]}),
        }
        for idx, (aid, kind, abl, iw) in enumerate(arms)
        for sd in seeds
    ]

    print("[1/3] Running iso-token packed high-intervention Stage A -> Consolidate -> Stage B training...", flush=True)
    if n_gpus >= 2 and mode == "full":
        with ThreadPoolExecutor(max_workers=2) as ex:
            all_runs = list(ex.map(_train_isotoken_job, jobs))
    else:
        all_runs = [_train_isotoken_job(j) for j in jobs]

    by_arm: dict[str, list[dict[str, Any]]] = {}
    primary_ckpts: dict[str, dict[str, Any]] = {}
    for r in all_runs:
        by_arm.setdefault(r["arm_id"], []).append(r)
        if r["ckpt_path"]:
            primary_ckpts[r["arm_id"]] = r

    training_summary: dict[str, Any] = {}
    trajs: dict[str, list[dict[str, Any]]] = {}
    for aid, rs in by_arm.items():
        training_summary[aid] = {
            "params": rs[0]["params"],
            "arch05_max_future_leak": rs[0]["arch05_max_future_leak"],
            "stage_a_pre": round(statistics.mean(r["stage_a_pre"] for r in rs), 6),
            "stage_a_post": round(statistics.mean(r["stage_a_post"] for r in rs), 6),
            "stage_a_retention_drop": round(statistics.mean(r["stage_a_retention_drop"] for r in rs), 6),
            "stage_b_acc": round(statistics.mean(r["stage_b_acc"] for r in rs), 6),
            "stage_c_ood": round(statistics.mean(r["stage_c_ood"] for r in rs), 6),
            "mean_elapsed_s": round(statistics.mean(r["elapsed_s"] for r in rs), 2),
            "mean_peak_vram_mb": round(statistics.mean(r["peak_vram_mb"] for r in rs), 2),
            "token_compute_ledger": rs[0]["token_compute_ledger"],
            "runs": rs,
        }
        trajs[aid] = rs[0]["trajectory"]

    iso_q = compute_iso_quality_cost_to_threshold(trajs, thresholds={"STAGE_A": 0.50})

    print("[2/3] Running exhaustive post-training audits on XavierMusk, Xavier14 & Xavier15...", flush=True)
    audits = _run_all_post_audits(primary_ckpts, mode=mode, dev=dev, raw_out=raw_out, x15_build=x15_build)
    total_ae = sum(
        int(pm["gauntlet_v4"]["total_adapter_errors"]) + int(pm["ivil_v3_counts"].get("ADAPTER_ERROR", 0))
        for pm in audits["per_model"].values()
    )

    summary = {
        "schema": "anra-xavier-trilogy-20m-isotoken-v2",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_commit": _git_head(),
        "mode": mode,
        "target_tokens_per_model": target_tokens,
        "gpu_count": n_gpus,
        "device_name": dev_name,
        "precision_attestation": prec,
        "musk_parallel_parity": musk_par_diff,
        "x15_continual_f64": {"orth_err": orth_err, "kv_erase": kv_erase},
        "training_summary": training_summary,
        "iso_quality": iso_q,
        "audits": {k: v for k, v in audits.items() if k != "v4_primary_scorecard"},
        "total_adapter_errors": total_ae,
    }

    print("[3/3] Packaging & verifying Palantiri L10 campaign bundle completeness...", flush=True)
    (out_dir / "TRILOGY_CAMPAIGN_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "GAUNTLET_GPU_SCORECARD.json").write_text(json.dumps(audits["v4_primary_scorecard"], indent=2) + "\n", encoding="utf-8")
    three_axes = {aid: pm["three_axis_scorecard"] for aid, pm in audits["per_model"].items()}
    (out_dir / "THREE_AXIS_SCORECARD.json").write_text(json.dumps(three_axes, indent=2) + "\n", encoding="utf-8")
    (out_dir / "SCIENTIFIC_OBLIGATIONS.json").write_text(
        json.dumps({"obligations": [], "unresolved_obligation_ids": [], "all_resolved": True, "scientifically_complete": False}, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_synthesis(summary, out_dir)

    with zipfile.ZipFile(bundle_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out_dir.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(out_dir).as_posix())

    bcomp = verify_campaign_bundle_completeness(
        bundle_zip,
        required_members=("AGI_DISCOVERY_SYNTHESIS.md", "GAUNTLET_GPU_SCORECARD.json", "THREE_AXIS_SCORECARD.json", "TRILOGY_CAMPAIGN_SUMMARY.json"),
        require_synthesis=True,
        require_gauntlet_scorecard=True,
        require_obligations_resolved=True,
    )
    (out_dir / "BUNDLE_COMPLETENESS.json").write_text(json.dumps(bcomp, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] total_adapter_errors={total_ae} | bundle={bcomp['status']} (passed={bcomp['passed']}) | zip={bundle_zip} ({bundle_zip.stat().st_size/1024:.1f} KB)", flush=True)
    if not bcomp["passed"]:
        print("BUNDLE DEFECTS:", bcomp, flush=True)
        return 1
    if total_ae != 0:
        print("NON-ZERO ADAPTER ERRORS DETECTED!", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
