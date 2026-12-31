"""Reproducible RTX 4050-ready curriculum trainer for `UnifiedNeuralRouter` (DIA-93)."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from .config import JanusConfig
from .encoders import extract_unified_features
from .model import JanusNovaOne


def check_gpu_temp_c() -> float | None:
    """Safely read NVIDIA GPU temperature via `nvidia-smi` (returns None if unavailable)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return float(out.splitlines()[0].strip()) if out else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _make_curriculum_episode(rng: np.random.Generator, kind_idx: int) -> dict[str, Any]:
    """Generate one diverse training episode:
      regime 0: binary_fast (linear / 1-wire)
      regime 1: binary_gf2_bma (parity2/3/4, xor_and, cascade, or fair_null!)
      regime 2: nonbinary_cont (poly / physics / diminishing-return)
      regime 3: modular ((a*x_i + b*x_j + c) % M)
    """
    choice = kind_idx % 5
    if choice == 0:  # binary_fast (linear)
        d = int(rng.choice([12, 16, 24, 32]))
        n = int(rng.choice([32, 48, 64]))
        x = rng.integers(0, 2, size=(n, d)).astype(np.float32)
        w = int(rng.integers(0, d))
        inv = int(rng.integers(0, 2))
        y = ((x[:, w].astype(np.int8) ^ inv) ^ (rng.random(n) < 0.05).astype(np.int8)).astype(np.float32)
        wt = np.zeros(d, dtype=np.float32)
        wt[w] = 1.0
        return {"x": x, "y": y, "wire_t": wt, "is_null": 0.0, "regime": 0}

    if choice == 1:  # binary_gf2_bma (hard structured)
        d = int(rng.choice([16, 24, 32]))
        n = int(rng.choice([40, 48, 64]))
        x = rng.integers(0, 2, size=(n, d)).astype(np.float32)
        ws = tuple(int(z) for z in rng.choice(d, size=int(rng.choice([2, 3, 4])), replace=False))
        inv = int(rng.integers(0, 2))
        xi = x.astype(np.int8)
        sub = rng.integers(0, 2)
        if sub == 0 or len(ws) < 3:
            yc = np.bitwise_xor.reduce(xi[:, list(ws)], axis=1) ^ inv
        else:
            yc = ((xi[:, ws[0]] ^ xi[:, ws[1]]) & xi[:, ws[2]]) ^ inv
        y = (yc ^ (rng.random(n) < 0.08).astype(np.int8)).astype(np.float32)
        wt = np.zeros(d, dtype=np.float32)
        for z in ws:
            wt[z] = 1.0
        return {"x": x, "y": y, "wire_t": wt, "is_null": 0.0, "regime": 1}

    if choice == 2:  # fair null binary (calibration!)
        d = int(rng.choice([16, 24, 32]))
        n = int(rng.choice([32, 48, 64]))
        x = rng.integers(0, 2, size=(n, d)).astype(np.float32)
        y = rng.integers(0, 2, size=n).astype(np.float32)
        return {"x": x, "y": y, "wire_t": np.zeros(d, dtype=np.float32), "is_null": 1.0, "regime": 1}

    if choice == 3:  # nonbinary continuous (poly / bilinear)
        d = int(rng.choice([3, 5, 6]))
        n = int(rng.choice([48, 64]))
        x = rng.normal(0.0, 1.0, size=(n, d)).astype(np.float32)
        i, j = (int(z) for z in rng.choice(d, size=2, replace=False))
        y = (rng.uniform(0.7, 1.6) * x[:, i] + rng.uniform(0.5, 1.4) * (x[:, i] * x[:, j]) + rng.normal(0.0, 0.1, n)).astype(np.float32)
        wt = np.zeros(d, dtype=np.float32)
        wt[i] = 1.0
        wt[j] = 1.0
        return {"x": x, "y": y, "wire_t": wt, "is_null": 0.0, "regime": 2}

    # choice == 4: modular arithmetic (columns permuted)
    d = 4
    n = 64
    m = int(rng.choice([5, 7]))
    x = rng.integers(0, m, size=(n, d)).astype(np.float32)
    i, j = (int(z) for z in rng.choice(d, size=2, replace=False))
    a, b, c = int(rng.integers(1, m)), int(rng.integers(1, m)), int(rng.integers(0, m))
    y = (((a * x[:, i] + b * x[:, j] + c) % m) >= (m // 2)).astype(np.float32)
    wt = np.zeros(d, dtype=np.float32)
    wt[i] = 1.0
    wt[j] = 1.0
    return {"x": x, "y": y, "wire_t": wt, "is_null": 0.0, "regime": 3}


def train_janus_nova_one(
    *,
    config: JanusConfig | None = None,
    n_episodes: int = 800,
    epochs: int = 12,
    lr: float = 2.5e-3,
    seed: int = 9301,
    device: str = "auto",
    save_path: str | Path | None = None,
    max_gpu_temp_c: float = 82.0,
) -> tuple[JanusNovaOne, dict[str, Any]]:
    """Train `UnifiedNeuralRouter` end-to-end on the multi-domain curriculum (RTX 4050 safe)."""
    if device == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        dev = device

    if dev.startswith("cuda"):
        temp = check_gpu_temp_c()
        if temp is not None and temp > max_gpu_temp_c:
            raise RuntimeError(f"GPU temp {temp}C exceeds safety cap {max_gpu_temp_c}C — aborting!")
        torch.cuda.reset_peak_memory_stats()

    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    model = JanusNovaOne(config=config, device=dev)
    t0 = time.perf_counter()

    # Pre-generate curriculum tensors once
    data = []
    for i in range(int(n_episodes)):
        ep = _make_curriculum_episode(rng, i)
        cf, gf = extract_unified_features(ep["x"], ep["y"])
        data.append((
            torch.from_numpy(cf).to(model.device),
            torch.from_numpy(gf).to(model.device),
            torch.from_numpy(ep["wire_t"]).to(model.device),
            torch.tensor(float(ep["is_null"]), dtype=torch.float32, device=model.device),
            torch.tensor(int(ep["regime"]), dtype=torch.long, device=model.device),
        ))

    opt = torch.optim.AdamW(model.router.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    loss_hist: list[float] = []
    reg_acc_last = 0.0
    null_acc_last = 0.0
    total_steps = 0

    for ep_idx in range(int(epochs)):
        if dev.startswith("cuda") and ep_idx % 4 == 0:
            temp = check_gpu_temp_c()
            if temp is not None and temp > max_gpu_temp_c:
                raise RuntimeError(f"GPU temp {temp}C exceeded {max_gpu_temp_c}C during epoch {ep_idx}!")

        order = rng.permutation(len(data))
        model.router.train()
        ep_loss = 0.0
        reg_ok = 0
        null_ok = 0
        for idx in order:
            cf, gf, wt, nt, rt = data[int(idx)]
            wl, nl, rl = model.router(cf, gf)
            lw = F.binary_cross_entropy_with_logits(wl, wt)
            ln = F.binary_cross_entropy_with_logits(nl, nt)
            lr_ce = F.cross_entropy(rl.unsqueeze(0), rt.unsqueeze(0))
            loss = lw + 1.2 * ln + 0.8 * lr_ce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.router.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.detach().item())
            reg_ok += int(int(rl.argmax().item()) == int(rt.item()))
            null_ok += int(bool((torch.sigmoid(nl).item() >= 0.5) == (nt.item() >= 0.5)))
            total_steps += 1
        sched.step()
        loss_hist.append(round(ep_loss / max(len(data), 1), 5))
        reg_acc_last = round(100.0 * reg_ok / max(len(data), 1), 2)
        null_acc_last = round(100.0 * null_ok / max(len(data), 1), 2)

    elapsed = round(time.perf_counter() - t0, 2)
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024.0**2), 2) if dev.startswith("cuda") else 0.0
    gpu_temp = check_gpu_temp_c() if dev.startswith("cuda") else None

    meta = {
        "version": model.config.version,
        "device": dev,
        "seed": int(seed),
        "param_count": model.router.parameter_count(),
        "n_episodes": int(n_episodes),
        "epochs": int(epochs),
        "total_steps": int(total_steps),
        "elapsed_s": elapsed,
        "peak_vram_mb": peak_vram_mb,
        "gpu_temp_end_c": gpu_temp,
        "final_loss": loss_hist[-1] if loss_hist else 0.0,
        "loss_history": loss_hist,
        "train_regime_acc_pct": reg_acc_last,
        "train_null_acc_pct": null_acc_last,
    }
    model.training_meta = meta
    if save_path is not None:
        meta["manifest"] = model.save(save_path)
    return model, meta
