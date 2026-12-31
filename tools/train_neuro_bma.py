"""Train `NovaScoutV2` (Gen-0, Gen-0-Matched, Gen-1 Self-Distilled) on RTX 4050 GPU.

Zero oracle wire labels are used anywhere during training or recursive self-distillation:
  1. Generates 600 `D=16` worlds (`480` structured + `120` fair `Bernoulli(0.5)` noise,
     seeds `920100000+`) and extracts exact System-2 causal bit-sensitivity targets.
  2. Trains `NovaScoutV2-G0` (`width=96, depth=3`) on RTX 4050 GPU with random prefix
     lengths `N in {48, 64, 80, 96}` and weighted BCE + epistemic `w_null` loss.
  3. Runs `Gen-0` on 300 unlabeled `D=32` worlds (`240` structured + `60` Bernoulli noise,
     seeds `920500000+`), invokes System-2 `extract_system2_support` on each top-16 subspace,
     retains epistemically verified discoveries (`w_null < 0.25` structured or `> 0.75` null),
     and caches `self_distill_d32.npz`.
  4. Fine-tunes `NovaScoutV2-G1` (mixed `D=16` + verified `D=32` self-discoveries) and
     `NovaScoutV2-G0-Matched` (`D=16` only, EXACT same gradient update count!).

All checkpoints and datasets stay outside Git in `<out_dir>`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.nova.neuro_bma import (
    WIDE_FAMILIES,
    NovaScoutV2,
    build_wide_world,
    compute_walsh_features,
    extract_system2_support,
    save_scout,
    weighted_support_loss,
)


def _gpu_stats() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,temperature.gpu,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return {
            "name": parts[0],
            "temp_c": int(parts[1]),
            "mem_used_mb": int(parts[2]),
            "mem_total_mb": int(parts[3]),
            "util_pct": int(parts[4]),
        }
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:  # pragma: no cover
        return {"error": str(exc), "temp_c": 0}


def _check_temp(tag: str) -> dict[str, Any]:
    st = _gpu_stats()
    temp = int(st.get("temp_c", 0))
    if temp > 82:
        raise RuntimeError(f"GPU temperature {temp}C exceeded 82C safety limit at {tag}")
    return st


def _build_d16_corpus(out_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cache = out_dir / "distill_d16.npz"
    if cache.exists():
        d = np.load(cache)
        return d["X"], d["Y"], d["Q"], d["WN"]

    print("[Train] Generating 600 D=16 System-2 self-distillation worlds...", flush=True)
    t0 = time.perf_counter()
    xs, ys, qs, wns = [], [], [], []
    # 480 structured (6 families x 80)
    for fi, kind in enumerate(WIDE_FAMILIES):
        for rep in range(80):
            sid = 920100000 + fi * 10000 + rep
            x, y, _, _, _, _ = build_wide_world(sid, kind, 16, 0.15, 96, 16)
            q_s2, wn = extract_system2_support(x, y, probe_seed=78000 + fi * 100 + rep % 17)
            xs.append(x.astype(np.uint8))
            ys.append(y.astype(np.uint8))
            qs.append(q_s2.astype(np.float32))
            wns.append(float(wn))
            if len(xs) % 120 == 0:
                print(f"  D=16 corpus: {len(xs)}/600 ({time.perf_counter()-t0:.1f}s)", flush=True)
    # 120 fair Bernoulli(0.5) noise worlds
    for i in range(120):
        sid = 920200000 + i
        rng = np.random.default_rng(sid)
        x = rng.integers(0, 2, size=(96, 16), dtype=np.uint8)
        y = rng.integers(0, 2, size=96, dtype=np.uint8)
        q_s2, wn = extract_system2_support(x, y, probe_seed=79000 + i % 17)
        xs.append(x)
        ys.append(y)
        qs.append(q_s2.astype(np.float32))
        wns.append(float(wn))

    X = np.stack(xs, axis=0)
    Y = np.stack(ys, axis=0)
    Q = np.stack(qs, axis=0)
    WN = np.asarray(wns, dtype=np.float32)
    np.savez_compressed(cache, X=X, Y=Y, Q=Q, WN=WN)
    print(f"  D=16 corpus cached ({len(X)} worlds) in {time.perf_counter()-t0:.1f}s", flush=True)
    return X, Y, Q, WN


def _precompute_features(
    X: np.ndarray,
    Y: np.ndarray,
    prefixes: tuple[int, ...],
    device: torch.device,
    batch_size: int = 64,
) -> list[torch.Tensor]:
    """Precompute GPU Walsh features for each prefix length so training is instant."""
    out: list[torch.Tensor] = []
    n_tot = len(X)
    with torch.no_grad():
        for p in prefixes:
            chunks = []
            for i in range(0, n_tot, batch_size):
                xt = torch.from_numpy(X[i : i + batch_size, :p]).to(device=device, dtype=torch.float32)
                yt = torch.from_numpy(Y[i : i + batch_size, :p]).to(device=device, dtype=torch.float32)
                chunks.append(compute_walsh_features(xt, yt))
            out.append(torch.cat(chunks, dim=0))
    return out


def _build_d32_self_distill(
    out_dir: Path,
    scout_g0: NovaScoutV2,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    cache = out_dir / "self_distill_d32.npz"
    if cache.exists():
        d = np.load(cache)
        stats = json.loads((out_dir / "self_distill_stats.json").read_text(encoding="utf-8"))
        return d["X"], d["Y"], d["Q"], d["WN"], stats

    print("[Self-Distill] Running Gen-0 on 300 unlabeled D=32 worlds...", flush=True)
    t0 = time.perf_counter()
    xs, ys, qs, wns = [], [], [], []
    n_struct_kept = 0
    n_null_kept = 0
    struct_true_recalls = []

    # 240 unlabeled structured (6 families x 40)
    for fi, kind in enumerate(WIDE_FAMILIES):
        for rep in range(40):
            sid = 920500000 + fi * 10000 + rep
            x, y, _, _, _, wires = build_wide_world(sid, kind, 32, 0.15, 96, 16)
            scores, _ = scout_g0.predict_scores(x, y, device=device)
            cols = np.sort(np.argsort(-scores, kind="mergesort")[:16])
            q_sub, wn = extract_system2_support(x[:, cols], y, probe_seed=80000 + rep % 13)
            # Only for logging diagnostics after selection — NEVER used for retention or targets!
            struct_true_recalls.append(len(set(cols.tolist()) & set(wires)) / len(wires))
            if wn < 0.25:
                q_full = np.zeros(32, dtype=np.float32)
                q_full[cols] = q_sub
                xs.append(x.astype(np.uint8))
                ys.append(y.astype(np.uint8))
                qs.append(q_full)
                wns.append(float(wn))
                n_struct_kept += 1

    # 60 unlabeled fair Bernoulli(0.5) noise
    for i in range(60):
        sid = 920600000 + i
        rng = np.random.default_rng(sid)
        x = rng.integers(0, 2, size=(96, 32), dtype=np.uint8)
        y = rng.integers(0, 2, size=96, dtype=np.uint8)
        scores, _ = scout_g0.predict_scores(x, y, device=device)
        cols = np.sort(np.argsort(-scores, kind="mergesort")[:16])
        _, wn = extract_system2_support(x[:, cols], y, probe_seed=81000 + i % 13)
        if wn > 0.75:
            xs.append(x)
            ys.append(y)
            qs.append(np.zeros(32, dtype=np.float32))
            wns.append(float(wn))
            n_null_kept += 1

    X = np.stack(xs, axis=0)
    Y = np.stack(ys, axis=0)
    Q = np.stack(qs, axis=0)
    WN = np.asarray(wns, dtype=np.float32)
    stats = {
        "total_unlabeled_d32": 300,
        "struct_kept": n_struct_kept,
        "null_kept": n_null_kept,
        "total_kept": len(X),
        "mean_g0_top16_wire_recall_d32_pct": round(100.0 * float(np.mean(struct_true_recalls)), 2),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    np.savez_compressed(cache, X=X, Y=Y, Q=Q, WN=WN)
    (out_dir / "self_distill_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"  Self-distill kept {len(X)}/300 (struct={n_struct_kept}, null={n_null_kept}, G0 D=32 recall={stats['mean_g0_top16_wire_recall_d32_pct']}%) in {stats['wall_s']}s", flush=True)
    return X, Y, Q, WN, stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_dir", type=Path)
    args = ap.parse_args()

    out_dir = args.out_dir
    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.perf_counter()
    gpu_before = _check_temp("start")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # 1. Build D=16 System-2 self-distillation corpus
    X16, Y16, Q16, WN16 = _build_d16_corpus(out_dir)
    rng = np.random.default_rng(78001)
    perm = rng.permutation(len(X16))
    n_tr = 540
    tr_idx, va_idx = perm[:n_tr], perm[n_tr:]

    prefixes = (48, 64, 80, 96)
    feats16_tr = _precompute_features(X16[tr_idx], Y16[tr_idx], prefixes, device=device)
    feats16_va = _precompute_features(X16[va_idx], Y16[va_idx], (96,), device=device)[0]
    Q16_tr = torch.from_numpy(Q16[tr_idx]).to(device)
    WN16_tr = torch.from_numpy(WN16[tr_idx]).to(device)
    Q16_va = torch.from_numpy(Q16[va_idx]).to(device)
    WN16_va = torch.from_numpy(WN16[va_idx]).to(device)

    # 2. Train NovaScoutV2-G0
    torch.manual_seed(78001)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(78001)
    scout_g0 = NovaScoutV2(width=96, depth=3).to(device)
    n_params = sum(p.numel() for p in scout_g0.parameters())
    opt = torch.optim.AdamW(scout_g0.parameters(), lr=2e-3, weight_decay=1e-4)
    epochs_g0 = 35
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_g0)
    bs = 64

    print(f"[Train G0] params={n_params} device={device} epochs={epochs_g0}...", flush=True)
    g0_losses = []
    for ep in range(epochs_g0):
        scout_g0.train()
        order = torch.randperm(n_tr, device=device)
        ep_loss = 0.0
        n_b = 0
        for i in range(0, n_tr, bs):
            idx = order[i : i + bs]
            pi = int(rng.integers(0, len(prefixes)))
            fb = feats16_tr[pi][idx]
            sl, nl = scout_g0.forward_features(fb)
            loss = weighted_support_loss(sl, nl, Q16_tr[idx], WN16_tr[idx], pos_weight=4.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(scout_g0.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item())
            n_b += 1
        sched.step()
        g0_losses.append(round(ep_loss / max(n_b, 1), 5))

    # Validate G0 on D=16 held-out split (top-8 wire recall over active wires where q_s2 > 0.25)
    scout_g0.eval()
    with torch.no_grad():
        sl_v, nl_v = scout_g0.forward_features(feats16_va)
        val_loss = float(weighted_support_loss(sl_v, nl_v, Q16_va, WN16_va).item())
        probs_v = torch.sigmoid(sl_v).cpu().numpy()
        qva_np = Q16[va_idx]
        wn_va_np = WN16[va_idx]
        rec8 = []
        for i in range(len(va_idx)):
            if wn_va_np[i] < 0.25:
                pos = set(np.where(qva_np[i] > 0.25)[0].tolist())
                if pos:
                    top8 = set(np.argsort(-probs_v[i])[:8].tolist())
                    rec8.append(len(top8 & pos) / len(pos))
        g0_val_rec8 = round(100.0 * float(np.mean(rec8)) if rec8 else 0.0, 2)
    print(f"  G0 done: final_loss={g0_losses[-1]:.4f} val_loss={val_loss:.4f} val_top8_s2_recall={g0_val_rec8}%", flush=True)
    save_scout(scout_g0, models_dir / "scout_g0.pt", {"gen": 0, "val_top8_s2_recall_pct": g0_val_rec8})
    _check_temp("after_g0")

    # 3. Recursive self-distillation corpus at D=32 (zero oracle labels!)
    X32, Y32, Q32, WN32, sd_stats = _build_d32_self_distill(out_dir, scout_g0, device)
    feats32 = _precompute_features(X32, Y32, prefixes, device=device, batch_size=32)
    Q32_t = torch.from_numpy(Q32).to(device)
    WN32_t = torch.from_numpy(WN32).to(device)

    # 4. Fine-tune Gen-1 (D=16 + verified D=32) AND Gen-0-Matched (D=16 only, EXACT same update count!)
    epochs_ft = 20
    steps_per_ep = (n_tr + bs - 1) // bs + (len(X32) + 31) // 32

    def _finetune(name: str, seed: int, mix_d32: bool) -> dict[str, Any]:
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        lrng = np.random.default_rng(seed)
        m = NovaScoutV2(width=96, depth=3).to(device)
        m.load_state_dict(scout_g0.state_dict())
        o = torch.optim.AdamW(m.parameters(), lr=8e-4, weight_decay=1e-4)
        sc = torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=epochs_ft * steps_per_ep)
        n_updates = 0
        last_loss = 0.0
        for _ in range(epochs_ft):
            m.train()
            for step_i in range(steps_per_ep):
                use_32 = mix_d32 and (len(X32) >= 8) and (step_i % 3 == 0)
                if use_32:
                    idx = torch.randint(0, len(X32), (min(32, len(X32)),), device=device)
                    pi = int(lrng.integers(0, len(prefixes)))
                    fb = feats32[pi][idx]
                    sl, nl = m.forward_features(fb)
                    loss = weighted_support_loss(sl, nl, Q32_t[idx], WN32_t[idx], pos_weight=5.0)
                else:
                    idx = torch.randint(0, n_tr, (bs,), device=device)
                    pi = int(lrng.integers(0, len(prefixes)))
                    fb = feats16_tr[pi][idx]
                    sl, nl = m.forward_features(fb)
                    loss = weighted_support_loss(sl, nl, Q16_tr[idx], WN16_tr[idx], pos_weight=4.0)
                o.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                o.step()
                sc.step()
                last_loss = float(loss.item())
                n_updates += 1
        m.eval()
        with torch.no_grad():
            sl_v, nl_v = m.forward_features(feats16_va)
            vl = float(weighted_support_loss(sl_v, nl_v, Q16_va, WN16_va).item())
        save_scout(m, models_dir / f"{name}.pt", {"name": name, "updates": n_updates, "val_loss": vl})
        print(f"  {name}: updates={n_updates} last_loss={last_loss:.4f} val_loss={vl:.4f}", flush=True)
        return {"updates": n_updates, "last_loss": round(last_loss, 5), "val_loss": round(vl, 5)}

    g1_stats = _finetune("scout_g1", 78002, mix_d32=True)
    g0m_stats = _finetune("scout_g0_matched", 78002, mix_d32=False)
    assert g1_stats["updates"] == g0m_stats["updates"]

    gpu_after = _check_temp("end")
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if device.type == "cuda" else 0.0
    summary = {
        "device": str(device),
        "n_params": int(n_params),
        "d16_corpus_size": len(X16),
        "d16_train_size": n_tr,
        "d16_val_size": len(va_idx),
        "g0_val_loss": round(val_loss, 5),
        "g0_val_top8_s2_recall_pct": g0_val_rec8,
        "self_distill_d32": sd_stats,
        "scout_g1": g1_stats,
        "scout_g0_matched": g0m_stats,
        "peak_vram_mb": peak_vram_mb,
        "gpu_before": gpu_before,
        "gpu_after": gpu_after,
        "total_wall_s": round(time.perf_counter() - t_start, 2),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
