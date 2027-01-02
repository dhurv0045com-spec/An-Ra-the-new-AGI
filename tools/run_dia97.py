"""DIA-97 Runner: Chunked Parallel DeltaNet Speed/Memory Benchmark + Factorized Causal World Model."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from janus_nova_three.memory import (
    AssociativeMemoryHarness,
    ChunkedDeltaMemory,
    DeltaObjectMemory,
    make_memory_batch,
)
from janus_nova_three.world import (
    JanusWorld,
    WorldConfig,
    collect_world_transitions,
)
from janus_nova_three.world_model import FactorizedCausalWorldModel


def _gpu_temp_c() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
            text=True,
        ).strip().splitlines()[0]
        return float(out)
    except Exception:
        return None


def _bench_speed(dev: torch.device) -> dict[str, Any]:
    x = torch.randn(16, 192, 128, device=dev)
    seq = DeltaObjectMemory(128, d_key=32, d_val=32).to(dev)
    chk = ChunkedDeltaMemory(128, n_heads=4, d_key=32, d_val=32, chunk_size=16).to(dev)

    # Warmup
    seq(x).sum().backward()
    chk(x).sum().backward()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    t0 = time.perf_counter()
    for _ in range(5):
        seq.zero_grad(set_to_none=True)
        seq(x).sum().backward()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_seq = (time.perf_counter() - t0) * 1000.0 / 5.0

    t1 = time.perf_counter()
    for _ in range(5):
        chk.zero_grad(set_to_none=True)
        chk(x).sum().backward()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_chk = (time.perf_counter() - t1) * 1000.0 / 5.0

    speedup = round(t_seq / max(t_chk, 1e-6), 2)
    print(f"SPEED T=192 fwd+bwd | sequential={t_seq:.2f}ms | chunked_4head={t_chk:.2f}ms | speedup={speedup:.2f}x", flush=True)
    return {"seq_ms": round(t_seq, 2), "chunked_ms": round(t_chk, 2), "speedup_x": speedup}


def _bench_memory(dev: torch.device) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for kind in ("chunked_delta", "delta", "attn"):
        entry = {}
        for tname, mode, sl, steps in (
            ("overwrite_T48", "overwrite", 48, 260),
            ("overwrite_T96", "overwrite", 96, 260),
            ("delete_T48", "delete", 48, 220),
        ):
            torch.manual_seed(9701)
            m = AssociativeMemoryHarness(kind, n_keys=16, n_vals=4, d_model=64).to(dev)
            opt = torch.optim.AdamW(m.parameters(), lr=4e-3, weight_decay=1e-4)
            t0 = time.perf_counter()
            for st in range(steps):
                x, y = make_memory_batch(64, seq_len=sl, mode=mode, seed=1000 + st, device=dev)
                loss = F.cross_entropy(m(x), y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            m.eval()
            with torch.inference_mode():
                hits, tot = 0, 0
                for ei in range(8):
                    xe, ye = make_memory_batch(64, seq_len=sl, mode=mode, seed=90000 + ei, device=dev)
                    hits += int((m(xe).argmax(dim=-1) == ye).sum().item())
                    tot += int(ye.numel())
            entry[tname] = {"acc": round(hits / tot, 4), "train_s": round(time.perf_counter() - t0, 2)}
        results[kind] = entry
        print(
            f"MEM {kind:14s} | ov48={entry['overwrite_T48']['acc']*100:5.1f}% ({entry['overwrite_T48']['train_s']}s) | "
            f"ov96={entry['overwrite_T96']['acc']*100:5.1f}% | del48={entry['delete_T48']['acc']*100:5.1f}%",
            flush=True,
        )
    return results


def _bench_factorized_wm(dev: torch.device) -> dict[str, Any]:
    cfg_kd = WorldConfig(family="keys_doors", horizon=10, hidden_confounder_prob=0.1)
    cfg_cc = WorldConfig(family="causal_confound", horizon=8, hidden_confounder_prob=0.5)
    cfg_uc = WorldConfig(family="unseen_combo", horizon=12, hidden_confounder_prob=0.8)
    ds1 = collect_world_transitions(cfg_kd, n_episodes=180, seed=9731)
    ds2 = collect_world_transitions(cfg_cc, n_episodes=120, seed=9732)
    obs_t = torch.tensor(np.concatenate([ds1["obs"], ds2["obs"]]), device=dev)
    act_t = torch.tensor(np.concatenate([ds1["action"], ds2["action"]]), device=dev)
    nxt_t = torch.tensor(np.concatenate([ds1["next_obs"], ds2["next_obs"]]), device=dev)
    rew_t = torch.tensor(np.concatenate([ds1["reward"], ds2["reward"]]), device=dev)

    torch.manual_seed(9733)
    fwm = FactorizedCausalWorldModel(d_hidden=48).to(dev)
    opt = torch.optim.AdamW(fwm.parameters(), lr=3e-3, weight_decay=1e-4)
    n = obs_t.shape[0]
    for _ in range(400):
        idx = torch.randint(0, n, (128,), device=dev)
        loss = fwm.forward_loss(obs_t[idx], act_t[idx], nxt_t[idx], rew_t[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    fwm.eval()

    out = {}
    for ename, cfg in (("keys_doors", cfg_kd), ("unseen_combo", cfg_uc)):
        tot_r, goals = 0.0, 0
        for ep in range(32):
            env = JanusWorld(cfg, seed=94000 + ep)
            obs = env.reset(seed=94000 + ep)
            for st in range(cfg.horizon):
                act = fwm.plan_action(obs, horizon=5, n_candidates=96, seed=ep * 100 + st, device=dev)
                obs, r, done, info = env.step(act)
                tot_r += r
                if done:
                    goals += int(bool(info.get("reached_goal")))
                    break
        out[ename] = {"mean_return": round(tot_r / 32.0, 4), "goal_rate": round(goals / 32.0, 4)}
        print(f"FACT_WM {ename:12s} | return={out[ename]['mean_return']:+.3f} | goal_rate={out[ename]['goal_rate']*100:5.1f}%", flush=True)
    return out


def main() -> None:
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0_temp = _gpu_temp_c()
    if t0_temp is not None and t0_temp > 82.0:
        raise RuntimeError(f"GPU too hot: {t0_temp}C")

    res = {
        "schema": "dia97-chunked-deltanet-and-factorized-wm-v1",
        "device": str(dev),
        "speed_benchmark": _bench_speed(dev),
        "memory_benchmark": _bench_memory(dev),
        "factorized_world_model": _bench_factorized_wm(dev),
        "gpu_temp_end_c": _gpu_temp_c(),
    }
    out_p = REPO_ROOT / "Experiment Result" / "Gauntlet" / "DIA97" / "summary.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print("SAVED:", out_p)


if __name__ == "__main__":
    main()
