"""DIA-94 Experiment Runner: Pointwise Adaptive Compute, Continual Transfer & Meta-Adaptation.

Runs on RTX 4050 (bounded threads, temp guard) and saves curated results to
`Experiment Result/Gauntlet/DIA94/summary.json`.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from janus_nova_three.adaptive_transfer import (
    AdaptiveMultiHopSolver,
    ModularTransferNet,
    make_continual_rule_batch,
    make_mixed_hop_batch,
)


def _gpu_temp_c() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
            text=True,
        ).strip().splitlines()[0]
        return float(out)
    except Exception:
        return None


def _run_adaptive_depth_experiment(dev: torch.device) -> dict[str, Any]:
    """Compare Fixed K=1 vs Fixed K=4 vs Adaptive (learned halting + small compute cost)."""
    results: dict[str, Any] = {}
    for name, fixed_k, step_pen in (("fixed_K1", 1, 0.0), ("fixed_K4", 4, 0.0), ("adaptive_ACT", None, 0.02)):
        torch.manual_seed(9401)
        m = AdaptiveMultiHopSolver(n_nodes=8, n_vals=4, d_model=64, max_steps=4).to(dev)
        m.ws.ablate_fixed_k = fixed_k
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
        t0 = time.perf_counter()
        for st in range(360):
            x, y, _h = make_mixed_hop_batch(64, seed=2000 + st, device=dev)
            logits, _hp, es = m(x)
            loss = F.cross_entropy(logits, y) + step_pen * es.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        train_s = round(time.perf_counter() - t0, 2)

        m.eval()
        with torch.inference_mode():
            xe, ye, he = make_mixed_hop_batch(512, seed=94999, device=dev)
            t1 = time.perf_counter()
            le, _hp, ese = m(xe)
            lat_ms = (time.perf_counter() - t1) * 1000.0
            preds = le.argmax(dim=-1)
            ok = (preds == ye).float()
            acc_1 = float(ok[he == 1].mean().item())
            acc_3 = float(ok[he == 3].mean().item())
            es_1 = float(ese[he == 1].mean().item())
            es_3 = float(ese[he == 3].mean().item())
            # Verify halting ACTUALLY affects output logits!
            halt_causal_delta = 0.0
            if fixed_k is None:
                orig_b = m.ws.halt_gate.bias.data.clone()
                m.ws.halt_gate.bias.data.add_(10.0)
                le_fast, _, _ = m(xe)
                m.ws.halt_gate.bias.data.copy_(orig_b)
                halt_causal_delta = float((le - le_fast).abs().max().item())

        results[name] = {
            "overall_acc": round(float(ok.mean().item()), 4),
            "acc_1hop_easy": round(acc_1, 4),
            "acc_3hop_hard": round(acc_3, 4),
            "mean_steps_1hop": round(es_1, 3),
            "mean_steps_3hop": round(es_3, 3),
            "halt_causal_logit_delta": round(halt_causal_delta, 5),
            "train_s": train_s,
            "eval_ms": round(lat_ms, 2),
        }
        print(
            f"ADAPT {name:12s} | all={results[name]['overall_acc']*100:5.1f}% | "
            f"1hop={acc_1*100:5.1f}% ({es_1:.2f}st) | 3hop={acc_3*100:5.1f}% ({es_3:.2f}st) | "
            f"halt_delta={halt_causal_delta:.4f}",
            flush=True,
        )
    return results


def _eval_continual(net: ModularTransferNet, task_id: int, dev: torch.device, use_adapter: bool = True) -> float:
    net.eval()
    with torch.inference_mode():
        xe, ye = make_continual_rule_batch(task_id, 512, seed=99000 + task_id, device=dev)
        return float((net(xe, task_id, use_adapter=use_adapter).argmax(dim=-1) == ye).float().mean().item())


def _run_continual_transfer(dev: torch.device) -> dict[str, Any]:
    """Sequential World A -> B -> C -> D transfer under strictly matched steps per task."""
    steps_per_task = 160
    results: dict[str, Any] = {}

    for method in ("from_scratch", "naive_finetune", "episodic_replay", "modular_consolidation", "consolidate_after_ABC"):
        torch.manual_seed(9411)
        net = ModularTransferNet(in_dim=16, d_model=64, n_tasks=4, out_dim=4).to(dev)
        replay_buf: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        curves_d: list[float] = []
        steps_to_80_d: int | None = None

        for tid in range(4):
            if method == "from_scratch" and tid > 0:
                torch.manual_seed(9411 + tid)
                net = ModularTransferNet(in_dim=16, d_model=64, n_tasks=4, out_dim=4).to(dev)

            if (method == "modular_consolidation" and tid > 0) or (method == "consolidate_after_ABC" and tid >= 3):
                # Freeze shared core after World A (premature!) or after diverse Worlds A+B+C!
                for p in net.core.parameters():
                    p.requires_grad = False
                for prev in range(tid):
                    for p in net.adapters[prev].parameters():
                        p.requires_grad = False
                    for p in net.heads[prev].parameters():
                        p.requires_grad = False
                params = list(net.adapters[tid].parameters()) + list(net.heads[tid].parameters())
            else:
                for p in net.parameters():
                    p.requires_grad = True
                params = [p for p in net.parameters() if p.requires_grad]

            opt = torch.optim.AdamW(params, lr=5e-3, weight_decay=1e-4)
            use_adp = method in ("modular_consolidation", "consolidate_after_ABC")
            # For naive_finetune & episodic_replay, share head 0 across tasks? No, per-task heads isolate representation transfer
            for st in range(steps_per_task):
                x, y = make_continual_rule_batch(tid, 64, seed=3000 + tid * 500 + st, device=dev)
                loss = F.cross_entropy(net(x, tid, use_adapter=use_adp), y)
                if method in ("episodic_replay", "consolidate_after_ABC") and replay_buf and tid < 3:
                    for pt, (rx, ry) in replay_buf.items():
                        loss = loss + 0.35 * F.cross_entropy(net(rx, pt, use_adapter=use_adp), ry)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

                if tid == 3 and ((st + 1) % 20 == 0 or st == 0):
                    acc_d = _eval_continual(net, 3, dev, use_adapter=use_adp)
                    curves_d.append(round(acc_d, 4))
                    if steps_to_80_d is None and acc_d >= 0.80:
                        steps_to_80_d = st + 1
                    net.train()

            # Save small replay buffer for replay control
            if method in ("episodic_replay", "consolidate_after_ABC"):
                replay_buf[tid] = make_continual_rule_batch(tid, 64, seed=8800 + tid, device=dev)

        use_adp = method in ("modular_consolidation", "consolidate_after_ABC")
        ret = {f"W{t}": round(_eval_continual(net, t, dev, use_adapter=use_adp), 4) for t in range(4)}
        mean_abc = round((ret["W0"] + ret["W1"] + ret["W2"]) / 3.0, 4)
        results[method] = {
            "final_acc": ret,
            "mean_retention_ABC": mean_abc,
            "worldD_final": ret["W3"],
            "worldD_steps_to_80": steps_to_80_d,
            "worldD_curve": curves_d,
        }
        print(
            f"XFER {method:22s} | A={ret['W0']*100:5.1f}% B={ret['W1']*100:5.1f}% C={ret['W2']*100:5.1f}% "
            f"(ret={mean_abc*100:5.1f}%) | D={ret['W3']*100:5.1f}% | s@80={steps_to_80_d}",
            flush=True,
        )
    return results


def main() -> None:
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0_temp = _gpu_temp_c()
    if t0_temp is not None and t0_temp > 82.0:
        raise RuntimeError(f"GPU too hot: {t0_temp}C")

    res = {
        "schema": "dia94-adaptive-transfer-v1",
        "device": str(dev),
        "gpu_temp_start_c": t0_temp,
        "adaptive_depth": _run_adaptive_depth_experiment(dev),
        "continual_transfer": _run_continual_transfer(dev),
        "gpu_temp_end_c": _gpu_temp_c(),
    }
    out_p = REPO_ROOT / "Experiment Result" / "Gauntlet" / "DIA94" / "summary.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print("SAVED:", out_p)


if __name__ == "__main__":
    main()
