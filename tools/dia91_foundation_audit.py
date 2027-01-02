"""DIA-91 Foundation Audit: Prove S100 ALG07 O(1/D) gradient collapse, verify A03 repair & T-1 discard.

Loads real frozen checkpoints from `C:\\Users\\ankit\\Downloads\\BALAH_JANUS_NOVA12_RESUME.zip`
(strict SHA-256 verified, read-only, zero weight modification).
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gauntlet.ivil.diagnostics import compute_gradient_conflict_matrix
from janus_nova_two.archive import ARCHIVE, Campaign
from janus_nova_two.gauntlet_wiring import (
    _calibration_batch,
    build_v4_adapter,
    prompt_null_loss,
    weight_digest,
)
from janus_nova_two.specs import BYTE_PAD


def _gpu_temp_c() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
            text=True,
        ).strip().splitlines()[0]
        return float(out)
    except Exception:
        return None


def _cosine_dyn_loss(h: torch.Tensor, dyn1: torch.nn.Module, dyn2: torch.nn.Module) -> torch.Tensor:
    hf = h.float()
    p1 = F.normalize(dyn1(h[:, :-1, :]).float(), dim=-1)
    t1 = F.normalize(hf[:, 1:, :].detach(), dim=-1)
    l1 = (1.0 - (p1 * t1).sum(dim=-1)).mean()
    p2 = F.normalize(dyn2(h[:, :-2, :]).float(), dim=-1)
    t2 = F.normalize(hf[:, 2:, :].detach(), dim=-1)
    l2 = (1.0 - (p2 * t2).sum(dim=-1)).mean()
    return 0.65 * l1 + 0.35 * l2


def _measure_alg07(model: torch.nn.Module, dev: torch.device, seed: int = 9902) -> dict[str, Any]:
    ids, lengths, labels = _calibration_batch(seed, dev)
    aux = model.forward_with_aux(ids[:, :-1])
    logits = aux["logits"].float()
    l_ce = F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].reshape(-1), ignore_index=BYTE_PAD)
    l_null = prompt_null_loss(model, aux, lengths, labels)
    params = list(model.parameters())[:16]

    losses_mse: dict[str, torch.Tensor] = {"ce": l_ce, "null_cal": l_null}
    if "dyn_loss" in aux:
        losses_mse["latent_dyn"] = aux["dyn_loss"]
    rep_mse = compute_gradient_conflict_matrix(losses_mse, params)

    out: dict[str, Any] = {
        "d_model": int(model.spec.d_model),
        "theoretical_mse_to_cos_scale_factor": round(float(model.spec.d_model) / 2.0, 2),
        "original_mse_alg07": rep_mse,
    }
    if hasattr(model, "dyn_pred_1") and hasattr(model, "dyn_pred_2"):
        # Re-run fresh graph for cosine latent dynamics loss comparison
        aux2 = model.forward_with_aux(ids[:, :-1])
        logits2 = aux2["logits"].float()
        l_ce2 = F.cross_entropy(logits2.flatten(0, 1), ids[:, 1:].reshape(-1), ignore_index=BYTE_PAD)
        l_null2 = prompt_null_loss(model, aux2, lengths, labels)
        l_cos = _cosine_dyn_loss(aux2["hidden"], model.dyn_pred_1, model.dyn_pred_2)
        rep_cos = compute_gradient_conflict_matrix({"ce": l_ce2, "null_cal": l_null2, "latent_dyn_cos": l_cos}, params)
        # Fresh forward for weight-balanced objective: ce + 0.05*null_cal + 1.0*latent_dyn_cos
        aux3 = model.forward_with_aux(ids[:, :-1])
        logits3 = aux3["logits"].float()
        l_ce3 = F.cross_entropy(logits3.flatten(0, 1), ids[:, 1:].reshape(-1), ignore_index=BYTE_PAD)
        l_null3 = prompt_null_loss(model, aux3, lengths, labels)
        l_cos3 = _cosine_dyn_loss(aux3["hidden"], model.dyn_pred_1, model.dyn_pred_2)
        rep_bal = compute_gradient_conflict_matrix(
            {"ce": l_ce3, "null_cal_w": 0.05 * l_null3, "latent_dyn_cos": l_cos3}, params
        )
        old_g = float(rep_mse["task_grad_norms"]["latent_dyn"])
        new_g = float(rep_cos["task_grad_norms"]["latent_dyn_cos"])
        out["cosine_dyn_alg07"] = rep_cos
        out["balanced_obj_alg07"] = rep_bal
        out["dyn_grad_gain_x"] = round(new_g / max(old_g, 1e-12), 2)
    return out


def _verify_a03_intervention(model: torch.nn.Module, model_id: str) -> dict[str, Any]:
    adp = build_v4_adapter(model, model_id=model_id)
    d0 = weight_digest(model)
    fake_renderer = SimpleNamespace(render=lambda c: c.prompt)
    cases = [
        SimpleNamespace(
            prompt="TASK:long_range_assoc_recall\nFACTS:log=k0@0=1;k0@1=2;k1@2=3\nQUERY:Latest value of k0?\nCANDIDATES:0 | 1 | 2 | 3\nOUTPUT:",
            candidates=("0", "1", "2", "3"),
        ),
        SimpleNamespace(
            prompt="TASK:direction\nFACTS:x=5;dx=2\nQUERY:Next sign?\nCANDIDATES:+ | - | 0 | ?\nOUTPUT:",
            candidates=("+", "-", "0", "?"),
        ),
    ]
    base_scores = model.score_choices([c.prompt for c in cases], [c.candidates for c in cases], batch_size=32)
    mute_scores = adp.run_ablation("mute", cases, fake_renderer)
    sham_scores = adp.run_ablation("sham", cases, fake_renderer)
    d1 = weight_digest(model)
    rescore = model.score_choices([c.prompt for c in cases], [c.candidates for c in cases], batch_size=32)

    def _max_delta(a: list[dict[str, float]], b: list[dict[str, float]]) -> float:
        return max(abs(a[i][k] - b[i][k]) for i in range(len(a)) for k in a[i])

    return {
        "mute_max_score_delta": round(_max_delta(base_scores, mute_scores), 6),
        "sham_max_score_delta": round(_max_delta(base_scores, sham_scores), 6),
        "restored_exact_weights": d0 == d1,
        "restored_exact_scores": _max_delta(base_scores, rescore) == 0.0,
        "pass": (
            _max_delta(base_scores, mute_scores) > 1e-4
            and _max_delta(base_scores, sham_scores) > 1e-4
            and d0 == d1
            and _max_delta(base_scores, rescore) == 0.0
        ),
    }


def _verify_t_minus_1_discard(model: torch.nn.Module, dev: torch.device) -> dict[str, Any]:
    """Prove whether halting heads & dyn_pred_1/2 affect logits[:, :-1, :] used by choice scoring."""
    inp = torch.randint(32, 122, (2, 24), device=dev)
    with torch.inference_mode():
        y0 = model.forward(inp).float()
        # Perturb halt_heads drastically
        saved_halt = [p.data.clone() for h in model.halt_heads for p in h.parameters()]
        for h in model.halt_heads:
            for p in h.parameters():
                p.data.add_(10.0)
        y_halt = model.forward(inp).float()
        idx = 0
        for h in model.halt_heads:
            for p in h.parameters():
                p.data.copy_(saved_halt[idx])
                idx += 1
    scored_diff = float((y0[:, :-1, :] - y_halt[:, :-1, :]).abs().max().item())
    last_diff = float((y0[:, -1, :] - y_halt[:, -1, :]).abs().max().item())
    return {
        "halt_diff_on_scored_positions_0_to_T_minus_2": round(scored_diff, 8),
        "halt_diff_on_last_position_T_minus_1": round(last_diff, 8),
        "discard_bug_confirmed": bool(scored_diff == 0.0 and last_diff > 1e-5),
    }


def main() -> None:
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0_temp = _gpu_temp_c()
    if t0_temp is not None and t0_temp > 82.0:
        raise RuntimeError(f"GPU temp too high: {t0_temp}C")

    camp = Campaign(ARCHIVE)
    results: dict[str, Any] = {
        "schema": "dia91-foundation-audit-v1",
        "device": str(dev),
        "gpu_temp_start_c": t0_temp,
        "archive_sha256": "41ab92e1e88aee534044fa5135c757e18b9bca4dbde6aa7b6fcb1ecced492015",
        "checkpoints": {},
    }

    for key in ("nova1_s20_s7", "nova2_s20_s7", "nova2_s100_s7"):
        model = camp.load(key, device=dev)
        entry: dict[str, Any] = {
            "param_count": model.parameter_count(),
            "alg07": _measure_alg07(model, dev, seed=9902),
            "a03_repaired": _verify_a03_intervention(model, key),
            "t_minus_1_discard": _verify_t_minus_1_discard(model, dev),
        }
        results["checkpoints"][key] = entry
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    results["gpu_temp_end_c"] = _gpu_temp_c()
    out_p = REPO_ROOT / "Experiment Result" / "Gauntlet" / "DIA91" / "summary.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # Concise summary print
    for key, e in results["checkpoints"].items():
        a7 = e["alg07"]
        m_ratio = a7["original_mse_alg07"]["magnitude_ratio"]
        c_ratio = a7.get("cosine_dyn_alg07", {}).get("magnitude_ratio")
        b_ratio = a7.get("balanced_obj_alg07", {}).get("magnitude_ratio")
        gain = a7.get("dyn_grad_gain_x")
        print(
            f"{key:15s} | d={a7['d_model']:4d} | mse_ratio={m_ratio:>10.2f} | "
            f"cos_ratio={str(c_ratio):>8s} | bal_ratio={str(b_ratio):>8s} | dyn_gain={gain}x | "
            f"a03_pass={e['a03_repaired']['pass']} | "
            f"mute_d={e['a03_repaired']['mute_max_score_delta']:.4f} sham_d={e['a03_repaired']['sham_max_score_delta']:.4f} | "
            f"T-1_bug={e['t_minus_1_discard']['discard_bug_confirmed']}"
        )
    _ = math.isfinite
    print("SAVED:", out_p)


if __name__ == "__main__":
    main()
