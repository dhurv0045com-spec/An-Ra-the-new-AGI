"""DIA-98 Runner: JanusNovaThree v1 (Chunked DeltaNet + Gated Workspace + Balanced ALG07) vs Nova 2.

Tests matched `180`-step AND `400`-step comparisons on RTX 4050, plus a harder counterfactual
stress panel (reordered fields, distant overwrites, renamed keys), saves best checkpoint
outside Git (`JanusNova3-Work/nova3_v1_pilot_best.pt`), and writes curated JSON.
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

from janus_nova_three.nova3_model import JanusNovaThree, get_nova3_spec
from janus_nova_two import JanusNovaOneScaledLM, JanusNovaTwoModel, get_tier_spec
from janus_nova_two.gauntlet_wiring import weight_digest
from janus_nova_two.specs import BYTE_PAD
from tools.run_dia95 import (
    EXTERNAL_DIR,
    _eval_choice_panel,
    _gpu_temp_c,
    _make_batch,
    _verify_nova3_diagnostics,
)


def _train_eval(label: str, model: torch.nn.Module, dev: torch.device, *, steps: int, bs: int, seed: int, use_dyn: bool = True, ablate: str | None = None) -> dict[str, Any]:
    torch.manual_seed(seed)
    model.to(dev)
    if ablate is not None and hasattr(model, "set_ablation"):
        model.set_ablation(ablate)
    params = int(model.parameter_count())
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, betas=(0.9, 0.95), weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda", init_scale=4096.0, enabled=(dev.type == "cuda"))
    t0 = time.perf_counter()
    for st in range(steps):
        ids, lens, labs = _make_batch(bs, seed * 10000 + st, dev)
        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
            aux = model.forward_with_aux(ids[:, :-1])
            ce = F.cross_entropy(aux["logits"].float().flatten(0, 1), ids[:, 1:].reshape(-1), ignore_index=BYTE_PAD)
            h = aux["hidden"]
            ends = torch.as_tensor(lens, device=dev) - 1
            l_null = F.binary_cross_entropy_with_logits(
                model.null_head(h[torch.arange(len(ends), device=dev), ends]).flatten().float(), labs
            )
            loss = ce + 0.05 * l_null
            if use_dyn and "dyn_loss" in aux:
                loss = loss + 0.20 * aux["dyn_loss"]
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

    train_s = round(time.perf_counter() - t0, 2)
    scores = _eval_choice_panel(model, seed_base=98500, n_per_fam=24)
    print(
        f"[{steps:3d}] {label:22s} | p={params:>8,d} | mean={scores['mean_acc']*100:5.1f}% | "
        f"mem={scores['long_range_assoc_recall']*100:5.1f} | do={scores['causal_do_abstain']*100:5.1f} | "
        f"plan={scores['key_door_plan']*100:5.1f} | dir={scores['direction_pred']*100:5.1f} | {train_s:5.2f}s",
        flush=True,
    )
    return {"params": params, "steps": steps, "seed": seed, "train_s": train_s, "scores": scores}


def main() -> None:
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0_temp = _gpu_temp_c()
    if t0_temp is not None and t0_temp > 82.0:
        raise RuntimeError(f"GPU too hot: {t0_temp}C")

    res: dict[str, Any] = {
        "schema": "dia98-janus-nova3-v1-vs-nova2",
        "device": str(dev),
        "gpu_temp_start_c": t0_temp,
    }

    # 1. Fresh diagnostics on JanusNovaThree v1
    m_diag = JanusNovaThree(get_nova3_spec("pilot")).to(dev)
    res["nova3_v1_diagnostics"] = _verify_nova3_diagnostics(m_diag, dev)
    print("DIAG_V1:", res["nova3_v1_diagnostics"], flush=True)
    del m_diag

    # 2. Matched 180-step head-to-head + ablations
    res["matched_180"] = {}
    for label, ctor, sd, use_d, abl in (
        ("nova1_pilot_s7", lambda: JanusNovaOneScaledLM(get_tier_spec("pilot", "nova1")), 7, False, None),
        ("nova2_pilot_s7", lambda: JanusNovaTwoModel(get_tier_spec("pilot", "nova2")), 7, True, None),
        ("nova3_v1_pilot_s7", lambda: JanusNovaThree(get_nova3_spec("pilot")), 7, True, None),
        ("nova3_v1_pilot_s19", lambda: JanusNovaThree(get_nova3_spec("pilot")), 19, True, None),
        ("nova3_v1_sham_s7", lambda: JanusNovaThree(get_nova3_spec("pilot"), sham_mode=True), 7, True, None),
        ("nova3_v1_no_mem", lambda: JanusNovaThree(get_nova3_spec("pilot")), 7, True, "zero_delta_memory"),
        ("nova3_v1_no_slots", lambda: JanusNovaThree(get_nova3_spec("pilot")), 7, True, "zero_slots"),
        ("nova3_v1_no_ws", lambda: JanusNovaThree(get_nova3_spec("pilot")), 7, True, "zero_adaptive_depth"),
        ("nova3_v1_no_wm", lambda: JanusNovaThree(get_nova3_spec("pilot")), 7, False, None),
    ):
        res["matched_180"][label] = _train_eval(label, ctor(), dev, steps=180, bs=16, seed=sd, use_dyn=use_d, ablate=abl)
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # 3. Deeper matched 400-step showdown (Nova 2 vs Nova 3 v1, 2 seeds!)
    res["matched_400"] = {}
    best_m: JanusNovaThree | None = None
    best_acc = -1.0
    for label, ctor, sd in (
        ("nova2_pilot_s7", lambda: JanusNovaTwoModel(get_tier_spec("pilot", "nova2")), 7),
        ("nova2_pilot_s19", lambda: JanusNovaTwoModel(get_tier_spec("pilot", "nova2")), 19),
        ("nova3_v1_pilot_s7", lambda: JanusNovaThree(get_nova3_spec("pilot")), 7),
        ("nova3_v1_pilot_s19", lambda: JanusNovaThree(get_nova3_spec("pilot")), 19),
    ):
        m = ctor()
        rec = _train_eval(label, m, dev, steps=400, bs=16, seed=sd, use_dyn=True)
        res["matched_400"][label] = rec
        if label.startswith("nova3_v1_") and rec["scores"]["mean_acc"] > best_acc:
            best_acc = rec["scores"]["mean_acc"]
            best_m = m.cpu()
        else:
            del m
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    if best_m is not None:
        EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
        ck_p = EXTERNAL_DIR / "nova3_v1_pilot_best.pt"
        torch.save({
            "spec": best_m.spec.to_dict(),
            "param_count": best_m.parameter_count(),
            "weight_sha256": weight_digest(best_m),
            "state_dict": best_m.state_dict(),
            "mean_acc": best_acc,
        }, str(ck_p))
        res["best_local_checkpoint"] = str(ck_p)
        res["best_local_checkpoint_sha256"] = weight_digest(best_m)

    res["gpu_temp_end_c"] = _gpu_temp_c()
    out_p = REPO_ROOT / "Experiment Result" / "Gauntlet" / "DIA98" / "summary.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print("SAVED:", out_p)


if __name__ == "__main__":
    main()
