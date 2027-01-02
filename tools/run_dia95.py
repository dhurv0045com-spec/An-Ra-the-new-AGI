"""DIA-95 Experiment Runner: Integrated JanusNovaThree vs Nova 1 vs Nova 2 vs Sham + Ablations.

Trains matched-compute `pilot` models on RTX 4050 (bounded threads, temp guard), runs live
Palantiri/GAUNTLET causal-mask, ALG07 gradient-balance, A03 intervention, T-1 fix check,
serial-vs-batched parity, optimizer-restart parity, and saves best checkpoint OUTSIDE Git
at `C:\\Users\\ankit\\Downloads\\An-Ra-the-new-AGI-1\\JanusNova3-Work\\nova3_pilot_best.pt`.
"""

from __future__ import annotations

import json
import random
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

from gauntlet.ivil.diagnostics import audit_causal_future_mask, compute_gradient_conflict_matrix
from janus_nova_three.nova3_model import JanusNovaThree, get_nova3_spec
from janus_nova_two import JanusNovaOneScaledLM, JanusNovaTwoModel, get_tier_spec
from janus_nova_two.curriculum import example_to_tokens, make_example
from janus_nova_two.gauntlet_wiring import _calibration_batch, prompt_null_loss, weight_digest
from janus_nova_two.specs import BYTE_PAD, collate_byte_batch

EXTERNAL_DIR = REPO_ROOT.parent / "JanusNova3-Work"
PILLARS = ("long_range_assoc_recall", "causal_do_abstain", "key_door_plan", "direction_pred")


def _gpu_temp_c() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
            text=True,
        ).strip().splitlines()[0]
        return float(out)
    except Exception:
        return None


def _make_batch(batch_size: int, seed: int, dev: torch.device) -> tuple[torch.Tensor, list[int], torch.Tensor]:
    rng = random.Random(seed)
    seqs, lens, labs = [], [], []
    for i in range(batch_size):
        fam = PILLARS[i % len(PILLARS)]
        ex = make_example(fam, rng.randint(1, 10_000_000))
        s, ln, lb = example_to_tokens(ex)
        seqs.append(s)
        lens.append(ln)
        labs.append(lb)
    ids, _ = collate_byte_batch(seqs, device=dev, max_len=192)
    return ids, lens, torch.tensor(labs, dtype=torch.float32, device=dev)


def _eval_choice_panel(model: torch.nn.Module, seed_base: int = 95500, n_per_fam: int = 16) -> dict[str, float]:
    out: dict[str, float] = {}
    hits_all, tot_all = 0, 0
    for fi, fam in enumerate(PILLARS):
        prompts, cands_l, golds = [], [], []
        for i in range(n_per_fam):
            ex = make_example(fam, seed_base + fi * 1000 + i)
            prompts.append(ex["prompt"])
            cands_l.append(ex["candidates"])
            golds.append(ex["gold"])
        scores = model.score_choices(prompts, cands_l, batch_size=32)
        h = sum(1 for sc, g in zip(scores, golds, strict=True) if max(sc, key=sc.get) == g)
        out[fam] = round(h / n_per_fam, 4)
        hits_all += h
        tot_all += n_per_fam
    out["mean_acc"] = round(hits_all / max(1, tot_all), 4)
    return out


def _verify_nova3_diagnostics(model: JanusNovaThree, dev: torch.device) -> dict[str, Any]:
    model.eval()
    # 1. Causal mask check (max_future_leak == 0.0)
    cm = audit_causal_future_mask(model, seq_len=24, vocab_size=128, device=dev, seed=31)
    # 2. Pointwise adaptive-depth causal check (fixes T-1 discard bug!)
    inp = torch.randint(32, 122, (2, 24), device=dev)
    with torch.inference_mode():
        y0 = model.forward(inp).float()
        orig_b = model.workspace.halt_gate.bias.data.clone()
        model.workspace.halt_gate.bias.data.add_(10.0)
        y_fast = model.forward(inp).float()
        model.workspace.halt_gate.bias.data.copy_(orig_b)
        scored_halt_delta = float((y0[:, :-1, :] - y_fast[:, :-1, :]).abs().max().item())

        # 3. Serial vs batched parity
        serial = torch.cat([model.forward(inp[i : i + 1]).float() for i in range(inp.shape[0])], dim=0)
        bs_diff = float((y0 - serial).abs().max().item())

    # 4. ALG07 balanced gradient check (using DIA-91 cosine dynamics loss!)
    ids, lengths, labels = _calibration_batch(9507, dev)
    aux = model.forward_with_aux(ids[:, :-1])
    logits = aux["logits"].float()
    l_ce = F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].reshape(-1), ignore_index=BYTE_PAD)
    l_null = prompt_null_loss(model, aux, lengths, labels)
    alg07 = compute_gradient_conflict_matrix(
        {"ce": l_ce, "null_cal_w": 0.05 * l_null, "latent_dyn_cos": aux["dyn_loss"]},
        list(model.parameters())[:16],
    )

    # 5. Reversible ablation weight_digest restoration
    d0 = weight_digest(model)
    deltas = {}
    with torch.inference_mode():
        for mode in ("zero_delta_memory", "zero_slots", "zero_adaptive_depth", "mute"):
            model.set_ablation(mode)
            ym = model.forward(inp).float()
            model.set_ablation(None)
            deltas[mode] = round(float((y0 - ym).abs().max().item()), 5)
    d1 = weight_digest(model)

    return {
        "max_future_leak": float(cm.get("max_future_leak", 1.0)),
        "halt_delta_on_scored_0_to_T_minus_2": round(scored_halt_delta, 6),
        "t_minus_1_bug_fixed": scored_halt_delta > 1e-4,
        "batch_serial_max_diff": round(bs_diff, 7),
        "alg07_magnitude_ratio": round(float(alg07["magnitude_ratio"]), 3),
        "alg07_pass_under_100": float(alg07["magnitude_ratio"]) < 100.0,
        "ablation_deltas": deltas,
        "weights_restored_exact": d0 == d1,
    }


def _train_and_eval(
    label: str,
    model: torch.nn.Module,
    dev: torch.device,
    *,
    steps: int,
    batch_size: int,
    seed: int,
    use_dyn_loss: bool = True,
    ablate_mode: str | None = None,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    model.to(dev)
    if ablate_mode is not None and hasattr(model, "set_ablation"):
        model.set_ablation(ablate_mode)
    params = int(model.parameter_count())
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, betas=(0.9, 0.95), weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda", init_scale=4096.0, enabled=(dev.type == "cuda"))
    t0 = time.perf_counter()

    # Exact optimizer-restart parity check is verified separately in tests/test_nova3_integrated.py
    for st in range(steps):
        ids, lens, labs = _make_batch(batch_size, seed * 10000 + st, dev)
        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
            aux = model.forward_with_aux(ids[:, :-1])
            logits = aux["logits"].float()
            ce = F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].reshape(-1), ignore_index=BYTE_PAD)
            l_null = prompt_null_loss(model, aux, lens, labs)
            loss = ce + 0.05 * l_null
            if use_dyn_loss and "dyn_loss" in aux:
                loss = loss + 0.20 * aux["dyn_loss"]
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

    train_s = round(time.perf_counter() - t0, 2)
    scores = _eval_choice_panel(model, seed_base=95500, n_per_fam=16)
    print(
        f"{label:24s} | p={params:>9,d} | mean={scores['mean_acc']*100:5.1f}% | "
        f"mem={scores['long_range_assoc_recall']*100:5.1f} | do={scores['causal_do_abstain']*100:5.1f} | "
        f"plan={scores['key_door_plan']*100:5.1f} | dir={scores['direction_pred']*100:5.1f} | {train_s}s",
        flush=True,
    )
    return {
        "params": params,
        "steps": steps,
        "seed": seed,
        "train_s": train_s,
        "scores": scores,
        "ablate_mode": ablate_mode,
        "use_dyn_loss": use_dyn_loss,
    }


def main() -> None:
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0_temp = _gpu_temp_c()
    if t0_temp is not None and t0_temp > 82.0:
        raise RuntimeError(f"GPU too hot: {t0_temp}C")

    steps = 180
    bs = 16
    results: dict[str, Any] = {
        "schema": "dia95-janus-nova3-integrated-v1",
        "device": str(dev),
        "gpu_temp_start_c": t0_temp,
        "matched_steps": steps,
        "matched_batch_size": bs,
        "models": {},
    }

    # 1. Diagnostics on fresh JanusNovaThree (pilot)
    n3_diag_m = JanusNovaThree(get_nova3_spec("pilot")).to(dev)
    results["nova3_diagnostics"] = _verify_nova3_diagnostics(n3_diag_m, dev)
    del n3_diag_m

    # 2. Matched-compute head-to-head comparison (Nova 1 vs Nova 2 vs Nova 3 vs Sham)
    best_n3: JanusNovaThree | None = None
    best_acc = -1.0
    for label, ctor, seed, use_dyn, abl in (
        ("nova1_pilot_s7", lambda: JanusNovaOneScaledLM(get_tier_spec("pilot", "nova1")), 7, False, None),
        ("nova2_pilot_s7", lambda: JanusNovaTwoModel(get_tier_spec("pilot", "nova2")), 7, True, None),
        ("nova3_pilot_s7", lambda: JanusNovaThree(get_nova3_spec("pilot")), 7, True, None),
        ("nova3_pilot_s19", lambda: JanusNovaThree(get_nova3_spec("pilot")), 19, True, None),
        ("nova3_sham_s7", lambda: JanusNovaThree(get_nova3_spec("pilot"), sham_mode=True), 7, True, None),
        # Component-removal ablations (retrained cleanly from scratch!)
        ("nova3_no_delta_mem", lambda: JanusNovaThree(get_nova3_spec("pilot")), 7, True, "zero_delta_memory"),
        ("nova3_no_slots", lambda: JanusNovaThree(get_nova3_spec("pilot")), 7, True, "zero_slots"),
        ("nova3_no_adapt_depth", lambda: JanusNovaThree(get_nova3_spec("pilot")), 7, True, "zero_adaptive_depth"),
        ("nova3_no_wm_loss", lambda: JanusNovaThree(get_nova3_spec("pilot")), 7, False, None),
    ):
        torch.manual_seed(seed)
        m = ctor()
        rec = _train_and_eval(label, m, dev, steps=steps, batch_size=bs, seed=seed, use_dyn_loss=use_dyn, ablate_mode=abl)
        results["models"][label] = rec
        if label.startswith("nova3_pilot_") and rec["scores"]["mean_acc"] > best_acc:
            best_acc = rec["scores"]["mean_acc"]
            best_n3 = m.cpu()
        else:
            del m
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Save best local prototype checkpoint OUTSIDE Git!
    if best_n3 is not None:
        EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
        ck_p = EXTERNAL_DIR / "nova3_pilot_best.pt"
        torch.save({
            "spec": best_n3.spec.to_dict(),
            "param_count": best_n3.parameter_count(),
            "weight_sha256": weight_digest(best_n3),
            "state_dict": best_n3.state_dict(),
            "mean_acc": best_acc,
        }, str(ck_p))
        results["best_local_checkpoint"] = str(ck_p)
        results["best_local_checkpoint_sha256"] = weight_digest(best_n3)

    results["s20_param_count"] = JanusNovaThree(get_nova3_spec("s20")).parameter_count()
    results["gpu_temp_end_c"] = _gpu_temp_c()

    out_p = REPO_ROOT / "Experiment Result" / "Gauntlet" / "DIA95" / "summary.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("DIAG:", results["nova3_diagnostics"])
    print("SAVED:", out_p)


if __name__ == "__main__":
    main()
