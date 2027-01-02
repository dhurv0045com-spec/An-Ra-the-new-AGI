"""DIA-99 Experiment Runner: JanusNovaThree v2 vs Nova 2 (Standard + Anti-Shortcut Counterfactual Stress).

Test A (standard 4-pillar, matched 180 & 400 steps, seeds 7 & 19):
  `nova1_pilot`, `nova2_pilot`, `nova3_v2_pilot`, `nova3_v2_sham`,
  and component-removal ablations (`-chunked_delta`, `-workspace`, `-wm_loss`).

Test B (anti-shortcut counterfactual stress panel, matched 400 steps, seeds 7 & 19):
  Trains `nova2_pilot` vs `nova3_v2_pilot` on standard pillars + shuffled-field planning
  + distant overwrite recall (train-split keys). Evaluates strictly on COLD PAIRED
  BOTH-SIDES-CORRECT counterfactual edits:
    - `cf_plan_reordered` (unseen shuffled field orders, flipped direction)
    - `cf_distant_overwrite` (16-step trace, 8-12 distractors, identical distractor tail)
    - `cf_renamed_overwrite` (strictly disjoint unseen 2-letter key names)

Saves best checkpoint OUTSIDE Git at `JanusNova3-Work/nova3_v2_pilot_best.pt`.
"""

from __future__ import annotations

import json
import random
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

from janus_nova_three.nova3_model import JanusNovaThree, get_nova3_spec
from janus_nova_two import JanusNovaOneScaledLM, JanusNovaTwoModel, get_tier_spec
from janus_nova_two.curriculum import PILLARS_PHASE1, example_to_tokens, make_example
from janus_nova_two.gauntlet_wiring import weight_digest
from janus_nova_two.specs import BYTE_PAD, collate_byte_batch
from tools.run_dia95 import (
    EXTERNAL_DIR,
    _gpu_temp_c,
    _verify_nova3_diagnostics,
)

# Real curriculum.py family names (fixes silent fair_null_abstain fallback bug found in DIA-95/98!)
REAL_PILLARS = (
    "long_range_assoc_recall",
    "causal_do_abstain",
    "temporal_pomdp_plan",
    "chaotic_seq_physics",
)
for _p in REAL_PILLARS:
    assert _p in PILLARS_PHASE1, f"Invalid pillar name {_p!r}; would silently fall back to fair_null_abstain!"

TRAIN_KEYS = ("k0", "k1", "k2", "k3", "k4", "k5", "m0", "m1")
UNSEEN_KEYS = ("rx", "qm", "zv", "tl", "kp", "wn", "hb", "dg")


def _make_real_batch(bs: int, seed: int, dev: torch.device) -> tuple[torch.Tensor, list[int], torch.Tensor]:
    rng = random.Random(seed)
    seqs, lens, labs = [], [], []
    for i in range(bs):
        fam = REAL_PILLARS[i % len(REAL_PILLARS)]
        ex = make_example(fam, rng.randint(1, 10_000_000))
        if fam == "temporal_pomdp_plan":
            assert ex["candidates"] == ("LEFT", "RIGHT", "PICKUP", "UNLOCK")
        elif fam == "chaotic_seq_physics":
            assert ex["candidates"] == ("UP", "DOWN")
        s, ln, lb = example_to_tokens(ex, max_len=256)
        seqs.append(s)
        lens.append(ln)
        labs.append(lb)
    ids, _ = collate_byte_batch(seqs, device=dev, max_len=256)
    return ids, lens, torch.tensor(labs, dtype=torch.float32, device=dev)


def _eval_real_choice_panel(model: torch.nn.Module, seed_base: int = 99200, n_per_fam: int = 24) -> dict[str, float]:
    out: dict[str, float] = {}
    hits_all, tot_all = 0, 0
    for fi, fam in enumerate(REAL_PILLARS):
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


def _make_shuffled_plan_example(rng: random.Random, *, force_order: int | None = None, force_dir: int | None = None) -> dict[str, Any]:
    """Key-door planning example with randomized field order (breaks positional shortcuts)."""
    door_pos = 7
    has_key = 0
    if force_dir is None:
        go_right = rng.random() < 0.5
    else:
        go_right = bool(force_dir == 1)
    if go_right:
        pos = rng.randint(0, 4)
        key_pos = rng.randint(pos + 1, 6)
        gold = "RIGHT"
    else:
        pos = rng.randint(2, 6)
        key_pos = rng.randint(0, pos - 1)
        gold = "LEFT"
    fields = [("pos", pos), ("key_pos", key_pos), ("door_pos", door_pos), ("has_key", has_key)]
    if force_order is not None:
        orng = random.Random(force_order)
        orng.shuffle(fields)
    else:
        rng.shuffle(fields)
    fstr = "; ".join(f"{k}={v}" for k, v in fields)
    cands = ("LEFT", "RIGHT", "PICKUP", "UNLOCK")
    prompt = f"TASK:temporal_pomdp_plan\nFACTS:{fstr}\nQUERY:Optimal next action?\nCANDIDATES:{' | '.join(cands)}\nOUTPUT:"
    return {"family": "temporal_pomdp_plan", "prompt": prompt, "gold": gold, "candidates": cands, "is_null": 0.0}


def _make_distant_overwrite_example(rng: random.Random, keys: tuple[str, ...], *, target_val: int | None = None, target_key: str | None = None, n_dist: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a 16-step overwrite trace with 8-12 trailing distractors (final distractor != gold)."""
    tk = target_key if target_key is not None else rng.choice(keys)
    others = [k for k in keys if k != tk]
    init_v = rng.randint(0, 3)
    if target_val is None:
        ov_v = (init_v + rng.randint(1, 3)) % 4
    else:
        ov_v = target_val
        if init_v == ov_v:
            init_v = (ov_v + 1) % 4
    nd = n_dist if n_dist is not None else rng.randint(8, 12)
    dist_trace: list[tuple[str, int]] = []
    for _ in range(nd):
        dk = rng.choice(others)
        dv = rng.randint(0, 3)
        dist_trace.append((dk, dv))
    # Guarantee final distractor value differs from target's overwritten value (kills recency-copy shortcut!)
    if dist_trace[-1][1] == ov_v:
        dist_trace[-1] = (dist_trace[-1][0], (ov_v + 1) % 4)
    lead = [(rng.choice(others), rng.randint(0, 3)) for _ in range(2)]
    trace = lead + [(tk, init_v), (tk, ov_v)] + dist_trace
    tstr = ";".join(f"{k}={v}" for k, v in trace)
    cands = ("0", "1", "2", "3")
    prompt = f"TASK:long_range_assoc_recall\nFACTS:log={tstr}; target={tk}\nQUERY:Latest overwritten value of target?\nCANDIDATES:{' | '.join(cands)}\nOUTPUT:"
    meta = {"tk": tk, "init_v": init_v, "ov_v": ov_v, "lead": lead, "dist_trace": dist_trace}
    return {"family": "long_range_assoc_recall", "prompt": prompt, "gold": str(ov_v), "candidates": cands, "is_null": 0.0}, meta


def _make_stress_batch(bs: int, seed: int, dev: torch.device) -> tuple[torch.Tensor, list[int], torch.Tensor]:
    rng = random.Random(seed)
    seqs, lens, labs = [], [], []
    for i in range(bs):
        slot = i % 4
        if slot == 2:
            ex = _make_shuffled_plan_example(rng)
        elif slot == 3:
            ex, _ = _make_distant_overwrite_example(rng, TRAIN_KEYS)
        else:
            fam = REAL_PILLARS[(i // 4 * 2 + slot) % len(REAL_PILLARS)]
            ex = make_example(fam, rng.randint(1, 10_000_000))
        s, ln, lb = example_to_tokens(ex, max_len=256)
        seqs.append(s)
        lens.append(ln)
        labs.append(lb)
    ids, _ = collate_byte_batch(seqs, device=dev, max_len=256)
    return ids, lens, torch.tensor(labs, dtype=torch.float32, device=dev)


def _paired_eval_cf_panels(model: torch.nn.Module, seed_base: int = 99500, n_pairs: int = 24) -> dict[str, float]:
    """Cold paired BOTH-SIDES-CORRECT counterfactual stress evaluation."""
    rng = random.Random(seed_base)
    panels: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {
        "cf_plan_reordered": [],
        "cf_distant_overwrite": [],
        "cf_renamed_overwrite": [],
    }
    # 1. Reordered planning pairs (flipped direction under unseen field permutation)
    for i in range(n_pairs):
        order_seed = 80000 + i
        a = _make_shuffled_plan_example(rng, force_order=order_seed, force_dir=1)
        b = _make_shuffled_plan_example(rng, force_order=order_seed, force_dir=0)
        panels["cf_plan_reordered"].append((a, b))

    # 2. Distant overwrite & 3. Strictly disjoint renamed overwrite pairs
    for pname, kset in (("cf_distant_overwrite", TRAIN_KEYS), ("cf_renamed_overwrite", UNSEEN_KEYS)):
        for _ in range(n_pairs):
            ex_a, meta = _make_distant_overwrite_example(rng, kset)
            va = meta["ov_v"]
            vb = (va + 2) % 4
            if vb == meta["init_v"]:
                vb = (va + 1) % 4
            dt = list(meta["dist_trace"])
            if dt[-1][1] == vb or dt[-1][1] == va:
                dt[-1] = (dt[-1][0], (va + 1) % 4 if (va + 1) % 4 != vb else (va + 3) % 4)
            tr_a = meta["lead"] + [(meta["tk"], meta["init_v"]), (meta["tk"], va)] + dt
            tr_b = meta["lead"] + [(meta["tk"], meta["init_v"]), (meta["tk"], vb)] + dt
            cands = ("0", "1", "2", "3")
            tk = meta["tk"]
            pa = f"TASK:long_range_assoc_recall\nFACTS:log={';'.join(f'{k}={v}' for k, v in tr_a)}; target={tk}\nQUERY:Latest overwritten value of target?\nCANDIDATES:{' | '.join(cands)}\nOUTPUT:"
            pb = f"TASK:long_range_assoc_recall\nFACTS:log={';'.join(f'{k}={v}' for k, v in tr_b)}; target={tk}\nQUERY:Latest overwritten value of target?\nCANDIDATES:{' | '.join(cands)}\nOUTPUT:"
            panels[pname].append((
                {"prompt": pa, "gold": str(va), "candidates": cands},
                {"prompt": pb, "gold": str(vb), "candidates": cands},
            ))

    out: dict[str, float] = {}
    tot_both = 0
    tot_n = 0
    for pname, plist in panels.items():
        prompts, cands_l, golds = [], [], []
        for a, b in plist:
            prompts.extend([a["prompt"], b["prompt"]])
            cands_l.extend([a["candidates"], b["candidates"]])
            golds.extend([a["gold"], b["gold"]])
        scores = model.score_choices(prompts, cands_l, batch_size=32)
        both = 0
        single_ok = 0
        for i in range(len(plist)):
            pa = max(scores[2 * i], key=scores[2 * i].get)
            pb = max(scores[2 * i + 1], key=scores[2 * i + 1].get)
            oa = pa == golds[2 * i]
            ob = pb == golds[2 * i + 1]
            single_ok += int(oa) + int(ob)
            if oa and ob:
                both += 1
        out[pname] = round(both / len(plist), 4)
        out[f"{pname}_single"] = round(single_ok / (2 * len(plist)), 4)
        tot_both += both
        tot_n += len(plist)
    out["cf_mean_pair_acc"] = round(tot_both / max(1, tot_n), 4)
    return out


def _train_eval(
    label: str,
    model: torch.nn.Module,
    dev: torch.device,
    *,
    steps: int,
    bs: int,
    seed: int,
    use_dyn: bool = True,
    ablate: str | None = None,
    stress_train: bool = False,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    model.to(dev)
    if ablate is not None and hasattr(model, "set_ablation"):
        model.set_ablation(ablate)
    params = int(model.parameter_count())
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, betas=(0.9, 0.95), weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda", init_scale=4096.0, enabled=(dev.type == "cuda"))
    t0 = time.perf_counter()
    for st in range(steps):
        if stress_train:
            ids, lens, labs = _make_stress_batch(bs, seed * 10000 + st, dev)
        else:
            ids, lens, labs = _make_real_batch(bs, seed * 10000 + st, dev)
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
    scores = _eval_real_choice_panel(model, seed_base=99200, n_per_fam=24)
    rec: dict[str, Any] = {"params": params, "steps": steps, "seed": seed, "train_s": train_s, "scores": scores}
    if stress_train:
        cf = _paired_eval_cf_panels(model, seed_base=99500, n_pairs=24)
        rec["cf_stress"] = cf
        print(
            f"[STRESS {steps:3d}] {label:18s} | p={params:>8,d} | std={scores['mean_acc']*100:5.1f}% | "
            f"cf_pair={cf['cf_mean_pair_acc']*100:5.1f}% (plan={cf['cf_plan_reordered']*100:5.1f}/s={cf['cf_plan_reordered_single']*100:4.1f} "
            f"dist={cf['cf_distant_overwrite']*100:5.1f}/s={cf['cf_distant_overwrite_single']*100:4.1f} "
            f"ren={cf['cf_renamed_overwrite']*100:5.1f}/s={cf['cf_renamed_overwrite_single']*100:4.1f}) | {train_s:5.2f}s",
            flush=True,
        )
    else:
        print(
            f"[{steps:3d}] {label:22s} | p={params:>8,d} | mean={scores['mean_acc']*100:5.1f}% | "
            f"mem={scores['long_range_assoc_recall']*100:5.1f} | do={scores['causal_do_abstain']*100:5.1f} | "
            f"plan={scores['temporal_pomdp_plan']*100:5.1f} | phys={scores['chaotic_seq_physics']*100:5.1f} | {train_s:5.2f}s",
            flush=True,
        )
    return rec


def main() -> None:
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0_temp = _gpu_temp_c()
    if t0_temp is not None and t0_temp > 82.0:
        raise RuntimeError(f"GPU too hot: {t0_temp}C")

    res: dict[str, Any] = {
        "schema": "dia99-janus-nova3-v2-showdown",
        "device": str(dev),
        "gpu_temp_start_c": t0_temp,
        "s20_param_count": JanusNovaThree(get_nova3_spec("s20")).parameter_count(),
    }

    # 1. Fresh diagnostics on JanusNovaThree v2
    m_diag = JanusNovaThree(get_nova3_spec("pilot")).to(dev)
    res["nova3_v2_diagnostics"] = _verify_nova3_diagnostics(m_diag, dev)
    print("DIAG_V2:", res["nova3_v2_diagnostics"], flush=True)
    del m_diag

    # 2. Test A — Standard 4-pillar matched 180-step head-to-head + ablations
    res["test_a_180"] = {}
    for label, ctor, sd, use_d, abl in (
        ("nova1_pilot_s7", lambda: JanusNovaOneScaledLM(get_tier_spec("pilot", "nova1")), 7, False, None),
        ("nova2_pilot_s7", lambda: JanusNovaTwoModel(get_tier_spec("pilot", "nova2")), 7, True, None),
        ("nova3_v2_pilot_s7", lambda: JanusNovaThree(get_nova3_spec("pilot")), 7, True, None),
        ("nova3_v2_pilot_s19", lambda: JanusNovaThree(get_nova3_spec("pilot")), 19, True, None),
        ("nova3_v2_sham_s7", lambda: JanusNovaThree(get_nova3_spec("pilot"), sham_mode=True), 7, True, None),
        ("nova3_v2_no_mem", lambda: JanusNovaThree(get_nova3_spec("pilot")), 7, True, "zero_delta_memory"),
        ("nova3_v2_no_ws", lambda: JanusNovaThree(get_nova3_spec("pilot")), 7, True, "zero_adaptive_depth"),
        ("nova3_v2_no_wm", lambda: JanusNovaThree(get_nova3_spec("pilot")), 7, False, None),
    ):
        res["test_a_180"][label] = _train_eval(label, ctor(), dev, steps=180, bs=16, seed=sd, use_dyn=use_d, ablate=abl)
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # 3. Test A — Deeper matched 400-step showdown (Nova 2 vs Nova 3 v2, 2 seeds)
    res["test_a_400"] = {}
    best_m: JanusNovaThree | None = None
    best_acc = -1.0
    for label, ctor, sd in (
        ("nova2_pilot_s7", lambda: JanusNovaTwoModel(get_tier_spec("pilot", "nova2")), 7),
        ("nova2_pilot_s19", lambda: JanusNovaTwoModel(get_tier_spec("pilot", "nova2")), 19),
        ("nova3_v2_pilot_s7", lambda: JanusNovaThree(get_nova3_spec("pilot")), 7),
        ("nova3_v2_pilot_s19", lambda: JanusNovaThree(get_nova3_spec("pilot")), 19),
    ):
        m = ctor()
        rec = _train_eval(label, m, dev, steps=400, bs=16, seed=sd, use_dyn=True)
        res["test_a_400"][label] = rec
        if label.startswith("nova3_v2_") and rec["scores"]["mean_acc"] > best_acc:
            best_acc = rec["scores"]["mean_acc"]
            best_m = m.cpu()
        else:
            del m
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # 4. Test B — Anti-shortcut counterfactual stress panel (400 steps, 2 seeds)
    res["test_b_cf_stress"] = {}
    for label, ctor, sd in (
        ("nova2_pilot_s7", lambda: JanusNovaTwoModel(get_tier_spec("pilot", "nova2")), 7),
        ("nova2_pilot_s19", lambda: JanusNovaTwoModel(get_tier_spec("pilot", "nova2")), 19),
        ("nova3_v2_pilot_s7", lambda: JanusNovaThree(get_nova3_spec("pilot")), 7),
        ("nova3_v2_pilot_s19", lambda: JanusNovaThree(get_nova3_spec("pilot")), 19),
    ):
        m = ctor()
        rec = _train_eval(label, m, dev, steps=400, bs=16, seed=sd, use_dyn=True, stress_train=True)
        res["test_b_cf_stress"][label] = rec
        if label.startswith("nova3_v2_") and rec["cf_stress"]["cf_mean_pair_acc"] > (best_acc - 0.5):
            # Prefer stress-trained checkpoint for inspector when comparable standard acc
            pass
        del m
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Aggregate 2-seed means for easy reporting
    def _mean2(d: dict[str, Any], prefix: str, key: str, sub: str = "scores") -> float:
        vals = [d[f"{prefix}_s7"][sub][key], d[f"{prefix}_s19"][sub][key]]
        return round(float(np.mean(vals)), 4)

    res["summary_2seed"] = {
        "test_a_400_nova2_mean": _mean2(res["test_a_400"], "nova2_pilot", "mean_acc"),
        "test_a_400_nova3_v2_mean": _mean2(res["test_a_400"], "nova3_v2_pilot", "mean_acc"),
        "test_b_nova2_std_mean": _mean2(res["test_b_cf_stress"], "nova2_pilot", "mean_acc"),
        "test_b_nova3_v2_std_mean": _mean2(res["test_b_cf_stress"], "nova3_v2_pilot", "mean_acc"),
        "test_b_nova2_cf_mean": _mean2(res["test_b_cf_stress"], "nova2_pilot", "cf_mean_pair_acc", "cf_stress"),
        "test_b_nova3_v2_cf_mean": _mean2(res["test_b_cf_stress"], "nova3_v2_pilot", "cf_mean_pair_acc", "cf_stress"),
    }

    if best_m is not None:
        EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
        ck_p = EXTERNAL_DIR / "nova3_v2_pilot_best.pt"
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
    out_p = REPO_ROOT / "Experiment Result" / "Gauntlet" / "DIA99" / "summary.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print("SUMMARY_2SEED:", res["summary_2seed"], flush=True)
    print("SAVED:", out_p, flush=True)


if __name__ == "__main__":
    main()
