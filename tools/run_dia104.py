"""DIA-104 Runner: Stabilized 5-Seed Sharp Binding, Autonomous Demo Selection,
Effect-Bound Entity Reader (`EBER`) Controlled-Difference Ladder, and Sub-Quadratic Proposer.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from janus_nova_three.dia92_relations import RelRecord, make_dia92_pairs
from janus_nova_three.dia102_benchmark import (
    MEM_OPTIONS,
    CounterfactualPair,
    RenderedExample,
    build_benchmark_suite,
    build_counterfactual_pairs,
)
from janus_nova_three.dia104_entities import (
    EffectBoundEntityReader,
    LevelB2SharpBindingV2,
    ResidualRelationshipProposer,
    autonomous_demo_infer,
)


def _gpu_temp_c() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], text=True
        ).strip().splitlines()[0]
        return float(out)
    except Exception:
        return None


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _paired_acc_rel(model: torch.nn.Module, recs: list[RelRecord], dev: torch.device, bs: int = 64) -> float:
    model.eval()
    preds: list[int] = []
    with torch.inference_mode():
        for s in range(0, len(recs), bs):
            preds.extend(model(recs[s : s + bs], dev).argmax(dim=-1).cpu().tolist())
    n_p = len(recs) // 2
    return round(sum(1 for i in range(n_p) if preds[2 * i] == int(recs[2 * i].gold) and preds[2 * i + 1] == int(recs[2 * i + 1].gold)) / max(1, n_p), 4)


def _run_level_b2_v2_and_auto_demo(dev: torch.device) -> dict[str, Any]:
    train_recs: list[RelRecord] = []
    for fmt in ("fmt0_canon", "fmt1_arrow", "fmt2_prose"):
        train_recs += make_dia92_pairs(92001, 64, layout="near", fmt=fmt, ops=("FIRST", "LATEST"))
        train_recs += make_dia92_pairs(92002, 64, layout="shuffled", fmt=fmt, ops=("FIRST", "LATEST"))
        train_recs += make_dia92_pairs(92003, 64, layout="chain2", fmt=fmt, ops=("FIRST", "LATEST"))

    eval_panels = {
        "canon_renamed": make_dia92_pairs(92101, 32, layout="renamed", fmt="fmt0_canon", unseen_names=True),
        "canon_shuffled_far": make_dia92_pairs(92102, 32, layout="far", fmt="fmt0_canon", unseen_names=True),
        "canon_chain3": make_dia92_pairs(92103, 32, layout="chain3", fmt="fmt0_canon", unseen_names=True),
        "canon_fork": make_dia92_pairs(92104, 32, layout="fork", fmt="fmt0_canon", unseen_names=True),
        "prose_chain2_unseen": make_dia92_pairs(92105, 32, layout="chain2", fmt="fmt2_prose", unseen_names=True),
        "levelE_unseen_json": make_dia92_pairs(92106, 32, layout="chain2", fmt="fmt3_json", unseen_names=True),
        "unseen_wording": make_dia92_pairs(92107, 32, layout="chain2", fmt="fmt0_canon", unseen_names=True, unseen_wording=True),
    }

    demo_pool = make_dia92_pairs(96777, 16, layout="fork", fmt="fmt0_canon", ops=("FIRST", "LATEST"))
    mixed_pool = demo_pool[:6]  # mixed FIRST + LATEST (ZERO hidden op selection!)
    irrel_pool = make_dia92_pairs(96888, 4, layout="near", fmt="fmt2_prose", ops=("FIRST", "LATEST"))[:4]
    op_tw = torch.tensor([-6.0, 6.0], device=dev)

    seed_rows = []
    for sd in (7, 19, 31, 43, 59):
        _seed_all(sd)
        rng = random.Random(sd)
        m = LevelB2SharpBindingV2(48, 4).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=0.008, weight_decay=1e-4)
        steps = 460
        for st in range(steps):
            # Smooth temperature warmup 3.0 -> 20.0 prevents premature saturation!
            frac = min(1.0, st / max(1, int(steps * 0.5)))
            m.override_temp = 3.0 + frac * 17.0
            batch = rng.sample(train_recs, 32)
            tgt = torch.tensor([int(r.gold) for r in batch], dtype=torch.long, device=dev)
            ce = F.cross_entropy(m(batch, dev), tgt)
            c_loss = m.contrastive_key_loss(batch, dev)
            loss = ce + 0.25 * c_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        m.override_temp = None
        m.eval()
        panels = {pk: _paired_acc_rel(m, pv, dev) for pk, pv in eval_panels.items()}
        mp = round(float(np.mean(list(panels.values()))), 4)

        # Evaluate autonomous demo inference on ALL 5 seeds (NOT just last seed!)
        test_w = eval_panels["unseen_wording"]
        auto_ok = {"mixed": 0, "mixed_plus_irrel": 0, "absent": 0, "privileged_oracle_sel": 0}
        for i in range(len(test_w) // 2):
            a, b = test_w[2 * i], test_w[2 * i + 1]
            # Mixed (zero op label)
            if autonomous_demo_infer(m, mixed_pool, a, op_tw, dev)["pred"] == int(a.gold) and autonomous_demo_infer(m, mixed_pool, b, op_tw, dev)["pred"] == int(b.gold):
                auto_ok["mixed"] += 1
            # Mixed + irrelevant prose demos
            mp_ir = mixed_pool + irrel_pool
            if autonomous_demo_infer(m, mp_ir, a, op_tw, dev)["pred"] == int(a.gold) and autonomous_demo_infer(m, mp_ir, b, op_tw, dev)["pred"] == int(b.gold):
                auto_ok["mixed_plus_irrel"] += 1
            # Absent demos
            if autonomous_demo_infer(m, [], a, op_tw, dev)["pred"] == int(a.gold) and autonomous_demo_infer(m, [], b, op_tw, dev)["pred"] == int(b.gold):
                auto_ok["absent"] += 1
            # Privileged oracle op-matched selection (diagnostic reference ONLY!)
            da = [r for r in demo_pool if r.op == a.op][:2]
            db = [r for r in demo_pool if r.op == b.op][:2]
            if autonomous_demo_infer(m, da, a, op_tw, dev)["pred"] == int(a.gold) and autonomous_demo_infer(m, db, b, op_tw, dev)["pred"] == int(b.gold):
                auto_ok["privileged_oracle_sel"] += 1
        n_p = len(test_w) // 2
        auto_acc = {k: round(v / max(1, n_p), 4) for k, v in auto_ok.items()}
        seed_rows.append({"seed": sd, "mean_pair_acc": mp, "panels": panels, "auto_demo_unseen_wording": auto_acc})
        print(f"[B2v2 s={sd:2d}] mean={mp*100:5.1f}% | c3={panels['canon_chain3']*100:5.1f} | json={panels['levelE_unseen_json']*100:5.1f} | auto_mix={auto_acc['mixed']*100:4.1f}% | priv_sel={auto_acc['privileged_oracle_sel']*100:4.1f}%", flush=True)

    means = [r["mean_pair_acc"] for r in seed_rows]
    return {
        "n_seeds": 5,
        "mean_pair_acc": round(float(np.mean(means)), 4),
        "std_pair_acc": round(float(np.std(means)), 4),
        "min_seed": round(float(np.min(means)), 4),
        "max_seed": round(float(np.max(means)), 4),
        "seeds": seed_rows,
    }


def _eval_eber_mem(model: EffectBoundEntityReader, eval_exs: list[RenderedExample], cf_pairs: list[CounterfactualPair], dev: torch.device) -> dict[str, Any]:
    mem_exs = [e for e in eval_exs if e.problem.family in ("memory", "memory_hop")]
    mem_cf = [p for p in cf_pairs if p.cf_family != "H_unordered_field_reorder"]
    model.eval()
    opt_idx = {v: i for i, v in enumerate(MEM_OPTIONS)}
    with torch.inference_mode():
        ok = 0
        for s in range(0, len(mem_exs), 64):
            ch = mem_exs[s : s + 64]
            pr = model([e.prompt for e in ch], dev).argmax(-1).cpu().tolist()
            ok += sum(1 for p, e in zip(pr, ch, strict=True) if p == opt_idx[e.gold])
        by_cf: dict[str, list[int]] = defaultdict(list)
        for s in range(0, len(mem_cf), 32):
            ch = mem_cf[s : s + 32]
            prompts = [x for p in ch for x in (p.a.prompt, p.b.prompt)]
            pr = model(prompts, dev).argmax(-1).cpu().tolist()
            for i, p in enumerate(ch):
                by_cf[p.cf_family].append(int(pr[2 * i] == opt_idx[p.a.gold] and pr[2 * i + 1] == opt_idx[p.b.gold]))
    all_p = [x for v in by_cf.values() for x in v]
    return {
        "single_acc": round(ok / max(1, len(mem_exs)), 4),
        "cf_pair_mean": round(sum(all_p) / max(1, len(all_p)), 4),
        "cf_by_family": {k: round(sum(v) / max(1, len(v)), 4) for k, v in sorted(by_cf.items())},
    }


def _run_eber_ablation_ladder(suite: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    tr_mem = [e for e in suite["splits"]["TRAIN"] if e.problem.family in ("memory", "memory_hop")]
    val_exs = suite["splits"]["VALIDATION"]
    dev_exs = suite["splits"]["DEV_STRESS"]
    val_cf = suite["cf_pairs"]["VALIDATION"]
    dev_cf = suite["cf_pairs"]["DEV_STRESS"]
    tr_cf = [p for p in build_counterfactual_pairs("TRAIN", n_per_family=24, seed=104001) if p.cf_family != "H_unordered_field_reorder"]
    opt_idx = {v: i for i, v in enumerate(MEM_OPTIONS)}

    out: dict[str, Any] = {}
    for arm, use_change, use_inv in (
        ("EBER_answer_only", False, False),
        ("EBER_plus_L_change", True, False),
        ("EBER_plus_L_inv", False, True),
        ("EBER_plus_change_and_inv", True, True),
    ):
        runs = []
        for sd in (7, 19, 31):
            _seed_all(sd)
            rng = random.Random(sd)
            m = EffectBoundEntityReader(d_model=64, max_anchors=24, n_classes=5).to(dev)
            opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
            t0 = time.perf_counter()
            for st in range(320):
                batch = rng.sample(tr_mem, 32)
                tgt = torch.tensor([opt_idx[e.gold] for e in batch], dtype=torch.long, device=dev)
                loss = F.cross_entropy(m([e.prompt for e in batch], dev), tgt)
                if use_change:
                    ch_p = rng.choice([p for p in tr_cf if p.expects_change])
                    o = m.encode_entities([ch_p.a.prompt, ch_p.b.prompt], dev)
                    p_a = F.softmax(o["logits"][0], dim=-1)
                    p_b = F.softmax(o["logits"][1], dim=-1)
                    # Controlled-difference L_change: encourage distinct predictions + correct both sides
                    l_ch = F.cross_entropy(o["logits"], torch.tensor([opt_idx[ch_p.a.gold], opt_idx[ch_p.b.gold]], device=dev))
                    loss = loss + 0.35 * (l_ch + 0.25 * (p_a * p_b).sum())
                if use_inv:
                    iv_p = rng.choice([p for p in tr_cf if not p.expects_change])
                    o = m.encode_entities([iv_p.a.prompt, iv_p.b.prompt], dev)
                    p_a = F.log_softmax(o["logits"][0], dim=-1)
                    p_b = F.softmax(o["logits"][1], dim=-1)
                    # Controlled-difference L_invariance: KL consistency across irrelevant/rename/distance edits
                    l_iv = F.kl_div(p_a, p_b.detach(), reduction="batchmean")
                    loss = loss + 0.35 * l_iv
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            ts = round(time.perf_counter() - t0, 2)
            vm = _eval_eber_mem(m, val_exs, val_cf, dev)
            dm = _eval_eber_mem(m, dev_exs, dev_cf, dev)
            runs.append({"seed": sd, "train_s": ts, "val": vm, "dev_stress": dm})
        v_s = round(float(np.mean([r["val"]["single_acc"] for r in runs])), 4)
        d_s = round(float(np.mean([r["dev_stress"]["single_acc"] for r in runs])), 4)
        d_cf = round(float(np.mean([r["dev_stress"]["cf_pair_mean"] for r in runs])), 4)
        out[arm] = {"val_single_mean": v_s, "dev_single_mean": d_s, "dev_cf_pair_mean": d_cf, "runs": runs}
        print(f"[EBER] {arm:26s} | val={v_s*100:5.1f}% | dev={d_s*100:5.1f}% | dev_cf={d_cf*100:5.1f}%", flush=True)
    return out


def _run_proposer_bench() -> dict[str, Any]:
    """Compare true sub-quadratic ResidualRelationshipProposer vs random, marginal & exhaustive."""
    res: dict[str, Any] = {}
    for scenario in ("hierarchical_main_plus_inter", "pure_xor_hard"):
        per_m: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for sd in range(10):
            rng = np.random.default_rng(104500 + sd)
            X = rng.choice([-1.0, 1.0], size=(320, 32))
            if scenario == "hierarchical_main_plus_inter":
                y = 0.7 * X[:, 5] + 1.0 * (X[:, 5] * X[:, 19]) + 0.1 * rng.normal(size=320)
            else:
                y = 1.0 * (X[:, 5] * X[:, 19]) + 0.1 * rng.normal(size=320)
            prop = ResidualRelationshipProposer(n_features=32, top_k_stage1=8)
            for mth in ("random", "marginal_top_k", "residual_adaptive", "exhaustive"):
                r = prop.propose_and_score(X, y, method=mth, budget_pairs=28, seed=sd)
                hit = int(r["best_pair"] == (5, 19))
                per_m[mth].append({"hit": hit, "ops": r["ops_used"], "r2": r["best_r2"]})
        res[scenario] = {
            mth: {
                "hit_rate": round(float(np.mean([x["hit"] for x in xs])), 4),
                "mean_ops": round(float(np.mean([x["ops"] for x in xs])), 1),
                "mean_r2": round(float(np.mean([x["r2"] for x in xs])), 4),
            }
            for mth, xs in per_m.items()
        }
    return res


def main() -> None:
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0 = _gpu_temp_c()
    if t0 is not None and t0 > 82.0:
        raise RuntimeError(f"GPU too hot: {t0}C")

    suite = build_benchmark_suite(seed=102000)
    res: dict[str, Any] = {
        "schema": "dia104-entities-and-proposer-v1",
        "device": str(dev),
        "gpu_temp_start_c": t0,
    }
    res["level_b2_v2_5seed"] = _run_level_b2_v2_and_auto_demo(dev)
    res["eber_controlled_diff_ladder"] = _run_eber_ablation_ladder(suite, dev)
    res["residual_proposer_bench"] = _run_proposer_bench()
    res["gpu_temp_end_c"] = _gpu_temp_c()

    out_p = REPO_ROOT / "Experiment Result" / "Gauntlet" / "DIA104" / "summary.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print("PROPOSER:", res["residual_proposer_bench"], flush=True)
    print("SAVED:", out_p, flush=True)


if __name__ == "__main__":
    main()
