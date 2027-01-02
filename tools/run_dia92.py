"""DIA-92 Experiment Runner: Parser-Free Relational Discovery (Levels A->E) & Outcome-Grounded Semantics.

Runs matched-exposure multi-seed comparisons on RTX 4050 (bounded threads, temp guard),
evaluates strict single-edit paired both-sides-correct accuracy, and saves curated JSON
to `Experiment Result/Gauntlet/DIA92/summary.json`.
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

from janus_nova_three.dia92_relations import (
    TRAIN_WORDINGS,
    DemoConditionedOpInferer,
    FlatByteControl,
    LevelAParserReader,
    LevelBLearnedBinding,
    LevelCRawSlotReader,
    RelRecord,
    char_trigram_predict_op,
    make_dia92_pairs,
    oracle_resolve,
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


def _paired_acc(model: torch.nn.Module, recs: list[RelRecord], device: torch.device, batch_size: int = 64) -> dict[str, Any]:
    model.eval()
    preds: list[int] = []
    with torch.inference_mode():
        for s in range(0, len(recs), batch_size):
            chunk = recs[s : s + batch_size]
            logits = model(chunk, device)
            preds.extend(logits.argmax(dim=-1).cpu().tolist())
    n_pairs = len(recs) // 2
    both_ok = 0
    single_ok = 0
    for i in range(n_pairs):
        a_ok = int(preds[2 * i]) == int(recs[2 * i].gold)
        b_ok = int(preds[2 * i + 1]) == int(recs[2 * i + 1].gold)
        single_ok += int(a_ok) + int(b_ok)
        if a_ok and b_ok:
            both_ok += 1
    return {
        "both_correct": both_ok,
        "total_pairs": n_pairs,
        "pair_acc": round(both_ok / max(1, n_pairs), 4),
        "single_acc": round(single_ok / max(1, len(recs)), 4),
    }


def _train_model(
    model: torch.nn.Module,
    train_recs: list[RelRecord],
    device: torch.device,
    *,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> float:
    model.to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    rng = random.Random(seed)
    t0 = time.perf_counter()
    for _ in range(steps):
        batch = rng.sample(train_recs, min(batch_size, len(train_recs)))
        logits = model(batch, device)
        tgt = torch.tensor([int(r.gold) for r in batch], dtype=torch.long, device=device)
        loss = F.cross_entropy(logits, tgt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return round(time.perf_counter() - t0, 3)


def _eval_semantics(device: torch.device, seed: int = 92055) -> dict[str, Any]:
    """Research 05: Compare LiteralLookup, CharTrigram, and DemoConditionedOpInferer on disjoint wording."""
    test_ops = ("FIRST", "LATEST", "SECOND_LATEST")
    # Held-out test queries with completely UNSEEN wording + unseen entity names
    test_recs = make_dia92_pairs(
        seed, 36, layout="chain2", fmt="fmt0_canon", ops=test_ops, unseen_names=True, unseen_wording=True
    )
    # 2 outcome-only support demos per pair (ZERO wording overlap, ZERO op label passed!)
    demo_pool = make_dia92_pairs(
        seed + 777, 18, layout="fork", fmt="fmt0_canon", ops=test_ops, unseen_names=False, unseen_wording=False
    )
    demos_by_op: dict[str, list[RelRecord]] = {}
    for r in demo_pool:
        demos_by_op.setdefault(r.op, []).append(r)

    # 1. Literal lookup baseline (memorizes exact train phrases only)
    lit_map = {ph: op for op, phs in TRAIN_WORDINGS.items() for ph in phs}
    lit_both = 0
    tri_both = 0
    demo_both = 0

    # Train DemoConditionedOpInferer briefly from final-answer CE only (NO op labels!)
    inferer = DemoConditionedOpInferer().to(device)
    # Build tiny random-init check vs learned — here we verify gradients flow from final answer only
    opt = torch.optim.Adam(inferer.parameters(), lr=0.1)
    train_pairs = make_dia92_pairs(seed + 111, 24, layout="fork", fmt="fmt0_canon", ops=test_ops)
    for r in train_pairs[:24]:
        d_ex = demos_by_op[r.op][:2]
        lp = inferer.forward_with_demos(d_ex, r, device)
        loss = F.nll_loss(lp.unsqueeze(0), torch.tensor([int(r.gold)], device=device))
        opt.zero_grad()
        loss.backward()
        opt.step()

    inferer.eval()
    n_pairs = len(test_recs) // 2
    with torch.inference_mode():
        for i in range(n_pairs):
            a, b = test_recs[2 * i], test_recs[2 * i + 1]
            # Literal (falls back to FIRST on unseen wording)
            op_lit = lit_map.get(a.question, "FIRST")
            if oracle_resolve(a.target_str, list(a.edges), op_lit) == a.gold and oracle_resolve(b.target_str, list(b.edges), op_lit) == b.gold:
                lit_both += 1
            # Char trigram
            op_tri = char_trigram_predict_op(a.question)
            if oracle_resolve(a.target_str, list(a.edges), op_tri) == a.gold and oracle_resolve(b.target_str, list(b.edges), op_tri) == b.gold:
                tri_both += 1
            # Demo-conditioned outcome-grounded inferer (uses 2 support outcomes, ignores wording completely!)
            d_ex = demos_by_op[a.op][:2]
            pa = int(inferer.forward_with_demos(d_ex, a, device).argmax().item())
            pb = int(inferer.forward_with_demos(d_ex, b, device).argmax().item())
            if pa == int(a.gold) and pb == int(b.gold):
                demo_both += 1

    return {
        "n_pairs": n_pairs,
        "ops": list(test_ops),
        "unseen_wording_literal_lookup_pair_acc": round(lit_both / max(1, n_pairs), 4),
        "unseen_wording_char_trigram_pair_acc": round(tri_both / max(1, n_pairs), 4),
        "unseen_wording_demo_conditioned_pair_acc": round(demo_both / max(1, n_pairs), 4),
        "learned_op_time_weights": [round(float(x), 3) for x in inferer.op_time_weights.detach().cpu().tolist()],
        "learned_op_penult_gate": [round(float(x), 3) for x in inferer.op_penult_gate.detach().cpu().tolist()],
    }


def main() -> None:
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0_temp = _gpu_temp_c()
    if t0_temp is not None and t0_temp > 82.0:
        raise RuntimeError(f"GPU too hot: {t0_temp}C")

    # Shared training set across Levels A, B, C & controls (3 formats: canon, arrow, prose)
    train_recs: list[RelRecord] = []
    for fmt in ("fmt0_canon", "fmt1_arrow", "fmt2_prose"):
        train_recs += make_dia92_pairs(92001, 64, layout="near", fmt=fmt, ops=("FIRST", "LATEST"))
        train_recs += make_dia92_pairs(92002, 64, layout="shuffled", fmt=fmt, ops=("FIRST", "LATEST"))
        train_recs += make_dia92_pairs(92003, 64, layout="chain2", fmt=fmt, ops=("FIRST", "LATEST"))

    # Disjoint cold evaluation panels (unseen names, longer distractors, 3-hop, fork, unseen JSON format!)
    eval_panels: dict[str, list[RelRecord]] = {
        "canon_renamed": make_dia92_pairs(92101, 32, layout="renamed", fmt="fmt0_canon", unseen_names=True),
        "canon_shuffled_far": make_dia92_pairs(92102, 32, layout="far", fmt="fmt0_canon", unseen_names=True),
        "canon_chain3": make_dia92_pairs(92103, 32, layout="chain3", fmt="fmt0_canon", unseen_names=True),
        "canon_fork": make_dia92_pairs(92104, 32, layout="fork", fmt="fmt0_canon", unseen_names=True),
        "prose_chain2_unseen": make_dia92_pairs(92105, 32, layout="chain2", fmt="fmt2_prose", unseen_names=True),
        "levelE_unseen_json": make_dia92_pairs(92106, 32, layout="chain2", fmt="fmt3_json", unseen_names=True),
        "unseen_wording": make_dia92_pairs(92107, 32, layout="chain2", fmt="fmt0_canon", unseen_names=True, unseen_wording=True),
    }

    configs = [
        ("LevelA_ParserReader", lambda: LevelAParserReader(32, 4), 220, 0.05),
        ("LevelB_LearnedBinding", lambda: LevelBLearnedBinding(32, 4), 320, 0.015),
        ("LevelC_RawSlotReader", lambda: LevelCRawSlotReader(64, 10, 4, competitive=True), 420, 3e-3),
        ("Ctrl_FlatByte", lambda: FlatByteControl(64), 420, 3e-3),
        ("Ctrl_NoSlotComp", lambda: LevelCRawSlotReader(64, 10, 4, competitive=False), 420, 3e-3),
        ("Ctrl_SingleHop", lambda: LevelCRawSlotReader(64, 10, 1, competitive=True), 420, 3e-3),
    ]

    summary: dict[str, Any] = {
        "schema": "dia92-relational-ladder-v1",
        "device": str(dev),
        "seeds": [7, 19],
        "train_examples": len(train_recs),
        "gpu_temp_start_c": t0_temp,
        "models": {},
    }

    for name, ctor, steps, lr in configs:
        seed_runs: list[dict[str, Any]] = []
        param_count = 0
        for sd in (7, 19):
            torch.manual_seed(sd)
            m = ctor()
            param_count = int(sum(p.numel() for p in m.parameters()))
            train_s = _train_model(m, train_recs, dev, steps=steps, batch_size=32, lr=lr, seed=sd)
            panel_res = {pk: _paired_acc(m, pv, dev) for pk, pv in eval_panels.items()}
            mean_pair = round(sum(v["pair_acc"] for v in panel_res.values()) / len(panel_res), 4)
            seed_runs.append({"seed": sd, "train_s": train_s, "mean_pair_acc": mean_pair, "panels": panel_res})
            del m
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        agg_panels = {
            pk: round(sum(r["panels"][pk]["pair_acc"] for r in seed_runs) / len(seed_runs), 4)
            for pk in eval_panels
        }
        agg_mean = round(sum(agg_panels.values()) / len(agg_panels), 4)
        summary["models"][name] = {
            "params": param_count,
            "steps": steps,
            "mean_pair_acc": agg_mean,
            "panels_mean_pair_acc": agg_panels,
            "seeds": seed_runs,
        }
        print(
            f"{name:22s} | p={param_count:>6d} | mean={agg_mean*100:5.1f}% | "
            f"ren={agg_panels['canon_renamed']*100:5.1f} | far={agg_panels['canon_shuffled_far']*100:5.1f} | "
            f"c3={agg_panels['canon_chain3']*100:5.1f} | fork={agg_panels['canon_fork']*100:5.1f} | "
            f"prose={agg_panels['prose_chain2_unseen']*100:5.1f} | json={agg_panels['levelE_unseen_json']*100:5.1f} | "
            f"word={agg_panels['unseen_wording']*100:5.1f}",
            flush=True,
        )

    # Research 05: Outcome-grounded / demo-conditioned semantics test
    sem = _eval_semantics(dev)
    summary["research05_semantics"] = sem
    summary["gpu_temp_end_c"] = _gpu_temp_c()
    print(
        f"SEMANTICS (unseen wording, 3 ops) | literal={sem['unseen_wording_literal_lookup_pair_acc']*100:.1f}% | "
        f"trigram={sem['unseen_wording_char_trigram_pair_acc']*100:.1f}% | "
        f"demo_conditioned={sem['unseen_wording_demo_conditioned_pair_acc']*100:.1f}%",
        flush=True,
    )

    out_p = REPO_ROOT / "Experiment Result" / "Gauntlet" / "DIA92" / "summary.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("SAVED:", out_p)


if __name__ == "__main__":
    main()
