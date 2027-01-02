"""DIA-100 Runner: LevelC3SurprisePeaksReader (parser-free NMS peaks) & LevelB2_HardDemo."""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from janus_nova_three.dia92_relations import RelRecord, make_dia92_pairs
from janus_nova_three.dia96_segmentation import (
    LevelB2SharpBinding,
    LevelC2SurpriseSegmentedReader,
    LevelC3SurprisePeaksReader,
)
from tools.run_dia96 import _gpu_temp_c, _paired_acc


def main() -> None:
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0_temp = _gpu_temp_c()
    if t0_temp is not None and t0_temp > 82.0:
        raise RuntimeError(f"GPU too hot: {t0_temp}C")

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

    summary: dict[str, Any] = {"schema": "dia100-surprise-peaks-and-hard-demo-v1", "device": str(dev), "models": {}}

    for name, ctor, steps, lr, aux_lm in (
        ("LevelC2_SurpriseSeg", lambda: LevelC2SurpriseSegmentedReader(64, 12, 4), 480, 3e-3, True),
        ("LevelC3_SurprisePeaks", lambda: LevelC3SurprisePeaksReader(64, 12, 14, 4, 4), 600, 3e-3, True),
        ("LevelB2_SharpBinding", lambda: LevelB2SharpBinding(48, 4), 420, 0.01, False),
    ):
        seed_runs = []
        last_model = None
        for sd in (7, 19):
            torch.manual_seed(sd)
            rng = random.Random(sd)
            m = ctor().to(dev)
            opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
            t0 = time.perf_counter()
            last_info: dict[str, float] = {}
            for _ in range(steps):
                batch = rng.sample(train_recs, 32)
                tgt = torch.tensor([int(r.gold) for r in batch], dtype=torch.long, device=dev)
                if aux_lm:
                    logits, byte_loss, info = m.forward_with_aux(batch, dev)
                    loss = F.cross_entropy(logits, tgt) + 0.30 * byte_loss
                    last_info = {k: round(float(v.item()), 3) for k, v in info.items()}
                else:
                    logits = m(batch, dev)
                    loss = F.cross_entropy(logits, tgt)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            ts = round(time.perf_counter() - t0, 2)
            pr = {pk: _paired_acc(m, pv, dev)["pair_acc"] for pk, pv in eval_panels.items()}
            mp = round(sum(pr.values()) / len(pr), 4)
            seed_runs.append({"seed": sd, "train_s": ts, "mean_pair_acc": mp, "panels": pr, "info": last_info})
            last_model = m

        agg = {pk: round(sum(r["panels"][pk] for r in seed_runs) / len(seed_runs), 4) for pk in eval_panels}
        agg_mean = round(sum(agg.values()) / len(agg), 4)
        summary["models"][name] = {"mean_pair_acc": agg_mean, "panels_mean_pair_acc": agg, "seeds": seed_runs}
        print(
            f"{name:22s} | mean={agg_mean*100:5.1f}% | ren={agg['canon_renamed']*100:5.1f} | "
            f"far={agg['canon_shuffled_far']*100:5.1f} | c3={agg['canon_chain3']*100:5.1f} | "
            f"fork={agg['canon_fork']*100:5.1f} | prose={agg['prose_chain2_unseen']*100:5.1f} | "
            f"json={agg['levelE_unseen_json']*100:5.1f} | word={agg['unseen_wording']*100:5.1f}",
            flush=True,
        )

        if name == "LevelB2_SharpBinding" and last_model is not None:
            last_model.eval()
            demo_pool = make_dia92_pairs(96777, 16, layout="fork", fmt="fmt0_canon", ops=("FIRST", "LATEST"))
            d_by_op = {op: [r for r in demo_pool if r.op == op][:2] for op in ("FIRST", "LATEST")}
            op_tw = torch.tensor([-6.0, 6.0], device=dev)
            test_w = eval_panels["unseen_wording"]
            thr = float(last_model.margin.clamp(min=0.5, max=0.98).item())
            summary["levelB2_learned_params"] = {
                "id_weight": round(float(last_model.id_weight.item()), 4),
                "margin": round(thr, 4),
                "temp": round(float(last_model.log_temp.exp().clamp(min=2.0, max=40.0).item()), 4),
            }
            for mode_name, kw in (
                ("soft_demo_baseline", {"hard_thr": None, "tau_demo": 1.0}),
                ("hard_demo_tau1", {"hard_thr": thr, "tau_demo": 1.0}),
                ("hard_demo_tau0.5", {"hard_thr": thr, "tau_demo": 0.5}),
            ):
                both_d = 0
                with torch.inference_mode():
                    for i in range(len(test_w) // 2):
                        a, b = test_w[2 * i], test_w[2 * i + 1]
                        pa = int(last_model.forward_with_demos(d_by_op[a.op], a, op_tw, dev, **kw).argmax().item())
                        pb = int(last_model.forward_with_demos(d_by_op[b.op], b, op_tw, dev, **kw).argmax().item())
                        if pa == int(a.gold) and pb == int(b.gold):
                            both_d += 1
                acc = round(both_d / (len(test_w) // 2), 4)
                summary[f"levelB2_{mode_name}_unseen_wording"] = acc
                print(f"LevelB2 {mode_name:20s} (ZERO s==k, unseen wording) = {acc*100:.1f}%", flush=True)

    summary["gpu_temp_end_c"] = _gpu_temp_c()
    out_p = REPO_ROOT / "Experiment Result" / "Gauntlet" / "DIA100" / "summary.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("SAVED:", out_p)


if __name__ == "__main__":
    main()
