"""DIA-104 Integrated Showdown: `JanusNovaThreeV3` vs `Nova 3 v2` vs `Nova 2` (3 seeds, strict init).

Separates objective gain (`A_lm_ce` -> `DIA-103` winning `D_cand_ranking` / `E_pairwise_cf_ranking`)
from architectural gain (`CausalEntityStateBinder`). Selects best checkpoint STRICTLY on
`VALIDATION` (never `LOCKED_TEST`!), saves best `nova3_v3` pilot outside Git, and executes
ONE untouched final evaluation on `LOCKED_TEST`.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from janus_nova_three.dia102_benchmark import build_benchmark_suite, build_counterfactual_pairs
from janus_nova_three.nova3_model import JanusNovaThree, get_nova3_spec
from janus_nova_three.nova3_v3 import JanusNovaThreeV3, get_nova3_v3_spec
from janus_nova_two import JanusNovaTwoModel, get_tier_spec
from janus_nova_two.gauntlet_wiring import weight_digest
from tools.run_dia103 import _eval_model, _seed_all, _train_model

EXTERNAL_DIR = REPO_ROOT.parent / "JanusNova3-Work"


def _gpu_temp_c() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], text=True
        ).strip().splitlines()[0]
        return float(out)
    except Exception:
        return None


def main() -> None:
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0 = _gpu_temp_c()
    if t0 is not None and t0 > 82.0:
        raise RuntimeError(f"GPU too hot: {t0}C")

    suite = build_benchmark_suite(seed=102000)
    tr_exs = suite["splits"]["TRAIN"]
    val_exs = suite["splits"]["VALIDATION"]
    dev_exs = suite["splits"]["DEV_STRESS"]
    lock_exs = suite["splits"]["LOCKED_TEST"]
    val_cf = suite["cf_pairs"]["VALIDATION"]
    dev_cf = suite["cf_pairs"]["DEV_STRESS"]
    lock_cf = suite["cf_pairs"]["LOCKED_TEST"]
    tr_cf = build_counterfactual_pairs("TRAIN", n_per_family=24, seed=104901)

    arms = (
        ("nova2_lm_ce", lambda: JanusNovaTwoModel(get_tier_spec("pilot", "nova2")), "A_lm_ce", None),
        ("nova2_pairwise_cf", lambda: JanusNovaTwoModel(get_tier_spec("pilot", "nova2")), "E_pairwise_cf_ranking", None),
        ("nova3_v2_cand_rank", lambda: JanusNovaThree(get_nova3_spec("pilot")), "D_cand_ranking", None),
        ("nova3_v3_cand_rank", lambda: JanusNovaThreeV3(get_nova3_v3_spec("pilot")), "D_cand_ranking", None),
        ("nova3_v3_no_binder", lambda: JanusNovaThreeV3(get_nova3_v3_spec("pilot")), "D_cand_ranking", "zero_entity_binder"),
        ("nova3_v3_sham", lambda: JanusNovaThreeV3(get_nova3_v3_spec("pilot")), "D_cand_ranking", "sham"),
    )

    res: dict[str, Any] = {
        "schema": "dia104-integrated-v3-showdown-v1",
        "device": str(dev),
        "gpu_temp_start_c": t0,
        "s20_v3_param_count": int(JanusNovaThreeV3(get_nova3_v3_spec("s20")).parameter_count()),
        "arms": {},
    }

    best_v3: JanusNovaThreeV3 | None = None
    best_v3_meta: dict[str, Any] = {}
    best_v3_val_score = -1.0

    for label, ctor, obj, abl in arms:
        runs = []
        for sd in (7, 19, 31):
            _seed_all(sd)
            m = ctor()
            init_sha = weight_digest(m)
            if abl is not None and hasattr(m, "set_ablation"):
                m.set_ablation(abl)
            tr_info = _train_model(m, tr_exs, dev, seed=sd, steps=220, bs=16, lr=4e-4, objective=obj, use_dyn_loss=True, train_cf_pairs=tr_cf)
            val_m = _eval_model(m, val_exs, val_cf)
            dev_m = _eval_model(m, dev_exs, dev_cf)
            # Untouched single LOCKED_TEST pass (NO selection or tuning against LOCKED_TEST!)
            lock_m = _eval_model(m, lock_exs, lock_cf)
            runs.append({
                "seed": sd,
                "params": int(m.parameter_count()),
                "init_weight_sha256": init_sha,
                "train": tr_info,
                "val": val_m,
                "dev_stress": dev_m,
                "locked_test": lock_m,
            })
            # Select saved v3 checkpoint STRICTLY on VALIDATION combined score (NEVER LOCKED_TEST!)
            sel_score = 0.5 * val_m["single_acc"] + 0.5 * val_m["cf_pair_mean"]
            if label == "nova3_v3_cand_rank" and sel_score > best_v3_val_score:
                best_v3_val_score = sel_score
                best_v3 = m.cpu()
                best_v3_meta = {
                    "seed": sd, "init_weight_sha256": init_sha, "val": val_m, "dev_stress": dev_m, "locked_test": lock_m,
                }
            else:
                del m
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        agg = {
            "val_single_mean": round(float(np.mean([r["val"]["single_acc"] for r in runs])), 4),
            "val_cf_mean": round(float(np.mean([r["val"]["cf_pair_mean"] for r in runs])), 4),
            "dev_single_mean": round(float(np.mean([r["dev_stress"]["single_acc"] for r in runs])), 4),
            "dev_cf_mean": round(float(np.mean([r["dev_stress"]["cf_pair_mean"] for r in runs])), 4),
            "locked_single_mean": round(float(np.mean([r["locked_test"]["single_acc"] for r in runs])), 4),
            "locked_cf_mean": round(float(np.mean([r["locked_test"]["cf_pair_mean"] for r in runs])), 4),
            "runs": runs,
        }
        res["arms"][label] = agg
        print(
            f"[V3] {label:20s} | val={agg['val_single_mean']*100:5.1f}/cf={agg['val_cf_mean']*100:4.1f} | "
            f"dev={agg['dev_single_mean']*100:5.1f}/cf={agg['dev_cf_mean']*100:4.1f} | "
            f"LOCK={agg['locked_single_mean']*100:5.1f}/cf={agg['locked_cf_mean']*100:4.1f}",
            flush=True,
        )

    if best_v3 is not None:
        EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
        ck_p = EXTERNAL_DIR / "nova3_v3_pilot_best.pt"
        w_sha = weight_digest(best_v3)
        torch.save({
            "arch_name": str(best_v3.arch_name),
            "spec": best_v3.spec.to_dict(),
            "param_count": int(best_v3.parameter_count()),
            "init_weight_sha256": best_v3_meta["init_weight_sha256"],
            "weight_sha256": w_sha,
            "val_selected_metrics": best_v3_meta["val"],
            "locked_test_metrics": best_v3_meta["locked_test"],
            "state_dict": best_v3.state_dict(),
        }, str(ck_p))
        res["best_v3_checkpoint"] = str(ck_p)
        res["best_v3_weight_sha256"] = w_sha

    res["gpu_temp_end_c"] = _gpu_temp_c()
    out_p = REPO_ROOT / "Experiment Result" / "Gauntlet" / "DIA104" / "integrated_summary.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print("SAVED:", out_p, flush=True)


if __name__ == "__main__":
    main()
