"""Independently rescore trained NB4 S20 checkpoints from Kaggle ZIP under repaired causal isolation."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence
import zipfile

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.neon_hexcore_program.architectures.models import ElendrilHexcoreGraftWrapper, parameter_receipt
from research.neon_hexcore_program.benchmarks.identifiable_worlds import (
    ALL_EXECUTION_FAMILIES,
    collate_execution_batch,
    sample_execution_dataset,
)
from research.neon_hexcore_program.observatory import (
    compute_process_funnel,
    holm_adjust_map,
    paired_statistical_report,
    run_frozen_causal_suite,
    write_atomic_json_safe,
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _subset_funnel(
    model: torch.nn.Module,
    families: Sequence[Dict[str, Any]],
    preds_all: torch.Tensor,
    targets_all: torch.Tensor,
    mask_indices: Sequence[int],
) -> Dict[str, Any]:
    """Compute exact 5-stage Process Funnel over a subset of 4-view family indices."""
    if not mask_indices:
        return {"families": 0}
    total_views = 4 * len(mask_indices)
    valid = 0
    exact = 0
    world_resp = 0
    rend_inv = 0
    joint = 0
    for fam_idx in mask_indices:
        base = 4 * fam_idx
        ps = [int(preds_all[base + k].item()) for k in range(4)]
        ts = [int(targets_all[base + k].item()) for k in range(4)]
        for p, t in zip(ps, ts):
            if 65 <= p < 81:
                valid += 1
            if p == t:
                exact += 1
        if ps[0] != ps[2] or ps[1] != ps[3]:
            world_resp += 1
        if ps[0] == ps[1] and ps[2] == ps[3]:
            rend_inv += 1
        if ps == ts:
            joint += 1
    nf = len(mask_indices)
    return {
        "families": nf,
        "views": total_views,
        "valid_state_rate": round(valid / total_views, 6),
        "view_accuracy": round(exact / total_views, 6),
        "world_responsive_rate": round(world_resp / nf, 6),
        "renderer_invariant_rate": round(rend_inv / nf, 6),
        "joint_4view_accuracy": round(joint / nf, 6),
    }


@torch.no_grad()
def _eval_split(
    model: torch.nn.Module,
    families: Sequence[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, Any]:
    rows = [v for f in families for v in f["views"]]
    x, y, l = collate_execution_batch(rows, device)
    model.eval()
    logits = model(x, lengths=l)["logits"].float()
    preds = logits.argmax(dim=-1)
    view_correct = (preds == y).cpu().tolist()
    fam_scores = [1.0 if all(view_correct[4 * i : 4 * (i + 1)]) else 0.0 for i in range(len(families))]

    overall = compute_process_funnel(model, families, collate_execution_batch, device)
    by_family = {
        fam: _subset_funnel(model, families, preds, y, [i for i, f in enumerate(families) if f["family"] == fam])
        for fam in ALL_EXECUTION_FAMILIES
    }
    depths = sorted({int(f["depth"]) for f in families})
    by_depth = {
        f"L{d}": _subset_funnel(model, families, preds, y, [i for i, f in enumerate(families) if int(f["depth"]) == d])
        for d in depths
    }
    # Separate renderer 0 vs renderer 1 marginal accuracy to detect formatting sensitivity
    r0_acc = sum(1 for i, c in enumerate(view_correct) if i % 2 == 0 and c) / (len(view_correct) // 2)
    r1_acc = sum(1 for i, c in enumerate(view_correct) if i % 2 == 1 and c) / (len(view_correct) // 2)
    return {
        "funnel": overall,
        "renderer0_acc": round(r0_acc, 6),
        "renderer1_acc": round(r1_acc, 6),
        "renderer_gap": round(r0_acc - r1_acc, 6),
        "by_family": by_family,
        "by_depth": by_depth,
        "view_correct": view_correct,
        "fam_scores": fam_scores,
        "x": x,
        "y": y,
        "l": l,
    }


def _aggregate_contrasts(split_data: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    pairs = (
        ("graft_cdce", "parent"),
        ("dense_ctrl", "parent"),
        ("sham_ctrl", "parent"),
        ("graft_cdce", "sham_ctrl"),
        ("graft_cdce", "dense_ctrl"),
    )
    contrasts: Dict[str, Any] = {}
    pvals: Dict[str, float] = {}
    for treat, ctrl in pairs:
        t_views = [b for r in split_data[treat] for b in r["view_correct"]]
        c_views = [b for r in split_data[ctrl] for b in r["view_correct"]]
        t_fams = [f for r in split_data[treat] for f in r["fam_scores"]]
        c_fams = [f for r in split_data[ctrl] for f in r["fam_scores"]]
        key = f"{treat}_vs_{ctrl}"
        st = paired_statistical_report(c_views, t_views, c_fams, t_fams)
        contrasts[key] = st
        pvals[key] = float(st["mcnemar"].get("p_value", 1.0))
    return {"contrasts": contrasts, "holm_bonferroni": holm_adjust_map(pvals)}


def rescore(archive_path: Path, out_dir: Path) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    archive_bytes = archive_path.read_bytes()
    archive_sha256 = _sha256_bytes(archive_bytes)
    device = torch.device("cpu")

    # Exact datasets used by NB4 S20 full mode
    dev_fams = sample_execution_dataset("dev", depths=(4, 8), worlds_per_cell=4, start_world_id=5_000_000)
    confirm_fams = sample_execution_dataset("confirm", depths=(8, 16), worlds_per_cell=4, start_world_id=7_000_000)

    variants = ("parent", "graft_cdce", "dense_ctrl", "sham_ctrl")
    seeds = (7, 19, 41)

    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zf:
        raw_nb4 = json.loads(zf.read("nb4_full.json").decode("utf-8"))
        confirm_lock = json.loads(zf.read("nb4_confirm_lock.json").decode("utf-8"))
        member_inventory = {}
        for info in zf.infolist():
            if info.is_dir():
                continue
            member_bytes = zf.read(info.filename)
            member_inventory[info.filename] = {
                "size_bytes": info.file_size,
                "sha256": _sha256_bytes(member_bytes),
            }

        write_atomic_json_safe(out_dir / "ORIGINAL_NB4_FULL.json", raw_nb4)

        rescored_records: Dict[str, List[Dict[str, Any]]] = {v: [] for v in variants}
        dev_eval_pool: Dict[str, List[Dict[str, Any]]] = {v: [] for v in variants}
        conf_eval_pool: Dict[str, List[Dict[str, Any]]] = {v: [] for v in variants}

        for variant in variants:
            for seed in seeds:
                ckpt_name = f"checkpoints/{variant}_S20_s{seed}.pt"
                print(f"[Rescore] Loading {ckpt_name} ...", flush=True)
                ckpt_buf = io.BytesIO(zf.read(ckpt_name))
                ckpt = torch.load(ckpt_buf, map_location=device, weights_only=False)
                model = ElendrilHexcoreGraftWrapper(variant=variant, scale="S20").to(device)
                model.load_state_dict(ckpt["model"])
                model.eval()
                assert not model.disable_donor, f"{ckpt_name} had disable_donor stuck in checkpoint state"

                dev_res = _eval_split(model, dev_fams, device)
                conf_res = _eval_split(model, confirm_fams, device)

                # Verify exact parity with raw nb4_full.json pre-causal dev_funnel
                raw_dev = next(r for r in raw_nb4["dev_records"][variant] if int(r["seed"]) == seed)
                raw_dev_view = float(raw_dev["dev_funnel"]["stage2_view_accuracy"])
                assert abs(dev_res["funnel"]["stage2_view_accuracy"] - raw_dev_view) < 1e-6, (
                    f"Dev mismatch on {ckpt_name}: {dev_res['funnel']['stage2_view_accuracy']} vs {raw_dev_view}"
                )

                # Separately confirm the raw bug reproduction: confirm under disable_donor=True
                model.disable_donor = True
                bug_conf_res = _eval_split(model, confirm_fams, device)
                model.disable_donor = False

                # True repaired frozen causal suite on BOTH dev and confirm
                dev_causal = run_frozen_causal_suite(model, dev_res["x"], dev_res["y"], lengths=dev_res["l"])
                conf_causal = run_frozen_causal_suite(model, conf_res["x"], conf_res["y"], lengths=conf_res["l"])

                dev_eval_pool[variant].append(dev_res)
                conf_eval_pool[variant].append(conf_res)
                rescored_records[variant].append({
                    "variant": variant,
                    "seed": seed,
                    "step": int(ckpt.get("step", 1500)),
                    "checkpoint_sha256": member_inventory[ckpt_name]["sha256"],
                    "checkpoint_bytes": member_inventory[ckpt_name]["size_bytes"],
                    "params": parameter_receipt(model),
                    "raw_nb4_elapsed_s": raw_dev.get("elapsed_s"),
                    "raw_donor_cert": raw_dev.get("donor_cert"),
                    "dev_parity_verified": True,
                    "dev": {k: dev_res[k] for k in ("funnel", "renderer0_acc", "renderer1_acc", "renderer_gap", "by_family", "by_depth")},
                    "confirm_true": {k: conf_res[k] for k in ("funnel", "renderer0_acc", "renderer1_acc", "renderer_gap", "by_family", "by_depth")},
                    "confirm_raw_buggy_stuck_donor_off": bug_conf_res["funnel"],
                    "causal_dev": dev_causal,
                    "causal_confirm": conf_causal,
                })

    # Aggregate 3-seed means per variant
    summary_by_variant: Dict[str, Any] = {}
    for variant in variants:
        recs = rescored_records[variant]
        def _avg(fn) -> float:
            vals = [float(fn(r)) for r in recs]
            return round(sum(vals) / len(vals), 6)

        fams_dev = {
            fam: {
                "view_acc": _avg(lambda r, f=fam: r["dev"]["by_family"][f]["view_accuracy"]),
                "joint_acc": _avg(lambda r, f=fam: r["dev"]["by_family"][f]["joint_4view_accuracy"]),
                "world_resp": _avg(lambda r, f=fam: r["dev"]["by_family"][f]["world_responsive_rate"]),
            }
            for fam in ALL_EXECUTION_FAMILIES
        }
        fams_conf = {
            fam: {
                "view_acc": _avg(lambda r, f=fam: r["confirm_true"]["by_family"][f]["view_accuracy"]),
                "joint_acc": _avg(lambda r, f=fam: r["confirm_true"]["by_family"][f]["joint_4view_accuracy"]),
                "world_resp": _avg(lambda r, f=fam: r["confirm_true"]["by_family"][f]["world_responsive_rate"]),
            }
            for fam in ALL_EXECUTION_FAMILIES
        }
        depths_dev = {
            dk: {
                "view_acc": _avg(lambda r, d=dk: r["dev"]["by_depth"][d]["view_accuracy"]),
                "joint_acc": _avg(lambda r, d=dk: r["dev"]["by_depth"][d]["joint_4view_accuracy"]),
            }
            for dk in recs[0]["dev"]["by_depth"]
        }
        depths_conf = {
            dk: {
                "view_acc": _avg(lambda r, d=dk: r["confirm_true"]["by_depth"][d]["view_accuracy"]),
                "joint_acc": _avg(lambda r, d=dk: r["confirm_true"]["by_depth"][d]["joint_4view_accuracy"]),
            }
            for dk in recs[0]["confirm_true"]["by_depth"]
        }
        summary_by_variant[variant] = {
            "total_params": recs[0]["params"]["total_params"],
            "dev_mean": {
                "valid_state": _avg(lambda r: r["dev"]["funnel"]["stage1_valid_state_rate"]),
                "view_acc": _avg(lambda r: r["dev"]["funnel"]["stage2_view_accuracy"]),
                "world_resp": _avg(lambda r: r["dev"]["funnel"]["stage3_world_responsive_rate"]),
                "rend_inv": _avg(lambda r: r["dev"]["funnel"]["stage4_renderer_invariant_rate"]),
                "joint_4view": _avg(lambda r: r["dev"]["funnel"]["stage5_4view_joint_accuracy"]),
                "entropy": _avg(lambda r: r["causal_dev"]["base_entropy"]),
                "top_pred_conc": _avg(lambda r: r["causal_dev"]["top_pred_concentration"]),
                "by_family": fams_dev,
                "by_depth": depths_dev,
            },
            "confirm_mean": {
                "valid_state": _avg(lambda r: r["confirm_true"]["funnel"]["stage1_valid_state_rate"]),
                "view_acc": _avg(lambda r: r["confirm_true"]["funnel"]["stage2_view_accuracy"]),
                "world_resp": _avg(lambda r: r["confirm_true"]["funnel"]["stage3_world_responsive_rate"]),
                "rend_inv": _avg(lambda r: r["confirm_true"]["funnel"]["stage4_renderer_invariant_rate"]),
                "joint_4view": _avg(lambda r: r["confirm_true"]["funnel"]["stage5_4view_joint_accuracy"]),
                "entropy": _avg(lambda r: r["causal_confirm"]["base_entropy"]),
                "top_pred_conc": _avg(lambda r: r["causal_confirm"]["top_pred_concentration"]),
                "by_family": fams_conf,
                "by_depth": depths_conf,
            },
        }

    provenance = {
        "schema": "neon-gen-c-nb4-provenance-v1",
        "archive_filename": archive_path.name,
        "archive_size_bytes": len(archive_bytes),
        "archive_sha256": archive_sha256,
        "raw_device": raw_nb4.get("device"),
        "raw_n_gpus": raw_nb4.get("n_gpus"),
        "raw_elapsed_s": raw_nb4.get("elapsed_s"),
        "raw_x7_bridge": raw_nb4.get("x7_bridge"),
        "confirm_lock": confirm_lock,
        "notebook_commit_ref": "7128bcd5 (source commit 1fbd225b)",
        "members": member_inventory,
    }
    write_atomic_json_safe(out_dir / "PROVENANCE.json", provenance)

    rescored = {
        "schema": "neon-gen-c-nb4-rescored-v1",
        "bug_fixed_in": "research/neon_hexcore_program/observatory.py::_set_switch",
        "summary_by_variant": summary_by_variant,
        "paired_stats_dev": _aggregate_contrasts(dev_eval_pool),
        "paired_stats_confirm": _aggregate_contrasts(conf_eval_pool),
        "per_checkpoint_records": rescored_records,
    }
    write_atomic_json_safe(out_dir / "RESCORED_METRICS.json", rescored)
    print(f"[Rescore] Wrote curated results to {out_dir}", flush=True)
    return rescored


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("Experiment Result/Hexcore-GenC-NB4-S20-Graft"))
    args = parser.parse_args()
    rescore(args.archive, args.out_dir)


if __name__ == "__main__":
    main()
