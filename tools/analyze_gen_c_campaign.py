"""Analyze and independently rescore the Generation C V2 GPU campaign archives (NB1, NB2, NB3)."""
from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence
import zipfile

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.neon_hexcore_program.architectures.models import build_architecture, parameter_receipt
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


def _zip_inventory(zf: zipfile.ZipFile) -> Dict[str, Dict[str, Any]]:
    inventory: Dict[str, Dict[str, Any]] = {}
    for info in zf.infolist():
        if info.is_dir():
            continue
        member_bytes = zf.read(info.filename)
        inventory[info.filename] = {
            "size_bytes": info.file_size,
            "sha256": _sha256_bytes(member_bytes),
        }
    return inventory


def _subset_funnel(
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


def export_nb1(nb1_path: Path, out_dir: Path) -> Dict[str, Any]:
    """Export NB1 full GPU JSON and SHA-256 provenance without copying ZIPs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    archive_bytes = nb1_path.read_bytes()
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zf:
        raw_nb1 = json.loads(zf.read("nb1_full.json").decode("utf-8"))
        members = _zip_inventory(zf)

    write_atomic_json_safe(out_dir / "NB1_FULL.json", raw_nb1)
    provenance = {
        "schema": "neon-gen-c-nb1-provenance-v1",
        "archive_filename": nb1_path.name,
        "archive_size_bytes": len(archive_bytes),
        "archive_sha256": _sha256_bytes(archive_bytes),
        "raw_schema": raw_nb1.get("schema"),
        "raw_mode": raw_nb1.get("mode"),
        "raw_device": raw_nb1.get("device"),
        "raw_elapsed_s": raw_nb1.get("elapsed_s"),
        "members": members,
    }
    write_atomic_json_safe(out_dir / "PROVENANCE.json", provenance)
    print(f"[NB1] Exported NB1_FULL.json & PROVENANCE.json -> {out_dir}", flush=True)
    return provenance


def export_nb2(nb2_path: Path, out_dir: Path) -> Dict[str, Any]:
    """Export NB2 full GPU JSON, provenance, and curated continual/synergy/factorial summary."""
    out_dir.mkdir(parents=True, exist_ok=True)
    archive_bytes = nb2_path.read_bytes()
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zf:
        raw_nb2 = json.loads(zf.read("nb2_full.json").decode("utf-8"))
        members = _zip_inventory(zf)

    write_atomic_json_safe(out_dir / "NB2_FULL.json", raw_nb2)
    provenance = {
        "schema": "neon-gen-c-nb2-provenance-v1",
        "archive_filename": nb2_path.name,
        "archive_size_bytes": len(archive_bytes),
        "archive_sha256": _sha256_bytes(archive_bytes),
        "raw_schema": raw_nb2.get("schema"),
        "raw_mode": raw_nb2.get("mode"),
        "raw_device": raw_nb2.get("device"),
        "raw_elapsed_s": raw_nb2.get("elapsed_s"),
        "members": members,
    }
    write_atomic_json_safe(out_dir / "PROVENANCE.json", provenance)

    # 1. Rank continual retention arms within each regime
    retention_ranked: Dict[str, List[Dict[str, Any]]] = {}
    for reg, arm_map in raw_nb2["continual_retention"].items():
        rows: List[Dict[str, Any]] = []
        for arm, stats in arm_map.items():
            old_m = float(stats["old_after"]["mean"])
            new_m = float(stats["new_acc"]["mean"])
            arith = 0.5 * (old_m + new_m)
            harm = (2.0 * old_m * new_m / (old_m + new_m)) if (old_m + new_m) > 0.0 else 0.0
            rows.append({
                "arm": arm,
                "parent_acc": stats["parent_acc"]["mean"],
                "old_after": old_m,
                "old_after_std": stats["old_after"]["std"],
                "new_acc": new_m,
                "new_acc_std": stats["new_acc"]["std"],
                "forgetting": stats["forgetting"]["mean"],
                "mean_old_new": round(arith, 6),
                "harmonic_old_new": round(harm, 6),
                "mean_rank_q1": stats.get("mean_rank_q1"),
                "gated_seeds": stats.get("gated_seeds", 0),
                "status": stats.get("status"),
            })
        rows.sort(key=lambda r: (r["harmonic_old_new"], r["mean_old_new"], r["old_after"]), reverse=True)
        retention_ranked[reg] = rows

    # 2. Arch x Optimizer deltas over AdamW
    arch_opt = raw_nb2["pair_and_triple_synergies"]["arch_x_opt_eval_acc"]
    arch_opt_deltas: Dict[str, Any] = {}
    for arch in ("baseline_rope", "qios_v2", "neon_cdce"):
        base_m = float(arch_opt[f"{arch}+adamw"]["mean"])
        muon_m = float(arch_opt[f"{arch}+muon_v2"]["mean"])
        cert_m = float(arch_opt[f"{arch}+certified_v2"]["mean"])
        arch_opt_deltas[arch] = {
            "adamw": base_m,
            "muon_v2": muon_m,
            "certified_v2": cert_m,
            "muon_v2_minus_adamw": round(muon_m - base_m, 6),
            "certified_v2_minus_adamw": round(cert_m - base_m, 6),
        }

    # 3. 2^3 CDCE factorial main effects (cos, pol, nd)
    fact = raw_nb2["pair_and_triple_synergies"]["cdce_2x2x2_factorial"]
    def _main_effect(bit_idx: int) -> Dict[str, float]:
        zeros = [float(v["mean"]) for k, v in fact.items() if k.split("_")[bit_idx].endswith("0")]
        ones = [float(v["mean"]) for k, v in fact.items() if k.split("_")[bit_idx].endswith("1")]
        m0 = sum(zeros) / len(zeros)
        m1 = sum(ones) / len(ones)
        return {"off_mean": round(m0, 6), "on_mean": round(m1, 6), "main_effect": round(m1 - m0, 6)}

    best_cell_name, best_cell_val = max(fact.items(), key=lambda kv: float(kv[1]["mean"]))
    curated = {
        "schema": "neon-gen-c-nb2-curated-v1",
        "continual_retention_ranked": retention_ranked,
        "arch_x_opt_deltas_over_adamw": arch_opt_deltas,
        "cdce_factorial_main_effects": {
            "use_cosine": _main_effect(0),
            "use_polar_fiber": _main_effect(1),
            "non_diluted_router": _main_effect(2),
            "best_cell": {"cell": best_cell_name, **best_cell_val},
            "all_cells": fact,
        },
        "metacognition_stopping": raw_nb2["metacognition_stopping"],
    }
    write_atomic_json_safe(out_dir / "CURATED_SUMMARY.json", curated)
    print(f"[NB2] Exported NB2_FULL.json, PROVENANCE.json & CURATED_SUMMARY.json -> {out_dir}", flush=True)
    return curated


@torch.no_grad()
def _inspect_routing_and_eval(
    model: torch.nn.Module,
    arch_name: str,
    x_ev: torch.Tensor,
    y_ev: torch.Tensor,
    l_ev: torch.Tensor,
) -> Dict[str, Any]:
    """Run clean forward pass capturing routing alpha / copy_gate plus standalone head accuracies."""
    model.eval()
    alpha_holder: List[torch.Tensor] = []
    hook_handle = None
    if hasattr(model, "router"):
        def _hook(_mod: torch.nn.Module, _inp: Any, out: Any) -> None:
            if isinstance(out, tuple) and len(out) == 2 and torch.is_tensor(out[1]):
                alpha_holder.append(out[1].detach().float().cpu())
        hook_handle = model.router.register_forward_hook(_hook)  # type: ignore[arg-type]

    try:
        out = model(x_ev, lengths=l_ev)
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    logits = out["logits"].float()
    probs = F.softmax(logits, dim=-1)
    preds = logits.argmax(dim=-1)
    counts = torch.bincount(preds, minlength=logits.shape[-1])
    top_tok = int(counts.argmax().item())
    top_conc = float(counts.max().item() / max(1, len(preds)))
    mean_entropy = float(-(probs * probs.clamp(min=1e-8).log()).sum(dim=-1).mean().item())

    diag: Dict[str, Any] = {
        "mean_entropy": round(mean_entropy, 6),
        "top_pred_concentration": round(top_conc, 6),
        "top_pred_token": top_tok,
        "top_pred_char": chr(top_tok) if 32 <= top_tok < 127 else None,
        "view_correct": (preds == y_ev).cpu().tolist(),
        "preds": preds.cpu(),
    }

    if alpha_holder:
        a = torch.cat([t.reshape(-1) for t in alpha_holder], dim=0)
        # Check standalone lang_head vs state_head view accuracies with clean restoration
        prev_dl = bool(model.router.disable_lang)
        prev_ds = bool(model.router.disable_state)
        try:
            model.router.disable_lang = False
            model.router.disable_state = True
            lang_preds = model(x_ev, lengths=l_ev)["logits"].float().argmax(dim=-1)
            lang_acc = float((lang_preds == y_ev).float().mean().item())

            model.router.disable_lang = True
            model.router.disable_state = False
            state_preds = model(x_ev, lengths=l_ev)["logits"].float().argmax(dim=-1)
            state_acc = float((state_preds == y_ev).float().mean().item())
        finally:
            model.router.disable_lang = prev_dl
            model.router.disable_state = prev_ds

        diag["router"] = {
            "alpha_mean": round(float(a.mean().item()), 6),
            "alpha_std": round(float(a.std(unbiased=False).item()), 6),
            "alpha_min": round(float(a.min().item()), 6),
            "alpha_max": round(float(a.max().item()), 6),
            "frac_alpha_lt_0_05": round(float((a < 0.05).float().mean().item()), 6),
            "frac_alpha_gt_0_95": round(float((a > 0.95).float().mean().item()), 6),
            "lang_only_view_acc": round(lang_acc, 6),
            "state_only_view_acc": round(state_acc, 6),
        }
    elif arch_name == "pointer_rope":
        diag["copy_gate_mean"] = round(float(out.get("diagnostics", {}).get("copy_gate", 0.0)), 6)

    return diag


def rescore_nb3(nb3_path: Path, out_dir: Path) -> Dict[str, Any]:
    """Load all 31 NB3 checkpoints from ZIP in memory, verify parity, measure alpha & repaired causal ablations."""
    out_dir.mkdir(parents=True, exist_ok=True)
    archive_bytes = nb3_path.read_bytes()
    archive_sha256 = _sha256_bytes(archive_bytes)
    device = torch.device("cpu")

    eval_fams = sample_execution_dataset("confirm", depths=(4, 8, 16), worlds_per_cell=3, start_world_id=7_000_000)
    ev_rows = [v for f in eval_fams for v in f["views"]]
    x_ev, y_ev, l_ev = collate_execution_batch(ev_rows, device)

    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zf:
        raw_nb3 = json.loads(zf.read("nb3_full.json").decode("utf-8"))
        member_inventory = _zip_inventory(zf)
        write_atomic_json_safe(out_dir / "ORIGINAL_NB3_FULL.json", raw_nb3)

        runs = raw_nb3["runs"]
        per_run_records: List[Dict[str, Any]] = []
        pool: Dict[tuple[str, str], List[Dict[str, Any]]] = {}

        for idx, raw_r in enumerate(runs, 1):
            arch = str(raw_r["architecture"])
            scale = str(raw_r["scale"])
            seed = int(raw_r["seed"])
            ckpt_name = f"checkpoints/{arch}_{scale}_s{seed}.pt"
            ckpt_bytes = zf.read(ckpt_name)
            saved = torch.load(io.BytesIO(ckpt_bytes), map_location=device, weights_only=False)

            model = build_architecture(arch, scale=scale).to(device)
            model.load_state_dict(saved["model"])
            model.eval()

            overall = compute_process_funnel(model, eval_fams, collate_execution_batch, device)
            raw_pf = raw_r["process_funnel"]
            stage_keys = (
                "stage1_valid_state_rate",
                "stage2_view_accuracy",
                "stage3_world_responsive_rate",
                "stage4_renderer_invariant_rate",
                "stage5_4view_joint_accuracy",
            )
            max_diff = max(abs(float(overall[k]) - float(raw_pf[k])) for k in stage_keys)
            parity_ok = max_diff < 1e-6
            assert parity_ok, f"Parity failed for {ckpt_name}: diff={max_diff}"

            inspect = _inspect_routing_and_eval(model, arch, x_ev, y_ev, l_ev)
            preds = inspect.pop("preds")
            view_correct = inspect.pop("view_correct")
            fam_scores = [1.0 if all(view_correct[4 * i : 4 * (i + 1)]) else 0.0 for i in range(len(eval_fams))]

            by_family = {
                fam: _subset_funnel(eval_fams, preds, y_ev, [i for i, f in enumerate(eval_fams) if f["family"] == fam])
                for fam in ALL_EXECUTION_FAMILIES
            }
            by_depth = {
                f"L{d}": _subset_funnel(eval_fams, preds, y_ev, [i for i, f in enumerate(eval_fams) if int(f["depth"]) == d])
                for d in sorted({int(f["depth"]) for f in eval_fams})
            }

            repaired_causal = run_frozen_causal_suite(model, x_ev, y_ev, lengths=l_ev)
            raw_ci = raw_r.get("causal_interventions", {})
            rep_ci = repaired_causal["interventions"]
            raw_minus_repaired = {}
            for sw_name, r_vals in raw_ci.items():
                if sw_name in rep_ci:
                    raw_minus_repaired[sw_name] = {
                        "raw_flip_rate": round(float(r_vals["flip_rate"]), 6),
                        "repaired_flip_rate": round(float(rep_ci[sw_name]["flip_rate"]), 6),
                        "raw_minus_repaired_flip_rate": round(float(r_vals["flip_rate"]) - float(rep_ci[sw_name]["flip_rate"]), 6),
                        "raw_kl": round(float(r_vals.get("kl_div", 0.0)), 6),
                        "repaired_kl": round(float(rep_ci[sw_name]["kl_div"]), 6),
                    }

            alpha_msg = ""
            if "router" in inspect:
                alpha_msg = f" alpha={inspect['router']['alpha_mean']:.4f} lang={inspect['router']['lang_only_view_acc']:.4f} state={inspect['router']['state_only_view_acc']:.4f}"
            print(
                f"[NB3-Rescore] {idx:2d}/{len(runs)} {scale:3s} {arch:18s} s{seed:2d} parity={parity_ok} (max_diff={max_diff:.2e}) view={overall['stage2_view_accuracy']:.4f}{alpha_msg}",
                flush=True,
            )

            rec = {
                "architecture": arch,
                "scale": scale,
                "seed": seed,
                "steps": raw_r["steps"],
                "batch_size": raw_r["batch_size"],
                "optimizer": raw_r["optimizer"],
                "elapsed_s": raw_r["elapsed_s"],
                "first_ce_loss": raw_r["first_ce_loss"],
                "last_ce_loss": raw_r["last_ce_loss"],
                "checkpoint_sha256": member_inventory[ckpt_name]["sha256"],
                "checkpoint_bytes": member_inventory[ckpt_name]["size_bytes"],
                "total_params": parameter_receipt(model)["total_params"],
                "funnel_parity_verified": parity_ok,
                "max_funnel_diff": max_diff,
                "funnel": overall,
                "by_family": by_family,
                "by_depth": by_depth,
                "routing_diagnostics": inspect,
                "repaired_causal_suite": repaired_causal,
                "raw_vs_repaired_causal_deltas": raw_minus_repaired,
                "milestones": raw_r["milestones"],
            }
            per_run_records.append(rec)
            pool.setdefault((scale, arch), []).append({
                "rec": rec,
                "view_correct": view_correct,
                "fam_scores": fam_scores,
            })

            del model, saved
            gc.collect()

    # Aggregate means per (scale, architecture)
    scale_order = ("S3", "S9", "S20")
    summary_by_scale_arch: Dict[str, Dict[str, Any]] = {}
    for sc in scale_order:
        summary_by_scale_arch[sc] = {}
        for (k_sc, arch), items in sorted(pool.items()):
            if k_sc != sc:
                continue
            recs = [it["rec"] for it in items]
            n = len(recs)
            def _mean(fn) -> float:
                return round(sum(float(fn(r)) for r in recs) / n, 6)

            entry: Dict[str, Any] = {
                "n_seeds": n,
                "seeds": [r["seed"] for r in recs],
                "total_params": recs[0]["total_params"],
                "optimizer": recs[0]["optimizer"],
                "mean_valid_state": _mean(lambda r: r["funnel"]["stage1_valid_state_rate"]),
                "mean_view_acc": _mean(lambda r: r["funnel"]["stage2_view_accuracy"]),
                "mean_world_resp": _mean(lambda r: r["funnel"]["stage3_world_responsive_rate"]),
                "mean_rend_inv": _mean(lambda r: r["funnel"]["stage4_renderer_invariant_rate"]),
                "mean_joint_4view": _mean(lambda r: r["funnel"]["stage5_4view_joint_accuracy"]),
                "mean_entropy": _mean(lambda r: r["routing_diagnostics"]["mean_entropy"]),
                "mean_top_pred_conc": _mean(lambda r: r["routing_diagnostics"]["top_pred_concentration"]),
                "by_family": {
                    fam: {
                        "view_acc": _mean(lambda r, f=fam: r["by_family"][f]["view_accuracy"]),
                        "joint_acc": _mean(lambda r, f=fam: r["by_family"][f]["joint_4view_accuracy"]),
                        "world_resp": _mean(lambda r, f=fam: r["by_family"][f]["world_responsive_rate"]),
                    }
                    for fam in ALL_EXECUTION_FAMILIES
                },
                "by_depth": {
                    dk: {
                        "view_acc": _mean(lambda r, d=dk: r["by_depth"][d]["view_accuracy"]),
                        "joint_acc": _mean(lambda r, d=dk: r["by_depth"][d]["joint_4view_accuracy"]),
                    }
                    for dk in ("L4", "L8", "L16")
                },
            }
            if "router" in recs[0]["routing_diagnostics"]:
                entry["router_means"] = {
                    "alpha_mean": _mean(lambda r: r["routing_diagnostics"]["router"]["alpha_mean"]),
                    "alpha_max": max(r["routing_diagnostics"]["router"]["alpha_max"] for r in recs),
                    "frac_alpha_lt_0_05": _mean(lambda r: r["routing_diagnostics"]["router"]["frac_alpha_lt_0_05"]),
                    "lang_only_view_acc": _mean(lambda r: r["routing_diagnostics"]["router"]["lang_only_view_acc"]),
                    "state_only_view_acc": _mean(lambda r: r["routing_diagnostics"]["router"]["state_only_view_acc"]),
                }
            if "copy_gate_mean" in recs[0]["routing_diagnostics"]:
                entry["mean_copy_gate"] = _mean(lambda r: r["routing_diagnostics"]["copy_gate_mean"])
            summary_by_scale_arch[sc][arch] = entry

    # Paired statistical tests at each scale
    contrast_specs = {
        "S3": (
            ("qios_v2", "baseline_rope"),
            ("neon_cdce", "baseline_rope"),
            ("pointer_rope", "baseline_rope"),
            ("hitchhiker_hexcore", "baseline_rope"),
            ("qios_v2", "pointer_rope"),
            ("neon_cdce", "pointer_rope"),
            ("qios_v2", "neon_cdce"),
        ),
        "S9": (
            ("qios_v2", "pointer_rope"),
            ("neon_cdce", "pointer_rope"),
            ("hitchhiker_hexcore", "pointer_rope"),
            ("qios_v2", "neon_cdce"),
        ),
        "S20": (
            ("qios_v2", "pointer_rope"),
            ("neon_cdce", "pointer_rope"),
            ("hitchhiker_hexcore", "pointer_rope"),
            ("qios_v2", "neon_cdce"),
        ),
    }
    paired_stats: Dict[str, Any] = {}
    for sc, pairs in contrast_specs.items():
        contrasts: Dict[str, Any] = {}
        pvals: Dict[str, float] = {}
        for treat, ctrl in pairs:
            t_items = sorted(pool[(sc, treat)], key=lambda it: it["rec"]["seed"])
            c_items = sorted(pool[(sc, ctrl)], key=lambda it: it["rec"]["seed"])
            t_views = [b for it in t_items for b in it["view_correct"]]
            c_views = [b for it in c_items for b in it["view_correct"]]
            t_fams = [f for it in t_items for f in it["fam_scores"]]
            c_fams = [f for it in c_items for f in it["fam_scores"]]
            key = f"{treat}_vs_{ctrl}"
            st = paired_statistical_report(c_views, t_views, c_fams, t_fams)
            contrasts[key] = st
            pvals[key] = float(st["mcnemar"].get("p_value", 1.0))
        paired_stats[sc] = {"contrasts": contrasts, "holm_bonferroni": holm_adjust_map(pvals)}

    provenance = {
        "schema": "neon-gen-c-nb3-provenance-v1",
        "archive_filename": nb3_path.name,
        "archive_size_bytes": len(archive_bytes),
        "archive_sha256": archive_sha256,
        "raw_schema": raw_nb3.get("schema"),
        "raw_mode": raw_nb3.get("mode"),
        "raw_device": raw_nb3.get("device"),
        "raw_n_gpus": raw_nb3.get("n_gpus"),
        "raw_elapsed_s": raw_nb3.get("elapsed_s"),
        "preflight_shields_passed": raw_nb3.get("preflight_shields_passed"),
        "n_runs": len(runs),
        "n_checkpoints_verified": len(per_run_records),
        "all_31_funnel_parity_verified": all(r["funnel_parity_verified"] for r in per_run_records),
        "members": member_inventory,
    }
    write_atomic_json_safe(out_dir / "PROVENANCE.json", provenance)

    rescored = {
        "schema": "neon-gen-c-nb3-rescored-v1",
        "all_31_funnel_parity_verified": provenance["all_31_funnel_parity_verified"],
        "y8_cosine_vs_dot_probe": raw_nb3.get("y8_cosine_vs_dot_probe"),
        "scale_receipts": raw_nb3.get("scale_receipts"),
        "summary_by_scale_arch": summary_by_scale_arch,
        "paired_stats_by_scale": paired_stats,
        "per_run_records": per_run_records,
    }
    write_atomic_json_safe(out_dir / "RESCORED_METRICS.json", rescored)
    print(f"[NB3-Rescore] All {len(per_run_records)} checkpoints verified & exported -> {out_dir}", flush=True)
    return rescored


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nb1", type=Path, required=True)
    parser.add_argument("--nb2", type=Path, required=True)
    parser.add_argument("--nb3", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, default=Path("Experiment Result"))
    args = parser.parse_args()

    export_nb1(args.nb1, args.out_root / "Hexcore-GenC-NB1-Mechanisms")
    export_nb2(args.nb2, args.out_root / "Hexcore-GenC-NB2-Interactions-Retention-Metacog")
    rescored = rescore_nb3(args.nb3, args.out_root / "Hexcore-GenC-NB3-Architectures-Scaling")
    assert rescored["all_31_funnel_parity_verified"] is True


if __name__ == "__main__":
    main()
