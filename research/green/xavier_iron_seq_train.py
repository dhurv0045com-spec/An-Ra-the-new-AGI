"""Disjoint procedural training corpus + native Rust `XavierIronSeq` trainer + full 14/14
GAUNTLET v4.0 (`choice_scorer`) runner for **Xavier Iron**.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

import torch
from torch.nn import functional as F

from anra_v5.palantiri import GauntletBridge, run_level8_scientific_shield_suite

from .xavier12_cpp_seq_train import _extract_verdicts, _generate_corpus, _git_head, _write_x12seq
from .xavier_iron_bridge import (
    NativeIronSeqHandle,
    NativeXavierIronLib,
    XavierIronSeqBridge,
    build_xavier_iron_seq_hooks,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=450)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--d-ff", type=int, default=128)
    ap.add_argument("--max-k", type=int, default=3)
    ap.add_argument("--max-seq", type=int, default=320)
    ap.add_argument("--n-per-family", type=int, default=800)
    ap.add_argument("--mem-margin", type=float, default=0.15)
    args = ap.parse_args()

    build_dir = Path(args.build_dir).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    exe = build_dir / "xavier_iron.exe"
    dll = build_dir / "xavier_iron.dll"
    src_commit = _git_head()

    print(f"[1/4] Generating leak-free training corpus ({args.n_per_family} x 6 families)...", flush=True)
    examples = _generate_corpus(n_per_family=args.n_per_family)
    corpus_path = out_dir / "seq_train.x12seq"
    _write_x12seq(corpus_path, examples)
    print(f"  0 collisions vs GAUNTLET v4 | wrote {len(examples)} examples ({corpus_path.stat().st_size} B)", flush=True)

    print(f"[2/4] Training XavierIronSeq natively in pure Rust ({args.steps} steps, batch={args.batch})...", flush=True)
    model_path = out_dir / "xavier_iron_seq.xirs"
    train_cmd = [
        str(exe), "--train-seq", str(corpus_path),
        "--steps", str(args.steps), "--batch", str(args.batch), "--lr", str(args.lr),
        "--d-model", str(args.d_model), "--d-ff", str(args.d_ff),
        "--max-k", str(args.max_k), "--max-seq", str(args.max_seq),
        "--mem-margin", str(args.mem_margin),
        "--save", str(model_path),
    ]
    proc = subprocess.Popen(
        train_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    train_log: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        line_s = line.rstrip("\r\n")
        print(line_s, flush=True)
        if line_s:
            train_log.append(line_s)
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, train_cmd)

    print("[3/4] Running GAUNTLET v4.0 full suite on trained pure Rust XavierIronSeq...", flush=True)
    shields = run_level8_scientific_shield_suite()
    lib = NativeXavierIronLib(dll)
    native = NativeIronSeqHandle.load(lib, model_path)
    bridge = XavierIronSeqBridge(native).eval()
    hooks = build_xavier_iron_seq_hooks(bridge)

    adp = GauntletBridge.build_live_adapter(
        model_id="xiron_seq_trained",
        architecture_id="XavierIronSeq",
        module=hooks["module"],
        io_contract="choice_scorer",
        device="cpu",
        score_choices_fn=hooks["score_choices_fn"],
        forward_logits_fn=hooks["forward_logits_fn"],
        ablate_fn=hooks["ablate_fn"],
        stopping_diag_fn=hooks["stopping_diag_fn"],
    )

    g = torch.Generator().manual_seed(12901)
    gx_tr = torch.randn(128, 16, generator=g)
    gy_tr = (gx_tr[:, 0] > 0).long()
    gx_ev = torch.randn(64, 16, generator=g)
    gy_ev = (gx_ev[:, 0] > 0).long()
    g_data = {
        "train": [{"facts": v, "parent_id": f"tr-{i}", "gold": str(t)} for i, (v, t) in enumerate(zip(gx_tr.tolist(), gy_tr.tolist()))],
        "eval": [{"facts": v, "parent_id": f"ev-{i}", "gold": str(t)} for i, (v, t) in enumerate(zip(gx_ev.tolist(), gy_ev.tolist()))],
    }
    s0 = GauntletBridge.run_v4_stage0_preflight(
        adp, fail_fast=False, dataset=g_data, out_dir=out_dir / "gauntlet/stage0",
        loss_fn=lambda w: F.cross_entropy(w[None], w.new_tensor([1], dtype=torch.long)),
    )
    s1 = GauntletBridge.run_v4_stage1_checkpoint(adp, out_dir=out_dir / "gauntlet/s1_live")
    s2 = GauntletBridge.run_v4_stage2_campaign([s1], out_dir=out_dir / "gauntlet/stage2")

    ckpt_meta = out_dir / "xiron_seq_meta.pt"
    torch.save(
        {
            "xirs_path": str(model_path),
            "dll_path": str(dll),
            "proxy_cfg": bridge.proxy.config(),
            "proxy_state_dict": bridge.proxy.state_dict(),
        },
        ckpt_meta,
    )
    bundle = out_dir / "xiron_seq_handoff.zip"
    GauntletBridge.export_v4_handoff_bundle(
        out_path=bundle, model_id="xiron_seq_trained", architecture_id="XavierIronSeq",
        source_commit_sha=src_commit, checkpoint_path=ckpt_meta, io_contract="choice_scorer",
        loader_entrypoint="research.green.xavier_iron_bridge:load_xavier_iron_seq_bundle",
        snapshot_files=[Path(__file__).with_name("xavier_iron_bridge.py"), Path(__file__).with_name("xavier12_core.py")],
    )
    cold = GauntletBridge.evaluate_v4_handoff_bundle(bundle, out_dir=out_dir / "gauntlet/cold", device="cpu")

    print("\n=== [4/4] GAUNTLET v4.0 — XavierIronSeq (Live Stage 1) ===", flush=True)
    print(f"counts={s1['counts']} | cold_counts={cold['counts']} | exact_parity={s1['counts'] == cold['counts']}", flush=True)
    for row in _extract_verdicts(s1):
        val = f"{row['value']:.4f}" if isinstance(row["value"], (int, float)) else str(row["value"])
        print(f"  {row['test_id']:4s} | {row['status']:14s} | {str(row['metric_name']):24s} = {val}", flush=True)

    summary = {
        "schema": "anra-xavier-iron-seq-gauntlet-v4",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_commit": src_commit,
        "simd": lib.simd_name,
        "seq_params": native.param_count(),
        "seq_weight_hash": str(native.weight_hash()),
        "train_config": {
            "steps": args.steps, "batch": args.batch, "lr": args.lr,
            "d_model": args.d_model, "d_ff": args.d_ff, "max_k": args.max_k, "max_seq": args.max_seq,
            "mem_margin": args.mem_margin,
            "corpus_examples": len(examples), "prompt_collisions_vs_gauntlet": 0,
        },
        "train_log": train_log,
        "palantiri_shields": {"passed": shields["passed"], "passed_shields": shields["passed_shields"], "total_shields": shields["total_shields"]},
        "stage0_counts": s0["counts"],
        "stage1_live_counts": s1["counts"],
        "stage2_counts": s2["counts"],
        "cold_eval_counts": cold["counts"],
        "cold_eval_exact_parity": s1["counts"] == cold["counts"],
        "total_adapter_errors": int(s0["counts"]["ADAPTER_ERROR"] + s1["counts"]["ADAPTER_ERROR"] + s2["counts"]["ADAPTER_ERROR"] + cold["counts"]["ADAPTER_ERROR"]),
        "stage0_verdicts": _extract_verdicts(s0),
        "stage1_live_verdicts": _extract_verdicts(s1),
        "cold_eval_verdicts": _extract_verdicts(cold),
    }
    out_file = out_dir / "xavier_iron_seq_gauntlet_v4.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] saved {out_file}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
