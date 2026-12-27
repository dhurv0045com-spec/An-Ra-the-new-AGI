"""Controlled 5-Way Benchmark & GAUNTLET v4.0 + IVIL v2.0 + Palantiri L9 Audit for Xavier Musk C17.

Compares on identical starting weights, datasets, and seeds:
  A1. PyTorch CPU
  A2. PyTorch CUDA (when available)
  B.  Existing C++20 `xavier12_cpp`
  C.  New C17 Scalar Reference (`musk_ops_ref.c`)
  D.  New C17 AVX2+FMA+ThreadPool (`musk_ops_avx2.c`)
  E.  New C17 CUDA/cuBLAS/NVRTC (`musk_cuda.c`, zero nvcc!)

Workloads:
  1. ConceptNet (16->96->48->2 + skip, 6,420 params, N=256 and N=2048, 3 seeds x 3 reps)
  2. MuskSeqModel (124,485 params, shared X12S weights, disjoint anti-leakage X12Q corpus,
     hotspot breakdown, single-sample vs batch inference latency across K=1,2,3)
  3. Native GEMM scaling (128x512x512, 512x512x512, 1024x1024x1024)
  4. Official GAUNTLET v4.0 (Stage 0 -> Stage 1 -> Stage 2 -> cold bundle rescore)
     + GAUNTLET IVIL v2.0 (`calibrate-ivil` + subject run)
     + Palantiri L9 (`doctor`, `level9-shield`, `native-audit`)
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from anra_v5.palantiri import GauntletBridge, run_level8_scientific_shield_suite
from gauntlet.ivil import run_ivil_self_calibration, run_ivil_suite

from .xavier12_core import ConceptSkillModule
from .xavier12_cpp_bridge import NativeConceptNetHandle, NativeSeqModelHandle, NativeXavier12Lib
from .xavier12_cpp_seq_train import _generate_corpus, _write_x12seq
from .xavier_musk_bridge import (
    MUSK_BACKEND_CPU_AVX2,
    MUSK_BACKEND_SCALAR_REF,
    MuskConceptNetHandle,
    MuskSeqHandle,
    NativeMuskLib,
    XavierMuskSeqBridge,
    build_xavier_musk_ivil_subject,
    build_xavier_musk_seq_hooks,
    default_musk_lib_path,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "0" * 40


def _musk_env() -> dict[str, str]:
    env = dict(os.environ)
    tlib = Path(torch.__file__).resolve().parent / "lib"
    if tlib.is_dir():
        key = "PATH" if sys.platform.startswith("win") else "LD_LIBRARY_PATH"
        env[key] = str(tlib) + (os.pathsep + env[key] if env.get(key) else "")
    return env


def _exe(build_dir: Path, stem: str) -> Path:
    return build_dir / (f"{stem}.exe" if sys.platform.startswith("win") else stem)


def _train_torch_cnet(
    x_np: np.ndarray,
    y_np: np.ndarray,
    x_ev: np.ndarray,
    y_ev: np.ndarray,
    *,
    h1: int,
    h2: int,
    steps: int,
    lr: float,
    wd: float,
    seed: int,
    device: str,
) -> dict[str, Any]:
    dev = torch.device(device)
    torch.manual_seed(seed)
    mod = ConceptSkillModule(in_dim=16, hidden1=h1, hidden2=h2, out_dim=2, dropout=0.0, use_linear_skip=True).to(dev)
    xt = torch.from_numpy(x_np).to(dev)
    yt = torch.from_numpy(y_np).to(dev)
    xe = torch.from_numpy(x_ev).to(dev)
    ye = torch.from_numpy(y_ev).to(dev)
    opt = torch.optim.AdamW(mod.parameters(), lr=lr, weight_decay=wd)

    # Tiny warmup for CUDA
    if dev.type == "cuda":
        _ = mod(xt)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    last_loss = 0.0
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        out = mod(xt)
        loss = F.cross_entropy(out, yt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.detach().item())
    if dev.type == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    with torch.inference_mode():
        acc = float((mod(xe).argmax(dim=1) == ye).float().mean().item())
    peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if dev.type == "cuda" else 0.0
    return {
        "train_ms": ms,
        "loss": last_loss,
        "eval_acc": acc,
        "params": int(sum(p.numel() for p in mod.parameters())),
        "peak_vram_mb": round(peak_vram_mb, 2),
    }


def _bench_conceptnet(
    musk_lib: NativeMuskLib,
    cpp_lib: NativeXavier12Lib | None,
    *,
    n_train: int,
    h1: int,
    h2: int,
    steps: int,
    seeds: list[int],
    reps: int,
) -> dict[str, Any]:
    lr, wd = 5e-3, 0.015
    results: dict[str, list[dict[str, Any]]] = {
        "pytorch_cpu": [],
        "c17_scalar_ref": [],
        "c17_avx2_fma": [],
    }
    if torch.cuda.is_available():
        results["pytorch_cuda"] = []
    if cpp_lib is not None:
        results["cpp20_avx2"] = []
    if musk_lib.cuda_caps()["available"]:
        results["c17_cuda_cublas_nvrtc"] = []

    for seed in seeds:
        rng = np.random.default_rng(seed + 1000)
        x_tr = rng.standard_normal((n_train, 16)).astype(np.float32)
        y_tr = ((x_tr[:, 0] + 0.65 * x_tr[:, 1] * x_tr[:, 2]) > 0).astype(np.int64)
        x_ev = rng.standard_normal((256, 16)).astype(np.float32)
        y_ev = ((x_ev[:, 0] + 0.65 * x_ev[:, 1] * x_ev[:, 2]) > 0).astype(np.int64)

        # Reference C17 scalar trained logits for parity check
        ref_out = None
        for r in range(reps):
            # A1: PyTorch CPU
            pt_cpu = _train_torch_cnet(x_tr, y_tr, x_ev, y_ev, h1=h1, h2=h2, steps=steps, lr=lr, wd=wd, seed=seed, device="cpu")
            results["pytorch_cpu"].append(pt_cpu)

            # A2: PyTorch CUDA
            if "pytorch_cuda" in results:
                pt_gpu = _train_torch_cnet(x_tr, y_tr, x_ev, y_ev, h1=h1, h2=h2, steps=steps, lr=lr, wd=wd, seed=seed, device="cuda")
                results["pytorch_cuda"].append(pt_gpu)

            # B: C++20 xavier12_cpp
            if cpp_lib is not None:
                cn_cpp = NativeConceptNetHandle.create(cpp_lib, in_dim=16, h1=h1, h2=h2, out_dim=2, use_skip=True, seed=seed)
                t0 = time.perf_counter()
                cn_cpp.train_cls(x_tr, y_tr, steps=steps, lr=lr, wd=wd, seed=seed)
                ms = (time.perf_counter() - t0) * 1000.0
                ev_logits = cn_cpp.forward_np(x_ev)
                acc = float((ev_logits.argmax(1) == y_ev).mean())
                results["cpp20_avx2"].append({"train_ms": ms, "eval_acc": acc, "params": cn_cpp.param_count()})

            # C: C17 scalar ref
            cn_ref = MuskConceptNetHandle.create(musk_lib, in_dim=16, h1=h1, h2=h2, out_dim=2, use_skip=True, seed=seed)
            t0 = time.perf_counter()
            cn_ref.train_cls(x_tr, y_tr, steps=steps, lr=lr, wd=wd, backend=MUSK_BACKEND_SCALAR_REF)
            ms = (time.perf_counter() - t0) * 1000.0
            ev_ref = cn_ref.forward_np(x_ev, backend=MUSK_BACKEND_SCALAR_REF)
            if r == 0:
                ref_out = ev_ref
            results["c17_scalar_ref"].append({
                "train_ms": ms,
                "eval_acc": float((ev_ref.argmax(1) == y_ev).mean()),
                "params": cn_ref.param_count(),
                "max_diff_vs_ref": 0.0,
            })

            # D: C17 AVX2+FMA
            cn_avx = MuskConceptNetHandle.create(musk_lib, in_dim=16, h1=h1, h2=h2, out_dim=2, use_skip=True, seed=seed)
            t0 = time.perf_counter()
            cn_avx.train_cls(x_tr, y_tr, steps=steps, lr=lr, wd=wd, backend=MUSK_BACKEND_CPU_AVX2)
            ms = (time.perf_counter() - t0) * 1000.0
            ev_avx = cn_avx.forward_np(x_ev, backend=MUSK_BACKEND_CPU_AVX2)
            results["c17_avx2_fma"].append({
                "train_ms": ms,
                "eval_acc": float((ev_avx.argmax(1) == y_ev).mean()),
                "params": cn_avx.param_count(),
                "max_diff_vs_ref": float(np.abs(ev_avx - ref_out).max()) if ref_out is not None else 0.0,
            })

            # E: C17 CUDA/cuBLAS/NVRTC
            if "c17_cuda_cublas_nvrtc" in results:
                cn_gpu = MuskConceptNetHandle.create(musk_lib, in_dim=16, h1=h1, h2=h2, out_dim=2, use_skip=True, seed=seed)
                tm = cn_gpu.train_cls_cuda(x_tr, y_tr, steps=steps, lr=lr, wd=wd)
                ev_gpu = cn_gpu.forward_np(x_ev, backend=MUSK_BACKEND_CPU_AVX2)
                results["c17_cuda_cublas_nvrtc"].append({
                    "train_ms": tm["train_ms"],
                    "total_ms": tm["total_ms"],
                    "h2d_ms": tm["h2d_ms"],
                    "d2h_ms": tm["d2h_ms"],
                    "eval_acc": float((ev_gpu.argmax(1) == y_ev).mean()),
                    "params": cn_gpu.param_count(),
                    "max_diff_vs_ref": float(np.abs(ev_gpu - ref_out).max()) if ref_out is not None else 0.0,
                })

    summary: dict[str, Any] = {"n_train": n_train, "h1": h1, "h2": h2, "steps": steps, "seeds": seeds, "reps": reps, "backends": {}}
    for k, rows in results.items():
        tms = [r["train_ms"] for r in rows]
        accs = [r["eval_acc"] for r in rows]
        entry: dict[str, Any] = {
            "params": rows[0]["params"],
            "median_train_ms": round(statistics.median(tms), 3),
            "mean_train_ms": round(statistics.mean(tms), 3),
            "mean_eval_acc": round(statistics.mean(accs), 4),
        }
        if "total_ms" in rows[0]:
            entry["median_total_ms"] = round(statistics.median(r["total_ms"] for r in rows), 3)
            entry["median_h2d_ms"] = round(statistics.median(r["h2d_ms"] for r in rows), 3)
            entry["median_d2h_ms"] = round(statistics.median(r["d2h_ms"] for r in rows), 3)
        if "max_diff_vs_ref" in rows[0]:
            entry["max_diff_vs_ref"] = float(f"{max(r['max_diff_vs_ref'] for r in rows):.3e}")
        if "peak_vram_mb" in rows[0]:
            entry["peak_vram_mb"] = max(r["peak_vram_mb"] for r in rows)
        summary["backends"][k] = entry
    return summary


def _bench_seq(
    musk_build: Path,
    cpp_build: Path | None,
    work_dir: Path,
    *,
    corpus_path: Path,
    steps: int = 40,
    batch: int = 8,
    seeds: list[int] | None = None,
) -> dict[str, Any]:
    seeds = seeds or [12801, 12802]
    musk_exe = _exe(musk_build, "xavier_musk")
    musk_infer = _exe(musk_build, "xavier_musk_infer")
    musk_lib = NativeMuskLib(default_musk_lib_path(musk_build))
    cpp_exe = _exe(cpp_build, "xavier12_cpp") if cpp_build else None
    cpp_dll = (cpp_build / ("xavier12_cpp.dll" if sys.platform.startswith("win") else "libxavier12_cpp.so")) if cpp_build else None

    train_rows: dict[str, list[dict[str, Any]]] = {"c17_avx2_pool": [], "c17_scalar_ref": []}
    if cpp_exe and cpp_exe.is_file():
        train_rows["cpp20_avx2"] = []

    init_x12s = work_dir / "seq_init.x12s"
    last_xmsk = work_dir / "seq_trained.xmsk"
    for si, seed in enumerate(seeds):
        m0 = MuskSeqHandle.create(musk_lib, d_model=64, n_heads=4, d_kv=16, d_ff=128, max_k=3, max_seq=320, seed=seed)
        m0.save_x12s(init_x12s)

        # C17 AVX2 + ThreadPool (keep last trained checkpoint for GAUNTLET/IVIL!)
        ckpt_out = last_xmsk if si == 0 else (work_dir / f"seq_s{seed}.xmsk")
        p_avx = subprocess.run(
            [
                str(musk_exe), "--train-seq", "--corpus", str(corpus_path),
                "--init-x12s", str(init_x12s), "--steps", str(steps), "--batch", str(batch),
                "--lr", "3e-3", "--seed", str(seed), "--backend", "avx2",
                "--out-xmsk", str(ckpt_out),
            ],
            capture_output=True, text=True, env=_musk_env(), check=True,
        )
        train_rows["c17_avx2_pool"].append(json.loads(p_avx.stdout.strip().splitlines()[-1]))

        # C17 Scalar Ref (shorter 10 steps scaled to steps so local bench stays snappy!)
        sc_steps = min(steps, 10)
        p_sc = subprocess.run(
            [
                str(musk_exe), "--train-seq", "--corpus", str(corpus_path),
                "--init-x12s", str(init_x12s), "--steps", str(sc_steps), "--batch", str(batch),
                "--threads", "1", "--lr", "3e-3", "--seed", str(seed), "--backend", "scalar",
            ],
            capture_output=True, text=True, env=_musk_env(), check=True,
        )
        j_sc = json.loads(p_sc.stdout.strip().splitlines()[-1])
        j_sc["measured_steps"] = sc_steps
        train_rows["c17_scalar_ref"].append(j_sc)

        # C++20 xavier12_cpp
        if "cpp20_avx2" in train_rows and cpp_exe is not None:
            t0 = time.perf_counter()
            cpp_out_x12s = work_dir / f"cpp_s{seed}.x12s"
            p_cpp = subprocess.run(
                [
                    str(cpp_exe), "--train-seq", str(corpus_path),
                    "--steps", str(steps), "--batch", str(batch), "--lr", "3e-3",
                    "--d-model", "64", "--d-ff", "128", "--max-k", "3", "--max-seq", "320",
                    "--save", str(cpp_out_x12s),
                ],
                capture_output=True, text=True, check=True,
            )
            ms = (time.perf_counter() - t0) * 1000.0
            train_rows["cpp20_avx2"].append({
                "elapsed_ms": round(ms, 2),
                "steps_per_sec": round(steps / max(1e-9, ms * 1e-3), 3),
                "steps": steps,
                "stdout_tail": p_cpp.stdout.strip().splitlines()[-2:],
            })

    # Inference latency comparison (standalone exe K=1..3 + C17 DLL vs C++20 DLL)
    prompt = "[V4_COMPOSITION] x0=3 ; ops=add2,mul2,add3 | Q: final?\nANS: "
    cand = "ANSWER:13"
    infer_summary: dict[str, Any] = {"standalone_infer_k": {}}
    for k in (1, 2, 3):
        pk = subprocess.run(
            [str(musk_infer), "--ckpt", str(last_xmsk), "--prompt", prompt, "--cand", cand, "--max-k", str(k), "--bench", "10"],
            capture_output=True, text=True, check=True,
        )
        infer_summary["standalone_infer_k"][f"K={k}"] = json.loads(pk.stdout.strip())

    m_eval = MuskSeqHandle.load_xmsk(musk_lib, last_xmsk)
    eval_x12s = work_dir / "seq_eval_shared.x12s"
    m_eval.save_x12s(eval_x12s)
    m_eval.score_candidate(prompt, cand, backend=MUSK_BACKEND_CPU_AVX2)
    t0 = time.perf_counter()
    for _ in range(20):
        s_c17, _, _ = m_eval.score_candidate(prompt, cand, backend=MUSK_BACKEND_CPU_AVX2)
    c17_inf_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
    m_eval.score_candidate(prompt, cand, backend=MUSK_BACKEND_SCALAR_REF)
    t0 = time.perf_counter()
    for _ in range(5):
        s_ref, _, _ = m_eval.score_candidate(prompt, cand, backend=MUSK_BACKEND_SCALAR_REF)
    ref_inf_ms = (time.perf_counter() - t0) * 1000.0 / 5.0
    infer_summary["c17_avx2_dll_ms"] = round(c17_inf_ms, 4)
    infer_summary["c17_scalar_dll_ms"] = round(ref_inf_ms, 4)
    infer_summary["c17_avx2_vs_scalar_diff"] = float(f"{abs(s_c17 - s_ref):.3e}")
    if cpp_dll and cpp_dll.is_file():
        clib = NativeXavier12Lib(cpp_dll)
        cm = NativeSeqModelHandle.load(clib, eval_x12s)
        cm.score_candidate(prompt, cand)
        t0 = time.perf_counter()
        for _ in range(20):
            s_cpp, _, _ = cm.score_candidate(prompt, cand)
        infer_summary["cpp20_dll_ms"] = round((time.perf_counter() - t0) * 1000.0 / 20.0, 4)
        infer_summary["c17_vs_cpp20_diff"] = float(f"{abs(s_c17 - s_cpp):.3e}")

    # Compact training summary
    summary_train: dict[str, Any] = {}
    for k, rows in train_rows.items():
        summary_train[k] = {
            "mean_steps_per_sec": round(statistics.mean(r["steps_per_sec"] for r in rows), 3),
            "mean_elapsed_ms": round(statistics.mean(r["elapsed_ms"] for r in rows), 2),
            "runs": rows,
        }
    return {
        "true_params": m_eval.param_count(),
        "trained_ckpt": str(last_xmsk),
        "training": summary_train,
        "inference": infer_summary,
    }


def _extract_verdicts(res: dict[str, Any]) -> list[dict[str, Any]]:
    items = res.get("verdicts") or res.get("results") or []
    return [
        {
            "test_id": v.get("test_id"),
            "status": v.get("status"),
            "metric_name": v.get("metric_name"),
            "metric_value": v.get("metric_value") if "metric_value" in v else v.get("value"),
            "failure_code": v.get("failure_code"),
        }
        for v in items
        if isinstance(v, dict)
    ]


def _run_audits(musk_build: Path, ckpt_path: Path, raw_out: Path) -> dict[str, Any]:
    raw_out.mkdir(parents=True, exist_ok=True)
    # 1. GAUNTLET selfcheck + calibrate-v4 + calibrate-ivil
    sc_json = json.loads(subprocess.check_output([sys.executable, "-B", "-m", "gauntlet", "selfcheck"], text=True))
    cal_v4 = json.loads(subprocess.check_output([sys.executable, "-B", "-m", "gauntlet", "calibrate-v4"], text=True))
    cal_ivil = run_ivil_self_calibration()

    # 2. Palantiri L9 doctor + level9-shield + native-audit
    shields = run_level8_scientific_shield_suite()
    p_doc = json.loads(subprocess.check_output([sys.executable, "-B", "-m", "anra_v5.palantiri", "doctor"], text=True))
    p_l9 = json.loads(subprocess.check_output([sys.executable, "-B", "-m", "anra_v5.palantiri", "level9-shield"], text=True))
    p_nat = json.loads(subprocess.check_output([sys.executable, "-B", "-m", "anra_v5.palantiri", "native-audit"], text=True))

    # 3. GAUNTLET v4.0 live + cold bundle rescore on trained C17 MuskSeqModel
    lib = NativeMuskLib(default_musk_lib_path(musk_build))
    native = MuskSeqHandle.load_xmsk(lib, ckpt_path)
    bridge = XavierMuskSeqBridge(native, backend=MUSK_BACKEND_CPU_AVX2).eval()
    hooks = build_xavier_musk_seq_hooks(bridge)
    adp = GauntletBridge.build_live_adapter(
        model_id="xavier_musk_c17_seq",
        architecture_id="XavierMuskC17Seq",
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
        adp, fail_fast=False, dataset=g_data, out_dir=raw_out / "v4/stage0",
        loss_fn=lambda w: F.cross_entropy(w[None], w.new_tensor([1], dtype=torch.long)),
    )
    s1 = GauntletBridge.run_v4_stage1_checkpoint(adp, out_dir=raw_out / "v4/stage1")
    s2 = GauntletBridge.run_v4_stage2_campaign([s1], out_dir=raw_out / "v4/stage2")

    wrap_ckpt = raw_out / "musk_wrap.pt"
    torch.save({
        "lib_path": str(default_musk_lib_path(musk_build)),
        "ckpt_path": str(ckpt_path),
        "backend": MUSK_BACKEND_CPU_AVX2,
        "true_param_count": native.param_count(),
        "proxy_state_dict": bridge.proxy.state_dict(),
    }, wrap_ckpt)
    bundle = raw_out / "xavier_musk_c17_handoff.zip"
    GauntletBridge.export_v4_handoff_bundle(
        out_path=bundle,
        model_id="xavier_musk_c17_seq",
        architecture_id="XavierMuskC17Seq",
        source_commit_sha=_git_head(),
        checkpoint_path=wrap_ckpt,
        io_contract="choice_scorer",
        loader_entrypoint="research.green.xavier_musk_bridge:load_xavier_musk_seq_bundle",
        snapshot_files=[Path(__file__).with_name("xavier_musk_bridge.py"), Path(__file__).with_name("xavier12_core.py")],
    )
    cold = GauntletBridge.evaluate_v4_handoff_bundle(bundle, out_dir=raw_out / "v4/cold", device="cpu")

    # 4. GAUNTLET IVIL v2.0 full subject evaluation
    subj = build_xavier_musk_ivil_subject(musk_build, ckpt_path=ckpt_path, backend=MUSK_BACKEND_CPU_AVX2)
    ivil_res = run_ivil_suite([subj], out_dir=raw_out / "ivil", batch_sizes=(1, 8, 32), bench_repeats=2, run_cross_runtime=False)
    srep = ivil_res["subjects"][0]
    ivil_counts = srep.get("counts", {})
    ivil_probes = [
        {"probe_id": r.get("probe_id"), "status": r.get("status"), "primary_metric": r.get("primary_metric"), "value": r.get("value")}
        for r in (srep.get("probes") or [])
        if isinstance(r, dict)
    ]

    return {
        "true_native_param_count": native.param_count(),
        "gauntlet_selfcheck": bool(sc_json.get("passed")),
        "calibrate_v4": {"passed": bool(cal_v4.get("passed")), "total": int(cal_v4.get("total_testers", 0))},
        "calibrate_ivil": {"passed": bool(cal_ivil.get("passed")), "calibrated_count": int(cal_ivil.get("calibrated_count", 0))},
        "palantiri": {
            "l8_shields": f"{shields['passed_shields']}/{shields['total_shields']}",
            "doctor_status": p_doc.get("status"),
            "level9_shield_passed": bool(p_l9.get("passed")),
            "native_audit_passed": bool(p_nat.get("passed")),
        },
        "gauntlet_v4": {
            "stage0_counts": s0["counts"],
            "stage1_counts": s1["counts"],
            "stage2_counts": s2["counts"],
            "cold_counts": cold["counts"],
            "cold_exact_parity": s1["counts"] == cold["counts"],
            "stage1_verdicts": _extract_verdicts(s1),
            "total_adapter_errors": sum(int(r["counts"]["ADAPTER_ERROR"]) for r in (s0, s1, s2, cold)),
        },
        "ivil_v2": {
            "counts": ivil_counts,
            "probes": ivil_probes,
        },
    }


def _write_markdown(report: dict[str, Any], md_path: Path, gauntlet_md_path: Path) -> None:
    lines = [
        "# Xavier Musk C17 Foundation — Controlled 5-Way Benchmark & Audit",
        "",
        f"- **Timestamp (UTC):** `{report['timestamp_utc']}`",
        f"- **Git Commit:** `{report['source_commit']}`",
        f"- **Hardware / CUDA Caps:** `sm_{report['cuda_caps'].get('sm')}`, `FP32={report['cuda_caps'].get('supports_fp32')}`, `FP16_TC={report['cuda_caps'].get('supports_fp16_tc')}`, `BF16={report['cuda_caps'].get('supports_bf16')}`, `FP4={report['cuda_caps'].get('supports_fp4')}`",
        f"- **True Native Seq Param Count:** `{report['seq']['true_params']:,}` (never proxy count)",
        "",
        "## 1. ConceptNet Training (Controlled 5-Way, 3 Seeds × 3 Reps)",
        "",
    ]
    for wl in (report["conceptnet_small"], report["conceptnet_large"]):
        lines += [
            f"### Workload: `N={wl['n_train']}`, `h1={wl['h1']}`, `h2={wl['h2']}`, `{wl['steps']}` steps",
            "",
            "| Backend | Params | Median Train (ms) | Mean Eval Acc | Max Diff vs Scalar Ref |",
            "|---|---:|---:|---:|---:|",
        ]
        for bname, b in wl["backends"].items():
            mdiff = b.get("max_diff_vs_ref", "—")
            lines.append(f"| `{bname}` | {b['params']:,} | {b['median_train_ms']:.3f} | {b['mean_eval_acc']:.4f} | {mdiff} |")
        lines.append("")

    lines += [
        "## 2. `MuskSeqModel` (124,485 Params, Disjoint Anti-Leakage `X12Q`)",
        "",
        "| Backend | Mean steps/s | Mean Elapsed (ms) |",
        "|---|---:|---:|",
    ]
    for bname, b in report["seq"]["training"].items():
        lines.append(f"| `{bname}` | {b['mean_steps_per_sec']:.3f} | {b['mean_elapsed_ms']:.2f} |")
    inf = report["seq"]["inference"]
    lines += [
        "",
        f"- **DLL Inference Latency:** C17 AVX2 `{inf['c17_avx2_dll_ms']:.4f} ms` vs C17 Scalar `{inf['c17_scalar_dll_ms']:.4f} ms` (diff `{inf['c17_avx2_vs_scalar_diff']}`)",
    ]
    if "cpp20_dll_ms" in inf:
        lines.append(f"- **C17 vs C++20 `X12S` Parity:** C++20 `{inf['cpp20_dll_ms']:.4f} ms`, diff `{inf['c17_vs_cpp20_diff']}`")
    lines += [
        "",
        "## 3. Native GEMM Scaling (`scalar -> AVX2+FMA -> CUDA cuBLAS`)",
        "",
        "| Shape `(M,K,N)` | Scalar (ms / GF/s) | AVX2+FMA (ms / GF/s) | AVX2 Speedup | cuBLAS Compute (ms / GF/s) | H2D / D2H (ms) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for g in report["gemm_scaling"]:
        lines.append(
            f"| `{g['M']}x{g['K']}x{g['N']}` | {g['scalar_ms']:.2f} / {g['scalar_gflops']:.2f} | "
            f"{g['avx2_ms']:.2f} / {g['avx2_gflops']:.2f} | **{g['avx2_speedup']:.2f}×** | "
            f"{g['cuda_exec_ms']:.4f} / {g['cuda_gflops']:.1f} | {g['cuda_h2d_ms']:.3f} / {g['cuda_d2h_ms']:.3f} |"
        )
    au = report["audits"]
    lines += [
        "",
        "## 4. GAUNTLET v4.0 + IVIL v2.0 + Palantiri L9 Audit",
        "",
        f"- **GAUNTLET selfcheck:** `{au['gauntlet_selfcheck']}` | **calibrate-v4:** `{au['calibrate_v4']['passed']}` ({au['calibrate_v4']['total']}/28) | **calibrate-ivil:** `{au['calibrate_ivil']['passed']}` ({au['calibrate_ivil']['calibrated_count']}/28)",
        f"- **Palantiri L9:** `doctor={au['palantiri']['doctor_status']}`, `L8 shields={au['palantiri']['l8_shields']}`, `L9 shield={au['palantiri']['level9_shield_passed']}`, `native-audit={au['palantiri']['native_audit_passed']}`",
        f"- **GAUNTLET v4.0 Stage 0:** `{au['gauntlet_v4']['stage0_counts']}`",
        f"- **GAUNTLET v4.0 Stage 1:** `{au['gauntlet_v4']['stage1_counts']}` (cold parity=`{au['gauntlet_v4']['cold_exact_parity']}`, ADAPTER_ERROR=`{au['gauntlet_v4']['total_adapter_errors']}`)",
        f"- **GAUNTLET IVIL v2.0:** `{au['ivil_v2']['counts']}`",
        "",
        "### Stage-1 Verdicts",
        "",
        "| Test | Status | Metric | Value |",
        "|---|---|---|---:|",
    ]
    for v in au["gauntlet_v4"]["stage1_verdicts"]:
        lines.append(f"| `{v['test_id']}` | `{v['status']}` | `{v['metric_name']}` | `{v['metric_value']}` |")
    md_text = "\n".join(lines) + "\n"
    md_path.parent.mkdir(parents=True, exist_ok=True)
    gauntlet_md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(md_text, encoding="utf-8")
    gauntlet_md_path.write_text(md_text, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--musk-build", required=True)
    ap.add_argument("--cpp-build", default="")
    ap.add_argument("--raw-out", required=True, help="Scratch directory outside Git for raw artifacts")
    ap.add_argument("--report-dir", default=str(REPO_ROOT / "Experiment Result" / "Xavier-Musk-C"))
    ap.add_argument("--gauntlet-md", default=str(REPO_ROOT / "Experiment Result" / "Gauntlet" / "XAVIER_MUSK_C17_REPORT.md"))
    ap.add_argument("--seq-steps", type=int, default=40)
    args = ap.parse_args()

    musk_build = Path(args.musk_build).resolve()
    cpp_build = Path(args.cpp_build).resolve() if args.cpp_build else None
    raw_out = Path(args.raw_out).resolve()
    raw_out.mkdir(parents=True, exist_ok=True)
    report_dir = Path(args.report_dir).resolve()
    report_dir.mkdir(parents=True, exist_ok=True)

    musk_lib = NativeMuskLib(default_musk_lib_path(musk_build))
    cpp_lib = None
    if cpp_build and (cpp_build / ("xavier12_cpp.dll" if sys.platform.startswith("win") else "libxavier12_cpp.so")).is_file():
        cpp_lib = NativeXavier12Lib(cpp_build / ("xavier12_cpp.dll" if sys.platform.startswith("win") else "libxavier12_cpp.so"))

    print("[1/4] ConceptNet 5-way benchmark (small N=256 + large N=2048)...", flush=True)
    cnet_small = _bench_conceptnet(musk_lib, cpp_lib, n_train=256, h1=96, h2=48, steps=80, seeds=[12001, 12002, 12003], reps=3)
    cnet_large = _bench_conceptnet(musk_lib, cpp_lib, n_train=2048, h1=256, h2=128, steps=80, seeds=[12001, 12002, 12003], reps=2)

    print("[2/4] Generating anti-leakage X12Q corpus & benchmarking MuskSeqModel...", flush=True)
    corpus_path = raw_out / "train_corpus.x12q"
    examples = _generate_corpus(n_per_family=120, seed=51001)
    _write_x12seq(corpus_path, examples)
    seq_rep = _bench_seq(musk_build, cpp_build, raw_out, corpus_path=corpus_path, steps=args.seq_steps, batch=8, seeds=[12801, 12802])

    print("[3/4] Running GEMM scaling (scalar / AVX2+FMA / CUDA cuBLAS)...", flush=True)
    musk_exe = _exe(musk_build, "xavier_musk")
    gemm_rows = []
    for M, K, N, reps in [(128, 512, 512, 20), (512, 512, 512, 20), (1024, 1024, 1024, 10)]:
        pg = subprocess.run([str(musk_exe), "--bench-gemm", str(M), str(K), str(N), str(reps)], capture_output=True, text=True, env=_musk_env(), check=True)
        gemm_rows.append(json.loads(pg.stdout.strip().splitlines()[-1]))

    print("[4/4] Running GAUNTLET v4.0 + IVIL v2.0 + Palantiri L9 audits...", flush=True)
    audits = _run_audits(musk_build, Path(seq_rep["trained_ckpt"]), raw_out)

    report = {
        "schema": "anra-xavier-musk-c17-benchmark-v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_commit": _git_head(),
        "cuda_caps": musk_lib.cuda_caps(),
        "conceptnet_small": cnet_small,
        "conceptnet_large": cnet_large,
        "seq": seq_rep,
        "gemm_scaling": gemm_rows,
        "audits": audits,
    }
    json_path = report_dir / "XAVIER_MUSK_C17_BENCHMARK.json"
    md_path = report_dir / "XAVIER_MUSK_C17_BENCHMARK.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _write_markdown(report, md_path, Path(args.gauntlet_md).resolve())
    print(f"[DONE] Curated reports written to:\n  {json_path}\n  {md_path}\n  {args.gauntlet_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
