"""4-Way Head-to-Head Benchmark on the BIT-IDENTICAL `X12B` Dataset:
  1. Xavier Iron (Pure Rust, AVX2+FMA, zero external deps)
  2. Xavier 12 (Pure C++20, AVX2+FMA, zero external deps)
  3. Xavier 12 (Python / PyTorch CPU)
  4. Xavier 12 (Python / PyTorch RTX 4050 CUDA)
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time

import torch

from anra_v5.palantiri import run_level8_scientific_shield_suite

from .xavier12_cpp_compare import _write_x12bin, generate_shared_datasets, run_pytorch_backend


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "0" * 40


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rust-build-dir", required=True)
    ap.add_argument("--cpp-build-dir", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rust_exe = Path(args.rust_build_dir).resolve() / "xavier_iron.exe"
    if not rust_exe.is_file():
        raise FileNotFoundError(f"Missing Rust binary: {rust_exe}")

    print("[1/5] Generating shared bit-identical X12B dataset...", flush=True)
    py_data, bin_tensors = generate_shared_datasets()
    x12bin = out_dir / "shared_q1_q6.x12bin"
    _write_x12bin(x12bin, bin_tensors)
    print(f"  wrote {x12bin.name} ({x12bin.stat().st_size} B)", flush=True)

    print("[2/5] Running Xavier Iron (Pure Rust, AVX2+FMA)...", flush=True)
    rust_json = out_dir / "rust_bench.json"
    subprocess.run([str(rust_exe), "--benchmark", str(x12bin), str(rust_json)], check=True)
    rust_res = json.loads(rust_json.read_text(encoding="utf-8"))

    cpp_res = None
    if args.cpp_build_dir:
        cpp_exe = Path(args.cpp_build_dir).resolve() / "xavier12_cpp.exe"
        if cpp_exe.is_file():
            print("[3/5] Running Xavier 12 (Pure C++20, AVX2+FMA)...", flush=True)
            cpp_json = out_dir / "cpp_bench.json"
            subprocess.run([str(cpp_exe), "--bench", str(x12bin), "--out", str(cpp_json)], check=True)
            cpp_res = json.loads(cpp_json.read_text(encoding="utf-8"))

    print("[4/5] Running PyTorch CPU & CUDA baselines...", flush=True)
    cpu_res = run_pytorch_backend(py_data, "cpu")
    cuda_res = run_pytorch_backend(py_data, "cuda:0") if torch.cuda.is_available() else None

    shields = run_level8_scientific_shield_suite()

    summary = {
        "schema": "anra-xavier-iron-4way-benchmark-v1",
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_commit": _git_head(),
        "dataset_x12bin_bytes": x12bin.stat().st_size,
        "palantiri_shields": {
            "passed": shields["passed"],
            "passed_shields": shields["passed_shields"],
            "total_shields": shields["total_shields"],
        },
        "backends": {
            "rust_xavier_iron": rust_res,
            "cpp20_xavier12": cpp_res,
            "pytorch_cpu": cpu_res,
            "pytorch_cuda": cuda_res,
        },
        "speedups_vs_rust": {
            "vs_cpp20_total": round(cpp_res["total_wall_ms"] / rust_res["total_wall_ms"], 3) if cpp_res else None,
            "vs_pytorch_cpu_total": round(cpu_res["total_wall_ms"] / rust_res["total_wall_ms"], 3),
            "vs_pytorch_cuda_total": round(cuda_res["total_wall_ms"] / rust_res["total_wall_ms"], 3) if cuda_res else None,
            "tp_vs_cpp20": round(rust_res["q6_throughput_and_roundtrip"]["samples_per_sec"] / cpp_res["q6_throughput_and_roundtrip"]["samples_per_sec"], 3) if cpp_res else None,
            "tp_vs_pytorch_cpu": round(rust_res["q6_throughput_and_roundtrip"]["samples_per_sec"] / cpu_res["q6_throughput_and_roundtrip"]["samples_per_sec"], 3),
            "tp_vs_pytorch_cuda": round(rust_res["q6_throughput_and_roundtrip"]["samples_per_sec"] / cuda_res["q6_throughput_and_roundtrip"]["samples_per_sec"], 3) if cuda_res else None,
        },
    }
    out_file = out_dir / "xavier_iron_4way_benchmark.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[5/5] Saved {out_file}", flush=True)
    print(json.dumps(summary["speedups_vs_rust"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
