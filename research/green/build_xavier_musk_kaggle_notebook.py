"""Build `< 1 MB` Kaggle 2xT4 notebook for Xavier Musk C17 + dynamic CUDA/cuBLAS/NVRTC."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "notebooks" / "XAVIER_MUSK_C17_CUDA_KAGGLE_T4X2.ipynb"
DEFAULT_DOWNLOADS = Path(r"C:\Users\ankit\Downloads\XAVIER_MUSK_C17_CUDA_KAGGLE_T4X2.ipynb")
REPO_URL = "https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI.git"
BRANCH = "anra-hexcore"


def _cell(cell_type: str, lines: list[str], cid: str) -> dict:
    src = [ln if ln.endswith("\n") else ln + "\n" for ln in lines]
    if src:
        src[-1] = src[-1].rstrip("\n")
    d = {"cell_type": cell_type, "id": cid, "metadata": {}, "source": src}
    if cell_type == "code":
        d["execution_count"] = None
        d["outputs"] = []
    return d


def build_notebook(pin_sha: str) -> dict:
    pin = pin_sha.strip()
    cells = [
        _cell(
            "markdown",
            [
                "# Xavier Musk C17 Foundation — Kaggle 2×T4 (`sm_75`) Benchmark & GAUNTLET v4.0 + IVIL v2.0 + Palantiri L9",
                "",
                f"- **Repository:** `{REPO_URL}` (branch `{BRANCH}`)",
                f"- **Pinned Commit SHA:** `{pin}`",
                "- **Kaggle Settings:** Accelerator = **`GPU T4 x2`**, Internet = **`ON`**",
                "- **Zero `nvcc` required:** `musk_cuda.c` dynamically loads `libcuda.so.1`, `libcudart.so.12`, `libcublas.so.12`, and `libnvrtc.so.12` at runtime.",
                "- **Honest T4 (`sm_75`) Capability Flags:** `FP32=True`, `FP16_TC=True`, `BF16=False`, `FP4=False`.",
                "",
                "## What This Notebook Runs",
                "1. Clones the pinned `anra-hexcore` revision & configures Linux loader paths (`LD_LIBRARY_PATH`, `PYTHONPATH`).",
                "2. Compiles **Xavier Musk pure C17** (`xavier_musk`, standalone `xavier_musk_infer`, `libxavier_musk.so`, UBSan build) AND baseline C++20 `xavier12_cpp`.",
                "3. Runs O3 `--selftest`, UBSan `--selftest`, and `unittest tests/test_xavier_musk.py` (parity, bit-exact cold-process `XMSK` resume, standalone infer, CUDA ConceptNet parity).",
                "4. Runs scaled **5-way benchmark** (`PyTorch CPU/CUDA`, `C++20 xavier12_cpp`, `C17 scalar`, `C17 AVX2+Pool`, `C17 CUDA/cuBLAS/NVRTC`) + scaled `N=4096` ConceptNet + `MuskSeqModel` (`steps=200`) + GEMM scaling up to `2048x2048x2048`.",
                "5. Runs official **GAUNTLET v4.0** (`Stage 0 -> Stage 1 -> cold bundle rescore`), **IVIL v2.0**, and **Palantiri Level 9** (`doctor`, `level9-shield`, `native-audit`).",
                "6. Packages curated Markdown + JSON results into `/kaggle/working/xavier_musk_kaggle_results.zip` (no large checkpoints/binaries).",
            ],
            "musk-hdr-0001",
        ),
        _cell(
            "code",
            [
                "import os, shutil, subprocess, sys, torch",
                "from pathlib import Path",
                "",
                f"REPO_URL = {REPO_URL!r}",
                f"BRANCH = {BRANCH!r}",
                f"PIN_SHA = {pin!r}",
                "WORKDIR = Path('/kaggle/working/anra_src') if Path('/kaggle/working').exists() else Path('/tmp/anra_src')",
                "MUSK_BUILD = Path('/tmp/xavier_musk_build')",
                "CPP_BUILD = Path('/tmp/xavier12_cpp_build')",
                "RAW_OUT = Path('/tmp/xavier_musk_raw')",
                "OUT_DIR = Path('/kaggle/working/xavier_musk_results') if Path('/kaggle/working').exists() else Path('/tmp/xavier_musk_results')",
                "for d in (MUSK_BUILD, CPP_BUILD, RAW_OUT, OUT_DIR):",
                "    d.mkdir(parents=True, exist_ok=True)",
                "",
                "print('Python:', sys.version.split()[0], '| PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())",
                "for i in range(torch.cuda.device_count()):",
                "    p = torch.cuda.get_device_properties(i)",
                "    print(f'  cuda:{i}: {p.name} sm_{p.major}{p.minor} ({p.total_memory/1024**3:.2f} GiB)')",
                "assert torch.cuda.is_available(), 'Select GPU T4 x2 accelerator on Kaggle!'",
                "",
                "# Expose PyTorch bundled CUDA/cuBLAS/NVRTC libraries to C17 dlopen()",
                "torch_lib = str(Path(torch.__file__).resolve().parent / 'lib')",
                "ld_parts = [torch_lib, '/usr/local/cuda/lib64', os.environ.get('LD_LIBRARY_PATH', '')]",
                "os.environ['LD_LIBRARY_PATH'] = ':'.join([p for p in ld_parts if p])",
                "print('LD_LIBRARY_PATH head:', torch_lib)",
            ],
            "musk-cfg-0002",
        ),
        _cell(
            "code",
            [
                "# Clone pinned repository revision & avoid site-packages/tests shadowing",
                "if not (WORKDIR / '.git').exists():",
                "    subprocess.check_call(['git', 'clone', '--depth', '20', '--branch', BRANCH, REPO_URL, str(WORKDIR)])",
                "subprocess.check_call(['git', '-C', str(WORKDIR), 'fetch', 'origin', BRANCH])",
                "if PIN_SHA and PIN_SHA != 'UNPINNED':",
                "    subprocess.check_call(['git', '-C', str(WORKDIR), 'checkout', PIN_SHA])",
                "head = subprocess.check_output(['git', '-C', str(WORKDIR), 'rev-parse', 'HEAD'], text=True).strip()",
                "print('CHECKED OUT HEAD:', head)",
                "os.chdir(WORKDIR)",
                "os.environ['PYTHONPATH'] = str(WORKDIR)",
                "os.environ['XAVIER_MUSK_BUILD_DIR'] = str(MUSK_BUILD)",
                "os.environ['XAVIER12_CPP_BUILD_DIR'] = str(CPP_BUILD)",
                "if str(WORKDIR) not in sys.path:",
                "    sys.path.insert(0, str(WORKDIR))",
            ],
            "musk-git-0003",
        ),
        _cell(
            "code",
            [
                "# Build Xavier Musk C17 (O3 + infer-only + libxavier_musk.so + UBSan) and baseline C++20 xavier12_cpp",
                "subprocess.check_call([sys.executable, 'research/green/xavier_musk_c/build.py', '--out', str(MUSK_BUILD), '--with-ubsan'])",
                "cpp_src = WORKDIR / 'research/green/xavier12_cpp'",
                "cc_cpp = 'g++' if shutil.which('g++') else 'clang++'",
                "subprocess.check_call([cc_cpp, '-std=c++20', '-O3', '-march=native', '-pthread', str(cpp_src / 'main.cpp'), '-o', str(CPP_BUILD / 'xavier12_cpp')])",
                "subprocess.check_call([cc_cpp, '-std=c++20', '-O3', '-march=native', '-shared', '-fPIC', '-pthread', str(cpp_src / 'capi.cpp'), '-o', str(CPP_BUILD / 'libxavier12_cpp.so')])",
                "print('Built C17 & C++20 targets cleanly!')",
            ],
            "musk-bld-0004",
        ),
        _cell(
            "code",
            [
                "# Run O3 selftest, UBSan selftest, and full unittest parity suite",
                "print('=== O3 SELFTEST ===')",
                "p1 = subprocess.run([str(MUSK_BUILD / 'xavier_musk'), '--selftest'], capture_output=True, text=True, check=True)",
                "print(p1.stdout.strip())",
                "print('=== UBSAN SELFTEST ===')",
                "p2 = subprocess.run([str(MUSK_BUILD / 'xavier_musk_ubsan'), '--selftest'], capture_output=True, text=True, check=True)",
                "print(p2.stdout.strip())",
                "print('=== UNIT TESTS (parity, bit-exact resume, standalone infer, CUDA) ===')",
                "import importlib.util, unittest",
                "spec = importlib.util.spec_from_file_location('test_xavier_musk', str(WORKDIR / 'tests/test_xavier_musk.py'))",
                "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)",
                "res = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(mod))",
                "assert res.wasSuccessful(), 'Xavier Musk unit tests failed!'",
            ],
            "musk-tst-0005",
        ),
        _cell(
            "code",
            [
                "# Run controlled 5-way benchmark + GAUNTLET v4.0 + IVIL v2.0 + Palantiri L9 + scaled GEMM & CUDA ConceptNet",
                "import json",
                "subprocess.check_call([",
                "    sys.executable, '-B', '-m', 'research.green.xavier_musk_benchmark',",
                "    '--musk-build', str(MUSK_BUILD),",
                "    '--cpp-build', str(CPP_BUILD),",
                "    '--raw-out', str(RAW_OUT),",
                "    '--report-dir', str(OUT_DIR),",
                "    '--gauntlet-md', str(OUT_DIR / 'XAVIER_MUSK_C17_REPORT.md'),",
                "    '--seq-steps', '200',",
                "])",
                "print('=== SCALED T4 GEMM 2048x2048x2048 ===')",
                "g2k = subprocess.run([str(MUSK_BUILD / 'xavier_musk'), '--bench-gemm', '2048', '2048', '2048', '10'], capture_output=True, text=True, check=True)",
                "print(g2k.stdout.strip())",
                "(OUT_DIR / 'gemm_2048_t4.json').write_text(g2k.stdout, encoding='utf-8')",
                "print('=== SCALED T4 CUDA CONCEPTNET N=4096 ===')",
                "c4k = subprocess.run([str(MUSK_BUILD / 'xavier_musk'), '--bench-cuda-cnet', '4096', '200'], capture_output=True, text=True, check=True)",
                "print(c4k.stdout.strip())",
                "(OUT_DIR / 'cuda_cnet_4096_t4.json').write_text(c4k.stdout, encoding='utf-8')",
            ],
            "musk-run-0006",
        ),
        _cell(
            "code",
            [
                "# Package curated results (Markdown + compact JSON only; zero binaries/checkpoints)",
                "import zipfile",
                "zip_path = Path('/kaggle/working/xavier_musk_kaggle_results.zip') if Path('/kaggle/working').exists() else Path('/tmp/xavier_musk_kaggle_results.zip')",
                "with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:",
                "    for p in sorted(OUT_DIR.rglob('*')):",
                "        if p.is_file() and p.suffix in ('.md', '.json'):",
                "            zf.write(p, p.relative_to(OUT_DIR))",
                "print(f'Packaged {zip_path} ({zip_path.stat().st_size:,} bytes)')",
                "print((OUT_DIR / 'XAVIER_MUSK_C17_BENCHMARK.md').read_text(encoding='utf-8')[:4000])",
            ],
            "musk-zip-0007",
        ),
    ]
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.13"},
        },
        "cells": cells,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pin", default="UNPINNED", help="Commit SHA to pin")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--copy-downloads", action="store_true")
    args = ap.parse_args()

    nb = build_notebook(args.pin)
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(nb, indent=1) + "\n"
    out.write_text(text, encoding="utf-8")
    sz = out.stat().st_size
    assert sz < 1_000_000, f"Notebook exceeds 1 MB: {sz} bytes"
    if args.copy_downloads:
        DEFAULT_DOWNLOADS.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out, DEFAULT_DOWNLOADS)
    print(f"WROTE {out} ({sz:,} bytes, pin={args.pin})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
