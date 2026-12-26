"""Build & validate the `< 1 MB` Kaggle 2xT4 notebook for the 5-Model 20M AGI & IVIL+ L9 campaign."""

from __future__ import annotations

import argparse
import json
import shutil
import uuid
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "notebooks" / "XAVIER_5MODEL_20M_IVIL_L9_KAGGLE_T4X2.ipynb"
DEFAULT_DOWNLOADS = Path(r"C:\Users\ankit\Downloads\XAVIER_5MODEL_20M_IVIL_L9_KAGGLE_T4X2.ipynb")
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
                "# AN-RA 5-Model (+ Control) 20M AGI Benchmark — GAUNTLET IVIL v2.0 + IVIL+ Deep + Palantiri Level 9",
                "",
                f"- **Repository:** `{REPO_URL}` (branch `{BRANCH}`)",
                f"- **Pinned Commit SHA:** `{pin}`",
                "- **Kaggle Settings:** Accelerator = **`GPU T4 x2`**, Internet = **`ON`**, Persistence = optional",
                "",
                "## Models Tested at Matched ~20M True Parameters (Verified by `audit_true_parameter_count`)",
                "1. **`xavier_iron_20m`** — Exact PyTorch CUDA mirror of pure Rust `XavierIronSeq` (`20,204,171` params, `.xirs` export + native Rust parity)",
                "2. **`xavier_cpp_20m`** — Exact PyTorch CUDA mirror of pure C++20 `Xavier12SeqModel` (`20,204,165` params, `.x12s` export + native C++20 parity)",
                "3. **`xavier10_20m`** — Scaled Xavier 10 (`20,199,114` params, centroid-routed `ConceptNet` 6-expert consolidation)",
                "4. **`xavier12_20m`** — Scaled Xavier 12 (`20,185,860` params, `OrthogonalSubspaceLinear` `NullspaceGNP`/SFPE + `FastDeltaKVBank`)",
                "5. **`briareus_v4_20m`** — Elendril V10 `Briareus V4` `S20` (`20,168,654` params, unmodified V10 core + byte-LM bridge)",
                "6. **`transformer_control_20m`** — Elendril V10 `MatchedTransformerBaseline` `S20` (`20,528,013` params) control",
                "",
                "Runs all 7 mandatory Level-9 / GAUNTLET preflight gates + IVIL+ 8/8 calibration, compiles native C++20 & Rust outside Git,",
                "trains all 6 ~20M models across dual T4 GPUs (Stage A multi-family -> continual Stage B shift), runs full IVIL v2.0 (28 probes)",
                "+ IVIL+ Deep (8 probes), compiles evidence-gated Level-9 hybrid proposals, and exports summary-first ZIP archives.",
            ],
            "hdr-0001",
        ),
        _cell(
            "code",
            [
                "import os, shutil, subprocess, sys, torch",
                "from pathlib import Path",
                "",
                "REPO_URL = " + repr(REPO_URL),
                "BRANCH = " + repr(BRANCH),
                "PIN_SHA = " + repr(pin),
                "WORKDIR = Path('/kaggle/working/anra_src') if Path('/kaggle/working').exists() else Path('/tmp/anra_src')",
                "BUILD_DIR = Path('/tmp/ivil_builds')",
                "OUT_DIR = Path('/kaggle/working/ivil_5model_20m_out') if Path('/kaggle/working').exists() else Path('/tmp/ivil_5model_20m_out')",
                "STEPS_A = 1200   # Base multi-family AGI reasoning steps per 20M model",
                "STEPS_B = 600    # Continual Stage-B shift steps per 20M model",
                "BATCH_SIZE = 8",
                "SEQ_LEN = 96",
                "",
                "print('Python:', sys.version.split()[0], '| PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())",
                "for i in range(torch.cuda.device_count()):",
                "    p = torch.cuda.get_device_properties(i)",
                "    print(f'  cuda:{i}: {p.name} ({p.total_memory / 1024**3:.2f} GiB VRAM)')",
                "du = shutil.disk_usage('/kaggle/working' if Path('/kaggle/working').exists() else '/')",
                "print(f'Free disk: {du.free / 1024**3:.2f} GiB')",
                "assert torch.cuda.is_available(), 'Select GPU T4 x2 accelerator on Kaggle!'",
                "BUILD_DIR.mkdir(parents=True, exist_ok=True)",
                "OUT_DIR.mkdir(parents=True, exist_ok=True)",
            ],
            "cfg-0002",
        ),
        _cell(
            "code",
            [
                "# Clone pinned repository revision",
                "if not (WORKDIR / '.git').exists():",
                "    subprocess.check_call(['git', 'clone', '--depth', '20', '--branch', BRANCH, REPO_URL, str(WORKDIR)])",
                "subprocess.check_call(['git', '-C', str(WORKDIR), 'fetch', 'origin', BRANCH])",
                "if PIN_SHA and PIN_SHA != 'UNPINNED':",
                "    subprocess.check_call(['git', '-C', str(WORKDIR), 'checkout', PIN_SHA])",
                "head = subprocess.check_output(['git', '-C', str(WORKDIR), 'rev-parse', 'HEAD'], text=True).strip()",
                "print('CHECKED OUT HEAD:', head)",
                "if PIN_SHA and PIN_SHA != 'UNPINNED':",
                "    assert head.startswith(PIN_SHA), f'HEAD mismatch: {head} != {PIN_SHA}'",
                "os.chdir(WORKDIR)",
                "sys.path.insert(0, str(WORKDIR))",
            ],
            "clone-0003",
        ),
        _cell(
            "code",
            [
                "# Optional native builds (C++20 Xavier C+ and Rust Xavier Iron) outside Git",
                "CPP_BUILD = BUILD_DIR / 'cpp'",
                "RUST_BUILD = BUILD_DIR / 'iron'",
                "if shutil.which('g++') or shutil.which('clang++'):",
                "    try:",
                "        subprocess.check_call([sys.executable, '-B', 'research/green/xavier12_cpp/build.py', '--out', str(CPP_BUILD)])",
                "        print('C++20 BUILD OK:', CPP_BUILD)",
                "    except Exception as exc:",
                "        print('WARN: C++20 build skipped:', exc)",
                "if shutil.which('rustc') is None:",
                "    print('Installing Rust toolchain quietly via rustup for native Xavier Iron parity...')",
                "    try:",
                "        subprocess.check_call('curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal', shell=True)",
                "        os.environ['PATH'] = str(Path.home() / '.cargo' / 'bin') + os.pathsep + os.environ.get('PATH', '')",
                "    except Exception as exc:",
                "        print('WARN: rustup install skipped:', exc)",
                "if shutil.which('rustc'):",
                "    try:",
                "        subprocess.check_call([sys.executable, '-B', 'research/green/xavier_iron_rs/build.py', '--out', str(RUST_BUILD)])",
                "        print('RUST BUILD OK:', RUST_BUILD)",
                "    except Exception as exc:",
                "        print('WARN: Rust build skipped:', exc)",
            ],
            "build-0004",
        ),
        _cell(
            "code",
            [
                "# Mandatory Level-9 & GAUNTLET Preflight Gates (NEVER skip)",
                "GATES = [",
                "    [sys.executable, '-B', '-m', 'anra_v5.palantiri', 'doctor'],",
                "    [sys.executable, '-B', '-m', 'anra_v5.palantiri', 'shield'],",
                "    [sys.executable, '-B', '-m', 'anra_v5.palantiri', 'scientific-shield'],",
                "    [sys.executable, '-B', '-m', 'anra_v5.palantiri', 'level9-shield'],",
                "    [sys.executable, '-B', '-m', 'anra_v5.palantiri', 'native-audit'],",
                "    [sys.executable, '-B', '-m', 'gauntlet', 'selfcheck'],",
                "    [sys.executable, '-B', '-m', 'gauntlet', 'calibrate-v4'],",
                "    [sys.executable, '-B', '-m', 'gauntlet', 'calibrate-ivil'],",
                "    [sys.executable, '-B', '-m', 'unittest', 'tests.test_ivil_5model_20m', '-v'],",
                "]",
                "for cmd in GATES:",
                "    print('GATE:', ' '.join(cmd), flush=True)",
                "    subprocess.check_call(cmd)",
                "print('ALL 9 PREFLIGHT GATES PASSED!')",
            ],
            "gates-0005",
        ),
        _cell(
            "code",
            [
                "# Fast 20M param/VRAM/native parity qualification + local IVIL discovery",
                "cmd = [sys.executable, '-u', '-m', 'research.green.ivil_5model_20m', '--mode', 'local_discover', '--out-dir', str(OUT_DIR / 'discover')]",
                "if (CPP_BUILD / 'libxavier12_cpp.so').is_file():",
                "    cmd += ['--cpp-build', str(CPP_BUILD)]",
                "if (RUST_BUILD / 'libxavier_iron.so').is_file():",
                "    cmd += ['--rust-build', str(RUST_BUILD)]",
                "subprocess.check_call(cmd)",
                "print('--- LOCAL DISCOVERY SUMMARY ---')",
                "print((OUT_DIR / 'discover' / 'LOCAL_SUMMARY.json').read_text(encoding='utf-8'))",
            ],
            "disc-0006",
        ),
        _cell(
            "code",
            [
                "# FULL DUAL-T4 20M CAMPAIGN: trains all 6 ~20M models (Waves 1..3), runs IVIL v2.0 + IVIL+ Deep, exports ZIP",
                "cmd = [",
                "    sys.executable, '-u', '-m', 'research.green.ivil_5model_20m',",
                "    '--mode', 'kaggle_20m',",
                "    '--out-dir', str(OUT_DIR),",
                "    '--steps-a', str(STEPS_A),",
                "    '--steps-b', str(STEPS_B),",
                "    '--batch-size', str(BATCH_SIZE),",
                "    '--seq-len', str(SEQ_LEN),",
                "]",
                "if (CPP_BUILD / 'libxavier12_cpp.so').is_file():",
                "    cmd += ['--cpp-build', str(CPP_BUILD)]",
                "if (RUST_BUILD / 'libxavier_iron.so').is_file():",
                "    cmd += ['--rust-build', str(RUST_BUILD)]",
                "print('LAUNCHING:', ' '.join(cmd), flush=True)",
                "subprocess.check_call(cmd)",
            ],
            "run-0007",
        ),
        _cell(
            "code",
            [
                "# Display final 20M leaderboard & verify exported archives",
                "import hashlib",
                "lb = OUT_DIR / 'CAMPAIGN_20M_LEADERBOARD.md'",
                "if lb.is_file():",
                "    print(lb.read_text(encoding='utf-8'))",
                "for zp in sorted(OUT_DIR.glob('*.zip')):",
                "    h = hashlib.sha256(zp.read_bytes()).hexdigest()[:16]",
                "    print(f'ARCHIVE: {zp.name} | {zp.stat().st_size / 1024**2:.2f} MiB | sha256={h}...')",
                "# Also create a guaranteed compact summary ZIP (< 20 MB) for direct download",
                "import zipfile",
                "sum_zip = OUT_DIR.parent / 'XAVIER_5MODEL_20M_IVIL_L9_COMPACT_SUMMARY.zip'",
                "with zipfile.ZipFile(sum_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:",
                "    for p in OUT_DIR.rglob('*'):",
                "        if p.is_file() and p.suffix in ('.md', '.json', '.csv'):",
                "            zf.write(p, p.relative_to(OUT_DIR))",
                "print(f'COMPACT SUMMARY ZIP: {sum_zip} ({sum_zip.stat().st_size / 1024:.1f} KiB)')",
            ],
            "out-0008",
        ),
    ]
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "anra_campaign": {"name": "XAVIER_5MODEL_20M_IVIL_L9", "branch": BRANCH, "pin_sha": pin},
        },
        "cells": cells,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pin-sha", default="UNPINNED")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--copy-downloads", action="store_true")
    args = ap.parse_args()

    nb = build_notebook(args.pin_sha)
    raw = json.dumps(nb, indent=2) + "\n"
    size_bytes = len(raw.encode("utf-8"))
    if size_bytes >= 1_000_000:
        raise RuntimeError(f"Notebook exceeds 1 MB limit: {size_bytes} bytes")
    # Ensure every cell has a unique id
    ids = [c["id"] for c in nb["cells"]]
    assert len(ids) == len(set(ids)) and all(isinstance(i, str) and i for i in ids)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(raw, encoding="utf-8")
    if args.copy_downloads and DEFAULT_DOWNLOADS.parent.exists():
        shutil.copy2(args.out, DEFAULT_DOWNLOADS)
    print(f"WROTE {args.out} ({size_bytes:,} bytes, {len(nb['cells'])} cells, pin={args.pin_sha})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
