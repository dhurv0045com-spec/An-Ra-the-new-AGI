"""Build the compact (<900 KB) pinned Kaggle 2xT4 notebook for Xavier 16.

Usage:
  py -3.14 -B research/green/build_xavier16_kaggle_notebook.py --pin-sha <SHA> [--copy-downloads]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "notebooks" / "XAVIER16_20M_L10_IVIL3_KAGGLE_T4X2.ipynb"
DOWNLOADS_DIR = Path(r"C:\Users\ankit\Downloads")


def _cell(cell_type: str, cid: str, source: str) -> dict:
    lines = [line + "\n" for line in source.splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    c: dict = {"cell_type": cell_type, "id": cid, "metadata": {}, "source": lines}
    if cell_type == "code":
        c["execution_count"] = None
        c["outputs"] = []
    return c


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "0" * 40


def build_notebook(pin_sha: str) -> dict:
    md_intro = f"""# Xavier 16 — Integrated Neural Generalization & Continual Intelligence (Kaggle 2×T4 `sm_75`)

- **Pinned commit (`anra-hexcore`):** `{pin_sha}`
- **Runtime target:** `150 min` (`--optional-cutoff 160`, `--hard-limit 175`, **never >5 hr**)
- **Model scale:** `~22M` genuinely active neural parameters (`A01_X16_Full` vs `A02_X15_Orig`, `A03_X14_Orig`, `A04_X16_NoIso`, `A05_X16_NoProtection`, `A06_X16_FixedDepth`, `A07_X16_NoMemory`, `A08_DenseControl`)
- **Integrations:** `BALAH DIA-01 F1` causal Log-Sinkhorn Symbol Bridge, `DIA-01 F4` direct expected-utility-regret metacognition, `DIA-10` adaptive grouping, `DIA-11` rare-expert routing floor, `DIA-12` zero-oracle EIG active querying, `DIA-13` paid negative-evidence elimination, `Xavier 14` GNP `float64` protection + `delta_read`, `Xavier 15` windowed RoPE SDPA + PonderNet `prefix_mix` + tombstone Delta-KV, latent world-model head.
- **Hardware honesty:** Tesla T4 (`sm_75`) runs FP32/FP16 (`BF16=False`, `FP4=False`).
- **Outputs:** 26 report/evidence files + 3 CRC-verified ZIP archives under `/kaggle/working/`:
  1. `XAVIER16_SUMMARY.zip`
  2. `XAVIER16_FULL_RESULTS.zip`
  3. `XAVIER16_CHECKPOINTS.zip`
"""

    c1_hw = """import os, platform, shutil, subprocess, sys, torch
print(f"Python {sys.version.split()[0]} | PyTorch {torch.__version__} | CUDA {torch.cuda.is_available()} | GPUs {torch.cuda.device_count()}")
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    cc = torch.cuda.get_device_capability(i)
    print(f"  cuda:{i}: {props.name} ({props.total_memory / (1024**3):.2f} GiB, sm_{cc[0]}{cc[1]}) — BF16={cc[0]>=8}, FP4=False")
du = shutil.disk_usage("/kaggle/working" if os.path.isdir("/kaggle/working") else ".")
print(f"Free disk: {du.free / (1024**3):.2f} GiB")
assert torch.cuda.is_available() and torch.cuda.device_count() >= 1, "Enable GPU T4 x2 accelerator in Kaggle Settings!"
"""

    c2_clone = f"""import os, subprocess
from pathlib import Path

REPO_URL = "https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI.git"
PIN_SHA = "{pin_sha}"
SRC = Path("/kaggle/working/anra_src")

if not SRC.exists():
    subprocess.check_call(["git", "clone", "--filter=blob:none", "--no-checkout", REPO_URL, str(SRC)])
subprocess.check_call(["git", "-C", str(SRC), "fetch", "origin", "anra-hexcore"])
subprocess.check_call(["git", "-C", str(SRC), "checkout", "--force", PIN_SHA])
head = subprocess.check_output(["git", "-C", str(SRC), "rev-parse", "HEAD"], text=True).strip()
print("CHECKED OUT HEAD:", head)
assert head == PIN_SHA, f"SHA mismatch: {{head}} != {{PIN_SHA}}"
os.chdir(SRC)
"""

    c3_native = """import os, subprocess
from pathlib import Path

SRC = Path("/kaggle/working/anra_src")
os.environ["TMPDIR"] = "/tmp"

# 1. Pure C17 Xavier 15
x15_dir = SRC / "research" / "green" / "xavier15_c"
x15_out = Path("/tmp/xavier15_build")
x15_out.mkdir(parents=True, exist_ok=True)
if (x15_dir / "build.py").is_file():
    subprocess.check_call(["python3", "-B", str(x15_dir / "build.py"), "--out-dir", str(x15_out)])
    print("BUILT Xavier 15 C17 in", x15_out)

# 2. Pure C17 Xavier Musk
musk_dir = SRC / "research" / "green" / "xavier_musk_c"
musk_out = Path("/tmp/xavier_musk_build")
musk_out.mkdir(parents=True, exist_ok=True)
if (musk_dir / "build.py").is_file():
    subprocess.check_call(["python3", "-B", str(musk_dir / "build.py"), "--out-dir", str(musk_out)])
    print("BUILT Xavier Musk C17 in", musk_out)

# 3. C++20 Xavier 12 (best-effort)
cpp_dir = SRC / "research" / "green" / "xavier12_cpp"
if (cpp_dir / "build.py").is_file():
    r = subprocess.run(["python3", "-B", str(cpp_dir / "build.py")], cwd=str(SRC), capture_output=True, text=True)
    print("C++20 Xavier 12 build rc=", r.returncode)
"""

    c4_gates = """import importlib.util, subprocess, sys, time, unittest
from pathlib import Path

SRC = Path("/kaggle/working/anra_src")
env = dict(__import__("os").environ)
env["PYTHONPATH"] = str(SRC)

gates = [
    ("GAUNTLET selfcheck",      [sys.executable, "-B", "-m", "gauntlet", "selfcheck"]),
    ("GAUNTLET calibrate-v4",   [sys.executable, "-B", "-m", "gauntlet", "calibrate-v4"]),
    ("GAUNTLET calibrate-ivil", [sys.executable, "-B", "-m", "gauntlet", "calibrate-ivil"]),
    ("Palantiri L10 doctor",    [sys.executable, "-B", "-m", "anra_v5.palantiri", "doctor"]),
    ("Palantiri L10 shield",    [sys.executable, "-B", "-m", "anra_v5.palantiri", "level10-shield"]),
]
for label, cmd in gates:
    t0 = time.perf_counter()
    r = subprocess.run(cmd, cwd=str(SRC), env=env, capture_output=True, text=True)
    print(f"{label:26s} | {'PASS' if r.returncode == 0 else 'FAIL'} | {time.perf_counter() - t0:5.1f}s")
    if r.returncode != 0:
        print(r.stdout[-1500:])
        print(r.stderr[-1500:])
        raise RuntimeError(f"Mandatory preflight gate FAILED: {label}")

# Run Xavier 16 unit + causality + DIA + IVIL v3 tests via importlib
sys.path.insert(0, str(SRC))
spec = importlib.util.spec_from_file_location("test_xavier16", str(SRC / "tests" / "test_xavier16.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
suite = unittest.defaultTestLoader.loadTestsFromModule(mod)
res = unittest.TextTestRunner(verbosity=2).run(suite)
assert res.wasSuccessful(), "tests/test_xavier16.py FAILED!"
print("ALL PREFLIGHT GATES & XAVIER 16 TESTS PASSED!")
"""

    c5_campaign = """import os, subprocess, sys, time
from pathlib import Path

SRC = Path("/kaggle/working/anra_src")
WORK = Path("/kaggle/working")
RAW = WORK / "xavier16_raw"
OUT = WORK / "xavier16_results"
EXPORT = WORK

env = dict(os.environ)
env["PYTHONPATH"] = str(SRC)
env["PYTHONUNBUFFERED"] = "1"

cmd = [
    sys.executable, "-B", "-m", "research.green.xavier16.campaign",
    "--mode", "full",
    "--target-minutes", "150",
    "--optional-cutoff", "160",
    "--hard-limit", "175",
    "--seeds", "16101,16102",
    "--eff-batch", "32",
    "--microbatch", "16",
    "--lr", "2e-4",
    "--x15-build", "/tmp/xavier15_build",
    "--raw-out", str(RAW),
    "--out-dir", str(OUT),
    "--export-dir", str(EXPORT),
]
t0 = time.perf_counter()
proc = subprocess.Popen(cmd, cwd=str(SRC), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
print(f"\\nCAMPAIGN EXIT CODE: {rc} | TOTAL WALL: {(time.perf_counter() - t0)/60.0:.2f} min")
assert rc == 0, f"Xavier 16 campaign exited {rc}"
"""

    c6_verify = """import hashlib, json, zipfile
from pathlib import Path

WORK = Path("/kaggle/working")
OUT = WORK / "xavier16_results"
zips = ("XAVIER16_SUMMARY.zip", "XAVIER16_FULL_RESULTS.zip", "XAVIER16_CHECKPOINTS.zip")
for zn in zips:
    zp = WORK / zn
    assert zp.is_file(), f"Missing archive: {zp}"
    with zipfile.ZipFile(zp, "r") as zf:
        bad = zf.testzip()
        assert bad is None, f"CRC error in {zn}: {bad}"
        names = zf.namelist()
    sha = hashlib.sha256(zp.read_bytes()).hexdigest()
    print(f"VERIFIED {zn:28s} | {zp.stat().st_size / (1024**2):6.2f} MiB | members={len(names):2d} | sha256={sha[:16]}...")

rep = OUT / "XAVIER16_SCIENTIFIC_REPORT.md"
if rep.is_file():
    print("\\n" + rep.read_text(encoding="utf-8")[:4000])
"""

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "cells": [
            _cell("markdown", "x16_md_intro", md_intro),
            _cell("code", "x16_c1_hw", c1_hw),
            _cell("code", "x16_c2_clone", c2_clone),
            _cell("code", "x16_c3_native", c3_native),
            _cell("code", "x16_c4_gates", c4_gates),
            _cell("code", "x16_c5_campaign", c5_campaign),
            _cell("code", "x16_c6_verify", c6_verify),
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pin-sha", default="")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--copy-downloads", action="store_true")
    args = ap.parse_args()

    sha = args.pin_sha.strip() or _git_head()
    nb = build_notebook(sha)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(nb, indent=2, ensure_ascii=False)
    out.write_text(raw, encoding="utf-8")
    size_kb = out.stat().st_size / 1024.0
    assert size_kb < 900.0, f"Notebook exceeds 900 KB limit: {size_kb:.1f} KB"
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"WROTE {out} ({size_kb:.2f} KB, pin={sha[:8]}, sha256={digest[:16]}...)")

    if args.copy_downloads and DOWNLOADS_DIR.is_dir():
        dst = DOWNLOADS_DIR / out.name
        shutil.copy2(out, dst)
        print(f"COPIED {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
