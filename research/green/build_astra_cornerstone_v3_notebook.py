"""Build compact (<900 KB) pinned Kaggle 2xT4 launcher for ASTRA • Xavier 16 Cornerstone v3."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "notebooks" / "XAVIER16_ASTRA_CORNERSTONE_V3_KAGGLE_T4X2.ipynb"
DOWNLOADS_DIR = Path(r"C:\Users\ankit\Downloads")


def _cell(cell_type: str, cid: str, source: str) -> dict:
    lines = [ln + "\n" for ln in source.splitlines()]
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
    md = f"""# ASTRA • Xavier 16 Cornerstone v3 (`astra-cornerstone-v3`, Kaggle 2×T4 `sm_75`)

- **Pinned commit (`anra-hexcore`):** `{pin_sha}`
- **Versioned amendment:** Preserves `xavier16/` and Cornerstone v2 notebooks untouched.
- **Fixes enforced:** Leak-free continuous env, lossless UTF-8 (`PAD=256..SEP=259`), intact `doc_ids` block-diagonal masking, 4-way output contract evaluation, zero train/eval overlap, true dispatched top-2 MoE, true early exit, honest IVIL v3.0.0 probes, immutable resume budget, and cold archive importer verification.
- **Outputs:** `X16_ASTRA_V3_ANALYSIS.zip`, `X16_ASTRA_V3_STATE.zip`.
"""
    c1 = """import os, shutil, sys, time, torch
T0 = time.perf_counter()
print(f"Python {sys.version.split()[0]} | PyTorch {torch.__version__} | GPUs={torch.cuda.device_count()}")
for i in range(torch.cuda.device_count()):
    cc = torch.cuda.get_device_capability(i)
    print(f"  cuda:{i}: {torch.cuda.get_device_name(i)} sm_{cc[0]}{cc[1]} BF16={cc[0]>=8} FP4=False")
assert torch.cuda.is_available(), "Enable GPU T4 x2!"
"""
    c2 = f"""import os, subprocess
from pathlib import Path
SRC = Path("/kaggle/working/anra_src")
if not SRC.exists():
    subprocess.check_call(["git", "clone", "--filter=blob:none", "--no-checkout", "https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI.git", str(SRC)])
subprocess.check_call(["git", "-C", str(SRC), "fetch", "origin", "anra-hexcore"])
subprocess.check_call(["git", "-C", str(SRC), "checkout", "--force", "{pin_sha}"])
os.chdir(SRC)
print("HEAD:", subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
"""
    c3 = """import importlib.util, os, subprocess, sys, unittest
from pathlib import Path
SRC = Path("/kaggle/working/anra_src")
env = dict(os.environ); env["PYTHONPATH"] = str(SRC)
for label, cmd in [
    ("GAUNTLET selfcheck", [sys.executable, "-B", "-m", "gauntlet", "selfcheck"]),
    ("GAUNTLET calibrate-ivil", [sys.executable, "-B", "-m", "gauntlet", "calibrate-ivil"]),
    ("Palantiri L10 doctor", [sys.executable, "-B", "-m", "anra_v5.palantiri", "doctor"]),
]:
    r = subprocess.run(cmd, cwd=str(SRC), env=env, capture_output=True, text=True)
    print(label, "PASS" if r.returncode == 0 else "FAIL")
    assert r.returncode == 0, r.stderr[-1000:]
sys.path.insert(0, str(SRC))
sp = importlib.util.spec_from_file_location("test_astra_cornerstone_v3", str(SRC / "tests/test_astra_cornerstone_v3.py"))
mod = importlib.util.module_from_spec(sp); sp.loader.exec_module(mod)
assert unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(mod)).wasSuccessful()
"""
    c4 = """import os, subprocess, sys, time
from pathlib import Path
SRC = Path("/kaggle/working/anra_src"); WORK = Path("/kaggle/working")
RESUME_MANIFEST = ""  # Optional: path to RUN_MANIFEST_INIT.json to resume cleanly
env = dict(os.environ); env["PYTHONPATH"] = str(SRC); env["PYTHONUNBUFFERED"] = "1"
cmd = [
    sys.executable, "-B", "-m", "research.green.xavier16_cornerstone.astra_v3.campaign_v3",
    "--mode", "full", "--target-minutes", "150", "--hard-limit", "175",
    "--seeds", "16201,16202", "--eff-batch", "32", "--microbatch", "16", "--lr", "2e-4",
    "--raw-out", str(WORK / "astra_v3_raw"),
    "--out-dir", str(WORK / "astra_v3_results"),
    "--export-dir", str(WORK),
]
if RESUME_MANIFEST:
    cmd += ["--resume-manifest", RESUME_MANIFEST]
p = subprocess.Popen(cmd, cwd=str(SRC), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert p.stdout is not None
for line in p.stdout:
    print(line, end="", flush=True)
rc = p.wait()
assert rc == 0, f"campaign_v3 failed rc={rc}"
rc2 = subprocess.call([
    sys.executable, "-B", "-m", "research.green.xavier16_cornerstone.astra_v3.cold_importer",
    "--analysis-zip", str(WORK / "X16_ASTRA_V3_ANALYSIS.zip"),
    "--state-zip", str(WORK / "X16_ASTRA_V3_STATE.zip"),
], cwd=str(SRC), env=env)
assert rc2 == 0, "cold_importer verification failed!"
print((WORK / "astra_v3_results/ASTRA_V3_DECISION_REPORT.md").read_text(encoding="utf-8"))
"""
    return {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.11"}},
        "cells": [_cell("markdown", "av3_md", md), _cell("code", "av3_c1", c1), _cell("code", "av3_c2", c2), _cell("code", "av3_c3", c3), _cell("code", "av3_c4", c4)],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pin-sha", default="")
    ap.add_argument("--copy-downloads", action="store_true")
    args = ap.parse_args()
    sha = args.pin_sha.strip() or _git_head()
    DEFAULT_OUT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUT.write_text(json.dumps(build_notebook(sha), indent=2, ensure_ascii=False), encoding="utf-8")
    kb = DEFAULT_OUT.stat().st_size / 1024.0
    assert kb < 900.0, f"Too large: {kb:.1f} KB"
    print(f"WROTE {DEFAULT_OUT} ({kb:.2f} KB, pin={sha[:8]})")
    if args.copy_downloads and DOWNLOADS_DIR.is_dir():
        shutil.copy2(DEFAULT_OUT, DOWNLOADS_DIR / DEFAULT_OUT.name)
        print(f"COPIED {DOWNLOADS_DIR / DEFAULT_OUT.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
