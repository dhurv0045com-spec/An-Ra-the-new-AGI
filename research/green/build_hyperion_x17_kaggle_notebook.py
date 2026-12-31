"""Build compact (<900 KB) pinned Kaggle 2xT4 launcher for Hyperion X17 (`hyperion-x17-v1`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "notebooks" / "HYPERION_X17_22M_L10_IVIL3_KAGGLE_T4X2.ipynb"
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
    md = f"""# Hyperion X17 22M (`hyperion-x17-v1`, Kaggle 2×T4 `sm_75`)

- **Pinned commit (`hyperion-x17`):** `{pin_sha}`
- **Architecture:** Chunkwise WY Gated Delta-State memory, `M=4` Multi-Hypothesis Belief Bank, FiLM step/hypothesis modulation, token-adaptive depth, dispatched top-2 MoE, `HyperionMuonHybrid` (2D+3D Newton-Schulz Muon + FP32 AdamW), `HierarchicalContinualGuard` (`max_rank=max(32, d_model // 12)`), and sparse `1/16` `SurpriseReplayBuffer`.
- **Cross-branch controls:** `Elendril V10` CSB-GSNP v2 + sparse `1/16` replay, `Arkenstone ARK-007R` post-stage hysteretic LR decay (`0.5x`) + grad clip `1.0`, `Cymek FORMATION-DIAG` (`clip_fraction`, `ans_tok_acc`, `gold_margin`, `compute_saved_frac`, `real_tokens`, `vram_mb`).
- **Matched baseline:** `B01_AstraV3_Ref` (`AstraCornerstoneV3` `scale_22m`) on the exact same `shared_shards.pt` and evaluation panels.
- **Outputs:** `X17_HYPERION_ANALYSIS.zip`, `X17_HYPERION_STATE.zip`, `HYPERION_X17_DECISION_REPORT.md`.
"""
    c1 = """import os, sys, time, torch
T0 = time.perf_counter()
print(f"Python {sys.version.split()[0]} | PyTorch {torch.__version__} | GPUs={torch.cuda.device_count()}")
for i in range(torch.cuda.device_count()):
    cc = torch.cuda.get_device_capability(i)
    bf16_ok = cc[0] >= 8
    print(f"  cuda:{i}: {torch.cuda.get_device_name(i)} sm_{cc[0]}{cc[1]} BF16={bf16_ok} FP4=False (using FP16 AMP)")
assert torch.cuda.is_available(), "Enable GPU T4 x2 in Kaggle Notebook Settings!"
"""
    c2 = f"""import os, subprocess
from pathlib import Path
SRC = Path("/kaggle/working/anra_src")
if not SRC.exists():
    subprocess.check_call([
        "git", "clone", "--filter=blob:none", "--no-checkout",
        "https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI.git", str(SRC),
    ])
subprocess.check_call(["git", "-C", str(SRC), "fetch", "origin", "hyperion-x17"])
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
test_path = SRC / "tests/test_hyperion_x17.py"
assert test_path.is_file(), f"Missing {test_path}"
sp = importlib.util.spec_from_file_location("test_hyperion_x17", str(test_path))
mod = importlib.util.module_from_spec(sp)
assert sp.loader is not None
sp.loader.exec_module(mod)
assert unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(mod)).wasSuccessful()
"""
    c4 = """import os, subprocess, sys
from pathlib import Path
SRC = Path("/kaggle/working/anra_src"); WORK = Path("/kaggle/working")
RESUME_MANIFEST = ""  # Optional: path to RUN_MANIFEST_INIT.json to resume cleanly without recalibration
env = dict(os.environ); env["PYTHONPATH"] = str(SRC); env["PYTHONUNBUFFERED"] = "1"
cmd = [
    sys.executable, "-B", "-m", "research.green.hyperion_x17.campaign_x17",
    "--mode", "full", "--target-minutes", "150", "--hard-limit", "175",
    "--seeds", "17201,17202", "--eff-batch", "32", "--microbatch", "16", "--lr", "2e-4",
    "--post-stage-lr-decay", "0.5",
    "--raw-out", str(WORK / "hyperion_x17_raw"),
    "--out-dir", str(WORK / "hyperion_x17_results"),
    "--export-dir", str(WORK),
]
if RESUME_MANIFEST:
    cmd += ["--resume-manifest", RESUME_MANIFEST]
p = subprocess.Popen(cmd, cwd=str(SRC), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert p.stdout is not None
for line in p.stdout:
    print(line, end="", flush=True)
rc = p.wait()
assert rc == 0, f"campaign_x17 failed rc={rc}"
rc2 = subprocess.call([
    sys.executable, "-B", "-m", "research.green.hyperion_x17.cold_importer_x17",
    "--analysis-zip", str(WORK / "X17_HYPERION_ANALYSIS.zip"),
    "--state-zip", str(WORK / "X17_HYPERION_STATE.zip"),
], cwd=str(SRC), env=env)
assert rc2 == 0, "cold_importer_x17 verification failed!"
print((WORK / "hyperion_x17_results/HYPERION_X17_DECISION_REPORT.md").read_text(encoding="utf-8"))
"""
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "cells": [
            _cell("markdown", "hx17_md", md),
            _cell("code", "hx17_c1", c1),
            _cell("code", "hx17_c2", c2),
            _cell("code", "hx17_c3", c3),
            _cell("code", "hx17_c4", c4),
        ],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build pinned Kaggle 2xT4 launcher notebook for Hyperion X17.")
    ap.add_argument("--pin-sha", default="")
    ap.add_argument("--copy-downloads", action="store_true")
    args = ap.parse_args(argv)
    sha = args.pin_sha.strip() or _git_head()
    DEFAULT_OUT.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUT.write_text(json.dumps(build_notebook(sha), indent=2, ensure_ascii=False), encoding="utf-8")
    kb = DEFAULT_OUT.stat().st_size / 1024.0
    assert kb < 900.0, f"Notebook too large: {kb:.1f} KB"
    print(f"WROTE {DEFAULT_OUT} ({kb:.2f} KB, pin={sha[:8]})")
    if args.copy_downloads and DOWNLOADS_DIR.is_dir():
        shutil.copy2(DEFAULT_OUT, DOWNLOADS_DIR / DEFAULT_OUT.name)
        print(f"COPIED {DOWNLOADS_DIR / DEFAULT_OUT.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
