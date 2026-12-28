"""Build the compact (<900 KB) pinned Kaggle 2xT4 notebook for Xavier 16 Cornerstone.

Usage:
  py -3.14 -B research/green/build_xavier16_cornerstone_notebook.py --pin-sha <SHA> [--copy-downloads]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "notebooks" / "XAVIER16_CORNERSTONE_L10_IVIL3_KAGGLE_T4X2.ipynb"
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
    md_intro = f"""# Xavier 16 Cornerstone — Shortcut-Free Reference Campaign (Kaggle 2×T4 `sm_75`)

- **Pinned commit (`anra-hexcore`):** `{pin_sha}`
- **Runtime:** Single master clock — `150 min` target (`--hard-limit 175`, `30 min` eval reserve, `10 min` export reserve)
- **Primary metric:** **Unconstrained raw-byte exact-answer generation through EOS** (zero candidate list, parser, oracle, or external memory) + full-domain NLL + 7 adversarial shortcut controls + clustered-history 95% bootstrap CIs on post-freeze `D_BLIND`
- **BALAH DIA-01..DIA-34B:** Symbolic controls + proposed `DIA-34B` (`refresh_4_8` vs `matched_search_control`) + `Janus Unified B` (1,731p) + `DIA-19D` confirmation-gated repair + `DIA-29/30/31` missingness
- **Native Parity:** Rust `x16_state` bounded continual store + pure C17 `x16c_infer` actual `Xavier16Cornerstone` weights (each with deliberately perturbed negative control that MUST fail)
- **Hardware honesty:** Tesla T4 (`sm_75`) runs FP32/FP16 (`BF16=False`, `FP4=False`).
- **Outputs:** `X16_CORNERSTONE_CORE.zip`, `X16_CORNERSTONE_FULL.zip`, `X16_CORNERSTONE_CHECKPOINTS.zip`
"""

    c1_clock_hw = """import os, shutil, sys, time, torch
MASTER_START_TS = time.perf_counter()
print(f"MASTER CLOCK STARTED | Python {sys.version.split()[0]} | PyTorch {torch.__version__} | CUDA {torch.cuda.is_available()} | GPUs {torch.cuda.device_count()}")
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    cc = torch.cuda.get_device_capability(i)
    print(f"  cuda:{i}: {props.name} ({props.total_memory / (1024**3):.2f} GiB, sm_{cc[0]}{cc[1]}) — BF16={cc[0]>=8}, FP4=False")
du = shutil.disk_usage("/kaggle/working" if os.path.isdir("/kaggle/working") else ".")
print(f"Free disk: {du.free / (1024**3):.2f} GiB")
assert torch.cuda.is_available() and torch.cuda.device_count() >= 1, "Enable GPU T4 x2 accelerator!"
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

    c3_native = """import shutil, subprocess
from pathlib import Path
SRC = Path("/kaggle/working/anra_src")
C17_OUT = Path("/tmp/x16c_c17")
RUST_OUT = Path("/tmp/x16c_rust")
subprocess.check_call(["python3", "-B", str(SRC / "research/green/xavier16_cornerstone/c17_infer/build.py"), "--out-dir", str(C17_OUT)])
if shutil.which("cargo"):
    subprocess.check_call(["python3", "-B", str(SRC / "research/green/xavier16_cornerstone/rust_state/build.py"), "--out-dir", str(RUST_OUT), "--target-dir", "/tmp/x16c_rust_target"])
else:
    print("cargo unavailable on Kaggle image — Rust parity will honestly report NOT_BUILT.")
"""

    c4_gates = """import importlib.util, os, subprocess, sys, time, unittest
from pathlib import Path
SRC = Path("/kaggle/working/anra_src")
env = dict(os.environ); env["PYTHONPATH"] = str(SRC)
for label, cmd in [
    ("GAUNTLET selfcheck",      [sys.executable, "-B", "-m", "gauntlet", "selfcheck"]),
    ("GAUNTLET calibrate-v4",   [sys.executable, "-B", "-m", "gauntlet", "calibrate-v4"]),
    ("GAUNTLET calibrate-ivil", [sys.executable, "-B", "-m", "gauntlet", "calibrate-ivil"]),
    ("Palantiri L10 doctor",    [sys.executable, "-B", "-m", "anra_v5.palantiri", "doctor"]),
    ("Palantiri L10 shield",    [sys.executable, "-B", "-m", "anra_v5.palantiri", "level10-shield"]),
]:
    t0 = time.perf_counter()
    r = subprocess.run(cmd, cwd=str(SRC), env=env, capture_output=True, text=True)
    print(f"{label:26s} | {'PASS' if r.returncode == 0 else 'FAIL'} | {time.perf_counter() - t0:5.1f}s")
    if r.returncode != 0:
        print(r.stdout[-1200:], r.stderr[-1200:])
        raise RuntimeError(f"Gate FAILED: {label}")
sys.path.insert(0, str(SRC))
spec = importlib.util.spec_from_file_location("test_xavier16_cornerstone", str(SRC / "tests/test_xavier16_cornerstone.py"))
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
res = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(mod))
assert res.wasSuccessful(), "tests/test_xavier16_cornerstone.py FAILED!"
"""

    c5_campaign = """import os, subprocess, sys, time
from pathlib import Path
SRC = Path("/kaggle/working/anra_src")
WORK = Path("/kaggle/working")
env = dict(os.environ); env["PYTHONPATH"] = str(SRC); env["PYTHONUNBUFFERED"] = "1"
cmd = [
    sys.executable, "-B", "-m", "research.green.xavier16_cornerstone.campaign",
    "--mode", "full",
    "--target-minutes", "150",
    "--hard-limit", "175",
    "--eval-reserve-minutes", "30",
    "--export-reserve-minutes", "10",
    "--seeds", "16201,16202",
    "--eff-batch", "32",
    "--microbatch", "16",
    "--lr", "2e-4",
    "--rust-build", "/tmp/x16c_rust",
    "--c17-build", "/tmp/x16c_c17",
    "--raw-out", str(WORK / "x16c_raw"),
    "--out-dir", str(WORK / "x16c_results"),
    "--export-dir", str(WORK),
]
proc = subprocess.Popen(cmd, cwd=str(SRC), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
rc = proc.wait()
print(f"\\nCAMPAIGN EXIT={rc} | TOTAL WALL={(time.perf_counter() - MASTER_START_TS)/60.0:.2f} min")
assert rc == 0, f"Cornerstone campaign exited {rc}"
"""

    c6_verify = """import hashlib, zipfile
from pathlib import Path
WORK = Path("/kaggle/working")
for zn in ("X16_CORNERSTONE_CORE.zip", "X16_CORNERSTONE_FULL.zip", "X16_CORNERSTONE_CHECKPOINTS.zip"):
    zp = WORK / zn
    assert zp.is_file(), f"Missing {zp}"
    with zipfile.ZipFile(zp, "r") as zf:
        assert zf.testzip() is None, f"CRC failure in {zn}"
        n = len(zf.namelist())
    print(f"VERIFIED {zn:34s} | {zp.stat().st_size/(1024**2):6.2f} MiB | members={n:2d} | sha256={hashlib.sha256(zp.read_bytes()).hexdigest()[:16]}...")
rep = WORK / "x16c_results" / "DECISION_REPORT.md"
if rep.is_file():
    print("\\n" + rep.read_text(encoding="utf-8"))
"""

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "cells": [
            _cell("markdown", "x16c_md_intro", md_intro),
            _cell("code", "x16c_c1_clock_hw", c1_clock_hw),
            _cell("code", "x16c_c2_clone", c2_clone),
            _cell("code", "x16c_c3_native", c3_native),
            _cell("code", "x16c_c4_gates", c4_gates),
            _cell("code", "x16c_c5_campaign", c5_campaign),
            _cell("code", "x16c_c6_verify", c6_verify),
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
    out.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    size_kb = out.stat().st_size / 1024.0
    assert size_kb < 900.0, f"Notebook exceeds 900 KB: {size_kb:.1f} KB"
    print(f"WROTE {out} ({size_kb:.2f} KB, pin={sha[:8]})")
    if args.copy_downloads and DOWNLOADS_DIR.is_dir():
        dst = DOWNLOADS_DIR / out.name
        shutil.copy2(out, dst)
        print(f"COPIED {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
