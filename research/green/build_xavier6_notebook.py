"""Build self-contained < 1 MB offline 8-hour dual-T4 Kaggle notebook for Xavier 6."""

from __future__ import annotations

import ast
import base64
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[2]
OUT_NB = ROOT / "notebooks" / "XAVIER6_KAGGLE_T4X2.ipynb"


def _collect_deps() -> list[str]:
    seen: set[str] = set()
    queue = [
        "research/green/xavier6_kaggle.py",
        "research/green/xavier6_demo.py",
        "tests/test_xavier5.py",
        "tests/test_xavier6.py",
    ]
    while queue:
        rel = queue.pop(0)
        if rel in seen:
            continue
        p = ROOT / rel
        if not p.is_file():
            continue
        seen.add(rel)
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.level == 1 and rel.startswith("research/green/"):
                    cand = "research/green/" + mod.replace(".", "/") + ".py"
                    if cand not in seen:
                        queue.append(cand)
                elif mod.startswith("research.green."):
                    cand = mod.replace(".", "/") + ".py"
                    if cand not in seen:
                        queue.append(cand)
    return sorted(seen)


def _code_cell(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src.splitlines(keepends=True),
    }


def _md_cell(src: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": src.splitlines(keepends=True),
    }


def build() -> Path:
    files = _collect_deps()
    buf = io.BytesIO()
    manifest: dict[str, str] = {}
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel in files:
            data = (ROOT / rel).read_bytes()
            manifest[rel] = hashlib.sha256(data).hexdigest()
            zf.writestr(rel, data)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()

    cell1 = f'''import base64, hashlib, io, json, os, sys, zipfile
from pathlib import Path
import torch

print("PyTorch:", torch.__version__, "CUDA:", torch.cuda.is_available(), "GPUs:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(f"  cuda:{{i}}: {{props.name}} ({{props.total_memory / 1024**3:.2f}} GiB)")

WORK = Path("/kaggle/working/xavier6_src") if Path("/kaggle/working").is_dir() else Path("xavier6_src")
WORK.mkdir(parents=True, exist_ok=True)
MANIFEST = json.loads({json.dumps(json.dumps(manifest))})
PAYLOAD = {json.dumps(b64)}
with zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))) as zf:
    zf.extractall(WORK)
for rel, sha in MANIFEST.items():
    got = hashlib.sha256((WORK / rel).read_bytes()).hexdigest()
    assert got == sha, f"SHA mismatch for {{rel}}"
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))
os.chdir(WORK)
print(f"Verified {{len(MANIFEST)}} pinned Xavier 6 files (source base {commit[:8]})")
'''

    cell2 = '''import subprocess, sys
r1 = subprocess.run([sys.executable, "-B", "-m", "unittest", "tests.test_xavier5", "tests.test_xavier6", "-v"])
assert r1.returncode == 0, "Unit tests failed"
r2 = subprocess.run([sys.executable, "-B", "-m", "research.green.xavier6_kaggle", "--mode", "quick", "--out", "/tmp/xavier6_quick"])
assert r2.returncode == 0, "Quick smoke check failed"
print("Preflight PASSED — ready for 8-hour 2xT4 FULL campaign.")
'''

    cell3 = '''import subprocess, sys
from pathlib import Path
OUT = Path("/kaggle/working/xavier6_full_out") if Path("/kaggle/working").is_dir() else Path("xavier6_full_out")
cmd = [sys.executable, "-B", "-m", "research.green.xavier6_kaggle", "--mode", "full", "--out", str(OUT), "--minutes", "450"]
proc = subprocess.run(cmd)
assert proc.returncode == 0, f"Campaign exited with {proc.returncode}"
zip_dst = Path("/kaggle/working/xavier6_kaggle_t4x2_results.zip") if Path("/kaggle/working").is_dir() else OUT / "xavier6_kaggle_t4x2_results.zip"
print("DONE! Download:", zip_dst, "exists=", zip_dst.is_file(), "bytes=", zip_dst.stat().st_size if zip_dst.is_file() else 0)
'''

    nb = {
        "cells": [
            _md_cell(
                "# Xavier 6 — Standalone 8-Hour Dual-T4 Kaggle Scale-Up Campaign\n\n"
                "Self-contained, offline-runnable 6-block suite (zero external downloads required; auto-loads attached "
                "`Xavier5-22M.pt` / `Xavier6-22M.pt` if present, otherwise pretrains a clean 22M backbone on GPU):\n"
                "1. **Block 1:** Adapter rank (`8,16,32,64`) × $Q_1$ energy threshold (`0.75,0.85,0.95`) Pareto sweep\n"
                "2. **Block 2:** Online neural weight adaptation across 5 unseen sensor drifts × 8 seeds × 4 ablations\n"
                "3. **Block 3:** 50 distinct worlds + 10 delayed returns (60 phases) memory consolidation vs X5 `LIMIT=16`\n"
                "4. **Block 4:** 8 unfamiliar rule families (5 dev + 3 strictly held-out) × 6 seeds\n"
                "5. **Block 5:** Simultaneous dual-shift (unfamiliar rule + unseen drift + online neural learning)\n"
                "6. **Block 6:** 64 live closed-loop multi-milestone goal missions + verified ZIP export\n"
            ),
            _code_cell(cell1),
            _code_cell(cell2),
            _code_cell(cell3),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
    sz = OUT_NB.stat().st_size
    assert sz < 1_000_000, f"Notebook exceeded 1 MB: {sz}"
    print(f"Built {OUT_NB} ({sz:,} bytes, {len(files)} bundled files)")
    dst_dl = Path(r"C:\Users\ankit\Downloads") / OUT_NB.name
    if dst_dl.parent.is_dir():
        shutil.copy2(OUT_NB, dst_dl)
        print(f"Copied to {dst_dl}")
    return OUT_NB


if __name__ == "__main__":
    build()
