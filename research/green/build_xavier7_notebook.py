"""Build self-contained < 1 MB publication-grade offline 8-hour dual-T4 Kaggle notebook
for Xavier 7 (~21.9M) vs Xavier 5 (~22.1M) with full Palantiri Level-8 & GAUNTLET v4.0."""

from __future__ import annotations

import ast
import base64
import hashlib
import io
import json
import lzma
from pathlib import Path
import shutil
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[2]
OUT_NB = ROOT / "notebooks" / "XAVIER7_KAGGLE_T4X2.ipynb"


def _walk_local_imports(seed_rels: list[str]) -> set[str]:
    seen: set[str] = set()
    queue = list(seed_rels)
    while queue:
        rel = queue.pop(0)
        if rel in seen:
            continue
        p = ROOT / rel
        if not p.is_file():
            continue
        seen.add(rel)
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        pkg_parts = rel.split("/")[:-1]
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.level > 0:
                    base_parts = pkg_parts[: max(0, len(pkg_parts) - (node.level - 1))]
                    target_prefix = "/".join(base_parts + ([mod.replace(".", "/")] if mod else []))
                else:
                    target_prefix = mod.replace(".", "/")
                cands = [target_prefix + ".py", target_prefix + "/__init__.py"]
                for alias in node.names:
                    sub = f"{target_prefix}/{alias.name}" if target_prefix else alias.name
                    cands.extend([sub + ".py", sub + "/__init__.py"])
                for cand in cands:
                    cand = cand.lstrip("/")
                    if cand not in seen and (ROOT / cand).is_file():
                        queue.append(cand)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    target_prefix = alias.name.replace(".", "/")
                    for cand in (target_prefix + ".py", target_prefix + "/__init__.py"):
                        if cand not in seen and (ROOT / cand).is_file():
                            queue.append(cand)
    return seen


def _collect_bundle_files() -> list[str]:
    files: set[str] = set()
    for pkg in ("anra_v5/palantiri", "anra_v5/planthir", "gauntlet"):
        for p in (ROOT / pkg).rglob("*.py"):
            if "__pycache__" not in p.parts:
                files.add(p.relative_to(ROOT).as_posix())
    for rel in ("anra_v5/__init__.py", "research/__init__.py", "research/green/__init__.py"):
        if (ROOT / rel).is_file():
            files.add(rel)
    seed_rels = sorted(files) + [
        "research/green/xavier7_campaign.py",
        "research/green/xavier7_experiences.py",
        "research/green/xavier7.py",
        "research/green/xavier7_core.py",
        "research/green/xavier5_sensor.py",
        "tests/test_xavier5.py",
        "tests/test_xavier6.py",
        "tests/test_xavier7.py",
    ]
    files.update(_walk_local_imports(seed_rels))
    for _ in range(2):
        extras: set[str] = set()
        for rel in files:
            parts = rel.split("/")[:-1]
            for i in range(1, len(parts) + 1):
                init_rel = "/".join(parts[:i]) + "/__init__.py"
                if (ROOT / init_rel).is_file() and init_rel not in files:
                    extras.add(init_rel)
        if not extras:
            break
        files.update(_walk_local_imports(sorted(extras)))
    return sorted(files)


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
    files = _collect_bundle_files()
    tar_buf = io.BytesIO()
    manifest: dict[str, str] = {}
    with tarfile.open(fileobj=tar_buf, mode="w") as tf:
        for rel in files:
            data = (ROOT / rel).read_bytes()
            manifest[rel] = hashlib.sha256(data).hexdigest()
            info = tarfile.TarInfo(name=rel)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    raw_xz = lzma.compress(tar_buf.getvalue(), preset=9)
    b85 = base64.b85encode(raw_xz).decode("ascii")
    assert '"' not in b85 and "\\" not in b85, "unexpected JSON-escaped char in base85"
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    print(f"Compressed {len(files)} files: solid_tar_xz={len(raw_xz):,} B, b85={len(b85):,} B")

    cell1 = f'''# === Cell 1: Hardware Telemetry & Verified Offline Unpack ===
import base64, hashlib, io, json, lzma, os, platform, shutil, sys, tarfile, time
from pathlib import Path
import torch

print(f"Python {{platform.python_version()}} | PyTorch {{torch.__version__}} | CUDA {{torch.cuda.is_available()}} | GPUs {{torch.cuda.device_count()}}")
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(f"  cuda:{{i}}: {{props.name}} ({{props.total_memory / 1024**3:.2f}} GiB VRAM)")
disk_free_gb = shutil.disk_usage("/kaggle/working" if Path("/kaggle/working").is_dir() else ".").free / 1024**3
print(f"  Free disk: {{disk_free_gb:.1f}} GiB")

WORK = Path("/kaggle/working/xavier7_src") if Path("/kaggle/working").is_dir() else Path("xavier7_src")
WORK.mkdir(parents=True, exist_ok=True)
MANIFEST = json.loads({json.dumps(json.dumps(manifest))})
PAYLOAD = {json.dumps(b85)}
t0 = time.perf_counter()
raw_tar = lzma.decompress(base64.b85decode(PAYLOAD))
with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:") as tf:
    for m in tf.getmembers():
        dst = (WORK / m.name).resolve()
        assert str(dst).startswith(str(WORK.resolve())), f"Unsafe path: {{m.name}}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        src_fh = tf.extractfile(m)
        if src_fh is not None:
            dst.write_bytes(src_fh.read())
for rel, sha in MANIFEST.items():
    got = hashlib.sha256((WORK / rel).read_bytes()).hexdigest()
    assert got == sha, f"SHA mismatch for {{rel}}"
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))
(WORK / "tests" / "__init__.py").touch()
os.environ["PYTHONPATH"] = str(WORK) + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
os.chdir(WORK)
print(f"OK — Unpacked & SHA-256 verified {{len(MANIFEST)}} files in {{time.perf_counter()-t0:.2f}}s (source {commit[:8]})")
'''

    cell2 = '''# === Cell 2: Clean Observatory Preflight (Quiet Logs + Hard Fail Gates) ===
import json, subprocess, sys, time

checks = [
    ("GAUNTLET selfcheck", [sys.executable, "-B", "-m", "gauntlet", "selfcheck"], True),
    ("GAUNTLET calibrate-v4", [sys.executable, "-B", "-m", "gauntlet", "calibrate-v4"], True),
    ("Palantiri L8 doctor", [sys.executable, "-B", "-m", "anra_v5.palantiri", "doctor"], False),
    ("Xavier 7 unit tests", [sys.executable, "-B", "-m", "unittest", "tests/test_xavier7.py", "-v"], True),
    ("Quick canary (10-step)", [sys.executable, "-B", "-m", "research.green.xavier7_campaign", "--mode", "quick", "--out", "/tmp/xavier7_quick"], True),
]
print(f"{'Check':24s} | {'Status':6s} | {'Time':6s} | Summary")
print("-" * 78)
for name, cmd, strict in checks:
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    detail = ""
    if name == "GAUNTLET selfcheck":
        try:
            d = json.loads(r.stdout)
            detail = f"passed={d.get('passed')} panels={len(d.get('panels', {}))}"
        except Exception:
            detail = f"exit={r.returncode}"
    elif name == "GAUNTLET calibrate-v4":
        try:
            d = json.loads(r.stdout)
            detail = f"passed={d.get('passed')} calibrated={d.get('calibrated_count')}/{d.get('total_testers')}"
        except Exception:
            detail = f"exit={r.returncode}"
    elif name == "Palantiri L8 doctor":
        try:
            d = json.loads(r.stdout)
            sh = d["checks"]["level8_scientific_shield"]
            rt = d["checks"]["runtime_and_resources"]
            detail = f"status={d.get('status')} shields={sh['passed_shields']}/{sh['total_shields']} gpus={rt['cuda_device_count']}"
        except Exception:
            detail = f"exit={r.returncode}"
    elif name == "Xavier 7 unit tests":
        last = [ln for ln in (r.stderr or r.stdout).splitlines() if "Ran " in ln or ln.strip() == "OK"]
        detail = " | ".join(last[-2:]) if last else f"exit={r.returncode}"
    else:
        last = [ln for ln in r.stdout.splitlines() if "DONE" in ln or "Stage 0 PASSED" in ln]
        detail = last[-1] if last else f"exit={r.returncode}"
    ok = (r.returncode == 0) or (not strict and "GREEN_SIGNAL" in detail)
    status = "PASS" if ok else "FAIL"
    print(f"{name:24s} | {status:6s} | {dt:5.1f}s | {detail}", flush=True)
    if not ok:
        print("--- STDERR ---\\n" + r.stderr[-1500:])
        raise RuntimeError(f"{name} failed (exit={r.returncode})")
print("\\nALL PREFLIGHT GATES PASSED — launching full ~22M dual-T4 campaign next.")
'''

    cell3 = '''# === Cell 3: Full ~22M Head-to-Head Dual-T4 Campaign (Xavier 5 vs Xavier 7) ===
import subprocess, sys, time
from pathlib import Path

OUT = Path("/kaggle/working/xavier7_full_out") if Path("/kaggle/working").is_dir() else Path("xavier7_full_out")
t0 = time.perf_counter()
cmd = [
    sys.executable, "-B", "-m", "research.green.xavier7_campaign",
    "--mode", "full",
    "--out", str(OUT),
    "--minutes", "450",
    "--calibrate-v4",
]
proc = subprocess.run(cmd)
print(f"\\nCampaign finished in {(time.perf_counter()-t0)/60.0:.2f} min (exit={proc.returncode})")
assert proc.returncode == 0, f"Campaign exited with {proc.returncode}"
'''

    cell4 = '''# === Cell 4: Publication-Quality Multi-Panel Dashboard & Plot Export ===
import hashlib, json, zipfile
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

OUT = Path("/kaggle/working/xavier7_full_out") if Path("/kaggle/working").is_dir() else Path("xavier7_full_out")
summary = json.loads((OUT / "summary.json").read_text())
plots_dir = OUT / "plots"
plots_dir.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"figure.facecolor": "white", "axes.grid": True, "grid.alpha": 0.25, "font.size": 9})
fig, axes = plt.subplots(2, 3, figsize=(16, 9.2))
fig.suptitle(
    f"Xavier 7 (~21.9M) vs Xavier 5 (~22.1M) — Palantiri L8 & GAUNTLET v4.0 ({summary['mode'].upper()})",
    fontsize=13, fontweight="bold", y=0.98,
)

# Panel 1: Exp 1 Learning Curves (Seed 7101)
ax = axes[0, 0]
r0 = summary["experiences"]["exp1_matched_20m"]["runs"][0]["arms"]
for arm, lbl, col in (
    ("xavier5_adamw", "X5 AdamW (22.1M x2)", "#7f8c8d"),
    ("xavier7_muonv4", "X7 MuonV4 (21.9M)", "#1f77b4"),
    ("xavier7_adamw", "X7 AdamW (21.9M)", "#2ca02c"),
):
    pts = r0[arm]["curve"]
    ax.plot([p["step"] for p in pts], [p["loss"] for p in pts], marker="o", label=lbl, color=col, linewidth=2)
ax.set_title("Exp 1: Matched ~22M Training Loss")
ax.set_xlabel("Update Step"); ax.set_ylabel("Loss"); ax.legend(fontsize=8)

# Panel 2: Exp 1 Final Accuracy + Memory Savings
ax = axes[0, 1]
splits = ["pilot", "moderate", "stress", "archive"]
x = np.arange(len(splits)); w = 0.25
for idx, (arm, lbl, col) in enumerate((
    ("xavier5_adamw", "X5 AdamW", "#7f8c8d"),
    ("xavier7_muonv4", "X7 MuonV4", "#1f77b4"),
    ("xavier7_adamw", "X7 AdamW", "#2ca02c"),
)):
    vals = [r0[arm]["scores"][s]["acc"] * 100 for s in splits]
    ax.bar(x + (idx - 1) * w, vals, w, label=lbl, color=col)
red_pct = summary["param_audit_20m"]["total_memory_reduction_vs_xavier5_pct"]
ax.set_title(f"Exp 1: Accuracy (X7 -{red_pct:.1f}% Params vs X5 Dual)")
ax.set_xticks(x); ax.set_xticklabels(splits); ax.set_ylabel("Exact Acc (%)"); ax.set_ylim(0, 105); ax.legend(fontsize=8)

# Panel 3: Exp 2 Drift Adaptation (gain_crosstalk + mean across regimes)
ax = axes[0, 2]
regs = list(summary["experiences"]["exp2_online_drift"]["regimes"].keys())
short_regs = [r.replace("_", "\\n") for r in regs]
xr = np.arange(len(regs)); wr = 0.36
x5_d = [summary["experiences"]["exp2_online_drift"]["regimes"][r]["xavier5_frozen"]["stream_acc"] * 100 for r in regs]
x7_d = [summary["experiences"]["exp2_online_drift"]["regimes"][r]["xavier7_xavier7_consolidated"]["post_acc"] * 100 for r in regs]
ax.bar(xr - wr/2, x5_d, wr, label="X5 Frozen", color="#7f8c8d")
ax.bar(xr + wr/2, x7_d, wr, label="X7 Whitened+Online", color="#1f77b4")
ax.set_title("Exp 2: Zero-Label Unseen Sensor Drift")
ax.set_xticks(xr); ax.set_xticklabels(short_regs, fontsize=7); ax.set_ylabel("Exact Acc (%)"); ax.set_ylim(0, 105); ax.legend(fontsize=8)

# Panel 4: Exp 3 Active VOI Counterfactual Utility & Switching
ax = axes[1, 0]
pols = summary["experiences"]["exp3_active_voi"]["policies"]
pnames = list(pols.keys())
xp = np.arange(len(pnames))
sw = [pols[p]["both_sides_acc"] * 100 for p in pnames]
colors_p = ["#1f77b4", "#7f8c8d", "#bcbd22", "#d62728", "#2ca02c"][:len(pnames)]
ax.bar(xp, sw, color=colors_p)
ax.set_title("Exp 3: Counterfactual Both-Sides Switching")
ax.set_xticks(xp); ax.set_xticklabels([p.replace("_", "\\n") for p in pnames], fontsize=7)
ax.set_ylabel("Both-Sides Switch (%)"); ax.set_ylim(0, 108)

# Panel 5: Exp 4 Unfamiliar Dynamics (Dev + Held-Out)
ax = axes[1, 1]
fams = summary["experiences"]["exp4_unfamiliar_eig"]["families"]
fnames = list(fams.keys())
xf = np.arange(len(fnames)); wf = 0.26
ax.bar(xf - wf, [fams[f]["xavier5_sparse"] * 100 for f in fnames], wf, label="X5 Sparse", color="#7f8c8d")
ax.bar(xf, [fams[f]["xavier6_walsh"] * 100 for f in fnames], wf, label="X6 Walsh", color="#ff7f0e")
ax.bar(xf + wf, [fams[f]["xavier7_huber_film"] * 100 for f in fnames], wf, label="X7 Huber+FiLM", color="#1f77b4")
ax.set_title("Exp 4: Unfamiliar Non-Sparse Dynamics")
ax.set_xticks(xf)
ax.set_xticklabels([f"{f.replace('_', chr(10))}{'*' if fams[f]['split']=='heldout' else ''}" for f in fnames], fontsize=6.5)
ax.set_ylabel("Exact Table Acc (%)"); ax.set_ylim(0, 108); ax.legend(fontsize=8)

# Panel 6: Exp 6 Frozen SHA-256 Causal Ablations
ax = axes[1, 2]
e6 = summary["experiences"]["exp6_causal_ablations"]
ab_names = ["baseline"] + list(e6["ablations"].keys())
ab_vals = [e6["baseline_gain_crosstalk_acc"] * 100] + [e6["ablations"][k]["acc"] * 100 for k in e6["ablations"]]
ab_cols = ["#2ca02c"] + ["#d62728"] * len(e6["ablations"])
xa = np.arange(len(ab_names))
ax.bar(xa, ab_vals, color=ab_cols)
ax.set_title("Exp 6: Frozen Causal Ablations (gain_crosstalk)")
ax.set_xticks(xa); ax.set_xticklabels([n.replace("_", "\\n") for n in ab_names], fontsize=7)
ax.set_ylabel("Exact Acc (%)"); ax.set_ylim(0, max(50, max(ab_vals) + 15))

fig.tight_layout(rect=[0, 0, 1, 0.95])
dash_path = plots_dir / "xavier7_dashboard.png"
fig.savefig(dash_path, dpi=160, bbox_inches="tight")
plt.show()
print(f"Saved dashboard: {dash_path} ({dash_path.stat().st_size:,} bytes)")

# Refresh downloadable ZIP to include dashboard PNG & REPORT.md
zip_dst = Path("/kaggle/working/xavier7_kaggle_t4x2_results.zip") if Path("/kaggle/working").is_dir() else OUT / "xavier7_kaggle_t4x2_results.zip"
if zip_dst.is_file() or summary["mode"] == "full":
    manifest = {}
    with zipfile.ZipFile(zip_dst, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(OUT.rglob("*")):
            if p.is_file() and p.suffix in (".json", ".md", ".txt", ".png") and p != zip_dst:
                rel = p.relative_to(OUT).as_posix()
                h = hashlib.sha256()
                with p.open("rb") as fh:
                    while ch := fh.read(1024 * 1024):
                        h.update(ch)
                manifest[rel] = h.hexdigest()
                zf.write(p, arcname=rel)
        zf.writestr("MANIFEST_SHA256.json", json.dumps(manifest, indent=2) + "\\n")
    print(f"Updated ZIP with dashboard: {zip_dst} ({zip_dst.stat().st_size:,} bytes)")
'''

    cell5 = '''# === Cell 5: Executive Scorecard & Download Manifest ===
import hashlib, json
from pathlib import Path
try:
    from IPython.display import Markdown, display
    show_md = lambda s: display(Markdown(s))
except Exception:
    show_md = print

OUT = Path("/kaggle/working/xavier7_full_out") if Path("/kaggle/working").is_dir() else Path("xavier7_full_out")
s = json.loads((OUT / "summary.json").read_text())
pa = s["param_audit_20m"]; gv = s["gauntlet_v4"]; st = s["statistics"]; sc = s["sealed_confirmation"]; pc = s["palantiri_completion"]

md = f"""### Executive Scorecard — Xavier 7 vs Xavier 5 (`{s['mode']}`, `{s['wall_seconds']:.1f}s`)
| Metric | Value |
|---|---|
| **Xavier 5 core / dual total** | `{pa['xavier5_core_trainable_params']:,}` / `{pa['xavier5_dual_backbone_total_params']:,}` |
| **Xavier 7 single backbone** | `{pa['xavier7_single_backbone_trainable_params']:,}` trainable / `{pa['xavier7_single_backbone_total_params']:,}` total (**`-{pa['total_memory_reduction_vs_xavier5_pct']}%`**) |
| **GAUNTLET v4.0 Stage 0** | X5 `{gv['stage0_x5']}` / X7 `{gv['stage0_x7']}` |
| **GAUNTLET v4.0 ADAPTER_ERROR** | **`{gv['adapter_errors_total']}`** |
| **Sealed Confirm (Stress)** | X5 `{sc['xavier5_stress_acc']:.2%}` vs X7 **`{sc['xavier7_stress_acc']:.2%}`** |
| **Sealed Confirm (Gain Crosstalk)** | X5 `{sc['xavier5_gain_crosstalk_acc']:.2%}` vs X7 **`{sc['xavier7_gain_crosstalk_acc']:.2%}`** |
| **McNemar stress / VOI p-value** | `{st['mcnemar_exp1_stress']['p_value']:.4g}` / `{st['mcnemar_exp3_voi']['p_value']:.4g}` |
| **Holm-Bonferroni adjusted** | `{st['holm_bonferroni']}` |
| **SFPE Exact Logit Drift** | **`{s['experiences']['exp2_online_drift']['sfpe_exact_logit_drift']}`** |
| **Tombstone Ghost Leaks** | **`{s['experiences']['exp5_memory_tombstone']['memory_and_tombstones']['x7']['ghost_leaks']}`** |
| **Weights Immutable (SHA-256)** | **`{s['experiences']['exp6_causal_ablations']['weights_immutable_verified']}`** |
| **Palantiri `scientifically_complete`** | **`{pc.get('scientifically_complete')}`** (`{pc['counts_by_status']}`) |
"""
show_md(md)

zip_dst = Path("/kaggle/working/xavier7_kaggle_t4x2_results.zip") if Path("/kaggle/working").is_dir() else OUT / "xavier7_kaggle_t4x2_results.zip"
if zip_dst.is_file():
    h = hashlib.sha256(zip_dst.read_bytes()).hexdigest()
    print(f"DOWNLOAD: {zip_dst} | {zip_dst.stat().st_size:,} bytes | SHA-256: {h}")
'''

    nb = {
        "cells": [
            _md_cell(
                "# Xavier 7 (~21.9M) vs Xavier 5 (~22.1M) — Palantiri Level-8 & GAUNTLET v4.0 Dual-T4 Research Notebook\n\n"
                "> **Offline-first (< 1 MB):** All 202 files (`anra_v5/palantiri`, `anra_v5/planthir`, `gauntlet v4.0`, `xavier5..7`) are embedded via solid `tar.xz` + `base85` with per-file SHA-256 verification. **Internet can be OFF.**\n\n"
                "| Dimension | Xavier 5 | **Xavier 7** |\n"
                "|---|---|---|\n"
                "| **Backbone** | Plain Transformer × 7 (duplicated `44.17M` total) | **Unified single backbone (`21.93M` total, `-50.34%` memory!)** |\n"
                "| **State / FFN / Attn** | LayerNorm + MHA + GELU | **RMSNorm + QK-Norm + parallel `ContractiveStateScan` + SwiGLU** |\n"
                "| **Continual protection** | Dual backbone freeze | **Post-preconditioning `CSB-GSNP v2` + asymmetric `SFPE` (`0.0` drift)** |\n"
                "| **Drift & decoding** | Offline noise only | **Drift-gated `OnlineSensorCalibrator` ZCA + vectorized `Viterbi-HMM`** |\n"
                "| **World memory & rules** | Sparse `LIMIT=16` | **`Tracker7` (`CAPACITY=96`, Tombstones `0` leak) + Huber-Walsh-FiLM + Active EIG** |\n"
                "| **Metacognition & Opt** | Heuristic + AdamW | **Detached `FactoredVoCHead` + `HexCoreMuonV4Torch` (vs matched AdamW)** |\n\n"
                "### Notebook Structure\n"
                "1. **Cell 1:** Hardware telemetry + SHA-256-verified offline unpack (`PYTHONPATH` & `tests/__init__.py` configured).\n"
                "2. **Cell 2:** Quiet, crisp observatory preflight table (`GAUNTLET selfcheck`, `calibrate-v4` 28/28, `Palantiri L8 doctor`, `tests/test_xavier7.py`, `quick` canary).\n"
                "3. **Cell 3:** Full **`~22M`** dual-T4 campaign (`1,600` steps × `batch_size=64` × `3` paired seeds with warmup+cosine decay across all 6 experiences + `ConfirmLock`).\n"
                "4. **Cell 4:** 6-panel publication-quality `matplotlib` dashboard (rendered inline & saved into results ZIP).\n"
                "5. **Cell 5:** Executive scorecard Markdown table + downloadable ZIP SHA-256 manifest.\n\n"
                "**Kaggle Settings:** Accelerator **`GPU T4 × 2`** · Persistence Optional · Internet **OFF** · Click **Save & Run All**.\n"
            ),
            _code_cell(cell1),
            _code_cell(cell2),
            _code_cell(cell3),
            _code_cell(cell4),
            _code_cell(cell5),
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
