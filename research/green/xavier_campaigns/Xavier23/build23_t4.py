"""Offline Kaggle 2xT4 GPU notebook builder for Xavier 23 (strictly < 900,000 bytes)."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import lzma
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
DEFAULT_OUT = REPO_ROOT / "notebooks" / "XAVIER23_T4X2_OFFLINE.ipynb"

EMBED_FILES = (
    "exposure.py",
    "exposure_plan.json",
    "tokenizer23.py",
    "prepare_data23.py",
    "model23.py",
    "skills23.py",
    "eval23.py",
    "train23.py",
    "train23_t4.py",
    "launch23_t4.py",
    "predict23.py",
    "audit23.py",
)

INTRO_MD = """# Xavier 23 — Dual-GPU (2× Tesla T4) Real Causal 20M & 50M Language + Continual Intelligence
**Accelerator: `GPU T4 x2` • Offline (`no Internet required during Run All`) • Precision: `FP16 AMP + GradScaler`**

1. **Full Dual-GPU Utilization:** Runs two completely isolated OS worker processes (`CUDA_VISIBLE_DEVICES=0` and `CUDA_VISIBLE_DEVICES=1`) with a dynamic Longest-Processing-Time-First (LPT) work-stealing queue (`50M integrated` → `50M reference` → `20M integrated` → `20M reference`). Zero GIL contention, zero PCIe sync overhead.
2. **Paired Hard Contract (`exposure.py`):** Trains both `20M` (`37,500` updates @ `effective_batch=128`) and `50M` (`93,750` updates — exact **2.5×** exposure!) × 2 recipes (`reference` vs `integrated`) × 2 seeds (`2003`, `2011`). Set `CYCLES = 1500` for a single-session 2.5× matched run or leave `CYCLES = None` (`7500`) with automatic multi-session resume.
3. **Multi-Session Auto-Resume:** Every job saves rolling atomic `resume_exact.pt` every 20 min + on milestones + 30 min before the 11.5h wall limit. To continue in a new session, just attach the previous session's `XAVIER23_T4_RESUME.zip` under **Add Input** and click **Run All**.
4. **Split Across 2 Accounts (4×T4):** Optionally set `JOB_FILTER = 'seed2003'` in notebook A and `JOB_FILTER = 'seed2011'` in notebook B.
5. **Outputs:** `XAVIER23_RESULTS.zip`, `XAVIER23_MODELS.zip`, `XAVIER23_T4_RESUME.zip`, `SUMMARY.json`, `MEASURED_EXPOSURE_LEDGER.json`, and `PENDING_QUEUE.json`.
"""


def build_notebook(*, source_commit: str, out_path: Path = DEFAULT_OUT) -> dict[str, Any]:
    files: dict[str, str] = {}
    for fn in EMBED_FILES:
        p = HERE / fn
        txt = p.read_text(encoding="utf-8")
        if fn.endswith(".py"):
            compile(txt, fn, "exec")
        files[fn] = txt

    raw = json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload_sha = hashlib.sha256(raw).hexdigest()
    blob = base64.b85encode(lzma.compress(raw, preset=7)).decode("ascii")

    config_src = [
        f"SOURCE_COMMIT = {source_commit!r}\n",
        "DATASET_NAME = 'mewto'  # Kaggle dataset hint (falls back to any DATA_MANIFEST.json in /kaggle/input)\n",
        "MODE = 'full'  # 'smoke' | 'pilot' | 'full' (default: full)\n",
        "CYCLES = None  # None = 7500 for full (37,500 / 93,750 updates); e.g. 1500 for shorter 2.5x run\n",
        "JOB_FILTER = 'all'  # 'all' | 'seed2003' | 'seed2011' | '50m' | '20m'\n",
        "SESSION_MINUTES = 690  # 11.5h inside Kaggle 12h GPU limit\n",
        "RESERVE_MINUTES = 30   # Clean checkpoint + zip export reserve\n",
        "SAVE_EVERY_MINUTES = 20.0\n",
        "SKIP_GAUNTLET = False  # Auto-skips cleanly if repo anra_v5/gauntlet is not attached\n",
        "DATA_INPUT_ROOT = '/kaggle/input'\n",
        "OUTPUT_ROOT = '/kaggle/working/X23_T4_out'\n",
    ]

    unpack_src = [
        f"PAYLOAD_SHA256 = {payload_sha!r}\n",
        f"PAYLOAD_B85 = {blob!r}\n",
        "import base64, hashlib, json, lzma, os, shutil, subprocess, sys, torch\n",
        "from pathlib import Path\n",
        "os.environ['PYTHONHASHSEED'] = '0'\n",
        "os.environ['OMP_NUM_THREADS'] = '1'\n",
        "os.environ['MKL_NUM_THREADS'] = '1'\n",
        "os.environ['PYTHONUNBUFFERED'] = '1'\n",
        "print('=== GPU CHECK ===')\n",
        "try:\n",
        "    print(subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,memory.total,memory.free,driver_version', '--format=csv'], text=True))\n",
        "except Exception as _e:\n",
        "    print('nvidia-smi unavailable:', _e)\n",
        "print('torch:', torch.__version__, '| cuda_available:', torch.cuda.is_available(), '| device_count:', torch.cuda.device_count())\n",
        "raw_bytes = lzma.decompress(base64.b85decode(PAYLOAD_B85.encode('ascii')))\n",
        "actual_sha = hashlib.sha256(raw_bytes).hexdigest()\n",
        "assert actual_sha == PAYLOAD_SHA256, f'Payload SHA mismatch: {actual_sha}'\n",
        "RUNTIME_DIR = Path('/tmp/x23_t4_runtime_' + actual_sha[:12])\n",
        "RUNTIME_DIR.mkdir(parents=True, exist_ok=True)\n",
        "for name, content in json.loads(raw_bytes.decode('utf-8')).items():\n",
        "    (RUNTIME_DIR / name).write_text(content, encoding='utf-8')\n",
        "if str(RUNTIME_DIR) not in sys.path:\n",
        "    sys.path.insert(0, str(RUNTIME_DIR))\n",
        "# Auto-attach repo (anra_v5 + gauntlet) if present under /kaggle/input; else run 100% standalone\n",
        "_in_root = Path(DATA_INPUT_ROOT)\n",
        "_repo_hit = None\n",
        "if _in_root.is_dir():\n",
        "    for _p in sorted(_in_root.rglob('anra_v5')):\n",
        "        if _p.is_dir() and (_p.parent / 'gauntlet').is_dir():\n",
        "            _repo_hit = _p.parent\n",
        "            break\n",
        "if _repo_hit is not None:\n",
        "    _rs = str(_repo_hit)\n",
        "    if _rs not in sys.path:\n",
        "        sys.path.insert(0, _rs)\n",
        "    _prev_pp = os.environ.get('PYTHONPATH', '')\n",
        "    os.environ['PYTHONPATH'] = _rs + (os.pathsep + _prev_pp if _prev_pp else '')\n",
        "    print('ATTACHED_REPO_DETECTED:', _rs)\n",
        "else:\n",
        "    print('STANDALONE_MODE: running full training + 8-angle eval + exposure audit without repo GAUNTLET package')\n",
        "print('X23_T4_RUNTIME_READY:', RUNTIME_DIR, 'sha256:', actual_sha[:16])\n",
    ]

    launch_src = [
        "import shutil, subprocess, sys, zipfile\n",
        "from pathlib import Path\n",
        "in_root = Path(DATA_INPUT_ROOT)\n",
        "ds_hint = str(DATASET_NAME or '').strip().lower()\n",
        "manifests = sorted(in_root.rglob('DATA_MANIFEST.json')) if in_root.is_dir() else []\n",
        "if manifests:\n",
        "    preferred = [m for m in manifests if ds_hint and ds_hint in str(m).lower()]\n",
        "    DATA_DIR = (preferred[0] if preferred else manifests[0]).parent\n",
        "    print('FOUND_DATA_DIR:', DATA_DIR)\n",
        "elif in_root.is_dir():\n",
        "    # Fallback: check for any attached zip archive containing DATA_MANIFEST.json\n",
        "    zips = sorted(in_root.rglob('*.zip'), key=lambda p: (0 if (ds_hint and ds_hint in str(p).lower()) else 1, str(p)))\n",
        "    extracted_dir = None\n",
        "    for zp in zips:\n",
        "        try:\n",
        "            with zipfile.ZipFile(zp, 'r') as zf:\n",
        "                hits = [n for n in zf.namelist() if n.endswith('DATA_MANIFEST.json')]\n",
        "                if hits:\n",
        "                    extracted_dir = Path('/tmp/x23_data_extracted')\n",
        "                    extracted_dir.mkdir(parents=True, exist_ok=True)\n",
        "                    zf.extractall(extracted_dir)\n",
        "                    ex_m = sorted(extracted_dir.rglob('DATA_MANIFEST.json'))\n",
        "                    DATA_DIR = ex_m[0].parent\n",
        "                    print('EXTRACTED_DATA_ZIP:', zp, '->', DATA_DIR)\n",
        "                    break\n",
        "        except Exception:\n",
        "            continue\n",
        "    if extracted_dir is None:\n",
        "        if MODE == 'smoke':\n",
        "            DATA_DIR = Path('/tmp/x23_smoke_data')\n",
        "            subprocess.check_call([sys.executable, '-B', str(RUNTIME_DIR / 'prepare_data23.py'), '--mode', 'smoke', '--out', str(DATA_DIR)])\n",
        "        else:\n",
        "            raise FileNotFoundError(f'MISSING_REAL_CORPUS_SHARDS: attach dataset {DATASET_NAME!r} containing DATA_MANIFEST.json under {DATA_INPUT_ROOT}')\n",
        "elif MODE == 'smoke':\n",
        "    DATA_DIR = Path('/tmp/x23_smoke_data')\n",
        "    subprocess.check_call([sys.executable, '-B', str(RUNTIME_DIR / 'prepare_data23.py'), '--mode', 'smoke', '--out', str(DATA_DIR)])\n",
        "else:\n",
        "    raise FileNotFoundError(f'MISSING_REAL_CORPUS_SHARDS: attach dataset {DATASET_NAME!r} containing DATA_MANIFEST.json')\n",
        "resume_hits = []\n",
        "if in_root.is_dir():\n",
        "    resume_hits = sorted(str(p) for p in in_root.rglob('XAVIER23_T4_RESUME*.zip'))\n",
        "    resume_hits += sorted(str(p) for p in in_root.rglob('XAVIER23_MODELS*.zip'))\n",
        "if resume_hits:\n",
        "    print('FOUND_RESUME_ARCHIVES:', resume_hits)\n",
        "if Path('/kaggle/working').is_dir():\n",
        "    free_gb = shutil.disk_usage('/kaggle/working').free / (1024 ** 3)\n",
        "    assert free_gb >= 2.0, f'Insufficient free disk: {free_gb:.2f} GB < 2.0 GB'\n",
        "cmd = [\n",
        "    sys.executable, '-B', '-u', str(RUNTIME_DIR / 'launch23_t4.py'),\n",
        "    '--mode', MODE, '--data-root', str(DATA_DIR), '--out', OUTPUT_ROOT,\n",
        "    '--job-filter', JOB_FILTER,\n",
        "    '--session-minutes', str(SESSION_MINUTES),\n",
        "    '--reserve-minutes', str(RESERVE_MINUTES),\n",
        "    '--save-every-minutes', str(SAVE_EVERY_MINUTES),\n",
        "    '--source', SOURCE_COMMIT,\n",
        "]\n",
        "if CYCLES is not None:\n",
        "    cmd.extend(['--cycles', str(CYCLES)])\n",
        "if SKIP_GAUNTLET:\n",
        "    cmd.append('--skip-gauntlet')\n",
        "if resume_hits:\n",
        "    cmd.append('--resume-inputs')\n",
        "    cmd.extend(resume_hits)\n",
        "print('LAUNCHING:', ' '.join(cmd))\n",
        "subprocess.check_call(cmd)\n",
    ]

    report_src = [
        "import json\n",
        "from pathlib import Path\n",
        "sum_p = Path(OUTPUT_ROOT) / 'SUMMARY.json'\n",
        "s = json.loads(sum_p.read_text(encoding='utf-8'))\n",
        "print('=== XAVIER 23 (2xT4) SUMMARY ===')\n",
        "print('Mode:', s['mode'], '| Filter:', s.get('job_filter'), '| GPUs:', s.get('n_gpus'), s.get('gpu_names'), '| Workers:', s.get('n_workers'))\n",
        "print('Honesty:', s['honesty_tag'], '| Wall s:', s.get('wall_elapsed_s'), '| Exposure audit:', s['exposure_audit'])\n",
        "print('Stage 2:', s['stage2'])\n",
        "print('Pending queue:', s['pending_queue'])\n",
        "for j in s['jobs']:\n",
        "    es = j['eval_summary']\n",
        "    print(f\"{j['job_id']:24s} | params={j['param_inventory']['unique_trainable_params']:>10,d} | upd={j['successful_updates']:>6d} | val_bpb={es['val_bpb']} | p1={es['phase1_acc']} | shift={es['shift_acc']} | ece={es['ece']} | vram={j.get('peak_vram_mb', 0):.0f}MB | tok/s={j.get('real_target_tokens_per_s', 0):.0f}\")\n",
        "print('Archives:', json.dumps(s.get('archives'), indent=2))\n",
        "if s['pending_queue']:\n",
        "    print('\\n>>> NEXT SESSION: Download XAVIER23_T4_RESUME.zip, attach it under Add Input, and re-run Run All to finish:', s['pending_queue'])\n",
    ]

    for lbl, lines in (("config", config_src), ("unpack", unpack_src), ("launch", launch_src), ("report", report_src)):
        compile("".join(lines), lbl, "exec")

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "xavier23_source_commit": source_commit,
            "xavier23_accelerator": "cuda_t4x2",
            "xavier23_payload_sha256": payload_sha,
            "xavier23_pinned_refs": {
                "xavier22_base": "e0fa4338213f7203d535088dc2399a8c8eff97ac",
                "palantiri_l10": "59f8221dac22364213af1e6606e709f67a82325a",
                "gauntlet_v41_ivil31": "f498e7d38a1ef4138ef48a325d03bfbe2a6cc86e",
                "balah_ref": "d0c617b4d5ca343ea9300ae731700a1672b24eaa",
            },
        },
        "cells": [
            {"cell_type": "markdown", "id": "intro", "metadata": {}, "source": INTRO_MD.splitlines(True)},
            {"cell_type": "code", "id": "config", "execution_count": None, "metadata": {}, "outputs": [], "source": config_src},
            {"cell_type": "code", "id": "unpack", "execution_count": None, "metadata": {}, "outputs": [], "source": unpack_src},
            {"cell_type": "code", "id": "launch", "execution_count": None, "metadata": {}, "outputs": [], "source": launch_src},
            {"cell_type": "code", "id": "report", "execution_count": None, "metadata": {}, "outputs": [], "source": report_src},
        ],
    }

    encoded = (json.dumps(nb, indent=1, sort_keys=False) + "\n").encode("utf-8")
    if len(encoded) >= 900_000:
        raise ValueError(f"Notebook too large: {len(encoded)} bytes >= 900,000 limit")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(encoded)
    return {
        "notebook": str(out_path),
        "bytes": len(encoded),
        "sha256": hashlib.sha256(encoded).hexdigest(),
        "payload_sha256": payload_sha,
        "embedded_files": len(files),
        "source_commit": source_commit,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-commit", default="local")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    print(json.dumps(build_notebook(source_commit=args.source_commit, out_path=args.out), indent=2))


if __name__ == "__main__":
    main()
