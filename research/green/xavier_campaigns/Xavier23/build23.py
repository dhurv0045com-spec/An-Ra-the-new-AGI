"""Offline TPU v5e-8 Kaggle notebook builder for Xavier 23 (strictly < 900,000 bytes)."""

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
DEFAULT_OUT = REPO_ROOT / "notebooks" / "XAVIER23_TPU_V5E8_OFFLINE.ipynb"

EMBED_FILES = (
    "exposure.py",
    "exposure_plan.json",
    "tokenizer23.py",
    "prepare_data23.py",
    "model23.py",
    "skills23.py",
    "eval23.py",
    "train23.py",
    "launch23.py",
    "predict23.py",
)

INTRO_MD = """# Xavier 23 — Real Causal 20M & 50M Language + Continual Intelligence on TPU v5e-8
**Default mode: `full` • Offline (`no Internet required during Run All`) • Accelerator: `TPU v5e-8` (8 × 16 GB HBM)**

1. **Before clicking Run All:** Prepare real human-authored shards (`dolly15k`, `oasst1`, optionally `simplewiki`) offline using `prepare_data23.py --mode full --out <dir>` and attach `<dir>` under **Add Input**. Full mode fails clearly if real shards are absent.
2. **Paired Hard Contract:** Trains **both** `20M` (`37,500` updates, `491.52M` real target tokens) and `50M` (`93,750` updates, `1.229B` real target tokens — exact **2.5×** exposure!) × 2 recipes (`reference` vs `integrated`) × 2 seeds (`2003`, `2011`) on identical ordered prefixes up to `37,500`.
3. **TPU Safety:** `XLA_PERSISTENT_CACHE_PATH=/tmp/xla_cache`, native `BF16` (no `GradScaler` or `FP16`), `45 min` time reserve, `2 GB` free disk reserve, atomic exact checkpoints, and `SWEEP_8WAY` scheduling.
4. **Outputs:** `XAVIER23_RESULTS.zip`, `XAVIER23_MODELS.zip` (embedding results + `predict23.py` demo), `SUMMARY.json`, and `PENDING_QUEUE.json`.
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
        "MODE = 'full'  # 'smoke' | 'pilot' | 'full' (default: full)\n",
        "TPU_MODE = 'sweep_8way'  # 'sweep_8way' | 'spmd_8chip'\n",
        "CYCLES = None  # None uses default (7500 for full = 37,500 / 93,750 updates)\n",
        "SESSION_MINUTES = 540\n",
        "RESERVE_MINUTES = 45\n",
        "DATA_INPUT_ROOT = '/kaggle/input'\n",
        "OUTPUT_ROOT = '/kaggle/working/X23_out'\n",
        "XLA_CACHE_DIR = '/tmp/xla_cache'\n",
    ]

    unpack_src = [
        f"PAYLOAD_SHA256 = {payload_sha!r}\n",
        f"PAYLOAD_B85 = {blob!r}\n",
        "import base64, hashlib, json, lzma, os, shutil, sys\n",
        "from pathlib import Path\n",
        "os.environ['PJRT_DEVICE'] = 'TPU'\n",
        "os.environ['XLA_PERSISTENT_CACHE_PATH'] = XLA_CACHE_DIR\n",
        "os.environ['PYTHONHASHSEED'] = '0'\n",
        "os.environ['OMP_NUM_THREADS'] = '1'\n",
        "os.environ['MKL_NUM_THREADS'] = '1'\n",
        "Path(XLA_CACHE_DIR).mkdir(parents=True, exist_ok=True)\n",
        "raw_bytes = lzma.decompress(base64.b85decode(PAYLOAD_B85.encode('ascii')))\n",
        "actual_sha = hashlib.sha256(raw_bytes).hexdigest()\n",
        "assert actual_sha == PAYLOAD_SHA256, f'Payload SHA mismatch: {actual_sha}'\n",
        "RUNTIME_DIR = Path('/tmp/x23_runtime_' + actual_sha[:12])\n",
        "RUNTIME_DIR.mkdir(parents=True, exist_ok=True)\n",
        "for name, content in json.loads(raw_bytes.decode('utf-8')).items():\n",
        "    (RUNTIME_DIR / name).write_text(content, encoding='utf-8')\n",
        "if str(RUNTIME_DIR) not in sys.path:\n",
        "    sys.path.insert(0, str(RUNTIME_DIR))\n",
        "print('X23_RUNTIME_READY:', RUNTIME_DIR, 'sha256:', actual_sha[:16])\n",
    ]

    launch_src = [
        "import json, subprocess, sys\n",
        "from pathlib import Path\n",
        "# Locate attached real-corpus shards (DATA_MANIFEST.json) in Kaggle input\n",
        "in_root = Path(DATA_INPUT_ROOT)\n",
        "manifests = sorted(in_root.rglob('DATA_MANIFEST.json')) if in_root.is_dir() else []\n",
        "if manifests:\n",
        "    DATA_DIR = manifests[0].parent\n",
        "    print('FOUND_DATA_DIR:', DATA_DIR)\n",
        "elif MODE == 'smoke':\n",
        "    DATA_DIR = Path('/tmp/x23_smoke_data')\n",
        "    subprocess.check_call([sys.executable, '-B', str(RUNTIME_DIR / 'prepare_data23.py'), '--mode', 'smoke', '--out', str(DATA_DIR)])\n",
        "else:\n",
        "    raise FileNotFoundError('MISSING_REAL_CORPUS_SHARDS: attach prepared dolly15k/oasst1/simplewiki dataset containing DATA_MANIFEST.json')\n",
        "if Path('/kaggle/working').is_dir():\n",
        "    free_gb = shutil.disk_usage('/kaggle/working').free / (1024 ** 3)\n",
        "    assert free_gb >= 2.0, f'Insufficient free disk: {free_gb:.2f} GB < 2.0 GB'\n",
        "cmd = [sys.executable, '-B', '-u', str(RUNTIME_DIR / 'launch23.py'), '--mode', MODE, '--data-root', str(DATA_DIR), '--out', OUTPUT_ROOT, '--tpu-mode', TPU_MODE, '--session-minutes', str(SESSION_MINUTES), '--reserve-minutes', str(RESERVE_MINUTES), '--source', SOURCE_COMMIT]\n",
        "if CYCLES is not None:\n",
        "    cmd.extend(['--cycles', str(CYCLES)])\n",
        "print('LAUNCHING:', ' '.join(cmd))\n",
        "subprocess.check_call(cmd)\n",
    ]

    report_src = [
        "import json\n",
        "from pathlib import Path\n",
        "sum_p = Path(OUTPUT_ROOT) / 'SUMMARY.json'\n",
        "s = json.loads(sum_p.read_text(encoding='utf-8'))\n",
        "print('=== XAVIER 23 SUMMARY ===')\n",
        "print('Mode:', s['mode'], '| Honesty:', s['honesty_tag'], '| Exposure audit:', s['exposure_audit'])\n",
        "print('Stage 2:', s['stage2'])\n",
        "print('Pending queue:', s['pending_queue'])\n",
        "for j in s['jobs']:\n",
        "    es = j['eval_summary']\n",
        "    print(f\"{j['job_id']:24s} | params={j['param_inventory']['unique_trainable_params']:>10,d} | upd={j['successful_updates']} | val_bpb={es['val_bpb']} | p1={es['phase1_acc']} | shift={es['shift_acc']} | ece={es['ece']}\")\n",
        "print('Archives:', s.get('archives'))\n",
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
            "xavier23_accelerator": "tpu_v5e_8",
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
