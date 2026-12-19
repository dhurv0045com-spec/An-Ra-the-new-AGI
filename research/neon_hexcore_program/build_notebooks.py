"""Build 4 offline, source-pinned (< 1 MB) Kaggle 2xT4 notebooks for Generation C."""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import lzma
from pathlib import Path
import subprocess
import zipfile
from typing import Dict, List

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

NOTEBOOKS = (
    (
        "NB1_HEXCORE_MECHANISM_RECONSTRUCTION.ipynb",
        "exp_nb1_mechanisms",
        "NB1: Original Hexcore Discovery Reconstruction",
        "Standalone. Reconstructs exact rational/numeric theorems (CE-1..CE-29), 8-geometry bakeoff, optimizer/CE-25 guard comparison, SQFL/Koopman, repaired Procrustes SG-RBA (CE-24), and Point-7 multi-seed basin analysis.",
    ),
    (
        "NB2_INTERACTIONS_RETENTION_METACOG.ipynb",
        "exp_nb2_interactions",
        "NB2: Mechanism Interactions, Continual DSR & Grounded Metacognition",
        "Standalone. Tests dual/triple mechanism synergies, MemorylessDSR-V2 & LowRankSubspaceDSR on >=95%-competent parents across orthogonal & correlated regimes, and VerifierResidualStopping vs PureInternal (CE-14).",
    ),
    (
        "NB3_COMPLETE_ARCHITECTURES_S3_S9_S20.ipynb",
        "exp_nb3_architectures",
        "NB3: Five Complete Intelligence Architectures (S3, S9, S20) & Y8 Scaling Rescue",
        "Standalone. Runs all 5 distinct architectures on HEX-V3 4-view identifiable benchmarks across dual-T4 GPUs with failure-recovery probes and Hitchhiker Y8 cosine-vs-dot scaling tests.",
    ),
    (
        "NB4_ELENDRIL_GRAFT_AND_SEALED_CONFIRMATION.ipynb",
        "exp_nb4_graft_and_confirm",
        "NB4: Elendril Graft Multi-Seed Replication & Sealed Confirmation",
        "Standalone. Evaluates matched parent, graft_cdce, dense_ctrl, sham_ctrl across fresh seeds with frozen Palantiri causal interventions, McNemar/Bootstrap/Holm stats, and ConfirmLock.",
    ),
)

SOURCE_PREFIXES = (
    "anra_v5/__init__.py",
    "anra_v5/palantiri/",
    "anra_v5/planthir/",
    "anra_v5/elendril/",
    "v5_checkpointing.py",
    "v5_contracts/",
    "v5_data/",
    "v5_evaluation/",
    "v5_model/",
    "v5_objectives/",
    "v5_training/",
    "experiments/__init__.py",
    "experiments/x7/",
    "research/neon_hexcore_program/__init__.py",
    "research/neon_hexcore_program/observatory.py",
    "research/neon_hexcore_program/core/",
    "research/neon_hexcore_program/benchmarks/",
    "research/neon_hexcore_program/architectures/",
    "research/neon_hexcore_program/experiments/",
)


def _git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT)


def _cell(cell_type: str, source: str) -> Dict[str, object]:
    return {
        "cell_type": cell_type,
        "metadata": {},
        "source": source.splitlines(keepends=True),
        **({"execution_count": None, "outputs": []} if cell_type == "code" else {}),
    }


def _collect_pinned_files(commit: str) -> tuple[str, Dict[str, bytes], Dict[str, Dict[str, str]]]:
    rev = _git("rev-parse", f"{commit}^{{commit}}").decode().strip()
    tracked = _git("ls-tree", "-r", "--name-only", rev).decode().splitlines()
    files: Dict[str, bytes] = {}
    manifest: Dict[str, Dict[str, str]] = {}

    for path in sorted(tracked):
        if not path.endswith(".py"):
            continue
        if not path.startswith(SOURCE_PREFIXES):
            continue
        data = _git("show", f"{rev}:{path}")
        files[path] = data
        manifest[path] = {
            "revision": rev,
            "sha256": hashlib.sha256(data).hexdigest(),
            "git_blob": hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest(),
        }

    if not files:
        raise RuntimeError(f"No source files matched prefixes at {rev}")

    # Ensure root package initializers exist cleanly without pulling unrelated directories
    files.setdefault("anra_v5/__init__.py", b"")
    files.setdefault("research/__init__.py", b"")
    manifest["research/__init__.py"] = {
        "revision": rev,
        "sha256": hashlib.sha256(b"").hexdigest(),
        "git_blob": hashlib.sha1(b"blob 0\0").hexdigest(),
    }
    manifest["anra_v5/__init__.py"] = {
        "revision": rev,
        "sha256": hashlib.sha256(files["anra_v5/__init__.py"]).hexdigest(),
        "git_blob": hashlib.sha1(f"blob {len(files['anra_v5/__init__.py'])}\0".encode() + files["anra_v5/__init__.py"]).hexdigest(),
    }
    return rev, files, manifest


def build_notebook(commit: str, module_name: str, title: str, description: str) -> Dict[str, object]:
    rev, files, manifest = _collect_pinned_files(commit)
    files_with_manifest = dict(files)
    files_with_manifest["SOURCE_MANIFEST.json"] = json.dumps({"implementation": rev, "files": manifest}, sort_keys=True).encode()

    raw_zip = io.BytesIO()
    with zipfile.ZipFile(raw_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in sorted(files_with_manifest.items()):
            info = zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, data)
    raw_bytes = raw_zip.getvalue()
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()
    packed = base64.b85encode(lzma.compress(raw_bytes, preset=9)).decode("ascii")

    bootstrap = f"""import base64, hashlib, io, json, lzma, os, pathlib, sys, zipfile
root = pathlib.Path('/kaggle/working/neon_hexcore_src')
payload = lzma.decompress(base64.b85decode({packed!r}))
assert hashlib.sha256(payload).hexdigest() == '{raw_sha}'
root.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    for member in archive.infolist():
        dest = (root / member.filename).resolve()
        if root.resolve() not in dest.parents:
            raise ValueError('Invalid packaged path')
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(archive.read(member))
manifest = json.loads((root / 'SOURCE_MANIFEST.json').read_text())
assert manifest['implementation'] == '{rev}'
for name, meta in manifest['files'].items():
    data = (root / name).read_bytes()
    assert hashlib.sha256(data).hexdigest() == meta['sha256'], name
    assert hashlib.sha1(('blob ' + str(len(data))).encode() + bytes([0]) + data).hexdigest() == meta['git_blob'], name
os.environ['PYTHONPATH'] = os.pathsep.join([str(root), os.environ.get('PYTHONPATH', '')])
print('Verified', len(manifest['files']), 'pinned source files at', manifest['implementation'], flush=True)
"""

    runner = f"""import json, shutil, subprocess, sys, traceback, torch
out_dir = pathlib.Path('/kaggle/working/neon_hexcore_out')
out_dir.mkdir(parents=True, exist_ok=True)
if MODE == 'full' and not torch.cuda.is_available():
    raise RuntimeError(
        "No GPU detected (Accelerator is None). Select Settings -> Accelerator -> GPU T4 x2 in Kaggle for MODE='full', "
        "or set MODE='quick' for a CPU verification run."
    )
if torch.cuda.is_available():
    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    print('Detected GPUs:', gpus, flush=True)
cmd = [sys.executable, '-u', '-m', 'research.neon_hexcore_program.experiments.{module_name}', '--mode', MODE, '--out', str(out_dir)]
if '{module_name}' == 'exp_nb3_architectures':
    cmd.extend(['--minutes', str(BUDGET_MINUTES)])
try:
    subprocess.run(cmd, cwd=root, check=True)
except BaseException as exc:
    (out_dir / 'CRASH_RECEIPT.json').write_text(json.dumps({{'error': repr(exc), 'trace': traceback.format_exc()}}))
    raise
finally:
    bundle = pathlib.Path('/kaggle/working/{module_name}_results.zip')
    if out_dir.exists() and any(out_dir.iterdir()):
        shutil.make_archive(str(bundle.with_suffix('')), 'zip', out_dir)
        print('Mirrored results bundle ->', bundle, flush=True)
"""

    cells = [
        _cell("markdown", f"# {title}\n\n{description}\n\nPinned Git revision: `{rev}`\n"),
        _cell("code", "MODE = 'full'  # 'full' for 2xT4 GPU campaign, 'quick' for fast CPU smoke\nBUDGET_MINUTES = 420\n"),
        _cell("code", bootstrap),
        _cell("code", runner),
        _cell(
            "code",
            f"from IPython.display import FileLink, display\nbundle = pathlib.Path('/kaggle/working/{module_name}_results.zip')\nif bundle.exists(): display(FileLink(str(bundle)))\n",
        ),
    ]
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "cells": cells,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 4 Generation C Kaggle notebooks (< 1 MB each).")
    parser.add_argument("--commit", default="HEAD")
    parser.add_argument("--out-dir", type=Path, default=HERE / "notebooks")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for filename, mod_name, title, desc in NOTEBOOKS:
        nb = build_notebook(args.commit, mod_name, title, desc)
        raw = json.dumps(nb, separators=(",", ":")).encode("utf-8")
        if len(raw) >= 1_048_576:
            raise RuntimeError(f"Notebook {filename} exceeds 1 MB ({len(raw)} bytes)")
        dest = args.out_dir / filename
        dest.write_bytes(raw)
        print(f"Built {dest.name}: {len(raw)} bytes (< 1 MB)", flush=True)


if __name__ == "__main__":
    main()
