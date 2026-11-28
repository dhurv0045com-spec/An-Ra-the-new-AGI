"""Deterministic Kaggle 2xT4 notebook generator for AN-RA V8-X5 (Stage A Qualification + Resumable B1 Release)."""

from __future__ import annotations

import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path

REPO_HTTP_URL = "https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI.git"
DEFAULT_X5_NOTEBOOK_PATH = Path("notebooks/ELENDRIL_V8_X5_KAGGLE_T4X2.ipynb")


def _cell_code(lines: list[str], cell_id: str) -> dict[str, object]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {},
        "outputs": [],
        "source": [line + ("\n" if not line.endswith("\n") else "") for line in lines],
    }


def _cell_md(lines: list[str], cell_id: str) -> dict[str, object]:
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": [line + ("\n" if not line.endswith("\n") else "") for line in lines],
    }


def build_x5_notebook_dict(
    *,
    source_commit: str,
    repo_url: str = REPO_HTTP_URL,
    owner_authorized_default: bool = False,
    session_minutes: int = 300,
    reserve_minutes: int = 30,
) -> dict[str, object]:
    """Build deterministic nbformat v4.5 JSON for AN-RA V8-X5 Stage A + Resumable Stage B1 on Kaggle 2xT4."""
    if len(source_commit) != 40 or any(c not in "0123456789abcdef" for c in source_commit):
        raise ValueError(f"source_commit must be a 40-char lowercase hex SHA, got {source_commit!r}")
    if int(reserve_minutes) < 30:
        reserve_minutes = 30
    auth_literal = "True" if owner_authorized_default else "False"
    cells = [
        _cell_md(
            [
                "# ELENDRIL V8-X5 — Staged Cognitive Mechanism Discovery (Kaggle 2xT4, Stage A + B1 Release)",
                "",
                "Zero-edit Kaggle 2xT4 / T4 notebook executing **AN-RA V8-X5** through **Palantiri Level 7**:",
                f"- **Pinned Source (`SOURCE_SHA`):** `{source_commit}` (`PLANTHIR_BACKEND_MODULES=experiments.x5.module`)",
                "- **Release Scope:** Stage A Instrument Qualification + Resumable 12-fit Stage B1 Factorial (`coverage in {narrow,broad} x exposure in {repeated,fresh} x seeds {7,19,41}` + 2 seed-7 duplicate noise-quant runs). Downstream B1-M/H, B-TWINS, B2, B3, C0–C2, D1/D2 remain gated in the machine-readable ledger until owner authorization.",
                "- **Offline/Online Source Custody:** Automatically attaches verified `/kaggle/input/*x5*source*.zip` if offline, or checks out exact `SOURCE_SHA` from `REPO_URL`.",
            ],
            "x5-title",
        ),
        _cell_code(
            [
                "# Owner safety switch: inspect preflight/cost printout, then set True to authorize GPU training",
                f"OWNER_AUTHORIZED = {auth_literal}",
                "RUN_STAGES = ('B1',)",
                f"SESSION_MINUTES = {int(session_minutes)}",
                f"RESERVE_MINUTES = {int(reserve_minutes)}",
                "USE_ALL_VISIBLE_GPUS = True",
                "AUTO_RESUME_FROM_KAGGLE_INPUT = True",
                f'SOURCE_SHA = "{source_commit}"',
                f'REPO_URL = "{repo_url}"',
            ],
            "x5-config",
        ),
        _cell_code(
            [
                "import os, shutil, subprocess, sys, zipfile",
                "from pathlib import Path",
                "",
                'os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"',
                'os.environ["PYTHONDONTWRITEBYTECODE"] = "1"',
                'os.environ["PYTHONUNBUFFERED"] = "1"',
                'os.environ["OMP_NUM_THREADS"] = "2"',
                'os.environ["MKL_NUM_THREADS"] = "2"',
                'os.environ["PLANTHIR_BACKEND_MODULES"] = "experiments.x5.module"',
                "",
                'WORK_ROOT = Path("/tmp/elendril_x5")',
                'REPO_DIR = WORK_ROOT / "repo"',
                'OUTPUT_DIR = Path("/kaggle/working")',
                "",
                "def _prepare_pinned_source(dest: Path, sha: str) -> str:",
                "    if dest.exists():",
                "        shutil.rmtree(dest)",
                "    dest.mkdir(parents=True, exist_ok=True)",
                "    input_root = Path('/kaggle/input')",
                "    if input_root.is_dir():",
                "        zips = sorted(input_root.rglob('*source*.zip')) + sorted(input_root.rglob(f'*{sha[:8]}*.zip'))",
                "        for zp in zips:",
                "            with zipfile.ZipFile(zp, 'r') as zf:",
                "                zf.extractall(dest)",
                "            if (dest / 'experiments' / 'x5' / 'module.py').is_file():",
                "                return f'offline_zip:{zp}'",
                '    subprocess.run(["git", "-C", str(dest), "init", "-q"], check=True)',
                '    subprocess.run(["git", "-C", str(dest), "remote", "add", "origin", REPO_URL], check=True)',
                "    try:",
                '        subprocess.run(["git", "-C", str(dest), "fetch", "--depth=1", "origin", sha], check=True)',
                "    except subprocess.CalledProcessError:",
                '        subprocess.run(["git", "-C", str(dest), "fetch", "origin", sha], check=True)',
                '    subprocess.run(["git", "-C", str(dest), "checkout", "--detach", sha], check=True)',
                '    head = subprocess.check_output(["git", "-C", str(dest), "rev-parse", "HEAD"], text=True).strip()',
                '    assert head == sha, f"Checkout mismatch: {sha} != {head}"',
                "    return f'git_checkout:{head}'",
                "",
                "src_mode = _prepare_pinned_source(REPO_DIR, SOURCE_SHA)",
                "os.chdir(REPO_DIR)",
                "if str(REPO_DIR) not in sys.path:",
                "    sys.path.insert(0, str(REPO_DIR))",
                "prev_pp = os.environ.get('PYTHONPATH', '')",
                "parts = [p for p in prev_pp.split(os.pathsep) if p] if prev_pp else []",
                "if str(REPO_DIR) not in parts:",
                "    os.environ['PYTHONPATH'] = os.pathsep.join([str(REPO_DIR), *parts]) if parts else str(REPO_DIR)",
                "print('X5 PINNED SOURCE READY:', {'mode': src_mode, 'sha': SOURCE_SHA, 'stages': RUN_STAGES, 'owner_authorized': OWNER_AUTHORIZED})",
            ],
            "x5-checkout",
        ),
        _cell_code(
            [
                "import gc, json, shutil, subprocess, sys, time, torch",
                "from pathlib import Path",
                "from experiments.x5.verify import run_x5_end_to_end_canary, run_x5_resume_and_fault_suite, run_x5_stage_a_qualification",
                "from experiments.x5.plan import build_x5_campaign_ledger, generate_palantiri_feedback_report",
                "from experiments.x5.models import build_x5_model",
                "from experiments.x5.schedule import build_b1_cell_schedule",
                "from experiments.x5.objectives import compute_x5_objective_step, prepack_x5_batches",
                "",
                "gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0",
                "ACTIVE_DEVICES = tuple(f'cuda:{i}' for i in range(gpu_count)) if (USE_ALL_VISIBLE_GPUS and gpu_count >= 2) else (('cuda:0',) if gpu_count >= 1 else ('cpu',))",
                "ledger = build_x5_campaign_ledger(source_commit=SOURCE_SHA, canary=False)",
                "print('X5 LEDGER:', json.dumps({'b1_factorial_jobs': ledger['b1_factorial_job_count'], 'b1_total_jobs': ledger['b1_total_job_count'], 'full_ledger_jobs': ledger['total_ledger_jobs'], 'devices': ACTIVE_DEVICES, 'free_disk_gib': round(shutil.disk_usage('/kaggle/working' if OUTPUT_DIR.is_dir() else '.').free / (1024**3), 2)}, indent=2))",
                "",
                "# 1. Stage A Instrument Qualification + Fault/Resume Suite + Palantiri CLI doctor/calibrate/shield",
                "stage_a = run_x5_stage_a_qualification(canary=False)",
                "assert stage_a['all_passed'], f'Stage A failed: {stage_a}'",
                "fault_rep = run_x5_resume_and_fault_suite(WORK_ROOT / 'fault_suite')",
                "assert fault_rep['all_passed'], f'Fault suite failed: {fault_rep}'",
                "subprocess.run([sys.executable, '-m', 'anra_v5.palantiri', 'doctor'], check=True)",
                "subprocess.run([sys.executable, '-m', 'anra_v5.palantiri', 'calibrate'], check=True)",
                "subprocess.run([sys.executable, '-m', 'anra_v5.palantiri', 'shield'], check=True)",
                "",
                "# 2. End-to-End CPU/GPU Palantiri CLI init -> validate -> run -> verify -> replay canary",
                "can_dir = WORK_ROOT / 'preflight_canary'",
                "can_dir.mkdir(parents=True, exist_ok=True)",
                "spec_p = can_dir / 'x5_canary_spec.json'",
                "subprocess.run([sys.executable, '-m', 'anra_v5.palantiri', 'init', '--backend', 'elendril_x5', '--out', str(spec_p)], check=True)",
                "doc = json.loads(spec_p.read_text(encoding='utf-8'))",
                "doc['source_commit'] = SOURCE_SHA",
                "spec_p.write_text(json.dumps(doc, indent=2) + '\\n', encoding='utf-8')",
                "subprocess.run([sys.executable, '-m', 'anra_v5.palantiri', 'validate', '--spec', str(spec_p), '--canary'], check=True)",
                "can_dev = 'cuda:0' if gpu_count >= 1 else 'cpu'",
                "subprocess.run([sys.executable, '-m', 'anra_v5.palantiri', 'run', '--spec', str(spec_p), '--work-root', str(can_dir / 'run'), '--canary', '--device', can_dev], check=True)",
                "subprocess.run([sys.executable, '-m', 'anra_v5.palantiri', 'verify-bundle', '--bundle-dir', str(can_dir / 'run' / 'result_bundle'), '--expected-source-commit', SOURCE_SHA], check=True)",
                "subprocess.run([sys.executable, '-m', 'anra_v5.palantiri', 'replay-bundle', '--bundle-dir', str(can_dir / 'run' / 'result_bundle'), '--expected-source-commit', SOURCE_SHA, '--device', can_dev, '--output', str(can_dir / 'REPLAY_RECEIPT.json')], check=True)",
                "e2e_can = run_x5_end_to_end_canary(WORK_ROOT / 'e2e_canary', source_commit=SOURCE_SHA)",
                "assert e2e_can['passed'], f'End-to-end canary failed: {e2e_can}'",
                "",
                "# 3. Per-device S20 timing profile when CUDA available",
                "MEASURED_SEC_PER_UPDATE = 0.25",
                "if gpu_count >= 1:",
                "    dev = torch.device('cuda:0')",
                "    pm = build_x5_model('R-Ref', 'S20', seed=7).to(dev)",
                "    popt = torch.optim.AdamW(pm.parameters(), lr=1e-4)",
                "    pscaler = torch.amp.GradScaler('cuda', enabled=True)",
                "    psched = build_b1_cell_schedule(coverage='narrow', exposure='repeated', init_seed=7, steps=4, batch_size=16, repeated_parent_groups=16)",
                "    pbatches = prepack_x5_batches(psched, max_length=pm.max_ctx, device='cuda:0')",
                "    compute_x5_objective_step(pm, popt, pbatches[0], objective='B1-PureCE', use_amp=True, scaler=pscaler)",
                "    torch.cuda.synchronize(dev)",
                "    t0 = time.perf_counter()",
                "    for ui in range(3):",
                "        compute_x5_objective_step(pm, popt, pbatches[ui % len(pbatches)], objective='B1-PureCE', use_amp=True, scaler=pscaler)",
                "    torch.cuda.synchronize(dev)",
                "    MEASURED_SEC_PER_UPDATE = max(0.05, (time.perf_counter() - t0) / 3.0)",
                "    del pm, popt, pscaler, pbatches",
                "    gc.collect(); torch.cuda.empty_cache()",
                "print('X5 PREFLIGHT PASSED. Measured sec/update:', round(MEASURED_SEC_PER_UPDATE, 4))",
            ],
            "x5-preflight",
        ),
        _cell_code(
            [
                "from pathlib import Path",
                "from anra_v5.palantiri import dump_json_safe, mirror_to_working_dir",
                "from experiments.x5.plan import run_x5_campaign",
                "",
                "if not OWNER_AUTHORIZED:",
                "    print('STOPPED BEFORE GPU TRAINING: Inspect preflight output above, then set OWNER_AUTHORIZED = True to launch Stage B1.')",
                "else:",
                "    camp_work = WORK_ROOT / 'campaign_work'",
                "    camp_export = WORK_ROOT / 'campaign_exports'",
                "    camp_work.mkdir(parents=True, exist_ok=True)",
                "    camp_export.mkdir(parents=True, exist_ok=True)",
                "    resume_in = None",
                "    if AUTO_RESUME_FROM_KAGGLE_INPUT and Path('/kaggle/input').is_dir():",
                "        cands = sorted(Path('/kaggle/input').rglob('*ELENDRIL_V8_X5*.zip'))",
                "        if cands:",
                "            resume_in = [str(p) for p in cands]",
                "    try:",
                "        res = run_x5_campaign(",
                "            work_dir=camp_work,",
                "            export_dir=camp_export,",
                "            source_commit=SOURCE_SHA,",
                "            devices=ACTIVE_DEVICES,",
                "            stages=RUN_STAGES,",
                "            session_minutes=float(SESSION_MINUTES),",
                "            reserve_minutes=float(RESERVE_MINUTES),",
                "            canary=False,",
                "            resume_input=resume_in,",
                "            measured_seconds_per_update=float(MEASURED_SEC_PER_UPDATE),",
                "            include_downstream_ledger=True,",
                "            owner_unlocked_stages=RUN_STAGES,",
                "        )",
                "        print('X5 CAMPAIGN STATUS:', dump_json_safe({k: res.get(k) for k in ('status', 'stage_a_passed', 'completed_jobs', 'total_selected_jobs', 'total_full_ledger_jobs', 'confirm_lock')}))",
                "    except BaseException as _exc:",
                "        (camp_work / 'CRASH_RECEIPT.json').write_text(dump_json_safe({'status': 'INTERRUPTED' if isinstance(_exc, KeyboardInterrupt) else 'FAILED', 'error': f'{type(_exc).__name__}: {_exc}'}), encoding='utf-8')",
                "        raise",
                "    finally:",
                "        if OUTPUT_DIR.is_dir():",
                "            salvage = [p for p in sorted(camp_export.glob('*.zip')) + sorted(camp_export.glob('*.sha256')) + sorted(camp_export.glob('*.json')) + sorted(camp_work.glob('*.json')) if p.is_file()]",
                "            salvage += [p for p in (camp_work / 'RESULTS.md', camp_work / 'X5_CAMPAIGN_SUMMARY.json', camp_work / 'CRASH_RECEIPT.json') if p.is_file()]",
                "            if salvage:",
                "                mirror_to_working_dir(list(dict.fromkeys(salvage)), OUTPUT_DIR)",
            ],
            "x5-run",
        ),
        _cell_code(
            [
                "from pathlib import Path",
                "try:",
                "    from IPython.display import FileLink, display",
                "except Exception:",
                "    FileLink = None",
                "wdir = Path('/kaggle/working') if Path('/kaggle/working').is_dir() else Path('.')",
                "for pat in ('*.zip', '*.sha256', '*X5*.json', 'RESULTS.md'):",
                "    for p in sorted(wdir.glob(pat)):",
                "        if FileLink is not None:",
                "            display(FileLink(str(p)))",
                "        else:",
                "            print('ARTIFACT:', p)",
            ],
            "x5-artifacts",
        ),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "anra_v8_x5_source_commit": source_commit,
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build/verify pinned AN-RA V8-X5 Kaggle 2xT4 notebook")
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--out", default=str(DEFAULT_X5_NOTEBOOK_PATH))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)

    nb = build_x5_notebook_dict(source_commit=args.source_commit)
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
    raw = (json.dumps(nb, indent=2, sort_keys=True) + "\n").encode("utf-8")
    out_p = Path(args.out)
    if args.check:
        if not out_p.is_file():
            raise FileNotFoundError(f"Notebook not found: {out_p}")
        existing = out_p.read_bytes()
        if existing != raw:
            raise RuntimeError(f"Notebook byte mismatch for {out_p}")
        print(json.dumps({"status": "NOTEBOOK_VERIFIED", "path": str(out_p), "sha256": sha256(raw).hexdigest(), "bytes": len(raw)}, indent=2))
        return 0
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_bytes(raw)
    print(json.dumps({"status": "NOTEBOOK_WRITTEN", "path": str(out_p), "sha256": sha256(raw).hexdigest(), "bytes": len(raw)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
