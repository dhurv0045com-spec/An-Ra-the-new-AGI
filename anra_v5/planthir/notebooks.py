"""Level-8 pinned Kaggle 2xT4 notebook generator (preflight-before-launch & zero-copy mirror) & verifier."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import shlex
import subprocess
from typing import Any, Mapping, Sequence

from .archives import win_long_path


def verify_commit_pushed_to_remote(
    source_commit: str,
    *,
    repo_root: Path | str | None = None,
) -> dict[str, Any]:
    """Check whether `source_commit` is reachable from any `origin/*` remote tracking branch."""

    cwd = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    try:
        probe = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=False,
        )
        if probe.returncode != 0 or probe.stdout.strip().lower() != "true":
            return {
                "checked": False,
                "pushed": None,
                "source_commit": str(source_commit),
                "remote_branches": [],
                "reason": "NOT_A_GIT_REPO",
            }
        res = subprocess.run(
            ["git", "branch", "-r", "--contains", str(source_commit)],
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=False,
        )
        branches = [line.strip() for line in res.stdout.splitlines() if line.strip()]
        pushed = res.returncode == 0 and len(branches) > 0
        return {
            "checked": True,
            "pushed": pushed,
            "source_commit": str(source_commit),
            "remote_branches": branches,
            "reason": None if pushed else "UNPUSHED_SOURCE_COMMIT",
        }
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "checked": False,
            "pushed": None,
            "source_commit": str(source_commit),
            "remote_branches": [],
            "reason": str(exc),
        }


def _launch_and_mirror_lines(
    *,
    indent: str,
    cmd_args: list[str],
    input_names: list[str],
    mirror_outputs_to_working: bool,
    export_globs: list[str],
    use_globals_fallback: bool,
    output_root: str | None = None,
) -> list[str]:
    pad = indent
    if use_globals_fallback:
        lines = [
            f"{pad}env_map = dict(globals().get('run_env') or os.environ)\n",
            f"{pad}env_map.setdefault('PYTHONHASHSEED', '0')\n",
            f"{pad}env_map.setdefault('OMP_NUM_THREADS', '1')\n",
            f"{pad}env_map.setdefault('MKL_NUM_THREADS', '1')\n",
            f"{pad}env_map.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')\n",
            f"{pad}if os.environ.get('PLANTHIR_BACKEND_MODULES'):\n",
            f"{pad}    env_map['PLANTHIR_BACKEND_MODULES'] = os.environ['PLANTHIR_BACKEND_MODULES']\n",
            f"{pad}env_map['PLANTHIR_CAMPAIGN_MODE'] = str(globals().get('CAMPAIGN_MODE', 'FULL'))\n",
            f"{pad}env_map['PLANTHIR_SESSION_MINUTES'] = str(globals().get('SESSION_MINUTES', 300))\n",
            f"{pad}if globals().get('RESUME_INPUT') is not None:\n",
            f"{pad}    env_map['PLANTHIR_RESUME_INPUT'] = str(globals()['RESUME_INPUT'])\n",
            f"{pad}disc_inputs = globals().get('DISCOVER_INPUTS', {input_names!r})\n",
            f"{pad}_raw_launch_cmd = list(globals().get('LAUNCH_CMD', {cmd_args!r}))\n",
            f"{pad}launch_cmd = [sys.executable, *_raw_launch_cmd[1:]] if _raw_launch_cmd and str(_raw_launch_cmd[0]) in ('python', 'python3') else _raw_launch_cmd\n",
            f"{pad}mirror_work = globals().get('MIRROR_WORKING', {bool(mirror_outputs_to_working)!r})\n",
            f"{pad}exp_globs = globals().get('EXPORT_GLOBS', {export_globs!r})\n",
            f"{pad}out_root_cfg = globals().get('OUTPUT_ROOT', {output_root!r})\n",
        ]
    else:
        lines = [
            f"{pad}env_map = run_env\n",
            f"{pad}if os.environ.get('PLANTHIR_BACKEND_MODULES'):\n",
            f"{pad}    env_map['PLANTHIR_BACKEND_MODULES'] = os.environ['PLANTHIR_BACKEND_MODULES']\n",
            f"{pad}disc_inputs = DISCOVER_INPUTS\n",
            f"{pad}_raw_launch_cmd = list(LAUNCH_CMD)\n",
            f"{pad}launch_cmd = [sys.executable, *_raw_launch_cmd[1:]] if _raw_launch_cmd and str(_raw_launch_cmd[0]) in ('python', 'python3') else _raw_launch_cmd\n",
            f"{pad}mirror_work = MIRROR_WORKING\n",
            f"{pad}exp_globs = EXPORT_GLOBS\n",
            f"{pad}out_root_cfg = OUTPUT_ROOT\n",
        ]
    lines.extend(
        [
            f"{pad}if disc_inputs and Path('/kaggle/input').is_dir():\n",
            f"{pad}    for name in disc_inputs:\n",
            f"{pad}        found = sorted(Path('/kaggle/input').rglob(name))\n",
            f"{pad}        print('KAGGLE_INPUT', name, [str(p) for p in found])\n",
            f"{pad}try:\n",
            f"{pad}    subprocess.check_call(launch_cmd, env=env_map)\n",
            f"{pad}except BaseException as _exc:\n",
            f"{pad}    import json as _json\n",
            f"{pad}    Path('CRASH_RECEIPT.json').write_text(_json.dumps({{'schema': 'anra-planthir-crash-receipt-v1', 'error_type': type(_exc).__name__, 'error': str(_exc), 'launch_cmd': list(launch_cmd)}}, indent=2, sort_keys=True) + '\\n', encoding='utf-8')\n",
            f"{pad}    raise\n",
            f"{pad}finally:\n",
            f"{pad}    if mirror_work and Path('/kaggle/working').is_dir():\n",
            f"{pad}        _search_roots = [Path('.')] + ([Path(out_root_cfg)] if out_root_cfg else [])\n",
            f"{pad}        _mirror_pats = list(dict.fromkeys([*exp_globs, '*.log', 'CRASH_RECEIPT.json', 'REGISTERED_PLAN_STATUS.json', 'CAMPAIGN_STATUS.json', 'JOB_RECEIPTS.json', 'PENDING_QUEUE.json', 'PARTIAL_JOB_STATES.json', 'CALIBRATED_BUDGET_LOCK.json', 'SESSION_MANIFEST.json', 'AGI_DISCOVERY_SYNTHESIS.md', 'IVIL_MULTISEED.json', 'IVIL_MULTISEED.md', 'TIMING_BREAKDOWN.json', 'SCIENTIFIC_OBLIGATIONS.json', 'CONFIRMATION_REPORT.json', 'RECOVERY_LOG.jsonl', 'TPU_U0000_GATE_RECEIPT.json', 'TPU_SWEEP_RECEIPT.json', 'GAUNTLET_GPU_SCORECARD.md', 'GAUNTLET_GPU_SCORECARD.json', 'GAUNTLET_LEADERBOARD.jsonl', 'FULL_ZIP_BINARY_AUDIT.json', 'REPLICATION_ACCOUNTING.json']))\n",
            f"{pad}        for _sroot in _search_roots:\n",
            f"{pad}            if not _sroot.exists():\n",
            f"{pad}                continue\n",
            f"{pad}            for pat in _mirror_pats:\n",
            f"{pad}                for p in sorted(_sroot.glob(pat)):\n",
            f"{pad}                    if p.is_file():\n",
            f"{pad}                        dst = Path('/kaggle/working') / p.name\n",
            f"{pad}                        if p.resolve() != dst.resolve():\n",
            f"{pad}                            if dst.exists():\n",
            f"{pad}                                dst.unlink()\n",
            f"{pad}                            try:\n",
            f"{pad}                                os.link(p, dst)\n",
            f"{pad}                            except OSError:\n",
            f"{pad}                                shutil.copy2(p, dst)\n",
        ]
    )
    return lines


def build_pinned_kaggle_notebook(
    *,
    source_commit: str,
    title: str,
    launch_command: Sequence[str] | str,
    owner_authorized: bool = True,
    repo_url: str | None = None,
    repo_dir: str = "repo",
    campaign_mode: str = "FULL",
    session_minutes: int = 300,
    resume_input: str | None = None,
    inventory_command: Sequence[str] | str | None = None,
    discover_kaggle_inputs: Sequence[str] = (),
    mirror_outputs_to_working: bool = False,
    extra_pinned_repos: Mapping[str, Mapping[str, str]] | None = None,
    preflight_canary_backend: str | None = None,
    preflight_commands: Sequence[Sequence[str] | str] = (),
    require_dual_gpu: bool = False,
    working_export_globs: Sequence[str] = ("*.zip", "*.sha256", "FINAL_STATUS.json"),
    emit_file_links: bool = False,
    backend_modules: Sequence[str] = (),
    preflight_cuda_canary: bool = False,
    output_root: str | None = None,
    branch_name: str | None = None,
    pilot_only: bool | None = None,
    export_only: bool | None = None,
    prior_selection: str | None = None,
    resume_input_root: str | None = None,
    verify_remote: bool = False,
    kaggle_accelerator: str = "gpu",
    kaggle_internet: bool = True,
    notebook_stamp: str | None = None,
) -> dict[str, Any]:
    """Generate a deterministic, pinned Kaggle 2xT4 `.ipynb` executing preflight gates BEFORE launch."""

    remote_check: dict[str, Any] | None = None
    if verify_remote:
        remote_check = verify_commit_pushed_to_remote(source_commit)
        if remote_check["checked"] and not remote_check["pushed"]:
            raise ValueError(
                f"UNPUSHED_SOURCE_COMMIT: commit {source_commit} is not reachable from any remote branch; "
                "push before handing over Kaggle notebook."
            )
    stamp = str(notebook_stamp or f"palantiri-{source_commit[:8]}")

    cmd_args = list(shlex.split(launch_command)) if isinstance(launch_command, str) else [str(x) for x in launch_command]
    inv_args = (
        list(shlex.split(inventory_command))
        if isinstance(inventory_command, str)
        else ([str(x) for x in inventory_command] if inventory_command is not None else None)
    )
    preflight_cmds = [
        list(shlex.split(cmd)) if isinstance(cmd, str) else [str(x) for x in cmd]
        for cmd in preflight_commands
    ]
    auth_val = "True" if owner_authorized else "False"
    input_names = [str(x) for x in discover_kaggle_inputs]
    export_globs = [str(x) for x in working_export_globs]
    backend_mods = [str(x) for x in backend_modules]
    has_gate_cell = bool(
        require_dual_gpu or preflight_canary_backend or backend_mods or preflight_cmds or preflight_cuda_canary
    )

    if branch_name is not None:
        clone_cmd = (
            f"subprocess.check_call(['git', 'clone', '--depth', '1', '--single-branch', "
            f"'--branch', {str(branch_name)!r}, '--no-checkout', REPO_URL, str(rp)])\n"
        )
    else:
        clone_cmd = "subprocess.check_call(['git', 'clone', '--no-checkout', REPO_URL, str(rp)])\n"

    knob_header: list[str] = []
    knob_env: list[str] = []
    if pilot_only is not None:
        knob_header.append(f"PILOT_ONLY = {bool(pilot_only)!r}\n")
        knob_env.append("run_env['PLANTHIR_PILOT_ONLY'] = '1' if PILOT_ONLY else '0'\n")
    if export_only is not None:
        knob_header.append(f"EXPORT_ONLY = {bool(export_only)!r}\n")
        knob_env.append("run_env['PLANTHIR_EXPORT_ONLY'] = '1' if EXPORT_ONLY else '0'\n")
    if prior_selection is not None:
        knob_header.append(f"PRIOR_SELECTION = {prior_selection!r}\n")
        knob_env.append("if PRIOR_SELECTION is not None:\n")
        knob_env.append("    run_env['PLANTHIR_PRIOR_SELECTION'] = str(PRIOR_SELECTION)\n")
    if resume_input_root is not None:
        knob_header.append(f"RESUME_INPUT_ROOT = {resume_input_root!r}\n")
        knob_env.append("if RESUME_INPUT_ROOT is not None:\n")
        knob_env.append("    run_env['PLANTHIR_RESUME_INPUT_ROOT'] = str(RESUME_INPUT_ROOT)\n")

    code_lines = [
        f"SOURCE_SHA = {source_commit!r}\n",
        f"NOTEBOOK_STAMP = {stamp!r}\n",
        "print('NOTEBOOK_STAMP:', NOTEBOOK_STAMP, 'SOURCE_SHA:', SOURCE_SHA)\n",
        f"OWNER_AUTHORIZED = {auth_val}\n",
        f"REPO_URL = {repo_url!r}\n",
        f"REPO_DIR = {str(repo_dir)!r}\n",
        f"CAMPAIGN_MODE = {str(campaign_mode)!r}\n",
        f"SESSION_MINUTES = {int(session_minutes)!r}\n",
        f"RESUME_INPUT = {resume_input!r}\n",
        *knob_header,
        f"DISCOVER_INPUTS = {input_names!r}\n",
        f"MIRROR_WORKING = {bool(mirror_outputs_to_working)!r}\n",
        f"OUTPUT_ROOT = {output_root!r}\n",
        f"EXPORT_GLOBS = {export_globs!r}\n",
        f"BACKEND_MODULES = {backend_mods!r}\n",
        f"INVENTORY_CMD = {inv_args!r}\n",
        f"LAUNCH_CMD = {cmd_args!r}\n",
        "from pathlib import Path\n",
        "import os, shutil, subprocess, sys\n",
        "os.environ.setdefault('PYTHONHASHSEED', '0')\n",
        "os.environ.setdefault('OMP_NUM_THREADS', '1')\n",
        "os.environ.setdefault('MKL_NUM_THREADS', '1')\n",
        "os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')\n",
        "if REPO_URL:\n",
        "    rp = Path(REPO_DIR)\n",
        "    if not (rp / '.git').exists():\n",
        f"        {clone_cmd}",
        "    if subprocess.run(['git', 'fetch', '--depth', '1', 'origin', SOURCE_SHA], cwd=str(rp)).returncode != 0:\n",
        "        subprocess.check_call(['git', 'fetch', 'origin'], cwd=str(rp))\n",
        "    subprocess.check_call(['git', 'checkout', '--detach', SOURCE_SHA], cwd=str(rp))\n",
        "    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=str(rp), text=True).strip()\n",
        "    assert head == SOURCE_SHA, f'HEAD mismatch: {head} != {SOURCE_SHA}'\n",
        "    os.chdir(str(rp))\n",
        "    if str(Path.cwd()) not in sys.path:\n",
        "        sys.path.insert(0, str(Path.cwd()))\n",
        "if BACKEND_MODULES:\n",
        "    _existing_bm = [x.strip() for x in os.environ.get('PLANTHIR_BACKEND_MODULES', '').split(',') if x.strip()]\n",
        "    os.environ['PLANTHIR_BACKEND_MODULES'] = ','.join(dict.fromkeys([*_existing_bm, *BACKEND_MODULES]))\n",
        "run_env = dict(os.environ)\n",
        "run_env['PLANTHIR_CAMPAIGN_MODE'] = str(CAMPAIGN_MODE)\n",
        "run_env['PLANTHIR_SESSION_MINUTES'] = str(SESSION_MINUTES)\n",
        "if RESUME_INPUT is not None:\n",
        "    run_env['PLANTHIR_RESUME_INPUT'] = str(RESUME_INPUT)\n",
        *knob_env,
        "if not OWNER_AUTHORIZED:\n",
        "    print('NOT LAUNCHED: set OWNER_AUTHORIZED = True before running GPU launch.')\n",
        "    if INVENTORY_CMD:\n",
        "        _inv_cmd = [sys.executable, *INVENTORY_CMD[1:]] if str(INVENTORY_CMD[0]) in ('python', 'python3') else list(INVENTORY_CMD)\n",
        "        subprocess.check_call(_inv_cmd, env=run_env)\n",
        "else:\n",
        "    if not REPO_URL:\n",
        "        subprocess.check_call(['git', 'checkout', SOURCE_SHA])\n",
    ]
    if has_gate_cell:
        code_lines.append("    print('CHECKOUT_READY: proceeding to Preflight Gate & Authorized Launch cell.')\n")
    else:
        code_lines.extend(
            _launch_and_mirror_lines(
                indent="    ",
                cmd_args=cmd_args,
                input_names=input_names,
                mirror_outputs_to_working=mirror_outputs_to_working,
                export_globs=export_globs,
                use_globals_fallback=False,
                output_root=output_root,
            )
        )

    cells: list[dict[str, Any]] = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                f"# {title}\n",
                f"Pinned commit: `{source_commit}` | Stamp: `{stamp}`\n",
                "Kaggle Save Version: confirm Accelerator & Internet in the Save dialog before committing.\n",
            ],
        },
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": code_lines},
    ]
    if extra_pinned_repos:
        repo_items = sorted((str(k), dict(v)) for k, v in extra_pinned_repos.items())
        extra_lines = [
            f"EXTRA_PINNED_REPOS = {repo_items!r}\n",
            "import subprocess\n",
            "from pathlib import Path\n",
            "for name, cfg in EXTRA_PINNED_REPOS:\n",
            "    dest = Path(cfg.get('dest', f'./pinned_{name}'))\n",
            "    if not dest.exists():\n",
            "        subprocess.check_call(['git', 'clone', cfg['repo_url'], str(dest)])\n",
            "    subprocess.check_call(['git', 'checkout', cfg['commit']], cwd=str(dest))\n",
            "    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=str(dest), text=True).strip()\n",
            "    assert head == cfg['commit'], f'{name} HEAD mismatch: {head}'\n",
        ]
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": extra_lines})

    if has_gate_cell:
        gate_lines = [
            f"REQUIRE_DUAL_GPU = {bool(require_dual_gpu)!r}\n",
            f"PREFLIGHT_BACKEND = {preflight_canary_backend!r}\n",
            f"PREFLIGHT_CUDA_CANARY = {bool(preflight_cuda_canary)!r}\n",
            f"BACKEND_MODULES = {backend_mods!r}\n",
            f"PREFLIGHT_COMMANDS = {preflight_cmds!r}\n",
            "import os, shutil, subprocess, sys, torch\n",
            "from pathlib import Path\n",
            "if BACKEND_MODULES:\n",
            "    _existing_bm = [x.strip() for x in os.environ.get('PLANTHIR_BACKEND_MODULES', '').split(',') if x.strip()]\n",
            "    os.environ['PLANTHIR_BACKEND_MODULES'] = ','.join(dict.fromkeys([*_existing_bm, *BACKEND_MODULES]))\n",
            "if REQUIRE_DUAL_GPU and globals().get('OWNER_AUTHORIZED', False):\n",
            "    assert torch.cuda.device_count() >= 2, f'Expected >=2 GPUs, found {torch.cuda.device_count()}'\n",
            "elif REQUIRE_DUAL_GPU:\n",
            "    print(f'DRY-RUN (OWNER_AUTHORIZED=False): skipping dual-GPU assertion (visible GPUs={torch.cuda.device_count()})')\n",
            "subprocess.check_call([sys.executable, '-m', 'anra_v5.palantiri', 'doctor'])\n",
            "for pf_cmd in PREFLIGHT_COMMANDS:\n",
            "    _pf_args = list(pf_cmd)\n",
            "    if _pf_args and str(_pf_args[0]) in ('python', 'python3'):\n",
            "        _pf_args[0] = sys.executable\n",
            "    subprocess.check_call(_pf_args)\n",
            "if PREFLIGHT_BACKEND:\n",
            "    cdir = Path('work/preflight_canary')\n",
            "    cdir.mkdir(parents=True, exist_ok=True)\n",
            "    spec_p = cdir / 'spec.json'\n",
            "    subprocess.check_call([sys.executable, '-m', 'anra_v5.palantiri', 'init', '--backend', PREFLIGHT_BACKEND, '--out', str(spec_p)])\n",
            "    subprocess.check_call([sys.executable, '-m', 'anra_v5.palantiri', 'validate', '--spec', str(spec_p), '--canary'])\n",
            "    subprocess.check_call([sys.executable, '-m', 'anra_v5.palantiri', 'run', '--spec', str(spec_p), '--work-root', str(cdir / 'cpu'), '--canary', '--device', 'cpu'])\n",
            "    subprocess.check_call([sys.executable, '-m', 'anra_v5.palantiri', 'verify-bundle', '--bundle-dir', str(cdir / 'cpu' / 'result_bundle')])\n",
            "    subprocess.check_call([sys.executable, '-m', 'anra_v5.palantiri', 'replay-bundle', '--bundle-dir', str(cdir / 'cpu' / 'result_bundle'), '--output', str(cdir / 'REPLAY_RECEIPT.json')])\n",
            "    if PREFLIGHT_CUDA_CANARY and globals().get('OWNER_AUTHORIZED', False) and torch.cuda.is_available():\n",
            "        subprocess.check_call([sys.executable, '-m', 'anra_v5.palantiri', 'run', '--spec', str(spec_p), '--work-root', str(cdir / 'cuda'), '--canary', '--device', 'cuda:0'])\n",
            "if globals().get('OWNER_AUTHORIZED', False):\n",
        ]
        gate_lines.extend(
            _launch_and_mirror_lines(
                indent="    ",
                cmd_args=cmd_args,
                input_names=input_names,
                mirror_outputs_to_working=mirror_outputs_to_working,
                export_globs=export_globs,
                use_globals_fallback=True,
                output_root=output_root,
            )
        )
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": gate_lines})

    if emit_file_links:
        link_lines = [
            f"LINK_GLOBS = {export_globs!r}\n",
            "from pathlib import Path\n",
            "try:\n",
            "    from IPython.display import FileLink, display\n",
            "except Exception:\n",
            "    FileLink = None\n",
            "wdir = Path('/kaggle/working') if Path('/kaggle/working').is_dir() else Path('.')\n",
            "for pat in LINK_GLOBS:\n",
            "    for f in sorted(wdir.glob(pat)):\n",
            "        if FileLink is not None:\n",
            "            display(FileLink(str(f)))\n",
            "        else:\n",
            "            print('ARTIFACT:', f)\n",
        ]
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": link_lines})

    is_gpu = str(kaggle_accelerator).strip().lower() in ("gpu", "gpu_t4x2", "t4x2", "gpu t4 x2")
    meta_out: dict[str, Any] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        "kaggle": {
            "accelerator": str(kaggle_accelerator),
            "isInternetEnabled": bool(kaggle_internet),
            "isGpuEnabled": is_gpu,
        },
        "planthir_source_commit": source_commit,
        "planthir_notebook_stamp": stamp,
    }
    if remote_check is not None:
        meta_out["planthir_remote_push_verified"] = remote_check["pushed"]
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": meta_out,
        "cells": cells,
    }


def serialize_pinned_notebook(notebook: Mapping[str, Any]) -> bytes:
    """Serialize a pinned notebook dictionary deterministically to UTF-8 JSON bytes."""

    return (json.dumps(notebook, indent=2, sort_keys=True) + "\n").encode("utf-8")


def verify_pinned_notebook_bytes(
    notebook_path: Path | str,
    expected_notebook: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify a saved `.ipynb` file against an expected `build_pinned_kaggle_notebook` payload."""

    np = Path(notebook_path)
    lp = win_long_path(np)
    if not lp.is_file():
        raise FileNotFoundError(f"notebook file not found: {np}")
    actual_bytes = lp.read_bytes()
    expected_bytes = serialize_pinned_notebook(expected_notebook)
    actual_sha = sha256(actual_bytes).hexdigest()
    expected_sha = sha256(expected_bytes).hexdigest()
    try:
        actual_parsed = json.loads(actual_bytes.decode("utf-8"))
    except Exception:
        actual_parsed = None
    return {
        "schema": "anra-planthir-notebook-verify-v1",
        "match": actual_bytes == expected_bytes,
        "parsed_match": actual_parsed == dict(expected_notebook),
        "actual_sha256": actual_sha,
        "expected_sha256": expected_sha,
        "byte_size": len(actual_bytes),
        "notebook_path": str(np),
    }


def build_pinned_kaggle_tpu_notebook(
    *,
    source_commit: str,
    title: str,
    launch_command: Sequence[str] | str,
    owner_authorized: bool = True,
    repo_url: str | None = None,
    repo_dir: str = "repo",
    campaign_mode: str = "FULL",
    tpu_mode: str = "sweep_8way",
    session_minutes: int = 540,
    xla_cache_dir: str = "/tmp/xla_cache",
    resume_input: str | None = None,
    require_tpu_v5e8: bool = True,
    strict_hygiene: bool = False,
    preflight_commands: Sequence[Sequence[str] | str] = (),
    hygiene_audit_files: Sequence[str] = (),
    discover_kaggle_inputs: Sequence[str] = (),
    mirror_outputs_to_working: bool = True,
    working_export_globs: Sequence[str] = (
        "*.zip",
        "*.sha256",
        "FINAL_STATUS.json",
        "PENDING_QUEUE.json",
        "RECOVERY_LOG.jsonl",
        "TPU_U0000_GATE_RECEIPT.json",
        "TPU_SWEEP_RECEIPT.json",
        "GAUNTLET_GPU_SCORECARD.md",
        "GAUNTLET_GPU_SCORECARD.json",
        "GAUNTLET_LEADERBOARD.jsonl",
        "FULL_ZIP_BINARY_AUDIT.json",
        "REPLICATION_ACCOUNTING.json",
    ),
    emit_file_links: bool = True,
    backend_modules: Sequence[str] = (),
    output_root: str | None = None,
    notebook_stamp: str | None = None,
) -> dict[str, Any]:
    """Generate a deterministic, pinned Kaggle TPU v5e-8 `.ipynb` executing XLA hygiene, GAUNTLET, and preflight gates before launch."""

    stamp = str(notebook_stamp or f"palantiri-tpu-{source_commit[:8]}")

    cmd_args = list(shlex.split(launch_command)) if isinstance(launch_command, str) else [str(x) for x in launch_command]
    preflight_cmds = [
        list(shlex.split(cmd)) if isinstance(cmd, str) else [str(x) for x in cmd]
        for cmd in preflight_commands
    ]
    auth_val = "True" if owner_authorized else "False"
    input_names = [str(x) for x in discover_kaggle_inputs]
    export_globs = [str(x) for x in working_export_globs]
    backend_mods = [str(x) for x in backend_modules]
    audit_files = [str(x) for x in hygiene_audit_files]
    tpu_mode_norm = str(tpu_mode).strip().lower()
    if tpu_mode_norm not in ("sweep_8way", "spmd_8chip"):
        raise ValueError(f"unsupported tpu_mode {tpu_mode!r}; expected 'sweep_8way' or 'spmd_8chip'")

    code_lines = [
        f"SOURCE_SHA = {source_commit!r}\n",
        f"NOTEBOOK_STAMP = {stamp!r}\n",
        "print('NOTEBOOK_STAMP:', NOTEBOOK_STAMP, 'SOURCE_SHA:', SOURCE_SHA)\n",
        f"OWNER_AUTHORIZED = {auth_val}\n",
        f"REPO_URL = {repo_url!r}\n",
        f"REPO_DIR = {str(repo_dir)!r}\n",
        f"CAMPAIGN_MODE = {str(campaign_mode)!r}\n",
        f"TPU_MODE = {tpu_mode_norm!r}\n",
        f"SESSION_MINUTES = {int(session_minutes)!r}\n",
        f"XLA_CACHE_DIR = {str(xla_cache_dir)!r}\n",
        f"RESUME_INPUT = {resume_input!r}\n",
        f"DISCOVER_INPUTS = {input_names!r}\n",
        f"MIRROR_WORKING = {bool(mirror_outputs_to_working)!r}\n",
        f"OUTPUT_ROOT = {output_root!r}\n",
        f"EXPORT_GLOBS = {export_globs!r}\n",
        f"BACKEND_MODULES = {backend_mods!r}\n",
        f"HYGIENE_AUDIT_FILES = {audit_files!r}\n",
        f"PREFLIGHT_COMMANDS = {preflight_cmds!r}\n",
        f"LAUNCH_CMD = {cmd_args!r}\n",
        f"REQUIRE_TPU_V5E8 = {bool(require_tpu_v5e8)!r}\n",
        "from pathlib import Path\n",
        "import os, shutil, subprocess, sys\n",
        "os.environ.setdefault('PJRT_DEVICE', 'TPU')\n",
        "os.environ.setdefault('XLA_PERSISTENT_CACHE_PATH', str(XLA_CACHE_DIR))\n",
        "os.environ.setdefault('PYTHONHASHSEED', '0')\n",
        "os.environ.setdefault('OMP_NUM_THREADS', '1')\n",
        "os.environ.setdefault('MKL_NUM_THREADS', '1')\n",
        "os.environ['PLANTHIR_TPU_MODE'] = str(TPU_MODE)\n",
        "os.environ['PLANTHIR_CAMPAIGN_MODE'] = str(CAMPAIGN_MODE)\n",
        "os.environ['PLANTHIR_SESSION_MINUTES'] = str(SESSION_MINUTES)\n",
        "Path(XLA_CACHE_DIR).mkdir(parents=True, exist_ok=True)\n",
        "if REPO_URL:\n",
        "    rp = Path(REPO_DIR)\n",
        "    if not (rp / '.git').exists():\n",
        "        subprocess.check_call(['git', 'clone', '--no-checkout', REPO_URL, str(rp)])\n",
        "    if subprocess.run(['git', 'fetch', '--depth', '1', 'origin', SOURCE_SHA], cwd=str(rp)).returncode != 0:\n",
        "        subprocess.check_call(['git', 'fetch', 'origin'], cwd=str(rp))\n",
        "    subprocess.check_call(['git', 'checkout', '--detach', SOURCE_SHA], cwd=str(rp))\n",
        "    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=str(rp), text=True).strip()\n",
        "    assert head == SOURCE_SHA, f'HEAD mismatch: {head} != {SOURCE_SHA}'\n",
        "    os.chdir(str(rp))\n",
        "    if str(Path.cwd()) not in sys.path:\n",
        "        sys.path.insert(0, str(Path.cwd()))\n",
        "if BACKEND_MODULES:\n",
        "    _existing_bm = [x.strip() for x in os.environ.get('PLANTHIR_BACKEND_MODULES', '').split(',') if x.strip()]\n",
        "    os.environ['PLANTHIR_BACKEND_MODULES'] = ','.join(dict.fromkeys([*_existing_bm, *BACKEND_MODULES]))\n",
        "run_env = dict(os.environ)\n",
        "if RESUME_INPUT is not None:\n",
        "    run_env['PLANTHIR_RESUME_INPUT'] = str(RESUME_INPUT)\n",
        "if OWNER_AUTHORIZED and not REPO_URL:\n",
        "    subprocess.check_call(['git', 'checkout', SOURCE_SHA])\n",
        "print('TPU_CHECKOUT_READY: proceeding to TPU v5e-8 Preflight & GAUNTLET Gates.')\n",
    ]

    gate_lines = [
        "import json, os, shutil, subprocess, sys\n",
        "from pathlib import Path\n",
        "from anra_v5.palantiri import detect_tpu_runtime\n",
        "tpu_rt = detect_tpu_runtime()\n",
        "print('TPU_RUNTIME:', json.dumps(tpu_rt, sort_keys=True))\n",
        "if REQUIRE_TPU_V5E8 and globals().get('OWNER_AUTHORIZED', False):\n",
        "    assert tpu_rt['tpu_available'] and int(tpu_rt.get('num_chips', 0)) >= 8, f'Expected Kaggle TPU v5e-8 (8 chips), got {tpu_rt}'\n",
        "subprocess.check_call([sys.executable, '-m', 'anra_v5.palantiri', 'doctor'], env=run_env)\n",
        "_tpu_pf_cmd = [sys.executable, '-m', 'anra_v5.palantiri', 'tpu-preflight', '--mode', str(TPU_MODE)]\n",
        f"if {bool(strict_hygiene)!r}:\n",
        "    _tpu_pf_cmd.append('--strict-hygiene')\n",
        "for _hf in HYGIENE_AUDIT_FILES:\n",
        "    _tpu_pf_cmd.extend(['--source', str(_hf)])\n",
        "subprocess.check_call(_tpu_pf_cmd, env=run_env)\n",
        "if Path('/kaggle/working').is_dir() and globals().get('OWNER_AUTHORIZED', False):\n",
        "    _free_gb = shutil.disk_usage('/kaggle/working').free / (1024 ** 3)\n",
        "    assert _free_gb >= 2.0, f'Insufficient /kaggle/working free disk ({_free_gb:.2f} GB < 2.0 GB reserve)'\n",
        "subprocess.check_call([sys.executable, '-m', 'gauntlet', 'selfcheck'], env=run_env)\n",
        "subprocess.check_call([sys.executable, '-m', 'gauntlet', 'calibrate-v4'], env=run_env)\n",
        "for pf_cmd in PREFLIGHT_COMMANDS:\n",
        "    _pf_args = [sys.executable, *list(pf_cmd)[1:]] if pf_cmd and str(pf_cmd[0]) in ('python', 'python3') else list(pf_cmd)\n",
        "    subprocess.check_call(_pf_args, env=run_env)\n",
        "if globals().get('OWNER_AUTHORIZED', False):\n",
    ]
    gate_lines.extend(
        _launch_and_mirror_lines(
            indent="    ",
            cmd_args=cmd_args,
            input_names=input_names,
            mirror_outputs_to_working=mirror_outputs_to_working,
            export_globs=export_globs,
            use_globals_fallback=True,
            output_root=output_root,
        )
    )

    cells: list[dict[str, Any]] = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [f"# {title}\n", f"Pinned commit: `{source_commit}` | TPU v5e-8 Mode: `{tpu_mode_norm}`\n"],
        },
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": code_lines},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": gate_lines},
    ]

    if emit_file_links:
        link_lines = [
            f"LINK_GLOBS = {export_globs!r}\n",
            "from pathlib import Path\n",
            "try:\n",
            "    from IPython.display import FileLink, display\n",
            "except Exception:\n",
            "    FileLink = None\n",
            "wdir = Path('/kaggle/working') if Path('/kaggle/working').is_dir() else Path('.')\n",
            "for pat in LINK_GLOBS:\n",
            "    for f in sorted(wdir.glob(pat)):\n",
            "        if FileLink is not None:\n",
            "            display(FileLink(str(f)))\n",
            "        else:\n",
            "            print('ARTIFACT:', f)\n",
        ]
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": link_lines})

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
            "kaggle": {
                "accelerator": "tpu",
                "isInternetEnabled": True,
                "isGpuEnabled": False,
            },
            "planthir_source_commit": source_commit,
            "planthir_notebook_stamp": stamp,
            "planthir_accelerator": "tpu_v5e_8",
            "planthir_tpu_mode": tpu_mode_norm,
        },
        "cells": cells,
    }


__all__ = [
    "build_pinned_kaggle_notebook",
    "build_pinned_kaggle_tpu_notebook",
    "serialize_pinned_notebook",
    "verify_commit_pushed_to_remote",
    "verify_pinned_notebook_bytes",
]
