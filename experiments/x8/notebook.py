"""Source-pinned Kaggle 2xT4 notebook generator for V8-X8A and V8-X8B coordinated partitions."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re

from anra_v5.planthir import build_pinned_kaggle_notebook


def build_x8_notebook(
    source_commit: str,
    *,
    partition: str = "X8A",
    repo_url: str = "https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI.git",
    session_minutes: int = 600,
    owner_authorized: bool = True,
    resume_input: str | None = None,
) -> dict:
    """Build a source-pinned, fail-fast Palantiri Level-7 Kaggle 2xT4 notebook for X8A or X8B."""
    part = str(partition).upper()
    if part not in ("X8A", "X8B"):
        raise ValueError(f"Unsupported X8 notebook partition: {partition!r}")
    if not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise ValueError("A full 40-hex immutable source commit SHA is required")
    if not 30 <= session_minutes <= 660:
        raise ValueError("Session minutes must be between 30 and 660")

    output_dir = f"/kaggle/working/{part.lower()}-volume"
    title = (
        "V8-X8A — Mandatory S20/S50 Scaling + HEXCORE Factorial (H1-H6)"
        if part == "X8A"
        else "V8-X8B — HEXCORE Triplets (H7), N09 DSR Retention, S50-H Scaling & GAUNTLET Feedback"
    )
    notebook = build_pinned_kaggle_notebook(
        source_commit=source_commit,
        title=title,
        repo_url=repo_url,
        repo_dir=f"{part.lower()}-repo",
        campaign_mode="FULL",
        session_minutes=session_minutes,
        resume_input=resume_input,
        launch_command=[
            "python",
            "-m",
            "experiments.x8.launch",
            "--partition",
            part,
            "--full",
            "--output",
            output_dir,
            "--minutes",
            str(session_minutes),
            "--input",
            "/kaggle/input",
        ],
        inventory_command=[
            "python",
            "-m",
            "experiments.x8.launch",
            "--partition",
            part,
            "--inventory",
        ],
        discover_kaggle_inputs=(
            "ELENDRIL_V8_X8A_FULL.zip",
            "ELENDRIL_V8_X8B_FULL.zip",
            "ELENDRIL_V8_X7_KAGGLE_T4X288937eff1c",
            "X7_ALL_OUTPUTS.zip",
        ),
        mirror_outputs_to_working=True,
        preflight_canary_backend="x8_hexcore_gauntlet",
        backend_modules=("experiments.x8.module",),
        preflight_commands=(
            ["python", "-m", "anra_v5.palantiri", "calibrate"],
            ["python", "-m", "anra_v5.palantiri", "shield"],
            ["python", "-m", "pytest", "-q", "tests/test_x8_hexcore_gauntlet.py", "tests/test_x8_feedback_bridge.py"],
            [
                "python",
                "-m",
                "experiments.x8.launch",
                "--partition",
                part,
                "--preflight-only",
                "--output",
                output_dir,
            ],
        ),
        require_dual_gpu=True,
        owner_authorized=owner_authorized,
        working_export_globs=(
            "*.zip",
            "*.sha256",
            "FINAL_STATUS.json",
            "SESSION_STATUS.json",
            "GAUNTLET_PREFLIGHT.json",
            "GAUNTLET_DECISION.json",
            "GAUNTLET_HANDOFF.json",
            "CONFIRM_STATUS.json",
        ),
    )
    setup = notebook["cells"][1]["source"]
    setup[:0] = [
        "import os\n",
        "os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8', PYTHONHASHSEED='0')\n",
    ]
    return notebook


def validate_x8_notebook(notebook: dict) -> None:
    """Compile every code cell via ast.parse and verify mandatory Level-7 gates."""
    cells = notebook.get("cells", ())
    if not cells:
        raise ValueError("Notebook contains no cells")
    code = []
    for cell in cells:
        if cell.get("cell_type") == "code":
            src = "".join(cell.get("source", ()))
            ast.parse(src)
            code.append(src)
    joined = "\n".join(code)
    for required in ("SOURCE_SHA", "OWNER_AUTHORIZED", "SESSION_MINUTES", "CRASH_RECEIPT.json", "experiments.x8.module"):
        if required not in joined:
            raise ValueError(f"Generated X8 notebook missing required gate: {required}")


def write_x8_notebooks(source_commit: str, notebook_dir: str | Path = "notebooks") -> list[Path]:
    """Generate and validate both ELENDRIL_V8_X8A_KAGGLE_T4X2.ipynb and ELENDRIL_V8_X8B_KAGGLE_T4X2.ipynb."""
    out_dir = Path(notebook_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for part in ("X8A", "X8B"):
        nb = build_x8_notebook(source_commit, partition=part)
        validate_x8_notebook(nb)
        path = out_dir / f"ELENDRIL_V8_{part}_KAGGLE_T4X2.ipynb"
        path.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
        written.append(path)
    return written
