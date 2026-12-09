"""Source-pinned Kaggle 2xT4 notebook generator & byte verifier for AN-RA V8-X9A."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
from typing import Any

from anra_v5.palantiri import (
    build_pinned_kaggle_notebook,
    serialize_pinned_notebook,
    verify_pinned_notebook_bytes,
)


def build_x9a_notebook(
    source_commit: str,
    *,
    repo_url: str = "https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI.git",
    session_minutes: int = 600,
    owner_authorized: bool = True,
    resume_input: str | None = None,
) -> dict[str, Any]:
    """Build source-pinned, fail-fast Palantiri Level-8 Kaggle 2xT4 notebook for ELENDRIL V8-X9A."""
    if not re.fullmatch(r"[0-9a-f]{40}", str(source_commit)):
        raise ValueError("A full 40-hex immutable source commit SHA is required")
    if not 30 <= int(session_minutes) <= 660:
        raise ValueError("Session minutes must be between 30 and 660")

    output_dir = "/kaggle/working/x9a-volume"
    notebook = build_pinned_kaggle_notebook(
        source_commit=source_commit,
        title="ELENDRIL V8-X9A — S9 Discovery, HEXCORE Gen C-V5/V6/V7, X9-ELMOL & GAUNTLET v2.0.0",
        repo_url=repo_url,
        repo_dir="x9a-repo",
        campaign_mode="FULL",
        session_minutes=int(session_minutes),
        owner_authorized=bool(owner_authorized),
        resume_input=resume_input,
        output_root=output_dir,
        launch_command=[
            "python",
            "-m",
            "experiments.x9.launch_x9a",
            "--full",
            "--output",
            output_dir,
            "--max-minutes",
            str(session_minutes),
            "--kaggle-input-root",
            "/kaggle/input",
        ],
        inventory_command=[
            "python",
            "-m",
            "experiments.x9.launch_x9a",
            "--inventory",
        ],
        discover_kaggle_inputs=(
            "ELENDRIL_V8_X9A_FULL.zip",
            "ELENDRIL_V8_X8A_FULL.zip",
            "ELENDRIL_V8_X8B_FULL.zip",
            "ELENDRIL_V8_X6_FULL.zip",
            "X7_ALL_OUTPUTS.zip",
            "X8_ALL_69_RESULTS.zip",
            "ELENDRIL_V8_X6_KAGGLE_T45",
            "ELENDRIL_V8_X7_KAGGLE_T4X27",
            "ELENDRIL_V715_S20_KAGGLE_T4X2",
            "ELENDRIL_V8_X2_KAGGLE_T4X2 (3)",
            "ELENDRIL_V8_X8A_KAGGLE_T4X2",
            "ELENDRIL_V8_X8B_KAGGLE_T4X2",
        ),
        mirror_outputs_to_working=True,
        working_export_globs=(
            "*.zip",
            "*.sha256",
            "FINAL_STATUS.json",
            "X9A_TO_X9B_HANDOFF.json",
            "OBLIGATION_LEDGER.json",
            "FULL_ZIP_BINARY_AUDIT.json",
        ),
        preflight_canary_backend="x9a_discovery",
        backend_modules=("experiments.x9.module",),
        preflight_commands=(
            ["python", "-m", "anra_v5.palantiri", "calibrate"],
            ["python", "-m", "anra_v5.palantiri", "shield"],
            ["python", "-m", "anra_v5.palantiri", "scientific-shield"],
            ["python", "-m", "anra_v5.palantiri", "gauntlet-discover"],
            ["python", "-m", "pytest", "-q", "tests/test_x9a_discovery.py"],
            [
                "python",
                "-m",
                "experiments.x9.launch_x9a",
                "--preflight-only",
                "--output",
                output_dir,
                "--kaggle-input-root",
                "/kaggle/input",
            ],
        ),
        require_dual_gpu=True,
    )
    notebook["cells"][1]["source"][:0] = [
        "import os, time\n",
        "os.environ.setdefault('X9A_SESSION_STARTED_EPOCH', str(time.time()))\n",
    ]
    return notebook


def write_and_verify_x9a_notebook(
    source_commit: str,
    *,
    output_path: str | Path = "notebooks/ELENDRIL_V8_X9A_KAGGLE_T4X2.ipynb",
    **kwargs: Any,
) -> dict[str, Any]:
    nb = build_x9a_notebook(source_commit, **kwargs)
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            ast.parse("".join(cell.get("source", [])))
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = serialize_pinned_notebook(nb)
    path.write_bytes(raw_bytes)
    byte_check = verify_pinned_notebook_bytes(path, nb)
    if not byte_check.get("match", False):
        raise RuntimeError(f"Notebook byte parity check failed for {path}: {byte_check}")
    return {"path": str(path), "source_commit": source_commit, "byte_check": byte_check}


if __name__ == "__main__":
    import subprocess

    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    print(json.dumps(write_and_verify_x9a_notebook(sha), indent=2))
