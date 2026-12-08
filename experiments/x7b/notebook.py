"""Source-pinned Kaggle notebook generation for X7B sessions."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from anra_v5.planthir import build_pinned_kaggle_notebook


def build_notebook(
    source_commit: str,
    *,
    repo_url: str = "https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI.git",
    output: str = "/kaggle/working/x7b-volume",
    session_minutes: int = 300,
    owner_authorized: bool = True,
    resume_input: str | None = None,
):
    """Build an auto-running, source-pinned 2xT4 notebook using Palantiri."""
    if not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise ValueError("A full immutable source commit SHA is required")
    if not 30 <= session_minutes <= 660:
        raise ValueError("Session minutes must be between 30 and 660")
    notebook = build_pinned_kaggle_notebook(
        source_commit=source_commit,
        title="V8-X7B Complete Research Campaign",
        repo_url=repo_url,
        repo_dir="x7b-repo",
        campaign_mode="FULL",
        session_minutes=session_minutes,
        resume_input=resume_input,
        launch_command=[
            "python", "-m", "experiments.x7b.launch", "--full",
            "--output", output, "--minutes", str(session_minutes),
            "--input", "/kaggle/input",
        ],
        inventory_command=["python", "-m", "experiments.x7b.launch", "--inventory"],
        discover_kaggle_inputs=(
            "ELENDRIL_V8_X7_KAGGLE_T4X288937eff1c",
            "ELENDRIL_V8_X7_KAGGLE_T4X288937eff1c.zip",
            "X7_ALL_OUTPUTS.zip",
            "ELENDRIL_V8_X6_FULL.zip",
        ),
        mirror_outputs_to_working=True,
        preflight_commands=(
            ["python", "-m", "anra_v5.palantiri", "calibrate"],
            ["python", "-m", "anra_v5.palantiri", "shield"],
            ["python", "-m", "pytest", "-q", "tests/test_x7b_binding.py", "tests/test_x7b_campaign.py", "tests/test_x7b_eval.py", "tests/test_x7b_math.py", "tests/test_x7b_release.py"],
            ["python", "-m", "experiments.x7b.admission", "--output", output],
        ),
        require_dual_gpu=True,
        owner_authorized=owner_authorized,
        working_export_globs=("*.zip", "*.sha256", "FINAL_STATUS.json", "SESSION_STATUS.json"),
    )
    setup=notebook["cells"][1]["source"]
    setup[:0]=["import os\n","os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8', PYTHONHASHSEED='0')\n"]
    return notebook



def validate_notebook(notebook: dict) -> None:
    """Compile every code cell and require the core safety gates."""
    cells = notebook.get("cells", ())
    if not cells:
        raise ValueError("Notebook contains no cells")
    code = []
    for cell in cells:
        if cell.get("cell_type") == "code":
            source = "".join(cell.get("source", ()))
            ast.parse(source)
            code.append(source)
    joined = "\n".join(code)
    for required in ("SOURCE_SHA", "OWNER_AUTHORIZED", "SESSION_MINUTES", "CRASH_RECEIPT.json"):
        if required not in joined:
            raise ValueError(f"Generated notebook is missing required gate: {required}")


def write_notebook(path: str | Path, source_commit: str, **kwargs) -> Path:
    import json

    path = Path(path)
    notebook = build_notebook(source_commit, **kwargs)
    validate_notebook(notebook)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf8")
    return path
