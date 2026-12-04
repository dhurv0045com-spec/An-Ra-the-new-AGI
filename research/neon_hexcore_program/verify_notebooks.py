"""Verify offline Generation C Kaggle notebooks: < 1 MB size, syntax compile, SHA-256 unpack, and --mode quick."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import List


def verify_notebook(nb_path: Path, run_quick: bool = True) -> dict:
    raw_len = nb_path.stat().st_size
    if raw_len >= 1_048_576:
        raise AssertionError(f"{nb_path.name} exceeds 1 MB: {raw_len} bytes")

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = nb["cells"]
    for idx, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"{nb_path.name}:cell{idx}", "exec")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        src_root = tmp_path / "src"
        out_root = tmp_path / "out"
        tmp_posix = str(tmp_path).replace("\\", "/")
        bootstrap = "".join(cells[2]["source"]).replace("/kaggle/working/", f"{tmp_posix}/")
        runner = (
            "MODE = 'quick'\nBUDGET_MINUTES = 10\nimport pathlib\n"
            + bootstrap
            + "\n"
            + "".join(cells[3]["source"]).replace("/kaggle/working/", f"{tmp_posix}/")
        )
        if not run_quick:
            script = tmp_path / "unpack.py"
            script.write_text(bootstrap, encoding="utf-8")
        else:
            script = tmp_path / "run_quick.py"
            script.write_text(runner.replace("from IPython", "#"), encoding="utf-8")
        subprocess.run([sys.executable, str(script)], cwd=tmp_path, check=True)
    return {"notebook": nb_path.name, "bytes": raw_len, "verified": True}


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Generation C notebooks offline.")
    parser.add_argument("notebooks", nargs="*", type=Path)
    parser.add_argument("--no-quick", action="store_true")
    args = parser.parse_args()

    targets: List[Path] = list(args.notebooks)
    if not targets:
        nb_dir = Path(__file__).resolve().parent / "notebooks"
        targets = sorted(nb_dir.glob("NB*.ipynb"))
    if not targets:
        raise RuntimeError("No notebooks found to verify")

    reports = [verify_notebook(p, run_quick=not args.no_quick) for p in targets]
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
