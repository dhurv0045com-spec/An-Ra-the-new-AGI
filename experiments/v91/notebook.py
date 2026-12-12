"""Emit byte-verifiable owner-controlled Kaggle notebooks from Palantiri L8."""

import argparse
import re
from pathlib import Path

from anra_v5.palantiri import (
    build_pinned_kaggle_notebook,
    serialize_pinned_notebook,
    verify_pinned_notebook_bytes,
)
from experiments.v9.notebook import REMOTE

from .plan import PROTOCOL


def build(source):
    if not re.fullmatch("[0-9a-f]{40}", source):
        raise ValueError("Expected a full commit SHA")
    cmd = ["python", "-B", "-m", "experiments.v91.campaign", "--source", source]
    nb = build_pinned_kaggle_notebook(
        source_commit=source,
        title="AN-RA • V9.1 • Value of information",
        repo_url=REMOTE,
        repo_dir=f"anra-v91-src-{source[:12]}",
        launch_command=[*cmd, "--launch"],
        owner_authorized=False,
        session_minutes=600,
        require_dual_gpu=True,
        preflight_commands=[cmd],
        output_root="/kaggle/working/V91",
    )
    cells = nb["cells"]
    cells[0]["source"] += [
        (
            "\n**Single session, 10-hour ceiling.** Enable Internet. No input for a new run. Run All with "
            "OWNER_AUTHORIZED = False to check source, Palantiri and the public instrument.\n"
        ),
        (
            "To train, select GPU T4 ×2, change only OWNER_AUTHORIZED to True and Save Version → Run All. "
            "Four reload probes precede 80 required fits and 25 locked evaluations. Up to 30 extra long fits "
            "use remaining time. The last 25 minutes are reserved for delivery.\n"
        ),
        (
            "Download V91/ELENDRIL_V91_ANALYSIS.zip and FINAL_STATUS.json. Keep FULL for recovery. "
            "In a fresh session attach the prior output containing ELENDRIL_V91_FULL.zip to resume. "
            "COMPLETE covers the core. Check optional_pending separately.\n"
        ),
    ]
    first = "".join(cells[1]["source"])
    first = """import os, time, tempfile
os.environ['V91_STARTED'] = str(time.time())
""" + first.replace("rp = Path(REPO_DIR)", "rp = Path(tempfile.gettempdir()) / REPO_DIR")
    first = first.replace(
        "subprocess.check_call(['git', 'clone', '--no-checkout', REPO_URL, str(rp)])",
        """subprocess.check_call(['git', 'init', str(rp)])
        subprocess.check_call(['git', 'remote', 'add', 'origin', REPO_URL], cwd=str(rp))""",
    )
    first = first.replace(
        "subprocess.check_call(['git', 'fetch', 'origin'], cwd=str(rp))",
        """raise RuntimeError('Cannot fetch pinned source. Check Internet and retry this cell.')""",
    )
    if "'clone'" in first or "'init'" not in first:
        raise ValueError("Palantiri checkout template changed")
    cells[1]["source"] = first.splitlines(True)
    gate = (
        "".join(cells[2]["source"])
        .replace("Path('CRASH_RECEIPT.json')", "(Path(OUTPUT_ROOT) / 'CRASH_RECEIPT.json')")
        .replace(
            "    try:\n        subprocess.check_call(launch_cmd",
            "    Path(OUTPUT_ROOT).mkdir(parents=True, exist_ok=True)\n    try:\n        subprocess.check_call(launch_cmd",
        )
    )
    cells[2]["source"] = gate.splitlines(True)
    cells.append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": f"""import hashlib, json
if not OWNER_AUTHORIZED:
    print("Preflight finished. Zero research jobs launched.")
else:
    dest = Path(OUTPUT_ROOT)
    receipt = json.loads((dest/"FINAL_STATUS.json").read_text())
    if (receipt["source"]!=SOURCE_SHA or receipt["protocol"]!="{PROTOCOL}" or not receipt["delivery_verified"]
            or receipt["tiny"] or receipt["status"] not in ("COMPLETE","PARTIAL")):
        raise RuntimeError("Incompatible or missing delivery")
    if (receipt["status"]=="COMPLETE") != bool(receipt["study_complete"] and
            not receipt["pending"] and not receipt["pending_confirmation"] and not receipt["failures"]
            and receipt["obligations"]["scientifically_complete"] and
            len(set(receipt["completed"]))+len(receipt["optional_pending"])==110):
        raise RuntimeError("Inconsistent V9.1 completion")
    for kind in ("analysis","full"):
        path = dest/f"ELENDRIL_V91_{{kind.upper()}}.zip"
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda:handle.read(4<<20),b""):
                digest.update(chunk)
        if digest.hexdigest()!=receipt["zip_sha256"][kind]:
            raise RuntimeError(f"Published ZIP failed verification: {{path}}")
        print(path,path.stat().st_size,digest.hexdigest())
    print("Core",receipt["status"],receipt["reason"],len(receipt["completed"]),"fits saved")
    print("Required pending",receipt["pending"],"Confirm pending",receipt["pending_confirmation"])
    print("Optional pending",receipt["optional_pending"],"Worker failures",receipt["failures"])
""".splitlines(True),
        }
    )
    for i, cell in enumerate(cells):
        cell["id"] = f"v91-{i}"
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), cell["id"], "exec")
    return nb


def emit(source, folder):
    folder.mkdir(parents=True, exist_ok=True)
    nb = build(source)
    path = folder / "ELENDRIL_V91_KAGGLE_T4X2.ipynb"
    path.write_bytes(serialize_pinned_notebook(nb))
    check = verify_pinned_notebook_bytes(path, nb)
    if not check["match"]:
        raise ValueError("Notebook bytes changed")
    print(path, check["actual_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("--out", type=Path, default=Path("notebooks"))
    args = parser.parse_args()
    emit(args.source, args.out)
