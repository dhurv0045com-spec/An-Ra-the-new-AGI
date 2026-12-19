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

from .plan import JOBS, PROTOCOL, VOLUME


def build(source):
    if not re.fullmatch("[0-9a-f]{40}", source):
        raise ValueError("Expected a full commit SHA")
    cmd = ["python", "-B", "-m", "experiments.v94.campaign", "--source", source]
    nb = build_pinned_kaggle_notebook(
        source_commit=source,
        title=f"AN-RA • V9.4 • Reconstruction | {VOLUME}",
        repo_url=REMOTE,
        repo_dir=f"anra-v94-src-{source[:12]}",
        launch_command=[*cmd, "--launch"],
        owner_authorized=False,
        session_minutes=600,
        require_dual_gpu=True,
        preflight_commands=[cmd],
        output_root="/kaggle/working/V94/" + VOLUME,
    )
    cells = nb["cells"]
    cells[0]["source"] = [
        f"# V9.4 | {VOLUME} | {len(JOBS)} jobs\n",
        "Enable Internet. "
        + (
            "Attach private ELENDRIL_V93_FULL.zip (expanded weights/ also accepted)."
            if any(j.parents for j in JOBS)
            else "No historical input required."
        )
        + "\n",
        "Run All disabled first. Only the owner may set OWNER_AUTHORIZED = True with T4 x2. Then Run All from the top.\n",
        f"600 minutes including 25 reserved for delivery. Save V94/{VOLUME}/. If PARTIAL attach the intact ELENDRIL_V94_{VOLUME.upper()}_FULL.zip from saved output on the next run, with any original parents.\n",
        "These are public development tasks. Never publish weights. Review REPORT.json and FINAL_STATUS.json before drawing conclusions.\n",
    ]
    first = "".join(cells[1]["source"])
    first = """import os, time, tempfile
os.environ['V94_VOLUME'] = 'VOLUME_NAME'
os.environ['V94_STARTED'] = str(time.time())
""" + first.replace(
        "rp = Path(REPO_DIR)", "rp = Path(tempfile.gettempdir()) / REPO_DIR"
    )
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
    cells[1]["source"] = first.replace("VOLUME_NAME", VOLUME).splitlines(True)
    gate = (
        "".join(cells[2]["source"])
        .replace(
            "Path('CRASH_RECEIPT.json')", "(Path(OUTPUT_ROOT) / 'CRASH_RECEIPT.json')"
        )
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
            or receipt["status"] not in ("COMPLETE","PARTIAL")):
        raise RuntimeError("Incompatible or missing delivery")
    if (set(receipt["completed"]) | set(receipt["pending"]) != set(receipt["registry"])
            or set(receipt["completed"]) & set(receipt["pending"]) or len(receipt["registry"])!={len(JOBS)}
            or (receipt["status"]=="COMPLETE") != (not receipt["pending"] and not receipt["failures"])):
        raise RuntimeError("Inconsistent V9.4 completion")
    for kind in ("analysis","full"):
        path = dest/f"ELENDRIL_V94_{VOLUME.upper()}_{{kind.upper()}}.zip"
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda:handle.read(4<<20),b""):
                digest.update(chunk)
        if digest.hexdigest()!=receipt["zip_sha256"][kind]:
            raise RuntimeError(f"Published ZIP failed verification: {{path}}")
        print(path,path.stat().st_size,digest.hexdigest())
    print("Failures", receipt["failures"])
    print(receipt["status"],len(receipt["completed"]),"jobs saved. Pending",receipt["pending"])
""".splitlines(True),
        }
    )
    for i, cell in enumerate(cells):
        cell["id"] = f"v94-{i}"
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), cell["id"], "exec")
    return nb


def emit(source, folder):
    folder.mkdir(parents=True, exist_ok=True)
    nb = build(source)
    path = folder / f"ELENDRIL_V94_{VOLUME.upper()}_KAGGLE_T4X2.ipynb"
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
