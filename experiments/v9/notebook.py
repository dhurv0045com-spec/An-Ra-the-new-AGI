"""Emit byte-verifiable owner-controlled Kaggle notebooks from Palantiri L8."""
import argparse
from pathlib import Path
import re

from anra_v5.palantiri import (
    build_pinned_kaggle_notebook, serialize_pinned_notebook, verify_pinned_notebook_bytes,
)
from .plan import PARTS, scope

REMOTE = "https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI.git"


def build(source, part):
    if not re.fullmatch("[0-9a-f]{40}", source) or part not in PARTS:
        raise ValueError("Expected an immutable Git SHA and valid V9 shard")
    cmd = ["python", "-B", "-m", "experiments.v9.campaign", "--part", part, "--source", source]
    nb = build_pinned_kaggle_notebook(
        source_commit=source, title=f"AN-RA • V9{part} • {len(scope(part))} fits on two T4 GPUs",
        repo_url=REMOTE, repo_dir=f"anra-v9-src-{source[:12]}",
        launch_command=[*cmd, "--launch"], owner_authorized=False, session_minutes=600,
        require_dual_gpu=True, preflight_commands=[cmd], output_root=f"/kaggle/working/V9{part}")
    cells = nb["cells"]
    prev = PARTS[PARTS.index(part)-1]
    instruction = ("Start without any dataset." if part == "A1" else
                   f"Attach the previous saved notebook output containing ELENDRIL_V9{prev}_FULL.zip.")
    cells[0]["source"] += [
        "\nRun A1 → A2 → B1 → B2 in separate sessions. Enable Internet. " + instruction + "\n",
        "Run All first with OWNER_AUTHORIZED = False for source and public instrument checks. "
        "To train, select T4 x2, change that one flag to True and Save Version with Run All.\n",
        "Keep each FULL archive. If PARTIAL, attach this part's own FULL to this same notebook "
        "in a fresh session. Never continue to the next part on PARTIAL.\n",
    ]
    first = "".join(cells[1]["source"])
    first = """import os, time, tempfile
os.environ['V9_STARTED'] = str(time.time())
""" + first.replace("rp = Path(REPO_DIR)", "rp = Path(tempfile.gettempdir()) / REPO_DIR")
    first = first.replace("subprocess.check_call(['git', 'clone', '--no-checkout', REPO_URL, str(rp)])",
        """subprocess.check_call(['git', 'init', str(rp)])
        subprocess.check_call(['git', 'remote', 'add', 'origin', REPO_URL], cwd=str(rp))""")
    first = first.replace("subprocess.check_call(['git', 'fetch', 'origin'], cwd=str(rp))",
        """raise RuntimeError('Cannot fetch pinned source. Check Internet and retry this cell.')""")
    if "'clone'" in first or "'init'" not in first:
        raise ValueError("Palantiri checkout template changed")
    cells[1]["source"] = first.splitlines(True)
    gate = "".join(cells[2]["source"]).replace("Path('CRASH_RECEIPT.json')",
        "(Path(OUTPUT_ROOT) / 'CRASH_RECEIPT.json')").replace("    try:\n        subprocess.check_call(launch_cmd",
        "    Path(OUTPUT_ROOT).mkdir(parents=True, exist_ok=True)\n    try:\n        subprocess.check_call(launch_cmd")
    cells[2]["source"] = gate.splitlines(True)
    cells.append(dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=f"""import json
if not OWNER_AUTHORIZED:
    print('Public checks finished. Zero GPU jobs launched.')
else:
    dest = Path(OUTPUT_ROOT)
    receipt = json.loads((dest / 'FINAL_STATUS.json').read_text())
    if (receipt['source'] != SOURCE_SHA or receipt['part'] != '{part}' or not receipt['delivery_verified']
            or receipt['status'] not in ('COMPLETE', 'PARTIAL') or receipt['tiny']):
        raise RuntimeError('V9 delivery failed verification')
    for kind in ('analysis', 'full'):
        artifact = dest / f'ELENDRIL_V9{part}_{{kind.upper()}}.zip'
        if not artifact.is_file() or not artifact.stat().st_size:
            raise FileNotFoundError(artifact)
        print(artifact, artifact.stat().st_size, receipt['zip_sha256'][kind])
    print(receipt['status'], len(receipt['completed']), 'of 110 fits. Study complete?', receipt['study_complete'])
    if receipt['status'] == 'PARTIAL':
        print('Resume V9{part} from its FULL archive. Pending jobs', receipt['pending'], receipt['failures'])
""".splitlines(True)))
    for i, cell in enumerate(cells):
        cell["id"] = f"v9-{part.lower()}-{i}"
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), cell["id"], "exec")
    return nb


def emit(source, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for part in PARTS:
        nb = build(source, part)
        path = folder/f"ELENDRIL_V9{part}_KAGGLE_T4X2.ipynb"
        path.write_bytes(serialize_pinned_notebook(nb))
        check = verify_pinned_notebook_bytes(path, nb)
        if not check["match"]:
            raise ValueError(f"Notebook changed during write: {path}")
        print(path, check["actual_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("--out", type=Path, default=Path("notebooks"))
    args = parser.parse_args()
    emit(args.source, args.out)
