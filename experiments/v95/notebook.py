"""Owner-controlled pinned notebook builder."""

import argparse
import re
from pathlib import Path

from anra_v5.palantiri import (
    build_pinned_kaggle_notebook,
    serialize_pinned_notebook,
    verify_pinned_notebook_bytes,
)
from experiments.v9.notebook import REMOTE

from .plan import VOLUMES


def build(source, volume):
    if not re.fullmatch("[0-9a-f]{40}", source) or volume not in VOLUMES:
        raise ValueError("Expected exact source commit and registered volume")
    cmd = [
        "python",
        "-B",
        "-m",
        "experiments.v95.campaign",
        "--source",
        source,
        "--volume",
        volume,
    ]
    nb = build_pinned_kaggle_notebook(
        source_commit=source,
        title="ELENDRIL V9.5 | " + volume,
        repo_url=REMOTE,
        repo_dir="/tmp/anra-v95-src-" + source[:12],
        launch_command=[*cmd, "--launch"],
        owner_authorized=False,
        session_minutes=600,
        require_dual_gpu=True,
        preflight_commands=[cmd],
        output_root="/kaggle/working/V95/" + volume,
    )
    nb["cells"][0]["source"] = [
        f"# V9.5 | {volume}\n",
        "Attach the matching FULL archive to resume. Retention also requires V9.4 parents.\n",
        "First authorized session runs two real jobs. Save FULL, attach it, set PILOT_ONLY to False.\n",
        {
            "replication": "Requires DISCOVERY_ANALYSIS.zip.\n",
            "scale": "Requires REPLICATION_ANALYSIS.zip and both effect gates.\n",
            "retention": "Attach ELENDRIL_V94_PARENTS.zip or ELENDRIL_V93_FULL.zip.\n",
        }.get(volume, "No prior research archive needed for a fresh start.\n"),
        "Only the owner may enable OWNER_AUTHORIZED. Scientific confirmation remains separate from delivery.\n",
    ]
    setup = next(c for c in nb["cells"] if c["cell_type"] == "code")
    lines = setup["source"]
    lines.insert(0, "import os,time\nos.environ['V95_STARTED']=str(time.time())\n")
    lines.insert(
        1,
        "PILOT_ONLY = True  # Set False for the remaining jobs. Keep FULL to resume.\nos.environ['V95_PILOT']=str(int(PILOT_ONLY))\n",
    )
    lines[:] = [
        s.replace(
            "'clone', '--no-checkout'",
            "'clone', '--depth', '1', '--single-branch', '--branch', 'Elendril', '--no-checkout'",
        )
        for s in lines
    ]
    nb["cells"].append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "if OWNER_AUTHORIZED:\n",
                "    import json,hashlib\n",
                "    status=json.loads((Path(OUTPUT_ROOT)/'FINAL_STATUS.json').read_bytes())\n",
                "    assert status['source']==SOURCE_SHA and status['delivery_verified'] and not status['failures']\n",
                "    for kind,digest in status['zip_sha256'].items():\n",
                f"        p=Path(OUTPUT_ROOT)/('ELENDRIL_V95_{volume.upper()}_'+kind.upper()+'.zip')\n",
                "        with p.open('rb') as stream: assert hashlib.file_digest(stream,'sha256').hexdigest()==digest\n",
                "        print(p,p.stat().st_size)\n",
                "    print(status['status'],len(status['completed']),'finished',len(status['pending']),'pending. Save FULL before exiting.')\n",
            ],
        }
    )
    for i, cell in enumerate(nb["cells"]):
        cell["id"] = "v95-" + str(i)
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), cell["id"], "exec")
    return nb


def emit(source, volume, folder):
    folder.mkdir(parents=True, exist_ok=True)
    nb = build(source, volume)
    path = folder / ("ELENDRIL_V95_" + volume.upper() + "_KAGGLE_T4X2.ipynb")
    path.write_bytes(serialize_pinned_notebook(nb))
    if not verify_pinned_notebook_bytes(path, nb)["match"]:
        raise ValueError("Notebook verification failed")
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("--volume", required=True, choices=VOLUMES)
    p.add_argument("--out", type=Path, default=Path("notebooks"))
    a = p.parse_args()
    print(emit(a.source, a.volume, a.out))
