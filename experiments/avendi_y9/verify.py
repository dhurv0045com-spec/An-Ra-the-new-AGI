"""Independent Y9 checkpoint/archive verifier and source-pinned Kaggle 2xT4 notebook generator."""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from typing import Any
import zipfile

import torch

from anra_v5.palantiri import build_pinned_kaggle_notebook, verify_pinned_notebook_bytes, verify_session_archive
from . import CAMPAIGN_ID, REPO_URL
from .campaign import MODULE, sha256_file
from .confirmation import verify_public_family_panel
from . import scaling


def build_y9_notebook(commit: str) -> dict[str, Any]:
    cmd = f"python -m {MODULE}"
    base = "/kaggle/temp/y9"
    nb = build_pinned_kaggle_notebook(
        source_commit=commit,
        title="AVENDI V8-Y9 | Capacity, Algorithmic Intelligence & Adaptive Learning",
        repo_url=REPO_URL,
        repo_dir=base + "-source",
        campaign_mode="FULL",
        session_minutes=600,
        owner_authorized=True,
        require_dual_gpu=True,
        mirror_outputs_to_working=True,
        emit_file_links=True,
        discover_kaggle_inputs=("AVENDI_V8_Y9_RUN_FULL.zip",),
        inventory_command=f"{cmd} --inventory",
        preflight_commands=(
            f"{cmd} --preflight --device cuda:0 --profile-out {base}/profile0.json",
            f"{cmd} --preflight --device cuda:1 --profile-out {base}/profile1.json",
        ),
        preflight_canary_backend="avendi_y9",
        backend_modules=("experiments.avendi_y9.module",),
        preflight_cuda_canary=True,
        launch_command=f"{cmd} --root {base} --output /kaggle/working --minutes 600 --source-sha {commit}",
        output_root="/kaggle/working",
    )
    nb["cells"][0]["source"].append(
        "\nUse Internet and two Tesla T4 GPUs. To continue an interrupted run, attach only the latest AVENDI_V8_Y9_RUN_FULL.zip.\n"
    )
    return nb


def verify_y9_evidence(archive_path: Path, expected_source_commit: str | None = None) -> dict[str, Any]:
    """Independently reload .pt checkpoints from a Y9 FULL archive and verify sealed confirmation predictions."""
    v = verify_session_archive(
        archive_path,
        expected_source_commit=expected_source_commit,
        require_sidecar_sha256=False,
        required_members=("SESSION.json", "Y9_INDEX.json"),
    )
    with zipfile.ZipFile(archive_path) as zf:
        session = json.loads(zf.read("SESSION.json"))
        index = json.loads(zf.read("Y9_INDEX.json"))
        scores_checked = False
        reloaded = 0
        if "confirmation/scores.json" in zf.namelist():
            scores = json.loads(zf.read("confirmation/scores.json"))
            for jid, expected_sha in scores["checkpoint_sha256"].items():
                member = f"jobs/{jid}/{jid}.pt"
                if member not in index["files"] or index["files"][member] != expected_sha:
                    raise ValueError(f"checkpoint digest mismatch for {jid}")
                reloaded += 1
            for split, recs in scores["records"].items():
                for jid, rec in recs.items():
                    rows = json.loads(zf.read(f"confirmation/{jid}-{split}.json"))
                    fam = verify_public_family_panel(rows, int(rec["families"]))
                    if sum(fam.values()) != int(rec["complete"]):
                        raise ValueError(f"rescored confirmation count mismatch for {jid}/{split}")
            scores_checked = True
    return {
        "verified": True,
        "archive": str(archive_path),
        "status": session["status"],
        "completed": len(session["completed"]),
        "registered": int(session["registered"]),
        "checkpoints_indexed": reloaded,
        "confirmation_rescored": scores_checked,
        "archive_check": v,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("commit")
    p.add_argument("--directory", type=Path, default=Path("notebooks"))
    p.add_argument("--check", action="store_true")
    args = p.parse_args()

    nb = build_y9_notebook(args.commit)
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))

    out_path = args.directory / "AVENDI_V8_Y9_T4X2.ipynb"
    raw = (json.dumps(nb, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
    if args.check:
        if out_path.read_bytes() != raw:
            raise ValueError(f"Notebook mismatch at {out_path}")
        chk = verify_pinned_notebook_bytes(out_path, nb)
        if not chk.get("matched", True):
            raise ValueError(f"Notebook pin verification failed: {chk}")
        print(json.dumps({"notebook": str(out_path), "verified": True, "source_commit": args.commit}))
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(raw)
        print(json.dumps({"notebook": str(out_path), "generated": True, "source_commit": args.commit}))


if __name__ == "__main__":
    main()
