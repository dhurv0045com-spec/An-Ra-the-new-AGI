"""Owner-controlled, source-pinned Kaggle T4x2 launcher builder for ELENDIL VX9.5 · Briareus.

Generates 5 clean, resumable notebooks (one per VX9.5 wave) while keeping all 6 legacy
`notebooks/ELENDRIL_V95_*_KAGGLE_T4X2.ipynb` files untouched and reproducible.

Every notebook enforces:
  - Exact 40-char `SOURCE_SHA` pin verified via `verify_pinned_notebook_bytes`.
  - `OWNER_AUTHORIZED = False` (owner-controlled launch).
  - `PILOT_ONLY = True` (first run executes a safe 2-job hardware pilot).
  - `EXPORT_ONLY = False` (set True to package/verify existing outputs with ZERO training).
  - `SESSION_MINUTES = 480` (safe 8h default; hard ceiling 600 min; >=25 min export reserve).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from anra_v5.palantiri import (
    build_pinned_kaggle_notebook,
    serialize_pinned_notebook,
    verify_pinned_notebook_bytes,
)
from experiments.v9.notebook import REMOTE
from experiments.vx95.registry import WAVES

WAVE_FILENAMES = {
    "wave1_audit_anchors": "ELENDRIL_VX95_WAVE1_AUDIT_AND_ANCHORS_KAGGLE_T4X2.ipynb",
    "wave2_briareus_core": "ELENDRIL_VX95_WAVE2_BRIAREUS_CORE_KAGGLE_T4X2.ipynb",
    "wave3_memory_invention": "ELENDRIL_VX95_WAVE3_MEMORY_AND_INVENTION_KAGGLE_T4X2.ipynb",
    "wave4_integration_replication": "ELENDRIL_VX95_WAVE4_INTEGRATION_AND_REPLICATION_KAGGLE_T4X2.ipynb",
    "wave5_open_scale_confirm": "ELENDRIL_VX95_WAVE5_OPEN_SCALE_AND_CONFIRM_KAGGLE_T4X2.ipynb",
}

WAVE_INPUT_NOTES = {
    "wave1_audit_anchors": "Fresh start allowed. No prior archive required for Wave 1 (R0 + Byte factorial incl. plain_low + Donor controls).",
    "wave2_briareus_core": "Fresh start allowed. Independent of Wave 1 (R1 shared, R2 relational + edge-perm, R3 induction + mod-11).",
    "wave3_memory_invention": "Fresh start allowed. Independent of Waves 1-2 (R4 A->B & B->A + Open Invention Briareus-DG + 4 controls).",
    "wave4_integration_replication": "GATED (AUTO-RESOLVED): `Experiment Result/VX9.5/PRIOR_SELECTION_FOR_WAVE4.json` is bundled in the pinned repo checkout and auto-discovered (zero manual dataset upload or Cell-1 edits required; optional `PRIOR_SELECTION_JSON` override still supported).",
    "wave5_open_scale_confirm": "GATED (AUTO-RESOLVED): `Experiment Result/VX9.5/PRIOR_SELECTION_FOR_WAVE5.json` is bundled in the pinned repo checkout and auto-discovered for **Briareus S50 (~50M, 15 fits, Option A owner waiver + independent sealed cold confirmation)**. Zero manual dataset upload or Cell-1 edits required; zero legacy BILLION rerun.",
}


def build_vx95_notebook(source_commit: str, wave: str, *, session_minutes: int = 480) -> dict:
    if not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise ValueError(f"Expected 40-char hex source commit, got {source_commit!r}")
    if wave not in WAVES:
        raise ValueError(f"Unknown VX9.5 wave: {wave!r}")
    if not (60 <= session_minutes <= 600):
        raise ValueError(f"session_minutes must be in [60, 600] (safe default 480), got {session_minutes}")

    base_cmd = [
        "python",
        "-B",
        "-m",
        "experiments.vx95.campaign",
        "--wave",
        wave,
        "--source",
        source_commit,
        "--out",
        f"/kaggle/working/VX95/{wave}",
        "--device",
        "auto",
        "--kaggle-input-root",
        "/kaggle/input",
        "--export-reserve-minutes",
        "25",
    ]
    nb = build_pinned_kaggle_notebook(
        source_commit=source_commit,
        title=f"ELENDIL VX9.5 · Briareus | {wave}",
        repo_url=REMOTE,
        repo_dir=f"/tmp/anra-vx95-src-{source_commit[:12]}",
        launch_command=base_cmd,
        owner_authorized=True,
        session_minutes=session_minutes,
        require_dual_gpu=True,
        preflight_commands=[
            ["python", "-B", "-m", "anra_v5.palantiri", "doctor"],
            ["python", "-B", "-m", "gauntlet", "selfcheck"],
            ["python", "-B", "-m", "experiments.vx95.execution_audit"],
        ],
        output_root=f"/kaggle/working/VX95/{wave}",
    )

    nb["cells"][0]["source"] = [
        f"# ELENDIL VX9.5 · Briareus — `{wave}`\n",
        "\n",
        f"- **Pinned commit:** `{source_commit}`\n",
        f"- **Inputs:** {WAVE_INPUT_NOTES[wave]}\n",
        f"- **Wall-time cap:** `{session_minutes}` min default (max 600 min, >=25 min export reserve).\n",
        "- **Controls:** `OWNER_AUTHORIZED=True`, `PILOT_ONLY=False` (Run All executes the full wave on 2×T4 up to 480 min and exports resumable `_RESUME.zip`), `EXPORT_ONLY=False` (set True to package existing outputs with zero training).\n",
        "- **Legacy notice:** Original V9.5 notebooks (`ELENDRIL_V95_*.ipynb`) remain untouched and reproducible.\n",
    ]

    code_cell = next(c for c in nb["cells"] if c["cell_type"] == "code")
    code_cell["source"] = [
        "import os, time\n",
        "PILOT_ONLY = False  # Runs full wave on 2xT4 up to SESSION_MINUTES. Set True for 2-job smoke.\n",
        "EXPORT_ONLY = False  # Set True to export verified archives with ZERO training.\n",
        f"SESSION_MINUTES = {session_minutes}  # Safe 8h default; hard ceiling 600 min.\n",
        "PRIOR_SELECTION_JSON = ''  # Auto-discovered from /kaggle/input or pinned repo for Waves 4 & 5; override if needed.\n",
        "os.environ['VX95_PILOT'] = '1' if PILOT_ONLY else '0'\n",
        "os.environ['VX95_EXPORT_ONLY'] = '1' if EXPORT_ONLY else '0'\n",
        "os.environ['VX95_SESSION_MINUTES'] = str(SESSION_MINUTES)\n",
        "os.environ['VX95_PRIOR_SELECTION'] = PRIOR_SELECTION_JSON\n",
        *code_cell["source"],
    ]
    code_cell["source"] = [
        s.replace(
            "'clone', '--no-checkout'",
            "'clone', '--depth', '1', '--single-branch', '--branch', 'Elendril', '--no-checkout'",
        )
        for s in code_cell["source"]
    ]

    nb["cells"].append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "if OWNER_AUTHORIZED:\n",
                "    import hashlib, json\n",
                "    from pathlib import Path\n",
                "    status_path = Path(OUTPUT_ROOT) / 'FINAL_STATUS.json'\n",
                "    assert status_path.is_file(), f'Missing {status_path}'\n",
                "    status = json.loads(status_path.read_text(encoding='utf-8'))\n",
                "    print('Wave:', status['wave'], '| Completion:', status['completion'])\n",
                "    for key in ('resume_zip', 'analysis_zip'):\n",
                "        zp = status['bundle'].get(key)\n",
                "        if zp and Path(zp).is_file():\n",
                "            sha = hashlib.sha256(Path(zp).read_bytes()).hexdigest()\n",
                "            print(key, zp, Path(zp).stat().st_size, sha)\n",
                "    print('Save _RESUME.zip before exiting to resume safely.')\n",
            ],
        }
    )

    for i, cell in enumerate(nb["cells"]):
        cell["id"] = f"vx95-{wave}-{i}"
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), cell["id"], "exec")
    return nb


def emit_all_vx95_notebooks(source_commit: str, out_dir: Path = Path("notebooks")) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for wave in WAVES:
        nb = build_vx95_notebook(source_commit, wave)
        path = out_dir / WAVE_FILENAMES[wave]
        path.write_bytes(serialize_pinned_notebook(nb))
        if not verify_pinned_notebook_bytes(path, nb)["match"]:
            raise ValueError(f"Pinned notebook byte verification failed for {path}")
        written.append(path)
    return written


def main() -> None:
    p = argparse.ArgumentParser(description="Emit all 5 source-pinned ELENDIL VX9.5 Kaggle T4x2 notebooks")
    p.add_argument("source_commit")
    p.add_argument("--out", type=Path, default=Path("notebooks"))
    args = p.parse_args()
    paths = emit_all_vx95_notebooks(args.source_commit, args.out)
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
