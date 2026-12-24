"""Source-pinned Kaggle T4x2 notebook builder for ELENDIL V10 · Briareus V4 (2 compressed waves).

  1. `ELENDRIL_V10_S20_FULL_SUITE_KAGGLE_T4X2.ipynb` (39 S20 fits: all 5 pillars + falsifiers +
     Unified Briareus V4 + matched Transformers + full Gauntlet V9.5/V10 anti-shortcut tests)
  2. `ELENDRIL_V10_S50_SEALED_CONFIRM_KAGGLE_T4X2.ipynb` (15 S50 fits: open-scale confirmation on
     both `public_test` and independent `sealed_confirm` + full Gauntlet V9.5/V10 suite)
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
from experiments.v10.registry_v10 import V10_WAVES

V10_WAVE_FILENAMES = {
    "v10_s20_full_suite": "ELENDRIL_V10_S20_FULL_SUITE_KAGGLE_T4X2.ipynb",
    "v10_s50_sealed_confirm": "ELENDRIL_V10_S50_SEALED_CONFIRM_KAGGLE_T4X2.ipynb",
}

V10_WAVE_NOTES = {
    "v10_s20_full_suite": (
        "**39 S20 (20M) fits** covering ALL 5 pillars, all falsifiers, Unified Briareus V4, "
        "Mini-Python code traces, and all 3 parameter-matched Transformer rivals (~5–6.5h dual-T4). "
        "Includes full **GAUNTLET V9.5** (Stage 0/1/Cold Rescore/Stage 2) + **GAUNTLET V10 Anti-Shortcut Stress Suite** "
        "(T1–T5 counterfactuals, copy-floor audits, unseen-src R3-in-R2, unique-op A/B/C, branch-flip Python, & per-component causal ablations)."
    ),
    "v10_s50_sealed_confirm": (
        "**15 S50 (50M) fits** confirming Unified Briareus V4 vs Matched Transformer + top R2/R4/Code specialists (~3–4h dual-T4) "
        "on BOTH `public_test` AND independent `sealed_confirm` (`seed + 77777`), with full **GAUNTLET V9.5** + "
        "**GAUNTLET V10 Anti-Shortcut Stress Suite** & per-component causal ablations."
    ),
}


def build_v10_notebook(source_commit: str, wave: str, *, session_minutes: int = 540) -> dict:
    if not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise ValueError(f"Expected 40-char hex source commit, got {source_commit!r}")
    if wave not in V10_WAVES:
        raise ValueError(f"Unknown V10 wave: {wave!r}")
    if not (60 <= session_minutes <= 600):
        raise ValueError(f"session_minutes must be in [60, 600], got {session_minutes}")

    base_cmd = [
        "python",
        "-B",
        "-m",
        "experiments.v10.campaign_v10",
        "--wave",
        wave,
        "--source",
        source_commit,
        "--out",
        f"/kaggle/working/V10/{wave}",
        "--device",
        "auto",
        "--kaggle-input-root",
        "/kaggle/input",
        "--export-reserve-minutes",
        "25",
    ]
    nb = build_pinned_kaggle_notebook(
        source_commit=source_commit,
        title=f"ELENDIL V10 · Briareus V4 | {wave}",
        repo_url=REMOTE,
        repo_dir=f"/tmp/anra-v10-src-{source_commit[:12]}",
        launch_command=base_cmd,
        owner_authorized=True,
        session_minutes=session_minutes,
        require_dual_gpu=True,
        preflight_commands=[
            ["python", "-B", "-m", "anra_v5.palantiri", "doctor"],
            ["python", "-B", "-m", "gauntlet", "selfcheck"],
            ["python", "-B", "-m", "experiments.v10.gauntlet_v10_stress", "--selfcheck"],
        ],
        output_root=f"/kaggle/working/V10/{wave}",
    )

    nb["cells"][0]["source"] = [
        f"# ELENDIL V10 · Briareus V4 — `{wave}`\n",
        "\n",
        f"- **Pinned commit:** `{source_commit}`\n",
        f"- **Scope:** {V10_WAVE_NOTES[wave]}\n",
        f"- **Wall-time cap:** `{session_minutes}` min (9h safe default inside Kaggle's 12h cap; auto-resumes via `_RESUME.zip`).\n",
        "- **Controls:** `OWNER_AUTHORIZED=True`, `PILOT_ONLY=False` (Run All launches full suite on 2×T4), `EXPORT_ONLY=False`.\n",
    ]

    code_cell = next(c for c in nb["cells"] if c["cell_type"] == "code")
    code_cell["source"] = [
        "import os\n",
        "PILOT_ONLY = False\n",
        "EXPORT_ONLY = False\n",
        f"SESSION_MINUTES = {session_minutes}\n",
        "os.environ['V10_PILOT'] = '1' if PILOT_ONLY else '0'\n",
        "os.environ['V10_EXPORT_ONLY'] = '1' if EXPORT_ONLY else '0'\n",
        "os.environ['V10_SESSION_MINUTES'] = str(SESSION_MINUTES)\n",
        *code_cell["source"],
    ]
    code_cell["source"] = [
        s.replace(
            "'clone', '--no-checkout'",
            "'clone', '--depth', '1', '--single-branch', '--branch', 'Elendril', '--no-checkout'",
        )
        for s in code_cell["source"]
    ]

    nb["cells"].append({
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
            "    sc_path = Path(OUTPUT_ROOT) / 'GAUNTLET_V10_SCORECARD.json'\n",
            "    if sc_path.is_file():\n",
            "        sc = json.loads(sc_path.read_text(encoding='utf-8'))\n",
            "        print('\\n=== GAUNTLET V10 ANTI-SHORTCUT SCORECARD ===')\n",
            "        print(json.dumps(sc, indent=2)[:4000])\n",
            "    for key in ('resume_zip', 'analysis_zip'):\n",
            "        zp = status['bundle'].get(key)\n",
            "        if zp and Path(zp).is_file():\n",
            "            sha = hashlib.sha256(Path(zp).read_bytes()).hexdigest()\n",
            "            print(key, zp, Path(zp).stat().st_size, sha)\n",
        ],
    })

    for i, cell in enumerate(nb["cells"]):
        cell["id"] = f"v10-{wave}-{i}"
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), cell["id"], "exec")
    return nb


def emit_all_v10_notebooks(source_commit: str, out_dir: Path = Path("notebooks")) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for wave in V10_WAVES:
        nb = build_v10_notebook(source_commit, wave)
        path = out_dir / V10_WAVE_FILENAMES[wave]
        path.write_bytes(serialize_pinned_notebook(nb))
        if not verify_pinned_notebook_bytes(path, nb)["match"]:
            raise ValueError(f"Pinned notebook verification failed for {path}")
        written.append(path)
    return written


def main() -> None:
    p = argparse.ArgumentParser(description="Emit 2 compressed source-pinned ELENDIL V10 Kaggle T4x2 notebooks")
    p.add_argument("source_commit")
    p.add_argument("--out", type=Path, default=Path("notebooks"))
    args = p.parse_args()
    for path in emit_all_v10_notebooks(args.source_commit, args.out):
        print(path)


if __name__ == "__main__":
    main()
