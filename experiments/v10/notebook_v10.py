"""Source-pinned Kaggle T4x2 notebook builder for ELENDIL V10 · Briareus V4."""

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
    "v10_wave1_pillar_proofs": "ELENDRIL_V10_WAVE1_PILLAR_PROOFS_KAGGLE_T4X2.ipynb",
    "v10_wave2_unified_bridge": "ELENDRIL_V10_WAVE2_UNIFIED_BRIDGE_KAGGLE_T4X2.ipynb",
    "v10_wave3_s50_sealed_confirm": "ELENDRIL_V10_WAVE3_S50_SEALED_CONFIRM_KAGGLE_T4X2.ipynb",
}

V10_WAVE_NOTES = {
    "v10_wave1_pillar_proofs": "Proves Pillars 1–3 at S20 (20M) with falsifiers & matched Transformer rival: RoPESpanParser, FactorizedBayesianBankV2 + R3-in-R2, and Surgical CSB-GSNP v2 (A -> B -> C).",
    "v10_wave2_unified_bridge": "Tests ONE unified Briareus V4 (20M) checkpoint across all 5 pillars head-to-head against MatchedTransformerBaseline (20M) + mini-Python code-trace bridge.",
    "v10_wave3_s50_sealed_confirm": "Open-scale S50 (50M) confirmation on independent `sealed_confirm` split (`seed + 77777`).",
}


def build_v10_notebook(source_commit: str, wave: str, *, session_minutes: int = 480) -> dict:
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
        ],
        output_root=f"/kaggle/working/V10/{wave}",
    )

    nb["cells"][0]["source"] = [
        f"# ELENDIL V10 · Briareus V4 — `{wave}`\n",
        "\n",
        f"- **Pinned commit:** `{source_commit}`\n",
        f"- **Scope:** {V10_WAVE_NOTES[wave]}\n",
        f"- **Wall-time cap:** `{session_minutes}` min default (max 600 min, >=25 min export reserve).\n",
        "- **Controls:** `OWNER_AUTHORIZED=True`, `PILOT_ONLY=False` (Run All launches full wave on 2×T4), `EXPORT_ONLY=False`.\n",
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
    p = argparse.ArgumentParser(description="Emit all 3 source-pinned ELENDIL V10 Kaggle T4x2 notebooks")
    p.add_argument("source_commit")
    p.add_argument("--out", type=Path, default=Path("notebooks"))
    args = p.parse_args()
    for path in emit_all_v10_notebooks(args.source_commit, args.out):
        print(path)


if __name__ == "__main__":
    main()
