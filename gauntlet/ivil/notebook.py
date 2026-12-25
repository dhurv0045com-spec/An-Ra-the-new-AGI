"""Deterministic source-pinned notebook builder for the 4-model GAUNTLET IVIL suite."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def build_ivil_notebook(
    *,
    gauntlet_sha: str,
    hexcore_sha: str,
    elendril_sha: str,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate a reproducible Kaggle/local notebook for Xavier 12, Xavier C+, Xavier Iron & Briareus V4."""

    def _md(src: str) -> dict[str, Any]:
        return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}

    def _code(src: str) -> dict[str, Any]:
        return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)}

    cells = [
        _md(
            "# GAUNTLET IVIL v2.0 — AGI Discovery & Cross-Language (Rust / C++20 / Python) Benchmark\n\n"
            f"- **GAUNTLET SHA:** `{gauntlet_sha}`\n"
            f"- **HEXCORE SHA (Xavier 12 / C+ / Iron):** `{hexcore_sha}`\n"
            f"- **ELENDRIL SHA (Briareus V4):** `{elendril_sha}`\n\n"
            "Runs mandatory preflight calibration (`selfcheck`, `calibrate-v4`, `calibrate-ivil`), "
            "compiles native C++20 (`Xavier C+`) and Rust (`Xavier Iron`) outside Git, and executes "
            "GAUNTLET IVIL v2.0 across **Xavier 12** (Python), **Xavier C+** (C++20 AVX2+FMA), "
            "**Xavier Iron** (Rust AVX2+FMA), and **Briareus V4** (+ Transformer control) with:\n"
            "- 6 orthogonal **AGI Computational Primitives**\n"
            "- 4-stage **Earliest Bottleneck Localization** & mutation recommendations\n"
            "- Evidence-gated **Donor/Hybrid Architecture Proposals**\n"
            "- **Cross-Language Speedup, Jitter, Crossover B*, Parity & Pareto Frontiers**\n"
        ),
        _code(
            "import os, subprocess, sys\n"
            "from pathlib import Path\n\n"
            "OWNER_AUTHORIZED = False  # Set True explicitly when launching full benchmark\n"
            f"GAUNTLET_SHA = {gauntlet_sha!r}\n"
            f"HEXCORE_SHA = {hexcore_sha!r}\n"
            f"ELENDRIL_SHA = {elendril_sha!r}\n"
            "BUILD_DIR = Path('/tmp/gauntlet_ivil_builds')\n"
            "OUT_DIR = Path('/tmp/gauntlet_ivil_out')\n"
            "BUILD_DIR.mkdir(parents=True, exist_ok=True)\n"
            "OUT_DIR.mkdir(parents=True, exist_ok=True)\n"
        ),
        _code(
            "# Mandatory GAUNTLET preflight gates (never skip)\n"
            "for cmd in (\n"
            "    [sys.executable, '-m', 'gauntlet', 'selfcheck'],\n"
            "    [sys.executable, '-m', 'gauntlet', 'calibrate-v4'],\n"
            "    [sys.executable, '-m', 'gauntlet', 'calibrate-ivil'],\n"
            "):\n"
            "    print('RUN:', ' '.join(cmd))\n"
            "    subprocess.check_call(cmd)\n"
            "print('ALL PREFLIGHT GATES PASSED')\n"
        ),
        _code(
            "# Compile Xavier C+ (C++20 AVX2+FMA) and Xavier Iron (Rust AVX2+FMA) outside Git\n"
            "HEXCORE_ROOT = Path(os.environ.get('HEXCORE_ROOT', '.'))\n"
            "ELENDRIL_ROOT = Path(os.environ.get('ELENDRIL_ROOT', '.'))\n"
            "if OWNER_AUTHORIZED:\n"
            "    subprocess.check_call([sys.executable, '-B', str(HEXCORE_ROOT / 'research/green/xavier12_cpp/build.py'), '--out', str(BUILD_DIR / 'cpp')])\n"
            "    subprocess.check_call([sys.executable, '-B', str(HEXCORE_ROOT / 'research/green/xavier_iron_rs/build.py'), '--out', str(BUILD_DIR / 'iron')])\n"
            "else:\n"
            "    print('Skipped native builds & live run: set OWNER_AUTHORIZED = True to execute.')\n"
        ),
        _code(
            "if OWNER_AUTHORIZED:\n"
            "    from gauntlet.ivil import (\n"
            "        build_briareus_v4_subject,\n"
            "        build_xavier12_subject,\n"
            "        build_xavier_c_plus_subject,\n"
            "        build_xavier_iron_subject,\n"
            "        run_ivil_suite,\n"
            "    )\n"
            "    subjects = [\n"
            "        build_xavier12_subject(HEXCORE_ROOT, device='auto'),\n"
            "        build_xavier_c_plus_subject(HEXCORE_ROOT, build_dir=BUILD_DIR / 'cpp'),\n"
            "        build_xavier_iron_subject(HEXCORE_ROOT, build_dir=BUILD_DIR / 'iron'),\n"
            "        build_briareus_v4_subject(ELENDRIL_ROOT, device='auto', scale='tiny', recipe_id='v10_briareus_v4_unified'),\n"
            "        build_briareus_v4_subject(ELENDRIL_ROOT, device='auto', scale='tiny', recipe_id='v10_transformer_unified'),\n"
            "    ]\n"
            "    report = run_ivil_suite(subjects, out_dir=OUT_DIR, run_cross_runtime=True)\n"
            "    print('REPORT:', report['output_paths'])\n"
            "    print('TOTALS:', report['totals'])\n"
            "    disc = report['agi_discovery']\n"
            "    print('SHARED BLIND SPOTS:', disc['shared_frontier_blind_spots'])\n"
            "    print('HYBRID PROPOSALS:', len(disc['donor_hybrid_proposals']))\n"
            "    if report.get('cross_runtime'):\n"
            "        print('LANGUAGE SPEEDUPS:', list(report['cross_runtime']['language_speedups'].keys()))\n"
            "        print('PARETO FRONTIERS:', {k: v['frontier'] for k, v in report['cross_runtime']['pareto_frontiers'].items()})\n"
        ),
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "gauntlet_ivil_pins": {
                "gauntlet_sha": gauntlet_sha,
                "hexcore_sha": hexcore_sha,
                "elendril_sha": elendril_sha,
            },
        },
        "cells": cells,
    }
    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
    return nb
