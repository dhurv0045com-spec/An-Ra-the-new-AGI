"""Generate clean SVG diagnostic figure for DIA-84 from `Experiment Result/BALAH/DIA84.json`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JSON = ROOT / "Experiment Result" / "BALAH" / "DIA84.json"
DEFAULT_OUT = ROOT / "docs" / "BALAH"


def _svg_benchmark(data: dict[str, Any]) -> str:
    envs = (
        ("confounded_spurious", "Confounded"),
        ("mediator_chain", "Mediator"),
        ("collider_and_multi_cause", "Child + Multi"),
        ("combined_144", "Combined 144w"),
    )
    learners = (
        ("observational_bma", "Obs Only", "#c0392b"),
        ("random_int_learner", "Random do()", "#95a5a6"),
        ("corr_targeted_int", "Corr do()", "#d68910"),
        ("classical_pc_ate", "PC-ATE", "#2980b9"),
        ("causal_eig_scm", "Causal-EIG", "#1e8449"),
    )
    w, h = 760, 390
    pad_l, pad_r, pad_t, pad_b = 65, 30, 56, 70
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="Segoe UI, Arial, sans-serif">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="380" y="26" text-anchor="middle" font-size="16" font-weight="700" fill="#1b2631">DIA-84: Causal Parent Recovery F1 Under Costed do() Interventions</text>',
        '<text x="380" y="43" text-anchor="middle" font-size="11" fill="#566573">All observed variable indices randomly permuted (strict anti-leakage); B_int = 32</text>',
    ]
    for yv in (0, 20, 40, 60, 80, 100):
        py = pad_t + (1.0 - yv / 100.0) * ph
        lines.append(f'<line x1="{pad_l}" y1="{py:.1f}" x2="{pad_l + pw}" y2="{py:.1f}" stroke="#ebedef" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l - 8}" y="{py + 4:.1f}" text-anchor="end" font-size="11" fill="#566573">{yv / 100.0:.1f}</text>')
    gw = pw / len(envs)
    bw = (gw - 24) / len(learners)
    for ei, (ek, elbl) in enumerate(envs):
        gx = pad_l + ei * gw + 12
        for li, (lk, _, col) in enumerate(learners):
            val = float(data["envs"][ek][lk]["parent_f1"]) * 100.0
            bh = (val / 100.0) * ph
            bx = gx + li * bw
            by = pad_t + ph - bh
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw - 3:.1f}" height="{bh:.1f}" fill="{col}" rx="2"/>')
            lines.append(f'<text x="{bx + (bw - 3)/2:.1f}" y="{max(pad_t + 10, by - 4):.1f}" text-anchor="middle" font-size="9" fill="#2c3e50">{val / 100.0:.2f}</text>')
        lines.append(f'<text x="{gx + len(learners) * bw / 2:.1f}" y="{pad_t + ph + 18}" text-anchor="middle" font-size="11" font-weight="600" fill="#2c3e50">{elbl}</text>')
    lx = pad_l + 40
    for li, (_, llbl, col) in enumerate(learners):
        x0 = lx + li * 130
        lines.append(f'<rect x="{x0}" y="{h - 28}" width="12" height="12" fill="{col}" rx="2"/>')
        lines.append(f'<text x="{x0 + 16}" y="{h - 18}" font-size="10.5" fill="#2c3e50">{llbl}</text>')
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=DEFAULT_JSON)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    data = json.loads(args.src.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "DIA84_CAUSAL_BENCHMARK.svg").write_text(_svg_benchmark(data), encoding="utf-8")
    print("Wrote DIA-84 SVG figure to", args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
