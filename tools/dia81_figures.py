"""Generate clean SVG diagnostic figures for DIA-81 from `Experiment Result/BALAH/DIA81.json`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JSON = ROOT / "Experiment Result" / "BALAH" / "DIA81.json"
DEFAULT_OUT = ROOT / "docs" / "BALAH"


def _svg_benchmark(data: dict[str, Any]) -> str:
    envs = (
        ("unequal_cost_d16", "Unequal Cost", data["envs"]["unequal_cost_d16"]),
        ("noisy_delayed_d16", "Delayed-8", data["envs"]["noisy_delayed_d16"]),
        ("echo_trap_d16", "Echo Trap", data["envs"]["echo_trap_d16"]),
        ("ambiguous_rival_d16", "Decoy Rival", data["envs"]["ambiguous_rival_d16"]),
        ("switching_mechanism_d16", "Mid-Switch", data["envs"]["switching_mechanism_d16"]["switched"]),
    )
    pols = (
        ("random_policy", "Random", "#95a5a6"),
        ("standard_eig", "Std EIG", "#2980b9"),
        ("cost_norm_eig", "Cost-EIG", "#d68910"),
        ("active_falsifier", "Active Falsifier", "#1e8449"),
    )
    w, h = 760, 390
    pad_l, pad_r, pad_t, pad_b = 65, 30, 56, 70
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="Segoe UI, Arial, sans-serif">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="380" y="26" text-anchor="middle" font-size="16" font-weight="700" fill="#1b2631">DIA-81: Active Falsification Across 5 Experimental Stress Regimes</text>',
        '<text x="380" y="43" text-anchor="middle" font-size="11" fill="#566573">Test accuracy (%) at identical cost / query budgets (D=16)</text>',
    ]
    for yv in (40, 55, 70, 85, 100):
        py = pad_t + (1.0 - (yv - 40.0) / 60.0) * ph
        lines.append(f'<line x1="{pad_l}" y1="{py:.1f}" x2="{pad_l + pw}" y2="{py:.1f}" stroke="#ebedef" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l - 8}" y="{py + 4:.1f}" text-anchor="end" font-size="11" fill="#566573">{yv}%</text>')
    gw = pw / len(envs)
    bw = (gw - 22) / len(pols)
    for ei, (_, elbl, ed) in enumerate(envs):
        gx = pad_l + ei * gw + 11
        for pi, (pk, _, col) in enumerate(pols):
            val = max(40.0, float(ed[pk]["acc"]))
            bh = ((val - 40.0) / 60.0) * ph
            bx = gx + pi * bw
            by = pad_t + ph - bh
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw - 3:.1f}" height="{bh:.1f}" fill="{col}" rx="2"/>')
            lines.append(f'<text x="{bx + (bw - 3)/2:.1f}" y="{max(pad_t + 10, by - 4):.1f}" text-anchor="middle" font-size="9" fill="#2c3e50">{ed[pk]["acc"]:.0f}</text>')
        lines.append(f'<text x="{gx + len(pols) * bw / 2:.1f}" y="{pad_t + ph + 18}" text-anchor="middle" font-size="11" font-weight="600" fill="#2c3e50">{elbl}</text>')
    lx = pad_l + 65
    for pi, (_, plbl, col) in enumerate(pols):
        x0 = lx + pi * 145
        lines.append(f'<rect x="{x0}" y="{h - 28}" width="12" height="12" fill="{col}" rx="2"/>')
        lines.append(f'<text x="{x0 + 18}" y="{h - 18}" font-size="11" fill="#2c3e50">{plbl}</text>')
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=DEFAULT_JSON)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    data = json.loads(args.src.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "DIA81_FALSIFICATION_BENCHMARK.svg").write_text(_svg_benchmark(data), encoding="utf-8")
    print("Wrote DIA-81 SVG figure to", args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
