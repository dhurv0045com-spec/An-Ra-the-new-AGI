"""Generate clean SVG diagnostic figure for DIA-83 from `Experiment Result/BALAH/DIA83.json`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JSON = ROOT / "Experiment Result" / "BALAH" / "DIA83.json"
DEFAULT_OUT = ROOT / "docs" / "BALAH"


def _svg_benchmark(data: dict[str, Any]) -> str:
    envs = (
        ("noisy_parity4_gf2", "Parity-4 / GF(2)"),
        ("unseen_depth2_comp", "Depth-2 Low-N"),
        ("width_rename_transfer", "D=16→32 Rename"),
        ("shared_subexpr_stream", "Shared Subexpr"),
        ("unrelated_control", "Unrelated Ctrl"),
    )
    arms = (
        ("nearest_neighbor_knn", "kNN", "#95a5a6"),
        ("param_matched_mlp", "MLP", "#8e44ad"),
        ("scratch_bma", "Scratch BMA", "#2980b9"),
        ("episodic_retrieval_only", "Episodic Bank", "#d68910"),
        ("compositional_abstraction_engine", "Comp + GF(2)", "#1e8449"),
    )
    w, h = 780, 400
    pad_l, pad_r, pad_t, pad_b = 65, 30, 56, 70
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="Segoe UI, Arial, sans-serif">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="390" y="26" text-anchor="middle" font-size="16" font-weight="700" fill="#1b2631">DIA-83: Compositional Abstractions &amp; RANSAC-GF(2) (Accuracy %)</text>',
        '<text x="390" y="43" text-anchor="middle" font-size="11" fill="#566573">Breaking the DIA-80/82 parity-4 &amp; GF(2) wall + reusable subexpression transfer (10% noise)</text>',
    ]
    for yv in (40, 55, 70, 85, 100):
        py = pad_t + (1.0 - (yv - 40.0) / 60.0) * ph
        lines.append(f'<line x1="{pad_l}" y1="{py:.1f}" x2="{pad_l + pw}" y2="{py:.1f}" stroke="#ebedef" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l - 8}" y="{py + 4:.1f}" text-anchor="end" font-size="11" fill="#566573">{yv}%</text>')
    gw = pw / len(envs)
    bw = (gw - 22) / len(arms)
    for ei, (ek, elbl) in enumerate(envs):
        gx = pad_l + ei * gw + 11
        for ai, (ak, _, col) in enumerate(arms):
            val = max(40.0, float(data["envs"][ek][ak]["acc"]))
            bh = ((val - 40.0) / 60.0) * ph
            bx = gx + ai * bw
            by = pad_t + ph - bh
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw - 2.5:.1f}" height="{bh:.1f}" fill="{col}" rx="2"/>')
            lines.append(f'<text x="{bx + (bw - 2.5)/2:.1f}" y="{max(pad_t + 10, by - 4):.1f}" text-anchor="middle" font-size="8.5" fill="#2c3e50">{data["envs"][ek][ak]["acc"]:.0f}</text>')
        lines.append(f'<text x="{gx + len(arms) * bw / 2:.1f}" y="{pad_t + ph + 18}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#2c3e50">{elbl}</text>')
    lx = pad_l + 30
    for ai, (_, albl, col) in enumerate(arms):
        x0 = lx + ai * 135
        lines.append(f'<rect x="{x0}" y="{h - 28}" width="12" height="12" fill="{col}" rx="2"/>')
        lines.append(f'<text x="{x0 + 16}" y="{h - 18}" font-size="10.5" fill="#2c3e50">{albl}</text>')
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=DEFAULT_JSON)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    data = json.loads(args.src.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "DIA83_COMPOSITIONAL_BENCHMARK.svg").write_text(_svg_benchmark(data), encoding="utf-8")
    print("Wrote DIA-83 SVG figure to", args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
