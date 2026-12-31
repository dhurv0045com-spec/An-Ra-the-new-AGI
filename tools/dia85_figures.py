"""Generate clean SVG lifelong-retention curve for DIA-85 from `Experiment Result/BALAH/DIA85.json`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JSON = ROOT / "Experiment Result" / "BALAH" / "DIA85.json"
DEFAULT_OUT = ROOT / "docs" / "BALAH"


def _svg_curve(data: dict[str, Any]) -> str:
    bins = data["recurring_trajectory_bins"]
    keys = list(bins.keys())
    arms = (
        ("ewc_mlp_continual", "EWC-MLP", "#8e44ad"),
        ("fresh_no_memory", "Fresh (No Mem)", "#7f8c8d"),
        ("naive_fifo_bank", "Naive FIFO", "#d68910"),
        ("lru_skillbank_v2", "LRU Bank v2", "#2980b9"),
        ("consolidated_lifelong_memory", "Consolidated Mem", "#1e8449"),
    )
    w, h = 760, 390
    pad_l, pad_r, pad_t, pad_b = 65, 30, 56, 70
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="Segoe UI, Arial, sans-serif">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="380" y="26" text-anchor="middle" font-size="16" font-weight="700" fill="#1b2631">DIA-85: Recurring Skill Accuracy Across 120 Interleaved Episodes</text>',
        '<text x="380" y="43" text-anchor="middle" font-size="11" fill="#566573">6 streams × 120 episodes, strict K_max = 12 slots, 12% label noise, drift at ep 60</text>',
    ]
    for yv in (40, 55, 70, 85, 100):
        py = pad_t + (1.0 - (yv - 40.0) / 60.0) * ph
        lines.append(f'<line x1="{pad_l}" y1="{py:.1f}" x2="{pad_l + pw}" y2="{py:.1f}" stroke="#ebedef" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l - 8}" y="{py + 4:.1f}" text-anchor="end" font-size="11" fill="#566573">{yv}%</text>')
    xs = [pad_l + (i / max(len(keys) - 1, 1)) * pw for i in range(len(keys))]
    for i, k in enumerate(keys):
        lines.append(f'<text x="{xs[i]:.1f}" y="{pad_t + ph + 18}" text-anchor="middle" font-size="10.5" fill="#2c3e50">ep {k}</text>')
    for ak, _, col in arms:
        pts = []
        for i, k in enumerate(keys):
            val = max(40.0, min(100.0, float(bins[k][ak])))
            py = pad_t + (1.0 - (val - 40.0) / 60.0) * ph
            pts.append(f"{xs[i]:.1f},{py:.1f}")
        lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.6" points="{" ".join(pts)}"/>')
        for i, k in enumerate(keys):
            val = max(40.0, min(100.0, float(bins[k][ak])))
            py = pad_t + (1.0 - (val - 40.0) / 60.0) * ph
            lines.append(f'<circle cx="{xs[i]:.1f}" cy="{py:.1f}" r="3.8" fill="{col}" stroke="#fff" stroke-width="1"/>')
    lx = pad_l + 15
    for ai, (_, albl, col) in enumerate(arms):
        x0 = lx + ai * 138
        lines.append(f'<line x1="{x0}" y1="{h - 22}" x2="{x0 + 16}" y2="{h - 22}" stroke="{col}" stroke-width="3"/>')
        lines.append(f'<text x="{x0 + 21}" y="{h - 18}" font-size="10.5" fill="#2c3e50">{albl}</text>')
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=DEFAULT_JSON)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    data = json.loads(args.src.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "DIA85_LIFELONG_CURVE.svg").write_text(_svg_curve(data), encoding="utf-8")
    print("Wrote DIA-85 SVG figure to", args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
