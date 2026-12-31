"""Generate clean SVG diagnostic figures for DIA-79 from `Experiment Result/BALAH/DIA79.json`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JSON = ROOT / "Experiment Result" / "BALAH" / "DIA79.json"
DEFAULT_OUT = ROOT / "docs" / "BALAH"

COLORS = {
    "baseline_dia78": "#c0392b",
    "width_prior_bma": "#1e8449",
    "split_verify_bma": "#7d3c98",
    "crossfit_bma": "#2980b9",
    "hybrid_width_crossfit": "#117864",
    "empirical_null_cal": "#d68910",
    "sequential_evalue_bma": "#5d6d7e",
    "learned_null_bma": "#af7ac5",
}
LABELS = {
    "baseline_dia78": "DIA-78 Raw",
    "width_prior_bma": "Width-Prior",
    "split_verify_bma": "Split-Verify",
    "crossfit_bma": "4-Fold OOF",
    "hybrid_width_crossfit": "Hybrid WP+CF",
    "empirical_null_cal": "Perm-Null",
    "sequential_evalue_bma": "Seq E-Value",
    "learned_null_bma": "Learned Null",
}


def _svg_tradeoff(data: dict[str, Any]) -> str:
    w, h = 760, 420
    pad_l, pad_r, pad_t, pad_b = 75, 40, 58, 65
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="Segoe UI, Arial, sans-serif">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="380" y="28" text-anchor="middle" font-size="16" font-weight="700" fill="#1b2631">DIA-79B (D=64): Fair-Noise Abstention vs Structured Accuracy</text>',
        '<text x="380" y="46" text-anchor="middle" font-size="11" fill="#566573">Target zone: upper-right (abstain >= 80% on fair Bernoulli(0.5) while preserving structured accuracy)</text>',
        # Target zone shading (x >= 80%, y >= 72%)
    ]
    tx = pad_l + 0.80 * pw
    ty = pad_t + (1.0 - (72.0 - 50.0) / 35.0) * ph
    lines.append(f'<rect x="{tx:.1f}" y="{pad_t}" width="{pad_l + pw - tx:.1f}" height="{ty - pad_t:.1f}" fill="#eafaf1" stroke="#27ae60" stroke-dasharray="4,3" stroke-width="1"/>')
    lines.append(f'<text x="{tx + 6:.1f}" y="{pad_t + 16}" font-size="10" fill="#1e8449" font-weight="600">Target Zone</text>')

    for xv in (0, 20, 40, 60, 80, 100):
        px = pad_l + (xv / 100.0) * pw
        lines.append(f'<line x1="{px:.1f}" y1="{pad_t}" x2="{px:.1f}" y2="{pad_t + ph}" stroke="#ebedef" stroke-width="1"/>')
        lines.append(f'<text x="{px:.1f}" y="{pad_t + ph + 18}" text-anchor="middle" font-size="11" fill="#566573">{xv}%</text>')
    for yv in (50, 60, 70, 80, 85):
        py = pad_t + (1.0 - (yv - 50.0) / 35.0) * ph
        lines.append(f'<line x1="{pad_l}" y1="{py:.1f}" x2="{pad_l + pw}" y2="{py:.1f}" stroke="#ebedef" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l - 8}" y="{py + 4:.1f}" text-anchor="end" font-size="11" fill="#566573">{yv}%</text>')

    lines.append(f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="none" stroke="#aab7b8" stroke-width="1.2"/>')
    lines.append(f'<text x="{pad_l + pw / 2:.1f}" y="{h - 18}" text-anchor="middle" font-size="12" font-weight="600" fill="#2c3e50">D=64 Fair Bernoulli(0.5) Abstention (w_null &gt; 0.50)</text>')
    lines.append(f'<text x="22" y="{pad_t + ph / 2:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#2c3e50" transform="rotate(-90 22 {pad_t + ph / 2:.1f})">D=64 Structured Accuracy (72 worlds)</text>')

    st = data["dia79b"]["structured"]
    bn = data["dia79b"]["controls"]["bernoulli_fair"]
    for m, lbl in LABELS.items():
        if m not in st or m not in bn:
            continue
        xv = float(bn[m]["abstain_at_50_pct"])
        yv = max(50.0, min(85.0, float(st[m]["acc"])))
        px = pad_l + (xv / 100.0) * pw
        py = pad_t + (1.0 - (yv - 50.0) / 35.0) * ph
        col = COLORS[m]
        dy = -10 if m not in ("crossfit_bma", "split_verify_bma") else 16
        anchor = "end" if xv > 82 else ("start" if xv < 20 else "middle")
        dx = -8 if anchor == "end" else (8 if anchor == "start" else 0)
        lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="7" fill="{col}" stroke="#fff" stroke-width="1.5"/>')
        lines.append(f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" text-anchor="{anchor}" font-size="10.5" font-weight="600" fill="{col}">{lbl} ({xv:.1f}%, {st[m]["acc"]:.1f}%)</text>')

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def _svg_controls(data: dict[str, Any]) -> str:
    ctrls = ("bernoulli_fair", "shuffled_labels", "biased_random", "correlated_distractors", "unidentifiable")
    c_labels = ("Fair Bern", "Shuffled", "Biased 0.8", "Corr-Dist", "Unident.")
    arms = ("baseline_dia78", "width_prior_bma", "crossfit_bma", "hybrid_width_crossfit")
    w, h = 760, 400
    pad_l, pad_r, pad_t, pad_b = 65, 30, 62, 72
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="Segoe UI, Arial, sans-serif">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="380" y="26" text-anchor="middle" font-size="16" font-weight="700" fill="#1b2631">DIA-79B (D=64): Abstention Across Adversarial Null Controls</text>',
        '<text x="380" y="44" text-anchor="middle" font-size="11" fill="#566573">Dashed line = 80% target abstention threshold (w_null &gt; 0.50)</text>',
    ]
    for yv in (0, 20, 40, 60, 80, 100):
        py = pad_t + (1.0 - yv / 100.0) * ph
        stroke = "#27ae60" if yv == 80 else "#ebedef"
        dash = ' stroke-dasharray="5,3"' if yv == 80 else ""
        lines.append(f'<line x1="{pad_l}" y1="{py:.1f}" x2="{pad_l + pw}" y2="{py:.1f}" stroke="{stroke}" stroke-width="1.2"{dash}/>')
        lines.append(f'<text x="{pad_l - 8}" y="{py + 4:.1f}" text-anchor="end" font-size="11" fill="#566573">{yv}%</text>')

    gw = pw / len(ctrls)
    bw = (gw - 22) / len(arms)
    for ci, (ct, clbl) in enumerate(zip(ctrls, c_labels, strict=True)):
        gx = pad_l + ci * gw + 11
        for ai, m in enumerate(arms):
            val = float(data["dia79b"]["controls"][ct][m]["abstain_at_50_pct"])
            bh = (val / 100.0) * ph
            bx = gx + ai * bw
            by = pad_t + ph - bh
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw - 3:.1f}" height="{bh:.1f}" fill="{COLORS[m]}" rx="2"/>')
            lines.append(f'<text x="{bx + (bw - 3)/2:.1f}" y="{max(pad_t + 10, by - 4):.1f}" text-anchor="middle" font-size="9" fill="#2c3e50">{val:.0f}</text>')
        lines.append(f'<text x="{gx + len(arms) * bw / 2:.1f}" y="{pad_t + ph + 18}" text-anchor="middle" font-size="11" font-weight="600" fill="#2c3e50">{clbl}</text>')

    # Legend
    lx = pad_l + 60
    for ai, m in enumerate(arms):
        x0 = lx + ai * 155
        lines.append(f'<rect x="{x0}" y="{h - 28}" width="12" height="12" fill="{COLORS[m]}" rx="2"/>')
        lines.append(f'<text x="{x0 + 18}" y="{h - 18}" font-size="11" fill="#2c3e50">{LABELS[m]}</text>')
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=DEFAULT_JSON)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    data = json.loads(args.src.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "DIA79_CALIBRATION_TRADEOFF.svg").write_text(_svg_tradeoff(data), encoding="utf-8")
    (args.out_dir / "DIA79_ADVERSARIAL_CONTROLS.svg").write_text(_svg_controls(data), encoding="utf-8")
    print("Wrote DIA-79 SVG figures to", args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
