"""Generate clean SVG diagnostic figures for DIA-80 from `Experiment Result/BALAH/DIA80.json`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JSON = ROOT / "Experiment Result" / "BALAH" / "DIA80.json"
DEFAULT_OUT = ROOT / "docs" / "BALAH"

ARM_LABELS = (
    ("random16", "Random-16", "#95a5a6"),
    ("mi16", "MI-16 (1st)", "#7f8c8d"),
    ("bayes_order2_evidence", "Bayes-Ord2 (0p)", "#16a085"),
    ("fixed_interaction_energy", "Energy (0p)", "#d68910"),
    ("fixed_walsh_z_max", "Walsh-Z (0p)", "#e67e22"),
    ("fixed_walsh_ev_max", "Walsh-EV (0p)", "#d35400"),
    ("linear_walsh_learned", "Linear (19p)", "#2980b9"),
    ("tree_walsh_learned", "GBDT (32t)", "#1f618d"),
    ("frozen_proj_scout", "Frozen-97p", "#af7ac5"),
    ("mlp_local_no_msg", "Local-MLP", "#8e44ad"),
    ("novascout_g0", "Scout-G0", "#27ae60"),
    ("novascout_g1", "Scout-G1", "#1e8449"),
)


def _svg_benchmark(data: dict[str, Any]) -> str:
    d64 = data["dia80a"]["d64"]
    w, h = 780, 440
    pad_l, pad_r, pad_t, pad_b = 155, 55, 56, 48
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="Segoe UI, Arial, sans-serif">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="390" y="26" text-anchor="middle" font-size="16" font-weight="700" fill="#1b2631">DIA-80A (D=64): Matched Competitor Accuracy (72 Worlds, 15% Noise)</text>',
        '<text x="390" y="43" text-anchor="middle" font-size="11" fill="#566573">All selectors share identical top-16 budget and calibrated width-adjusted System-2 BMA</text>',
    ]
    for xv in (50, 60, 70, 80, 90):
        px = pad_l + ((xv - 50.0) / 40.0) * pw
        lines.append(f'<line x1="{px:.1f}" y1="{pad_t}" x2="{px:.1f}" y2="{pad_t + ph}" stroke="#ebedef" stroke-width="1"/>')
        lines.append(f'<text x="{px:.1f}" y="{pad_t + ph + 18}" text-anchor="middle" font-size="11" fill="#566573">{xv}%</text>')

    rh = ph / len(ARM_LABELS)
    for i, (key, lbl, col) in enumerate(ARM_LABELS):
        acc = float(d64[key]["acc"])
        wr = float(d64[key]["wire_recall_pct"])
        by = pad_t + i * rh + 4
        bh = rh - 8
        bw = max(2.0, ((acc - 50.0) / 40.0) * pw)
        lines.append(f'<text x="{pad_l - 8}" y="{by + bh / 2 + 4:.1f}" text-anchor="end" font-size="11" font-weight="600" fill="#2c3e50">{lbl}</text>')
        lines.append(f'<rect x="{pad_l}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{col}" rx="2"/>')
        lines.append(f'<text x="{pad_l + bw + 6:.1f}" y="{by + bh / 2 + 4:.1f}" font-size="10" fill="#1b2631">{acc:.1f}% (WR {wr:.0f}%)</text>')
    lines.append(f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="none" stroke="#aab7b8" stroke-width="1.2"/>')
    lines.append(f'<text x="{pad_l + pw / 2:.1f}" y="{h - 12}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#2c3e50">D=64 Test Accuracy (%) | WR = Top-16 True Wire Recall</text>')
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def _svg_ood(data: dict[str, Any]) -> str:
    ood = data["dia80c"]
    regimes = (("d96_zeroshot", "D=96 Zero-Shot"), ("parity4_d32", "Parity-4 (Blind)"), ("high_noise_30pct", "30% Noise D=64"), ("correlated_x_d64", "Corr-X D=64"))
    arms = (("fixed_walsh_ev_max", "Walsh-EV (0p)", "#d35400"), ("linear_walsh_learned", "Linear (19p)", "#2980b9"), ("mlp_local_no_msg", "Local-MLP", "#8e44ad"), ("novascout_g1", "Scout-G1", "#1e8449"))
    w, h = 760, 390
    pad_l, pad_r, pad_t, pad_b = 65, 30, 58, 70
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="Segoe UI, Arial, sans-serif">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="380" y="26" text-anchor="middle" font-size="16" font-weight="700" fill="#1b2631">DIA-80C: Out-of-Distribution Stress Tests (Accuracy %)</text>',
        '<text x="380" y="43" text-anchor="middle" font-size="11" fill="#566573">Parity-4 has zero 1st/2nd/3rd-order Walsh marginals, exposing the mathematical blind spot</text>',
    ]
    for yv in (50, 60, 70, 80, 90):
        py = pad_t + (1.0 - (yv - 50.0) / 40.0) * ph
        lines.append(f'<line x1="{pad_l}" y1="{py:.1f}" x2="{pad_l + pw}" y2="{py:.1f}" stroke="#ebedef" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l - 8}" y="{py + 4:.1f}" text-anchor="end" font-size="11" fill="#566573">{yv}%</text>')
    gw = pw / len(regimes)
    bw = (gw - 26) / len(arms)
    for ri, (rk, rlbl) in enumerate(regimes):
        gx = pad_l + ri * gw + 13
        for ai, (ak, _, col) in enumerate(arms):
            val = max(50.0, float(ood[rk][ak]["acc"]))
            bh = ((val - 50.0) / 40.0) * ph
            bx = gx + ai * bw
            by = pad_t + ph - bh
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw - 3:.1f}" height="{bh:.1f}" fill="{col}" rx="2"/>')
            lines.append(f'<text x="{bx + (bw - 3)/2:.1f}" y="{max(pad_t + 10, by - 4):.1f}" text-anchor="middle" font-size="9" fill="#2c3e50">{ood[rk][ak]["acc"]:.1f}</text>')
        lines.append(f'<text x="{gx + len(arms) * bw / 2:.1f}" y="{pad_t + ph + 18}" text-anchor="middle" font-size="11" font-weight="600" fill="#2c3e50">{rlbl}</text>')
    lx = pad_l + 70
    for ai, (_, albl, col) in enumerate(arms):
        x0 = lx + ai * 145
        lines.append(f'<rect x="{x0}" y="{h - 28}" width="12" height="12" fill="{col}" rx="2"/>')
        lines.append(f'<text x="{x0 + 18}" y="{h - 18}" font-size="11" fill="#2c3e50">{albl}</text>')
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=DEFAULT_JSON)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    data = json.loads(args.src.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "DIA80_COMPETITOR_BENCHMARK.svg").write_text(_svg_benchmark(data), encoding="utf-8")
    (args.out_dir / "DIA80_OOD_STRESS.svg").write_text(_svg_ood(data), encoding="utf-8")
    print("Wrote DIA-80 SVG figures to", args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
