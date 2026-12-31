"""Generate clean SVG diagnostic figure for DIA-86 from `Experiment Result/BALAH/DIA86.json`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JSON = ROOT / "Experiment Result" / "BALAH" / "DIA86.json"
DEFAULT_OUT = ROOT / "docs" / "BALAH"


def _svg_benchmark(data: dict[str, Any]) -> str:
    panels = (
        ("Aliased POMDP %", {a: float(data["envs"]["hidden_state_pomdp"][a]["success_pct"]) for a in data["envs"]["hidden_state_pomdp"]}),
        ("Delayed-3 Return %", {a: float(data["envs"]["delayed_consequence_control"][a]["return_pct"]) for a in data["envs"]["delayed_consequence_control"]}),
        ("Key-Door Plan %", {a: float(data["envs"]["key_door_planning_world"][a]["success_pct"]) for a in data["envs"]["key_door_planning_world"]}),
    )
    arms = (
        ("random_agent", "Random", "#95a5a6"),
        ("reactive_mlp", "Reactive MLP", "#d68910"),
        ("gru_recurrent", "GRU", "#8e44ad"),
        ("causal_transformer", "Transformer", "#2980b9"),
        ("latent_world_model_planner", "World Model", "#1e8449"),
    )
    w, h = 760, 390
    pad_l, pad_r, pad_t, pad_b = 65, 30, 56, 70
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="Segoe UI, Arial, sans-serif">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="380" y="26" text-anchor="middle" font-size="16" font-weight="700" fill="#1b2631">DIA-86: Temporal World Models &amp; Multi-Step Planning</text>',
        '<text x="380" y="43" text-anchor="middle" font-size="11" fill="#566573">24 independent worlds/env; identical exploration buffers (zero peeking)</text>',
    ]
    for yv in (0, 25, 50, 75, 100):
        py = pad_t + (1.0 - yv / 100.0) * ph
        lines.append(f'<line x1="{pad_l}" y1="{py:.1f}" x2="{pad_l + pw}" y2="{py:.1f}" stroke="#ebedef" stroke-width="1"/>')
        lines.append(f'<text x="{pad_l - 8}" y="{py + 4:.1f}" text-anchor="end" font-size="11" fill="#566573">{yv}%</text>')
    gw = pw / len(panels)
    bw = (gw - 28) / len(arms)
    for pi, (plbl, pd) in enumerate(panels):
        gx = pad_l + pi * gw + 14
        for ai, (ak, _, col) in enumerate(arms):
            val = max(0.0, min(100.0, pd[ak]))
            bh = (val / 100.0) * ph
            bx = gx + ai * bw
            by = pad_t + ph - bh
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw - 3:.1f}" height="{bh:.1f}" fill="{col}" rx="2"/>')
            lines.append(f'<text x="{bx + (bw - 3)/2:.1f}" y="{max(pad_t + 10, by - 4):.1f}" text-anchor="middle" font-size="9" fill="#2c3e50">{val:.0f}</text>')
        lines.append(f'<text x="{gx + len(arms) * bw / 2:.1f}" y="{pad_t + ph + 18}" text-anchor="middle" font-size="11" font-weight="600" fill="#2c3e50">{plbl}</text>')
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
    (args.out_dir / "DIA86_TEMPORAL_BENCHMARK.svg").write_text(_svg_benchmark(data), encoding="utf-8")
    print("Wrote DIA-86 SVG figure to", args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
