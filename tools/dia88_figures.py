"""Generate DIA-88 SVG cross-domain benchmark chart."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def make_svg(src: Path, out_dir: Path) -> None:
    data = json.loads(src.read_text(encoding="utf-8"))
    by_dom = data["by_domain"]
    arms = [
        ("janus_shared_core", "Janus Shared", "#0f766e"),
        ("janus_no_transfer_ablation", "No-Transfer", "#0284c7"),
        ("mlp_scratch", "MLP Scratch", "#d97706"),
        ("knn_memory", "kNN", "#64748b"),
    ]
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="900" height="400" viewBox="0 0 900 400">',
        '<rect width="900" height="400" fill="#0f172a" rx="12"/>',
        '<text x="28" y="34" fill="#f8fafc" font-family="Segoe UI,Arial" font-size="18" font-weight="bold">DIA-88 Cross-Domain Generalization (4 Source + 2 Held-Out Non-Binary Domains)</text>',
        '<text x="28" y="54" fill="#94a3b8" font-family="Segoe UI,Arial" font-size="12">Unified score (0-100): Acc% for cls, max(0, 1 - RMSE/std_y)% for reg</text>',
    ]
    x_leg = 28
    for _, label, col in arms:
        lines.append(f'<rect x="{x_leg}" y="68" width="12" height="12" rx="2" fill="{col}"/>')
        lines.append(f'<text x="{x_leg + 18}" y="79" fill="#e2e8f0" font-family="Segoe UI,Arial" font-size="11">{label}</text>')
        x_leg += 130

    y = 104
    for dom, vals in by_dom.items():
        tag = f"{dom} *" if dom in ("mod_arithmetic", "physics_1d") else dom
        lines.append(f'<text x="28" y="{y + 20}" fill="#f1f5f9" font-family="Segoe UI,Arial" font-size="12">{tag}</text>')
        for ai, (ak, _, col) in enumerate(arms):
            sc = vals.get(ak, 0.0)
            w = max(2.0, sc * 5.6)
            yy = y + ai * 9
            lines.append(f'<rect x="220" y="{yy}" width="{w:.1f}" height="7" rx="2" fill="{col}"/>')
            lines.append(f'<text x="{226 + w:.1f}" y="{yy + 7}" fill="#cbd5e1" font-family="Segoe UI,Arial" font-size="9">{sc:.1f}</text>')
        y += 45
    lines.append(f'<text x="28" y="384" fill="#94a3b8" font-family="Segoe UI,Arial" font-size="11">* = Permanently held-out domain  |  Verdict: {data["decision"]}  |  Cold replay diff: {data["replay_check"]["max_score_diff"]}</text>')
    lines.append("</svg>")
    out = out_dir / "DIA88_CROSS_DOMAIN.svg"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    args = ap.parse_args()
    make_svg(args.src, Path(__file__).resolve().parents[1] / "docs" / "BALAH")


if __name__ == "__main__":
    main()
