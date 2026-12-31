"""Generate DIA-89 SVG scaling & Pareto chart."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def make_svg(src: Path, out_dir: Path) -> None:
    data = json.loads(src.read_text(encoding="utf-8"))
    summary = data["summary"]
    sn = data["scale_n"]
    sd = data["scale_d"]

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="900" height="390" viewBox="0 0 900 390">',
        '<rect width="900" height="390" fill="#0f172a" rx="12"/>',
        '<text x="28" y="34" fill="#f8fafc" font-family="Segoe UI,Arial" font-size="18" font-weight="bold">DIA-89 Architecture Organization &amp; Scaling Curves</text>',
        '<text x="28" y="54" fill="#94a3b8" font-family="Segoe UI,Arial" font-size="12">Easy+Hard Accuracy (%) vs Median Latency (ms)  |  Scaling in N (D=16) and D (N=48)</text>',
    ]
    # Left panel: architectures bar chart
    order = [
        ("adaptive_compute_router", "Adaptive Router", "#0f766e"),
        ("shared_latent_workspace", "Shared Workspace", "#0284c7"),
        ("parallel_ensemble", "Parallel Ensemble", "#6366f1"),
        ("sequential_pipeline", "Sequential Pipe", "#8b5cf6"),
        ("monolithic_mlp", "Monolithic MLP", "#dc2626"),
    ]
    y = 88
    for key, label, col in order:
        s = summary[key]
        w = max(2.0, s["eh_mean_acc_pct"] * 2.1)
        lines.append(f'<text x="28" y="{y + 14}" fill="#e2e8f0" font-family="Segoe UI,Arial" font-size="11">{label}</text>')
        lines.append(f'<rect x="155" y="{y}" width="{w:.1f}" height="18" rx="4" fill="{col}"/>')
        lines.append(f'<text x="{162 + w:.1f}" y="{y + 13}" fill="#f8fafc" font-family="Segoe UI,Arial" font-size="11">{s["eh_mean_acc_pct"]:.1f}% ({s["median_ms"]:.1f} ms)</text>')
        y += 32

    # Right panels: N scaling & D scaling text tables/bars
    lines.append('<text x="520" y="92" fill="#f1f5f9" font-family="Segoe UI,Arial" font-size="13" font-weight="bold">Scaling in N (D=16)</text>')
    yy = 116
    for n_k, vals in sn.items():
        lines.append(f'<text x="520" y="{yy}" fill="#cbd5e1" font-family="Segoe UI,Arial" font-size="11">N={n_k:>3}: Router {vals["adaptive_compute_router"]:.1f}% | Ens {vals["parallel_ensemble"]:.1f}% | MLP {vals["monolithic_mlp"]:.1f}%</text>')
        yy += 22

    lines.append('<text x="520" y="232" fill="#f1f5f9" font-family="Segoe UI,Arial" font-size="13" font-weight="bold">Scaling in D (N=48)</text>')
    yy = 256
    for d_k, vals in sd.items():
        lines.append(f'<text x="520" y="{yy}" fill="#cbd5e1" font-family="Segoe UI,Arial" font-size="11">D={d_k:>2}: Router {vals["adaptive_compute_router"]:.1f}% | Ens {vals["parallel_ensemble"]:.1f}% | MLP {vals["monolithic_mlp"]:.1f}%</text>')
        yy += 22

    lines.append(f'<text x="28" y="368" fill="#94a3b8" font-family="Segoe UI,Arial" font-size="11">Verdict: {data["decision"]}  |  Latency cut vs parallel: {data["median_latency_reduction_vs_parallel_pct"]:.1f}%  |  Cold replay diff: {data["replay_check"]["max_score_diff"]}</text>')
    lines.append("</svg>")
    out = out_dir / "DIA89_ARCH_SCALING.svg"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    args = ap.parse_args()
    make_svg(args.src, Path(__file__).resolve().parents[1] / "docs" / "BALAH")


if __name__ == "__main__":
    main()
