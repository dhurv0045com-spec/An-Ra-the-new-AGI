"""Generate DIA-87 SVG benchmark summary chart."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def make_svg(src: Path, out_dir: Path) -> None:
    data = json.loads(src.read_text(encoding="utf-8"))
    summary = data["summary"]
    order = [
        ("verified_recursive_learner", "Verified Recursive + Lib", "#0f766e"),
        ("verified_no_abs_ablation", "Verified (no abs lib)", "#0284c7"),
        ("g0_compute_matched", "G0 Compute-Matched", "#475569"),
        ("g0_ancestor", "G0 Ancestor", "#64748b"),
        ("random_curriculum", "Random Curriculum", "#d97706"),
        ("hard_only_curriculum", "Hard-Only (no replay)", "#b45309"),
        ("unverified_self_distill", "Unverified Self-Distill", "#dc2626"),
    ]
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="880" height="390" viewBox="0 0 880 390">',
        '<rect width="880" height="390" fill="#0f172a" rx="12"/>',
        '<text x="28" y="34" fill="#f8fafc" font-family="Segoe UI,Arial" font-size="18" font-weight="bold">DIA-87 Verified Recursive Learning (6 Lineages, G0 -> G3)</text>',
        '<text x="28" y="54" fill="#94a3b8" font-family="Segoe UI,Arial" font-size="12">Hard Confirmation Acc (%)  |  Null Abstention (%)  |  Anchor Retention (%)</text>',
        '<text x="240" y="78" fill="#cbd5e1" font-family="Segoe UI,Arial" font-size="11">Hard Conf Acc</text>',
        '<text x="480" y="78" fill="#cbd5e1" font-family="Segoe UI,Arial" font-size="11">Null Abstain</text>',
        '<text x="700" y="78" fill="#cbd5e1" font-family="Segoe UI,Arial" font-size="11">Noise Admitted/gen</text>',
    ]
    y = 104
    for key, label, color in order:
        if key not in summary:
            continue
        s = summary[key]
        h_w = max(2.0, s["hard_acc_pct"] * 1.9)
        n_w = max(2.0, s["null_abstain_pct"] * 1.7)
        lines.append(f'<text x="28" y="{y + 13}" fill="#e2e8f0" font-family="Segoe UI,Arial" font-size="12">{label}</text>')
        lines.append(f'<rect x="240" y="{y}" width="{h_w:.1f}" height="18" rx="4" fill="{color}"/>')
        lines.append(f'<text x="{246 + h_w:.1f}" y="{y + 13}" fill="#f8fafc" font-family="Segoe UI,Arial" font-size="11">{s["hard_acc_pct"]:.1f}%</text>')
        lines.append(f'<rect x="480" y="{y}" width="{n_w:.1f}" height="18" rx="4" fill="#334155"/>')
        lines.append(f'<rect x="480" y="{y}" width="{n_w:.1f}" height="18" rx="4" fill="{color}" opacity="0.72"/>')
        lines.append(f'<text x="{486 + n_w:.1f}" y="{y + 13}" fill="#f8fafc" font-family="Segoe UI,Arial" font-size="11">{s["null_abstain_pct"]:.1f}%</text>')
        lines.append(f'<text x="710" y="{y + 13}" fill="#fde68a" font-family="Segoe UI,Arial" font-size="12">{s["noise_accepted_mean"]:.2f}</text>')
        y += 37
    lines.append(f'<text x="28" y="370" fill="#94a3b8" font-family="Segoe UI,Arial" font-size="11">Verdict: {data["decision"]}  |  Monotonic lineages: {data["monotonic_lineages"]}  |  Cold replay diff: {data["replay_check"]["max_score_diff"]}</text>')
    lines.append("</svg>")
    out_path = out_dir / "DIA87_RECURSIVE_BENCHMARK.svg"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    args = ap.parse_args()
    make_svg(args.src, Path(__file__).resolve().parents[1] / "docs" / "BALAH")


if __name__ == "__main__":
    main()
