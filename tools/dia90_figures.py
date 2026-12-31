"""Generate DIA-90 SVG integrated blueprint & leave-one-out ablation chart."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def make_svg(src: Path, out_dir: Path) -> None:
    data = json.loads(src.read_text(encoding="utf-8"))
    p = data["panels"]
    rows = [
        ("P1 Wide Bin (D=24)", p["P1_wide_compositional_bin"]["full"], p["P1_wide_compositional_bin"]["no_gf2"], "no GF(2)"),
        ("P2 Null Abstain (D=24)", p["P2_null_abstention"]["full_abstain_pct"], p["P2_null_abstention"]["no_wp_abstain_pct"], "no width prior"),
        ("P3 Subexpr Stream", p["P3_reusable_subexpr_stream"]["full"], p["P3_reusable_subexpr_stream"]["no_abs"], "no AbsLib"),
        ("P4 Non-Binary Cont.", p["P4_nonbinary_continuous"]["full"], p["P4_nonbinary_continuous"]["no_basis"], "no basis"),
        ("P5 Modular Arith.", p["P5_nonbinary_modular"]["full"], p["P5_nonbinary_modular"]["no_basis"], "no basis"),
        ("P6 Key-Door Plan", p["P6_temporal_key_door"]["full"], p["P6_temporal_key_door"]["no_wm"], "no WM/VI"),
    ]
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="880" height="390" viewBox="0 0 880 390">',
        '<rect width="880" height="390" fill="#0f172a" rx="12"/>',
        '<text x="28" y="34" fill="#f8fafc" font-family="Segoe UI,Arial" font-size="18" font-weight="bold">DIA-90 Integrated Prototype &amp; Leave-One-Out Ablations</text>',
        '<text x="28" y="54" fill="#94a3b8" font-family="Segoe UI,Arial" font-size="12">Teal = Full Integrated Blueprint   |   Red = Module Removed (Leave-One-Out Ablation)</text>',
    ]
    y = 84
    for label, full_v, abl_v, abl_lbl in rows:
        wf = max(2.0, full_v * 5.0)
        wa = max(2.0, abl_v * 5.0)
        lines.append(f'<text x="28" y="{y + 18}" fill="#e2e8f0" font-family="Segoe UI,Arial" font-size="12">{label}</text>')
        lines.append(f'<rect x="210" y="{y}" width="{wf:.1f}" height="14" rx="3" fill="#0f766e"/>')
        lines.append(f'<text x="{216 + wf:.1f}" y="{y + 11}" fill="#f8fafc" font-family="Segoe UI,Arial" font-size="10">{full_v:.1f}</text>')
        lines.append(f'<rect x="210" y="{y + 16}" width="{wa:.1f}" height="14" rx="3" fill="#dc2626"/>')
        lines.append(f'<text x="{216 + wa:.1f}" y="{y + 27}" fill="#fecaca" font-family="Segoe UI,Arial" font-size="10">{abl_v:.1f} ({abl_lbl})</text>')
        y += 45
    lines.append(f'<text x="28" y="368" fill="#94a3b8" font-family="Segoe UI,Arial" font-size="11">Verdict: {data["decision"]}  |  P7 Switch MSE: {p["P7_switching_dynamics"]["full_mse"]:.4f} vs {p["P7_switching_dynamics"]["no_wm_mse"]:.4f}  |  Replay diff: {data["replay_check"]["max_score_diff"]}</text>')
    lines.append("</svg>")
    out = out_dir / "DIA90_INTEGRATED_ABLATIONS.svg"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    args = ap.parse_args()
    make_svg(args.src, Path(__file__).resolve().parents[1] / "docs" / "BALAH")


if __name__ == "__main__":
    main()
