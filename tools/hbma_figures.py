"""Generate 3 SVG figures directly from `Experiment Result/BALAH/DIA73.json`."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "Experiment Result" / "BALAH" / "DIA73.json"
OUT = ROOT / "docs" / "BALAH"

PALETTE = {
    "bg": "#fafaf9",
    "ink": "#1c1917",
    "muted": "#57534e",
    "grid": "#e7e5e4",
    "blue": "#2563eb",
    "teal": "#0d9488",
    "amber": "#d97706",
    "red": "#dc2626",
    "slate": "#64748b",
    "purple": "#7c3aed",
}


def _wrap(w: int, h: int, title: str, subtitle: str, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'font-family="Segoe UI, system-ui, -apple-system, sans-serif">'
        f'<rect width="{w}" height="{h}" fill="{PALETTE["bg"]}" rx="8"/>'
        f'<text x="28" y="34" font-size="18" font-weight="700" fill="{PALETTE["ink"]}">{title}</text>'
        f'<text x="28" y="54" font-size="12" fill="{PALETTE["muted"]}">{subtitle}</text>'
        f"{body}</svg>\n"
    )


def make_speedup_svg(data: dict) -> str:
    a = data["dia73a"]
    ms_ref = float(a["median_ms_ref"])
    ms_fast = float(a["median_ms_fast"])
    max_ms = max(ms_ref, ms_fast, 1.0) * 1.18
    body = [
        f'<text x="64" y="102" font-size="13" font-weight="600" fill="{PALETTE["ink"]}">DIA-72 Dense EIG (from scratch)</text>',
        f'<rect x="64" y="112" width="{ms_ref / max_ms * 560:.1f}" height="38" rx="4" fill="{PALETTE["slate"]}"/>',
        f'<text x="{72 + ms_ref / max_ms * 560:.1f}" y="136" font-size="13" font-weight="700" fill="{PALETTE["ink"]}">{ms_ref:.1f} ms</text>',
        f'<text x="64" y="182" font-size="13" font-weight="600" fill="{PALETTE["ink"]}">DIA-73 IncrementalBMA (exact)</text>',
        f'<rect x="64" y="192" width="{ms_fast / max_ms * 560:.1f}" height="38" rx="4" fill="{PALETTE["teal"]}"/>',
        f'<text x="{72 + ms_fast / max_ms * 560:.1f}" y="216" font-size="13" font-weight="700" fill="{PALETTE["ink"]}">{ms_fast:.1f} ms ({a["median_speedup"]:.2f}x faster)</text>',
        f'<text x="64" y="264" font-size="11.5" fill="{PALETTE["muted"]}">Exact parity across {a["n_worlds"]} worlds: max EIG diff = {a["max_eig_diff"]:.2e} | max pred diff = {a["max_pred_diff"]:.2e} | identical rows = {a["same_rows_pct"]:.1f}%</text>',
    ]
    return _wrap(
        780,
        296,
        "DIA-73A | IncrementalBMA Exact Parity & Speedup",
        "Median wall time per 24-step dense echo-safe active discovery world (15% flips, 1 CPU thread)",
        "".join(body),
    )


def make_hierarchical_svg(data: dict) -> str:
    b96 = data["dia73b"]["by_family_n96"]
    fams = ["novel", "parity4", "fork", "cascade", "major_pairs", "unseen_gated6", "unseen_comp6"]
    labels = ["novel", "parity4", "fork", "cascade", "maj_pairs", "gated6", "comp6"]
    arms = [
        ("flat_bma", "Flat (<=4)", PALETTE["slate"]),
        ("gated_bma", "T1+T2 Gated", PALETTE["amber"]),
        ("comp_bma", "T1+T3 Comp", PALETTE["purple"]),
        ("hier_bma", "Full Hier", PALETTE["teal"]),
    ]
    body = []
    for ci, (nk, ntitle, oy) in enumerate((("0%", "Clean (0% flips, N=96)", 86), ("15%", "Noisy (15% flips, N=96)", 256))):
        body.append(f'<text x="410" y="{oy}" text-anchor="middle" font-size="12.5" font-weight="600" fill="{PALETTE["ink"]}">{ntitle}</text>')
        for gv in (50, 75, 100):
            yy = oy + 112 - (gv - 50) * 1.9
            body.append(f'<line x1="60" y1="{yy:.1f}" x2="778" y2="{yy:.1f}" stroke="{PALETTE["grid"]}"/>')
            body.append(f'<text x="52" y="{yy+3:.1f}" text-anchor="end" font-size="9.5" fill="{PALETTE["muted"]}">{gv}%</text>')
        for fi, (fk, flbl) in enumerate(zip(fams, labels, strict=True)):
            gx = 72 + fi * 101
            for ai, (ak, _, col) in enumerate(arms):
                val = float(b96[fk][nk][ak])
                bh = max(2.0, (val - 50.0) * 1.9)
                bx = gx + ai * 20
                by = oy + 112 - bh
                body.append(f'<rect x="{bx}" y="{by:.1f}" width="17" height="{bh:.1f}" rx="2" fill="{col}"/>')
                body.append(f'<text x="{bx+8.5}" y="{by-2.5:.1f}" text-anchor="middle" font-size="6.8" fill="{PALETTE["ink"]}">{val:.0f}</text>')
            body.append(f'<text x="{gx+37}" y="{oy+126}" text-anchor="middle" font-size="10" fill="{PALETTE["ink"]}">{flbl}</text>')
        if ci == 0:
            body.append(f'<line x1="370" y1="92" x2="370" y2="372" stroke="{PALETTE["amber"]}" stroke-dasharray="4,4" opacity="0.6"/>')
    lx = 195
    for _, albl, col in arms:
        body.append(f'<rect x="{lx}" y="404" width="12" height="12" rx="2" fill="{col}"/>')
        body.append(f'<text x="{lx+17}" y="414" font-size="11" fill="{PALETTE["ink"]}">{albl}</text>')
        lx += 118
    return _wrap(
        820,
        436,
        "DIA-73B | Hierarchical Compositional BMA Across 7 Families (N=96)",
        "Left of dashed line: order-<=4 guard families | Right: higher-order 6-to-7-input families",
        "".join(body),
    )


def make_active96_svg(data: dict) -> str:
    cs = data["dia73c"]["summary"]
    echo = data["dia73c"]["echo"]["all"]
    arms = [
        ("passive96_flat", "Pass Flat", PALETTE["slate"]),
        ("passive96_hier", "Pass Hier", PALETTE["amber"]),
        ("active96_flat_eig", "Act Flat", PALETTE["purple"]),
        ("active96_hier_eig", "Act Hier", PALETTE["blue"]),
    ]
    panels = [
        ("0% (All 7)", cs["0%"]["all"], 58),
        ("15% (All 7)", cs["15%"]["all"], 258),
        ("15% (Higher-4)", cs["15%"]["higher_order"], 458),
    ]
    body = []
    for ptitle, pdict, ox in panels:
        body.append(f'<text x="{ox+84}" y="86" text-anchor="middle" font-size="12" font-weight="600" fill="{PALETTE["ink"]}">{ptitle}</text>')
        for gv in (50, 75, 100):
            yy = 278 - (gv - 50) * 3.4
            body.append(f'<line x1="{ox}" y1="{yy:.1f}" x2="{ox+168}" y2="{yy:.1f}" stroke="{PALETTE["grid"]}"/>')
            if ox == 58:
                body.append(f'<text x="{ox-6}" y="{yy+3:.1f}" text-anchor="end" font-size="9.5" fill="{PALETTE["muted"]}">{gv}%</text>')
        for ai, (ak, _, col) in enumerate(arms):
            val = float(pdict[ak]["acc"])
            bh = max(2.0, (val - 50.0) * 3.4)
            bx = ox + 10 + ai * 38
            by = 278 - bh
            body.append(f'<rect x="{bx}" y="{by:.1f}" width="30" height="{bh:.1f}" rx="2" fill="{col}"/>')
            body.append(f'<text x="{bx+15}" y="{by-3.5:.1f}" text-anchor="middle" font-size="8.2" fill="{PALETTE["ink"]}">{val:.1f}</text>')
    # Panel 4: Echo stressor
    ex = 656
    body.append(f'<text x="{ex+54}" y="86" text-anchor="middle" font-size="12" font-weight="600" fill="{PALETTE["ink"]}">Echo 15% (Hi)</text>')
    for gv in (50, 75, 100):
        yy = 278 - (gv - 50) * 3.4
        body.append(f'<line x1="{ex}" y1="{yy:.1f}" x2="{ex+108}" y2="{yy:.1f}" stroke="{PALETTE["grid"]}"/>')
    for ai, (ak, col) in enumerate((("passive96_hier", PALETTE["amber"]), ("active96_hier_eig", PALETTE["teal"]))):
        val = float(echo[ak]["acc"])
        bh = max(2.0, (val - 50.0) * 3.4)
        bx = ex + 14 + ai * 44
        by = 278 - bh
        body.append(f'<rect x="{bx}" y="{by:.1f}" width="34" height="{bh:.1f}" rx="2" fill="{col}"/>')
        body.append(f'<text x="{bx+17}" y="{by-3.5:.1f}" text-anchor="middle" font-size="8.5" fill="{PALETTE["ink"]}">{val:.1f}</text>')
    lx = 155
    for _, albl, col in arms:
        body.append(f'<rect x="{lx}" y="318" width="12" height="12" rx="2" fill="{col}"/>')
        body.append(f'<text x="{lx+17}" y="328" font-size="11" fill="{PALETTE["ink"]}">{albl}</text>')
        lx += 118
    body.append(f'<rect x="{lx}" y="318" width="12" height="12" rx="2" fill="{PALETTE["teal"]}"/>')
    body.append(f'<text x="{lx+17}" y="328" font-size="11" fill="{PALETTE["ink"]}">Act Hier (Echo)</text>')
    return _wrap(
        820,
        356,
        "DIA-73C | Equal 96-Label Echo-Safe Active vs Passive Discovery",
        "84 main worlds (48 init + 48 distinct queries) and 24 higher-order 15% echo worlds",
        "".join(body),
    )


def main() -> int:
    data = json.loads(SRC.read_text(encoding="utf-8"))
    (OUT / "DIA73_SPEEDUP.svg").write_text(make_speedup_svg(data), encoding="utf-8")
    (OUT / "DIA73_HIERARCHICAL.svg").write_text(make_hierarchical_svg(data), encoding="utf-8")
    (OUT / "DIA73_ACTIVE_96.svg").write_text(make_active96_svg(data), encoding="utf-8")
    print("WROTE DIA73_SPEEDUP.svg, DIA73_HIERARCHICAL.svg, DIA73_ACTIVE_96.svg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
