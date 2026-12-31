"""Generate 3 SVG figures directly from `Experiment Result/BALAH/DIA74.json`."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "Experiment Result" / "BALAH" / "DIA74.json"
OUT = ROOT / "docs" / "BALAH"

PALETTE = {
    "bg": "#fafaf9",
    "ink": "#1c1917",
    "muted": "#57534e",
    "grid": "#e7e5e4",
    "blue": "#2563eb",
    "teal": "#0d9488",
    "amber": "#d97706",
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


def make_zero_corr_svg(data: dict) -> str:
    zc = data["dia74a"]["zero_corr"]
    arms = [
        ("flat_bma", "Flat (<=4)", PALETTE["slate"]),
        ("hier_v1_corr", "DIA-73 Corr", PALETTE["amber"]),
        ("hier_v2_retrieved", "DIA-74 Retr", PALETTE["teal"]),
        ("active96_hier_v2", "Active Retr", PALETTE["blue"]),
    ]
    body = []
    for ci, (nk, ntitle, ox) in enumerate((("0%", "Clean (0% flips)", 64), ("15%", "Noisy (15% flips)", 444))):
        body.append(f'<text x="{ox + 150}" y="86" text-anchor="middle" font-size="13" font-weight="600" fill="{PALETTE["ink"]}">{ntitle}</text>')
        for gv in (40, 60, 80, 100):
            yy = 290 - (gv - 40) * 3.1
            body.append(f'<line x1="{ox}" y1="{yy:.1f}" x2="{ox+300}" y2="{yy:.1f}" stroke="{PALETTE["grid"]}"/>')
            if ci == 0:
                body.append(f'<text x="{ox-8}" y="{yy+4:.1f}" text-anchor="end" font-size="10" fill="{PALETTE["muted"]}">{gv}%</text>')
        for fi, (fk, flbl) in enumerate((("parity6", "parity6"), ("xor_gates6", "xor_gates6"))):
            gx = ox + 18 + fi * 148
            for ai, (ak, _, col) in enumerate(arms):
                val = float(zc[nk]["by_family"][fk][ak]["acc"])
                bh = max(2.0, (val - 40.0) * 3.1)
                bx = gx + ai * 28
                by = 290 - bh
                body.append(f'<rect x="{bx}" y="{by:.1f}" width="24" height="{bh:.1f}" rx="2" fill="{col}"/>')
                body.append(f'<text x="{bx+12}" y="{by-3.5:.1f}" text-anchor="middle" font-size="8.2" fill="{PALETTE["ink"]}">{val:.0f}</text>')
            body.append(f'<text x="{gx+52}" y="309" text-anchor="middle" font-size="11" fill="{PALETTE["ink"]}">{flbl}</text>')
    lx = 165
    for _, albl, col in arms:
        body.append(f'<rect x="{lx}" y="336" width="12" height="12" rx="2" fill="{col}"/>')
        body.append(f'<text x="{lx+17}" y="346" font-size="11" fill="{PALETTE["ink"]}">{albl}</text>')
        lx += 130
    return _wrap(
        810, 372,
        "DIA-74A | Zero-Correlation 6-Input Circuits (Meet-in-the-Middle Retrieval)",
        "48 fresh worlds (N=96): parity6 and 3-way XOR of latent 2-input gates (zero marginal correlation)",
        "".join(body),
    )


def make_active_15_svg(data: dict) -> str:
    bf = data["dia74b"]["by_family"]
    fams = ["novel", "fork", "cascade", "major_pairs", "unseen_gated6", "unseen_comp6"]
    labels = ["novel", "fork", "cascade", "maj_pairs", "gated6", "comp6"]
    arms = [
        ("passive96_flat", "Pass Flat", PALETTE["slate"]),
        ("passive96_hier_v2", "Pass Hier2", PALETTE["amber"]),
        ("active96_flat_eig", "Act Flat", PALETTE["purple"]),
        ("active96_hier_v2", "Act Hier2", PALETTE["blue"]),
    ]
    body = []
    for gv in (60, 70, 80, 90, 100):
        yy = 290 - (gv - 60) * 4.9
        body.append(f'<line x1="60" y1="{yy:.1f}" x2="778" y2="{yy:.1f}" stroke="{PALETTE["grid"]}"/>')
        body.append(f'<text x="52" y="{yy+4:.1f}" text-anchor="end" font-size="10" fill="{PALETTE["muted"]}">{gv}%</text>')
    for fi, (fk, flbl) in enumerate(zip(fams, labels, strict=True)):
        gx = 74 + fi * 117
        for ai, (ak, _, col) in enumerate(arms):
            val = float(bf[fk][ak]["acc"])
            bh = max(2.0, (val - 60.0) * 4.9)
            bx = gx + ai * 24
            by = 290 - bh
            body.append(f'<rect x="{bx}" y="{by:.1f}" width="21" height="{bh:.1f}" rx="2" fill="{col}"/>')
            body.append(f'<text x="{bx+10.5}" y="{by-3.5:.1f}" text-anchor="middle" font-size="7.8" fill="{PALETTE["ink"]}">{val:.1f}</text>')
        body.append(f'<text x="{gx+46}" y="309" text-anchor="middle" font-size="11" fill="{PALETTE["ink"]}">{flbl}</text>')
    body.append(f'<line x1="296" y1="88" x2="296" y2="296" stroke="{PALETTE["amber"]}" stroke-dasharray="4,4" opacity="0.7"/>')
    lx = 165
    for _, albl, col in arms:
        body.append(f'<rect x="{lx}" y="336" width="12" height="12" rx="2" fill="{col}"/>')
        body.append(f'<text x="{lx+17}" y="346" font-size="11" fill="{PALETTE["ink"]}">{albl}</text>')
        lx += 130
    return _wrap(
        810, 372,
        "DIA-74B | High-Power 15%-Noise Active Confirmation (144 Worlds, 24 Reps/Cell)",
        "Left of dashed line: order-<=4 guards (48 worlds) | Right: higher-order 6-to-7-input (96 worlds)",
        "".join(body),
    )


def make_echo_speed_svg(data: dict) -> str:
    spd = data["dia74a"]["speed"]
    ec = data["dia74c"]
    body = []
    # Left: Speedup bars
    body.append(f'<text x="200" y="86" text-anchor="middle" font-size="13" font-weight="600" fill="{PALETTE["ink"]}">DIA-74A: 48-Step Active Runtime (ms)</text>')
    ms_v1 = float(spd["median_ms_v1"])
    ms_v2n = float(spd["median_ms_v2_noret"])
    ms_v2r = float(spd["median_ms_v2_ret"])
    mx = max(ms_v1, ms_v2n, ms_v2r, 1.0) * 1.18
    for bi, (lbl, val, col) in enumerate((
        ("DIA-73 Hier v1", ms_v1, PALETTE["slate"]),
        ("DIA-74 Fast (no retr)", ms_v2n, PALETTE["teal"]),
        ("DIA-74 Fast (+ retr)", ms_v2r, PALETTE["blue"]),
    )):
        yy = 112 + bi * 54
        w = val / mx * 260
        body.append(f'<text x="44" y="{yy+14}" font-size="10.5" fill="{PALETTE["ink"]}">{lbl}</text>')
        body.append(f'<rect x="44" y="{yy+20}" width="{w:.1f}" height="22" rx="3" fill="{col}"/>')
        body.append(f'<text x="{50+w:.1f}" y="{yy+35}" font-size="10.5" font-weight="600" fill="{PALETTE["ink"]}">{val:.0f} ms</text>')

    # Right: Echo 48-world confirmation
    ox = 445
    body.append(f'<text x="{ox+150}" y="86" text-anchor="middle" font-size="13" font-weight="600" fill="{PALETTE["ink"]}">DIA-74C: Echo 15% (48 Worlds)</text>')
    for gv in (60, 75, 90, 100):
        yy = 278 - (gv - 60) * 4.1
        body.append(f'<line x1="{ox}" y1="{yy:.1f}" x2="{ox+300}" y2="{yy:.1f}" stroke="{PALETTE["grid"]}"/>')
        body.append(f'<text x="{ox-8}" y="{yy+3:.1f}" text-anchor="end" font-size="9.5" fill="{PALETTE["muted"]}">{gv}%</text>')
    for fi, (fk, flbl) in enumerate((("all", "Pooled"), ("cascade", "cascade"), ("major_pairs", "maj_pairs"))):
        gx = ox + 20 + fi * 96
        d = ec["all"] if fk == "all" else ec["by_family"][fk]
        for ai, (ak, col) in enumerate((("passive96_hier_v2", PALETTE["amber"]), ("active96_hier_v2", PALETTE["teal"]))):
            val = float(d[ak]["acc"])
            bh = max(2.0, (val - 60.0) * 4.1)
            bx = gx + ai * 30
            by = 278 - bh
            body.append(f'<rect x="{bx}" y="{by:.1f}" width="26" height="{bh:.1f}" rx="2" fill="{col}"/>')
            body.append(f'<text x="{bx+13}" y="{by-3.5:.1f}" text-anchor="middle" font-size="8.5" fill="{PALETTE["ink"]}">{val:.1f}</text>')
        body.append(f'<text x="{gx+28}" y="297" text-anchor="middle" font-size="10.5" fill="{PALETTE["ink"]}">{flbl}</text>')
    body.append(f'<text x="{ox+150}" y="325" text-anchor="middle" font-size="10" fill="{PALETTE["muted"]}">Amber = Passive Hier2 | Teal = Active Hier2 (distinct rows)</text>')
    return _wrap(
        810, 352,
        "DIA-74 | Tier-2 Acceleration & Higher-Order Echo Confirmation",
        f"Median speedup: {spd['median_speedup_noret']:.2f}x (no retrieval), {spd['median_speedup_ret']:.2f}x (with retrieval) | Tier-2 max diff: {spd['max_t2_diff']:.1e}",
        "".join(body),
    )


def main() -> int:
    data = json.loads(SRC.read_text(encoding="utf-8"))
    (OUT / "DIA74_ZERO_CORR.svg").write_text(make_zero_corr_svg(data), encoding="utf-8")
    (OUT / "DIA74_ACTIVE_15PCT.svg").write_text(make_active_15_svg(data), encoding="utf-8")
    (OUT / "DIA74_ECHO_SPEED.svg").write_text(make_echo_speed_svg(data), encoding="utf-8")
    print("WROTE DIA74_ZERO_CORR.svg, DIA74_ACTIVE_15PCT.svg, DIA74_ECHO_SPEED.svg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
