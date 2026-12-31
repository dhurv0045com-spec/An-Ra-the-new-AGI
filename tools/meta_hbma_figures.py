"""Generate 3 SVG figures directly from `Experiment Result/BALAH/DIA75.json`."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "Experiment Result" / "BALAH" / "DIA75.json"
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


def make_zero_corr_meta_svg(data: dict) -> str:
    a = data["dia75a"]
    arms = [
        ("passive96_meta", "Passive Meta", PALETTE["slate"]),
        ("active96_ungated_v2", "Ungated Active", PALETTE["amber"]),
        ("active96_meta", "Meta-Gated Act", PALETTE["teal"]),
    ]
    body = []
    for gv in (50, 60, 70, 80, 90):
        yy = 290 - (gv - 50) * 4.9
        body.append(f'<line x1="68" y1="{yy:.1f}" x2="762" y2="{yy:.1f}" stroke="{PALETTE["grid"]}"/>')
        body.append(f'<text x="58" y="{yy+4:.1f}" text-anchor="end" font-size="10" fill="{PALETTE["muted"]}">{gv}%</text>')
    groups = [("Pooled (48)", a["pooled"]), ("parity6 (24)", a["by_family"]["parity6"]), ("xor_gates6 (24)", a["by_family"]["xor_gates6"])]
    for gi, (glbl, gdict) in enumerate(groups):
        gx = 104 + gi * 224
        for ai, (ak, _, col) in enumerate(arms):
            val = float(gdict[ak]["acc"])
            bh = max(2.0, (val - 50.0) * 4.9)
            bx = gx + ai * 48
            by = 290 - bh
            body.append(f'<rect x="{bx}" y="{by:.1f}" width="38" height="{bh:.1f}" rx="3" fill="{col}"/>')
            body.append(f'<text x="{bx+19}" y="{by-5:.1f}" text-anchor="middle" font-size="10" font-weight="600" fill="{PALETTE["ink"]}">{val:.1f}%</text>')
        body.append(f'<text x="{gx+67}" y="311" text-anchor="middle" font-size="11.5" font-weight="600" fill="{PALETTE["ink"]}">{glbl}</text>')
    lx = 190
    for _, albl, col in arms:
        body.append(f'<rect x="{lx}" y="336" width="12" height="12" rx="2" fill="{col}"/>')
        body.append(f'<text x="{lx+17}" y="346" font-size="11" fill="{PALETTE["ink"]}">{albl}</text>')
        lx += 160
    return _wrap(
        800, 372,
        "DIA-75A | Metacognitive Exploration Gating on Noisy Zero-Correlation 6-Input Rules",
        "48 fresh 15%-flip worlds (N=96, echo-safe distinct rows): humble uniform exploration while w_null > 0.50",
        "".join(body),
    )


def make_core_calib_svg(data: dict) -> str:
    bs = data["dia75b"]
    sh = data["shuffled_calibration_pooled"]
    arms = [
        ("passive96_meta", "Pass Meta", PALETTE["slate"]),
        ("active96_ungated_v2", "Ungated Act", PALETTE["amber"]),
        ("active96_meta", "Meta Act", PALETTE["blue"]),
    ]
    body = []
    # Left: Core accuracy
    body.append(f'<text x="235" y="84" text-anchor="middle" font-size="12.5" font-weight="600" fill="{PALETTE["ink"]}">DIA-75B: Accuracy (96 Noisy 15% Worlds)</text>')
    for gv in (70, 80, 90, 100):
        yy = 278 - (gv - 70) * 5.4
        body.append(f'<line x1="58" y1="{yy:.1f}" x2="430" y2="{yy:.1f}" stroke="{PALETTE["grid"]}"/>')
        body.append(f'<text x="50" y="{yy+3:.1f}" text-anchor="end" font-size="9.5" fill="{PALETTE["muted"]}">{gv}%</text>')
    for gi, (glbl, gdict) in enumerate((("All-96", bs["all"]), ("Higher-64", bs["higher_order"]), ("Guards-32", bs["guards"]))):
        gx = 78 + gi * 118
        for ai, (ak, _, col) in enumerate(arms):
            val = float(gdict[ak]["acc"])
            bh = max(2.0, (val - 70.0) * 5.4)
            bx = gx + ai * 30
            by = 278 - bh
            body.append(f'<rect x="{bx}" y="{by:.1f}" width="25" height="{bh:.1f}" rx="2" fill="{col}"/>')
            body.append(f'<text x="{bx+12.5}" y="{by-3.5:.1f}" text-anchor="middle" font-size="8.2" fill="{PALETTE["ink"]}">{val:.1f}</text>')
        body.append(f'<text x="{gx+42}" y="297" text-anchor="middle" font-size="10.5" fill="{PALETTE["ink"]}">{glbl}</text>')

    # Right: Abstention calibration
    ox = 486
    body.append(f'<text x="{ox+138}" y="84" text-anchor="middle" font-size="12.5" font-weight="600" fill="{PALETTE["ink"]}">Epistemic Abstention (w_null &gt; 0.50)</text>')
    for gv in (0, 25, 50, 75, 100):
        yy = 278 - gv * 1.62
        body.append(f'<line x1="{ox}" y1="{yy:.1f}" x2="{ox+276}" y2="{yy:.1f}" stroke="{PALETTE["grid"]}"/>')
        body.append(f'<text x="{ox-8}" y="{yy+3:.1f}" text-anchor="end" font-size="9.5" fill="{PALETTE["muted"]}">{gv}%</text>')
    for bi, (lbl, val, col) in enumerate((
        ("Shuffled\n(144)", float(sh["abstain_pct"]), PALETTE["purple"]),
        ("Real Active\n(96)", float(bs["all"]["active96_meta"]["abstain_pct"]), PALETTE["teal"]),
        ("Real Passive\n(96)", float(bs["all"]["passive96_meta"]["abstain_pct"]), PALETTE["slate"]),
    )):
        bx = ox + 28 + bi * 86
        bh = max(2.0, val * 1.62)
        by = 278 - bh
        body.append(f'<rect x="{bx}" y="{by:.1f}" width="44" height="{bh:.1f}" rx="3" fill="{col}"/>')
        body.append(f'<text x="{bx+22}" y="{by-4:.1f}" text-anchor="middle" font-size="10" font-weight="600" fill="{PALETTE["ink"]}">{val:.1f}%</text>')
        l1, l2 = lbl.split("\n")
        body.append(f'<text x="{bx+22}" y="296" text-anchor="middle" font-size="9.5" fill="{PALETTE["ink"]}">{l1}</text>')
        body.append(f'<text x="{bx+22}" y="308" text-anchor="middle" font-size="9" fill="{PALETTE["muted"]}">{l2}</text>')

    body.append(f'<text x="405" y="340" text-anchor="middle" font-size="10.5" fill="{PALETTE["muted"]}">Shuffled pooled Brier = {sh["brier"]:.4f} (acc = {sh["acc"]:.1f}%) | Left: Slate=Pass Meta, Amber=Ungated Act, Blue=Meta Act</text>')
    return _wrap(
        810, 366,
        "DIA-75B | Core 6-Family Confirmation & Null-Calibrated Abstention",
        "96 fresh 15%-flip worlds + 144 pooled shuffled negative-control worlds",
        "".join(body),
    )


def make_drift_svg(data: dict) -> str:
    c = data["dia75c"]
    arms = [
        ("full_passive", "Full Pass", PALETTE["slate"]),
        ("recent48_passive", "Recent48", PALETTE["purple"]),
        ("meta_cp_passive", "CP Pass", PALETTE["amber"]),
        ("meta_cp_active", "CP Active", PALETTE["teal"]),
    ]
    body = []
    for ci, (ck, clbl, ox) in enumerate((("stable", "Stable Stream (48)", 66), ("switched", "Unmarked Switch at t=48 (48)", 438))):
        body.append(f'<text x="{ox+150}" y="84" text-anchor="middle" font-size="13" font-weight="600" fill="{PALETTE["ink"]}">{clbl}</text>')
        for gv in (50, 65, 80, 95):
            yy = 282 - (gv - 50) * 3.8
            body.append(f'<line x1="{ox}" y1="{yy:.1f}" x2="{ox+300}" y2="{yy:.1f}" stroke="{PALETTE["grid"]}"/>')
            if ci == 0:
                body.append(f'<text x="{ox-8}" y="{yy+3:.1f}" text-anchor="end" font-size="9.5" fill="{PALETTE["muted"]}">{gv}%</text>')
        for ai, (ak, _, col) in enumerate(arms):
            val = float(c[ck][ak]["acc"])
            bh = max(2.0, (val - 50.0) * 3.8)
            bx = ox + 22 + ai * 66
            by = 282 - bh
            body.append(f'<rect x="{bx}" y="{by:.1f}" width="46" height="{bh:.1f}" rx="3" fill="{col}"/>')
            body.append(f'<text x="{bx+23}" y="{by-4:.1f}" text-anchor="middle" font-size="9.5" font-weight="600" fill="{PALETTE["ink"]}">{val:.1f}%</text>')
        fl = float(c[ck]["meta_cp_active"]["flag_rate_pct"])
        body.append(f'<text x="{ox+150}" y="306" text-anchor="middle" font-size="10" fill="{PALETTE["muted"]}">Changepoint flag rate: {fl:.1f}%</text>')
    lx = 165
    for _, albl, col in arms:
        body.append(f'<rect x="{lx}" y="330" width="12" height="12" rx="2" fill="{col}"/>')
        body.append(f'<text x="{lx+17}" y="340" font-size="11" fill="{PALETTE["ink"]}">{albl}</text>')
        lx += 126
    return _wrap(
        800, 366,
        "DIA-75C | Higher-Order Concept Drift & Active Recovery (15% Noise)",
        "48 paired stable/switched streams (cascade, major_pairs, unseen_gated6): 96 hist + 32 recovery labels",
        "".join(body),
    )


def main() -> int:
    data = json.loads(SRC.read_text(encoding="utf-8"))
    (OUT / "DIA75_ZERO_CORR_META.svg").write_text(make_zero_corr_meta_svg(data), encoding="utf-8")
    (OUT / "DIA75_CORE_AND_CALIB.svg").write_text(make_core_calib_svg(data), encoding="utf-8")
    (OUT / "DIA75_DRIFT_RECOVERY.svg").write_text(make_drift_svg(data), encoding="utf-8")
    print("WROTE DIA75_ZERO_CORR_META.svg, DIA75_CORE_AND_CALIB.svg, DIA75_DRIFT_RECOVERY.svg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
