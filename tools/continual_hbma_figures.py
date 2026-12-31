"""Generate 3 SVG figures directly from `Experiment Result/BALAH/DIA76.json`."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "Experiment Result" / "BALAH" / "DIA76.json"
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
    "rose": "#e11d48",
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


def make_calibration_core_svg(data: dict) -> str:
    a = data["dia76a"]
    sh = a["all"]["shuffled96_meta"]
    arms = [
        ("passive96_meta", "Pass Meta", PALETTE["slate"]),
        ("active96_ungated_v2", "Ungated Act", PALETTE["amber"]),
        ("active96_meta", "Meta Act", PALETTE["blue"]),
    ]
    body = []
    # Left panel: Accuracy across All-96, Higher-64, Guards-32
    body.append(f'<text x="235" y="84" text-anchor="middle" font-size="12.5" font-weight="600" fill="{PALETTE["ink"]}">Accuracy (96 Fresh 15% Worlds)</text>')
    for gv in (70, 80, 90, 100):
        yy = 278 - (gv - 70) * 5.4
        body.append(f'<line x1="58" y1="{yy:.1f}" x2="430" y2="{yy:.1f}" stroke="{PALETTE["grid"]}"/>')
        body.append(f'<text x="50" y="{yy+3:.1f}" text-anchor="end" font-size="9.5" fill="{PALETTE["muted"]}">{gv}%</text>')
    for gi, (glbl, gdict) in enumerate((("All-96", a["all"]), ("Higher-64", a["higher_order"]), ("Guards-32", a["guards"]))):
        gx = 78 + gi * 118
        for ai, (ak, _, col) in enumerate(arms):
            val = float(gdict[ak]["acc"])
            bh = max(2.0, (val - 70.0) * 5.4)
            bx = gx + ai * 30
            by = 278 - bh
            body.append(f'<rect x="{bx}" y="{by:.1f}" width="25" height="{bh:.1f}" rx="2" fill="{col}"/>')
            body.append(f'<text x="{bx+12.5}" y="{by-3.5:.1f}" text-anchor="middle" font-size="8.2" fill="{PALETTE["ink"]}">{val:.1f}</text>')
        body.append(f'<text x="{gx+42}" y="297" text-anchor="middle" font-size="10.5" fill="{PALETTE["ink"]}">{glbl}</text>')

    # Right panel: Decoupled abstention (0.75 vs 0.50)
    ox = 486
    body.append(f'<text x="{ox+142}" y="84" text-anchor="middle" font-size="12.5" font-weight="600" fill="{PALETTE["ink"]}">Abstention: thr=0.75 vs 0.50</text>')
    for gv in (0, 25, 50, 75, 100):
        yy = 278 - gv * 1.62
        body.append(f'<line x1="{ox}" y1="{yy:.1f}" x2="{ox+284}" y2="{yy:.1f}" stroke="{PALETTE["grid"]}"/>')
        body.append(f'<text x="{ox-8}" y="{yy+3:.1f}" text-anchor="end" font-size="9.5" fill="{PALETTE["muted"]}">{gv}%</text>')
    bars = [
        ("Shuf 0.50", float(sh["abstain_at_50_pct"]), PALETTE["slate"]),
        ("Shuf 0.75", float(sh["abstain_pct"]), PALETTE["purple"]),
        ("Real 0.50", float(a["all"]["active96_meta"]["abstain_at_50_pct"]), PALETTE["amber"]),
        ("Real 0.75", float(a["all"]["active96_meta"]["abstain_pct"]), PALETTE["teal"]),
    ]
    for bi, (lbl, val, col) in enumerate(bars):
        bx = ox + 16 + bi * 68
        bh = max(2.0, val * 1.62)
        by = 278 - bh
        body.append(f'<rect x="{bx}" y="{by:.1f}" width="44" height="{bh:.1f}" rx="3" fill="{col}"/>')
        body.append(f'<text x="{bx+22}" y="{by-4:.1f}" text-anchor="middle" font-size="9.5" font-weight="600" fill="{PALETTE["ink"]}">{val:.1f}%</text>')
        body.append(f'<text x="{bx+22}" y="297" text-anchor="middle" font-size="9.5" fill="{PALETTE["ink"]}">{lbl}</text>')

    body.append(
        f'<text x="405" y="340" text-anchor="middle" font-size="10.5" fill="{PALETTE["muted"]}">'
        f'Shuffled Brier={sh["brier"]:.4f} (acc={sh["acc"]:.1f}%) | null_prior=0.50 preserved; Slate=Pass, Amber=Ungated, Blue=Meta'
        f"</text>"
    )
    return _wrap(
        810, 366,
        "DIA-76A | Decoupled Abstention Calibration & Core 6-Family Active Learning",
        "96 fresh 15%-flip worlds + 96 shuffled controls (N=96, echo-safe distinct rows, abstain_thresh=0.75)",
        "".join(body),
    )


def make_online_drift_svg(data: dict) -> str:
    b = data["dia76b"]
    arms = [
        ("full_passive", "Full Pass", PALETTE["slate"]),
        ("meta_cp_passive", "CP Pass", PALETTE["purple"]),
        ("meta_cp_oneshot_active", "One-Shot Act", PALETTE["amber"]),
        ("meta_cp_online_active", "Online Act", PALETTE["teal"]),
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
            val = float(b[ck][ak]["acc"])
            bh = max(2.0, (val - 50.0) * 3.8)
            bx = ox + 22 + ai * 66
            by = 282 - bh
            body.append(f'<rect x="{bx}" y="{by:.1f}" width="46" height="{bh:.1f}" rx="3" fill="{col}"/>')
            body.append(f'<text x="{bx+23}" y="{by-4:.1f}" text-anchor="middle" font-size="9.5" font-weight="600" fill="{PALETTE["ink"]}">{val:.1f}%</text>')
        fl_one = float(b[ck]["meta_cp_oneshot_active"]["flag_rate_pct"])
        fl_on = float(b[ck]["meta_cp_online_active"]["flag_rate_pct"])
        fl_p = float(b[ck]["meta_cp_passive"]["flag_rate_pct"])
        body.append(
            f'<text x="{ox+150}" y="306" text-anchor="middle" font-size="9.8" fill="{PALETTE["muted"]}">'
            f"Flags: Pass={fl_p:.1f}% | One-Shot={fl_one:.1f}% | Online={fl_on:.1f}%"
            f"</text>"
        )
    lx = 152
    for _, albl, col in arms:
        body.append(f'<rect x="{lx}" y="330" width="12" height="12" rx="2" fill="{col}"/>')
        body.append(f'<text x="{lx+17}" y="340" font-size="11" fill="{PALETTE["ink"]}">{albl}</text>')
        lx += 132
    return _wrap(
        800, 366,
        "DIA-76B | Online Mid-Recovery Changepoint Re-Checking (t=96, 112, 128)",
        "48 paired stable/switched 15%-noisy streams (cascade, major_pairs, unseen_gated6): 96 hist + 32 active labels",
        "".join(body),
    )


def make_skillbank_svg(data: dict) -> str:
    c = data["dia76c"]
    arms = [
        ("fresh_passive32", "Fresh 32", PALETTE["slate"]),
        ("naive_bank_passive32", "Naive 32", PALETTE["rose"]),
        ("skillbank_passive32", "Guard 32", PALETTE["blue"]),
        ("fresh_active64", "Fresh 64", "#475569"),
        ("naive_bank_active64", "Naive 64", PALETTE["amber"]),
        ("skillbank_active64", "Guard 64", PALETTE["teal"]),
    ]
    body = []
    for ci, (ck, clbl, ox) in enumerate((("returning", "Returning A->B->A (48)", 60), ("novel", "Novel A->B->C (48)", 432))):
        body.append(f'<text x="{ox+156}" y="84" text-anchor="middle" font-size="13" font-weight="600" fill="{PALETTE["ink"]}">{clbl}</text>')
        for gv in (50, 65, 80, 95):
            yy = 282 - (gv - 50) * 3.8
            body.append(f'<line x1="{ox}" y1="{yy:.1f}" x2="{ox+318}" y2="{yy:.1f}" stroke="{PALETTE["grid"]}"/>')
            if ci == 0:
                body.append(f'<text x="{ox-8}" y="{yy+3:.1f}" text-anchor="end" font-size="9.5" fill="{PALETTE["muted"]}">{gv}%</text>')
        for ai, (ak, _, col) in enumerate(arms):
            val = float(c[ck][ak]["acc"])
            bh = max(2.0, (val - 50.0) * 3.8)
            bx = ox + 10 + ai * 50
            by = 282 - bh
            body.append(f'<rect x="{bx}" y="{by:.1f}" width="38" height="{bh:.1f}" rx="3" fill="{col}"/>')
            body.append(f'<text x="{bx+19}" y="{by-4:.1f}" text-anchor="middle" font-size="8.7" font-weight="600" fill="{PALETTE["ink"]}">{val:.1f}</text>')
        rec_n = float(c[ck]["naive_bank_passive32"]["recall_rate_pct"])
        rec_s = float(c[ck]["skillbank_passive32"]["recall_rate_pct"])
        body.append(
            f'<text x="{ox+159}" y="306" text-anchor="middle" font-size="9.8" fill="{PALETTE["muted"]}">'
            f"Recall rate: Naive={rec_n:.1f}% | Structured Guard={rec_s:.1f}%"
            f"</text>"
        )
    lx = 62
    for _, albl, col in arms:
        body.append(f'<rect x="{lx}" y="330" width="12" height="12" rx="2" fill="{col}"/>')
        body.append(f'<text x="{lx+16}" y="340" font-size="10.5" fill="{PALETTE["ink"]}">{albl}</text>')
        lx += 116
    return _wrap(
        800, 366,
        "DIA-76C | Bounded Bayesian SkillBank: Structured Recall vs Naive Null-Pooling",
        "48 paired higher-order 15%-noisy streams (max_slots=4, tau=3.0, max_w_null_pool=0.25)",
        "".join(body),
    )


def main() -> int:
    data = json.loads(SRC.read_text(encoding="utf-8"))
    (OUT / "DIA76_CALIBRATION_CORE.svg").write_text(make_calibration_core_svg(data), encoding="utf-8")
    (OUT / "DIA76_ONLINE_DRIFT.svg").write_text(make_online_drift_svg(data), encoding="utf-8")
    (OUT / "DIA76_SKILLBANK.svg").write_text(make_skillbank_svg(data), encoding="utf-8")
    print("WROTE DIA76_CALIBRATION_CORE.svg, DIA76_ONLINE_DRIFT.svg, DIA76_SKILLBANK.svg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
