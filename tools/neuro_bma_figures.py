"""Generate 3 publication SVG figures directly from `Experiment Result/BALAH/DIA78.json`."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "Experiment Result" / "BALAH" / "DIA78.json"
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


def _bar_panel(ox: int, title: str, items: list[tuple[str, float, str]], y_min: float = 45.0, y_max: float = 100.0, pw: int = 320) -> str:
    out = [f'<text x="{ox + pw // 2}" y="84" text-anchor="middle" font-size="12.5" font-weight="600" fill="{PALETTE["ink"]}">{title}</text>']
    scale = 190.0 / (y_max - y_min)
    for gv in (50, 65, 80, 95):
        if y_min <= gv <= y_max:
            yy = 282 - (gv - y_min) * scale
            out.append(f'<line x1="{ox}" y1="{yy:.1f}" x2="{ox + pw}" y2="{yy:.1f}" stroke="{PALETTE["grid"]}"/>')
            out.append(f'<text x="{ox - 6}" y="{yy + 3:.1f}" text-anchor="end" font-size="9.5" fill="{PALETTE["muted"]}">{gv}%</text>')
    bw = max(24, int((pw - 24) / max(len(items), 1)) - 10)
    step = (pw - 20) / max(len(items), 1)
    for i, (lbl, val, col) in enumerate(items):
        bx = ox + 10 + i * step + (step - bw) / 2
        bh = max(2.0, (val - y_min) * scale)
        by = 282 - bh
        out.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="3" fill="{col}"/>')
        out.append(f'<text x="{bx + bw / 2:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-size="9" font-weight="600" fill="{PALETTE["ink"]}">{val:.1f}%</text>')
        out.append(f'<text x="{bx + bw / 2:.1f}" y="299" text-anchor="middle" font-size="8.7" fill="{PALETTE["ink"]}">{lbl}</text>')
    return "".join(out)


def make_d32_svg(data: dict) -> str:
    a = data["dia78a"]["all"]
    p1 = _bar_panel(58, "Accuracy on D=32 (72 Noisy 15% Worlds)", [
        ("Rand16", float(a["random16_bma"]["acc"]), PALETTE["slate"]),
        ("MI16 Act", float(a["mi16_active"]["acc"]), PALETTE["amber"]),
        ("G0 Pass", float(a["neuro_g0_passive"]["acc"]), PALETTE["purple"]),
        ("G0 Act", float(a["neuro_g0_active"]["acc"]), PALETTE["blue"]),
        ("G1 Act", float(a["neuro_g1_active"]["acc"]), PALETTE["teal"]),
    ], pw=330)
    p2 = _bar_panel(438, "Top-16 True-Wire Recall (D=32)", [
        ("Rand16", float(a["random16_bma"]["wire_recall_pct"]), PALETTE["slate"]),
        ("MI16 Act", float(a["mi16_active"]["wire_recall_pct"]), PALETTE["amber"]),
        ("G0 Pass", float(a["neuro_g0_passive"]["wire_recall_pct"]), PALETTE["purple"]),
        ("G0 Act", float(a["neuro_g0_active"]["wire_recall_pct"]), PALETTE["blue"]),
        ("G1 Act", float(a["neuro_g1_active"]["wire_recall_pct"]), PALETTE["teal"]),
    ], y_min=0.0, y_max=105.0, pw=330)
    b32 = a["bernoulli32_neuro"]
    foot = f'<text x="405" y="340" text-anchor="middle" font-size="10.5" fill="{PALETTE["muted"]}">Bernoulli(0.5) control: acc={b32["acc"]:.2f}%, Brier={b32["brier"]:.4f}, abstain@0.50={b32["abstain_at_50_pct"]:.1f}%</text>'
    return _wrap(
        810, 366,
        "DIA-78A | Breaking the D=32 (4.29B State) Wall via System-2 Self-Distillation",
        "Zero oracle wire labels during training; 6 Boolean families including zero-marginal parity3, xor_pair_and, major_pairs",
        p1 + p2 + foot,
    )


def make_d64_svg(data: dict) -> str:
    b = data["dia78b"]["all"]
    p1 = _bar_panel(58, "ZERO-SHOT D=64 Accuracy (72 Noisy Worlds)", [
        ("Rand16", float(b["random16_bma"]["acc"]), PALETTE["slate"]),
        ("MI16 Act", float(b["mi16_active"]["acc"]), PALETTE["amber"]),
        ("G1 Pass", float(b["neuro_g1_passive"]["acc"]), PALETTE["purple"]),
        ("G0m Act", float(b["neuro_g0_matched_active"]["acc"]), PALETTE["blue"]),
        ("G1 Act", float(b["neuro_g1_active"]["acc"]), PALETTE["teal"]),
    ], pw=330)
    p2 = _bar_panel(438, "Top-16 True-Wire Recall (D=64 ZERO-SHOT)", [
        ("Rand16", float(b["random16_bma"]["wire_recall_pct"]), PALETTE["slate"]),
        ("MI16 Act", float(b["mi16_active"]["wire_recall_pct"]), PALETTE["amber"]),
        ("G1 Pass", float(b["neuro_g1_passive"]["wire_recall_pct"]), PALETTE["purple"]),
        ("G0m Act", float(b["neuro_g0_matched_active"]["wire_recall_pct"]), PALETTE["blue"]),
        ("G1 Act", float(b["neuro_g1_active"]["wire_recall_pct"]), PALETTE["teal"]),
    ], y_min=0.0, y_max=105.0, pw=330)
    b64 = b["bernoulli64_neuro"]
    foot = f'<text x="405" y="340" text-anchor="middle" font-size="10.5" fill="{PALETTE["muted"]}">1.84e19 states | Bernoulli(0.5): acc={b64["acc"]:.2f}%, Brier={b64["brier"]:.4f}, abstain@0.50={b64["abstain_at_50_pct"]:.1f}%</text>'
    return _wrap(
        810, 366,
        "DIA-78B | Zero-Shot D=64 Scaling & Recursive Self-Improvement (Gen-1 vs Gen-0m)",
        "Trained on D=16 (+ verified D=32 self-discoveries for Gen-1); evaluated ZERO-SHOT at D=64 (15% noise)",
        p1 + p2 + foot,
    )


def make_wide_skillbank_svg(data: dict) -> str:
    c = data["dia78c"]
    p1 = _bar_panel(58, "D=64 Returning A->B->A (24 Paired)", [
        ("Fr 32", float(c["returning"]["fresh_neuro_passive32"]["acc"]), PALETTE["slate"]),
        ("WS 32", float(c["returning"]["wide_skillbank_passive32"]["acc"]), PALETTE["blue"]),
        ("Fr 64", float(c["returning"]["fresh_neuro_active64"]["acc"]), "#475569"),
        ("Nv 64", float(c["returning"]["naive_wide_active64"]["acc"]), PALETTE["amber"]),
        ("WS 64", float(c["returning"]["wide_skillbank_active64"]["acc"]), PALETTE["teal"]),
    ], pw=330)
    p2 = _bar_panel(438, "D=64 Novel A->B->C (24 Paired)", [
        ("Fr 32", float(c["novel"]["fresh_neuro_passive32"]["acc"]), PALETTE["slate"]),
        ("WS 32", float(c["novel"]["wide_skillbank_passive32"]["acc"]), PALETTE["blue"]),
        ("Fr 64", float(c["novel"]["fresh_neuro_active64"]["acc"]), "#475569"),
        ("Nv 64", float(c["novel"]["naive_wide_active64"]["acc"]), PALETTE["rose"]),
        ("WS 64", float(c["novel"]["wide_skillbank_active64"]["acc"]), PALETTE["teal"]),
    ], pw=330)
    rr = float(c["returning"]["wide_skillbank_active64"]["recall_rate_pct"])
    nr = float(c["novel"]["wide_skillbank_active64"]["recall_rate_pct"])
    nn = float(c["novel"]["naive_wide_active64"]["recall_rate_pct"])
    foot = f'<text x="405" y="340" text-anchor="middle" font-size="10.5" fill="{PALETTE["muted"]}">Matched 16+16 chunk schedules | Recall rate: Returning={rr:.1f}% | Novel Guard={nr:.1f}% (Naive={nn:.1f}%)</text>'
    return _wrap(
        810, 366,
        "DIA-78C | Continual WideSkillBank in D=64 (1.84 x 10^19 States)",
        "Bounded max_slots=4 LRU archive storing discovered 16-bit subspaces with rollback verification",
        p1 + p2 + foot,
    )


def main() -> int:
    data = json.loads(SRC.read_text(encoding="utf-8"))
    (OUT / "DIA78_D32_BREAKTHROUGH.svg").write_text(make_d32_svg(data), encoding="utf-8")
    (OUT / "DIA78_D64_ZEROSHOT_RECURSIVE.svg").write_text(make_d64_svg(data), encoding="utf-8")
    (OUT / "DIA78_D64_WIDE_SKILLBANK.svg").write_text(make_wide_skillbank_svg(data), encoding="utf-8")
    print("WROTE DIA78_D32_BREAKTHROUGH.svg, DIA78_D64_ZEROSHOT_RECURSIVE.svg, DIA78_D64_WIDE_SKILLBANK.svg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
