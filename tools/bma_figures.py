"""Generate 3 crisp, readable SVG figures directly from `Experiment Result/BALAH/DIA72.json`."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "Experiment Result" / "BALAH" / "DIA72.json"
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


def _svg_wrap(w: int, h: int, title: str, subtitle: str, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        f'font-family="Segoe UI, system-ui, -apple-system, sans-serif">'
        f'<rect width="{w}" height="{h}" fill="{PALETTE["bg"]}" rx="8"/>'
        f'<text x="28" y="34" font-size="18" font-weight="700" fill="{PALETTE["ink"]}">{title}</text>'
        f'<text x="28" y="54" font-size="12" fill="{PALETTE["muted"]}">{subtitle}</text>'
        f'{body}</svg>\n'
    )


def make_readout_svg(data: dict) -> str:
    a1 = data["dia72a"]["panel_a1_novel160"]
    props = [("exhaustive", "Exhaustive\n(2,516)"), ("adaptive_energy", "Adaptive Energy\n(<=382)"), ("oracle_injected", "Oracle Injected\n(diag)")]
    vers = [("beta_hamming", "Beta-Hamming", PALETTE["slate"]), ("beta_table_bma", "Beta-Table BMA", PALETTE["amber"]), ("noisy_bma", "Shared-eps BMA", PALETTE["teal"])]
    body = []
    for ci, (cond, ctitle, ox) in enumerate((("clean", "Clean (0% flips)", 65), ("noisy", "Noisy (15% flips)", 465))):
        body.append(f'<text x="{ox + 150}" y="86" text-anchor="middle" font-size="13" font-weight="600" fill="{PALETTE["ink"]}">{ctitle}</text>')
        for gval in (60, 70, 80, 90, 100):
            yy = 290 - (gval - 60) * 4.6
            body.append(f'<line x1="{ox}" y1="{yy:.1f}" x2="{ox+300}" y2="{yy:.1f}" stroke="{PALETTE["grid"]}"/>')
            if ci == 0:
                body.append(f'<text x="{ox-8}" y="{yy+4:.1f}" text-anchor="end" font-size="10" fill="{PALETTE["muted"]}">{gval}%</text>')
        for pi, (pk, plbl) in enumerate(props):
            gx = ox + 16 + pi * 96
            for vi, (vk, _, col) in enumerate(vers):
                val = float(a1[pk][vk][cond]["acc"])
                bh = max(2.0, (val - 60.0) * 4.6)
                bx = gx + vi * 24
                by = 290.0 - bh
                body.append(f'<rect x="{bx}" y="{by:.1f}" width="21" height="{bh:.1f}" rx="2" fill="{col}"/>')
                body.append(f'<text x="{bx+10.5}" y="{by-4:.1f}" text-anchor="middle" font-size="8.5" fill="{PALETTE["ink"]}">{val:.1f}</text>')
            l1, l2 = plbl.split("\n")
            body.append(f'<text x="{gx+34}" y="308" text-anchor="middle" font-size="10" fill="{PALETTE["ink"]}">{l1}</text>')
            body.append(f'<text x="{gx+34}" y="321" text-anchor="middle" font-size="9" fill="{PALETTE["muted"]}">{l2}</text>')
    lx = 220
    for vk, vlbl, col in vers:
        body.append(f'<rect x="{lx}" y="346" width="12" height="12" rx="2" fill="{col}"/>')
        body.append(f'<text x="{lx+17}" y="356" font-size="11" fill="{PALETTE["ink"]}">{vlbl}</text>')
        lx += 145
    return _svg_wrap(820, 380, "DIA-72A | Fixed-Proposal Verifier & Readout Comparison", "160 fresh unfamiliar 4-input rules (64 unseen clean test queries per world)", "".join(body))


def make_active_noise_svg(data: dict) -> str:
    bs = data["dia72b"]["summary"]
    noises = [("0%", "0% noise"), ("15%", "15% noise"), ("30%", "30% noise")]
    arms = [
        ("passive72_old", "Passive Old", PALETTE["slate"]),
        ("passive72_bma", "Passive BMA", PALETTE["amber"]),
        ("legacy_active72", "Legacy Active", PALETTE["red"]),
        ("sparse_eig_full", "Sparse EIG-Full", PALETTE["purple"]),
        ("dense_eig_full", "Dense EIG-Full", PALETTE["blue"]),
    ]
    ox, oy, pw, ph = 68, 92, 690, 210
    body = []
    for gv in (50, 60, 70, 80, 90, 100):
        yy = oy + ph - (gv - 50) * (ph / 50.0)
        body.append(f'<line x1="{ox}" y1="{yy:.1f}" x2="{ox+pw}" y2="{yy:.1f}" stroke="{PALETTE["grid"]}"/>')
        body.append(f'<text x="{ox-8}" y="{yy+4:.1f}" text-anchor="end" font-size="10" fill="{PALETTE["muted"]}">{gv}%</text>')
    for ni, (nk, nlbl) in enumerate(noises):
        gx = ox + 36 + ni * 226
        for ai, (ak, _, col) in enumerate(arms):
            val = float(bs[nk][ak]["acc"])
            bh = max(2.0, (val - 50.0) * (ph / 50.0))
            bx = gx + ai * 32
            by = oy + ph - bh
            body.append(f'<rect x="{bx}" y="{by:.1f}" width="27" height="{bh:.1f}" rx="2" fill="{col}"/>')
            body.append(f'<text x="{bx+13.5}" y="{by-4:.1f}" text-anchor="middle" font-size="8.5" fill="{PALETTE["ink"]}">{val:.1f}</text>')
        body.append(f'<text x="{gx+77}" y="{oy+ph+20}" text-anchor="middle" font-size="12" font-weight="600" fill="{PALETTE["ink"]}">{nlbl}</text>')
    lx = 62
    for _, albl, col in arms:
        body.append(f'<rect x="{lx}" y="346" width="12" height="12" rx="2" fill="{col}"/>')
        body.append(f'<text x="{lx+17}" y="356" font-size="11" fill="{PALETTE["ink"]}">{albl}</text>')
        lx += 140
    return _svg_wrap(820, 380, "DIA-72B | Equal 72-Label Active vs Passive Across Noise", "108 fresh worlds across 6 families (parity3, parity4, reuse, cascade, fork, novel)", "".join(body))


def make_stressors_svg(data: dict) -> str:
    c1 = data["dia72c"]["c1_echo"]
    c2 = data["dia72c"]["c2_early_stop"]
    c3 = data["dia72c"]["c3_changepoint"]
    body = []
    # Panel 1: Echo vs Independent
    body.append(f'<text x="148" y="84" text-anchor="middle" font-size="12" font-weight="600" fill="{PALETTE["ink"]}">C1: Independent vs Echo (15%)</text>')
    for gv in (70, 80, 90, 100):
        yy = 270 - (gv - 70) * 5.2
        body.append(f'<line x1="48" y1="{yy:.1f}" x2="250" y2="{yy:.1f}" stroke="{PALETTE["grid"]}"/>')
        body.append(f'<text x="42" y="{yy+3:.1f}" text-anchor="end" font-size="9" fill="{PALETTE["muted"]}">{gv}%</text>')
    for ri, (rk, rlbl) in enumerate((("independent", "Indep."), ("echo", "Echo"))):
        gx = 64 + ri * 98
        for ai, (ak, col) in enumerate((("passive72_bma", PALETTE["amber"]), ("eig_full_repeat", PALETTE["blue"]), ("eig_full_distinct", PALETTE["teal"]))):
            val = float(c1[rk][ak]["acc"])
            bh = max(2.0, (val - 70.0) * 5.2)
            bx = gx + ai * 24
            by = 270 - bh
            body.append(f'<rect x="{bx}" y="{by:.1f}" width="20" height="{bh:.1f}" rx="2" fill="{col}"/>')
            body.append(f'<text x="{bx+10}" y="{by-3:.1f}" text-anchor="middle" font-size="8" fill="{PALETTE["ink"]}">{val:.1f}</text>')
        body.append(f'<text x="{gx+34}" y="287" text-anchor="middle" font-size="10" fill="{PALETTE["ink"]}">{rlbl}</text>')

    # Panel 2: Early Stop queries & acc
    body.append(f'<text x="415" y="84" text-anchor="middle" font-size="12" font-weight="600" fill="{PALETTE["ink"]}">C2: EIG Early Stop (Mean Q)</text>')
    for gv in (0, 8, 16, 24):
        yy = 270 - gv * 6.5
        body.append(f'<line x1="312" y1="{yy:.1f}" x2="518" y2="{yy:.1f}" stroke="{PALETTE["grid"]}"/>')
        body.append(f'<text x="306" y="{yy+3:.1f}" text-anchor="end" font-size="9" fill="{PALETTE["muted"]}">{gv}</text>')
    for ni, (nk, nlbl) in enumerate((("clean", "Clean"), ("noisy", "Noisy 15%"))):
        gx = 330 + ni * 98
        for ai, (ak, col) in enumerate((("full_24", PALETTE["slate"]), ("stop_005", PALETTE["purple"]), ("stop_010", PALETTE["teal"]))):
            val = float(c2[nk][ak]["mean_queries"])
            bh = max(2.0, val * 6.5)
            bx = gx + ai * 24
            by = 270 - bh
            body.append(f'<rect x="{bx}" y="{by:.1f}" width="20" height="{bh:.1f}" rx="2" fill="{col}"/>')
            body.append(f'<text x="{bx+10}" y="{by-3:.1f}" text-anchor="middle" font-size="8" fill="{PALETTE["ink"]}">{val:.1f}</text>')
        body.append(f'<text x="{gx+34}" y="287" text-anchor="middle" font-size="10" fill="{PALETTE["ink"]}">{nlbl}</text>')

    # Panel 3: Unmarked context switches
    body.append(f'<text x="680" y="84" text-anchor="middle" font-size="12" font-weight="600" fill="{PALETTE["ink"]}">C3: Unmarked Switches (15%)</text>')
    for gv in (50, 65, 80, 95):
        yy = 270 - (gv - 50) * 3.4
        body.append(f'<line x1="578" y1="{yy:.1f}" x2="786" y2="{yy:.1f}" stroke="{PALETTE["grid"]}"/>')
        body.append(f'<text x="572" y="{yy+3:.1f}" text-anchor="end" font-size="9" fill="{PALETTE["muted"]}">{gv}%</text>')
    for ci, (ck, clbl) in enumerate((("stable", "Stable"), ("switched", "Switched"))):
        gx = 594 + ci * 98
        for ai, (ak, col) in enumerate((("full_history_bma", PALETTE["slate"]), ("beta_changepoint", PALETTE["amber"]), ("bma_changepoint", PALETTE["blue"]))):
            val = float(c3[ck][ak]["acc"])
            bh = max(2.0, (val - 50.0) * 3.4)
            bx = gx + ai * 24
            by = 270 - bh
            body.append(f'<rect x="{bx}" y="{by:.1f}" width="20" height="{bh:.1f}" rx="2" fill="{col}"/>')
            body.append(f'<text x="{bx+10}" y="{by-3:.1f}" text-anchor="middle" font-size="8" fill="{PALETTE["ink"]}">{val:.1f}</text>')
        body.append(f'<text x="{gx+34}" y="287" text-anchor="middle" font-size="10" fill="{PALETTE["ink"]}">{clbl}</text>')

    body.append(f'<text x="410" y="330" text-anchor="middle" font-size="10.5" fill="{PALETTE["muted"]}">C1: Amber=Passive, Blue=EIG Repeat, Teal=EIG Distinct | C2: Slate=24, Purple=tau 0.05, Teal=tau 0.10 | C3: Slate=Full, Amber=Beta CP, Blue=BMA CP</text>')
    return _svg_wrap(820, 360, "DIA-72C | Stressors: Echo Noise, Early Stopping & Unmarked Switches", "60 echo worlds, 60x2 early-stop worlds, and 72 paired 96-row stable/switched worlds", "".join(body))


def main() -> int:
    data = json.loads(SRC.read_text(encoding="utf-8"))
    (OUT / "DIA72_READOUT.svg").write_text(make_readout_svg(data), encoding="utf-8")
    (OUT / "DIA72_ACTIVE_NOISE.svg").write_text(make_active_noise_svg(data), encoding="utf-8")
    (OUT / "DIA72_STRESSORS.svg").write_text(make_stressors_svg(data), encoding="utf-8")
    print("WROTE DIA72_READOUT.svg, DIA72_ACTIVE_NOISE.svg, DIA72_STRESSORS.svg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
