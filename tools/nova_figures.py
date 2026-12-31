"""Generate stand-alone SVG figures from the compact Nova audit."""

import json
from pathlib import Path
from xml.sax.saxutils import escape

INK = "#132f43"
GREEN = "#00766b"
ORANGE = "#b94424"
BLUE = "#355eab"
LIGHT = "#d2dfe1"


def text(x, y, s, size=16, color=INK, weight=400, anchor="start"):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(s))}</text>'


def line(x, y, x2, y2, color=LIGHT, w=1):
    return f'<path d="M{x} {y} L{x2} {y2}" stroke="{color}" stroke-width="{w}"/>'


def save(name, items, title, h=415):
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 {h}" font-family="Segoe UI,Arial,sans-serif" role="img"><title>{title}</title>',
        '<rect width="100%" height="100%" fill="#f7fbfa" rx="12"/>',
        *items,
        "</svg>",
    ]
    Path("docs/BALAH/" + name + ".svg").write_text(
        "\n".join(svg) + "\n", encoding="utf8"
    )


def effects(data):
    items = [
        text(32, 38, "Where extra capacity helped", 25, weight=700),
        text(
            32,
            66,
            "Mean change in bit accuracy, percentage points  /  231 paired blocks, 95% bootstrap intervals",
            17,
        ),
    ]

    def axis(v):
        return round(487 + v * 175, 2)

    for tick in (-0.5, 0, 0.5, 1, 1.5, 2):
        x = axis(tick)
        items.extend(
            [
                line(x, 88, x, 347, INK if not tick else LIGHT),
                text(x, 369, f"{tick:g}", 15, anchor="middle"),
            ]
        )
    for i, (label, key) in enumerate(
        [
            ("Grown − symbolic", "grown50 - symbolic"),
            ("Grown − continued, direct", "grown50_direct - continue20_direct"),
            ("Grown − compact", "grown50 - compact"),
            ("Moments − continued", "moments20 - continue20"),
            ("Grown − continued", "grown50 - continue20"),
            ("Twins − continued", "twin50 - continue20"),
            ("Grown − moments", "grown50 - moments20"),
        ]
    ):
        m, lo, hi = data["paired_pp_by_block"]["all"][key]
        c = BLUE if i == 1 else GREEN if lo > 0 else ORANGE if hi < 0 else INK
        y = 106 + 37 * i
        items.extend(
            [
                text(32, y + 6, label, 18),
                line(axis(lo), y, axis(hi), y, c, 3),
                f'<circle cx="{axis(m)}" cy="{y}" r="6" fill="{c}"/>',
                text(955, y + 6, f"{m:+.3f}", 18, c, 600, "end"),
            ]
        )
    items.append(
        text(
            32,
            399,
            "All comparisons use the final active program except the direct readout shown in blue. Exploratory contrasts.",
            15,
        )
    )
    save("NOVA69_EFFECTS", items, "Follow-up paired effects")
    items = [
        text(32, 38, "When asking questions hurts", 25, weight=700),
        text(
            32,
            65,
            "Grown50  /  48 starting examples plus 24 labels  /  5,082 shared follow-up worlds",
            17,
        ),
    ]

    def y(v):
        return round(340 - (v - 50) * 5.3, 2)

    def x(v):
        return 90 + 24 * v

    for tick in range(50, 100, 10):
        items.extend(
            [
                text(72, y(tick) + 5, str(tick) + "%", 15, anchor="end"),
                line(90, y(tick), 810, y(tick)),
            ]
        )
    for rate in (0, 5, 15, 25, 30):
        items.append(text(x(rate), 365, str(rate) + "%", 16, anchor="middle"))
    for key, c, label, offset in [
        ("grown50_random", GREEN, "24 random", -9),
        ("grown50", ORANGE, "12 active + 12 audit", 9),
    ]:
        points = []
        for r in (0, 5, 15, 25, 30):
            v = data["groups"]["common"]["noise"][str(r)]["scores"][key][0]
            points.append(f"{x(r)},{y(v)}")
            items.append(f'<circle cx="{x(r)}" cy="{y(v)}" r="5" fill="{c}"/>')
        items.extend(
            [
                f'<polyline points="{" ".join(points)}" stroke="{c}" stroke-width="3.5" fill="none"/>',
                text(822, y(v) + offset + 5, label, 16, c, 600),
            ]
        )
    items.extend(
        [
            text(450, 399, "Label flip probability", 16, anchor="middle"),
            line(450, y(71.26), 450, y(77.14), INK, 1.5),
            text(467, 179, "5.88 points", 16, INK, 600),
        ]
    )
    save("NOVA69_NOISE", items, "Clean and noisy evidence")


def curves(data):
    items = [
        text(32, 38, "Training loss after the halfway boundary", 24, weight=700),
        text(
            32,
            64,
            "Six-sample moving average of logged minibatches  /  lower is better  /  one sample per 256 updates",
        ),
    ]
    for j, s in enumerate((6401, 6413)):
        left = 68 + j * 480
        items.append(text(left, 102, "Seed " + str(s), 19, weight=600))
        for tick in (0.40, 0.45, 0.50, 0.55, 0.60):
            y = 340 - (tick - 0.36) * 850
            items.extend(
                [
                    text(left - 7, y + 4, f"{tick:.2f}", 13, anchor="end"),
                    line(left, y, left + 398, y),
                ]
            )
        for arm, c in [
            ("compact", BLUE),
            ("continue20", INK),
            ("grown50", ORANGE),
            ("moments20", GREEN),
        ]:
            v = data["custody"]["fits"][f"nova-{s}-{arm}"]["loss"]["series"][-66:]
            pts = " ".join(
                f"{left + (i - 6) * 6.6:.1f},{340 - (sum(v[i - 6 : i]) / 6 - 0.36) * 850:.2f}"
                for i in range(6, 67)
            )
            items.append(
                f'<polyline points="{pts}" stroke="{c}" stroke-width="{4 if arm in ("grown50", "compact") else 1.7}" fill="none"/>'
            )
        items.extend(
            [
                text(left, 358, "18,432", 14),
                text(left + 398, 358, "33,792 updates", 14, anchor="end"),
            ]
        )
    for i, (label, c) in enumerate(
        [
            ("Compact", BLUE),
            ("Continue20", INK),
            ("Grown50", ORANGE),
            ("Moments20", GREEN),
        ]
    ):
        x = 90 + i * 220
        items.extend([line(x, 391, x + 28, 391, c, 4), text(x + 38, 396, label, 16)])
    save("NOVA69_LOSS", items, "Paired minibatch loss traces")


if __name__ == "__main__":
    data = json.loads(
        Path("Experiment Result/BALAH/NOVA69.json").read_text(encoding="utf8")
    )
    effects(data)
    curves(data)
