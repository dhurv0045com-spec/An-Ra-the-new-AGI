"""Draw DIA-70 paired outcomes directly from the compact measurements."""

import json
from pathlib import Path
from tools.nova_figures import BLUE, ORANGE, GREEN, INK, line, text, save


def charts(a):
    v = a["mirror"]["seeds"]
    items = [
        text(34, 39, "Keeping both extremes rescued a failed seed", 26, weight=700),
        text(
            34,
            70,
            "Direct bit accuracy  /  288 new worlds  /  identical starting weights within each pair",
            17,
        ),
    ]

    def x(t):
        return round(220 + 40 * (t - 65), 2)

    for t in (65, 70, 75, 80, 82):
        items.extend(
            [
                line(x(t), 94, x(t), 313),
                text(x(t), 338, str(t) + "%", 15, anchor="middle"),
            ]
        )
    for i, s in enumerate((7001, 7013, 7027)):
        y = 132 + 72 * i
        m, n = [v[f"{k}-{s}"]["direct"]["pct"] for k in ("cells", "mirror")]
        items.extend(
            [
                text(36, y + 6, f"Seed {s}", 19, weight=600),
                line(x(m), y, x(n), y, INK, 3),
                f'<circle cx="{x(m)}" cy="{y}" r="7" fill="{ORANGE}"/>',
                f'<circle cx="{x(n)}" cy="{y}" r="7" fill="{GREEN}"/>',
                text(x(m) - 14, y + 6, f"{m:.2f}", 17, ORANGE, 600, "end"),
                text(x(n) + 14, y + 6, f"{n:.2f}", 17, GREEN, 600),
            ]
        )
    items.extend(
        [
            text(200, 385, "●  Cells   /   maximum and mean", 18, ORANGE, 600),
            text(545, 385, "●  Mirror   /   maximum and minimum", 18, GREEN, 600),
        ]
    )
    save("DIA70_SEEDS", items, "Prism ablation by matched seed")

    items = [
        text(32, 40, "When should Janus forget?", 26, weight=700),
        text(
            32,
            70,
            "Mirror4  /  72 paired worlds  /  96 observations with 15% independent label noise",
            17,
        ),
    ]
    for j, (mode, title) in enumerate(
        [("stable", "No change"), ("changed", "Unmarked change")]
    ):
        left = 240 + j * 385
        items.append(text(left, 113, title, 20, weight=700))
        for i, (name, label, color) in enumerate(
            [
                ("full", "Full history", INK),
                ("last48", "Latest 48", BLUE),
                ("auto", "Inferred boundary", GREEN),
                ("known", "Known boundary", ORANGE),
            ]
        ):
            score = a["boundary"][mode]["all"][name]["direct"]
            y = 148 + 55 * i
            if j == 0:
                items.append(text(32, y + 6, label, 18, weight=600))
            items.extend(
                [
                    f'<rect x="{left}" y="{y - 10}" width="{score * 2.85:.1f}" height="20" rx="3" fill="{color}"/>',
                    text(
                        left + score * 2.85 + 9, y + 6, f"{score:.2f}%", 17, color, 600
                    ),
                ]
            )
    items.append(
        text(
            32,
            385,
            "All bars start at zero. The known boundary is available only to the diagnostic control.",
            16,
        )
    )
    save(
        "DIA70_BOUNDARY", items, "Accuracy with and without a change in relevant inputs"
    )


if __name__ == "__main__":
    charts(
        json.loads(
            Path("Experiment Result/BALAH/DIA70.json").read_text(encoding="utf8")
        )
    )
