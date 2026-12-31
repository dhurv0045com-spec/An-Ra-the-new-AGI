"""DIA-71 charts from the audited measurements only."""

from pathlib import Path
import json
from tools.nova_figures import text, save, line, INK, GREEN, ORANGE, BLUE


def chart(d):
    items = [
        text(32, 40, "Where the improvement came from", 26, weight=700),
        text(
            32,
            70,
            "Indexed Pair minus each control  /  accuracy points across 288 new worlds  /  95% paired intervals",
            17,
        ),
    ]

    def x(v):
        return round(390 + 43 * v, 2)

    for t in (-2, 0, 2, 4, 6, 8, 10, 12):
        items.extend(
            [
                line(x(t), 94, x(t), 355, INK if t == 0 else "#ceddde"),
                text(x(t), 382, str(t), 15, anchor="middle"),
            ]
        )
    for i, (k, label) in enumerate(
        [
            ("plain", "Without the index"),
            ("random", "Random shortlist"),
            ("birth", "Untrained network"),
            ("energy", "Fixed energy"),
            ("mirror4", "Mirror4"),
            ("dense", "Exhaustive Bayes"),
        ]
    ):
        m, lo, hi = d["test"]["paired"][k]["acc"]
        y = 113 + i * 44
        color = GREEN if lo > 0 else ORANGE if hi < 0 else BLUE
        items.extend(
            [
                text(32, y + 6, label, 18, weight=600),
                line(x(lo), y, x(hi), y, color, 4),
                f'<circle cx="{x(m)}" cy="{y}" r="6" fill="{color}"/>',
                text(961, y + 6, f"{m:+.2f}", 18, color, 600, "end"),
            ]
        )
    save("DIA71_EFFECTS", items, "Contribution of the two routes to direct accuracy")
    items = [
        text(32, 40, "Finding the right group is only the first step", 26, weight=700),
        text(
            32,
            70,
            "Adaptive search  /  160 unfamiliar rules × 3 fits per condition  /  all four inputs required",
            17,
        ),
    ]
    for pos, (k, label, col) in enumerate(
        [("clean", "Clean labels", GREEN), ("noisy", "15% label flips", ORANGE)]
    ):
        left = 260 + pos * 365
        items.append(text(left, 118, label, 20, col, 600))
        failure = d["transfer"]["failure"][k]
        for i, (name, number) in enumerate(
            [
                ("All cases", 480),
                (
                    "True group visited",
                    480 - failure["too_few"] - failure["missed_extension"],
                ),
                ("Visited and ranked first", failure["recovered"]),
            ]
        ):
            y = 147 + 68 * i
            if pos == 0:
                items.append(text(32, y + 21, name, 18, weight=600))
            items.extend(
                [
                    f'<rect x="{left}" y="{y}" width="{number * 0.53}" height="30" rx="3" fill="{col}"/>',
                    text(left + number * 0.53 + 10, y + 21, str(number), 17, col, 600),
                ]
            )
    items.append(
        text(
            32,
            375,
            "Final row requires the four highest inclusion scores to identify the four true inputs.",
            17,
        )
    )
    save(
        "DIA71_VISITS",
        items,
        "Shortlist, visit and exact recovery for new truth tables",
    )


if __name__ == "__main__":
    chart(json.loads(Path("Experiment Result/BALAH/DIA71.json").read_text()))
