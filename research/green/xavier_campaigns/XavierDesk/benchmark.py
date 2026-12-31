"""Compare reader selection on three known Xavier archives without modifying them."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from world import ACTIONS, Desk


class Fixed(Desk):
    def plan(self, e):
        return next(a for a in ACTIONS if a not in e["tries"])


class Filename(Fixed):
    def plan(self, e):
        return next(
            (
                a
                for bit, a in zip(e["cue"], ACTIONS)
                if bit == "1" and a not in e["tries"]
            ),
            None,
        ) or super().plan(e)


class Learned(Desk):
    def plan(self, e):
        return self.rank(e, [a for a in ACTIONS if a not in e["tries"]])


def measure(paths):
    reference = None
    for policy in (Fixed, Learned, Filename, Desk):
        with TemporaryDirectory() as tmp:
            counts = []
            for _ in range(3):
                d = policy(tmp)
                d.load(paths)
                d.ask("continue")
                if reference is None:
                    reference = d.status()
                if d.status() != reference or not d.report.is_file():
                    raise ValueError("Reader disagreement or missing report")
                counts.append(sum(len(e["tries"]) for e in d.task))
            print(policy.__name__, counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "folder", type=Path, nargs="?", default=Path.home() / "Downloads"
    )
    args = parser.parse_args()
    measure(
        [
            args.folder / x
            for x in (
                "X16_RULE_EVIDENCE.zip",
                "X16_ASTRA_REPAIR_EVIDENCE.zip",
                "X16_ASTRA_V3_STATE.zip",
            )
        ]
    )
