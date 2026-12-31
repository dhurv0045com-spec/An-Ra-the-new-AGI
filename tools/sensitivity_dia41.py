"""DIA-41 offline sensitivity. Integrate over choices of audited replies."""

import argparse
import json
from pathlib import Path
import numpy as np

from tools.audit_dia36 import check
from tools.audit_dia41 import read_campaign, verify_memory


def selection_probability(k, checks):
    """Probability of at least one hit in k prior noisy interviews."""
    if type(k) is not int or k < 0 or type(checks) is not int or not 0 <= checks <= 3:
        raise ValueError("invalid audit budget or history")
    return 1 - (1 - checks / 3) ** k


def counts(rows):
    """Only the offline judge uses the noise state, strictly from prior rounds."""
    for i, row in enumerate(rows):
        earlier = rows[i - i % 24 : i]
        peers = [q for q in earlier if q["source"] == row["source"]]
        yield {
            a: sum(r["condition"] != "clean" for r in prior)
            for a, prior in (
                ("recent", peers[-2:]),
                ("lifetime", peers),
                ("pooled", earlier[-2:]),
            )
        }


def paired(rows, diff):
    """Draw complete two-source streams within each size stratum."""
    streams = np.asarray(diff).reshape(-1, 24).mean(axis=1)
    rng = np.random.default_rng(41)
    indexes = []
    for panel in ("four", "five", "six"):
        ids = [i for i, r in enumerate(rows[::24]) if r["panel"] == panel]
        indexes.append(rng.choice(ids, size=(10000, len(ids))))
    samples = streams[np.concatenate(indexes, axis=1)].mean(axis=1)
    return dict(
        delta_pp=float(streams.mean() * 100),
        ci95_pp=np.percentile(samples * 100, [2.5, 97.5]).tolist(),
    )


def sensitivity(rows, report):
    verify_memory(rows)
    past = list(counts(rows))
    out = {}
    for reg, p in (("reliable", 0.0), ("independent", 0.25)):

        def values(a):
            return np.array(
                [
                    sum(
                        w * r["branches"][b][a]["exact"]
                        for b, w in (("good", 1 - p), ("bad", p))
                    )
                    for r in rows
                ]
            )

        base, learned = values("guard"), values("learned")
        expected = {}
        curves = {}
        for a in ("recent", "pooled", "lifetime"):
            series = []
            for n in range(4):
                prob = np.array([selection_probability(c[a], n) for c in past])
                exact = base + prob * (learned - base)
                if n == 1:
                    expected[a] = exact
                series.append(
                    dict(
                        checks=n * len(rows),
                        expected_exact=float(exact.sum()),
                        gain_over_guard=float((exact - base).sum()),
                        expected_learned_choices=float(prob.sum()),
                    )
                )
            curves[a] = series
        check(
            curves["recent"][0]["expected_exact"]
            == report["primary"][reg]["guard"]["exact"],
            "zero-check mismatch",
        )
        check(
            curves["recent"][3]["expected_exact"]
            == report["primary"][reg]["three_checks"]["exact"],
            "full-audit mismatch",
        )
        paired_gains = {
            a: paired(rows, expected["recent"] - other)
            for a, other in (
                ("guard", base),
                ("learned", learned),
                ("pooled", expected["pooled"]),
            )
        }
        out[reg] = dict(curves=curves, one_check_vs=paired_gains)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(sensitivity(*read_campaign(parser.parse_args().folder)), indent=2))
