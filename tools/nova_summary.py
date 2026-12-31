"""Build compact tables, plus a full cross-tab outside Git from the audited cases."""

import argparse
import csv
import json
from pathlib import Path
import zipfile

import numpy as np
from tools.nova_custody import read, SEEDS, check
from tools.nova_receipts import EXTRA, FAMILIES, MODELS, CUTS


def paired(values, blocks):
    # Average across training seeds before resampling shared evaluation blocks.
    _, inv = np.unique(blocks, return_inverse=True)
    groups = np.bincount(inv, weights=values) / np.bincount(inv)
    draws = np.random.default_rng(690).choice(groups, (4000, len(groups))).mean(1)
    return [
        round(float(x), 4) for x in (groups.mean(), *np.quantile(draws, [0.025, 0.975]))
    ]


def tables(path):
    data = np.load(path / "cases.npz")
    s, b, sid, f, d, r = data["tags"].T
    x, e, c = [data[k] for k in ("cases", "extra", "cal")]
    policies = data["policies"].tolist()
    sets = {"primary": b == 0, "common": (b > 0) & (b <= 231), "tail": b == 232}
    check(
        np.array_equal(
            sid[sets["common"] & (s == 6401)], sid[sets["common"] & (s == 6413)]
        ),
        "unpaired",
    )

    def aggregate(mask):
        scores = x[mask].sum(0)
        bits = int(mask.sum()) * 64
        return {
            k: [
                round(float(100 * correct / bits), 4),
                int(exact),
                round(float(err / bits), 6),
                int(accepted),
                int(bad),
            ]
            for k, (correct, exact, err, accepted, bad) in zip(
                policies, scores, strict=True
            )
        }

    def summary(mask):
        a = aggregate(mask)
        totals = e[mask].sum(0).tolist()
        return dict(
            runs=int(mask.sum()),
            worlds=int(len(np.unique(sid[mask]))),
            scores=a,
            decisions={
                k: dict(zip(EXTRA, v, strict=True))
                for k, v in zip(MODELS, totals, strict=True)
            },
            calibration={
                k: v.round(4).tolist()
                for k, v in zip(MODELS, c[mask].sum(0), strict=True)
            },
        )

    results = {
        "score_fields": [
            "bit_pct",
            "perfect_runs",
            "brier",
            "answered",
            "accepted_errors",
        ],
        "cuts": CUTS,
        "calibration_fields": ["accepted", "errors", "sum_confidence"],
        "groups": {},
    }
    full = path / "cross-tab.csv"
    with full.open("w", newline="", encoding="utf8") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            [
                "group",
                "seed",
                "family",
                "width",
                "noise_pct",
                "runs",
                "policy",
                *results["score_fields"],
                *EXTRA,
            ]
        )
        for name, w in sets.items():
            t = results["groups"][name] = summary(w)
            t["by_seed"] = {
                str(seed): summary(w & (s == seed))
                for seed in SEEDS
                if (w & (s == seed)).any()
            }
            if name != "tail":
                for field, axis in (("family", f), ("width", d), ("noise", r)):
                    t[field] = {
                        list(FAMILIES)[v] if field == "family" else str(v): summary(
                            w & (axis == v)
                        )
                        for v in np.unique(axis[w])
                    }
            for seed, j, width, rate in np.unique(
                np.column_stack([s, f, d, r])[w], axis=0
            ):
                mask = w & (s == seed) & (f == j) & (d == width) & (r == rate)
                part = summary(mask)
                for key, val in part["scores"].items():
                    writer.writerow(
                        [
                            name,
                            seed,
                            list(FAMILIES)[j],
                            width,
                            rate,
                            int(mask.sum()),
                            key,
                            *val,
                            *part["decisions"].get(key, [""] * len(EXTRA)),
                        ]
                    )
    pairs = [
        ("grown50", "moments20"),
        ("grown50", "continue20"),
        ("twin50", "continue20"),
        ("moments20", "continue20"),
        ("grown50", "symbolic"),
        ("grown50", "grown50_random"),
        ("grown50_repaired", "grown50"),
        ("grown50_direct", "continue20_direct"),
        ("grown50_direct", "moments20_direct"),
        ("grown50", "compact"),
        ("scratch50", "compact"),
    ]
    common = sets["common"]
    intervals = {}
    for name, mask in [
        ("all", common),
        *((str(v), common & (r == v)) for v in np.unique(r)),
        *((str(v), common & (s == v)) for v in SEEDS),
    ]:
        intervals[name] = {}
        for u, v in pairs:
            diff = (x[:, policies.index(u), 0] - x[:, policies.index(v), 0]) * 100 / 64
            intervals[name][u + " - " + v] = paired(diff[mask], b[mask])
    results["paired_pp_by_block"] = intervals
    return results


def auxiliary(z):
    out = {}
    for seed in SEEDS:
        a = read(z, f"seed-{seed}/primary/results.json")
        out[seed] = {
            k: dict(
                memory={
                    slot: sum(v[slot][0] for v in a["memory"][k])
                    for slot in ("slots1", "slots4")
                },
                composition={
                    mode: sum(v[mode] for v in a["composition"][k])
                    for mode in ("direct", "learned", "sham")
                },
            )
            for k in MODELS
        }
        check(
            all(
                v[slot][1] == 40
                for slot in ("slots1", "slots4")
                for k in MODELS
                for v in a["memory"][k]
            ),
            "memory",
        )
    return out


def run(archive, out, dest):
    with zipfile.ZipFile(archive) as z:
        data = dict(tables(out), auxiliary=auxiliary(z))
    for key in ("custody", "overlap", "probe", "contribution", "refit", "recheck"):
        data[key] = json.loads((out / (key + ".json")).read_text())
    dest.write_text(
        json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--dest", type=Path, default=Path("Experiment Result/BALAH/NOVA69.json")
    )
    args = p.parse_args()
    run(args.archive, args.out, args.dest)
