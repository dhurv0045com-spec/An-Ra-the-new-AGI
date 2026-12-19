"""Rebuild the curated BILLION tables from verified FULL, ANALYSIS and CPU diagnostics."""

import hashlib
import json
import math
import statistics as st
import sys
import zipfile
from collections import Counter
from pathlib import Path

from experiments.v94 import data_budget as db


def collect(full, analysis, folder):
    files = [full, analysis]
    with zipfile.ZipFile(full) as z, zipfile.ZipFile(analysis) as other:
        for name in other.namelist():
            if name not in ("BUNDLE_MANIFEST.json", "SHA256SUMS") and other.read(
                name
            ) != z.read(name):
                raise ValueError(name)
        ix = json.loads(z.read("INDEX.json"))
        assert ix["status"] == "COMPLETE" and ix["completed"] == [
            "budget-S50-adamw-701",
            "budget-S50-muon_v3-701",
        ]
        out = {
            "source": ix["source"],
            "protocol": ix["protocol"],
            "jobs": {},
            "files": {},
            "sessions": sorted(
                [
                    json.loads(z.read(n))
                    for n in z.namelist()
                    if n.startswith("sessions/")
                ],
                key=lambda s: s["started"],
            ),
        }
        for f in files:
            with f.open("rb") as fp:
                out["files"]["FULL" if f == full else "ANALYSIS"] = hashlib.file_digest(
                    fp, "sha256"
                ).hexdigest()
        truth = [db.UTF8.encode(db.example(701, i, True)[1]) for i in range(384)]
        assert (
            len(
                {db.example(701, i, True)[0][3:] for i in range(384)}
                | {db.example(940019, i, True)[0][3:] for i in range(384)}
            )
            == 768
        )

        def paired(a, b):
            return dict(
                Counter(
                    (
                        "both"
                        if x and y
                        else "left"
                        if x
                        else "right"
                        if y
                        else "neither"
                    )
                    for x, y in zip(a, b, strict=True)
                )
            )

        ends = []
        for k in ix["completed"]:
            r = json.loads(z.read("receipts/" + k + ".json"))
            h = r["history"]
            assert all(
                x["update"] == i
                and x["input_tokens"] == x["target_tokens"] == 8192
                and all(math.isfinite(x[f]) for f in ["loss", "seconds", "norm"])
                for i, x in enumerate(h, 1)
            )
            d = {
                f: r[f]
                for f in [
                    "parameters",
                    "weights",
                    "train_seconds",
                    "optimizer",
                    "gpu_peak_bytes",
                    "lane",
                    "exposure",
                ]
            }
            out["jobs"][k] = d
            d["curve"] = {}
            for step, probe in [
                (x["update"], x["probe"]) for x in h if "probe" in x
            ] + [(len(h), r["result"])]:
                sc = db.replay(probe)
                hits = [
                    tuple(row) == g for row, g in zip(probe["rows"], truth, strict=True)
                ]
                c = {
                    "exact": sum(hits),
                    "hours": round(sum(x["seconds"] for x in h[:step]) / 3600, 4),
                    "last256_ce": round(
                        st.mean(x["loss"] for x in h[step - 256 : step]), 6
                    ),
                    "counts": {
                        a: round(b * (1152 if a.endswith("positions") else 96))
                        for a, b in sc.items()
                    },
                }
                d["curve"][step] = c
                if step == 91553:
                    prev = hits
            ends.append(hits)
            d["q3_to_end"] = paired(prev, hits)
            d["relative_update_medians"] = [
                st.median(x["relative_update"] for x in hs if "relative_update" in x)
                for hs in (h[:8192], h[-8192:])
            ]
            d["norm_gt_one"] = sum(x["norm"] > 1 for x in h)
            d["first_errors"] = {
                f: dict(
                    Counter(
                        next(i for i, (u, v) in enumerate(zip(row, g), 1) if u != v)
                        for row, g in zip(probe["rows"][j::4], truth[j::4])
                        if tuple(row) != g
                    )
                )
                for j, f in enumerate("MBRG")
            }
        out["adam_vs_muon"] = paired(*ends)
        for key, d in out["jobs"].items():
            assert list(d["curve"]) == [2560, 8192, 30518, 61036, 91553, 122071]
            for mode in ["native", "diagnose", "parity", "gauntlet"]:
                v = json.loads((folder / (key + "-" + mode + ".json")).read_bytes())
                if mode == "gauntlet":
                    g = v["stage1"]
                    assert g["model_id"] == key
                    d[mode] = {
                        "handshake": v["handshake"]["status"],
                        "counts": g["counts"],
                        "tests": {
                            t["test_id"]: {
                                k: t[k] for k in ("status", "n", "value", "metric_name")
                            }
                            for t in g["verdicts"]
                        },
                        "regret_cents": next(
                            t["submetrics"]["mean_regret_cents"]
                            for t in g["verdicts"]
                            if t["test_id"] == "C04"
                        ),
                    }
                elif mode == "parity":
                    pairs = list(zip(v["serial"], v["batch"], strict=True))
                    d[mode] = {
                        "same_choice": sum(
                            max(a, key=a.get) == max(b, key=b.get) for a, b in pairs
                        ),
                        "max_abs_delta": max(
                            abs(a[c] - b[c]) for a, b in pairs for c in a
                        ),
                    }
                else:
                    d[mode] = v
        out["shortcut_positions"] = {}
        for j, f in enumerate("MBRG"):
            rows = [db.example(701, i, True) for i in range(j, 384, 4)]
            out["shortcut_positions"][f] = {
                label: sum(
                    x == y for p, t in rows for x, y in zip(fn(p), t, strict=True)
                )
                for label, fn in [
                    ("a", lambda p: p[4::4]),
                    ("b", lambda p: p[5::4]),
                    ("empty", lambda p: "_" * 12),
                ]
            }
        return out


if __name__ == "__main__":
    print(json.dumps(collect(*map(Path, sys.argv[1:])), indent=2, allow_nan=False))
