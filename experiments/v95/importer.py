"""Read and independently replay V9.5 ANALYSIS archives; never promotes models."""

import argparse
import itertools
import json
import math
import re
from pathlib import Path
from zipfile import ZipFile

from anra_v5.palantiri import verify_session_archive

from .plan import registry
from .worker import validate


def _panels(value, prefix=""):
    """Extract explicit exact/n counts; retain full other result fields separately."""
    if not isinstance(value, dict):
        return {}
    found = {}
    if type(value.get("correct")) is int and type(value.get("count")) is int:
        value = {**value, "n": value["count"], "exact": value["correct"]}
    if type(value.get("exact")) is int and type(value.get("n")) is int:
        n, exact = value["n"], value["exact"]
        if n < 0 or not 0 <= exact <= n:
            raise ValueError("Invalid exact count")
        unanswerable = value.get("unanswerable", 0)
        if (
            type(unanswerable) is not int
            or not 0 <= unanswerable <= n
            or exact > n - unanswerable
        ):
            raise ValueError("Invalid answerable denominator")
        denominator = n - unanswerable
        found[prefix or "result"] = {
            "exact": exact,
            "n": n,
            "answerable": denominator,
            "rate": exact / denominator if denominator else None,
            "first_errors": value.get("first_errors"),
            "examples": value.get("examples"),
        }
    for key, item in value.items():
        if isinstance(item, dict):
            found.update(_panels(item, prefix + "/" + key if prefix else key))
    return found


def read_archive(path, source, volume, tiny=False):
    if not re.fullmatch(r"[0-9a-f]{40}", source):
        raise ValueError("source must be a full lowercase commit SHA")
    jobs = registry(volume, tiny=tiny)
    if tiny:
        jobs = dict(list(jobs.items())[:1])
    check = verify_session_archive(
        path,
        expected_source_commit=source,
        require_sidecar_sha256=False,
        required_members=["INDEX.json"],
    )
    if not check.get("verified"):
        raise ValueError("Palantiri archive verification failed")
    rows = []
    with ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate archive members")
        index = json.loads(archive.read("INDEX.json"))
        if (
            index.get("source") != source
            or index.get("volume") != volume
            or index.get("registry") != jobs
        ):
            raise ValueError("Archive source, volume, or registry mismatch")
        completed = index.get("completed", [])
        pending = index.get("pending", [])
        if (
            len(completed) != len(set(completed))
            or len(pending) != len(set(pending))
            or set(completed) & set(pending)
            or set(completed) | set(pending) != set(jobs)
        ):
            raise ValueError("Invalid completed/pending coverage")
        if index.get("status") != check.get("campaign_status"):
            raise ValueError("Archive status mismatch")
        for key in completed:
            receipt = json.loads(archive.read("receipts/" + key + ".json"))
            job = jobs[key]
            if (
                receipt.get("spec") != {"source": source, "job": job}
                or receipt.get("cold_verified") is not True
            ):
                raise ValueError("Receipt identity or cold verification mismatch")
            if not re.fullmatch(r"[0-9a-f]{64}", receipt.get("weights", "")):
                raise ValueError("Missing weight digest")
            for field in ("stage0", "stage1", "result"):
                if receipt.get(field) is None:
                    raise ValueError("Missing receipt evidence: " + field)
            metrics = validate(job, receipt["result"])
            if receipt.get("metrics") != metrics:
                raise ValueError("metric replay mismatch")
            probes = {}
            if job["track"] == "retention":
                boundary = job["updates"] // 2
                for label in ["before"] + [
                    f"probe-{boundary + i}"
                    for i in (0, 2, 4, 8, 16, 32)
                    if boundary + i <= job["updates"]
                ]:
                    data = json.loads(archive.read(f"jobs/{key}/{label}.json"))
                    probes[label] = {
                        "operator": validate(job, data),
                        "decision": data["decision"]["scores_by_split"],
                    }
            panels = _panels(receipt["result"])
            if job["track"] == "byte":
                for d in range(8, 13):
                    rate = metrics[f"v95_depth_{d}"]
                    n = 2 if job["tiny"] else 32
                    panels[f"depth_{d}"] = {
                        "n": n,
                        "exact": round(rate * n),
                        "rate": rate,
                    }
            rows.append(
                {
                    "metrics": metrics,
                    "probes": probes,
                    "interventions": receipt.get("swaps"),
                    "first_update": receipt.get("first_update"),
                    "id": key,
                    "arm": job["arm"],
                    "seed": job["seed"],
                    "track": job["track"],
                    "panels": panels,
                    "result": receipt["result"],
                    "cost": {
                        k: receipt.get(k)
                        for k in (
                            "parameters",
                            "train_seconds",
                            "eval_and_cold_seconds",
                            "peak_bytes",
                        )
                    },
                    "stage0_counts": receipt["stage0"].get("counts"),
                    "stage1_counts": receipt["stage1"].get("counts"),
                    "weight_digest": receipt["weights"],
                }
            )
    return {
        "source": source,
        "volume": volume,
        "smoke": tiny,
        "archive_status": index["status"],
        "completed": len(completed),
        "pending": pending,
        "failures": index.get("failures", []),
        "weight_note": "Digest and cold verification are receipt claims; ANALYSIS does not include weights.",
        "rows": rows,
        "paired_contrasts": contrasts(rows),
        "primary": primary(rows, jobs),
        "promotion": "NOT_ASSESSED",
    }


def primary(rows, jobs):
    """Crossed bootstrap of training seeds and shared evaluation worlds."""
    import numpy as np

    from .campaign import PAIRS
    from .evaluation import gold, rows_for

    hits = {}
    for r in rows:
        j = jobs[r["id"]]
        if r["track"] != "program" or "test_8" not in r["result"]["panels"]:
            continue
        test = r["result"]["panels"]["test_8"]
        worlds = rows_for(j, "test_8", 8, 4, "clean")
        hits[r["arm"], r["seed"]] = np.array(
            [
                int(not reject and path[-1] == gold(w)[-1])
                for (path, reject), w in zip(test["predictions"], worlds, strict=True)
            ]
        )
    out = []
    for a, b in PAIRS[:2]:
        seeds = sorted(s for arm, s in hits if arm == a and (b, s) in hits)
        if len(seeds) < 3:
            continue
        d = np.stack([hits[a, s] - hits[b, s] for s in seeds])
        rng = np.random.default_rng(951)
        seed_ix = rng.integers(len(seeds), size=(4000, len(seeds), 1))
        world_ix = rng.integers(d.shape[1], size=(4000, 1, d.shape[1]))
        ci = np.quantile(d[seed_ix, world_ix].mean((1, 2)), [0.0125, 0.9875])
        out.append(
            {
                "candidate": a,
                "reference": b,
                "seeds": seeds,
                "delta": d.mean(1).tolist(),
                "mean": float(d.mean()),
                "crossed_bootstrap_97_5": ci.tolist(),
            }
        )
    return out


def contrasts(rows):
    by_arm = {}
    for row in rows:
        by_arm.setdefault(row["arm"], {})[row["seed"]] = row
    result = []
    for a, b in itertools.combinations(sorted(by_arm), 2):
        common = sorted(set(by_arm[a]) & set(by_arm[b]))
        panels = sorted(
            {p for seed in common for p in by_arm[a][seed]["panels"]}
            & {p for seed in common for p in by_arm[b][seed]["panels"]}
        )
        for panel in panels:
            pairs = [
                (
                    seed,
                    by_arm[a][seed]["panels"].get(panel),
                    by_arm[b][seed]["panels"].get(panel),
                )
                for seed in common
            ]
            diffs = [
                (seed, x["rate"] - y["rate"])
                for seed, x, y in pairs
                if x
                and y
                and x["rate"] is not None
                and y["rate"] is not None
                and x["n"] == y["n"]
                and x.get("answerable", x["n"]) == y.get("answerable", y["n"])
            ]
            if not diffs:
                continue
            mean = sum(v for _, v in diffs) / len(diffs)
            # Only report uncertainty with at least three independently trained seeds.
            se = (
                math.sqrt(
                    sum((v - mean) ** 2 for _, v in diffs)
                    / (len(diffs) - 1)
                    / len(diffs)
                )
                if len(diffs) >= 3
                else None
            )
            result.append(
                {
                    "arm_a": a,
                    "arm_b": b,
                    "scenario": panel,
                    "paired_seeds": [s for s, _ in diffs],
                    "differences": [v for _, v in diffs],
                    "mean_difference": mean,
                    "standard_error": se,
                    "uncertainty_note": "Seed-level standard error; exploratory, no multiplicity correction"
                    if se is not None
                    else "Insufficient independent seeds for uncertainty",
                }
            )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--source", required=True)
    parser.add_argument("--volume", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = read_archive(args.archive, args.source, args.volume, args.smoke)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf8"
    )


if __name__ == "__main__":
    main()
