"""Rescore every archived selected program, audit splits and save case-level diagnostics."""

import argparse
from collections import Counter
import gzip
import math
import hashlib
import json
from pathlib import Path
import zipfile
import numpy as np

from experiments.nova.engine import compile_rule
from tools.nova_custody import ARMS, SEEDS, read, write, check
from tools.nova_panels import FAMILIES, PAIRS
from tools.audit_nova import metrics, compare
from tools.study_nova import score
from tools.verify_nova import target

MODELS = (*ARMS, "symbolic")
FIELDS = ("correct", "exact", "squared", "answered", "accepted_errors")
EXTRA = (
    "function_exact",
    "accepted",
    "harmful",
    "helpful",
    "imperfect_accept",
    "missed_gain",
    "witnesses",
    "false_witnesses",
    "wrong_witness_case",
    "used_free",
    "wire_count",
    "unseen_queries",
    "bad_unseen",
    "missed_wire",
    "changed_vs_grown",
    "questions_vs_grown",
    "bits_vs_grown",
    "risk_flags_vs_grown",
    "program_vs_grown",
    "refit_correct",
    "refit_exact",
    "refit_win",
    "refit_loss",
)
ARITY = {"cascade": 6, "major_pairs": 6, "parity4": 4, "confounded": 1}
CUTS = (0.5, 0.6, 0.7, 0.8, 0.82, 0.9, 0.95, 0.98)


def wires(kind, ids):
    return ids[: ARITY.get(kind, 3)]


def exact_function(p, kind, ids):
    # All true dependencies are essential. If present, only enumerate the program's <=64 cells.
    if not set(wires(kind, ids)) <= set(p["wires"]):
        return False
    row = [0] * p["width"]
    for i, v in enumerate(p["values"]):
        for bit, w in enumerate(p["wires"]):
            row[w] = (i >> bit) & 1
        if (v >= 0.5) != target(row, kind, ids):
            return False
    return True


def unique(rows, n, seen):
    keys = set(map(bytes, rows))
    check(len(rows) == len(keys) == n and keys.isdisjoint(seen), "duplicate or leakage")
    return keys


def evaluate(p, rows):
    idx = np.zeros(len(rows), dtype=int)
    for i, j in enumerate(p["wires"]):
        idx += rows[:, j].astype(int) << i
    return np.asarray(p["values"])[idx], np.asarray(p["counts"])[idx] == 0


def fingerprint(x):
    return hashlib.sha256(json.dumps(x, separators=(",", ":")).encode()).hexdigest()


def replay(r):
    kind, ids = r["kind"], r["ids"]
    initial = unique(r["support"][0], 48, set())
    used = initial.copy()
    for item in r["receipts"].values():
        rows = [x for x, y in item["purchases"]]
        used.update(unique(rows, 12, initial))
    for k, n in (("audit", 12), ("extra", 24)):
        used.update(unique(r[k][0], n, used))
    unique(r["q"], 64, used)
    truth = np.array([target(x, kind, ids) for x in r["q"]])
    check(truth.tolist() == r["truth"], "truth")
    q = np.asarray(r["q"], dtype=np.uint8)
    audit = np.asarray(r["audit"][0], dtype=np.uint8)
    scores = r["scores"]
    ref = r["receipts"]["grown50"]
    refp = evaluate(ref["chosen"], q)[0]
    extras = []
    cal = []
    active = set(wires(kind, ids))
    for k in MODELS:
        item = r["receipts"][k]
        p = item["chosen"]
        pred, unseen = evaluate(p, q)
        check(score(truth, pred) == scores[k], "rescore")
        dec = item["decision"]
        yes = dec["before"] - dec["after"] >= 2
        check(
            yes == dec["accept"]
            and scores[k] == scores[k + ("_repaired" if yes else "_raw")],
            "decision",
        )
        wrong = int(((evaluate(p, audit)[0] >= 0.5) != r["audit"][1]).sum())
        check(wrong == dec["after" if yes else "before"], "audit errors")
        delta = scores[k + "_repaired"]["correct"] - scores[k + "_raw"]["correct"]
        witnesses = item["witnesses"]
        false = len(set(witnesses) - active)
        bad = (pred >= 0.5) != truth
        conf = np.maximum(pred, 1 - pred)
        keep = conf[None] >= np.asarray(CUTS)[:, None]
        keep[CUTS.index(0.82)] = np.minimum(pred, 1 - pred) <= 0.18
        px, py = zip(*item["purchases"], strict=True)
        fitted = compile_rule(
            np.vstack([r["support"][0], px, audit]),
            np.concatenate([r["support"][1], py, r["audit"][1]]),
            p["wires"],
        )
        refit = int(((evaluate(fitted.export(), q)[0] >= 0.5) == truth).sum())
        cal.append(np.stack([keep.sum(1), (keep & bad).sum(1), keep @ conf], axis=-1))
        changed = (pred >= 0.5) != (refp >= 0.5)
        extras.append(
            [
                exact_function(p, kind, ids),
                yes,
                yes and delta < 0,
                yes and delta > 0,
                yes and bad.any(),
                not yes and delta > 0,
                len(witnesses),
                false,
                false > 0,
                item["repair"]["use_free"],
                len(p["wires"]),
                unseen.sum(),
                (bad & unseen).sum(),
                not active <= set(p["wires"]),
                changed.any(),
                item["purchases"] != ref["purchases"],
                changed.sum(),
                (
                    (np.minimum(pred, 1 - pred) <= 0.18)
                    != (np.minimum(refp, 1 - refp) <= 0.18)
                ).sum(),
                p != ref["chosen"],
                refit,
                refit == 64,
                refit > scores[k]["correct"],
                refit < scores[k]["correct"],
            ]
        )
    return extras, cal


def stable_metrics(rows):
    result = metrics(rows)
    for k, v in result.items():
        v["brier"] = round(
            math.fsum(r[k]["squared"] for r in rows) / (64 * len(rows)), 5
        )
    return result


def scan(z, out):
    follow = read(z, "FOLLOWUP.json")
    lookup = {r["job"]: r for r in follow}
    status = read(z, "STATUS.json")
    paths = sorted(k for k in z.namelist() if k.endswith("/results.json"))
    check(
        len(follow) == len(lookup) == 463
        and set(paths)
        == set(lookup) | {f"seed-{s}/primary/results.json" for s in SEEDS},
        "jobs",
    )
    cases = []
    tags = []
    extra = []
    calibration = []
    fingerprints = {}
    elapsed = Counter()
    policies = None
    for i, path in enumerate(paths):
        directory = path.rsplit("/", 1)[0]
        train = int(path[5:9])
        result = read(z, path)
        block = result["block"]
        per = 2 if block else 8
        check(
            result["tasks"] == per * len(FAMILIES)
            and directory
            == f"seed-{train}/" + (f"followup-{block:04d}" if block else "primary"),
            "block",
        )
        elapsed[f"{train}-" + ("extra" if block else "primary")] += result["elapsed"]
        if block:
            check(
                lookup[path]
                == dict(
                    job=path,
                    tasks=result["tasks"],
                    scores={k: result["scores"][k]["pct"] for k in MODELS},
                ),
                "index",
            )
        else:
            check(
                all(v == result[k] for k, v in status["primary"][str(train)].items()),
                "status",
            )
        block_scores = []
        for j, (kind, width) in enumerate(FAMILIES.items()):
            rows = gzip.decompress(
                z.read(directory + "/" + kind + ".json.gz")
            ).splitlines()
            check(len(rows) == per, "panel size")
            d = (16, 32, 48, 64)[((block - 1) // 5 + j) % 4] if block else width
            rate = (
                (0, 0.05, 0.15, 0.25, 0.3)[(block - 1) % 5]
                if block
                else {"noise": 0.15, "heavy": 0.3}.get(kind, 0)
            )
            for idx, line in enumerate(rows):
                r = json.loads(line)
                sid = 680000000 + block * 10000 + 100 * j + idx
                check(
                    (r["seed"], r["kind"], len(r["q"][0]), r["rate"])
                    == (sid, kind, d, rate),
                    "trial",
                )
                check((train, sid) not in fingerprints, "duplicate")
                fingerprints[train, sid] = [
                    fingerprint(r[k]) for k in ("ids", "support", "audit", "extra", "q")
                ]
                a, b = replay(r)
                extra.append(a)
                calibration.append(b)
                scores = r["scores"]
                block_scores.append(scores)
                if policies is None:
                    policies = list(scores)
                check(set(scores) == set(policies), "policy roster")
                for k in ARMS:
                    check(
                        bool(scores[k]["exact"]) == result["outcomes"][k][str(sid)],
                        "outcomes",
                    )
                cases.append([[scores[k][t] for t in FIELDS] for k in policies])
                tags.append([train, block, sid, j, d, round(rate * 100)])
            check(
                stable_metrics(block_scores[-per:]) == result["panels"][kind], "family"
            )
        check(stable_metrics(block_scores) == result["scores"], "summary")
        for k, control in PAIRS:
            check(
                compare(block_scores, k, control)
                == result["comparisons"][k + " vs " + control],
                "pair",
            )
        if i % 50 == 0:
            print(i, len(tags), flush=True)
    overlap = {}
    for group in ["primary", "follow"]:
        common = [
            sid
            for train, sid in fingerprints
            if train == SEEDS[0]
            and (SEEDS[1], sid) in fingerprints
            and (sid < 680010000) == (group == "primary")
        ]
        overlap[group] = dict(
            paired=len(common),
            different={
                k: sum(
                    fingerprints[SEEDS[0], s][i] != fingerprints[SEEDS[1], s][i]
                    for s in common
                )
                for i, k in enumerate(("ids", "support", "audit", "extra", "q"))
            },
        )
    write(
        out / "overlap.json",
        dict(
            overlap=overlap,
            elapsed=elapsed,
            rows=len(tags),
            unique=len({r[2] for r in tags}),
        ),
    )
    np.savez_compressed(
        out / "cases.npz",
        tags=tags,
        policies=policies,
        cases=cases,
        extra=np.asarray(extra, dtype=int),
        cal=calibration,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as z:
        scan(z, args.out)
