"""Cold rescoring and paired, world-level statistics for DIA-70."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from tools.study_prism import KINDS, DEV, TEST, worlds, inputs, summarize
from tools.train_prism import STEPS, SEEDS, ARMS, SECOND, MIRROR, restore
from tools.nova_gpu import read, save, digest
from tools.nova_receipts import unique, wires
from tools.study_nova import draw, score
from tools.verify_nova import check, target


def gold(row, kind, ids):
    if kind == "fork":
        a, b, c, d = [row[j] for j in ids[:4]]
        return int(b != c) if a else int(c and d)
    return target(row, kind, ids)


def run_table(p, x):
    return np.array(
        [p["values"][sum(row[j] << i for i, j in enumerate(p["wires"]))] for row in x]
    )


def verify(row, active):
    sid, kind, rate = row["sid"], row["kind"], row["rate"]
    gen, used, ids, x, y, observe = inputs(sid, kind, rate)
    check(
        ids == row["ids"] and x.tolist() == row["x"] and y.tolist() == row["y"],
        "exposure",
    )
    flips = np.random.default_rng(sid + 50000000).random(12) < rate
    if active:
        initial = set(map(bytes, row["x"]))
        for cell in row["models"].values():
            rows, labels = zip(*cell["questions"], strict=True)
            unique(rows, 12, initial)
            used.update(map(tuple, rows))
            check(
                [gold(a, kind, ids) ^ int(f) for a, f in zip(rows, flips, strict=True)]
                == list(labels),
                "noise",
            )
        for key, label, n in (("audit", "feedback", 12), ("extra", "replies", 24)):
            a, b = observe(n)
            check(
                a.tolist() == row[key] and b.tolist() == row[label],
                "verification exposure",
            )
    q = draw(gen, 16, 64, used)
    t = np.array([gold(a, kind, ids) for a in row["q"]])
    check(t.tolist() == row["t"] and q.tolist() == row["q"], "queries")
    for cell in row["models"].values():
        if active:
            for k, p in cell["programs"].items():
                check(score(t, run_table(p, row["q"])) == cell["scores"][k], "program")
            errors = [
                int(
                    (
                        (run_table(cell["programs"][k], row["audit"]) >= 0.5)
                        != row["feedback"]
                    ).sum()
                )
                for k in ("raw", "repair")
            ]
            winner = "repair" if errors[0] - errors[1] >= 2 else "raw"
            check(cell["programs"][winner] == cell["programs"]["active"], "vote")
        else:
            z = torch.tensor(cell["logits"])
            support = ids[:4] if kind == "fork" else wires(kind, ids)
            check(
                cell["top"]
                == (set(z.topk(len(support)).indices.tolist()) == set(support)),
                "rank",
            )
            check(
                score(t.astype(np.uint8), np.asarray(cell["p"], dtype=np.float32))
                == cell["scores"]["direct"],
                "score",
            )
            # Recompute the readout as negative weighted Hamming distance in float64.
            weight = 1 / (1 + np.exp(-np.asarray(cell["logits"])))
            sim = -5 * ((q[:, None] != x[None]) @ weight)
            weight = np.exp(sim - sim.max(1, keepdims=True))
            check(
                np.max(abs((weight @ y) / weight.sum(1) - cell["p"])) < 1e-5, "readout"
            )


def family(name):
    return name.split("-")[0]


def series(rows, arm, policy):
    return (
        np.array(
            [
                np.mean(
                    [
                        v["scores"][policy]["correct"]
                        for k, v in r["models"].items()
                        if family(k) == arm
                    ]
                )
                for r in rows
            ]
        )
        * 100
        / 64
    )


def interval(diff):
    draw = np.random.default_rng(7085).choice(diff, (5000, len(diff))).mean(1)
    return [
        round(float(t), 4) for t in (diff.mean(), *np.quantile(draw, [0.025, 0.975]))
    ]


def aggregate(rows):
    table = defaultdict(list)
    for name, v in summarize(rows).items():
        table[family(name)].append(v)
    return {
        k: {
            key: round(
                float(
                    np.mean(
                        [
                            (
                                v[key]["pct"]
                                if key != "support"
                                else v[key] * 100 / len(rows)
                            )
                            for v in values
                        ]
                    )
                ),
                4,
            )
            for key in values[0]
        }
        for k, values in table.items()
    }


def analyze(rows, primary, blocks, subset=False):
    result = dict(
        n=len(rows),
        all=aggregate(rows),
        seeds=summarize(rows),
        family={k: aggregate([r for r in rows if r["kind"] == k]) for k in KINDS},
        noise={
            str(rate): aggregate([r for r in rows if r["rate"] == rate])
            for rate in (0.0, 0.15)
        },
        blocks={
            str(b): aggregate([r for r in rows if b <= r["sid"] < b + 10000])
            for b in blocks
        },
    )
    result["ms_per_case"] = {
        k: round(
            1000
            * float(
                np.mean(
                    [
                        v["seconds"]
                        for r in rows
                        for name, v in r["models"].items()
                        if family(name) == k
                    ]
                )
            ),
            4,
        )
        for k in result["all"]
    }
    if subset:
        return result
    candidate = "mirror4" if "mirror4" in result["all"] else "lattice"
    focus = series(rows, candidate, primary)
    result["paired"] = {}
    for k in result["all"]:
        delta = focus - series(rows, k, primary)
        result["paired"][k] = {
            "pp": interval(delta),
            "outside_parity": interval(
                delta[[not r["kind"].startswith("parity") for r in rows]]
            ),
        }
    if primary == "active":
        result["vs_passive"] = interval(focus - series(rows, candidate, "passive"))
        result["questions"] = {}
        for arm in (
            ("lattice", "static4", "w4", "symbolic")
            if candidate == "mirror4"
            else ("prism", "m3", "w4", "symbolic")
        ):
            pairs = [
                (
                    r["models"][f"{candidate}-{s}"],
                    r["models"][arm if arm == "symbolic" else f"{arm}-{s}"],
                )
                for r in rows
                for s in SEEDS
            ]
            result["questions"][arm] = dict(
                pairs=len(pairs),
                changed=sum(a["questions"] != b["questions"] for a, b in pairs),
                tables=sum(
                    a["programs"]["active"] != b["programs"]["active"] for a, b in pairs
                ),
            )
    return result


def audit_panel(root, tag):
    blocks, per = {
        "mirror": ((741000000, 743000000), 12),
        "paid": ((751000000, 753000000), 3),
        "test": (TEST, 12),
        "active": ((731000000, 733000000), 3),
        "dev": (DEV, 12),
        "dev2": (DEV, 12),
    }[tag]
    receipt = read(root / tag / "summary.json")
    with gzip.open(root / tag / "cases.jsonl.gz", "rt", encoding="utf8") as fp:
        rows = list(map(json.loads, fp))
    check(
        [(r["sid"], r["kind"], r["rate"]) for r in rows] == list(worlds(blocks, per)),
        "roster",
    )
    for r in rows:
        verify(r, tag in ("active", "paid"))
    check(receipt["all"] == summarize(rows), "totals")
    for k, d in receipt["digests"].items():
        if family(k) in ARMS + SECOND + MIRROR:
            check(d == read(root / "fits" / k / "fit.json")["digest"], "identity")
    result = analyze(
        rows,
        "active" if tag in ("active", "paid") else "direct",
        blocks,
        tag.startswith("dev"),
    )
    if "stage2" in receipt:
        result["stage2"] = receipt["stage2"]
    return result


@torch.no_grad()
def fits(root):
    evidence = {}
    x = (
        ((torch.arange(64)[:, None] >> torch.arange(6)) & 1)
        .float()[None]
        .expand(2, -1, -1)
    )
    y = torch.stack([x[0, :, :4].sum(1) % 2, x[1, :, -4:].sum(1) % 2])
    for arm in ARMS + SECOND + MIRROR:
        for s in SEEDS:
            key = f"{arm}-{s}"
            path = root / "fits" / key
            f = read(path / "fit.json")
            state = torch.load(path / "final.pt", map_location="cpu", weights_only=True)
            check(
                read(path / "verified.json")["digest"] == f["digest"]
                and read(path / "causal.json")["passed"],
                "verification",
            )
            check(
                not any(
                    f[stage][code]
                    for stage in ("stage0", "stage1")
                    for code in ("FAIL", "ADAPTER_ERROR")
                ),
                "numeric",
            )
            check(
                len(state["curve"]) == STEPS and np.isfinite(state["curve"]).all(),
                "curve",
            )
            m = restore(path)
            z = m(x, y)
            result = dict(
                f,
                collision=float((z[0] - z[1]).abs().max()),
                clipped=sum(g > 1 for v, g in state["curve"]),
            )
            if arm in ("cells", "lattice", "mirror", "mirror4"):
                table = m.dictionary(48).view(49, 49, 2)
                result["unanimity"] = ((table[4, 0] - table[4, 2]) * 12).tolist()
            check(digest(m) == f["digest"], "mutation")
            evidence[key] = result
    for a, b in (("cells", "mirror"), ("lattice", "mirror4"), ("frozen", "prism")):
        for s in SEEDS:
            check(
                evidence[f"{a}-{s}"]["tag"]["initial"]
                == evidence[f"{b}-{s}"]["tag"]["initial"],
                "initial mismatch",
            )
    return evidence


def diagnostics(root, tag):
    table = read(root / (tag + ".json"))
    batches = defaultdict(list)
    with gzip.open(root / (tag + ".jsonl.gz"), "rt", encoding="utf8") as fp:
        for line in fp:
            r = json.loads(line)
            key = r.get("mode", r.get("kind"))
            if tag == "history":
                key = (str(r["n"]), key)
            seen = set(map(bytes, r["x"]))
            check(len(seen) == len(r["x"]), "duplicates")
            unique(r["q"], 64, seen)
            check(len(r["ids"]) == len(set(r["ids"])) == 8, "inputs")
            t = np.array(
                [
                    r["table"][sum(x[j] << i for i, j in enumerate(r["ids"][:4]))]
                    for x in r["q"]
                ]
            )
            check(t.tolist() == r["t"], "transfer labels")
            for v in r["models"].values():
                check(
                    score(t, np.array(v["p"], dtype=np.float32))
                    == v["scores"]["direct"],
                    "transfer replay",
                )
            batches[key].append(r)
    expected = {"transfer": (4, 48), "boundary": (2, 72), "history": (9, 48)}[tag]
    check(len(batches) == expected[0], "groups")
    for key, rows in batches.items():
        check(len({r["sid"] for r in rows}) == len(rows) == expected[1], "worlds")
        recorded = table[key[0]][key[1]] if tag == "history" else table[key]["all"]
        check(aggregate(rows) == recorded, "transfer totals")
    by_id = list(batches.values())
    for group in zip(*by_id, strict=True):
        check(
            all(
                (r["sid"], r["q"], r["t"])
                == (group[0]["sid"], group[0]["q"], group[0]["t"])
                for r in group
            ),
            "unpaired",
        )
    return table


def main(root, dest):
    report = {"fits": fits(root), "scientifically_complete": False}
    for tag in ("dev", "dev2", "test", "active", "mirror", "paid"):
        report[tag] = audit_panel(root, tag)
        print(tag, report[tag].get("paired", {}), flush=True)
    for tag in ("transfer", "history", "boundary"):
        report[tag] = diagnostics(root, tag)
    save(dest, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--dest", type=Path, default=Path("Experiment Result/BALAH/DIA70.json")
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    main(args.root, args.dest)
