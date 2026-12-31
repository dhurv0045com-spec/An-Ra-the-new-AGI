"""DIA-44 cold judge. Reconstruct truth independently of the neural runner."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from experiments import dia33, dia44
from experiments.united42_programs import transcript
from tools.audit_united42 import require, truth_table
from tools.run_united42 import save


def read(path):
    return json.loads(path.read_text())


def paths(questions):
    require(
        len(questions) == 7 and all(type(x) is int and 0 <= x < 64 for x in questions),
        "bad tree",
    )
    for code in range(8):
        replies = [(code >> s) & 1 for s in (2, 1, 0)]
        selected = [
            questions[0],
            questions[1 + (code >> 2)],
            questions[3 + (code >> 1)],
        ]
        require(len(set(selected)) == 3, "repeated input")
        yield selected, replies


def evaluate(programs, order, obs, target, cases):
    vectors = [truth_table(p) for p in programs]
    require(
        len(set(vectors)) == 128 and len(set(order)) == 256,
        "bad candidate set or order",
    )
    known = sum(1 << x for x in order[:32])
    labels = sum(int(v) << x for x, v in zip(order[:32], obs, strict=True))
    old = [((v & known) ^ labels).bit_count() for v in vectors]
    hold = sum(1 << x for x in order[96:])
    checked = set()
    out = {}
    for name, (questions, choices) in cases.items():
        hard = name.split("/")[0] in ("hard", "paired")
        require(len(choices) == 8, "missing answers")
        scores = np.zeros((3, 6))
        for (idx, replies), win in zip(paths(questions), choices, strict=True):
            xs = [order[32 + j] for j in idx]
            mask = sum(1 << x for x in xs)
            reply = sum(v << x for v, x in zip(replies, xs, strict=True))
            errors = (reply ^ target) & mask
            flips = errors.bit_count()
            costs = [
                (
                    33 * ((reply ^ p) & mask).bit_count() + k
                    if hard
                    else math.log(9) * ((reply ^ p) & mask).bit_count() + 2 * k
                )
                for k, p in zip(old, vectors, strict=True)
            ]
            require(costs.index(min(costs)) == win, "wrong leaf selection")
            prediction = vectors[win]
            if win not in checked:
                require(
                    prediction
                    == sum(dia33.execute(programs[win], x) << x for x in range(256)),
                    "program mismatch",
                )
                checked.add(win)
            diff = prediction ^ target
            flags = (reply ^ prediction) & mask
            row = np.array(
                [
                    1,
                    int(diff == 0),
                    1 - (diff & hold).bit_count() / 160,
                    flips,
                    (flags & errors).bit_count(),
                    (flags & ~errors).bit_count(),
                ]
            )
            for k, rate in enumerate(dia44.RATES):
                e = rate / 100
                scores[k] += row * e**flips * (1 - e) ** (3 - flips)
        require(
            np.allclose(scores[:, 0], 1) and np.allclose(scores[:, 3], [0, 0.3, 0.75]),
            "probability mass",
        )
        out[name] = scores[:, 1:]
    return target, out


def audit(root):
    metrics = {}
    unique = set()
    orders = set()
    weights = {}
    for base in dia44.BASES:
        data = read(root / f"{base}.json")
        sha = hashlib.sha256((root / f"{base}.json").read_bytes()).hexdigest()
        baseline = read(root / f"controls-{base}.json")
        require(baseline["input"] == sha, "wrong input digest")
        arms = baseline["trees"]
        for path in sorted(root.glob("robust-512-*/trees.json")):
            r = read(path)
            key = path.parent.name
            require(
                r["input"][str(base)] == sha
                and weights.setdefault(key, r["weights"]) == r["weights"],
                "weights or input",
            )
            require(read(path.parent / "causal.json")["passed"], "failed causal check")
            for stage, n in (("stage0_fixed", 9), ("stage1", 4)):
                counts = read(path.parent / stage / "GAUNTLET_GPU_SCORECARD.json")[
                    "counts"
                ]
                require(
                    counts["PASS"] == n
                    and counts["FAIL"] == counts["ADAPTER_ERROR"] == 0,
                    "gate failure",
                )
            for mode, tree in r["trees"][str(base)].items():
                arms[mode + "/" + key] = tree
        require(len(arms) == 21 and len(set(weights.values())) == 6, "missing arms")
        rows = []
        covered = 0
        for panel in range(33, 43):
            order, obs, gold = transcript(panel, base)
            for xs, ys, truth in zip(
                order.tolist(), obs.tolist(), gold.tolist(), strict=True
            ):
                require(tuple(xs) not in orders, "duplicate scenario")
                orders.add(tuple(xs))
                j = len(rows)
                target = sum(int(y) << x for x, y in zip(xs, truth, strict=True))
                table = data["programs"][j]
                covered += int(target in [truth_table(p) for p in table])
                _, result = evaluate(
                    table,
                    xs,
                    ys,
                    target,
                    {a: (v["questions"][j], v["choices"][j]) for a, v in arms.items()},
                )
                unique.add(target)
                rows.append(result)
        scores = {a: np.stack([r[a] for r in rows]) for a in arms}
        block = {}
        for a, m in scores.items():
            method = a.split("/")[0]
            ref = {
                "soft": "hard",
                "plan": "soft",
                "paired": "hard",
                "paired_soft": "paired",
                "paired_plan": "plan",
            }.get(method)
            if ref == "paired":
                ref += "/" + a.split("/")[1]
            summary = {}
            for k, rate in enumerate(dia44.RATES):
                exact, held, errors, caught, false = m[:, k].sum(0)
                entry = {
                    "exact": round(float(exact), 5),
                    "heldout": round(float(held / 240), 6),
                    "errors": round(float(errors), 5),
                    "caught": round(float(caught), 5),
                    "false": round(float(false), 5),
                    "per_panel": m[:, k, 0].reshape(10, 24).sum(1).round(5).tolist(),
                }
                if ref:
                    entry["compare"] = contrast(m[:, k, 0], scores[ref][:, k, 0], ref)
                summary[rate] = entry
            block[a] = summary
        metrics[base] = {"covered": covered, "arms": block}
    return {
        "blocks": metrics,
        "distinct_functions": len(unique),
        "orders": len(orders),
        "weights": weights,
        "stage2": read(root / "stage2/stage2.json")["counts"],
    }


def contrast(a, b, ref):
    delta = a - b
    rng = np.random.default_rng(44)
    idx = rng.integers(24, size=(2000, 10, 24)) + 24 * np.arange(10)[None, :, None]
    return {
        "ref": ref,
        "delta_pp": round(float(delta.mean() * 100), 4),
        "interval_pp": np.quantile(delta[idx].mean((1, 2)) * 100, [0.025, 0.975])
        .round(4)
        .tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    save(args.output, audit(args.root))
