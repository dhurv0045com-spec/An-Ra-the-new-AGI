"""Cold score all three Prime seeds. No GPU dependency."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from experiments import prime_worlds as worlds
from experiments.dia33 import OPS
from tools.audit_united42 import require
from tools.evaluate_prime import SEEDS
from tools.run_united42 import save


def scalar(expr, x):
    stack = []
    for c in expr:
        if c == "?":
            b, a, k = stack.pop(), stack.pop(), stack.pop()
            stack.append(a if k else b)
        elif c in OPS:
            a, b = stack.pop(), stack.pop()
            stack.append(OPS[c](a, b))
        else:
            stack.append((x >> int(c)) & 1)
    require(len(stack) == 1, "bad program")
    return stack[0]


def read(path):
    return json.loads(path.read_text())


def check_rows(records, seen):
    out = []
    for r in records:
        target = sum(scalar(r["expr"], i) << i for i in range(256))
        require(
            target not in seen and target == worlds.evaluate(r["expr"]),
            "target overlap",
        )
        seen.add(target)
        order = r["order"]
        require(sorted(order) == list(range(256)), "input overlap")
        table = [worlds.evaluate(p) for p in r["names"]]
        require(len(set(table)) == len(table) == 160, "duplicate predictions")
        mask = sum(1 << x for x in order[96:])
        out.append((target, table, mask))
    return out


def controls(records, checked, rows):
    out = {}
    for name, runs in rows.items():
        counts = Counter()
        for j, (r, (t, bank, _), case) in enumerate(
            zip(records, checked, runs, strict=True)
        ):
            picks, answers = case["picks"], case["replies"]
            require(
                len(picks) == len(answers) == 3
                and min(picks) >= 0
                and max(picks) < 64
                and picks[0] != picks[1],
                "budget",
            )
            errors = [
                int(y != (t >> r["order"][32 + p] & 1))
                for p, y in zip(picks, answers, strict=True)
            ]
            require(errors == case["mistakes"], "wrong feedback")
            require(0 <= case["winner"] < len(bank), "winner index")
            exact = t == bank[case["winner"]]
            require(exact == case["hit"], "symbolic rescore")
            if j >= 240:
                counts["conditional" if r["panel"] == 43 else "repeated"] += exact
                continue
            counts["exact"] += exact
            counts["first" if j < 120 else "second"] += exact
            if j >= 12 and j % 6 == 0:
                counts["on_return"] += exact
            if 120 <= j < 144:
                counts["early_reverse"] += exact
            if picks[-1] in picks[:2]:
                counts["rechecks"] += 1
                before = errors[picks.index(picks[-1])]
                counts["corrected"] += before and not errors[-1]
                counts["false"] += not before and errors[-1]
        out[name] = dict(counts)
    return out


def rescore(records, checked, receipt):
    hits = []
    for j, (r, (t, bank, held), k) in enumerate(
        zip(records, checked, receipt["ids"], strict=True)
    ):
        require(0 <= k < len(bank), "prediction index")
        expr = r["names"][k]
        value = sum(scalar(expr, x) << x for x in range(256))
        require(value == bank[k], "independent execution")
        diff = t ^ value
        hits.append(int(not diff))
        require(
            receipt["heldout"][j] == 160 - (diff & held).bit_count(),
            "held-out disagreement",
        )
    require(hits == receipt["exact"], "exact mismatch")
    return np.array(hits)


def contrast(a, b):
    diff = a[:240] - b[:240]
    rng = np.random.default_rng(55)
    # One resampling unit per six-episode source run.
    sample = (
        diff.reshape(40, 6).mean(1)[rng.integers(40, size=(5000, 40))].mean(1) * 100
    )
    return {
        "pp": round(float(diff.mean() * 100), 3),
        "interval": np.quantile(sample, [0.025, 0.975]).round(3).tolist(),
        "wins": int((diff > 0).sum()),
        "losses": int((diff < 0).sum()),
    }


def audit(root):
    seen = worlds.training_truths()
    train_count = len(seen)
    results = {"training_functions": train_count, "blocks": {}, "models": {}}
    gates = []
    for b in SEEDS:
        data = read(root / f"blind-{b}.json")
        require(len(data) == 288, "short cohort")
        verified = check_rows(data, seen)
        receipts = read(root / f"controls-{b}.json")
        ctl = controls(data, verified, receipts)
        from experiments import prime_study as ps

        public = ps.materialize(data)
        for mode in ("decay", "cumulative", "cold"):
            require(
                receipts[mode] == ps.collect(public, b, mode, restart=False), "replay"
            )
        winners = [r["winner"] for r in receipts["decay"]]
        require(
            winners == ps.inputs(public, receipts["decay"])[0][:, 0].tolist(),
            "rank mismatch",
        )
        block = {"controls": ctl, "models": {}}
        groups = [
            [i for i, r in enumerate(data) if lo <= r["panel"] <= hi]
            for lo, hi in [(33, 42), (43, 43), (44, 44)]
        ]
        require(
            [len(g) for g in groups] == [240, 24, 24] and groups[0] == list(range(240)),
            "family partition",
        )
        _standard, conditional, repeated = groups
        block["coverage"] = {
            k: [
                sum(verified[i][0] in verified[i][1][:k] for i in group)
                for group in groups
            ]
            for k in (8, 128, 160)
        }
        for seed in (401, 409, 419):
            path = root / f"prime-{seed}"
            fit = read(path / "fit.json")
            test = read(path / "test/results.json")
            frozen = read(path / "frozen/results.json")
            require(
                fit["weights"]
                == test["digest"]
                != frozen["digest"]
                == fit["tag"]["origin"],
                "identity",
            )
            require(
                fit["cold"]
                and fit["curve"][-1]["step"] == 4096
                and read(path / "parity.json")["matched"],
                "unqualified",
            )
            for folder in (path, path / "frozen", path / "test"):
                require(read(folder / "causal.json")["passed"], "causal")
                for sub in ["stage0_fixed", "stage1" if folder != path else "after"]:
                    g = read(folder / sub / "GAUNTLET_GPU_SCORECARD.json")["counts"]
                    require(
                        not g["ADAPTER_ERROR"] and not g["FAIL"] and g["PASS"] > 0,
                        "gates",
                    )

            def sums(r):
                return {k: sum(v) for k, v in r["retention"].items()}

            before, after = sums(frozen), sums(test)
            change = (sum(after.values()) - sum(before.values())) / 4096 * 100
            results["models"][seed] = {
                "before": before,
                "after": after,
                "retention_pp": round(change, 3),
                "digest": fit["weights"],
                "updates": fit["curve"][-1]["step"],
                "temperature": fit["max_c"],
                "min_free_mib": fit["min_free"],
                "seconds": fit["curve"][-1]["elapsed"],
                "stage1": fit["counts"],
                "params": fit["params"],
            }
            scores = {
                **test["scores"][str(b)],
                "frozen": frozen["scores"][str(b)]["full"],
            }
            exact = {a: rescore(data, verified, r) for a, r in scores.items()}
            require(
                scores["committee"]["ids"] == winners, "committee prediction mismatch"
            )
            require(
                int(exact["committee"][:240].sum()) == ctl["decay"]["exact"],
                "control mismatch",
            )
            summary = {
                k: {
                    "exact": int(v[:240].sum()),
                    "conditional": int(v[conditional].sum()),
                    "repeated": int(v[repeated].sum()),
                    "heldout": sum(scores[k]["heldout"][:240]),
                    "panels": [
                        int(v[[i for i in range(240) if data[i]["panel"] == p]].sum())
                        for p in range(33, 43)
                    ],
                }
                for k, v in exact.items()
            }
            cmp = {
                k: contrast(exact["full"], v)
                for k, v in exact.items()
                if k not in ("full", "decay-stable")
            }
            passed = (
                all(
                    cmp[k]["pp"] >= 2 and cmp[k]["interval"][0] > 0
                    for k in ("committee", "syntax")
                )
                and change >= -2
                and all(summary["full"][k] > 0 for k in ("conditional", "repeated"))
            )
            gates.append(passed)
            block["models"][seed] = {"scores": summary, "paired": cmp, "passed": passed}
        results["blocks"][b] = block
    stage = read(root / "stage2/report.json")
    require(not stage["has_adapter_error"], "adapter")
    results.update(
        stage2=stage["counts"],
        passed=sum(gates),
        tested=len(gates),
        decision="PENDING_CONFIRMATION"
        if all(gates) and not stage["counts"]["FAIL"]
        else "HOLD",
        scientifically_complete=False,
    )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    save(a.output, audit(a.root))
