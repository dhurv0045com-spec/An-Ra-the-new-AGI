"""Check saved receipts without loading weights. Emit a compact JSON and Markdown score table."""

import argparse
import json
from pathlib import Path

SEEDS = (401, 409, 419)
COURSES = ("clean", "corrupt")
WORD = set(range(7, 19)) | {32}
BLOCKS = (0, 1, 2, 3, 4, 5)


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def truth_table(expr):
    from experiments.dia33 import LEAVES, OPS

    stack = []
    for token in expr:
        if token in OPS:
            b, a = stack.pop(), stack.pop()
            stack.append(OPS[token](a, b))
        else:
            stack.append(LEAVES[int(token)][2])
    require(len(stack) == 1, "bad program")
    return stack[0]


def audit_programs(job, digest, block=6):
    from experiments.united42 import boolean_worlds

    raw = json.loads((job / f"block{block}.json").read_text())
    require(raw["digest"] == digest and raw["cfg"]["name"] == job.name, "wrong model")
    out = {}
    for part, base in (("studies", 936000000), ("repeat", 937000000)):
        out[part] = {}
        for i in range(33, 43):
            rec = raw["rows"][part][str(i)]
            evidence = rec["evidence"]
            x, y = boolean_worlds(i, base, 24)
            gold = [
                sum(int(bit) << idx for bit, idx in zip(bits, order, strict=True))
                for bits, order in zip(y.tolist(), x.tolist(), strict=True)
            ]
            masks = [sum(1 << idx for idx in order[96:]) for order in x.tolist()]
            scores = {"covered": sum(evidence["covered"])}
            for arm in ("fixed", "split", "janus"):
                info = evidence[arm]
                require(
                    len(info["picks"]) == 24
                    and all(
                        len(set(p)) == len(p) == 3 and min(p) >= 0 and max(p) < 64
                        for p in info["picks"]
                    ),
                    "wrong purchases",
                )
                errors = [
                    truth_table(expr) ^ t
                    for expr, t in zip(info["programs"], gold, strict=True)
                ]
                require([v == 0 for v in errors] == info["exact"], "exact rescore")
                require(
                    all(
                        v or covered
                        for v, covered in zip(errors, evidence["covered"], strict=True)
                    ),
                    "missing candidate",
                )
                unseen = [
                    160 - (m & v).bit_count()
                    for m, v in zip(masks, errors, strict=True)
                ]
                require(unseen == rec["scores"][arm]["per_history"], "unseen rescore")
                scores[arm] = errors.count(0)
                scores[arm + "_unseen"] = sum(unseen)
            out[part][i] = scores
    return out


def audit(root):
    data = {}
    for seed in SEEDS:
        for course in COURSES:
            name = f"robust-512-{seed}-{course}"
            job = root / name
            digest = None
            blocks = {}
            for b in BLOCKS:
                receipt = json.loads(
                    (job / f"block{2 if b == 3 else b}.json").read_text()
                )
                digest = digest or receipt["digest"]
                require(
                    receipt["cfg"]["name"] == name and receipt["digest"] == digest, name
                )
                rows = receipt["rows"]
                if b == 2:
                    require(rows["replayed_block1_words"], "missing replay")
                values = rows["repeat" if b == 3 else "studies"]
                require(
                    set(map(int, values)) == (WORD if b >= 3 else set(range(1, 43))),
                    "missing rows",
                )
                blocks[b] = {}
                for i, r in values.items():
                    scores = r["scores"]
                    denom = {v["n"] for v in scores.values()}
                    require(len(denom) == 1 and min(denom) > 0, i)
                    for a, v in scores.items():
                        counts = v["per_history"]
                        unit, rem = divmod(v["n"], len(counts))
                        require(
                            not rem
                            and all(0 <= x <= unit for x in counts)
                            and sum(counts) == v["correct"],
                            (i, a),
                        )
                        if "perfect" in v:
                            require(
                                counts.count(unit) == v["perfect"], "exact functions"
                            )
                    row = {
                        "title": r["title"],
                        "n": denom.pop(),
                        "scores": {k: v["correct"] for k, v in scores.items()},
                    }
                    if int(i) >= 33:
                        row["perfect"] = {k: v["perfect"] for k, v in scores.items()}
                    if int(i) in WORD:
                        details = r["details"]
                        for key in ("fixed", "uncertain", "separate"):
                            require(
                                len(details[key]) == 128
                                and all(
                                    len(a) == len(set(a)) == 3
                                    and min(a) >= 0
                                    and max(a) < 8
                                    for a in details[key]
                                ),
                                "purchases",
                            )
                        row["details"] = {
                            k: v for k, v in details.items() if not isinstance(v, list)
                        }
                    if int(i) == 42:
                        row["audit"] = r["audit"]
                    blocks[b][int(i)] = row
            data[name] = {
                "digest": digest,
                "blocks": blocks,
                "programs": audit_programs(job, digest),
                "flex": audit_programs(job, digest, 7),
            }
    require(len({r["digest"] for r in data.values()}) == 6, "repeated model")
    stages = {}
    for b in (0, 1, 2, 4, 5, 6, 7):
        report = json.loads((root / f"stage2_{b}/stage2.json").read_text())
        stages[b] = {
            "counts": report["counts"],
            "failed": [
                r["reason"] for r in report["verdicts"] if r["status"] == "FAIL"
            ],
        }
    return data, stages


def group(data, i, blocks, courses=COURSES):
    return [
        data[f"robust-512-{s}-{c}"]["blocks"][b][i]
        for b in blocks
        for c in courses
        for s in SEEDS
    ]


def rate(rows, a):
    return sum(r["scores"][a] for r in rows) / sum(r["n"] for r in rows)


def table(data):
    lines = [
        "# Janus United | Scores by DIA study",
        "",
        "Block 2 includes three paired seeds per training condition. Each column pools the same test inputs across those three checkpoints. The denominator is per checkpoint. Scores are percentages. See [the interpretation and limits](DIA42.md) before comparing studies.",
        "",
        "| DIA | Test | N | Method / control | Clean training | Noise training |",
        "|---:|---|---:|---|---:|---:|",
    ]
    for i in range(1, 43):
        row = group(data, i, [2])[0]
        title = row["title"]
        if i in WORD:
            a, b = "uncertain", "fixed"
        elif i in (1, 2):
            a, b = "direct", "lookup"
        elif i <= 6:
            a, b = "bank", "majority"
        elif i == 19:
            a, b = "balanced", "vote"
        elif i <= 31:
            title, arms = title.split(" / ")
            a, b = arms.split(" vs ")
        else:
            a, b = "hybrid", "vote"
        values = []
        for c in COURSES:
            rows = group(data, i, [2], [c])
            values.append(f"{rate(rows, a):.2%} / {rate(rows, b):.2%}")
        lines.append(
            f"| {i:02} | {title} | {row['n']} | {a} / {b} | "
            + " | ".join(values)
            + " |"
        )
    lines += [
        "",
        "## Additional permutation trials",
        "",
        "Blocks 4 and 5 include six checkpoints on each of two sets of 128 histories, with eight queries per history. The final two policies spend the same additional observations. Wins count checkpoint and block pairs where guarded selection beat the matched fixed control.",
        "",
        "| DIA | Uncertainty | Count only | Fixed extra | Selected extra | Extra per history | Wins / 12 |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i in sorted(WORD):
        rows = group(data, i, [4, 5])
        extra = sum(r["details"]["guarded_purchases"] for r in rows) / (128 * len(rows))
        wins = sum(r["scores"]["guarded"] > r["scores"]["guarded_fixed"] for r in rows)
        lines.append(
            f"| {i:02} | "
            + " | ".join(
                f"{rate(rows, a):.2%}"
                for a in ("uncertain", "count", "guarded_fixed", "guarded")
            )
            + f" | {extra:.3f} | {wins} |"
        )
    lines += [
        "",
        "## Program search follow-up",
        "",
        "Exact recovery requires agreement on all 256 inputs. Each panel has 48 worlds across two cohorts. Coverage and the two nonneural controls are shared. The last column averages the six checkpoints.",
        "",
        "| DIA | Correct program available | Fixed | Committee | Janus mean |",
        "|---:|---:|---:|---:|---:|",
    ]
    for i in range(33, 43):
        totals = {
            a: [sum(b[i][a] for b in d["programs"].values()) for d in data.values()]
            for a in ("covered", "fixed", "split", "janus")
        }
        require(
            all(len(set(totals[a])) == 1 for a in ("covered", "fixed", "split")),
            "control mismatch",
        )
        lines.append(
            f"| {i} | {totals['covered'][0]} | {totals['fixed'][0]} | {totals['split'][0]} | {sum(totals['janus']) / 6:.2f} |"
        )
    lines.extend(
        [
            "",
            "### With additional DIA-36 Flex proposals",
            "",
            "Same inputs and label budget, more search computation.",
            "",
            "| DIA | Correct program available | Fixed | Committee | Janus mean |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for i in range(33, 43):
        totals = {
            a: [sum(b[i][a] for b in d["flex"].values()) for d in data.values()]
            for a in ("covered", "fixed", "split", "janus")
        }
        require(
            all(len(set(totals[a])) == 1 for a in ("covered", "fixed", "split")),
            "control mismatch",
        )
        lines.append(
            f"| {i} | {totals['covered'][0]} | {totals['fixed'][0]} | {totals['split'][0]} | {sum(totals['janus']) / 6:.2f} |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data, stages = audit(args.root)
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output / "DIA42_SCORES.md").write_text(table(data), encoding="utf8")
    (args.output / "DIA42.json").write_text(
        json.dumps(
            {"models": data, "stage2": stages}, sort_keys=True, separators=(",", ":")
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
