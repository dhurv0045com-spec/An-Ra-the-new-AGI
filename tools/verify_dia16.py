"""Rescore paid replies by their chronological position without consulting the planner."""

import json
from pathlib import Path

from experiments import dia16_study, dia16b, dia17_study, dia18
from experiments.dia03.active_study import require, world
from experiments.dia03.loom import digest
from experiments.dia16_campaign import behavior, design


def check(row, name, seed, study=dia16_study):
    case = world(
        {
            "repeat": "rare",
            "to_rare": "rare",
            "switch": "recurring",
            "switch_repeat": "recurring",
            "early": "recurring",
        }.get(name, name),
        seed,
    )
    require(
        row["seed"] == seed
        and row["block"] == name
        and row["prior"] == case.prior
        and row["queries"] == list(case.test),
        "history mismatch",
    )

    def answer(x, i):
        if name == "to_rare":
            order = case.inactive if i < 2 else case.orders[-1]
        elif name in ("switch", "switch_repeat", "early"):
            order = (
                case.orders[-1] if i < (1 if name == "early" else 2) else case.inactive
            )
        else:
            return case.answer(x)
        return "".join(x[k] for k in order)

    gold = [answer(x, 3) for x in case.test]
    require(
        row["gold"] == gold and set(row["arms"]) == set(study.ARMS),
        "gold or policies changed",
    )
    for m, r in row["arms"].items():
        transcript = [*row["prefix"], r["purchase"]]
        require(
            len(transcript) == len({x for x, _ in transcript}) == 3,
            "duplicate purchase",
        )
        for i, (x, reply) in enumerate(transcript):
            require(
                x in case.pool
                and len(reply) == 7
                and reply.get("") == "0"
                and all(sorted(q) == sorted(x) for q in reply if q),
                "budget mismatch",
            )
            require(
                all(v == str(int(q == answer(x, i))) for q, v in reply.items()),
                "reply mismatch",
            )
        match = [a == b for a, b in zip(r["first"], gold, strict=True)]
        require(
            r["correct"] == sum(match) and match[0] == r["first_correct"], "bad score"
        )
        if study not in (dia17_study, dia18) and m in ("detect", "value", "entropy"):
            best = max(row["scores"], key=lambda item, m=m: round(item[m], 12))
            x, guess = best["choice"]
            require(
                x == r["purchase"][0] and set(guess) == set(r["purchase"][1]) - {""},
                "wrong acquisition",
            )
        if m == "legacy":
            require(r["purchase"] == row["arms"]["value"]["purchase"], "buyer drift")
        if m in ("probe", "joint"):
            _, x, guess = max(row["options"][m], key=lambda r: round(r[0], 12))
            require(
                x == r["purchase"][0] and set(guess) == set(r["purchase"][1]) - {""},
                "probe decision mismatch",
            )
        if m in ("last", "fast", "size", "equal", "tilt", "trained", "uniform"):
            require(
                r["purchase"] == row["arms"]["filter"]["purchase"], "unequal transcript"
            )
    return row["arms"]


def verify(folder):
    def read(file):
        return json.loads((folder / file).read_bytes())

    report = read("report.json")
    plan = read("plan.json")
    revised = plan["spec"]["campaign_id"] == "BALAH-DIA16B"
    if plan["spec"]["campaign_id"] == "BALAH-DIA17":
        revised = "learned"
    if plan["spec"]["campaign_id"] == "BALAH-DIA18":
        revised = "robust"
    study = (
        dia18
        if revised == "robust"
        else dia17_study
        if revised == "learned"
        else dia16b
        if revised
        else dia16_study
    )
    count = 48 if revised else 64
    n_histories = len(study.BLOCKS) * count
    require(
        design(report["source"], False, revised) == plan
        and report["protocol"] == plan["protocol_sha256"],
        "plan changed",
    )
    data = {}
    hashes = []
    for name, start in study.BLOCKS.items():
        data[name] = []
        for s in range(start, start + count):
            row = read(f"history-{s}.json")
            require(row["protocol"] == report["protocol"], "foreign protocol")
            data[name].append(check(row, name, s, study))
            hashes.append(digest(behavior(row)))
    require(
        len(list(folder.glob("history-*.json"))) == n_histories
        and report["jobs"] == n_histories * len(study.ARMS),
        "missing jobs",
    )
    require(digest(hashes) == report["history_digest"], "behavior drift")
    require(
        all(report[k] == v for k, v in study.summarize(data).items()), "aggregate drift"
    )
    for stage in ("execution", "replay"):
        require(read(stage + "/parity.json")["passed"], "parity failed")
        for n, count in ((0, 4), (2, 2)):
            gate = read(f"{stage}/stage{n}.json")
            require(not gate["has_adapter_error"], "adapter error")
            if n == 0:
                require(
                    gate["counts"]["PASS"] == count and gate["counts"]["FAIL"] == 0,
                    "stage 0 failed",
                )
            else:
                require(gate["counts"] == report["stage2_counts"], "stage 2 drift")
                checks = {v["test_id"]: v for v in gate["verdicts"]}
                require(checks["G01"]["status"] == "PASS", "exposure failure")
                if gate["counts"]["FAIL"]:
                    require(
                        gate["counts"]["FAIL"] == 1
                        and checks["G02"]["status"] == "FAIL"
                        and checks["G02"]["root_cause"]["code"]
                        == "STATISTICAL_REGRESSION_VS_BASELINE",
                        "unexpected failure",
                    )
                    print(stage, checks["G02"]["reason"])
    return report


if __name__ == "__main__":
    import sys

    print(verify(Path(sys.argv[1]))["history_digest"])
