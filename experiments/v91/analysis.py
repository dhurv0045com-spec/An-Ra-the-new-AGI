"""Matched effects and fixed, falsifiable confirmation rule. Never select on confirmation."""

from experiments.v9.scoring import contrast

from .evaluation import grade, mean, references, replay, retention
from .plan import BLOCKS, BY_ID, NOMINEES, PRIMARY, REQUIRED

TESTS = {
    "bridge": (("full", "random"), ("full", "matched"), ("full", "fixed"), ("matched", "random")),
    "core": (
        PRIMARY,
        ("value", "sham"),
        ("value", "byte_value"),
        ("numeric", "fixed"),
        ("byte_value", "fixed"),
        ("full", "raw"),
        ("full", "matched"),
        ("full", "cents"),
        ("paired", "full"),
        ("paired", "scale"),
        ("paired", "permuted"),
    ),
}


def summary(score):
    return {k: v for k, v in score.items() if k != "rows"}


def validation(records, tiny):
    jobs, effects = {}, {}
    for jid, r in records.items():
        points = {}
        for h in r["history"]:
            if "validation" in h:
                v = h["validation"]
                metrics = grade(v["logits"], "validation", tiny)
                points[str(h["update"])] = {
                    "joint": metrics["joint"],
                    "regret": metrics["regret_cents"],
                    "composition": retention(v["composition"], tiny),
                    "slopes": v["slopes"],
                }
        jobs[jid] = {
            "metrics": summary(r["metrics"]),
            "curve": points,
            "parameters": r["parameters"],
            "peak_bytes": r["peak_bytes"],
            "overflow_retries": sum(h["overflows"] for h in r["history"]),
            "train_seconds": round(mean(h["seconds"] for h in r["history"]) * len(r["history"]), 5),
            "eval_seconds": r["eval_seconds"],
        }
    for block in BLOCKS:
        arms = {}
        for jid, r in records.items():
            j = BY_ID[jid]
            if j.block == block:
                arms.setdefault(j.mode, {})[j.seed] = r["metrics"]["rows"]
        for a, b in TESTS.get(block, (PRIMARY,)):
            if len(arms.get(a, {})) == len(arms.get(b, {})) == 5:
                effects[f"{block}-{a}-vs-{b}"] = contrast(arms[a], arms[b])
    return {
        "jobs": jobs,
        "effects": effects,
        "references": {k: summary(v) for k, v in references("validation", tiny).items()},
    }


def primary(records, checks, tiny):
    if not REQUIRED.issubset(records) or set(checks) != {j.id for j in NOMINEES}:
        raise ValueError("Incomplete frozen comparison")
    arms = {}
    for j in NOMINEES:
        doc = checks[j.id]
        if doc["weights"] != records[j.id]["nominee"] or doc["weights"] != records[j.id]["weights"]:
            raise ValueError("Confirmation subject mismatch")
        score = replay(j, doc["evidence"], tiny, "confirm")
        if score != doc["metrics"]:
            raise ValueError("Confirmation replay mismatch")
        arms.setdefault(j.mode, {})[j.seed] = score
    a, b = PRIMARY

    def rows(name):
        return {s: r["rows"] for s, r in arms[name].items()}

    def avg(mode, key):
        return mean(s[key] for s in arms[mode].values())

    tests = {mode: contrast(rows(a), rows(mode)) for mode in arms if mode != a}
    cheap = references("confirm", tiny)["fee"]
    tests["fee"] = contrast(rows(a), {s: cheap["rows"] for s in arms[a]})
    abstain = {
        mode: mean(r["recall"]["ABSTAIN"] for r in scores.values()) for mode, scores in arms.items()
    }
    gates = {
        "primary": tests[b]["passed"],
        "controls": all(tests[k]["bootstrap"]["joint"]["ci95"][0] > 0 for k in ("fee", "sham")),
        "regret": avg(a, "regret_cents") < min(cheap["regret_cents"], avg(b, "regret_cents")),
        "retention": avg(a, "composition") >= avg(b, "composition") - 0.02,
        "abstain": abstain[a] >= abstain[b] - 0.02,
        "component": avg(a, "joint") > avg(a, "muted_joint"),
    }
    return {
        "contrasts": tests,
        "gates": gates,
        "abstain": abstain,
        "eligible_for_review": all(gates.values()) and not tiny,
        "references": {k: summary(v) for k, v in references("confirm", tiny).items()},
        "cause": "UNRESOLVED",
        "promotion": False,
    }
