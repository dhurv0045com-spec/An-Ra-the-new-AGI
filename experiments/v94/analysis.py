"""Score observations before accepting them. Recover incomplete cohorts without imputing missing runs."""

import math
from statistics import mean

from anra_v5.planthir.gauntlet_bridge import GauntletBridge

from . import data_budget, forensics, memory, operators, scaling
from .plan import BATCH, SEEDS

TASKS = {
    "op": operators,
    "mix": scaling,
    "memory": memory,
    "frozen": forensics,
    "budget": data_budget,
}


def old(panel):
    return GauntletBridge.verify_decision_receipt(panel, pairs_per_stake=8)["by_split"][
        "fresh"
    ]["mean_regret_cents"]


def metrics(job, r):
    history = r["history"]
    if any(
        not math.isfinite(x[k]) for x in history for k in ("loss", "norm", "seconds")
    ):
        raise ValueError("trajectory")
    for key in ("target_tokens", "input_tokens"):
        if r["exposure"][key] != sum(x[key] for x in history):
            raise ValueError("exposure")
    if (
        job.track == "budget"
        and r["exposure"]["target_tokens"] != job.updates * 1024 * BATCH["budget"]
    ):
        raise ValueError("budget")

    def score(panel):
        if (panel["seed"], panel["arm"]) != (job.seed, job.variant):
            raise ValueError("identity")
        if job.track == "mix" and (
            len(panel["decision"]["worlds"]) != (4 if job.scale == "tiny" else 192)
            or not panel["diagnostics"]
            or not all(math.isfinite(x) for x in panel["diagnostics"].values())
        ):
            raise ValueError("mix")
        if job.track in ("budget", "memory", "frozen") and panel["tiny"] != (
            job.scale == "tiny"
        ):
            raise ValueError("coverage")
        d = TASKS[job.track].replay(panel)
        if job.track == "op":
            d["old_regret"] = old(panel["decision"])
        return d

    out = score(r["result"])
    out["endpoint"] = job.updates
    probes = {x["update"]: score(x["probe"]) for x in history if "probe" in x}
    if sorted(probes) != job.probes:
        raise ValueError("missing probes")
    if job.track == "op":
        b = job.updates // 2
        out["t_change"] = out["t"] - probes[b]["t"]
        out["regret_change"] = out["old_regret"] - old(history[0]["initial_decision"])
        out["u_gain192"] = probes.get(b + 192, out)["u"] - probes[b]["u"]
        out["first_t_drop"] = next(
            (
                step - b
                for step, d in [*probes.items(), (job.updates, out)]
                if d["t"] < probes[b]["t"] - 0.10
            ),
            -1,
        )
    for step, d in probes.items():
        out.update({f"step{step}_{k}": v for k, v in d.items()})
    if not all(math.isfinite(x) for x in out.values()):
        raise ValueError("nonfinite endpoint")
    return {k: round(float(v), 8) for k, v in out.items()}


def report(scores):
    contrasts = {}
    for name in sorted({i.rsplit("-", 1)[0] for i in scores}):
        track, scale, arm = name.split("-")
        refs = []
        if track == "op":
            refs = [
                "op-" + scale + "-" + a
                for a in ("terminal_dense", "dense", "moments", "reset")
                if a != arm
            ]
        if track == "mix":
            refs = ["mix-" + scale + "-" + a for a in ("base", "combo") if a != arm]
            if scale == "S50":
                refs.append("mix-S20-" + arm)
        if track == "memory" and arm != "attention":
            refs = ["memory-small-attention"]
        for ref in refs:
            rows = {}
            for seed in SEEDS:
                a, b = [scores.get(k + "-" + str(seed)) for k in (name, ref)]
                if a and b:
                    # Compare mixed runs at shared horizons only. Do not subtract 8192 from 2560.
                    if track == "mix":

                        def at(r, horizon):
                            prefix = f"step{horizon}_"
                            return (
                                {
                                    k[len(prefix) :]: v
                                    for k, v in r.items()
                                    if k.startswith(prefix)
                                }
                                if prefix + "composition" in r
                                else (
                                    {
                                        k: v
                                        for k, v in r.items()
                                        if not k.startswith("step")
                                    }
                                    if r.get("endpoint") == horizon
                                    else {}
                                )
                            )

                        rows[str(seed)] = {}
                        for h in (2560, 5120, 8192):
                            left, right = at(a, h), at(b, h)
                            rows[str(seed)].update(
                                {
                                    f"{h}_{k}": round(left[k] - right[k], 8)
                                    for k in left
                                    if k in right
                                }
                            )
                    else:
                        rows[str(seed)] = {
                            k: round(a[k] - b[k], 8)
                            for k in a
                            if k in b
                            and not k.startswith("step")
                            and "as_" not in k
                            and k != "first_t_drop"
                        }
            if rows:
                common = set.intersection(*(set(r) for r in rows.values()))
                contrasts[name + " minus " + ref] = {
                    "paired": rows,
                    "mean": {k: mean(r[k] for r in rows.values()) for k in common}
                    if len(rows) == 3
                    else {},
                }
    return {
        "scores": scores,
        "operator_screen": screen(scores),
        "contrasts": contrasts,
        "cause": "UNRESOLVED",
        "promotion": False,
        "scope": "Development only. Compare across volumes by job ID.",
    }


def screen(scores):
    # Development triage only. Missing controls and incomplete replication cannot pass.
    result = {}
    for key in sorted({i.rsplit("-", 1)[0] for i in scores if i.startswith("op-")}):
        _, scale, arm = key.split("-")
        if arm.startswith("terminal"):
            continue
        rows = {}
        for seed in SEEDS:
            row = scores.get(f"{key}-{seed}")
            control = scores.get(f"op-{scale}-terminal_dense-{seed}")
            if row is None or control is None:
                continue
            checks = {
                "primitives": min(row["t"], row["u"]) >= 0.90,
                "composition": row["cross"] >= 0.80,
                "order": row["both_order"] >= 0.75,
                "transport": row.get("changed", 0) >= 0.80,
                "retention": row["regret_change"] <= 2,
                "advantage": round(row["cross"] - control["cross"], 8) >= 0.10,
            }
            rows[str(seed)] = [k for k, passed in checks.items() if not passed]
        result[key] = {
            "failed_checks": rows,
            "status": "INCOMPLETE"
            if len(rows) != len(SEEDS)
            else "MISSED"
            if any(rows.values())
            else "REPLICATE",
        }
    return result
