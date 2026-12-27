"""Exploratory fixed-choice interventions. Hidden labels are used only by this judge."""

import argparse
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from experiments.dia03.active_report import paired
from experiments.dia03.active_study import independent_target, require, world
from experiments.dia03.adaptive_groups import AdaptiveGroups
from tools.verify_dia12 import check_bundle

SOURCE = "218ae51fd04ab5a45ee803c2c72d7ec520b6fe2b"


def intervene(case, trial):
    """Hold the inputs fixed. Vary label disclosure and which old evidence votes."""
    active = case.orders[-1]
    require(
        len(set(case.orders[4:])) == 1 and case.inactive is not None,
        "requires a stable return",
    )
    same = [p for p, o in zip(case.prior, case.orders[:4], strict=True) if o == active]
    require(0 < len(same) < 4, "expected competing prior rules")
    choices = trial["choices"]
    require(
        len(choices) == len(set(choices)) == 3 and set(choices) <= set(case.pool),
        "invalid choices",
    )
    all_pairs = [[x, independent_target(x, active)] for x in choices]
    observed = [p for p, hit in zip(all_pairs, trial["positives"], strict=True) if hit]
    gold = [independent_target(x, active) for x in case.test]

    def correct(examples):
        predictor = AdaptiveGroups(examples)
        return sum(
            predictor.rank(x, "adaptive")[0] == truth
            for x, truth in zip(case.test, gold, strict=True)
        )

    factual = correct(case.prior + observed)
    require(factual == trial["trajectory"][-1]["top1"], "factual mismatch")
    return {
        "observed": factual,
        "reveal_misses": correct(case.prior + all_pairs),
        "filter_prior": correct(same + observed),
        "both": correct(same + all_pairs),
        "no_prior": correct(observed),
        "no_prior_reveal": correct(all_pairs),
    }


def summarize(rows):
    keys = list(rows[0])
    return {
        "n_histories": len(rows),
        "questions": len(rows) * 8,
        "correct": {k: sum(row[k] for row in rows) for k in keys},
        "paired_vs_observed": {
            k: paired([row[k] - row["observed"] for row in rows]) for k in keys[1:]
        },
    }


def diagnose(folder):
    archive = check_bundle(folder)
    with ZipFile(archive) as z:
        plan = json.loads(z.read("plan.json"))
        data = json.loads(z.read("histories.json"))
        manifest = json.loads(z.read("BUNDLE_MANIFEST.json"))
    require(
        plan["spec"]["source_commit"] == manifest["source"] == SOURCE, "wrong source"
    )
    require(manifest["protocol_sha256"] == plan["protocol_sha256"], "protocol mismatch")
    result = {
        "source": SOURCE,
        "protocol_sha256": plan["protocol_sha256"],
        "scope": "Exploratory. Fixed recorded choices. Privileged evidence, no policy credit.",
        "panels": {},
    }
    for key, panels in (
        ("recurring_pooled", ("recurring", "repeat")),
        ("rare", ("rare",)),
    ):
        rows, hits, traces = [], Counter(), []
        for block in plan["spec"]["blocks"]:
            name = block["block_id"]
            if name not in panels:
                continue
            for seed, pair in zip(block["seeds"], data[name], strict=True):
                trial = pair["within"]
                case = world(name, seed)
                result_row = intervene(case, trial)
                hits[sum(trial["positives"])] += 1
                rows.append(result_row)
                if name == "rare" and seed == 4340:
                    traces.append(
                        {
                            "seed": seed,
                            "choices": trial["choices"],
                            "hits": trial["positives"],
                            "correct": result_row,
                        }
                    )
        result["panels"][key] = {
            **summarize(rows),
            "histories_by_number_of_hits": [hits[i] for i in range(4)],
            "illustrations": traces,
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exports", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = diagnose(args.exports)
    args.output.write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf8", newline="\n"
    )
    for k, v in result["panels"].items():
        print(k, v["correct"], v["histories_by_number_of_hits"])
