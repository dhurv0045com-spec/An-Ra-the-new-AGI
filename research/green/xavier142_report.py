"""Compare all cases, including the original 23 misses, without passing metadata to the model."""

import json
import sys
from collections import Counter
from pathlib import Path

from gauntlet.v4.tasks import build_fewshot_tasks


def read(path):
    return json.loads(path.read_text())


def outcomes(path):
    return read(path / "GAUNTLET_GPU_SCORECARD.json")["arms"][0]["case_outcomes"]


def summarize(workspace, out):
    prior = outcomes(workspace / "X14-final-neural/continual")
    raw = outcomes(workspace / "X14-rescore/protected")
    annotations = {
        c.case_id: (c.metadata["shots"], c.metadata["control"])
        for c in build_fewshot_tasks()
    }
    subset = {k for k, v in prior.items() if not v}
    if len(subset) != 23:
        raise ValueError("need original panel")
    result = {"skills": read(workspace / "X142-memory/retention.json"), "arms": {}}
    for name in ["X142-full", "X142-retain", "X142-induction"]:
        folder = workspace / name
        log = read(folder / "run.json")
        arm = read(folder / "live/GAUNTLET_GPU_SCORECARD.json")["arms"][0]
        y = arm["case_outcomes"]
        if not (
            y.keys() == raw.keys() == prior.keys() and y == outcomes(folder / "cold")
        ):
            raise ValueError("panel mismatch")
        log["changed_count"] = len(log.pop("changed"))
        log["previous_23"] = sum(y[k] for k in subset)
        log["vs_141_lost"] = sum(prior[k] and not y[k] for k in y)
        log["verdicts"] = {
            v["test_id"]: [v["status"], v["value"]] for v in arm["verdicts"]
        }
        result["arms"][name] = log
    panels = {
        "raw_before": raw,
        "previous": prior,
        **{k: outcomes(workspace / k / "live") for k in result["arms"]},
    }
    result["few_shot"] = []
    for k in sorted(prior):
        if "FEWSHOT" not in k:
            continue
        key = k.split("::")[1]
        shots, control = annotations[key]
        result["few_shot"].append(
            {
                "id": key,
                "examples": shots,
                "control": control,
                **{n: y[k] for n, y in panels.items()},
            }
        )
    print(
        Counter(
            (r["examples"], r["control"])
            for r in result["few_shot"]
            if not r["previous"]
        )
    )
    for name, scores in panels.items():
        print(
            name,
            sum(scores.values()),
            sum(scores[k] for k in subset),
            sum(r[name] for r in result["few_shot"]),
        )
    out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    summarize(*map(Path, sys.argv[1:]))
