"""Join hot results to paired per-history probes for GAUNTLET G01 and G02."""

import json
import sys
from pathlib import Path

from experiments.dia03.loom import digest
from experiments.janus_unified.lessons import PANELS, UNSEEN
from experiments.janus_unified.train import ARMS, MODES, Bridge, plan, summarize


def review(folder):
    def read(path):
        return json.loads((folder / path).read_bytes())

    report = read("report.json")
    seeds = tuple(report["seeds"])
    steps = report["records"][0]["steps"]
    if (seeds, steps) not in [((301,), 2), ((307, 311, 313), 256)] or plan(
        report["source"], seeds, steps
    ) != read("plan.json"):
        raise ValueError("unregistered screen")
    n = 4 if steps == 2 else 96
    data = {}
    paired = {m: {} for m in ("meridian", "full")}
    for seed in seeds:
        data[seed] = {p: {} for p in PANELS}
        for arm in ARMS:
            name = f"{arm}-{seed}"
            job = read(f"{name}/result.json")
            if (
                job["steps"] != steps
                or {k: v for k, v in job.items() if k != "metrics"}
                not in report["records"]
            ):
                raise ValueError("job mismatch")
            for panel in PANELS:
                block = job["metrics"][panel]
                if set(block) != set(
                    (*MODES, "exact") if arm == "conditioned" else ("meridian",)
                ):
                    raise ValueError("missing controls")
                data[seed][panel].update(block)
                for m, row in block.items():
                    choices = row["choices"]
                    if (
                        len(choices) != 3
                        or any(len(t) != n for t in choices)
                        or any(
                            len(set(t)) != 3 or min(t) < 0 or max(t) > 7
                            for t in zip(*choices, strict=True)
                        )
                    ):
                        raise ValueError("bad purchase")
                    if (
                        len(row["by_history"]) != n
                        or sum(row["by_history"]) != row["correct"]
                        or len(row["first"]) != n
                        or row["words"] != 8 * n
                    ):
                        raise ValueError("bad outcomes")
                    if m in paired and panel in UNSEEN:
                        for i, value in enumerate(row["first"]):
                            paired[m][f"{seed}/{panel}/{i}"] = value
    if digest(data) != report["metrics_digest"] or any(
        report[k] != v for k, v in summarize(data).items()
    ):
        raise ValueError("summary mismatch")
    arms = [
        {
            "model_id": m,
            "device": "cpu",
            "case_outcomes": cases,
            "training_metadata": {
                "attempted_updates": steps * len(seeds),
                "successful_updates": steps * len(seeds),
                "effective_batch_size": 32,
                "n_seeds": len(seeds),
            },
        }
        for m, cases in paired.items()
    ]
    stage = Bridge.run_v4_stage2_campaign(arms, out_dir=folder / "paired")
    if stage["has_adapter_error"] or stage["coverage_summary"]["measured"] < 2:
        raise ValueError(stage["counts"])
    report["paired_stage2"] = {v["test_id"]: v["status"] for v in stage["verdicts"]}
    report["first_probe"] = {m: sum(cases.values()) for m, cases in paired.items()}
    return report


if __name__ == "__main__":
    result = review(Path(sys.argv[1]))
    print(result["paired_stage2"], result["first_probe"])
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_bytes((json.dumps(result, indent=2) + "\n").encode())
