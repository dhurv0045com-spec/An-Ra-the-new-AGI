"""Build curated receipts from saved evidence only. No optimization or test calls."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / "Janus-110"


def read(name):
    return json.loads((OUT / (name + ".json")).read_bytes())


def publish(number, data):
    target = ROOT / "Experiment Result" / "Gauntlet" / f"DIA{number}"
    target.mkdir(parents=True, exist_ok=True)
    (target / "summary.json").write_text(
        json.dumps({"schema": f"janus-dia{number}-pilot-v1", **data}, indent=2) + "\n",
        encoding="utf8",
    )


def main():
    result = read("LOCKED_TEST")
    runs = result["runs"]
    seeds = [7, 19, 31]
    for arm in ("revision", "flexible", "attention", "mixed", "matched"):
        for item in read(arm)["runs"]:
            assert item["sha"] == runs[item["checkpoint"]]["sha"]
    publish(
        106,
        {
            "splits": result["audit"],
            "controls": result["controls"],
            "data_gate": read("data_gate")["counts"],
            "branch_base": "8ff7c848",
            "held_out_unit": "semantic problem, with multiple views per pair",
            "legacy_cold_digest": result.get("legacy_weight_digest"),
        },
    )
    publish(
        107,
        {
            "exploratory": read("trial")["runs"],
            "ce_vs_margin": read("revision")["runs"],
            "variable_offset": read("flexible")["runs"],
        },
    )
    publish(
        108,
        {
            "development": {
                a: read(a)["runs"] for a in ("attention", "mixed", "matched")
            },
            "locked": {k: v for k, v in runs.items() if k.endswith(".pt")},
            "limitations": "Three-byte addresses. Explicit query and operation. Local read offsets 1..5. Bounded context.",
        },
    )
    agents = {str(s): runs[f"agent-{s}"] for s in seeds}
    publish(
        109,
        {
            "single_lock_fit": {str(s): read(f"agent-dev-{s}")["train"] for s in seeds},
            "locked": {s: r["worlds"] for s, r in agents.items()},
            "original_v2": {s: r["original"] for s, r in agents.items()},
        },
    )
    publish(
        110,
        {
            "status": "CPU_PILOT",
            "post_freeze_challenge": read("challenge"),
            "timing_extension_early": read("temporal"),
            "timing_extension_fresh": read("temporal-final"),
            "seeds": seeds,
            "agent": {
                s: {k: v for k, v in r.items() if k not in ("worlds", "original")}
                for s, r in agents.items()
            },
            "platform": (OUT / "preflight.txt").read_text().splitlines(),
            "kill_probes": {p["probe_id"]: p["status"] for p in read("kill")},
            "tests": (OUT / "pytest.log").read_text().splitlines()[-1],
        },
    )
    for k, v in result["controls"].items():
        print(k, v["changed"], v["stable"])
    for a in ("revision", "flexible", "attention", "mixed", "matched"):
        for w in [0.0, 0.4] if a in ("revision", "flexible") else [0.0]:
            rows = [runs[f"{a}-{s}-{w}.pt"] for s in seeds]
            print(
                a,
                w,
                [
                    [r["scores"][k][0] for r in rows]
                    for k in (
                        "changed",
                        "stable",
                        "K",
                        "single_PLAN",
                        "single_LATEST",
                        "single_FIRST",
                    )
                ],
                [[r[k][0] for r in rows] for k in ("spaced", "word", "far")],
            )
    for s, r in agents.items():
        print(
            s,
            r["params"],
            r["normal"]["changed"],
            r["no_address"]["changed"],
            r["no_revision"]["changed"],
            r["original"],
        )
        for k, v in r["worlds"].items():
            if k.startswith("2_") or k == "1_active":
                print(k, v["goals"], v["correct_declares"], v["mean_return"])


if __name__ == "__main__":
    main()
