"""Rebuild five historical-review CSVs from a campaign ZIP, without loading a checkpoint.

Use the Python environment for the historical Elendril source (including torch).
--source is the root of the pinned Elendril checkout or exported source directory.
"""
import argparse
import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path

PIN = "07a3a189b6fb2a7f119aefe9e5d0c65cb37ce9fd"
SOURCES = {
    "experiments/x2/lineage_runner.py": "95cd96f9956dac99f77dbce397bbc9524b7ebab08cf2a915c31a2b8a0c380297",
    "experiments/x2/tasks.py": "82bb1045043cf3f0c89725c54aa7df500f961d5e277b08cfe10a6279ccc28b44",
    "experiments/elendril_x2.py": "64e90adfe5d2625694bcaeea935688d71ef889dff6c35d71f6e51c48fd0292ee",
}
GRAFT_FIELDS = ("init_seed", "order_seed", "successful_updates", "parameter_count",
                "strict_grammar_rate", "terminal_supported_acc", "mean_bellman_regret",
                "mean_loss", "renderer_gap", "matched_acc", "crossed_acc", "spec_sha256",
                "realized_exposure_sha256", "custody_checkpoint_sha256")


def source_worlds(source):
    for relative, expected in SOURCES.items():
        data = (source / relative).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"{relative} differs from pinned Elendril {PIN}")
    sys.path.insert(0, str(source))
    from experiments.x2.lineage_runner import X2EnvironmentKernel, x2_dataset_factory
    bundle = x2_dataset_factory(
        {"dataset_name":"x2_production_stream", "seed":7, "split":"train"}, cpu_canary=False
    )
    return X2EnvironmentKernel(), {w["world_id"]:w for w in bundle["eval_worlds"]}


def x2_rows(archive, source):
    kernel, worlds = source_worlds(source)
    result = []
    for arm in ("P", "R"):
        root = f"B-{arm}-S20-7-1007"
        receipt = json.loads(archive.read(root + "/receipt.json"))
        if receipt["source_commit"] != PIN:
            raise ValueError(f"{root} trained under a different historical implementation")
        member = root + "/x2/EPISODES.jsonl"
        for n, raw in enumerate(archive.read(member).splitlines(), 1):
            row = json.loads(raw)
            world = worlds[row["world_id"]]
            state = kernel.initial_state(world)
            gold = (row["gold_op"], row["gold_arg"])
            predicted = (row["pred_op"], row["pred_arg"])
            if kernel.observe(state).obs_id != row["obs_id"] or kernel.ideal_action(state) != gold:
                raise ValueError(f"Archived observation or oracle action mismatch at {member}:{n}")
            verified = kernel.verify(world, [predicted])["correct"]
            result.append(dict(arm=arm, source=member, row=n, **row,
                               first_action_match=predicted == gold, rescored_single_action=verified))
    return result


def point7_rows(archive):
    rows = []
    for arm in ("fixed", "varied", "anchor", "both"):
        member = f"D-{arm}-original-0-1000/result.json"
        result = json.loads(archive.read(member))
        for row in result["summary"]["theorem27_qios_no_skip_delta1"]["perSeed"]:
            rows.append(dict(arm=arm, source=member, **row))
    return rows


def graft_tables(archive):
    arms, families, milestones = [], [], []
    for arm in ("parent", "graft", "sham", "dense"):
        member = f"E-{arm}-S20-7-1007/receipt.json"
        receipt = json.loads(archive.read(member))
        if receipt["source_commit"] != PIN:
            raise ValueError(f"Unexpected historical implementation in {member}")
        metrics = receipt["development_metrics"]
        fields = {k:metrics[k] for k in GRAFT_FIELDS}
        arms.append(dict(arm=arm, source=member, **fields, **metrics["milestones"]["1024"]))
        for family, accuracy in metrics["per_family_joint"].items():
            # Pinned evaluation uses 16 semantic groups per family and four views per group.
            correct = 16 * accuracy
            if not float(correct).is_integer():
                raise ValueError(f"Unexpected 16-group denominator in {member}: {family}")
            families.append(dict(arm=arm, family=family, joint_accuracy=accuracy,
                                 joint_correct=int(correct), semantic_groups=16, source=member))
        for step, values in metrics["milestones"].items():
            milestones.append(dict(arm=arm, step=step, **values, source=member))
    return {"e_x6_arms.csv":arms, "e_x6_family.csv":families, "e_x6_milestones.csv":milestones}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="HEXCORE_CAMPAIGN_FULL.zip")
    parser.add_argument("--source", type=Path, required=True, help=f"Elendril source at {PIN}")
    parser.add_argument("--output", type=Path, required=True, help="Destination for the five CSVs")
    args = parser.parse_args()
    with zipfile.ZipFile(args.archive) as archive:
        tables = {"b_x2_episode_rescore.csv":x2_rows(archive, args.source.resolve()),
                  "d_point7_per_seed.csv":point7_rows(archive), **graft_tables(archive)}
    args.output.mkdir(exist_ok=True, parents=True)
    for name, rows in tables.items():
        with (args.output / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"{name} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
