"""DIA-44 inference on frozen Janus United checkpoints."""

import argparse
import hashlib
import json
import subprocess
import time
import zipfile
from pathlib import Path

import torch

from experiments import dia43, dia44
from experiments.meridian import extension
from tools.run_dia43 import get_batch
from tools.run_united42 import Bridge, load, qualify, save


def score_clean(batch, tree):
    _, table, _, gold, _ = batch
    rows = torch.arange(len(table))
    q = torch.tensor(tree["questions"])
    index = torch.zeros(len(rows), dtype=torch.long)
    for offset in (0, 1, 3):
        indices = q[rows, offset + index]
        index = index * 2 + gold[rows, 32 + indices].long()
    chosen = torch.tensor(tree["choices"])[rows, index]
    return (table[rows, :, chosen] == gold).all(1).tolist()


def run(batch, modes, model=None):
    _, table, obs, _, _ = batch
    public = table[:, :96]
    trees = {}
    for mode in modes:
        start = time.monotonic()
        tree = dia44.build_tree(public, obs, mode, model)
        elapsed = time.monotonic() - start
        # One single world per panel, including both alternative replies.
        for j in range(0, len(table), 24):
            solo = dia44.build_tree(public[j : j + 1], obs[j : j + 1], mode, model)
            if any(tree[k][j] != solo[k][0] for k in solo):
                raise RuntimeError(f"decision parity failed {mode} {j}")
        tree["seconds"] = elapsed
        trees[mode] = tree
    return trees


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(44)
    root = args.root
    root.mkdir(exist_ok=True, parents=True)
    batches = {}
    hashes = {}
    for b in dia44.BASES:
        batch = get_batch(root, b)
        hashes[b] = hashlib.sha256((root / f"{b}.json").read_bytes()).hexdigest()
        trees = run(batch, dia44.COMMITTEE)
        receipt = root / f"controls-{b}.json"
        if receipt.exists():
            prev = json.loads(receipt.read_text())
            if hashes[b] != prev["input"] or any(
                prev["trees"][mode][k] != trees[mode][k]
                for mode in trees
                for k in ("questions", "choices")
            ):
                raise RuntimeError("control replay mismatch")
        else:
            save(receipt, {"input": hashes[b], "trees": trees})
        print(
            b,
            {mode: sum(score_clean(batch, t)) for mode, t in trees.items()},
            flush=True,
        )
        batches[b] = batch
    if not args.archive:
        return
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    reports = []
    with zipfile.ZipFile(args.archive) as z:
        for cfg in extension.jobs():
            if cfg["width"] != 512:
                continue
            name = cfg["name"]
            print(name, flush=True)
            path = root / name
            m, digest = load(z, cfg, "cuda:0")
            live = qualify(m, cfg, path, commit)
            with torch.no_grad():
                wrapped = dia43.FixedBatch(m).eval()
                trees = {
                    b: run(batch, dia44.NEURAL, wrapped) for b, batch in batches.items()
                }
                del wrapped
            stage = Bridge.run_v4_stage1_checkpoint(
                live, batch_size=32, out_dir=path / "stage1"
            )
            if (
                stage["has_adapter_error"]
                or live.get_parameter_digest() != digest
                or any(
                    v["status"] == "FAIL" and v["test_id"].startswith("I")
                    for v in stage["verdicts"]
                )
            ):
                raise RuntimeError("failed stage1")
            save(
                path / "trees.json",
                {"weights": digest, "config": cfg, "input": hashes, "trees": trees},
            )
            cases = {
                f"{b}/{i}": v
                for b, batch in batches.items()
                for i, v in enumerate(score_clean(batch, trees[b]["paired_plan"]))
            }
            print(stage["counts"], sum(cases.values()), flush=True)
            reports.append(
                {
                    "model_id": name,
                    "device": "cuda:0",
                    "case_outcomes": cases,
                    "training_metadata": {
                        "seed": cfg["seed"],
                        "n_seeds": 1,
                        "effective_batch_size": 64,
                        "attempted_updates": 4096,
                        "successful_updates": 4096,
                    },
                }
            )
            del live, m
    out = root / "stage2"
    out.mkdir(exist_ok=True)
    report = Bridge.run_v4_stage2_campaign(reports, out_dir=out)
    save(out / "stage2.json", report)
    print("stage2", report["counts"])
    if report["has_adapter_error"]:
        raise RuntimeError("campaign adapter error")


if __name__ == "__main__":
    main()
