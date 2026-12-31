"""DIA-43 frozen inference runner. Keep owner archives and receipts outside Git."""

import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

import torch

from experiments import dia43
from experiments.meridian import extension
from tools.run_united42 import Bridge, load, qualify, save


def restore(base, data):
    import numpy as np

    rows = []
    for xs, programs in zip(
        torch.cat([dia43.transcript(i, base)[0] for i in range(33, 43)]).tolist(),
        data["programs"],
        strict=True,
    ):
        packed = b"".join(dia43.evaluate(p).to_bytes(32, "little") for p in programs)
        table = np.unpackbits(
            np.frombuffer(packed, dtype=np.uint8).reshape(dia43.WIDTH, 32),
            axis=1,
            bitorder="little",
        )
        rows.append(torch.from_numpy(table[:, xs].T))
    obs, gold = zip(
        *(dia43.transcript(i, base)[1:] for i in range(33, 43)), strict=True
    )
    batch = (
        data["programs"],
        torch.stack(rows).float(),
        torch.cat(obs),
        torch.cat(gold),
        data["cost"],
    )
    if dia43.run(None, batch, False) != data:
        raise ValueError("candidate replay mismatch")
    return batch


def get_batch(root, base):
    path = root / f"{base}.json"
    if path.exists():
        return restore(base, json.loads(path.read_text()))
    batch = dia43.prepare(base)
    save(path, dia43.run(None, batch, False))
    return batch


def verify_parity(model, batch, arms, revision=False):
    # One row from each regime through a different batch shape.
    subset = [k * 24 for k in range(10)]
    small = (None, *(x[subset] for x in batch[1:4]), None)
    for name, score in dia43.run(model, small, True, revision).items():
        for k, values in score.items():
            if values != [arms[name][k][i] for i in subset]:
                raise RuntimeError(f"batch decision drift: {name} {k}")
    for i in subset:
        single = (None, *(x[i : i + 1] for x in batch[1:4]), None)
        for name, score in dia43.run(model, single, True, revision).items():
            if any(v[0] != arms[name][k][i] for k, v in score.items()):
                raise RuntimeError(f"serial decision drift: {name} at {i}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--revision", action="store_true")
    args = parser.parse_args()
    root = args.root
    root.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    torch.manual_seed(43)
    bases = dia43.REPEAT if args.revision else dia43.BASES
    batches = {base: get_batch(root, base) for base in bases}
    if args.revision:
        root = root / "revision"
        for base, batch in batches.items():
            save(root / f"{base}.json", dia43.run(None, batch, False, True))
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
                fixed = dia43.FixedBatch(m).eval()
                arms = {
                    base: dia43.run(fixed, batch, True, args.revision)
                    for base, batch in batches.items()
                }
                for base, batch in batches.items():
                    verify_parity(fixed, batch, arms[base], args.revision)
                del fixed
            stage = Bridge.run_v4_stage1_checkpoint(
                live, batch_size=32, out_dir=path / "stage1"
            )
            print(
                stage["counts"],
                {
                    b: {a: sum(r["exact"]) for a, r in scores.items()}
                    for b, scores in arms.items()
                },
                flush=True,
            )
            if (
                stage["has_adapter_error"]
                or live.get_parameter_digest() != digest
                or any(
                    v["status"] == "FAIL" and v["test_id"].startswith("I")
                    for v in stage["verdicts"]
                )
            ):
                raise RuntimeError("integrity check failed")
            save(
                path / "scores.json",
                {
                    "cfg": cfg,
                    "weights": digest,
                    "arms": arms,
                    "inputs": {
                        base: hashlib.sha256(
                            (root / f"{base}.json").read_bytes()
                        ).hexdigest()
                        for base in batches
                    },
                },
            )
            reports.append(
                {
                    "model_id": name,
                    "device": "cuda:0",
                    "case_outcomes": {
                        f"{base}/{i}": hit
                        for base in batches
                        for i, hit in enumerate(
                            arms[base]["paired" if args.revision else "mix"]["exact"]
                        )
                    },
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
        raise RuntimeError("campaign adapter failure")


if __name__ == "__main__":
    main()
