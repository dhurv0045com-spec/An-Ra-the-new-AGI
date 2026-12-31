"""Prime training-independent study and held-out evaluation."""

import argparse
import json
import subprocess
import time
import zipfile
from pathlib import Path

import torch

from experiments import prime_study as ps
from experiments.janus_unified.lessons import episode, teach
from experiments.meridian import extension
from gauntlet.v4.bundle import load_handoff_bundle
from tools.run_united42 import Bridge, load, qualify, save
from tools.train_prime import health, safety

SEEDS = (95501, 95502)


def controls(root):
    for b in SEEDS:
        path = root / f"blind-{b}.json"
        data = ps.materialize(json.loads(path.read_text()))
        trials = {}
        for rule in ("fresh", "random", "target", "selective"):
            for echo in (0, 0.9):
                trials[f"{rule}-{echo}"] = ps.collect(
                    data, b, mode="cold", rule=rule, echo=echo
                )
        for mode in ("cold", "decay", "cumulative"):
            trials[mode] = ps.collect(data, b, mode)
            trials[mode + "-stable"] = ps.collect(data, b, mode, switch=False)
            assert trials[mode] == ps.collect(data, b, mode, restart=False)
        trials["original"] = ps.collect(data, b, width=128)
        trials["small"] = ps.collect(data, b, width=8)
        save(root / f"controls-{b}.json", trials)
        print("committed", b, flush=True)


def inputs(root, b):
    data = ps.materialize(json.loads((root / f"blind-{b}.json").read_text()))
    t = json.loads((root / f"controls-{b}.json").read_text())
    variants = {
        k: ps.inputs(data, t[k], 128 if k == "original" else 160)
        for k in ("decay", "cold", "original", "decay-stable")
    }
    return data, variants


def assess(m, cohorts, frozen):
    results = {}
    for b, (data, variants) in cohorts.items():
        x = variants["decay"]
        ids = ps.decide(m, x)
        for i in (0, 121, 239, 287):
            if ps.decide(m, tuple(z[i : i + 1] for z in x)).item() != ids[i].item():
                raise RuntimeError("serial parity")
        arms = {"full": ps.score(data, ids)}
        if not frozen:
            for k in ("committee", "syntax", "no_prior", "no_syntax"):
                arms[k] = ps.score(data, ps.decide(m, x, k))
            for k in ("cold", "original", "decay-stable"):
                arms[k] = ps.score(data, ps.decide(m, variants[k]))
        results[b] = arms
    return results


@torch.no_grad()
def retention(m):
    dev = next(m.parameters()).device
    result = {}
    for j, panel in enumerate(("stay", "rare", "alternating", "third")):
        h, x, y, q, t = episode(981900000 + j, 128, panel)
        for k in range(3):
            teach(h, k, x[:, k], y[:, k])
        output = m(h.to(dev), q.to(dev))[0].cpu()
        result[panel] = ((output > 0.5) == t.bool()).all(-1).sum(1).tolist()
    return result


def evaluate(root, archive):
    torch.manual_seed(55)
    torch.cuda.set_per_process_memory_fraction(0.48)
    cohorts = {b: inputs(root, b) for b in SEEDS}
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    reports = []
    log = {"max_c": 0, "min_free": 99999}
    with zipfile.ZipFile(archive) as z:
        for cfg in extension.jobs():
            if cfg["course"] != "corrupt" or cfg["width"] != 512:
                continue
            name = f"prime-{cfg['seed']}"
            path = root / name
            fitted = json.loads((path / "fit.json").read_text())
            for frozen in (True, False):
                dest = path / ("frozen" if frozen else "test")
                if not safety(time.monotonic() + 120, log):
                    raise RuntimeError("local safety stop")
                if frozen:
                    m, digest = load(z, cfg, "cuda:0")
                else:
                    m = load_handoff_bundle(
                        path / "handoff.zip", device="cuda:0"
                    ).module.eval()
                    digest = fitted["weights"]
                live = qualify(m, cfg, dest, commit)
                if live.get_parameter_digest() != digest:
                    raise RuntimeError("weight mismatch")
                with torch.no_grad():
                    scores = assess(m, cohorts, frozen)
                    native = retention(m)
                stage = Bridge.run_v4_stage1_checkpoint(
                    live, batch_size=32, out_dir=dest / "stage1"
                )
                health(stage)
                if live.get_parameter_digest() != digest:
                    raise RuntimeError("ablation mutation")
                save(
                    dest / "results.json",
                    {
                        "digest": digest,
                        "scores": scores,
                        "retention": native,
                        "resources": log,
                    },
                )
                if not frozen:
                    cases = {
                        f"{b}/{i}": v
                        for b in SEEDS
                        for i, v in enumerate(scores[b]["full"]["exact"][:240])
                    }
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
                print(name, dest.name, stage["counts"], flush=True)
                del m, live
    out = root / "stage2"
    out.mkdir(exist_ok=True)
    r = Bridge.run_v4_stage2_campaign(reports, out_dir=out)
    save(out / "report.json", r)
    if r["has_adapter_error"]:
        raise RuntimeError("Stage 2 adapter error")
    print(r["counts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.archive:
        evaluate(args.root, args.archive)
    else:
        controls(args.root)
