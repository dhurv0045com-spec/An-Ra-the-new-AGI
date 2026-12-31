"""Frozen 20M Janus United evaluation. No archive code or optimizer is loaded."""

import argparse
import io
import json
import subprocess
import zipfile
from pathlib import Path

import torch

from anra_v5.palantiri import GauntletBridge as Bridge
from experiments.meridian import extension, mind, train
from gauntlet.ivil import IvilSubject


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    t = path.with_suffix(".tmp")
    t.write_text(json.dumps(obj, allow_nan=False, sort_keys=True, indent=1))
    t.replace(path)


def load(z, cfg, device):
    name = cfg["name"]
    r = json.loads(z.read(name + "/result.json"))
    with zipfile.ZipFile(io.BytesIO(z.read(name + "/handoff.zip"))) as bundle:
        obj = torch.load(
            io.BytesIO(bundle.read("checkpoint.pt")),
            map_location="cpu",
            weights_only=True,
        )
    if obj["cfg"] != cfg or obj["name"] != name:
        raise ValueError("wrong configuration")
    m = mind.make(cfg)
    m.load_state_dict(obj["weights"], strict=True)
    m = m.to(device).eval()
    live = mind.live_adapter(m, name)
    if (
        sum(p.numel() for p in m.parameters()) != 20061979
        or live.get_parameter_digest() != r["weights"]
    ):
        raise ValueError("parameter mismatch")
    return m, r["weights"]


def qualify(m, cfg, path, commit):
    device = next(m.parameters()).device

    @torch.no_grad()
    def probe():
        x = torch.arange(96, device=device).reshape(8, 12)
        y = x.clone()
        y[:, 7:] ^= 255
        delta = (m(x) - m(y)).abs()
        return {
            "max_future_leak": delta[:, :7].max().item(),
            "future_sensitivity": delta[:, 7:].mean().item(),
        }

    subj = IvilSubject(
        subject_id=cfg["name"],
        display_name="Janus United",
        model_family="janus_united",
        backend_kind="pytorch",
        source_branch="BALAH",
        source_commit=commit,
        device=str(device),
        actual_param_count=20061979,
        causal_mask_fn=probe,
    )
    gate = Bridge.run_ivil_stage0_kill_gate(subj)
    save(path / "causal.json", gate)
    if not gate["passed"] or gate["causal_mask_status"] != "PASS":
        raise RuntimeError(gate)
    # The scalar added to every source logit cancels under row softmax.
    # Retain its serialized value for bit parity, exclude it from optimization.
    with torch.no_grad():
        x = torch.arange(96, device=device).reshape(8, 12)
        before = m(x)
        m.edge[-1].bias.requires_grad_(False)
        torch.testing.assert_close(m(x), before, rtol=0, atol=0)
    live = train.qualify(m, cfg, path / "stage0_fixed")
    return live


def finish(root, block):
    paired = []
    for cfg in extension.jobs():
        if cfg["width"] != 512:
            continue
        name = cfg["name"]
        row = json.loads((root / name / f"block{block}.json").read_text())
        data = row["rows"]["studies"]
        if block in (6, 7):
            outcomes = {
                f"{b}/{i}/{j}": hit
                for b in ("studies", "repeat")
                for i, case in row["rows"][b].items()
                for j, hit in enumerate(case["evidence"]["janus"]["exact"])
            }
        else:
            s = data["32"]["scores"]["fixed"]
            outcomes = {str(j): bool(v) for j, v in enumerate(s["per_history"])}
        paired.append(
            {
                "model_id": name,
                "device": "cuda:0",
                "case_outcomes": outcomes,
                "training_metadata": {
                    "seed": cfg["seed"],
                    "n_seeds": 1,
                    "effective_batch_size": 64,
                    "attempted_updates": 4096,
                    "successful_updates": 4096,
                },
            }
        )
    path = root / f"stage2_{block}"
    path.mkdir(exist_ok=True)
    r = Bridge.run_v4_stage2_campaign(paired, out_dir=path)
    save(path / "stage2.json", r)
    print("Stage 2", r["counts"], flush=True)
    if r["has_adapter_error"]:
        raise RuntimeError("Stage 2 adapter failure")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--qualify-only", action="store_true")
    parser.add_argument(
        "--block",
        type=int,
        choices=[0, 1, 2, 4, 5, 6, 7],
        default=0,
        help="0-2 full screen, 4-5 permutation follow-up, 6-7 program selection",
    )
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(1)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.archive) as z:
        for cfg in extension.jobs():
            if cfg["width"] != 512:
                continue
            name = cfg["name"]
            path = root / name
            print("loading", name, flush=True)
            m, digest = load(z, cfg, "cuda:0")
            checks = path / (
                "qualification" if args.qualify_only else f"checks{args.block}"
            )
            live = qualify(m, cfg, checks, commit)
            if not args.qualify_only:
                from experiments.united42 import screen, words

                with torch.no_grad():
                    if args.block in (6, 7):
                        from experiments.united42_programs import programs

                        rows = {
                            "studies": programs(m, 936000000, args.block == 7),
                            "repeat": programs(m, 937000000, args.block == 7),
                        }
                    elif args.block in (4, 5):
                        rows = {"studies": words(m, 930000000 + args.block * 1000000)}
                    else:
                        rows = screen(m, args.block)
                    if args.block == 2:
                        rows["repeat"] = words(m, 933000000)
                        previous = path / "block1.json"
                        if previous.exists():
                            prior = json.loads(previous.read_text())["rows"]["studies"]
                            for i, data in words(m, 931000000).items():
                                for arm, score in prior[str(i)]["scores"].items():
                                    if data["scores"][arm] != score:
                                        raise RuntimeError(
                                            f"cold replay mismatch {i} {arm}"
                                        )
                            rows["replayed_block1_words"] = True
            stage = Bridge.run_v4_stage1_checkpoint(
                live, batch_size=32, out_dir=checks / "stage1"
            )
            print(name, stage["counts"], flush=True)
            if (
                stage["has_adapter_error"]
                or live.get_parameter_digest() != digest
                or any(
                    v["status"] == "FAIL" and v["test_id"].startswith("I")
                    for v in stage["verdicts"]
                )
            ):
                raise RuntimeError("stage1 or mutation")
            if not args.qualify_only:
                save(
                    path / f"block{args.block}.json",
                    {"cfg": cfg, "digest": digest, "rows": rows},
                )
            del live, m
    if not args.qualify_only:
        finish(root, args.block)


if __name__ == "__main__":
    main()
