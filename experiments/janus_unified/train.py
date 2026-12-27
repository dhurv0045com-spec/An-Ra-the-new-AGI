"""Single-thread CPU pilot. Raw run directories must live outside the repository."""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from anra_v5.palantiri import GauntletBridge as Bridge
from anra_v5.planthir.compiler import CampaignDesignSpec, compile_campaign_plan
from experiments.dia03.active_campaign import ROOT, git
from experiments.dia03.loom import digest
from experiments.echo.train import atomic
from experiments.meridian.lessons import fixture
from gauntlet.v4.bundle import load_handoff_bundle

from . import mind
from .lessons import batch
from .screen import MODES, evaluate, summarize

ARMS = ("meridian", "conditioned")


def objective(model, h, q, y):
    p, conf, _, fast = model(h, q)
    loss = F.binary_cross_entropy(p, y)
    if isinstance(model, mind.Unified):
        target = ((fast.detach() > 0.5) == y.bool()).float().mean(-1)
        loss = loss + 0.25 * F.binary_cross_entropy(fast, y) + F.mse_loss(conf, target)
    return loss


def qualify(model, live, path):
    data = batch(201, 0, 4)

    def grad(mode):
        model.train()
        model.zero_grad(set_to_none=True)
        n = 2 if mode == "micro" else 1
        for part in zip(*(v.chunk(n) for v in data), strict=True):
            (objective(model, *part) / n).backward()
        model.eval()
        return torch.cat([p.grad.flatten() for p in model.parameters()])

    def loss(w):
        return F.binary_cross_entropy_with_logits(w, w.new_tensor([0.0, 1.0, 0.0, 1.0]))

    model.eval()
    before = live.get_parameter_digest()
    with torch.no_grad():
        h, q, _ = data
        torch.testing.assert_close(
            model(h, q)[0],
            torch.cat(
                [model(a, b)[0] for a, b in zip(h.split(1), q.split(1), strict=True)]
            ),
            atol=1e-5,
            rtol=1e-4,
        )
        # Byte decode through the numeric probe.
        if not 0 <= live._predict_numeric_fn([bytes([0xB5])])[0] <= 1:
            raise ValueError("decode")
    report = Bridge.run_v4_stage0_preflight(
        live,
        dataset=fixture(),
        loss_fn=loss,
        train_step_fn=grad,
        out_dir=path,
        fail_fast=True,
    )
    passed = {v["test_id"] for v in report["verdicts"] if v["status"] == "PASS"}
    if (
        not report["preflight_passed"]
        or report["has_adapter_error"]
        or before != live.get_parameter_digest()
        or not {"H01", "A01", "A02", "D01", "D02", "D03", "D04", "L01", "L03"} <= passed
    ):
        raise RuntimeError(
            str([v for v in report["verdicts"] if v["status"] != "PASS"])[:2400]
        )
    return report["counts"]


def update(model, opt, seed, i):
    model.train()
    opt.zero_grad(set_to_none=True)
    loss = objective(model, *batch(seed, i, 32))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return float(loss.detach())


def fit(folder, arm, seed, steps, n, source):
    name = f"{arm}-{seed}"
    path = folder / name
    path.mkdir()
    torch.manual_seed(seed)
    model = mind.build(arm)
    live = mind.adapter(model, name)
    stage0 = qualify(model, live, path / "stage0")
    print(name, "stage0", stage0, flush=True)
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.003 if arm == "conditioned" else 0.0008
    )
    start = time.perf_counter()
    curve = []
    for i in range(steps):
        curve.append(update(model, opt, seed, i))
        if i == 0:
            atomic(
                path / "step1.pt",
                {
                    "weights": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "rng": torch.get_rng_state(),
                    "step": 1,
                    "seed": seed,
                },
            )
        if i == 1:
            state = torch.load(path / "step1.pt", weights_only=True)
            copy = mind.build(arm)
            copy.load_state_dict(state["weights"])
            other = torch.optim.AdamW(copy.parameters())
            other.load_state_dict(state["optimizer"])
            torch.set_rng_state(state["rng"])
            value = update(copy, other, state["seed"], state["step"])
            if (
                value != curve[-1]
                or mind.adapter(copy, name).get_parameter_digest()
                != live.get_parameter_digest()
            ):
                raise ValueError("checkpoint continuation mismatch")
            torch.testing.assert_close(
                opt.state_dict(), other.state_dict(), rtol=0, atol=0
            )
    elapsed = time.perf_counter() - start
    model.eval()
    before = live.get_parameter_digest()
    metrics = evaluate(model, seed, n, arm)
    stage = Bridge.run_v4_stage1_checkpoint(
        live, batch_size=32, out_dir=path / "stage1"
    )
    if (
        stage["has_adapter_error"]
        or before != live.get_parameter_digest()
        or any(
            v["status"] == "FAIL" and v["test_id"].startswith("I")
            for v in stage["verdicts"]
        )
    ):
        raise RuntimeError("integrity/adapter failure")
    atomic(
        path / "weights.pt", {"weights": model.state_dict(), "arm": arm, "name": name}
    )
    Bridge.export_v4_handoff_bundle(
        path / "handoff.zip",
        model_id=name,
        architecture_id=live.architecture_id,
        source_commit_sha=source,
        checkpoint_path=path / "weights.pt",
        io_contract=live.io_contract,
        loader_entrypoint="experiments.janus_unified.mind:restore",
        snapshot_files=[
            Path(mind.__file__),
            Path(mind.__file__).with_name("constraints.py"),
        ],
    )
    row = {
        "name": name,
        "arm": arm,
        "seed": seed,
        "weights": before,
        "steps": steps,
        "parameters": sum(p.numel() for p in model.parameters()),
        "seconds": elapsed,
        "first_loss": curve[0],
        "last_loss": curve[-1],
        "stage0": stage0,
        "stage1": stage["counts"],
        "metrics": metrics,
    }
    atomic(path / "hot.json", stage)
    atomic(path / "result.json", row)
    print(
        name,
        "completed",
        row["parameters"],
        row["seconds"],
        stage["counts"],
        flush=True,
    )
    return row


def plan(source, seeds, steps):
    return json.loads(
        json.dumps(
            compile_campaign_plan(
                CampaignDesignSpec(
                    campaign_id=f"BALAH-J2UB-{steps}",
                    source_commit=source,
                    question="Can active neural mapping transfer across new rule histories?",
                    rival="A causal backbone or simpler policy suffices.",
                    falsifier="Any missed registered comparison.",
                    focus=("core", "measurement", "transfer", "decisions", "training"),
                    arms=tuple(
                        {
                            "arm_id": a,
                            "architecture": a,
                            "optimizer": "AdamW",
                            "recipe": a,
                        }
                        for a in ARMS
                    ),
                    seeds=seeds,
                    blocks=(
                        {
                            "block_id": "learn",
                            "arms": ARMS,
                            "updates": steps,
                            "scale": "cpu",
                            "seeds": seeds,
                        },
                    ),
                    contrasts=(
                        {"control_arm": "meridian", "treatment_arm": "conditioned"},
                    ),
                    interventions=(*MODES, "exact"),
                    required_observables=("correct", "brier", "refined"),
                    decision_gates=(
                        {
                            "registration": digest(
                                (
                                    ROOT / "docs/BALAH/JANUS_UNIFIED_B_PLAN.md"
                                ).read_text()
                            )
                        },
                    ),
                    exposure={
                        "effective_batch": 32,
                        "precision": "fp32",
                        "purchases": 3,
                    },
                )
            )
        )
    )


def run(folder, smoke, replay):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if folder.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("external receipts only")
    seeds, steps, n = ((301,), 2, 4) if smoke else ((307, 311, 313), 256, 96)
    folder.mkdir(exist_ok=replay)

    def read(file):
        return json.loads(file.read_bytes())

    source = (
        read(folder / "plan.json")["spec"]["source_commit"]
        if replay
        else git("rev-parse", "HEAD")
    )
    scope = ("experiments", "anra_v5", "gauntlet", "docs/BALAH/JANUS_UNIFIED_B_PLAN.md")
    if git("status", "--porcelain", "--", *scope) or git(
        "diff", "--name-only", source, "HEAD", "--", *scope
    ):
        raise ValueError("uncommitted or changed source")
    spec = plan(source, seeds, steps)
    if not replay:
        atomic(folder / "plan.json", spec)
    if read(folder / "plan.json") != spec or len(spec["jobs"]) != len(seeds) * 2:
        raise ValueError("scope drift")
    results = {}
    records = []
    stages = []
    for seed in seeds:
        results[seed] = {}
        for arm in ARMS:
            path = folder / f"{arm}-{seed}"
            if not replay:
                fit(folder, arm, seed, steps, n, source)
            row = read(path / "result.json")
            cold = load_handoff_bundle(path / "handoff.zip", device="cpu")
            scores = evaluate(cold.module, seed, n, arm)
            if (
                scores != row["metrics"]
                or cold.get_parameter_digest() != row["weights"]
                or (row["seed"], row["arm"], row["steps"]) != (seed, arm, steps)
            ):
                raise ValueError("replay mismatch")
            for k, block in scores.items():
                results[seed].setdefault(k, {}).update(block)
            records.append({k: v for k, v in row.items() if k != "metrics"})
            stages.append(read(path / "hot.json"))
    report = summarize(results)
    stage = Bridge.run_v4_stage2_campaign(
        stages, out_dir=folder / ("cold" if replay else "hot")
    )
    if stage["has_adapter_error"]:
        raise ValueError("stage2 adapter error")
    report.update(
        records=records,
        stage2=stage["counts"],
        source=source,
        metrics_digest=digest(results),
        torch=str(torch.__version__),
    )
    if replay:
        if report != read(folder / "report.json"):
            raise ValueError("aggregate drift")
    else:
        atomic(folder / "report.json", report)
    print(report["decision"], report["metrics_digest"], report["stage2"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    run(args.folder, args.smoke, args.replay)
