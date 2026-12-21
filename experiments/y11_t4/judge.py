"""Native GPU GAUNTLET v4 evaluation for the Y11 experiment."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from anra_v5 import palantiri as p
from experiments.avendi_y11 import data as d
from experiments.avendi_y11 import mirror

from .custody import read, sha, write


def dataset():
    rows = []
    for name, view, index in [
        ("base", "random", 0),
        ("relevant_edit", "random", 2),
        ("irrelevant_edit", "sham", 0),
        ("equivalent_render", "reverse", 0),
    ]:
        x, y = d.panel(3, view, 32, 1)
        solved = d.oracle(x)
        for i in range(len(x)):
            rows.append(
                {
                    "prompt": x[i, index, :99].tolist(),
                    "parent_id": f"dev{i}",
                    "view": name,
                    "gold": int(y[i, index]),
                    "oracle_expected": int(solved[i, index]),
                }
            )
    return {
        "train": [
            {"prompt": x[:99].tolist(), "parent_id": f"train{i}"}
            for i, x in enumerate(d.batch(7, 0, 32))
        ],
        "eval": rows,
    }


def losses(z, targets):
    ce = F.cross_entropy(z.transpose(1, 2), targets, reduction="none")
    return (ce.sum(1) + 7 * ce[:, 98::4].sum(1)) / 184


def objective(net, x):
    return losses(net(x[:, :128]), x[:, 1:]).mean()


bridge = p.GauntletBridge


def adapter(net, device, key, meta):
    return bridge.build_live_adapter(
        model_id=key,
        architecture_id="Y11_" + key.split("-")[0],
        io_contract="choice_scorer",
        module=net,
        device=str(device),
        score_choices_fn=net.choices,
        training_metadata=meta,
    )


def stage0(net, device, root: Path, key: str):
    root = Path(root)
    if not all(x.device == torch.device(device) for x in net.parameters()):
        raise ValueError("Stage 0 requires the live CUDA module")
    batch = torch.as_tensor(d.batch(7, 0, 4), device=device, dtype=torch.long)
    fp16 = (
        p.validate_fp16_autocast_forward_backward(net, lambda m: objective(m, batch))
        if batch.is_cuda
        else {"passed": True, "mode": "CPU_FIXTURE_ONLY"}
    )
    if not fp16.get("passed"):
        raise RuntimeError(f"FP16 probe failed: {fp16}")
    with torch.no_grad():
        logits = net(batch[:, :128]).detach()

    def grad(mode):
        total = torch.zeros(256, device=device)
        for values, labels in zip(
            logits.split(4 if mode == "full" else 2),
            batch[:, 1:].split(4 if mode == "full" else 2),
            strict=True,
        ):
            b = torch.zeros(256, device=device, requires_grad=True)
            total += torch.autograd.grad(losses(values + b, labels).sum() / 4, b)[0]
        return total

    def direction(w):
        return losses(logits.double() + F.pad(w, (0, 252)), batch[:, 1:]).mean()

    def weighted(ws):
        return (
            losses(logits, batch[:, 1:]) * torch.as_tensor(ws, device=device)
        ).mean()

    report = bridge.run_v4_stage0_preflight(
        adapter(net, device, key, {"phase": "initialization"}),
        dataset=dataset(),
        loss_fn=direction,
        weighted_loss_fn=weighted,
        train_step_fn=grad,
        fail_fast=True,
    )
    report["fp16"] = fp16
    write(root / (key + ".stage0.json"), report)
    if (
        not report["passed"]
        or report["has_adapter_error"]
        or report["counts"].get("PASS") != 10
    ):
        raise RuntimeError(f"Stage 0 failed: {report}")
    return report


def stage1(net, device, root: Path, key: str, receipt: dict):
    meta = {
        "attempted_updates": receipt["attempts"],
        "successful_updates": receipt["steps"],
        "effective_batch_size": receipt["batch"],
        "seed": receipt["seed"],
        "training_tokens": receipt["tokens"],
        "checkpoint_sha256": receipt["checkpoint"],
    }
    a = adapter(net, device, key, meta)
    report = bridge.run_v4_stage1_checkpoint(a, batch_size=64)
    report["training_metadata"] = meta
    write(Path(root) / (key + ".stage1.json"), report)
    if report["has_adapter_error"]:
        raise RuntimeError(report["adapter_errors"])
    return report


def stage2(root, output, jobs):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    reports = []
    for seed in sorted({j["seed"] for j in jobs.values()}):
        pair = []
        for arm in ("plain", "induction"):
            key = f"{arm}-{seed}"
            job, rec = jobs[key], read(root / (key + ".done.json"))
            path = root / (key + ".weights.npz")
            if sha(path) != rec["checkpoint"] or any(
                rec[k] != job[k] for k in ("seed", "strength", "steps")
            ):
                raise ValueError(f"Invalid receipt: {key}")
            report = read(root / (key + ".stage1.json"))
            with np.load(root / (key + ".pred.npz"), allow_pickle=False) as z:
                pred = z["3-random-native"]
            if pred.ndim != 2 or pred.shape[1] != 4:
                raise ValueError(f"Invalid predictions: {key}")
            y = d.panel(3, "random", len(pred))[1]
            report["case_outcomes"] = {
                str(i): bool(ok) for i, ok in enumerate((pred == y).all(1))
            }
            pair.append(report)
            bridge.export_v4_handoff_bundle(
                output / f"Y11_{key}_V4.zip",
                model_id=key,
                architecture_id="Y11_" + arm,
                source_commit_sha=rec["source"],
                checkpoint_path=path,
                io_contract="choice_scorer",
                loader_entrypoint="experiments.avendi_y11.mirror:loader",
                init_kwargs={"strength": job["strength"]},
                training_metadata=report["training_metadata"],
                snapshot_files=[mirror.__file__],
                as_zip=True,
            )
        result = bridge.run_v4_stage2_campaign(pair, out_dir=output / f"v4-{seed}")
        write(root / f"pair-{seed}.stage2.json", result)
        if result["has_adapter_error"]:
            raise RuntimeError(result["adapter_errors"])
        reports.extend(pair)
    from gauntlet.v4.scorecard import write_gpu_scorecard

    comparisons = [read(root / f"pair-{seed}.stage2.json") for seed in d.SEEDS]
    write_gpu_scorecard(
        reports + comparisons,
        root,
        leaderboard_path=output / "GAUNTLET_LEADERBOARD.jsonl",
    )
    result = {
        "per_seed": comparisons,
        "has_adapter_error": any(r["has_adapter_error"] for r in comparisons),
    }
    for report in reports + comparisons:
        print(
            report["model_id"],
            report["counts"],
            report.get("coverage_summary"),
            report.get("warnings"),
            flush=True,
        )
    write(root / "stage2.json", result)
    if result["has_adapter_error"]:
        raise RuntimeError(result["adapter_errors"])
