"""One GPU per lane. No checkpoint is treated as a new independent trial."""

import json
import math
import os
import time
import traceback
from pathlib import Path

import torch
from torch.nn import functional as F

from anra_v5.palantiri import GauntletBridge as Bridge
from experiments.echo import judge, world
from experiments.echo.train import atomic
from gauntlet.v4.bundle import load_handoff_bundle

from . import extension, lessons, mind, united

DIA30_VERSION = "ab429c02d1af74673c557353304bbb062a9139d8d71cd1880bed7d23ea88686d"
LEGACY = "ca8a6435ab7c43d1eaad21d70d635ed6dc99b71df04af3379951e68bce5cc1f0"
SEEDS = (701, 727, 751)
BASE = "f254dd707d45d18c50b64d139f124408a526fcc8"


def schedule():
    jobs = []

    def add(seed, arm, w, d, steps, batch, course):
        jobs.append(
            {
                "seed": seed,
                "arm": arm,
                "width": w,
                "depth": d,
                "steps": steps,
                "batch": batch,
                "course": course,
                "name": f"{arm}-{w}-{seed}-{course}",
            }
        )

    for seed in SEEDS:
        for course in ("stationary", "changing"):
            add(seed, "janus2", 96, 1, 12288, 192, course)
        for arm in ("full", "positive"):
            add(seed, arm, 512, 6, 12288, 96, "mixed")
        for arm in ("full", "positive"):
            add(seed, arm, 192, 4, 12288, 96, "mixed")
    for seed in SEEDS:
        for course in ("blocked", "interleaved"):
            add(seed, "full", 512, 6, 12288, 96, course)
    for seed in SEEDS:
        for course in ("stationary", "changing"):
            add(seed, "janus2", 192, 1, 12288, 192, course)
    for seed in (829, 853, 877):
        for arm in ("full", "positive"):
            add(seed, arm, 512, 6, 24576, 96, "extended")
    return jobs


def campaign_jobs():
    old = schedule()
    new = united.tasks()
    return new[:2] + old[:4] + new[2:4] + old[4:8] + new[4:] + old[8:]


def task(cfg, i):
    if cfg["course"] == "blocked":
        return lessons.TRAIN[i // (cfg["steps"] // 8)]
    if cfg["course"] == "interleaved":
        return lessons.TRAIN[i % 8]
    return lessons.TRAIN[(i * 5 + i // 8) % 8]


def batch(cfg, i, device, b=None):
    b = b or cfg["batch"]
    if cfg["arm"] == "united":
        return united.data(cfg, i, device, b)
    seed = cfg["seed"] * 1000000 + i
    if cfg["arm"] == "janus2":
        return (
            world.stream(seed, b, 16, device, switching=cfg["course"] == "changing")[0],
        )
    kind = task(cfg, i)
    # Reorder identical training examples for blocked and interleaved courses.
    if cfg["course"] == "blocked":
        seed = (
            cfg["seed"] * 1000000
            + (i % (cfg["steps"] // 8)) * 8
            + lessons.TRAIN.index(kind)
        )
    x, y, m = lessons.lesson(seed, b, device, kind)
    return lessons.intervene(x, cfg["arm"]), y, m


def loss(model, data):
    if isinstance(model, united.United):
        return united.objective(model, *data)
    if len(data) == 1:
        return world.loss(model(data[0].flatten(1)), data[0])
    return lessons.objective(model, *data)


def qualify(model, cfg, path):
    device = next(model.parameters()).device
    live = mind.live_adapter(model, cfg["name"])
    data = batch(cfg, 0, device, 4)

    def grad(mode):
        model.zero_grad(set_to_none=True)
        n = 2 if mode == "micro" else 1
        for part in zip(*(v.chunk(n) for v in data), strict=True):
            (loss(model, part) / n).backward()
        return torch.cat(
            [p.grad.detach().reshape(-1) for p in model.parameters() if p.requires_grad]
        )

    def objective(w):
        return F.binary_cross_entropy_with_logits(w, w.new_tensor([0.0, 1.0, 0.0, 1.0]))

    model.eval()
    with torch.backends.cudnn.flags(enabled=False):
        if cfg["arm"] == "united":
            with torch.no_grad():
                a, b, _ = data
                torch.testing.assert_close(
                    model(a, b)[0],
                    torch.cat(
                        [
                            model(x, y)[0]
                            for x, y in zip(a.split(1), b.split(1), strict=True)
                        ]
                    ),
                    atol=1e-5,
                    rtol=1e-4,
                )
            sample = torch.arange(24, device=device).reshape(4, 6)
        else:
            sample = data[0].flatten(1) if len(data) == 1 else data[0]
        with torch.no_grad():
            torch.testing.assert_close(
                model(sample),
                torch.cat([model(v) for v in sample.split(1)]),
                rtol=1e-4,
                atol=1e-5,
            )
        report = Bridge.run_v4_stage0_preflight(
            live,
            dataset=world.data_fixture() if len(data) == 1 else lessons.fixture(),
            loss_fn=objective,
            train_step_fn=grad,
            out_dir=path,
            fail_fast=True,
        )
    model.zero_grad(set_to_none=True)
    passed = {v["test_id"] for v in report["verdicts"] if v["status"] == "PASS"}
    if (
        report["has_adapter_error"]
        or not report["passed"]
        or not {"H01", "A01", "A02", "D01", "D02", "D03", "D04", "L01", "L03"} <= passed
    ):
        raise RuntimeError(f"Stage 0 blocked {report['verdicts']}")
    return live


def assess(model, cfg):
    if cfg["arm"] == "united":
        results = united.assess(model, cfg)
        if cfg["course"] in extension.COURSES:
            results["robustness"] = extension.robustness(model, cfg["seed"])
        return results
    if cfg["arm"] == "janus2":
        return judge.measure(model, 500000000 + cfg["seed"] * 10, 1024, 32)
    seed = 2000000000 + cfg["seed"] * 10000
    metrics = lessons.grade(model, seed)
    metrics.update(lessons.bridge(model))
    metrics["active"] = lessons.active(model, seed + 9999)
    return metrics


def fit(root, cfg, deadline, version, device="cuda:0"):
    name = cfg["name"]
    path = root / name
    path.mkdir(exist_ok=True, parents=True)
    gpu = device.startswith("cuda")
    tag = {
        "cfg": cfg,
        "version": version,
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(device) if gpu else device,
    }
    final = path / "result.json"
    ck = path / "resume.pt"
    if final.exists():
        doc = json.loads(final.read_text())
        if (
            doc["tag"]
            not in (tag, dict(tag, version=LEGACY), dict(tag, version=DIA30_VERSION))
            or not (path / "handoff.zip").exists()
        ):
            raise ValueError("stale result")
        return True
    torch.manual_seed(cfg["seed"])
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    model = mind.make(cfg).to(device)
    n = sum(p.numel() for p in model.parameters())
    print(name, "actual parameters", n, flush=True)
    live = qualify(model, cfg, path / "stage0")
    if gpu and cfg["arm"] != "janus2":
        model.eval()
        early = Bridge.run_v4_stage1_checkpoint(
            live, batch_size=32, out_dir=path / "before_training"
        )
        if early["has_adapter_error"] or any(
            v["status"] == "FAIL" and v["test_id"].startswith("I")
            for v in early["verdicts"]
        ):
            raise RuntimeError(f"Pre-training integrity failure {early['counts']}")
    janus = cfg["arm"] == "janus2"
    lr = 0.003 if janus or not cfg["width"] else 0.0003
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    start = 0
    curve = []
    elapsed = 0.0
    if ck.exists():
        state = torch.load(ck, map_location="cpu", weights_only=True)
        if state["tag"] not in (
            tag,
            dict(tag, version=LEGACY),
            dict(tag, version=DIA30_VERSION),
        ):
            raise ValueError("checkpoint identity changed")
        if state["tag"]["version"] != version:
            atomic(
                path / "migration.json",
                {"original": state["tag"], "step": state["next"], "current": tag},
            )
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start = state["next"]
        curve = state["curve"]
        elapsed = state["elapsed"]
        torch.set_rng_state(state["rng"])
        if gpu:
            torch.cuda.set_rng_state(state["cuda"])
        del state
    model.train()
    then = time.monotonic()
    for i in range(start, cfg["steps"]):
        if not janus:
            opt.param_groups[0]["lr"] = (
                lr
                * min(1, (i + 1) / 256)
                * (0.55 + 0.45 * math.cos(math.pi * i / cfg["steps"]))
            )
        opt.zero_grad(set_to_none=True)
        objective_value = loss(model, batch(cfg, i, device))
        objective_value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        step = i + 1
        stop = time.monotonic() >= deadline
        if step % 512 == 0 or step == cfg["steps"] or stop:
            if gpu:
                torch.cuda.synchronize()
            seconds = elapsed + time.monotonic() - then
            curve.append(
                {
                    "step": step,
                    "seconds": seconds,
                    "loss": float(objective_value.detach()),
                }
            )
            atomic(
                ck,
                {
                    "tag": tag,
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "next": step,
                    "curve": curve,
                    "elapsed": seconds,
                    "rng": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state() if gpu else None,
                },
            )
            print(
                name,
                step,
                round(curve[-1]["loss"], 5),
                "ETA min",
                round(seconds / step * (cfg["steps"] - step) / 60, 1),
                flush=True,
            )
            if stop:
                return False
    model.eval()
    before = live.get_parameter_digest()
    metrics = assess(model, cfg)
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
        raise RuntimeError("integrity or adapter failure")
    blob = path / "weights.pt"
    atomic(blob, {"cfg": cfg, "name": name, "weights": model.state_dict()})
    bundle = path / "handoff.zip"
    Bridge.export_v4_handoff_bundle(
        bundle,
        model_id=name,
        architecture_id=live.architecture_id,
        source_commit_sha=BASE,
        checkpoint_path=blob,
        io_contract=live.io_contract,
        loader_entrypoint="experiments.meridian.mind:restore",
        snapshot_files=[Path(mind.__file__), Path(united.__file__)]
        if cfg["arm"] == "united"
        else [Path(mind.__file__)],
    )
    restored = load_handoff_bundle(bundle, device=device)
    if (
        restored.get_parameter_digest() != before
        or assess(restored.module, cfg) != metrics
    ):
        raise ValueError("reload or measurement mismatch")
    atomic(
        final,
        {
            "tag": tag,
            "parameters": n,
            "metrics": metrics,
            "stage1": stage,
            "curve": curve,
            "peak_bytes": torch.cuda.max_memory_allocated() if gpu else None,
            "weights": before,
            "cold_replay": True,
        },
    )
    blob.unlink()
    ck.unlink(missing_ok=True)
    return True


def worker(root, lane, deadline, version):
    old = campaign_jobs()
    extra = extension.jobs()
    ordered = old[:2] + extra[:2] + old[2:6] + extra[2:] + old[6:]
    # A fresh claims directory per launch keeps two workers from writing
    # the same checkpoint. Claims persist even if one process crashes.
    claims = os.environ.get("MERIDIAN_CLAIMS")
    for index, cfg in enumerate(ordered):
        if time.monotonic() + 90 >= deadline:
            break
        if claims:
            try:
                (Path(claims) / cfg["name"]).mkdir()
            except FileExistsError:
                continue
        elif (index // 2 + index) % 2 != lane:
            continue
        try:
            if not fit(root, cfg, deadline, version):
                break
            (root / (cfg["name"] + ".error.json")).unlink(missing_ok=True)
        except Exception:
            atomic(
                root / (cfg["name"] + ".error.json"), {"error": traceback.format_exc()}
            )
            raise


if __name__ == "__main__":
    import sys

    worker(Path(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), sys.argv[4])
