"""Isolated Palantiri lane. No training observations reach the evaluator."""

import argparse
import gc
import os
import time
import traceback
from pathlib import Path

import torch

from anra_v5.palantiri import write_json_safe
from anra_v5.planthir.archives import _stream_file_sha256
from experiments.x9.worker import _atomic_save_torch
from gauntlet.contracts import canonical_sha256
from tools.a13_inference_repair import _model_param_sha256

from .evaluation import collect, grade, replay, retention
from .plan import BY_ID, CURVE, REQUIRED
from .train import create, fit, identity, load, verified_slot


def weight_path(root, job):
    return root / ("nominees" if job.nominee else "weights") / f"{job.id}.pt"


def compact(root, job, receipt, source, tiny=False):
    """Retire optimizer slots only after a durable, replayable result and final model."""
    check_record(job, receipt, source, tiny)
    if _stream_file_sha256(weight_path(root, job)) != receipt["weights"] or (
        job.nominee and receipt["weights"] != receipt["nominee"]
    ):
        raise ValueError(f"Final weights mismatch for {job.id}")
    folder = root / "jobs" / job.id
    for slot in ("slot0", "slot1"):
        for name in ("CHECKPOINT_TYPE_MANIFEST.json", "state.pt"):
            (folder / slot / name).unlink(missing_ok=True)


def record(job, root, source, device, *, tiny=False, deadline=float("inf"), profile=False):
    start = time.time()
    folder = root / "jobs" / job.id
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    spec = identity(job, source, tiny)
    if profile:
        spec.update(updates=8, canary=True)
        # Replay the last update from generation 0 on the actual accelerator.
        if fit(job, folder, source, device, tiny=tiny, profile=True, stop_after=7) is not None:
            raise RuntimeError("Canary did not pause")
    result = fit(job, folder, source, device, tiny=tiny, deadline=deadline, profile=profile)
    if result is None:
        return
    model, history = result
    slot = verified_slot(folder, spec)
    digest = load(slot / "CHECKPOINT_TYPE_MANIFEST.json")["model_sha256"]
    before = _model_param_sha256(model)
    if profile:
        # Only the disposable probe's generation 1 is retired. Require fallback
        # to update seven, recompute update eight, then compare weights and loss.
        if slot.name != "slot1" or len(history) != 8:
            raise RuntimeError("Canary checkpoint generations missing")
        (slot / "CHECKPOINT_TYPE_MANIFEST.json").unlink()
        del model, result
        model, restored = fit(job, folder, source, device, tiny=tiny, profile=True)
        if (
            restored[:-1] != history[:-1]
            or any(restored[-1][k] != v for k, v in history[-1].items() if k != "seconds")
            or _model_param_sha256(model) != before
        ):
            raise RuntimeError("Canary checkpoint reload diverged")
    evaluation_start = time.time()
    evidence = collect(job, model, tiny)
    metrics = replay(job, evidence, tiny)
    if _model_param_sha256(model) != before:
        raise RuntimeError("Evaluation mutated the checkpoint")
    eval_seconds = time.time() - evaluation_start
    timings = sorted(r["seconds"] for r in history[1:])
    receipt = {
        "spec": spec,
        "checkpoint": digest,
        "params_sha256": before,
        "history": history,
        "eval_seconds": eval_seconds,
        "metrics": metrics,
        "evidence": evidence,
        "parameters": sum(p.numel() for p in model.parameters()),
        "peak_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        "optimizer": "AdamW",
        "optimizer_ownership_verified": True,
        "elapsed": time.time() - start,
        "p90": timings[int(0.9 * len(timings))],
        "device": str(device),
        "physical": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "profile": profile,
        "reload_verified": profile,
    }
    if not profile:
        digest = _atomic_save_torch(weight_path(root, job), {"spec": spec, "model": model.state_dict()})
        if job.nominee:
            receipt["nominee"] = digest
        receipt["weights"] = digest
    receipt["digest"] = canonical_sha256(receipt)
    write_json_safe(root / "receipts" / f"{job.id}.json", receipt)
    if not profile:
        saved = load(root / "receipts" / f"{job.id}.json")
        compact(root, job, saved, source, tiny)
        if os.environ.get("V91_PROGRESS_DIR"):
            write_json_safe(Path(os.environ["V91_PROGRESS_DIR"]) / f"{job.id}.json", saved)
    return receipt


def check_record(job, receipt, source, tiny=False):
    body = dict(receipt)
    digest = body.pop("digest")
    if (
        canonical_sha256(body) != digest
        or body["spec"] != identity(job, source, tiny)
        or body["profile"]
        or len(body["history"]) != body["spec"]["updates"]
        or [r["update"] for r in body["history"]] != list(range(1, len(body["history"]) + 1))
    ):
        raise ValueError(f"Source, integrity or exposure mismatch for {job.id}")
    points = [r for r in body["history"] if "validation" in r]
    if [r["update"] for r in points] != ([1, 2] if tiny else [u for u in CURVE if u <= job.updates]):
        raise ValueError("Incomplete validation curve")
    for point in points:
        grade(point["validation"]["logits"], "validation", tiny)
        retention(point["validation"]["composition"], tiny)
    if any(
        points[-1]["validation"][k] != body["evidence"][k] for k in ("logits", "composition", "slopes")
    ):
        raise ValueError("Final validation changed")
    if replay(job, body["evidence"], tiny) != body["metrics"]:
        raise ValueError(f"Cold score mismatch for {job.id}")


def confirm(job, root, source, device, tiny=False):
    if not job.nominee:
        raise ValueError("Outside locked comparison")
    path = root / "nominees" / f"{job.id}.pt"
    receipt = load(root / "receipts" / f"{job.id}.json")
    if _stream_file_sha256(path) != receipt["nominee"]:
        raise ValueError("Wrong confirmation weights")
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if obj["spec"] != identity(job, source, tiny):
        raise ValueError("Wrong confirmation subject")
    model = create(job, obj["spec"]["scale"], device).eval()
    model.load_state_dict(obj["model"])
    evidence = collect(job, model, tiny, "confirm")
    if _model_param_sha256(model) != receipt["params_sha256"]:
        raise ValueError("Confirmation changed model")
    write_json_safe(
        root / "confirmation" / f"{job.id}.json",
        {
            "weights": receipt["nominee"],
            "evidence": evidence,
            "metrics": replay(job, evidence, tiny, "confirm"),
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("profile", "chain", "confirm"))
    parser.add_argument("root", type=Path)
    parser.add_argument("source")
    parser.add_argument("deadline", type=float)
    parser.add_argument("jobs", nargs="+")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Worker requires one isolated T4")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda:0")
    failed = []
    for jid in args.jobs:
        if time.time() >= args.deadline:
            break
        job = BY_ID[jid]
        if args.mode == "chain":
            import shutil

            used = 0
            for path in args.root.rglob("*.pt"):
                try:
                    used += path.stat().st_size
                except FileNotFoundError:
                    # The other lane compacted its verified slot after enumeration.
                    continue
            if shutil.disk_usage(args.root).free < used + (2 << 30):
                print("Disk reserve reached. Exporting partial results.", flush=True)
                break
        try:
            if args.mode == "confirm":
                ready = load(args.root / "CONFIRM_READY.json")
                if (
                    set(ready) != REQUIRED
                    or load(args.root / "receipts" / f"{jid}.json")["digest"] != ready[jid]
                ):
                    raise RuntimeError("No matching confirmation authorization")
                confirm(job, args.root, args.source, device)
            else:
                record(
                    job,
                    args.root,
                    args.source,
                    device,
                    deadline=args.deadline,
                    profile=args.mode == "profile",
                )
            print(args.mode, jid, "returned", flush=True)
        except Exception:
            traceback.print_exc()
            failed.append(jid)
            if args.mode != "chain" or len(failed) >= 2:
                raise
        finally:
            gc.collect()
            torch.cuda.empty_cache()
    if failed:
        raise RuntimeError(f"Failed jobs: {failed}")


if __name__ == "__main__":
    main()
