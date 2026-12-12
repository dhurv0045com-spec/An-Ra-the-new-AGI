"""Isolated Palantiri lane. No training observations reach the evaluator."""
import argparse
import gc
import os
from pathlib import Path
import time
import traceback

import torch

from anra_v5.palantiri import write_json_safe
from anra_v5.planthir.archives import _stream_file_sha256
from experiments.x9.worker import _atomic_save_torch
from gauntlet.contracts import canonical_sha256
from tools.a13_inference_repair import _model_param_sha256

from .evaluation import collect, replay
from .plan import BY_ID
from .train import create, fit, identity, load, verified_slot


def record(job, root, source, device, *, tiny=False, deadline=float("inf"), profile=False):
    start = time.time()
    folder = root/"jobs"/job.id
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    spec = identity(job, source, tiny)
    result = fit(job, folder, source, device, tiny=tiny, deadline=deadline, profile=profile)
    if result is None:
        return
    model, history = result
    slot = verified_slot(folder, spec)
    digest = load(slot/"CHECKPOINT_TYPE_MANIFEST.json")["model_sha256"]
    before = _model_param_sha256(model)
    if profile:
        # Force a real reload including optimizer, AMP and RNG in each lane.
        del model, result
        model, restored = fit(job, folder, source, device, tiny=tiny, profile=True)
        if restored != history or _model_param_sha256(model) != before:
            raise RuntimeError("Canary checkpoint reload diverged")
    evaluation_start = time.time()
    evidence = collect(job, model, tiny)
    metrics = replay(job, evidence, tiny)
    if _model_param_sha256(model) != before:
        raise RuntimeError("Evaluation mutated the checkpoint")
    eval_seconds = time.time()-evaluation_start
    timings = sorted(r["seconds"] for r in history[1:])
    receipt = dict(spec=spec, checkpoint=digest, params_sha256=before, history=history,
                   eval_seconds=eval_seconds, metrics=metrics, evidence=evidence,
                   parameters=sum(p.numel() for p in model.parameters()),
                   peak_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                   optimizer="AdamW", optimizer_ownership_verified=True, elapsed=time.time()-start,
                   p90=timings[int(.9*len(timings))], device=str(device),
                   physical=os.environ.get("CUDA_VISIBLE_DEVICES"), profile=profile, reload_verified=profile)
    if job.nominee and not profile:
        receipt["nominee"] = _atomic_save_torch(root/"nominees"/f"{job.id}.pt",
                                                 {"spec": spec, "model": model.state_dict()})
    receipt["digest"] = canonical_sha256(receipt)
    write_json_safe(root/"receipts"/f"{job.id}.json", receipt)
    return receipt


def check_record(job, receipt, source, tiny=False):
    body = dict(receipt)
    digest = body.pop("digest")
    if (canonical_sha256(body) != digest or body["spec"] != identity(job, source, tiny)
            or body["profile"] or len(body["history"]) != body["spec"]["updates"]
            or [r["update"] for r in body["history"]] != list(range(1, len(body["history"])+1))):
        raise ValueError(f"Source, integrity or exposure mismatch for {job.id}")
    if replay(job, body["evidence"], tiny) != body["metrics"]:
        raise ValueError(f"Cold score mismatch for {job.id}")


def confirm(job, root, source, device, tiny=False):
    if not job.nominee:
        raise ValueError("Outside locked comparison")
    path = root/"nominees"/f"{job.id}.pt"
    receipt = load(root/"receipts"/f"{job.id}.json")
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
    write_json_safe(root/"confirmation"/f"{job.id}.json",
                    dict(weights=receipt["nominee"], evidence=evidence,
                         metrics=replay(job, evidence, tiny, "confirm")))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("profile", "train", "confirm"))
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
        try:
            if args.mode == "confirm":
                ready = load(args.root/"CONFIRM_READY.json")
                if set(ready) != set(BY_ID) or load(args.root/"receipts"/f"{jid}.json")["digest"] != ready[jid]:
                    raise RuntimeError("No matching confirmation authorization")
                confirm(job, args.root, args.source, device)
            else:
                record(job, args.root, args.source, device, deadline=args.deadline, profile=args.mode=="profile")
            print(args.mode, jid, "returned", flush=True)
        except Exception:
            traceback.print_exc()
            failed.append(jid)
            if args.mode != "train":
                raise
        finally:
            gc.collect()
            torch.cuda.empty_cache()
    if failed:
        raise RuntimeError(f"Failed jobs: {failed}")


if __name__ == "__main__":
    main()
