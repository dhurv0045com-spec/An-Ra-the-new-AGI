"""Strict two-T4 admission and X7B one-update production profiling."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

import torch

from experiments.x7.custody import write_json
from experiments.x7b.campaign import gpu_inventory, qualify_gpu_lanes
from experiments.x7b.design import X7B_OBJECTIVES, registry
from experiments.x7b.data import training_batch
from experiments.x7b.models import build_x7b_model
from experiments.x7b.math import compute_x7b_objective_losses


def live_inventory() -> list[dict]:
    """Read UUID/name/free-memory from NVML-backed nvidia-smi, with CUDA fallback."""
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,name,memory.free", "--format=csv,noheader,nounits"],
            text=True,
        )
        rows = []
        for fields in csv.reader(raw.splitlines(), skipinitialspace=True):
            if len(fields) != 4:
                raise ValueError("Unexpected nvidia-smi device inventory")
            rows.append({"index": int(fields[0]), "uuid": fields[1], "name": fields[2],
                         "free_bytes": int(fields[3]) * 1024**2})
        return rows
    except (FileNotFoundError, subprocess.CalledProcessError):
        return gpu_inventory(torch)


def validate_live_devices(*, expected_source: str | None = None) -> dict:
    rows = live_inventory()
    qualification = qualify_gpu_lanes(
        devices=rows,
        required_devices=2,
        min_free_bytes=10 * 1024**3,
        expected_name_tokens=("T4",),
    )
    if qualification["status"] != "PASS":
        raise RuntimeError("GPU qualification failed: " + "; ".join(qualification["problems"]))
    if torch.cuda.device_count() < 2:
        raise RuntimeError("CUDA runtime cannot see both qualified T4 devices")
    return {
        **qualification,
        "torch_cuda_device_count": torch.cuda.device_count(),
        "torch_version": torch.__version__,
        "expected_source": expected_source,
        "status": "PASS",
    }


def profile_assignments():
    """Deduplicate identical operator/recipe paths while retaining horizon and seed in the campaign."""
    from .design import registry
    out={}
    for j in registry():
        if j.kind!="train":continue
        if j.stage=="S5Q":
            # A winning objective is qualified separately at both target sizes before starting its fits.
            continue
        key=(j.arch,j.scale,j.objective,j.recipe,j.arm if j.stage in ("S1","S6") else "")
        out.setdefault(key,j)
    return sorted(out.values(), key=lambda job: job.objective != "verify-calib-v2")


def qualify_configuration(j,device,output,*,tiny=False):
    """Two accumulated updates, output generation and checkpoint restore using the actual worker."""
    import tempfile
    from .worker import run_job,make_model
    from experiments.x7.custody import file_sha
    from experiments.x6.models import build_x6_model
    import zipfile,io
    output=Path(output)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        folder=Path(tmp)
        scale="tiny" if tiny else j.scale
        spec=dict(stage=j.stage,arm=j.arm,arch=j.arch,recipe=j.recipe,objective=j.objective,
                  scale=scale,seed=7,source="disposable-preflight",updates=2,dev_seed=82071,dev_parents_per_family=64,
                  effective_batch=16,microbatch=4 if j.recipe in ("belief","episodes","broad_belief_mixed") else 2,
                  lr=1e-4,parent="",parent_sha256="")
        par=None;donor=None
        if j.stage=="S6" or (j.stage=="S7" and j.dependencies):
            from .models import build_x7b_model
            par=folder/"parent.pt"
            torch.save({"model":build_x7b_model("D-GRAFT+-Parent",scale,seed=7).state_dict()},par)
            spec.update(parent="fixture",parent_sha256=file_sha(par))
        if j.stage=="S1":
            import hashlib
            buf=io.BytesIO()
            torch.save({"model_state_dict":build_x6_model(j.arch,scale,seed=7).state_dict()},buf)
            raw=buf.getvalue()
            donor=folder/"fixture.zip"
            with zipfile.ZipFile(donor,"w") as z:z.writestr("jobs/fixture/leaf_model.pt",raw)
            spec.update(parent="fixture",parent_sha256=hashlib.sha256(raw).hexdigest())
        started=time.monotonic()
        result=run_job(spec,"check",folder,[],device,time.time()+1800,par,donor,smoke=True)
        if result!="COMPLETE":raise ValueError("Preflight did not complete: "+j.id)
        receipt=json.loads((folder/"check"/"receipt.json").read_text())
        return dict(arch=j.arch,scale=scale,objective=j.objective,recipe=j.recipe,arm=j.arm,device=device,
                    actual_seconds=time.monotonic()-started,optimization_seconds=receipt["state"]["compute_seconds"],
                    peak_allocated=receipt["peak_allocated"],successful_updates=receipt["state"]["successful"])


def _lane(jobs,device,output,tiny=False):
    if not tiny:
        torch.cuda.set_device(device)
        torch.use_deterministic_algorithms(True,warn_only=True)
    rows = []
    for job in jobs:
        try:
            rows.append(qualify_configuration(job, device, output, tiny=tiny))
        except Exception as error:
            raise RuntimeError(f"Qualification failed on {device} for {job.id}: {error}") from error
    return rows


def profile(output,*,expected_source=None,allow_cpu_skip=False):
    import concurrent.futures,multiprocessing,shutil
    from experiments.x7.admission import verify_next_update
    from experiments.x7b.math import qualify_candidate_scoring
    from .models import build_x7b_model
    from experiments.x7.tasks import build_x7_paired_panel
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    if allow_cpu_skip and torch.cuda.device_count()<2:
        result={"status":"SKIPPED_NO_DUAL_CUDA","rows":[]};write_json(output/"X7B_GPU_PROFILE.json",result);return result
    src=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    if expected_source and src!=expected_source:raise ValueError("Preflight source mismatch")
    if shutil.disk_usage(output).free<4*1024**3:raise ValueError("Insufficient space for production qualification")
    a=validate_live_devices(expected_source=src);lanes=a["dispatch_lanes"]
    started=time.time()
    jobs=profile_assignments()
    with concurrent.futures.ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context("spawn")) as pool:
        f=[pool.submit(_lane,jobs[i::2],dev,output) for i,dev in enumerate(lanes)]
        rows=[r for fut in f for r in fut.result()]
    samples=[]
    for i,dev in enumerate(lanes):
        torch.cuda.set_device(dev)
        if not verify_next_update(torch.device(dev)):raise RuntimeError("Recovery parity failed")
        m=build_x7b_model("P-Ref+","S20" if i==0 else "S50",seed=7).to(dev).eval()
        parity=qualify_candidate_scoring(m,"Evidence "+"z"*570,["ANSWER:4","ANSWER:142"],fp16=True)
        if not parity["passed"]:raise RuntimeError("Candidate score parity failed")
        pairs=build_x7_paired_panel("dev",82071,1)
        prompts=[a["prompt"] for a,b in pairs]
        from experiments.x6.tasks import infer_x6_public_bound
        reference = None
        batch_times = {}
        fields = ("text", "valid_utf8", "terminated_by_eos", "bound_bytes", "generated_bytes")
        for size in (1, 8, 16):
            t = time.monotonic()
            outputs = []
            for j in range(0, len(prompts), size):
                chunk = prompts[j:j + size]
                outputs.extend(m.generate_bytes_batch(
                    chunk, max_new_bytes_list=[infer_x6_public_bound(p) for p in chunk],
                ))
            torch.cuda.synchronize(dev)
            batch_times[str(size)] = time.monotonic() - t
            observed = [tuple(row[field] for field in fields) for row in outputs]
            if reference is None:
                reference = observed
            for index, (expected, actual) in enumerate(zip(reference, observed, strict=True)):
                if actual != expected:
                    raise ValueError(f"X7B singleton parity failed on {dev}, {m.d_model=}, "
                                     f"{size=}, case {index}, {fields=}, {expected=}, {actual=}")
        samples.append(dict(device=dev, scoring=parity, evaluation_seconds=batch_times, public_views=len(prompts),
                            generation_policy="singleton-v1", parity="EXACT_DISCRETE_FIELDS"))
        del m
    result=dict(status="PASS",source=src,started_unix=started,admission=a,rows=rows,
                production_parity=samples,session_preflight_seconds=time.time()-started)
    write_json(output/"X7B_GPU_PROFILE.json",result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source")
    parser.add_argument("--allow-cpu-skip", action="store_true")
    args = parser.parse_args()
    try:
        result = profile(args.output, expected_source=args.source, allow_cpu_skip=args.allow_cpu_skip)
    except Exception as error:
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(args.output / "X7B_GPU_PROFILE.json", {
            "status": "FAILED", "error_type": type(error).__name__, "error": str(error),
        })
        raise
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
