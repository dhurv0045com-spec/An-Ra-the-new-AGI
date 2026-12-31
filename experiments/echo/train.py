"""One independent, restartable fit. Seeds are indexed by successful update."""
from pathlib import Path
import json
import os
import subprocess
import time
import torch

from .model import Echo
from .world import stream, loss
from .judge import qualify, finish


def atomic(path, obj):
    tmp = path.with_suffix(".pending")
    if path.suffix == ".pt":
        torch.save(obj, tmp)
    else:
        tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8")
    os.replace(tmp, path)


def guard():
    query = ["nvidia-smi", "--query-gpu=temperature.gpu,memory.free",
             "--format=csv,noheader,nounits", "-i", "0"]
    temp, free = map(int, subprocess.check_output(query, text=True).strip().split(","))
    if temp >= 70 or free < 1500:
        raise RuntimeError(f"Local resource stop at {temp} C and {free} MiB free")
    return temp


def config(arm, seed, profile, curriculum="stationary", width=96):
    small = profile != "kaggle"
    return dict(arm=arm, seed=seed, profile=profile, curriculum=curriculum,
                width=48 if small else width, batch=32 if small else 192,
                objects=8 if small else 16, steps={"test": 4, "pilot": 512, "kaggle": 12288}[profile],
                interval={"test": 2, "pilot": 128, "kaggle": 512}[profile],
                test_batch={"test": 8, "pilot": 256, "kaggle": 1024}[profile])


def key(cfg):
    return f"{cfg['curriculum']}-{cfg['width']}-{cfg['seed']}-{cfg['arm']}"


def fit(root, cfg, source, device, until=float("inf"), interrupt=None):
    name = key(cfg)
    d = root/name
    d.mkdir(parents=True, exist_ok=True)
    final, save = d/"result.json", d/"resume.pt"
    gpu = device.startswith("cuda")
    local = cfg["profile"] == "pilot" and gpu
    env = dict(torch=str(torch.__version__), device=torch.cuda.get_device_name(device) if gpu else "cpu")
    tag = dict(source=source, config=cfg, env=env)
    if final.exists():
        obj = json.loads(final.read_text())
        if obj["tag"] != tag or not (d/"handoff.zip").is_file():
            raise ValueError("Incompatible result or missing handoff")
        return obj
    if local:
        guard()
    if gpu:
        torch.cuda.reset_peak_memory_stats(device)
    seed = cfg["seed"]
    torch.manual_seed(seed)
    model = Echo(cfg["arm"], cfg["width"]).to(device)
    live = qualify(model, name, d/"stage0")
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    begin, elapsed, curve, temperatures = 0, 0., [], []
    if save.exists():
        ck = torch.load(save, map_location="cpu", weights_only=True)
        if ck["tag"] != tag:
            raise ValueError("Cannot resume different code, config or hardware")
        model.load_state_dict(ck["weights"])
        opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["cpu_rng"])
        if gpu:
            torch.cuda.set_rng_state(ck["gpu_rng"], device)
        begin, elapsed = ck["next"], ck["elapsed"]
        curve, temperatures = ck["curve"], ck["temperatures"]
    model.train()
    start = time.monotonic()
    for i in range(begin, cfg["steps"]):
        if local and i % 64 == 0:
            temperatures.append(guard())
        public, _ = stream(1000000*seed+i, cfg["batch"], cfg["objects"], device,
                           switching=cfg["curriculum"] == "changing")
        opt.zero_grad(set_to_none=True)
        value = loss(model(public.flatten(1)), public)
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if local:
            torch.cuda.synchronize(device)
            time.sleep(.010)
        count = i+1
        stop = count == interrupt or time.monotonic() >= until
        if count % cfg["interval"] == 0 or count == cfg["steps"] or stop:
            if gpu:
                torch.cuda.synchronize(device)
            seconds = elapsed + time.monotonic()-start
            curve.append(dict(step=count, nll=float(value.detach()), seconds=seconds))
            atomic(save, dict(tag=tag, weights=model.state_dict(), optimizer=opt.state_dict(),
                              next=count, elapsed=seconds, curve=curve, temperatures=temperatures,
                              cpu_rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state(device) if gpu else None))
            print(name, count, round(float(value.detach()), 4), "projected fit seconds",
                  round(seconds*cfg["steps"]/count), flush=True)
            if stop:
                return None
    if local:
        temperatures.append(guard())
    report = finish(model, live, d, source, 500000000+seed*10, cfg["test_batch"], cfg["objects"]*2)
    report.update(tag=tag, curve=curve, temperatures=temperatures,
                  parameters=sum(p.numel() for p in model.parameters()),
                  exposure=cfg["batch"]*cfg["steps"]*cfg["objects"]*15,
                  peak_bytes=torch.cuda.max_memory_allocated(device) if gpu else None)
    atomic(final, report)
    return report
