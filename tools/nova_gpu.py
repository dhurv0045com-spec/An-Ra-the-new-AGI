"""One isolated Nova training lane. The notebook never imports torch before device isolation."""

import gc
import hashlib
import json
import math
import time
from pathlib import Path

import torch

from anra_v5.palantiri import GauntletBridge as Bridge
from experiments.nova import model as core
from experiments.nova.model import Nova, batch, loss
from gauntlet.v4.bundle import load_handoff_bundle
from tools.train_nova import digest, live_adapter, qualify, save

ARMS = (
    "parent20",
    "continue20",
    "grown50",
    "scratch50",
    "compact",
    "moments20",
    "twin50",
)
SEEDS = (6401, 6413)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sync(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def atomic(path, obj):
    tmp = path.with_suffix(".writing")
    torch.save(obj, tmp)
    tmp.replace(path)


def restore(checkpoint_path, device, io_contract, **kwargs):
    obj = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    m = Nova(*obj["config"])
    m.load_state_dict(obj["model"])
    if digest(m) != obj["digest"]:
        raise ValueError("bad export")
    return live_adapter(m.to(device).eval(), obj["name"])


def frozen(path, device):
    obj = torch.load(path / "weights.pt", map_location="cpu", weights_only=True)
    m = Nova(*obj["config"])
    m.load_state_dict(obj["model"])
    if digest(m) != obj["digest"] or obj["digest"] != read(path / "fit.json")["digest"]:
        raise ValueError("stale weights")
    return m.to(device).eval()


def model_for(root, arm, device, smoke):
    width, depth = (12, 1) if smoke else core.PRESETS["20m"]
    if arm in ("scratch50", "pilot"):
        return Nova(*((16, 2) if smoke else core.PRESETS["50m"])).to(device)
    if arm == "compact":
        return Nova(*((8, 1) if smoke else core.PRESETS["small"])).to(device)
    if arm == "parent20":
        return Nova(width, depth).to(device)
    parent = frozen(root / "parent20", device)
    layers = (1 if smoke else 15) if arm in ("grown50", "twin50") else 0
    m = parent.extend(layers, arm in ("moments20", "grown50"))
    with torch.no_grad():
        x, y, *_ = batch(440, 2, 4, device)
        torch.testing.assert_close(parent(x, y), m(x, y), rtol=0, atol=0)
    return m


def optimizer(m):
    return torch.optim.AdamW(
        m.parameters(), lr=0.0002, weight_decay=0.01, foreach=False
    )


def signature(m, opt):
    h = hashlib.sha256()
    for t in [
        *m.state_dict().values(),
        *(
            v
            for state in opt.state.values()
            for v in state.values()
            if torch.is_tensor(v)
        ),
    ]:
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def snapshot(path, m, opt, tag, step, curve, elapsed):
    atomic(
        path,
        {
            "model": m.state_dict(),
            "optimizer": opt.state_dict(),
            "step": step,
            "curve": curve,
            "elapsed": elapsed,
            "cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state()
            if tag["device"].startswith("cuda")
            else None,
            "tag": tag,
            "signature": signature(m, opt),
        },
    )


def resume(path, m, opt, tag):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["tag"] != tag:
        raise ValueError(
            "incompatible source, device, environment, parent or training budget"
        )
    m.load_state_dict(data["model"])
    opt.load_state_dict(data["optimizer"])
    torch.set_rng_state(data["cpu"])
    if data["cuda"] is not None:
        torch.cuda.set_rng_state(data["cuda"])
    if signature(m, opt) != data["signature"]:
        raise ValueError("optimizer state corrupt")
    return data["step"], data["curve"], data["elapsed"]


def update(m, opt, seed, index, batch_size, device, n):
    i = index % n
    base = 0.0012 if m.width <= 64 else 0.00016
    warm = min(256, max(1, n // 10))
    opt.param_groups[0]["lr"] = (
        base
        * min(1, (i + 1) / warm)
        * (0.25 + 0.75 * 0.5 * (1 + math.cos(math.pi * i / n)))
    )
    opt.zero_grad(set_to_none=True)
    data = batch(seed, index, batch_size, device, enriched=True)
    value = loss(m, data)
    value.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return value.detach()


def pilot(out, device, commit, smoke):
    torch.manual_seed(6400)
    m = model_for(out, "pilot", device, smoke)
    _, gate = qualify(m, "pilot", out, commit)
    opt = optimizer(m)
    times = []
    for i in range(4 if smoke else 36):
        sync(device)
        t = time.monotonic()
        update(m, opt, 6400, i, 4 if smoke else 64, device, 512)
        sync(device)
        times.append(time.monotonic() - t)
    sample = sorted(times[1 if smoke else 6 :])
    return {
        "seconds_per_step": sample[int(0.75 * len(sample))],
        "samples": times,
        "gate": gate,
    }


def train(root, arm, seed, plan, device, deadline):
    path = root / arm
    path.mkdir(exist_ok=True, parents=True)
    smoke = plan["smoke"]
    n = plan["steps"]
    name = f"nova-{seed}-{arm}"
    torch.manual_seed(seed)
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    m = model_for(root, arm, device, smoke)
    cfg = (m.width, len(m.blocks), m.interaction is not None, len(m.twins))
    count = sum(p.numel() for p in m.parameters())
    start = 0 if arm in ("compact", "scratch50", "parent20") else n
    end = n if arm == "parent20" else 2 * n
    batch_size = plan["batch"]
    tag = {
        "plan": plan["id"],
        "seed": seed,
        "name": name,
        "config": cfg,
        "begin": start,
        "end": end,
        "device": device,
        "gpu": torch.cuda.get_device_name() if device.startswith("cuda") else None,
        "torch": str(torch.__version__),
        "initial": digest(m),
    }
    live, gate = qualify(m, name, path, plan["commit"])
    print(name, "stage0", gate, "params", count, flush=True)
    m.train()
    opt = optimizer(m)
    ck = path / "resume.pt"
    if ck.exists():
        step, curve, elapsed = resume(ck, m, opt, tag)
        if not (path / "parity.json").exists() or not start <= step <= end:
            raise ValueError("resume cursor")
    else:
        test = path / "restart.pt"
        update(m, opt, seed, start, batch_size, device, n)
        snapshot(test, m, opt, tag, start + 1, [], 0.0)
        a = update(m, opt, seed, start + 1, batch_size, device, n)
        expected = signature(m, opt)
        resume(test, m, opt, tag)
        b = update(m, opt, seed, start + 1, batch_size, device, n)
        if not torch.equal(a, b) or expected != signature(m, opt):
            raise RuntimeError("exact restart failed")
        save(path / "parity.json", {"matched": expected, "step": start + 2})
        test.unlink()
        step, curve, elapsed = start + 2, [], 0.0
        if step == n and end > n:
            opt = optimizer(m)
        snapshot(ck, m, opt, tag, step, curve, elapsed)
    then = last = time.monotonic()
    while step < end:
        if time.time() >= deadline:
            snapshot(ck, m, opt, tag, step, curve, elapsed + time.monotonic() - then)
            return False
        l = update(m, opt, seed, step, batch_size, device, n)
        step += 1
        if step == n and end > n:
            opt = optimizer(m)
        if step % max(2, min(256, n // 8)) == 0 or step == end:
            sync(device)
            seconds = elapsed + time.monotonic() - then
            curve.append([step, float(l), round(seconds, 3)])
            print(
                name,
                step,
                "/",
                end,
                "loss",
                round(float(l), 5),
                "elapsed",
                round(seconds),
                flush=True,
            )
        if time.monotonic() - last >= 480 or step == end or step == n:
            snapshot(ck, m, opt, tag, step, curve, elapsed + time.monotonic() - then)
            last = time.monotonic()
    m.eval()
    del opt
    m.zero_grad(set_to_none=True)
    before = digest(m)
    stage = Bridge.run_v4_stage1_checkpoint(
        live, batch_size=32, out_dir=path / "stage1"
    )
    if stage["has_adapter_error"] or stage["counts"]["FAIL"] or digest(m) != before:
        raise RuntimeError(str(stage["verdicts"]))
    atomic(
        path / "weights.pt",
        {"config": cfg, "name": name, "model": m.state_dict(), "digest": before},
    )
    handoff = path / "working.zip"
    Bridge.export_v4_handoff_bundle(
        handoff,
        model_id=name,
        architecture_id="janus_nova",
        source_commit_sha=plan["commit"],
        checkpoint_path=path / "weights.pt",
        io_contract=live.io_contract,
        loader_entrypoint="tools.nova_gpu:restore",
        snapshot_files=[Path(core.__file__), Path(__file__)],
    )
    cold = load_handoff_bundle(handoff, device=device).module.eval()
    if digest(cold) != before:
        raise ValueError("cold digest")
    with torch.no_grad():
        x, y, *_ = batch(6521, 1, 4, device)
        torch.testing.assert_close(cold(x, y), m(x, y), atol=0, rtol=0)
    result = {
        "tag": tag,
        "params": count,
        "updates": end - start,
        "total_updates": end,
        "batch": batch_size,
        "stage0": gate,
        "stage1": stage["counts"],
        "curve": curve,
        "seconds": elapsed + time.monotonic() - then,
        "cold": True,
        "digest": before,
        "peak_bytes": torch.cuda.max_memory_allocated()
        if device.startswith("cuda")
        else None,
    }
    handoff.replace(path / "handoff.zip")
    save(path / "fit.json", result)
    ck.unlink(missing_ok=True)
    del live, m, cold
    gc.collect()
    return True
