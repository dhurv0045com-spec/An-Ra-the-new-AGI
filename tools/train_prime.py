"""DIA-51. One bounded worker, full-size paired fine-tunes, exact checkpoint restart."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import hashlib
import json
import math
import subprocess
import time
import zipfile
from pathlib import Path

import torch

from experiments import prime
from experiments.echo.train import atomic
from experiments.meridian import extension, mind, united
from gauntlet.v4.bundle import load_handoff_bundle
from tools.run_united42 import Bridge, load, qualify, save

STEPS = 4096


def safety(deadline, log):
    while time.monotonic() < deadline:
        values = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,memory.free",
                "--format=csv,noheader,nounits",
                "-i",
                "0",
            ],
            text=True,
        )
        temp, free = map(int, values.strip().split(","))
        log["max_c"] = max(log["max_c"], temp)
        log["min_free"] = min(log["min_free"], free)
        if temp < 70 and free >= 1800:
            return True
        if temp >= 78 or free < 1100:
            return False
        print("Cooling pause", temp, free, flush=True)
        time.sleep(8)
    return False


def health(stage):
    if stage["has_adapter_error"] or any(
        v["status"] == "FAIL" and v["test_id"].startswith("I")
        for v in stage["verdicts"]
    ):
        raise RuntimeError("checkpoint integrity failure")


def restore(path, m, opt, tag):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if obj["tag"] != tag:
        raise ValueError("wrong checkpoint")
    m.load_state_dict(obj["weights"])
    opt.load_state_dict(obj["optimizer"])
    torch.set_rng_state(obj["cpu"])
    torch.cuda.set_rng_state(obj["cuda"])
    return obj["step"], obj["curve"]


def snapshot(path, m, opt, tag, step, curve):
    atomic(
        path,
        {
            "tag": tag,
            "step": step,
            "curve": curve,
            "weights": m.state_dict(),
            "optimizer": opt.state_dict(),
            "cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(),
        },
    )


def update(m, opt, data, cfg, i):
    lr = 0.000035 * min(1, (i + 1) / 96) * (0.55 + 0.45 * math.cos(math.pi * i / STEPS))
    opt.param_groups[0]["lr"] = lr
    opt.zero_grad(set_to_none=True)
    loss = prime.objective(m, data, cfg, i)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    return loss.detach()


def step_digest(m, opt):
    h = hashlib.sha256()
    for a in [
        *m.state_dict().values(),
        *[
            v
            for state in opt.state.values()
            for v in state.values()
            if isinstance(v, torch.Tensor)
        ],
        torch.get_rng_state(),
        torch.cuda.get_rng_state(),
    ]:
        h.update(a.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def train_one(cfg, z, data, root, commit, deadline):
    work = root / f"prime-{cfg['seed']}"
    work.mkdir(exist_ok=True)
    final = work / "fit.json"
    ck = work / "resume.pt"
    torch.manual_seed(cfg["seed"])
    m, origin = load(z, cfg, "cuda:0")
    tag = {
        "origin": origin,
        "updates": STEPS,
        "cfg": cfg,
        "torch": str(torch.__version__),
        "source": hashlib.sha256(Path(prime.__file__).read_bytes()).hexdigest(),
    }
    if final.exists():
        r = json.loads(final.read_text())
        if (
            r["tag"] != tag
            or load_handoff_bundle(
                work / "handoff.zip", device="cuda:0"
            ).get_parameter_digest()
            != r["weights"]
        ):
            raise ValueError("stale completed run")
        return True
    live = qualify(m, cfg, work, commit)
    health(
        Bridge.run_v4_stage1_checkpoint(live, batch_size=32, out_dir=work / "before")
    )
    with torch.no_grad():
        x = prime.train_batch(data, cfg["seed"], 0, 4)[0]
        torch.testing.assert_close(
            prime.logits(m, x),
            torch.cat([prime.logits(m, t) for t in x.split(1)]),
            rtol=0.0001,
            atol=0.0001,
        )
        changed = x.clone()
        changed[:, 4:] *= -1
        torch.testing.assert_close(
            prime.logits(m, x)[:, :4], prime.logits(m, changed)[:, :4], rtol=0, atol=0
        )
        assert bytes([181]).decode("utf8", errors="replace")
    m.train()
    opt = torch.optim.AdamW(
        [p for p in m.parameters() if p.requires_grad], lr=0.000035, fused=True
    )
    log = {"max_c": 0, "min_free": 99999}
    if not safety(deadline, log):
        return False
    torch.cuda.reset_peak_memory_stats()
    if ck.exists():
        start, curve = restore(ck, m, opt, tag)
        if not (work / "parity.json").exists():
            raise RuntimeError("resume parity missing")
    else:
        # Step 4 reaches the original replay branch and every active parameter.
        for i in range(4):
            update(m, opt, data, cfg, i)
        snapshot(work / "restart-test.pt", m, opt, tag, 4, [])
        loss = update(m, opt, data, cfg, 4)
        after = step_digest(m, opt)
        start, curve = restore(work / "restart-test.pt", m, opt, tag)
        again = update(m, opt, data, cfg, start)
        if not torch.equal(loss, again) or after != step_digest(m, opt):
            raise RuntimeError("next step mismatch")
        save(
            work / "parity.json",
            {
                "step": 5,
                "matched": after,
                "loss": float(loss),
                "cause": "public candidate prefix invariant",
            },
        )
        (work / "restart-test.pt").unlink()
        start += 1
    print("qualified", cfg["seed"], "resume", start, flush=True)
    then = time.monotonic()
    tick = then
    for i in range(start, STEPS):
        loss = update(m, opt, data, cfg, i)
        if (i + 1) % 16 == 0:
            torch.cuda.synchronize()
            time.sleep(min(0.65, (time.monotonic() - tick) * 0.4))
            tick = time.monotonic()
        if (i + 1) % 64 == 0:
            ok = safety(deadline, log)
            if not ok or (i + 1) % 256 == 0 or i == 63:
                row = {
                    "step": i + 1,
                    "loss": float(loss),
                    "elapsed": round(time.monotonic() - then, 2),
                    **log,
                }
                curve.append(row)
                print(cfg["seed"], row, flush=True)
            if not ok or (i + 1) % 1024 == 0:
                snapshot(ck, m, opt, tag, i + 1, curve)
            if not ok:
                return False
    m.eval()
    digest = live.get_parameter_digest()
    stage = Bridge.run_v4_stage1_checkpoint(live, batch_size=32, out_dir=work / "after")
    health(stage)
    if digest == origin or digest != live.get_parameter_digest():
        raise RuntimeError("weights integrity")
    blob = work / "weights.pt"
    atomic(blob, {"name": work.name, "cfg": cfg, "weights": m.state_dict()})
    bundle = work / "handoff.zip"
    Bridge.export_v4_handoff_bundle(
        bundle,
        model_id=work.name,
        architecture_id=live.architecture_id,
        source_commit_sha=commit,
        checkpoint_path=blob,
        io_contract=live.io_contract,
        loader_entrypoint="experiments.meridian.mind:restore",
        snapshot_files=[Path(p.__file__) for p in (mind, united, prime)],
    )
    restored = load_handoff_bundle(bundle, device="cuda:0")
    if restored.get_parameter_digest() != digest:
        raise RuntimeError("cold digest mismatch")
    with torch.no_grad():
        torch.testing.assert_close(
            prime.logits(m, x), prime.logits(restored.module.eval(), x), rtol=0, atol=0
        )
    save(
        final,
        {
            "tag": tag,
            "weights": digest,
            "curve": curve,
            "counts": stage["counts"],
            "cold": True,
            "params": sum(p.numel() for p in m.parameters()),
            "peak": torch.cuda.max_memory_allocated(),
            **log,
        },
    )
    blob.unlink()
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    root = args.root
    root.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.48)
    torch.use_deterministic_algorithms(True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    clock = root / "clock.json"
    start = time.time()
    if clock.exists():
        start = json.loads(clock.read_text())["start"]
    else:
        save(clock, {"start": start})
    deadline = time.monotonic() + 1740 - (time.time() - start)
    if deadline <= time.monotonic():
        raise RuntimeError("budget expired")
    data = prime.training_data(root.parent, "cuda:0")
    print(
        "historical training worlds",
        len(data[0]),
        "covered",
        int(data[-1].any(1).sum()),
        flush=True,
    )
    with zipfile.ZipFile(args.archive) as z:
        for cfg in extension.jobs():
            if cfg["course"] == "corrupt" and cfg["width"] == 512:
                if not train_one(cfg, z, data, root, commit, deadline):
                    raise RuntimeError("bounded stop")
                torch.cuda.empty_cache()
    print("training complete", flush=True)


if __name__ == "__main__":
    main()
