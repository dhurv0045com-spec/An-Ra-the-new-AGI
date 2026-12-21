"""Matched Y11 decoders, independent single-GPU optimizers and exact update boundaries."""

import math
import time

import numpy as np
import torch
from torch import nn

from anra_v5 import palantiri as p
from experiments.avendi_y11 import data as d
from experiments.avendi_y11 import mirror

from . import custody as c
from . import judge

PARAMETERS = 49_955_328
STEPS = math.ceil(20 * PARAMETERS / (512 * 128))


def registry(smoke=False):
    return {
        f"{arm}-{seed}": {
            "arm": arm,
            "strength": bias,
            "seed": seed,
            "steps": 2 if smoke else STEPS,
            "batch": 4 if smoke else 512,
            "micro": 2 if smoke else 64,
            "smoke": smoke,
        }
        for seed in d.SEEDS
        for arm, bias in (("plain", 0.0), ("induction", 3.0))
    }


class Layers(nn.ParameterList):
    @property
    def shape(self):
        return (len(self), *self[0].shape)


def build(job, device):
    layers, width, ff = (2, 32, 64) if job["smoke"] else (16, 512, 1344)
    rng = np.random.default_rng(job["seed"])

    def weight(shape, scale):
        return rng.standard_normal(shape).astype(np.float32) * np.float32(scale)

    w = width
    a = {
        "embed": weight((256, w), 0.02),
        "qkv": weight((layers, w, 3 * w), w**-0.5),
        "out": weight((layers, w, w), (w * 2 * layers) ** -0.5),
        "gate": weight((layers, w, ff), w**-0.5),
        "up": weight((layers, w, ff), w**-0.5),
        "down": weight((layers, ff, w), (ff * 2 * layers) ** -0.5),
        "attn_norm": np.ones((layers, w), np.float32),
        "ff_norm": np.ones((layers, w), np.float32),
        "norm": np.ones(w, np.float32),
    }
    net = mirror.Decoder([a[k] for k in mirror.NAMES], job["strength"])
    # Avoid allocating a full stacked-layer gradient buffer for every slice backward.
    for key in mirror.NAMES[1:-1]:
        stacked = getattr(net, key)
        delattr(net, key)
        setattr(
            net,
            key,
            Layers([nn.Parameter(x.clone()) for x in stacked.detach().unbind()]),
        )
    if not job["smoke"] and sum(x.numel() for x in net.parameters()) != PARAMETERS:
        raise ValueError("S50 parameter mismatch")
    return net.to(device)


def arrays(net):
    for k in mirror.NAMES:
        a = getattr(net, k)
        if isinstance(a, Layers):
            a = torch.stack([x.detach() for x in a])
        yield a.detach().cpu().numpy()


def optimizer(net, device):
    groups = [
        {
            "params": [
                v
                for k, v in net.named_parameters()
                if (v.ndim == 2 and k != "embed") == decay
            ],
            "weight_decay": 0.1 if decay else 0.0,
        }
        for decay in (False, True)
    ]
    return torch.optim.AdamW(
        groups, lr=0.0005, betas=(0.9, 0.95), fused=device.type == "cuda"
    ), torch.amp.GradScaler("cuda", enabled=device.type == "cuda", init_scale=1024.0)


def advance(net, opt, scaler, job, device, step):
    total = job["steps"]
    warm = max(1, int(0.03 * total))
    t = step + 1
    lr = (
        0.0005
        * min(1.0, t / warm)
        * (0.55 + 0.45 * math.cos(math.pi * max(t - warm, 0) / max(total - warm, 1)))
    )
    for group in opt.param_groups:
        group["lr"] = lr
    x = torch.as_tensor(
        d.batch(job["seed"], step, job["batch"]), dtype=torch.long, device=device
    )
    chunks = x.split(job["micro"])
    for retry in range(12):
        opt.zero_grad(set_to_none=True)
        vals = []
        for mb in chunks:
            with torch.autocast(
                "cuda", dtype=torch.float16, enabled=device.type == "cuda"
            ):
                z = net(mb[:, :128])
                ce = torch.nn.functional.cross_entropy(
                    z.flatten(0, 1), mb[:, 1:].reshape(-1), reduction="none"
                ).view(len(mb), 128)
                ans = ce[:, 98::4].mean()
                loss = (ce.sum() + 7 * ce[:, 98::4].sum()) / (184 * job["batch"])
            scaler.scale(loss).backward()
            vals.append(torch.stack([loss.detach(), ans.detach() / len(chunks)]))
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        before = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() >= before:
            stats = (
                torch.cat([torch.stack(vals).sum(0), norm.reshape(1)])
                .detach()
                .cpu()
                .numpy()
            )
            if not np.isfinite(stats).all():
                raise FloatingPointError("Nonfinite training step")
            return stats, retry
    raise FloatingPointError("Repeated AMP overflow on the same batch")


def snapshot(path, net, opt, scaler, job, key, identity, step, history):
    opt.zero_grad(set_to_none=True)
    return p.save_exact_training_snapshot(
        path,
        parent_id=key,
        parent_sha256=c.digest(identity),
        planned_updates=job["steps"],
        effective_batch_size=job["batch"],
        model=net,
        optimizer=opt,
        scaler=scaler,
        cursor={"update_index": step, "history": history},
        sampler_state={"seed": job["seed"], "next_step": step},
        data_ownership={"job": job, "identity": identity},
    )


def restore(path, net, opt, scaler, job, key, identity):
    result = p.restore_exact_training_snapshot(
        path,
        model=net,
        optimizer=opt,
        scaler=scaler,
        expected_parent_id=key,
        expected_parent_sha256=c.digest(identity),
        expected_planned_updates=job["steps"],
        expected_effective_batch_size=job["batch"],
    )
    cur = result["cursor"]
    if (
        result["sampler_state"]
        != {"seed": job["seed"], "next_step": cur["update_index"]}
        or result["data_ownership"] != {"job": job, "identity": identity}
        or result["partial_accumulation"]["accum_step"] != 0
    ):
        raise ValueError("Foreign or incomplete optimizer boundary")
    if not 0 <= cur["update_index"] <= job["steps"]:
        raise ValueError("invalid cursor")
    return cur["update_index"], cur["history"]


def train(root, key, job, device, identity, deadline):
    net = build(job, device)
    opt, scaler = optimizer(net, device)
    path = root / f"{key}.resume.pt"
    step, history = (
        restore(path, net, opt, scaler, job, key, identity)
        if path.exists()
        else (0, [])
    )
    net.train()
    while step < job["steps"]:
        if time.time() >= deadline or (root / "STOP").exists():
            return
        start = time.monotonic()
        stats = []
        retries = 0
        for _ in range(min(8 if not step else 128, job["steps"] - step)):
            values, r = advance(net, opt, scaler, job, device, step)
            retries += r
            stats.append(values)
            step += 1
            if time.time() >= deadline or (root / "STOP").exists():
                break
        elapsed = max(1e-6, time.monotonic() - start)
        loss, ans, norm = map(float, np.mean(stats, axis=0))
        history.append(
            {
                "step": step,
                "loss": loss,
                "answer_ce": ans,
                "grad_norm": norm,
                "retries": retries,
                "tokens_per_second": len(stats) * job["batch"] * 128 / elapsed,
                "seconds": elapsed,
            }
        )
        c.write(root / f"{key}.history.json", history)
        print(
            key,
            step,
            "/",
            job["steps"],
            "answer CE",
            round(ans, 4),
            "tokens/s",
            int(history[-1]["tokens_per_second"]),
            flush=True,
        )
        if (
            step == job["steps"]
            or len(history) == 1
            or step // 512 != (step - len(stats)) // 512
            or time.time() >= deadline - 60
            or (root / "STOP").exists()
        ):
            snapshot(path, net, opt, scaler, job, key, identity, step, history)
    del opt, scaler
    net.zero_grad(set_to_none=True)
    net.eval()
    weights = root / f"{key}.weights.npz"
    tmp = weights.with_suffix(".writing")
    with tmp.open("wb") as f:
        np.savez(f, *arrays(net))
    tmp.replace(weights)
    rec = dict(
        job,
        checkpoint=c.sha(weights),
        source=identity["source"],
        identity=identity,
        parameters=sum(a.numel() for a in net.parameters()),
        tokens=step * job["batch"] * 128,
        attempts=step + sum(r["retries"] for r in history),
    )
    judge.stage1(net, device, root, key, rec)
    c.write(root / f"{key}.done.json", rec)
    path.unlink(missing_ok=True)
