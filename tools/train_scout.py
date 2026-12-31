"""Bounded matched DIA-71 training on the DIA-70 stream."""

import argparse
import hashlib
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from experiments.nova.scout import Scout, exclusion
from tools.train_prism import histories, STEPS, BATCH, SEEDS
from tools.nova_gpu import (
    Bridge,
    digest,
    qualify,
    snapshot,
    resume,
    signature,
    read,
    save,
)
from tools.verify_nova import check


def construct(seed):
    torch.manual_seed(seed)
    return Scout()


def restore(folder):
    rec = read(folder / "fit.json")
    saved = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
    m = construct(rec["tag"]["seed"])
    m.load_state_dict(saved["model"])
    check(
        saved["tag"] == rec["tag"]
        and saved["step"] == STEPS
        and digest(m) == rec["digest"],
        "checkpoint mismatch",
    )
    m.eval().double()
    check(digest(m) == rec["inference_digest"], "inference mismatch")
    return m


def fit(root, arm, seed):
    path = root / f"{arm}-{seed}"
    path.mkdir(parents=True, exist_ok=False)
    m = construct(seed)
    tag = dict(
        seed=seed,
        arm=arm,
        device="cpu",
        steps=STEPS,
        batch=BATCH,
        initial=digest(m),
        torch=str(torch.__version__),
        sources={
            f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
            for f in (
                "experiments/nova/scout.py",
                "experiments/nova/model.py",
                "tools/train_scout.py",
                "tools/train_prism.py",
            )
        },
    )
    save(path / "start.json", tag)
    live, g0 = qualify(m, path.name, path)
    check(
        digest(m) == tag["initial"] and read(path / "causal.json")["passed"],
        "preflight",
    )
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=0.002, weight_decay=0.01, foreach=False)
    stream = hashlib.sha256()

    def step(data):
        x, y, q, t, membership = data
        opt.zero_grad(set_to_none=True)
        z = m(x, y)
        p = m.predict(x, y, q, z)
        value = F.binary_cross_entropy_with_logits(
            z, membership
        ) + F.binary_cross_entropy(0.98 * p + 0.01, t)
        if arm == "cover":
            value = value + 0.35 * exclusion(z, membership)
        value.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            m.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        return [value.item(), norm.item()]

    start = time.perf_counter()
    curve = []
    for i in range(STEPS):
        data = histories(seed, i)
        for a in data:
            stream.update(a.contiguous().numpy().tobytes())
        if i == STEPS // 2:
            snapshot(
                path / "half.pt", m, opt, tag, i, curve, time.perf_counter() - start
            )
            expected = step(data)
            sig = signature(m, opt)
            pos, prev, _ = resume(path / "half.pt", m, opt, tag)
            actual = step(data)
            check(
                pos == i
                and prev == curve
                and actual == expected
                and sig == signature(m, opt),
                "restart",
            )
        else:
            actual = step(data)
        curve.append(actual)
    seconds = time.perf_counter() - start
    snapshot(path / "final.pt", m, opt, tag, STEPS, curve, seconds)
    trained = digest(m)
    # Accumulate in double for position-independent float32 inference.
    m.eval().double()
    opt.zero_grad(set_to_none=True)
    pre = digest(m)
    stage = Bridge.run_v4_stage1_checkpoint(
        live, batch_size=32, out_dir=path / "stage1"
    )
    check(
        not stage["has_adapter_error"]
        and not stage["counts"]["FAIL"]
        and digest(m) == pre,
        "stage 1",
    )
    rec = dict(
        tag=tag,
        params=sum(p.numel() for p in m.parameters()),
        stream=stream.hexdigest(),
        stage0=g0,
        stage1=stage["counts"],
        restart=sig,
        seconds=seconds,
        digest=trained,
        inference_digest=pre,
        loss_blocks=[
            sum(u for u, v in curve[j : j + 100]) / 100 for j in range(0, STEPS, 100)
        ],
        clipped=sum(v > 1 for u, v in curve),
        max_grad=max(v for u, v in curve),
    )
    save(path / "fit.json", rec)
    cold = restore(path)
    x, y, *_ = histories(seed, 39)
    with torch.no_grad():
        z = m(x, y)
        torch.testing.assert_close(z, cold(x, y), rtol=0, atol=0)
        torch.testing.assert_close(
            z,
            torch.cat([m(a, b) for a, b in zip(x.split(1), y.split(1), strict=True)]),
            atol=1e-5,
            rtol=1e-4,
        )
    save(path / "verified.json", dict(cold=True, serial=True, digest=pre))
    print(path.name, rec["params"], g0, stage["counts"], round(seconds, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for seed in SEEDS:
        for arm in ("pair", "cover"):
            fit(args.root, arm, seed)
