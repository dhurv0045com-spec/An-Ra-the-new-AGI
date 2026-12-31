"""DIA-70 bounded CPU fits. Outputs live outside the source tree."""

import argparse
import hashlib
from pathlib import Path
import time

import torch

from experiments.nova.model import Nova, batch, loss
from experiments.nova.prism import Prism, Cells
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

SEEDS = (7001, 7013, 7027)
ARMS = ("m3", "w4", "frozen", "prism")
SECOND = ("cells", "lattice")
MIRROR = ("mirror", "mirror4", "static4")
STEPS = 600
BATCH = 16


def model(arm, seed):
    torch.manual_seed(seed)
    if arm in SECOND + MIRROR:
        return Cells(arm)
    return Nova(24, 2, True) if arm == "m3" else Prism(arm)


def histories(seed, step):
    if step % 2 == 0:
        return batch(seed, step // 2, BATCH, enriched=True)
    # Learn arbitrary nonconstant responses to a count. No parity-four examples.
    g = torch.Generator().manual_seed(seed * 100000 + step + 10000)
    d = (8, 10, 12)[(step // 2) % 3]
    n = (32, 48, 64)[(step // 6) % 3]
    k = 1 + (step // 2) % 4
    size = BATCH
    ids = torch.rand(size, d, generator=g).argsort(1)[:, :k]
    x = torch.randint(2, (size, n + 12, d), generator=g)
    count = x.gather(2, ids[:, None].expand(-1, n + 12, -1)).sum(-1)
    choices = [i for i in range(1, 2 ** (k + 1) - 1) if k != 4 or i not in (10, 21)]
    codes = torch.tensor(choices)[torch.randint(len(choices), (size, 1), generator=g)]
    y = ((codes >> count) & 1).float()
    noisy = torch.rand(size, n, generator=g) < torch.rand(size, 1, generator=g) * 0.18
    support = torch.zeros(size, d).scatter_(1, ids, 1.0)
    return (
        x[:, :n].float(),
        (y[:, :n].bool() ^ noisy).float(),
        x[:, n:].float(),
        y[:, n:],
        support,
    )


def restore(path):
    rec = read(path / "fit.json")
    m = model(rec["arm"], rec["seed"])
    saved = torch.load(path / "final.pt", map_location="cpu", weights_only=True)
    m.load_state_dict(saved["model"])
    check(
        saved["tag"] == rec["tag"]
        and saved["step"] == STEPS
        and digest(m) == rec["digest"],
        "stale state",
    )
    return m.eval()


def fit(root, arm, seed):
    name = f"{arm}-{seed}"
    path = root / name
    path.mkdir(parents=True, exist_ok=False)
    m = model(arm, seed)
    tag = dict(
        arm=arm,
        seed=seed,
        initial=digest(m),
        device="cpu",
        steps=STEPS,
        batch=BATCH,
        torch=str(torch.__version__),
        sources={
            f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
            for f in (
                "experiments/nova/prism.py",
                "tools/train_prism.py",
                "experiments/nova/model.py",
            )
        },
    )
    save(path / "start.json", tag)
    live, g0 = qualify(m, name, path)
    check(
        digest(m) == tag["initial"] and read(path / "causal.json")["passed"],
        "preflight",
    )
    m.train()
    opt = torch.optim.AdamW(m.parameters(), lr=0.002, weight_decay=0.01, foreach=False)

    def step(i):
        opt.zero_grad(set_to_none=True)
        value = loss(m, histories(seed, i))
        value.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            m.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        return [float(value.detach()), float(norm)]

    curve = []
    start = time.perf_counter()
    for i in range(STEPS):
        if i == 1:
            snapshot(path / "parity.pt", m, opt, tag, i, curve, 0.0)
            expected = step(i)
            state = signature(m, opt)
            pos, _, _ = resume(path / "parity.pt", m, opt, tag)
            actual = step(i)
            check(
                pos == i and expected == actual and state == signature(m, opt),
                "restart",
            )
        else:
            actual = step(i)
        curve.append(actual)
        if (i + 1) % 200 == 0:
            snapshot(
                path / ("final.pt" if i + 1 == STEPS else "step-" + str(i + 1) + ".pt"),
                m,
                opt,
                tag,
                i + 1,
                curve,
                time.perf_counter() - start,
            )
    seconds = time.perf_counter() - start
    m.eval()
    opt.zero_grad(set_to_none=True)
    pre = digest(m)
    stage = Bridge.run_v4_stage1_checkpoint(
        live, batch_size=32, out_dir=path / "stage1"
    )
    check(
        not stage["has_adapter_error"]
        and not stage["counts"]["FAIL"]
        and pre == digest(m),
        "stage 1",
    )
    record = dict(
        seed=seed,
        arm=arm,
        tag=tag,
        params=sum(p.numel() for p in m.parameters()),
        stage0=g0,
        stage1=stage["counts"],
        restart=state,
        seconds=seconds,
        digest=pre,
        loss_tail=sum(a for a, b in curve[-100:]) / 100,
        max_grad=max(b for a, b in curve),
    )
    save(path / "fit.json", record)
    cold = restore(path)
    x, y, *_ = histories(seed, 39)
    with torch.no_grad():
        z = m(x, y)
        torch.testing.assert_close(z, cold(x, y), rtol=0, atol=0)
        torch.testing.assert_close(
            z,
            torch.cat([m(a, b) for a, b in zip(x.split(1), y.split(1), strict=True)]),
            rtol=1e-4,
            atol=1e-5,
        )
    save(path / "verified.json", dict(cold=True, serial=True, digest=pre))
    print(
        name,
        record["params"],
        g0,
        stage["counts"],
        round(seconds, 2),
        round(record["loss_tail"], 4),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--arms", nargs="+", choices=ARMS + SECOND + MIRROR, default=ARMS)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for seed in args.seeds:
        for arm in args.arms:
            fit(args.root, arm, seed)
