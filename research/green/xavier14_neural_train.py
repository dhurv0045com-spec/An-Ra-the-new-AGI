"""Train the neural transition layer on synthetic primitive examples only."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .xavier13_train import atomic
from .xavier13_upgrade import fingerprint
from .xavier14 import Xavier14
from .xavier14_neural import N, Neural14, hooks
from .xavier14_train import Bridge, evaluate, examples, record, revision


def train_loss(m, byte):
    dev = m.symbols.device

    def sample(n, k):
        return torch.randint(n, (k,), device=dev)

    n = 512
    x = sample(N, n)
    op = sample(4, n)
    k = sample(16, n) + 1
    k = torch.where(op == 2, 1 + k % 4, k)
    # Sample the whole representable input range for every operand.
    x = torch.where(op == 2, x % ((N - 1) // k + 1), x)
    x = torch.where(op == 0, x % (N - k), x)
    x = torch.where(op == 1, k + x % (N - k), x)
    label = (
        torch.stack((x + k, x - k, x * k, x % k), 1).gather(1, op[:, None]).flatten()
    )
    y = m.step(m.symbols[x], op, F.one_hot(k, 32).float())
    arithmetic = F.cross_entropy(y[:, :N], label)

    # Random contexts and queries. No task/world identifiers or control labels.
    n = 384
    mod = 5 + sample(3, n) * 2
    grid = torch.arange(9, device=dev)[None]
    a = 1 + sample(72, n) % (mod - 1)
    b = sample(90, n) % mod
    ys = (grid * a[:, None] + b[:, None]) % mod[:, None]
    shots = (torch.rand(n, 9, device=dev) + (grid >= mod[:, None]).float()).argsort(1)[
        :, :4
    ]
    matrix = torch.zeros(n, 81, device=dev).scatter_(
        1, 9 * shots + ys.gather(1, shots), 1
    )
    q = sample(315, n) % mod
    y = m.step(m.symbols[q], 4, demos=matrix)
    induction = F.cross_entropy(y[:, :9], ys.gather(1, q[:, None]).flatten())

    # Supervise retrieval on IID keys with repeated edits, random order and length.
    length = 8
    keys = torch.randint(5, (32, length), device=dev)
    q = keys.gather(1, sample(length, 32)[:, None])
    sim = (keys == q).float()
    age = torch.linspace(-1, 1, length, device=dev).expand_as(sim)
    f = torch.stack((sim, age, torch.ones_like(sim), torch.zeros_like(sim)), -1)
    scores = m.step(m.symbols.new_zeros(32, length, m.base.width), 5, features=f)[
        ..., 0
    ]
    pointer = F.cross_entropy(scores, age.masked_fill(sim == 0, -2).argmax(1))

    # Economic outcomes from random stakes normalized to one unit of reward.
    n = 384
    f = torch.rand(n, 4, device=dev)
    f[:, 1] = 0.5 + 0.5 * f[:, 1]
    f[:, 3] = 1 + 2 * f[:, 3]
    p, r, fee, pen = f.T

    def payoff(left, right):
        return torch.stack(
            (left - pen * right, right - pen * left, torch.zeros_like(left)), 1
        )

    direct = payoff(p, 1 - p)
    future = (
        payoff(p * r, (1 - p) * (1 - r)).amax(1)
        + payoff(p * (1 - r), (1 - p) * r).amax(1)
        - fee
    )
    values = torch.cat((direct, future[:, None]), 1)
    pred = m.step(m.symbols.new_zeros(n, m.base.width), 6, features=f)[:, :4]
    utility = F.cross_entropy(pred, values.argmax(1))
    h, target = byte
    idx = sample(len(h), 64)
    distill = F.kl_div(
        m.step(h[idx], 7).log_softmax(-1), target[idx], reduction="batchmean"
    )
    return torch.stack((arithmetic, induction, pointer, utility, 0.1 * distill))


def stage(m, out, name, report, pre=False):
    ad = Bridge.build_live_adapter(
        model_id=name,
        architecture_id="Neural14",
        io_contract="choice_scorer",
        device="cuda:0",
        **hooks(m),
    )
    record(
        report,
        name + "_gate",
        Bridge.run_v4_stage0_preflight(
            ad,
            fail_fast=True,
            out_dir=out / (name + "_gate"),
            loss_fn=lambda w: F.cross_entropy(
                w.reshape(-1, w.size(-1)),
                torch.zeros(w.numel() // w.size(-1), dtype=torch.long, device=w.device),
            ),
        ),
        True,
    )
    if not pre:
        return record(
            report, name, Bridge.run_v4_stage1_checkpoint(ad, out_dir=out / name)
        )


def run(source, out, steps, seed, prior):
    out.mkdir(parents=True)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    m = Neural14(Xavier14.load(source)).cuda().eval()
    m.encode_symbols()
    report = {
        "source": revision(),
        "seed": seed,
        "steps": steps,
        "device": torch.cuda.get_device_name(),
        "scientifically_complete": False,
        "total": sum(p.numel() for p in m.parameters()),
        "added": sum(p.numel() for p in m.parameters() if p.requires_grad),
        "before": fingerprint(m.base),
    }
    stage(m, out, "initial", report, True)

    def retention(net):
        return {
            s: evaluate(net, examples(s, 56, 914001 + i)) for i, s in enumerate("ABCD")
        }

    report["old"] = retention(m.base)
    with torch.no_grad():
        d = m.base.forward_with_meta(torch.randint(1, 128, (32, 32), device="cuda"))
        byte = (
            d["hidden_states"][-1].flatten(0, 1),
            d["logits"].softmax(-1).flatten(0, 1),
        )
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0002)
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        losses = train_loss(m, byte)
        losses.sum().backward()
        if not i and any(p.grad is None or not p.grad.any() for p in params):
            raise RuntimeError("missing gradients")
        torch.nn.utils.clip_grad_norm_(params, 2, error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if (i + 1) % 500 == 0 or i == steps - 1:
            print(i + 1, losses.tolist(), flush=True)
            atomic(m.export(), out / "neural.pt")
    m = Neural14.load(out / "neural.pt", "cuda")
    report["after"] = fingerprint(m.base)
    report["retest"] = retention(m.base)
    if report["before"] != report["after"] or report["old"] != report["retest"]:
        raise RuntimeError("retention")
    trained = stage(m, out, "trained", report)
    baseline = json.loads((prior / "GAUNTLET_GPU_SCORECARD.json").read_text())["arms"][
        0
    ]
    record(
        report,
        "campaign",
        Bridge.run_v4_stage2_campaign([baseline, trained], out_dir=out / "campaign"),
    )
    bundle = out / "neural.zip"
    Bridge.export_v4_handoff_bundle(
        out_path=bundle,
        model_id="trained",
        architecture_id="Neural14",
        source_commit_sha=revision(),
        checkpoint_path=out / "neural.pt",
        io_contract="choice_scorer",
        loader_entrypoint="research.green.xavier14_neural:load_bundle",
        snapshot_files=[Path(__file__).with_name("xavier14_neural.py")],
    )
    record(
        report,
        "cold",
        Bridge.evaluate_v4_handoff_bundle(
            bundle, out_dir=out / "cold", device="cuda:0"
        ),
    )
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("source", "out", "prior"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--steps", type=int, default=3500)
    parser.add_argument("--seed", type=int, default=14101)
    a = parser.parse_args()
    run(a.source, a.out, a.steps, a.seed, a.prior)
