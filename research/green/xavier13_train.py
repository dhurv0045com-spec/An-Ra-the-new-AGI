"""Single-process, offline CUDA entrypoint. Use a separate output directory per seed."""

import argparse
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from anra_v5.palantiri import GauntletBridge as Bridge

from .xavier7_experiences import sensor_v7
from .xavier11 import controls
from .xavier11_trial import Instrument
from .xavier13 import Xavier13, Xavier13Agent
from .xavier13_data import FAMILIES, encode, examples


def batch(seed, n, regime="moderate"):
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(256, (n,), generator=g)
    act = torch.randint(8, (n,), generator=g)
    nxt = y ^ (1 << act)
    x = sensor_v7(y, g, regime)
    target = sensor_v7(nxt, g, "moderate")
    a, b = torch.randint(10, (2, n), generator=g)
    sub = torch.randint(2, (n,), generator=g).bool()
    ids = torch.stack(
        [torch.full_like(a, 257), a + 48, 43 + 2 * sub, b + 48, torch.full_like(a, 61)],
        1,
    )
    byte = torch.where(sub, a - b, a + b) % 10 + 48
    return tuple(t.cuda() for t in (x, y, act, target, ids, byte))


def joint_loss(m, data, u, observed, cost):
    x, y, act, target, ids, byte = data
    p = m.joint(x, u, cost, ids, act)
    digits = m.core.state_digits[y]
    logits = p["state"][:, :, :4]
    wrong = logits.argmax(-1) != digits
    error = wrong.any(1)
    text_error = p["byte"].argmax(-1) != byte
    with torch.no_grad():
        z = m.sensor.encode(target).mean(1)
    # Synthetic controller targets are explicit proxies, separate from live evidence.
    action = torch.zeros_like(y)
    action[error] = 1 if cost < 0.3 else 2
    action[wrong.sum(1) > 1] = 3
    strategy = torch.full_like(y, 3)
    strategy[text_error] = 1 if cost < 0.3 else 4
    strategy[text_error & (ids[:, -3] == 45)] = 0
    strategy[text_error & (ids[:, -4] == ids[:, -2])] = 2
    predicted = p["lab"][:, :4]
    err = (predicted - observed).square().mean(1)
    losses = {
        "sensor": F.cross_entropy(logits.flatten(0, 1), digits.flatten()),
        "risk": F.binary_cross_entropy_with_logits(p["state"][:, :, 4], wrong.float()),
        "policy": F.cross_entropy(p["actions"], action)
        + F.binary_cross_entropy(p["confidence"], (~error).float()),
        "byte": F.cross_entropy(p["byte"], byte) + 0.01 * p["halt"],
        "executive": F.cross_entropy(p["executive"], strategy)
        + F.binary_cross_entropy(p["belief"], (~text_error).float()),
        "world": F.mse_loss(p["next"], z)
        + F.mse_loss(p["reward"], (act == 0).float())
        + F.mse_loss(p["value"], y.float() / 255),
        "lab": err.mean() + 0.1 * F.mse_loss(F.softplus(p["lab"][:, 4]), err.detach()),
    }
    return sum(
        losses[k] * w
        for k, w in zip(losses, (1, 0.15, 0.1, 0.45, 0.08, 0.25, 1), strict=True)
    ), losses


def atomic(obj, path):
    tmp = path.with_suffix(".partial")
    torch.save(obj, tmp)
    tmp.replace(path)


def revision():
    root = Path(__file__).resolve().parents[2]
    source = root / "X13_REVISION"
    if source.is_file():
        return source.read_text().strip()
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()


def signature():
    digest = hashlib.sha256()
    for file in sorted(Path(__file__).parent.glob("xavier*.py")):
        if "build" not in file.name:
            digest.update(
                file.name.encode() + file.read_bytes().replace(b"\r\n", b"\n")
            )
    return digest.hexdigest()


def record(report, key, r, gate=False):
    report[key] = r["counts"]
    print(key, r["counts"], flush=True)
    if r["has_adapter_error"] or (gate and not r["preflight_passed"]):
        raise RuntimeError(f"{key}: inspect Gauntlet diagnostics")
    return r


def adapter(m, name):
    return Bridge.build_live_adapter(
        model_id=name,
        architecture_id="Xavier13",
        module=m,
        io_contract="numeric_readout",
        device="cuda:0",
        predict_numeric_fn=m.numeric,
    )


@torch.no_grad()
def evaluate(agent, seed):
    m = agent.network.eval()
    results = {}
    for regime in (
        "moderate",
        "stress",
        "channel_dropout",
        "adversarial_polarity_flip",
    ):
        x, y, _act, _target, ids, byte = batch(5000000 + seed, 512, regime)
        m.core.calibrator.reset_online()
        direct = m.core.decode(x)[0]
        adaptive = m.core.stream_states(x)
        results[regime] = [int((direct == y).sum()), int((adaptive == y).sum())]
        m.core.calibrator.reset_online()
    results["byte_hits"] = int(
        (m.reason.forward_bytes(ids)[0][:, -1].argmax(-1) == byte).sum()
    )
    rows = examples(seed + 9000000, 448, transfer=True)
    hits = []
    for off in range(0, len(rows), 64):
        prefix, gold = encode(rows[off : off + 64], "cuda")
        hits.extend(
            (m.reason.forward_bytes(prefix)[0][:, -1].argmax(-1) == gold).cpu().tolist()
        )
    results["transfer_hits_out_of_64"] = {
        name: sum(
            ok for (family, _, _), ok in zip(rows, hits, strict=True) if family == name
        )
        for name in FAMILIES
    }
    g = torch.Generator().manual_seed(seed + 6000000)
    ref = Instrument(seed)
    results["lab"] = []
    for width in (4, 8, 12):
        settings = controls(512, width, g)
        gold = ref.reference(settings)
        pred, choice = agent.lab.forecast(settings)
        results["lab"].append(
            {
                "width": width,
                "neural": F.mse_loss(agent.lab.predict(settings).cpu(), gold).item(),
                "selected": F.mse_loss(pred.cpu(), gold).item(),
                "choices": choice,
            }
        )
    return results


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for the training entrypoint")
    if args.steps < 3 or args.batch < 2 or args.every < 1:
        raise ValueError("invalid training schedule")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    resume = out / "resume.pt"
    if resume.exists() and not args.resume:
        raise FileExistsError("select an empty directory or --resume")
    config = {
        "format": Xavier13.FORMAT,
        "steps": args.steps,
        "batch": args.batch,
        "seed": args.seed,
        "design": args.design,
        "curriculum": args.curriculum,
        "source": signature(),
    }
    start = time.monotonic()
    m = Xavier13().cuda().eval()
    agent = Xavier13Agent(m, "cuda")
    env = Instrument(args.seed)
    report = {
        "config": config,
        "parameters": m.count(),
        "trainable": m.count(True),
        "device": torch.cuda.get_device_name(),
        "scientifically_complete": False,
        "revision": revision(),
        "waves": [],
        "torch": str(torch.__version__),
        "parameter_groups": {
            k: sum(p.numel() for p in block.parameters())
            for k, block in m.named_children()
        },
        "instrument_token": m.instrument_token.numel(),
    }
    fixture = {}
    for i, split in enumerate(("train", "eval")):
        x, y, *_ = batch(7000000 + args.seed + i, 128)
        fixture[split] = [
            {"facts": v, "parent_id": f"{split}-{j}", "gold": str(t)}
            for j, (v, t) in enumerate(zip(x.tolist(), y.tolist(), strict=True))
        ]
    pre = adapter(m, "init")
    record(
        report,
        "gate",
        Bridge.run_v4_stage0_preflight(
            pre,
            fail_fast=True,
            dataset=fixture,
            out_dir=out / "gate",
            loss_fn=lambda w: F.cross_entropy(
                w[None], w.new_tensor([1], dtype=torch.long)
            ),
        ),
        True,
    )
    before = record(
        report, "before", Bridge.run_v4_stage1_checkpoint(pre, out_dir=out / "before")
    )
    if args.choices:
        from .xavier8_core import build_xavier8_hooks

        hooks = build_xavier8_hooks(m.reason, "cuda:0")
        choice = Bridge.build_live_adapter(
            model_id="x13-reason",
            architecture_id="Xavier13Reason",
            io_contract="choice_scorer",
            device="cuda:0",
            **hooks,
        )
        record(
            report,
            "choice_preflight",
            Bridge.run_v4_stage0_preflight(
                choice,
                fail_fast=True,
                out_dir=out / "choice_preflight",
                loss_fn=lambda w: F.cross_entropy(
                    w.reshape(-1, w.shape[-1]),
                    torch.zeros(
                        w.numel() // w.shape[-1], dtype=torch.long, device=w.device
                    ),
                ),
            ),
            True,
        )
    opt = torch.optim.AdamW(m.parameters(), lr=0.0002, foreach=False)
    step = 0
    if args.resume:
        data = torch.load(resume, map_location="cpu", weights_only=True)
        if data["config"] != config:
            raise ValueError("resume configuration or source mismatch")
        m.load_state_dict(data["model"])
        opt.load_state_dict(data["optimizer"])
        step = data["step"]
        agent.lab.restore(data["lab"])
        env.noise.set_state(data["noise"])
        env.n = data["observations"]
        torch.set_rng_state(data["cpu_rng"])
        torch.cuda.set_rng_state(data["gpu_rng"])
        report["loss"] = data["loss"]
        report["waves"] = data["waves"]
        del data
    while step < args.steps:
        phase = min(2, 3 * step // args.steps)
        if len(agent.lab.history) <= phase:
            agent.lab.collect(env.observe, (4, 8, 12)[phase], args.design)
        settings, measurements = [
            torch.cat([r[i] for r in agent.lab.history]) for i in (0, 1)
        ]
        g = torch.Generator().manual_seed(args.seed * 100000 + step)
        idx = torch.randint(len(settings), (args.batch,), generator=g)
        data = batch(
            100000 + args.seed * 10000 + step,
            args.batch,
            ("moderate", "stress", "pilot", "channel_dropout")[step % 4],
        )
        if args.curriculum == "mixed":
            ids, byte = encode(examples(args.seed * 100000 + step, args.batch), "cuda")
            if step % 5 == 4:
                ids = torch.cat([ids, byte[:, None]], 1)
                byte = torch.full_like(byte, 258)
            data = (*data[:4], ids, byte)
        lr = (
            0.0002
            * min(1, (step + 1) / min(30, args.steps // 3))
            * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
        )
        opt.param_groups[0]["lr"] = lr
        m.train()
        opt.zero_grad(set_to_none=True)
        loss, parts = joint_loss(
            m,
            data,
            settings[idx].cuda(),
            measurements[idx].cuda(),
            (0.15, 0.45)[step % 2],
        )
        loss.backward()
        if step == 0:
            missing = [
                n
                for n, p in m.named_parameters()
                if p.grad is None
                or not torch.isfinite(p.grad).all()
                or not p.grad.any()
            ]
            if missing:
                raise RuntimeError(f"unreachable training tensors: {missing}")
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        step += 1
        boundary = step == args.steps or 3 * step // args.steps > phase
        if boundary:
            m.eval()
            with torch.no_grad():
                probe, truth, *_ = batch(8000000 + args.seed, 256, "stress")
                report["waves"].append(
                    {
                        "step": step,
                        "sensor_hits": int((m.core.decode(probe)[0] == truth).sum()),
                        "audit_mse": agent.lab.losses(),
                        "hypothesis": agent.lab.hypothesis(agent.lab.width),
                    }
                )
        if (
            boundary
            or step % args.every == 0
            or step == args.steps
            or step == args.stop_after
        ):
            report["loss"] = {k: float(v.detach()) for k, v in parts.items()}
            atomic(
                {
                    "config": config,
                    "waves": report["waves"],
                    "step": step,
                    "model": m.state_dict(),
                    "optimizer": opt.state_dict(),
                    "lab": agent.lab.state(),
                    "noise": env.noise.get_state(),
                    "observations": env.n,
                    "loss": report["loss"],
                    "cpu_rng": torch.get_rng_state(),
                    "gpu_rng": torch.cuda.get_rng_state(),
                },
                resume,
            )
            print("checkpoint", step, float(loss.detach()), flush=True)
            if step == args.stop_after and step < args.steps:
                return
    report["evaluation"] = evaluate(agent, args.seed)
    report["observations"] = env.n
    report["steps_completed"] = step
    trained = adapter(m, "trained")
    after = record(
        report, "after", Bridge.run_v4_stage1_checkpoint(trained, out_dir=out / "after")
    )
    record(
        report,
        "campaign",
        Bridge.run_v4_stage2_campaign([before, after], out_dir=out / "campaign"),
    )
    path = out / "xavier13.pt"
    atomic(m.export(), path)
    agent.save(out / "agent.pt")
    fresh = Xavier13Agent.load(out / "agent.pt", "cuda")
    if evaluate(fresh, args.seed) != report["evaluation"]:
        raise RuntimeError("agent reload mismatch")
    bundle = out / "handoff.zip"
    Bridge.export_v4_handoff_bundle(
        out_path=bundle,
        model_id="trained",
        architecture_id="Xavier13",
        source_commit_sha=revision(),
        checkpoint_path=path,
        io_contract="numeric_readout",
        loader_entrypoint="research.green.xavier13:load_xavier13",
        snapshot_files=[Path(__file__).with_name("xavier13.py")],
    )
    record(
        report,
        "cold",
        Bridge.evaluate_v4_handoff_bundle(
            bundle, out_dir=out / "cold", device="cuda:0"
        ),
    )
    if args.choices:
        from .xavier8_core import build_xavier8_hooks

        hooks = build_xavier8_hooks(m.reason, "cuda:0")
        choice = Bridge.build_live_adapter(
            model_id="x13-reason",
            architecture_id="Xavier13Reason",
            io_contract="choice_scorer",
            device="cuda:0",
            **hooks,
        )
        record(
            report,
            "choice_gate",
            Bridge.run_v4_stage0_preflight(
                choice,
                fail_fast=True,
                out_dir=out / "choice_gate",
                loss_fn=lambda w: F.cross_entropy(
                    w.reshape(-1, w.shape[-1]),
                    torch.zeros(
                        w.numel() // w.shape[-1], dtype=torch.long, device=w.device
                    ),
                ),
            ),
            True,
        )
        record(
            report,
            "choice",
            Bridge.run_v4_stage1_checkpoint(choice, out_dir=out / "choice"),
        )
    report["peak_bytes"] = torch.cuda.max_memory_allocated()
    report["wall_this_invocation"] = time.monotonic() - start
    report["checkpoint_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("COMPLETE", path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=13001)
    parser.add_argument("--steps", type=int, default=1536)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--every", type=int, default=64)
    parser.add_argument(
        "--curriculum", choices=["mixed", "arithmetic"], default="mixed"
    )
    parser.add_argument("--choices", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int, default=0)
    parser.add_argument(
        "--design",
        choices=["active", "random", "matched_interaction"],
        default="active",
    )
    run(parser.parse_args())
