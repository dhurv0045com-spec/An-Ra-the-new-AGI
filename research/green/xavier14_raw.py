"""Full-network fine tuning on unparsed text. No tool or field dispatch."""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from gauntlet.ivil.diagnostics import audit_causal_future_mask

from .xavier14 import Xavier14, hooks
from .xavier14_parallel import accelerate
from .xavier14_train import (
    Bridge,
    atomic,
    batch,
    evaluate,
    examples,
    gate,
    record,
    revision,
)


def episode(rng, shots, kind, style):
    # Fresh unnamed worlds. No stable ID, hidden evaluator metadata or candidate order to exploit.
    alphabet = list(range(7))
    rng.shuffle(alphabet)
    a, b = rng.randint(1, 6), rng.randrange(7)
    values = alphabet if kind == "copy" else [(a * i + b) % 7 for i in range(7)]
    keys = rng.sample(range(7), shots)
    q = rng.choice(keys if kind == "copy" else [i for i in range(7) if i not in keys])
    if style == 0:
        text = " ".join(f"{k}>{values[k]}" for k in keys) + f" {q}>"
        return text, str(values[q])
    if style == 1:
        text = " ; ".join(f"EX:{k}->SYM{values[k]}" for k in keys)
        return text + f" ; test_x={q}. Predict output:", "SYM" + str(values[q])
    if style == 2:
        text = " | ".join(f"input {k} maps to {values[k]}" for k in keys)
        return text + f". input {q} maps to ", str(values[q])
    demos = " ; ".join(f"EX:{k}->SYM{values[k]}" for k in keys)
    return (
        f"Examples from a new system {rng.randrange(10000)}\ndemos={demos}; "
        f"shots={shots}; test_x={q}\nPredict output token for test_x={q}.\nResponse:"
    ), "SYM" + str(values[q])


def aligned(rng, shots, style):
    # Generate synthetic address labels together with the bytes. Used only
    # for the auxiliary loss during training, never by inference or assessment.
    keys = rng.sample(range(7), shots)
    vals = rng.sample(range(7), shots)
    j = rng.randrange(shots)
    q = keys[j]
    parts = [
        f"{k}>{v}"
        if style == 0
        else f"input {k} maps to {v}"
        if style == 2
        else f"EX:{k}->SYM{v}"
        for k, v in zip(keys, vals, strict=True)
    ]
    sep = [" ", " ; ", " | ", " ; "][style]
    prefix = (
        f"Examples from a new system {rng.randrange(10000)}\ndemos="
        if style == 3
        else ""
    )
    end = [
        f" {q}>",
        f" ; test_x={q}. Predict output:",
        f". input {q} maps to ",
        f" ; shots={shots}; test_x={q}\nPredict output token for test_x={q}.\nResponse:",
    ][style]
    prompt = prefix + sep.join(parts) + end
    label = ("SYM" if style in (1, 3) else "") + str(vals[j])
    return (
        (prompt, label),
        len(prefix + sep.join(parts[: j + 1])),
        len(prompt) + len(label) - 1,
    )


def align_loss(model, hidden, targets):
    from experiments.v10.briareus_v4 import _apply_rope

    block = model.context[1]
    n = len(targets)
    h = block.norm1(hidden[:n].float())
    projected = block.qkv(h).reshape(n, h.shape[1], 3, block.n_heads, block.head_dim)
    q, k = _apply_rope(
        projected[:, :, 0].transpose(1, 2), projected[:, :, 1].transpose(1, 2)
    )
    idx = torch.tensor(targets, device=h.device)
    a = q[torch.arange(n, device=h.device), 0, idx[:, 1]]
    scores = (k[:, 0] * a[:, None]).sum(-1) / math.sqrt(block.head_dim)
    scores = scores.masked_fill(
        torch.arange(h.shape[1], device=h.device)[None] > idx[:, 1, None], -1e9
    )
    return F.cross_entropy(scores, idx[:, 0])


def panels():
    data = {}
    for i, kind in enumerate(("copy", "infer")):
        for style in range(4):
            rng = random.Random(43000 + i * 10 + style)
            data[f"{kind}_{style}"] = [episode(rng, 4, kind, style) for _ in range(64)]
    return data


@torch.no_grad()
def assess(m):
    m.eval()
    report = {}
    for name, rows in panels().items():
        x, y, mask, _ = batch(rows, "cuda")
        out = m(x)
        ok = ((out.argmax(-1) == y) | ~mask).all(1)
        report[name] = int(ok.sum())
    report["legacy"] = {
        s: evaluate(m, examples(s, 56, 914001 + i))["exact"]
        for i, s in enumerate("ABCD")
    }
    return report


def load_raw(checkpoint_path, device, io_contract):
    return hooks(accelerate(Xavier14.load(checkpoint_path, device)))


def train(args):
    out = args.out
    out.mkdir(parents=True)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    m = Xavier14.load(args.source, "cuda")
    sample = torch.randint(1, 120, (3, 64), device="cuda")
    with torch.no_grad():
        orig = m(sample)
        accelerate(m)
        err = float((m(sample) - orig).abs().max())
        if err > 1e-4:
            raise RuntimeError(err)
    causal = audit_causal_future_mask(m, vocab_size=260, device="cuda")
    if not (causal["max_future_leak"] <= 1e-6 and causal["future_sensitivity"] > 0):
        raise RuntimeError(causal)
    report = {
        "revision": revision(),
        "device": torch.cuda.get_device_name(),
        "seed": args.seed,
        "steps": args.steps,
        "batch": args.batch,
        "causal": causal,
        "parallel_error": err,
        "scientifically_complete": False,
        "parameters": sum(p.numel() for p in m.parameters()),
        "measurements": [],
    }
    gate(m, out, report, "initial")
    report["before"] = assess(m)
    print(report, flush=True)
    initial = {n: p.detach().cpu().clone() for n, p in m.named_parameters()}
    if args.retain:
        teacher = accelerate(Xavier14.load(args.source, "cuda")).requires_grad_(False)
    report["retain"] = args.retain
    report["induction"] = args.induction
    opt = torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=0.01, fused=True)
    start = time.monotonic()
    for step in range(1, args.steps + 1):
        m.train()
        progress = step / args.steps
        style = 0 if progress < 0.12 else rng.choices([0, 1, 2, 3], [2, 4, 2, 4])[0]
        shots = rng.choice([2, 3, 4, 4, 5])
        n = args.batch
        replay = n // 4 if step % 4 == 0 else 0
        rows = [
            episode(rng, shots, "copy" if rng.random() < 0.55 else "infer", style)
            for _ in range(n - replay)
        ]
        if args.retain:
            replay = n // 4
            ncopy = (n - replay) * 2 // 3
            pairs = [aligned(rng, shots, style) for _ in range(ncopy)]
            rows = [r for r, _, _ in pairs] + [
                episode(rng, shots, "infer", style) for _ in range(n - replay - ncopy)
            ]
        if args.induction:
            # Focus on novel inputs. Generate independent affine maps, reshuffle examples
            # and avoid giving the learner a stable world identifier.
            style = 0 if progress < 0.4 else rng.choice((0, 1, 2, 3))
            shots = rng.choice([2, 3, 4, 4, 5])
            rows = [episode(rng, shots, "infer", style) for _ in range(n - replay)]
        rows += examples(rng.choice("ABC"), replay, 1000000 + args.seed + step)
        x, y, mask, _ = batch(rows, "cuda")
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = (
            args.lr
            * min(1, step / 40)
            * (0.2 + 0.8 * math.cos(progress * math.pi / 2) ** 2)
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = m.forward_with_meta(x)
            logits = result["logits"].float()
        per = F.cross_entropy(logits.transpose(1, 2), y, reduction="none")
        loss = (per * mask).sum() / mask.sum()
        if args.retain:
            with torch.no_grad():
                target = teacher(x[-replay:]).softmax(-1)
            kl = F.kl_div(
                logits[-replay:].log_softmax(-1), target, reduction="none"
            ).sum(-1)
            preserve = kl[mask[-replay:]].mean()
            loss = loss + 0.7 * preserve
            if not args.induction:
                align = align_loss(
                    m, result["hidden_states"][1], [(k, q) for _, k, q in pairs]
                )
                loss = loss + 0.25 * align
        if args.induction:
            # Balance variable-length answers by emphasizing the last content byte.
            position = mask.long().sum(1) + mask.long().argmax(1) - 2
            ids = torch.arange(n - replay, device=x.device)
            loss = loss + F.cross_entropy(
                logits[ids, position[: n - replay]], y[ids, position[: n - replay]]
            )
        loss.backward()
        if step == 1:
            missing = [
                n for n, p in m.named_parameters() if p.grad is None or not p.grad.any()
            ]
            if missing:
                raise RuntimeError(missing)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
        m.protected_step(opt)
        if step == 1 or step % 100 == 0 or step == args.steps:
            print(
                step,
                float(loss.detach()),
                round(time.monotonic() - start, 1),
                flush=True,
            )
        if step % 250 == 0 or step == args.steps:
            metrics = assess(m)
            report["measurements"].append({"step": step, "results": metrics})
            print(metrics, flush=True)
            atomic(m.export(), out / "raw.pt")
            (out / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    report["changed"] = [
        n
        for n, p in m.named_parameters()
        if not torch.equal(p.detach().cpu(), initial[n])
    ]
    report["tensor_count"] = len(initial)
    report["peak_bytes"] = torch.cuda.max_memory_allocated()
    (out / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    del m, opt
    evaluate_checkpoint(out, args.prior)


def evaluate_checkpoint(out, prior):
    report = json.loads((out / "run.json").read_text())
    fresh = accelerate(Xavier14.load(out / "raw.pt", "cuda"))
    if assess(fresh) != report["measurements"][-1]["results"]:
        raise RuntimeError("reload mismatch")
    ad = gate(fresh, out, report, "raw")
    live = record(
        report, "live", Bridge.run_v4_stage1_checkpoint(ad, out_dir=out / "live")
    )
    before = json.loads((prior / "GAUNTLET_GPU_SCORECARD.json").read_text())["arms"][0]
    record(
        report,
        "campaign",
        Bridge.run_v4_stage2_campaign([before, live], out_dir=out / "campaign"),
    )
    bundle = out / "raw.zip"
    Bridge.export_v4_handoff_bundle(
        out_path=bundle,
        model_id="raw",
        architecture_id="Xavier14",
        source_commit_sha=revision(),
        checkpoint_path=out / "raw.pt",
        io_contract="choice_scorer",
        loader_entrypoint="research.green.xavier14_raw:load_raw",
        snapshot_files=[
            Path(__file__),
            Path(__file__).with_name("xavier14_parallel.py"),
        ],
    )
    record(
        report,
        "cold",
        Bridge.evaluate_v4_handoff_bundle(
            bundle, out_dir=out / "cold", device="cuda:0"
        ),
    )
    now = json.loads((out / "live/GAUNTLET_GPU_SCORECARD.json").read_text())["arms"][0][
        "case_outcomes"
    ]
    if (
        now
        != json.loads((out / "cold/GAUNTLET_GPU_SCORECARD.json").read_text())["arms"][
            0
        ]["case_outcomes"]
    ):
        raise RuntimeError("cold mismatch")
    old = before["case_outcomes"]
    report["paired"] = {
        "original": sum(old.values()),
        "now": sum(now.values()),
        "gained": sum(now[k] and not old[k] for k in old),
        "lost": sum(old[k] and not now[k] for k in old),
    }
    (out / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["paired"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("source", "out", "prior"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--seed", type=int, default=14201)
    parser.add_argument("--lr", type=float, default=0.00015)
    parser.add_argument("--retain", action="store_true")
    parser.add_argument("--induction", action="store_true")
    train(parser.parse_args())
