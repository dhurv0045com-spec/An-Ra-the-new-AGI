"""Reproducible one-thread Janus CPU pilots. No automatic final-panel access."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from janus_nova_three.dia106 import CHANGED, audit, panel
from janus_nova_three.dia108 import TraceReader, encode, paired_loss

OUT = ROOT.parent / "Janus-110"
SEED = 106001


def sha(model):
    h = hashlib.sha256()
    for key, x in sorted(model.state_dict().items()):
        h.update(key.encode())
        h.update(x.numpy().tobytes())
    return h.hexdigest()


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf8")


def gate(suite, model):
    from gauntlet.ivil.contracts import IvilSubject
    from gauntlet.ivil.engine import run_ivil_stage0_kill_gate
    from gauntlet.v4.runner import run_stage0_preflight

    def as_rows(split):
        rows, ps = suite[split]
        result = [
            {"parent_id": e.semantic, "prompt": e.prompt, "gold": e.gold} for e in rows
        ]
        for f, a, b in ps:
            view = "relevant_edit" if f in CHANGED else "irrelevant_edit"
            for e, v in [(a, "base"), (b, view)]:
                result.append(
                    {
                        "parent_id": a.semantic,
                        "view": v,
                        "prompt": e.prompt,
                        "gold": e.gold,
                    }
                )
        return result

    rep = run_stage0_preflight(
        dataset={"train": as_rows("TRAIN"), "eval": as_rows("DEV_STRESS")},
        tester_ids=["D01", "D02", "D03", "D04"],
        fail_fast=True,
    )
    save_json(OUT / "data_gate.json", rep)
    if not rep["preflight_passed"]:
        raise ValueError(rep["failure_summary"])

    @torch.no_grad()
    def causal():
        # Writes have up to eight bytes of lookahead. Score only complete windows.
        h, q, op = encode([a for _, a, _ in suite["TRAIN"][1][:16]])
        tail = h.clone()
        tail[:, 18:] = 65
        old, new = model.windows(h), model.windows(tail)
        leak = max(float((x[:, :10] - y[:, :10]).abs().max()) for x, y in zip(old, new))
        batch = model(h, q, op)
        serial = torch.cat(
            [model(h[i : i + 1], q[i : i + 1], op[i : i + 1]) for i in range(len(h))]
        )
        diff = float((batch - serial).abs().max())
        if not diff < 1e-4:
            raise ValueError("batch mismatch")
        return {"max_future_leak": leak, "serial_diff": diff}

    subject = IvilSubject(
        "dia108",
        "trace",
        "memory",
        "pytorch_cpu",
        "BALAH",
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "cpu",
        sum(p.numel() for p in model.parameters()),
        module=model,
        causal_mask_fn=causal,
    )
    kill = run_ivil_stage0_kill_gate(subject, require_causal_mask=True, fail_fast=True)
    save_json(OUT / "kill.json", list(kill.probes))


def score(part, predict):
    rows, pairs = part
    xs = rows + [e for _, a, b in pairs for e in (a, b)]
    preds = []
    for i in range(0, len(xs), 32):
        preds.extend(predict(xs[i : i + 32]))
    ok = [p == e.label for p, e in zip(preds, xs, strict=True)]
    by = defaultdict(list)
    for e, hit in zip(rows, ok):
        by["single_" + e.mode].append(hit)
    for i, (f, a, b) in enumerate(pairs):
        j = len(rows) + 2 * i
        hit = ok[j] and ok[j + 1]
        by[f].append(hit)
        by["changed" if f in CHANGED else "stable"].append(hit)
        if f in CHANGED:
            by["flipped"].append(preds[j] != preds[j + 1])
    return {k: [sum(v), len(v)] for k, v in sorted(by.items())}, preds


@torch.inference_mode()
def evaluate(model, part, mode=""):
    return score(part, lambda xs: model(*encode(xs), ablation=mode).argmax(1).tolist())


def update(model, opt, suite, sd, step, weight, diversify=False):
    rng = random.Random(sd * 100000 + step)
    rows, pairs = suite["TRAIN"]
    batch = rng.sample(pairs, 12)
    # Extra independent rows use CE only, never treated as edited partners.
    xs = [e for _, a, b in batch for e in (a, b)] + rng.sample(rows, 8)
    if model.flexible:
        # Width varies independently of event identity, with matched edits.
        jitter = random.Random(sd * 1000000 + step)
        gaps = [jitter.choice(["", "", " ", "__", "___"]) for _ in range(16)]
        xs = [
            replace(
                e,
                history=e.history.replace("=", "=" + gaps[i // 2]).replace(
                    ":", ":" + gaps[i // 2]
                ),
            )
            for i, e in enumerate(xs)
        ]
        if diversify:
            # Move the extra bytes to either side. Otherwise a leading blank
            # can only occur in non-key windows and learns to suppress writes.
            choices = ["", " ", "__", "   ", "    "]
            for i in range(0, len(xs), 2):
                extra = jitter.choice(choices)
                k = jitter.randrange(len(extra) + 1)
                for j in (i, i + 1):
                    record = xs[j].history
                    for symbol in ("=", ":"):
                        record = record.replace(
                            symbol + gaps[j // 2], extra[:k] + symbol + extra[k:]
                        )
                    xs[j] = replace(xs[j], history=record)
    y = torch.tensor([e.label for e in xs])
    logits = model(*encode(xs))
    loss = paired_loss(logits[:24], y[:24], weight) + 0.35 * F.cross_entropy(
        logits[24:], y[24:]
    )
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
    opt.step()
    return sum(len(e.history) + len(e.query) for e in xs)


def fit(suite, seed, weight, steps, prefix, flexible, attention=False, diversify=False):
    torch.manual_seed(seed)
    model = TraceReader(flexible=flexible, attention=attention)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.002)
    init = sha(model)
    start = time.perf_counter()
    total = 0
    for step in range(steps):
        if step == 4:
            old = copy.deepcopy((model.state_dict(), opt.state_dict()))
            update(model, opt, suite, seed, step, weight, diversify)
            reference = sha(model)
            model.load_state_dict(old[0])
            opt.load_state_dict(old[1])
        total += update(model, opt, suite, seed, step, weight, diversify)
        if step == 4 and sha(model) != reference:
            raise ValueError("resume divergence")
    path = OUT / f"{prefix}-{seed}-{weight}.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "seed": seed,
            "steps": steps,
            "weight": weight,
            "sha": sha(model),
            "flexible": flexible,
            "attention": attention,
            "schema": "trace-v1",
        },
        path,
    )
    rec = {
        "seed": seed,
        "initial": init,
        "sha": sha(model),
        "weight": weight,
        "steps": steps,
        "params": sum(p.numel() for p in model.parameters()),
        "input_bytes": total,
        "seconds": round(time.perf_counter() - start, 3),
        "checkpoint": path.name,
    }
    for split in ("VALIDATION", "DEV_STRESS"):
        rec[split] = evaluate(model, suite[split])[0]
    print(path.name, rec["seconds"], rec["DEV_STRESS"], flush=True)
    return rec


def main():
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--prefix", default="trial")
    p.add_argument("--steps", type=int, default=240)
    p.add_argument("--flexible", action="store_true")
    p.add_argument("--attention", action="store_true")
    p.add_argument("--diversify", action="store_true")
    p.add_argument("--seeds", type=int, nargs="+", default=[7])
    p.add_argument("--weights", type=float, nargs="+", default=[0.0, 0.4])
    args = p.parse_args()
    OUT.mkdir(exist_ok=True)
    suite = panel(SEED)
    torch.manual_seed(7)
    report = {"splits": audit(suite), "runs": []}
    gate(suite, TraceReader(flexible=args.flexible, attention=args.attention))
    for seed in args.seeds:
        for weight in args.weights:
            report["runs"].append(
                fit(
                    suite,
                    seed,
                    weight,
                    args.steps,
                    args.prefix,
                    args.flexible,
                    args.attention,
                    args.diversify,
                )
            )
            save_json(OUT / f"{args.prefix}.json", report)


if __name__ == "__main__":
    main()
