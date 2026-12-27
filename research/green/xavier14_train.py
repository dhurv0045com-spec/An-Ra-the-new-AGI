"""Matched, offline CUDA pilot for Xavier 14. Keep all raw output outside Git."""

import argparse
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from gauntlet.ivil.diagnostics import audit_causal_future_mask

from .agi_frontier_suite import AGI_FAMILIES_7, make_agi_episode_v2
from .xavier13_train import Bridge, atomic, record, revision
from .xavier14 import Xavier14, hooks


def examples(stage, n, seed):
    rng = random.Random(seed)
    return [
        make_agi_episode_v2(rng, AGI_FAMILIES_7[i % 7], stage=stage)[:2]
        for i in range(n)
    ]


def batch(rows, device):
    data = []
    starts = []
    for p, g in rows:
        prefix = [257, *p.encode()]
        data.append(prefix + list(g.encode()) + [258])
        starts.append(len(prefix) - 1)
    size = max(map(len, data))
    ids = torch.tensor([s + [0] * (size - len(s)) for s in data], device=device)
    first = torch.tensor(starts, device=device)
    mask = (torch.arange(size - 1, device=device)[None] >= first[:, None]) & (
        ids[:, 1:] != 0
    )
    return ids[:, :-1], ids[:, 1:], mask, first


def objective(model, rows):
    x, y, mask, first = batch(rows, model.temperature.device)
    d = model.forward_with_meta(x)
    logits = d["logits"]
    loss = F.cross_entropy(logits[mask], y[mask], label_smoothing=0.03)
    correct = ((logits.detach().argmax(-1) == y) | ~mask).all(1)
    conf = d["confidence"][torch.arange(len(rows), device=x.device), first]
    calibration = F.binary_cross_entropy_with_logits(conf, correct.float())
    w = d["routes"][:, mask, :]
    usage = w.mean(1)
    balance = (usage * w.size(-1) - 1).square().mean()
    entropy = -(w * w.clamp_min(1e-9).log()).sum(-1).mean()
    h = d["hidden_states"][-1][mask].float()
    # Penalize channel correlation on a bounded subset, cycling across all groups.
    group = h.reshape(-1, 32)
    centered = group - group.mean(0)
    cov = centered.T @ centered / max(1, len(group) - 1)
    decor = (cov - torch.diag(cov.diagonal())).square().mean() + F.relu(
        0.5 - cov.diagonal()
    ).mean()
    return (
        loss
        + 0.15 * calibration
        + 0.05 * balance
        + 0.003 * entropy
        + 0.05 * decor
        + 0.002 * d["exp_steps"][mask].mean()
    )


@torch.no_grad()
def evaluate(m, rows):
    x, y, mask, first = batch(rows, m.temperature.device)
    d = m.forward_with_meta(x)
    logits = d["logits"]
    hit = ((logits.argmax(-1) == y) | ~mask).all(1)
    conf = d["confidence"][torch.arange(len(rows), device=x.device), first].sigmoid()
    return {
        "n": len(rows),
        "exact": int(hit.sum()),
        "answer_nll": float(F.cross_entropy(logits[mask], y[mask])),
        "brier": float((conf - hit.float()).square().mean()),
        "accepted": int((conf >= m.threshold).sum()),
        "wrong_accepted": int(((conf >= m.threshold) & ~hit).sum()),
        "mean_steps": float(d["exp_steps"][mask].mean()),
    }


def adapter(m, name):
    return Bridge.build_live_adapter(
        model_id=name,
        architecture_id="Xavier14",
        io_contract="choice_scorer",
        device="cuda:0",
        **hooks(m),
    )


def gate(m, out, r, name):
    a = adapter(m, name)
    record(
        r,
        name + "_gate",
        Bridge.run_v4_stage0_preflight(
            a,
            fail_fast=True,
            out_dir=out / (name + "_gate"),
            loss_fn=lambda w: F.cross_entropy(
                w.reshape(-1, w.size(-1)),
                torch.zeros(w.numel() // w.size(-1), dtype=torch.long, device=w.device),
            ),
        ),
        True,
    )
    return a


def run(out, seed=14001, steps=12, batch_size=14):
    if steps < 1 or batch_size < 4:
        raise ValueError("invalid schedule")
    out.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(4)
    report = {
        "source": revision(),
        "seed": seed,
        "steps_per_stage": steps,
        "batch": batch_size,
        "device": torch.cuda.get_device_name(),
        "scientifically_complete": False,
    }

    def save():
        (out / "pilot.json").write_text(json.dumps(report, indent=2) + "\n")

    arms = []
    tests = {s: examples(s, 56, seed + 900000 + i) for i, s in enumerate("ABCD")}
    for arm in ("fresh", "protected"):
        torch.manual_seed(seed)
        m = Xavier14().cuda().eval()
        report["parameters"] = sum(p.numel() for p in m.parameters())
        audit = audit_causal_future_mask(m, vocab_size=260, device="cuda")
        if not (audit["max_future_leak"] <= 1e-6 and audit["future_sensitivity"] > 0):
            raise RuntimeError(audit)
        report["causality"] = audit
        gate(m, out, report, arm)
        report[arm] = []
        opt = torch.optim.AdamW(
            m.parameters(), lr=2e-4, weight_decay=0.01, foreach=False
        )
        bank = []
        rng = random.Random(seed)
        for i, stage in enumerate("ABC"):
            m.train()
            stream = examples(stage, steps * batch_size, seed + 10000 * (i + 1))
            for j in range(steps):
                rows = stream[j * batch_size : (j + 1) * batch_size]
                if bank and arm == "protected":
                    k = batch_size // 4
                    rows[-k:] = rng.choices(bank, k=k)
                opt.zero_grad(set_to_none=True)
                loss = objective(m, rows)
                loss.backward()
                if i == j == 0:
                    missing = [
                        n
                        for n, p in m.named_parameters()
                        if p.grad is None or not p.grad.any()
                    ]
                    if missing:
                        raise RuntimeError(missing)
                torch.nn.utils.clip_grad_norm_(
                    m.parameters(), 1, error_if_nonfinite=True
                )
                m.protected_step(opt)
            m.eval()
            if arm == "protected":
                m.consolidate_all(batch(rows, "cuda")[0])
                bank = (bank + rows)[-96:]
            result = {
                "stage": stage,
                "rank": m.protected()[0].consolidated_rank,
                "replay": len(bank),
                "loss": float(loss.detach()),
                "tests": {s: evaluate(m, tests[s]) for s in "ABC"[: i + 1]},
            }
            if stage == "C":
                result["tests"]["D"] = evaluate(m, tests["D"])
            report[arm].append(result)
            print(arm, result, flush=True)
            atomic(m.export(), out / (arm + ".pt"))
            save()
        loaded = Xavier14.load(out / (arm + ".pt"), "cuda")
        if evaluate(loaded, tests["A"]) != result["tests"]["A"]:
            raise RuntimeError("reload mismatch")
        ad = gate(loaded, out, report, arm + "_trained")
        arms.append(
            record(
                report,
                arm + "_choice",
                Bridge.run_v4_stage1_checkpoint(ad, out_dir=out / arm),
            )
        )
        save()
        del opt, ad, loaded, m
    record(
        report,
        "campaign",
        Bridge.run_v4_stage2_campaign(arms, out_dir=out / "campaign"),
    )
    bundle = out / "handoff.zip"
    Bridge.export_v4_handoff_bundle(
        out_path=bundle,
        model_id="protected_trained",
        architecture_id="Xavier14",
        source_commit_sha=revision(),
        checkpoint_path=out / "protected.pt",
        io_contract="choice_scorer",
        loader_entrypoint="research.green.xavier14:load_bundle",
        snapshot_files=[Path(__file__).with_name("xavier14.py")],
    )
    record(
        report,
        "cold",
        Bridge.evaluate_v4_handoff_bundle(
            bundle, out_dir=out / "cold", device="cuda:0"
        ),
    )
    report["peak_cuda_bytes"] = torch.cuda.max_memory_allocated()
    save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--batch", type=int, default=14)
    parser.add_argument("--seed", type=int, default=14001)
    args = parser.parse_args()
    run(args.out, args.seed, args.steps, args.batch)
