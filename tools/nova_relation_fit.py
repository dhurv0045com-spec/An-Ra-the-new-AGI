"""Fit paired S20 readouts on CPU. No optimizer ever touches an archived parameter."""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from janus_nova_two.archive import check, file_hash
from janus_nova_two.relation_reader import Reader, batch, features, normalize
from janus_nova_two.relations import dataset, oracle, parse
from tools.nova12_audit import Bridge, save
from tools.nova_relation_features import cases

KEYS = ["nova1_s20_s7", "nova2_s20_s7", "nova1_s20_s19", "nova2_s20_s19"]
MODES = {
    "linear": 1,
    "unlinked": 1,
    "single": 1,
    "walk": 4,
    "local": 4,
    "bound": 4,
    "literal": 4,
}
STEPS = 160
BS = 32


def read(p):
    return json.loads(p.read_text())


def preflight(dest, head, x, y, groups, mode):
    # Extra checks for the CPU choice heads, on the actual training distribution.
    # Backbone H01/A01/A02 and the causal kill gate already ran on CUDA.
    def terms(idx):
        return F.cross_entropy(head(**batch(x, idx)), y[idx], reduction="none")

    def weighted(weights):
        vals = terms(slice(0, 4))
        return (vals * torch.as_tensor(weights)).mean()

    def step(kind):
        slices = [slice(0, 16), slice(16, 32)] if kind == "micro" else [slice(0, 32)]
        parts = []
        for s in slices:
            g = torch.autograd.grad(terms(s).sum() / 32, list(head.parameters()))
            parts.append(torch.cat([t.flatten() for t in g]))
        return sum(parts)

    live = Bridge.build_live_adapter(
        model_id=dest.name + "_" + mode,
        architecture_id="frozen_readout",
        io_contract="choice_scorer",
        module=head,
        device="cpu",
        batch_size=BS,
        true_param_count=sum(p.numel() for p in head.parameters()),
    )
    ds = {
        "train": dataset(groups["train"]),
        "eval": dataset(
            [v for k, rows in groups.items() if k != "train" for v in rows]
        ),
    }
    tests = ["D01", "D02", "D03", "D04", "L01", "L02", "L03"]
    report = Bridge.run_v4_stage0_preflight(
        live,
        dataset=ds,
        loss_fn=weighted,
        weighted_loss_fn=weighted,
        train_step_fn=step,
        tester_ids=tests,
        out_dir=dest / mode / "head_gate",
        fail_fast=True,
    )
    check(
        report["preflight_passed"] and report["counts"]["PASS"] == len(tests),
        str(report["counts"]),
    )
    # Independently differentiate the whole adapter objective with respect to its parameters.
    params = dict(head.named_parameters())

    def objective(*values):
        logits = torch.func.functional_call(
            head, dict(zip(params, values, strict=True)), (), batch(x, slice(0, 16))
        )
        return F.cross_entropy(logits, y[:16])

    torch.autograd.gradcheck(
        objective, tuple(params.values()), fast_mode=True, atol=1e-5
    )
    return report["counts"]


def stats(pred, rows):
    result = {}
    pos = 0
    for k, group in rows.items():
        part = pred[pos : pos + len(group)]
        pos += len(group)
        ok = [int(r.gold) == a for r, a in zip(group, part, strict=True)]
        result[k] = {
            "n": len(group),
            "hits": sum(ok),
            "both": sum(a and b for a, b in zip(ok[::2], ok[1::2])),
            "flips": sum(a != b for a, b in zip(part[::2], part[1::2])),
        }
    return result


def inputs(cache, centers, mode):
    q, f = [normalize(cache[k].double(), centers[k]) for k in ("query", "full")]
    if mode == "literal":
        # Same-width lookup control. No pretrained embedding or semantic orientation.
        from janus_nova_two.relations import FIRST, LAST

        q = torch.zeros_like(q)
        for i, p in enumerate(cache["prompts"]):
            key = parse(p)[-1]
            if key in (FIRST, LAST):
                q[i, int(key == LAST)] = 1.0
    x = features(cache["prompts"], q, f, local=mode in ("local", "bound", "literal"))
    return {k: v.double() if v.is_floating_point() else v for k, v in x.items()}


def fit(dest, mode, x, groups, seed, centers):
    timer = time.monotonic()
    torch.manual_seed(seed)
    n = len(groups["train"])
    y = torch.tensor([int(r.gold) for r in groups["train"]])
    head = Reader(x["query"].shape[1], mode, MODES[mode]).double()
    gate = preflight(dest, head, x, y, groups, mode)
    # Freeze the schedule independently of development answers.
    order = torch.randint(n, (STEPS, BS), generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.Adam(head.parameters(), lr=0.08)

    def update(i):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(head(**batch(x, order[i])), y[order[i]])
        check(torch.isfinite(loss).item(), "loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        return loss.item()

    for i in range(STEPS // 2):
        start_loss = update(i)
    resume = dest / mode / "resume.pt"
    torch.save(
        {
            "weights": head.state_dict(),
            "opt": opt.state_dict(),
            "order": order,
            "step": STEPS // 2,
        },
        resume,
    )
    reference_loss = update(STEPS // 2)
    reference = copy.deepcopy(head.state_dict())
    back = torch.load(resume, weights_only=True, map_location="cpu")
    head.load_state_dict(back["weights"])
    opt.load_state_dict(back["opt"])
    order = back["order"]
    check(
        update(back["step"]) == reference_loss
        and all(torch.equal(v, reference[k]) for k, v in head.state_dict().items()),
        "resume parity",
    )
    for i in range(STEPS // 2 + 1, STEPS):
        end_loss = update(i)
    weights = dest / mode / "reader.pt"
    torch.save(
        {
            "weights": head.state_dict(),
            "centers": centers,
            "mode": mode,
            "steps": head.steps,
        },
        weights,
    )
    return head, {
        "sha": file_hash(weights),
        "trainable": sum(p.numel() for p in head.parameters()),
        "stage0": gate,
        "update_count": STEPS,
        "bs": BS,
        "loss_mid": start_loss,
        "loss_end": end_loss,
        "resume_exact": True,
        "seconds": round(time.monotonic() - timer, 3),
    }


def run(root, key, phase, modes):
    dest = root / key
    receipt = read(dest / "qualified.json")
    check(
        receipt["stage0"]["PASS"] == 10 and read(dest / "gate64.json")["passed"],
        "backbone preflight",
    )
    cold = phase == "cold"
    split = "cold" if cold else "dev"
    groups = cases(split)
    rows = [r for group in groups.values() for r in group]
    cache = torch.load(dest / (split + ".pt"), map_location="cpu", weights_only=True)
    check([r.prompt for r in rows] == cache["prompts"], "stale features")
    preds = {
        "frozen": cache["scores"].argmax(-1).tolist(),
        "interpreter": [int(oracle(r.prompt)) for r in rows],
    }
    metrics = {}
    for mode in modes:
        if cold:
            path = dest / mode / "reader.pt"
            check(file_hash(path) == read(dest / "lock.json")[mode], "lock")
            data = torch.load(path, map_location="cpu", weights_only=True)
            centers = data["centers"]
            head = Reader(len(centers["query"]), mode, data["steps"]).double()
            head.load_state_dict(data["weights"])
        else:
            centers = {
                name: cache[name][: len(groups["train"])].double().mean(0)
                for name in ("query", "full")
            }
        x = inputs(cache, centers, mode)
        if not cold:
            head, metrics[mode] = fit(
                dest, mode, x, groups, receipt["training_metadata"]["seed"], centers
            )
        with torch.no_grad():
            scores = head(**x)
            start = 0 if cold else len(groups["train"])
            serial = torch.cat(
                [head(**batch(x, slice(i, i + 1))) for i in range(start, start + 12)]
            )
            drift = (serial - scores[start : start + 12]).abs().max().item()
            check(
                drift < 1e-9
                and torch.equal(
                    serial.argmax(-1), scores[start : start + 12].argmax(-1)
                ),
                "batch parity",
            )
            metrics.setdefault(mode, {})["parity"] = drift
            preds[mode] = scores.argmax(-1).tolist()
            if mode not in ("unlinked", "linear"):
                for field in ["match", "query", "order"]:
                    changed = dict(x)
                    changed[field] = torch.zeros_like(x[field])
                    preds[mode + "_no_" + field] = head(**changed).argmax(-1).tolist()
                check(torch.equal(scores, head(**x)), "intervention restoration")
    result = {k: stats(v, groups) for k, v in preds.items()}
    print(
        key,
        phase,
        {
            k: [v["both"] for v in tasks.values()]
            for k, tasks in result.items()
            if "_no_" not in k
        },
        flush=True,
    )
    save(
        dest / (phase + ".json"),
        {"metrics": metrics, "results": result, "decisions": preds},
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    root, phase = Path(sys.argv[1]), sys.argv[2]
    phases = {
        "initial": ["linear", "unlinked", "single"],
        "walk": ["walk"],
        "local": ["local"],
        "bound": ["bound", "literal"],
        "cold": list(MODES),
    }
    modes = phases[phase]
    if phase != "cold" and (root / "design.json").exists():
        raise RuntimeError(
            "Locked experiment. Fit new heads in a fresh output directory."
        )
    for key in KEYS:
        run(root, key, phase, modes)
