"""Paired renderer alignment, partial public verifier, and frozen path interventions.

Quick runs exercise plumbing. Full runs estimate bounded synthetic mechanisms using
freshly fitted models. These results do not certify the historical campaign winner.
"""
from __future__ import annotations
import argparse
import json
import hashlib
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from learner import atomic_json, collate
from models import build_model, build_optimizer, post_step
from public_machine import example

FAMILIES = ("automata", "register", "pointer", "prose")
STATES = set(range(65, 81))
ABLATIONS = ("disable_attention", "disable_hexcore", "disable_state_transport", "invert_router")
PROFILES = {
    "quick": dict(scale="tiny", seeds=[701], steps=1, batch=2, worlds=2, cases=2),
    "full": dict(scale="S3", seeds=[701, 877, 1069], steps=64, batch=4, worlds=32, cases=4),
}


def feasible_answers(tokens):
    """Overapproximate legal final states from public clauses; unknown edges branch."""
    marker = tokens.index(63)
    clauses = {}
    for end in range(3, marker):
        if tokens[end] not in (44, 59, 47, 124):
            continue
        source, operator, target = tokens[end-3:end]
        if source in STATES and target in STATES and 97 <= operator <= 120:
            key = (source, operator)
            if key in clauses and clauses[key] != target:
                raise ValueError("conflicting public evidence")
            clauses[key] = target
    states = {tokens[marker+1]}
    for op in tokens[marker+2:]:
        if any((v, op) not in clauses for v in states):
            states = STATES.copy()
        else:
            states = {clauses[v, op] for v in states}
    return states


def outputs(model, rows, device):
    """Capture the answer head's actual input without exposing labels to the model."""
    features = []
    head = model.retention if hasattr(model, "retention") else model.answer_head
    hook = head.register_forward_pre_hook(lambda _m, args: features.append(args[0]))
    try:
        tokens, labels = collate(rows, device)
        _, logits = model(tokens)
    finally:
        hook.remove()
    return features[0], logits, labels


def pair(family, split, world, case, depth, policy, renderers):
    return [example(family, split, world, case, depth, "composition", renderer, policy)
            for renderer in renderers]


def fit(arm, aligned, seed, cfg, device):
    torch.manual_seed(seed)
    model = build_model(arm, cfg["scale"]).to(device)
    optimizer = build_optimizer(model, "adamw", lr=3e-4)
    rng = random.Random(seed)
    for step in range(cfg["steps"]):
        views = [pair(rng.choice(FAMILIES), "train", rng.randrange(1 << 19),
                      rng.randrange(1 << 18), rng.choice((1, 2)), "twin", (0, 1))
                 for _ in range(cfg["batch"])]
        # Identical examples, forward passes and update counts in both alignment arms.
        h, logits, labels = outputs(model, [x for view in views for x in view], device)
        left, right = F.normalize(h[::2], dim=-1), F.normalize(h[1::2], dim=-1)
        sim = (left @ right.T) / 0.1
        indices = torch.arange(len(views), device=device)
        contrast = (F.cross_entropy(sim, indices) + F.cross_entropy(sim.T, indices)) / 2
        loss = F.cross_entropy(logits, labels) + (0.1 if aligned else 0.0) * contrast
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        post_step(model)
    return model.eval()


def guided(tokens, logits, target):
    allowed = feasible_answers(tokens)
    if target not in allowed:
        raise AssertionError("public verifier excluded the true answer")
    # Same candidate pool and learned ranking for raw, verifier and sham arms.
    ranking = sorted(STATES, key=lambda token: -float(logits[token]))
    sham = {65 + ((value - 65 + 7) % 16) for value in allowed}
    top = ranking[:4]
    def pick(mask):
        return next((v for v in top if v in mask), top[0])
    return dict(raw=ranking[0], guided=pick(allowed), sham=pick(sham),
                certified=next(iter(allowed)) if len(allowed) == 1 else None,
                candidate_recall=int(target in top), feasible_count=len(allowed))


@torch.no_grad()
def evaluate(model, cfg, device):
    records = []
    for w in range(cfg["worlds"]):
        family = FAMILIES[w % len(FAMILIES)]
        # Sides from one ambiguous automata twin pair never count as separate worlds.
        world = 8000000 + 2*w
        for depth in (2, 32):
            for policy in ("none", "twin"):
                views = [pair(family, "transfer", world, c, depth, policy, (2, 3))
                         for c in range(cfg["cases"])]
                rows = [x for view in views for x in view]
                h, logits, labels = outputs(model, rows, device)
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("nonfinite test logits")
                a, b = F.normalize(h[::2], dim=-1), F.normalize(h[1::2], dim=-1)
                distances = a @ b.T
                ablated = {}
                if hasattr(model, "arct"):
                    for name in ABLATIONS:
                        setattr(model, name, True)
                        try:
                            predictions = outputs(model, rows, device)[1].argmax(-1)
                            ablated[name] = predictions.tolist()
                        finally:
                            setattr(model, name, False)
                logits = logits.cpu()
                for case in range(len(views)):
                    i = 2*case
                    target = int(labels[i])
                    raw = logits[i:i+2].argmax(-1).tolist()
                    rec = dict(family=family, world=world, case=case, depth=depth, policy=policy,
                               target=target, raw_predictions=raw, both_correct=int(raw == [target,target]),
                               alignment_margin=float(distances[case,case]-distances[case,(case+1)%len(views)]),
                               verifier=guided(rows[i]["input_ids"], logits[i], target),
                               ablations={k: v[i:i+2] for k,v in ablated.items()})
                    records.append(rec)
    return records


def summarize(records):
    def avg(values):
        values = list(values)
        return sum(values)/len(values)
    stats = dict(renderer_conjunction=avg(r["both_correct"] for r in records),
                 alignment_margin=avg(r["alignment_margin"] for r in records))
    for k in ("raw", "guided", "sham"):
        stats[k+"_accuracy"] = avg(r["verifier"][k] == r["target"] for r in records)
    stats["certified_coverage"] = avg(r["verifier"]["certified"] is not None for r in records)
    for ablation in records[0]["ablations"]:
        stats[ablation+"_conjunction_change"] = avg(
            int(r["ablations"][ablation] == [r["target"]]*2) - r["both_correct"] for r in records)
        stats[ablation+"_prediction_change"] = avg(
            sum(a!=b for a,b in zip(r["ablations"][ablation],r["raw_predictions"]))/2 for r in records)
    return stats


def run(profile="quick", device="auto", scale=None, cache_dir=None):
    cfg = PROFILES[profile].copy()
    cfg["scale"] = scale or cfg["scale"]
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    if cache_dir:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).resolve()
    manifest = source.parents[2] / "SOURCE_MANIFEST.json"
    signature = hashlib.sha256(manifest.read_bytes() if manifest.is_file() else source.read_bytes()).hexdigest()
    runs = []
    interactions = []
    total = len(cfg["seeds"]) * 4
    idx = 0
    print(f"[mechanism] profile={profile} scale={cfg['scale']} device={device} runs={total}", flush=True)
    for seed in cfg["seeds"]:
        summaries = {}
        for arm in ("rope", "qios"):
            for aligned in (False, True):
                idx += 1
                key = dict(config=cfg, device=str(device), architecture=arm, aligned=aligned,
                           seed=seed, source_sha256=signature, torch_version=str(torch.__version__))
                key_sha = hashlib.sha256(json.dumps(key,sort_keys=True).encode()).hexdigest()
                cache = cache_dir / (key_sha + ".json") if cache_dir else None
                if cache is not None and cache.is_file():
                    saved = json.loads(cache.read_text(encoding="utf-8"))
                    if saved["key"] != key:
                        raise ValueError("follow-up cache identity mismatch")
                    run_result = saved["run"]
                    summaries[arm, aligned] = run_result["scores"]["renderer_conjunction"]
                    runs.append(run_result)
                    print(f"[mechanism] [{idx}/{total}] Cached {arm}, aligned={aligned}, seed={seed}", flush=True)
                    continue
                t0 = time.monotonic()
                print(f"[mechanism] [{idx}/{total}] Fitting {arm}, aligned={aligned}, seed={seed} on {device} ({cfg['steps']} steps)...", flush=True)
                model = fit(arm, aligned, seed, cfg, device)
                t_fit = time.monotonic() - t0
                print(f"[mechanism] [{idx}/{total}] Evaluating {arm}, aligned={aligned}, seed={seed} (fit {t_fit:.1f}s)...", flush=True)
                records = evaluate(model, cfg, device)
                scores = summarize(records)
                summaries[arm, aligned] = scores["renderer_conjunction"]
                runs.append(dict(seed=seed, architecture=arm, aligned=aligned,
                                 parameters=sum(p.numel() for p in model.parameters()),
                                 scores=scores, observations=records))
                if cache is not None:
                    atomic_json(cache, {"key": key, "run": runs[-1]})
                    print(f"Saved {arm}, aligned={aligned}, seed={seed} ({time.monotonic() - t0:.1f}s)", flush=True)
                del model
        interactions.append(dict(seed=seed, architecture_alignment_interaction=
                            (summaries["qios", True]-summaries["qios", False]) -
                            (summaries["rope", True]-summaries["rope", False])))
    return dict(schema=1, profile=profile, config=cfg, device=str(device), runs=runs,
                paired_seed_effects=interactions, limitations=[
                    "Fresh fits on the campaign public-machine generator. Full uses short fixed training budgets.",
                    "Renderer alignment changes separators while preserving all state symbols. It tests a limited invariance.",
                    "Verifier compares four candidate answers under a public partial transition table; it falls back to the learned top answer if no candidate passes. Structural certification requires a unique feasible state.",
                    "The verifier sham shifts the allowed state set by seven with its cardinality preserved.",
                    "Ablations measure frozen routing/state dependence, not the effect of retraining without each subsystem.",
                    "Worlds and model seeds are the replication units. Cases and renderer variants are paired observations."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="quick")
    parser.add_argument("--scale", choices=("tiny", "S3", "S9", "S20"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run(args.profile, args.device, args.scale)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(args.output, result)
    else:
        print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()

