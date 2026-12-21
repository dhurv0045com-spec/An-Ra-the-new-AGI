"""X9 donor screen. Pool-matched ordering control; see research/v95/X_LINEAGE.md."""

import random
from contextlib import nullcontext
from functools import lru_cache

import torch

from experiments.x4.models import X4CognitiveModel
from experiments.x9.data import (
    build_x9_eval_panels,
    infer_max_new_bytes,
    public_oracle_solve,
    x9_training_batch,
)
from experiments.x9.donors import compute_public_structural_residual
from experiments.x9.models import build_x9_backbone_spec, build_x9_model
from experiments.x9.objectives import build_x9_optimizer, compute_x9_loss


def variants():
    return [
        f"x9_{c}_{n}_{o}"
        for c in ("curator", "fresh")
        for n in ("n07", "sham")
        for o in ("adamw", "muon")
    ] + [
        "x9_triplet_adamw",
        "x9_triplet_muon",
        "x9_broad_n07_adamw",
        "x4_opbank",
        "x4_densectrl",
        "x4_opbank_pointer_mute",
    ]


def _parts(variant):
    if variant not in variants():
        raise ValueError(variant)
    parts = variant.split("_")
    if parts[0] == "x4":
        return "curator", variant, "adamw"
    if parts[1] == "triplet":
        return "curator", "triplet", parts[2]
    return tuple(parts[1:])


def build(variant, seed, device, tiny):
    _, n, o = _parts(variant)
    if n.startswith("x4_"):
        arch = "P1-OpBank-DenseCtrl" if n == "x4_densectrl" else "P1-OpBank"
        model = X4CognitiveModel(
            arch, build_x9_backbone_spec("tiny" if tiny else "S9"), seed=seed
        ).to(device)
    else:
        arch = {"n07": "X9-N07v5", "sham": "X9-N07v5-Sham", "triplet": "X9-Triplet"}[n]
        model = build_x9_model(arch, scale="tiny" if tiny else "S9", seed=seed).to(
            device
        )
    return model, build_x9_optimizer(
        model, optimizer_name="muon_v3" if o == "muon" else "adamw"
    )


@lru_cache(maxsize=16)
def _pool(seed, tiny, epoch):
    batch = 2 if tiny else 8
    return tuple(
        tuple(
            x9_training_batch(
                seed, epoch * 32 + i, recipe="curator_v2", batch_size=batch
            )
        )
        for i in range(32)
    )


def _batch(variant, seed, step, tiny):
    c, _, _ = _parts(variant)
    if c == "broad":
        return x9_training_batch(
            seed, step, recipe="broad_fresh", batch_size=2 if tiny else 8
        )
    if _parts(variant)[1] == "triplet":
        return x9_training_batch(
            seed, step, recipe="curator_v2", batch_size=2 if tiny else 8
        )
    pool = _pool(seed, tiny, step // 32)
    if c == "curator":
        return list(pool[step % len(pool)])
    flat = [row for b in pool for row in b]
    epoch = step // len(pool)
    indices = list(range(len(flat)))
    random.Random(seed * 1000003 + epoch).shuffle(indices)
    size = len(pool[0])
    offset = (step % len(pool)) * size
    return [flat[i] for i in indices[offset : offset + size]]


def loss(model, variant, seed, step, tiny):
    with (
        model.ablate_mechanism("disable_pointer")
        if variant == "x4_opbank_pointer_mute"
        else nullcontext()
    ):
        return compute_x9_loss(
            model,
            _batch(variant, seed, step, tiny),
            objective="pure-ce" if variant.startswith("x4_") else "n07v5-residual-ce",
        )[0]


def evaluate(model, variant, seed, tiny):
    _parts(variant)
    panels = build_x9_eval_panels(per_panel=2 if tiny else 16, seed=90901)
    predictions = {}
    was_training = model.training
    model.eval()
    try:
        with (
            torch.no_grad(),
            (
                model.ablate_mechanism("disable_pointer")
                if variant == "x4_opbank_pointer_mute"
                else nullcontext()
            ),
        ):
            for name in ("dev_comp", "confirm_comp", "transfer_length"):
                cases = panels[name]
                raw = model.generate_bytes_batch(
                    [str(c["prompt"]) for c in cases],
                    max_new_bytes_list=[infer_max_new_bytes(c) for c in cases],
                )
                predictions[name] = [
                    str(p.get("text", "")) if isinstance(p, dict) else str(p)
                    for p in raw
                ]
    finally:
        model.train(was_training)
    result = {
        "variant": variant,
        "seed": seed,
        "tiny": tiny,
        "predictions": predictions,
    }
    result["metrics"] = replay(variant, seed, tiny, result)
    return result


def replay(variant, seed, tiny, result):
    _parts(variant)
    if (result.get("variant"), result.get("seed"), result.get("tiny")) != (
        variant,
        seed,
        tiny,
    ):
        raise ValueError("Donor result identity mismatch")
    panels = build_x9_eval_panels(per_panel=2 if tiny else 16, seed=90901)
    predictions = result["predictions"]
    names = ("dev_comp", "confirm_comp", "transfer_length")
    if set(predictions) != set(names):
        raise ValueError("Donor panel mismatch")
    metrics = {}
    for name in names:
        cases, preds = panels[name], predictions[name]
        if len(cases) != len(preds) or any(not isinstance(p, str) for p in preds):
            raise ValueError("Donor prediction mismatch")
        targets = [public_oracle_solve(c["prompt"]) for c in cases]
        if any(
            t is None or t != c["target"] for t, c in zip(targets, cases, strict=True)
        ):
            raise ValueError("Independent oracle disagrees with panel")
        correct = sum(
            p.strip() == t.strip() for p, t in zip(preds, targets, strict=True)
        )
        metrics[name] = {
            "count": len(cases),
            "correct": correct,
            "accuracy": correct / len(cases),
            "struct_valid_rate": sum(
                compute_public_structural_residual(p.strip()) < 0.5 for p in preds
            )
            / len(cases),
        }
    if "metrics" in result and result["metrics"] != metrics:
        raise ValueError("Recorded donor metrics mismatch")
    return metrics
