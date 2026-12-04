"""Deterministic X7B exposure builders with auditable recipe composition."""

from __future__ import annotations

from hashlib import sha256
import json

from experiments.x7.tasks import training_batch as x7_training_batch
from experiments.x7.stimuli import special_batch


def training_batch(seed: int, step: int, recipe: str = "broad_fresh", batch_size: int = 16):
    """Build one deterministic batch and retain recipe provenance per example.

    ``broad_belief_mixed`` alternates balanced broad-cognitive and belief
    experience in every batch (rather than training separate specialized runs).
    Its examples use disjoint IDs and the same optimizer update budget as controls.
    """
    n = int(batch_size)
    if n <= 0:
        raise ValueError("batch_size must be positive")
    if recipe in ("trace_aligned","trace_unrelated"):
        from .practice import batch
        return batch(seed,step,recipe,n)
    if recipe == "broad_belief_mixed":
        broad_n = n // 2
        belief_n = n - broad_n
        if belief_n % 4:
            raise ValueError("mixed recipe requires batch_size divisible by 8")
        broad = x7_training_batch(seed, step, "broad_fresh", broad_n)
        belief = special_batch(seed, step, "belief", belief_n)
        rows = []
        # Interleave by source so neither experience is a contiguous late batch.
        for i in range(max(len(broad), len(belief))):
            if i < len(broad):
                c = dict(broad[i])
                c["x7b_exposure"] = "broad_fresh"
                rows.append(c)
            if i < len(belief):
                c = dict(belief[i])
                c["case_id"] = "x7b-belief-" + c["case_id"]
                c["x7b_exposure"] = "belief"
                rows.append(c)
        rows = rows[:n]
    elif recipe == "belief":
        rows = special_batch(seed, step, "belief", n)
    elif recipe == "episodes":
        rows = special_batch(seed, step, "episodes", n)
    elif recipe in ("broad_fresh", "broad_repeated", "primitive_blocked",
                    "primitive_interleaved", "first_error_practice",
                    "random_prefix_practice", "mixed"):
        if recipe in ("primitive_blocked", "primitive_interleaved"):
            from experiments.x7.primitives import practice_batch
            rows = practice_batch(seed, step, recipe, n)
        elif recipe in ("first_error_practice", "random_prefix_practice"):
            from experiments.x7.primitives import corrective_batch
            rows = corrective_batch(seed, step, recipe, n)
        else:
            x7_recipe = "mixed" if recipe == "mixed" else recipe
            rows = x7_training_batch(seed, step, x7_recipe, n)
    else:
        raise ValueError(f"Unsupported X7B training recipe: {recipe}")
    if len(rows) != n:
        raise ValueError(f"Recipe {recipe} produced {len(rows)} examples, expected {n}")
    return rows


def exposure_digest(rows) -> str:
    payload = [
        (str(r.get("case_id", "")), str(r.get("prompt", "")),
         str(r.get("private_gold", {}).get("typed_target", "")),
         str(r.get("x7b_exposure", "")))
        for r in rows
    ]
    return sha256(json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()

